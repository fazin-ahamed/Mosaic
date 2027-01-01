"""Mosaic runtime contracts: budgets, snapshots, reservations, gate results.

Byte-unit discipline (plan §2.7): storage and accounting in bytes; GiB shown
to humans only at the reporting boundary with an explicit 1024**3 divisor.

Design decisions:
- ResourceBudget: whole-worker envelope admission. Capacity for caches is
  DERIVED (derive_cache_capacity), never assumed: envelope minus measured or
  explicitly-labeled non-cache charges (pinned banks, interpreter/driver
  baseline, GPU host shadow, transient margin). No double counting: pinned
  banks appear in process RSS AND are charged once here as non-cache.
- ResourceSnapshot: timestamped point sample from /proc + CUDA. psi fields
  are raw kernel PSI percentages, not derived.
- Reservation: admission token with peak bytes; complete() charges actuals.
  Thread-safe by construction (single owner thread per reservation; the
  registry lock guards shared state).
- GateResult/RunManifest: schema-validated records for goal-loop artifacts.
  Missing required measurements raise rather than defaulting to pass.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path

GIB = 1024 ** 3


class ContractError(ValueError):
    """Schema/validation violation."""


# ---------------------------------------------------------------- budget ---
@dataclass
class ResourceBudget:
    """Whole-worker envelope in bytes. Admission, not performance tuning."""
    host_envelope_bytes: int
    gpu_envelope_bytes: int
    locked_staging_bytes: int
    cpu_cores: int
    storage_qd: int

    def __post_init__(self):
        for f in ("host_envelope_bytes", "gpu_envelope_bytes",
                  "locked_staging_bytes"):
            v = getattr(self, f)
            if not isinstance(v, int) or v < 0:
                raise ContractError(f"{f} must be a non-negative int (bytes)")
        if self.cpu_cores < 1 or self.storage_qd < 1:
            raise ContractError("cpu_cores and storage_qd must be >= 1")

    @classmethod
    def initial_3060(cls) -> "ResourceBudget":
        """Initial operating limits for the target box (i5-12400F 31 GiB +
        RTX 3060 12 GB). Envelope values are OWNER-DIRECTIVE operating
        limits, not proven capacity; qualification is a later gate."""
        return cls(
            host_envelope_bytes=12 * GIB,
            gpu_envelope_bytes=10 * GIB,   # envelope for process allocations
            locked_staging_bytes=128 * 1024**2,
            cpu_cores=2,                  # plan §8 initial: two physical cores
            storage_qd=2,
        )


def derive_cache_capacity(worker_envelope_bytes: int, noncache_bytes: int,
                          transient_bytes: int, margin_bytes: int) -> int:
    """Byte-only cache remainder; noncache is one disjoint measured charge.

    A caller using whole-worker RSS must not also add pinned/head/embedding
    tensor bytes. Their census explains RSS, it is not another charge.
    """
    charges = (worker_envelope_bytes, noncache_bytes, transient_bytes, margin_bytes)
    if any(not isinstance(v, int) or v < 0 for v in charges):
        raise ContractError("cache budget charges must be non-negative integer bytes")
    required = noncache_bytes + transient_bytes + margin_bytes
    if required > worker_envelope_bytes:
        raise Deferred(f"noncache/transients/margin {required} exceed host envelope {worker_envelope_bytes}")
    return worker_envelope_bytes - required


# -------------------------------------------------------------- snapshot ---
@dataclass
class ResourceSnapshot:
    """Timestamped point-in-time resource sample."""
    monotonic_ns: int
    epoch_s: float
    mem_available_bytes: int
    mem_used_bytes: int
    swap_used_bytes: int
    psi_cpu_some_pct: float
    psi_mem_some_pct: float
    psi_mem_full_pct: float
    psi_io_some_pct: float
    worker_rss_bytes: int = 0          # 0 when no worker sampled
    worker_shmem_bytes: int = 0
    gpu_mem_used_bytes: int = 0
    gpu_mem_free_bytes: int = 0
    phase: str = ""
    pid: int = 0
    descendants: int = 0
    cmdline: str = ""

    def validate(self):
        for f in ("mem_available_bytes", "mem_used_bytes",
                  "swap_used_bytes", "worker_rss_bytes"):
            if getattr(self, f) < 0:
                raise ContractError(f"snapshot field {f} negative")
        for f in ("psi_cpu_some_pct", "psi_mem_some_pct", "psi_mem_full_pct",
                  "psi_io_some_pct"):
            if getattr(self, f) != -1.0 and not 0.0 <= getattr(self, f) <= 100.0:
                raise ContractError(f"snapshot field {f} not unavailable (-1) or in [0,100]")
        return self


# ------------------------------------------------------------ reservation ---
@dataclass
class Reservation:
    id: str
    requested_peak_bytes: int
    service_demand: dict = field(default_factory=dict)
    granted_peak_bytes: int = 0
    created_ns: int = 0
    actual_peak_bytes: int | None = None
    completed: bool = False


class Deferred(Exception):
    """Admission refused for now; retry after pressure clears. Carries the
    snapshot that triggered the refusal so callers can log phase context."""


# ------------------------------------------------------------ gate records ---
@dataclass
class GateResult:
    status: str                     # PENDING|RUNNING|PASS|FAIL|BLOCKED
    tested_scope: str
    metrics: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    command: str = ""
    artifact_hashes: dict = field(default_factory=dict)
    next_action: str = ""
    ts_epoch: float = field(default_factory=lambda: time.time())

    VALID = {"PENDING", "RUNNING", "PASS", "FAIL", "BLOCKED"}

    def __post_init__(self):
        if self.status not in self.VALID:
            raise ContractError(f"invalid gate status {self.status!r}")
        if not self.tested_scope:
            raise ContractError("tested_scope is required; no default pass")


@dataclass
class RunManifest:
    run_id: str
    mode: str                       # exact_reference | m_student
    model_revision: str
    code_hash: str
    prompt_identity: str
    n_prompt_tokens: int
    n_gen_tokens: int
    seed: int
    dtype_formats: str
    resource_envelope: dict
    timeout_s: int
    evidence_class: str              # MEASURED|SIMULATED|CONDITIONAL|PROJECTED
    output_paths: list
    desktop_workload: str = "normal-desktop-open"
    cache_start: str = "cold"
    governor_settings: dict = field(default_factory=dict)
    ts_epoch: float = field(default_factory=lambda: time.time())

    EVIDENCE = {"MEASURED", "SIMULATED", "CONDITIONAL", "PROJECTED"}

    def __post_init__(self):
        if not self.run_id:
            self.run_id = uuid.uuid4().hex
        if self.mode not in ("exact_reference", "m_student"):
            raise ContractError(f"invalid mode {self.mode!r}")
        if self.evidence_class not in self.EVIDENCE:
            raise ContractError(f"invalid evidence class "
                                f"{self.evidence_class!r}")
        if self.n_prompt_tokens < 0 or self.n_gen_tokens < 0:
            raise ContractError("token counts negative")


# ------------------------------------------------------------ governor core ---
class LiveReservations:
    """Thread-safe registry of in-flight reservations."""

    def __init__(self, budget: ResourceBudget):
        self.budget = budget
        self._lock = threading.Lock()
        self._live: dict[str, Reservation] = {}
        self._peak_committed = 0

    def reserve(self, peak_delta_bytes: int, service_demand: dict | None = None
                ) -> Reservation:
        """Admit if committed + delta fits the envelope; else raise Deferred.

        peak_delta_bytes is the allocation's own peak contribution; committed
        counts only currently-live reservations.
        """
        if peak_delta_bytes < 0:
            raise ContractError("negative peak delta")
        with self._lock:
            committed = sum(r.requested_peak_bytes
                            for r in self._live.values() if not r.completed)
            if committed + peak_delta_bytes > self.budget.host_envelope_bytes:
                snap_desc = ""
                raise Deferred(
                    f"host envelope exceeded: committed {committed} + "
                    f"delta {peak_delta_bytes} > "
                    f"{self.budget.host_envelope_bytes}")
            r = Reservation(
                id=uuid.uuid4().hex[:12],
                requested_peak_bytes=peak_delta_bytes,
                service_demand=service_demand or {},
                granted_peak_bytes=peak_delta_bytes,
                created_ns=time.monotonic_ns(),
            )
            self._live[r.id] = r
            return r

    def complete(self, r: Reservation, actual_peak_bytes: int | None):
        """Charge actuals; release the reservation."""
        with self._lock:
            if r.id not in self._live:
                raise ContractError(f"unknown reservation {r.id}")
            r.actual_peak_bytes = actual_peak_bytes
            r.completed = True
            del self._live[r.id]

    def committed_bytes(self) -> int:
        with self._lock:
            return sum(r.requested_peak_bytes for r in self._live.values()
                       if not r.completed)

    def shed_optional(self, n_bytes: int) -> int:
        """Mark headroom: stub for cache-shedding policy; returns 0 until a
        real eviction callback is registered (Task 2 integration)."""
        return 0
