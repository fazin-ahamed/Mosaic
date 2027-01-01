#pragma once
// Optional single-stream IQ1 policy. It only selects storage and speculative reads.
// The expert IDs, execution order and number of resident slots are unchanged.
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <array>
#include <cstdint>
#include <span>
#include <utility>

namespace splash::model {
// Process totals. The benchmark subtracts snapshots taken while the engine is idle.
struct MosaicCounters {
  inline static std::atomic<uint64_t> scheduled{}, laid{}, trimmed{}, paused{}, prioritized{};
};

struct MosaicAdmission {
  static constexpr uint32_t experts = 256;
  using Counts = std::array<uint32_t, experts>;
  using Guests = std::array<bool, experts>;
  using Pending = std::pair<uint32_t, uint32_t>;

  static uint32_t firstMissing(std::span<const uint32_t> order, std::span<const float> sums,
                               std::span<const uint32_t> slots, uint32_t absent) {
    uint32_t best = absent;
    for (const uint32_t e : order)
      if (slots[e] == absent && (best == absent || sums[e] > sums[best])) best = e;
    return best;
  }

  // The upstream scan uses slots until the layer has its share or the free
  // list empties. Keep exactly that quota, assigning guests by prompt demand.
  static Guests guests(std::span<const Pending> pending, const Counts &rows,
                       uint32_t resident, uint32_t share, uint32_t free, uint32_t places) {
    Guests transient{};
    const uint32_t count = static_cast<uint32_t>(pending.size());
    const uint32_t keep = std::min({count, free, share > resident ? share - resident : 0u});
    const uint32_t pass = std::min(places, count - keep);
    if (!pass) return transient;
    std::array<uint32_t, experts> order;
    for (uint32_t i = 0; i < count; ++i) order[i] = pending[i].first;
    if (pass != count)
      std::nth_element(order.begin(), order.begin() + pass, order.begin() + count,
                       [&](uint32_t a, uint32_t b) {
                         return rows[a] == rows[b] ? a < b : rows[a] < rows[b];
                       });
    for (uint32_t i = 0; i < pass; ++i) transient[order[i]] = true;
    return transient;
  }
};
inline bool mosaicFast() {
  static const bool enabled = std::getenv("MOSAIC_IQ1_FAST") != nullptr;
  return enabled;
}

// One writer on the loader, read by the graph builder. The only effect of a
// stale hint is one more (or one fewer) speculative next-layer router pass.
class MosaicReadAhead {
  std::atomic<bool> paused_{false};
  unsigned misses_ = 0, wait_ = 0;
public:
  bool paused() const { return paused_.load(std::memory_order_relaxed); }
  void reset() {
    misses_ = wait_ = 0;
    paused_.store(false, std::memory_order_relaxed);
  }
  void observe(bool useful) {
    if (useful) return reset();
    if (wait_) {
      if (--wait_ == 0) paused_.store(false, std::memory_order_relaxed);
    } else if (++misses_ >= 4) {
      misses_ = 4;
      wait_ = 3;
      paused_.store(true, std::memory_order_relaxed);
    }
  }
};

// Only trim unused dispatch capacity after eight consecutive sparse cycles.
// The GPU still chooses a prefix of the current tree. Retain one row of slack,
// probe full width periodically, and reopen immediately on a full step.
struct MosaicWidth {
  std::array<uint32_t, 8> used{};
  uint32_t samples = 0;
  void observe(uint32_t laid, uint32_t scheduled) {
    if (laid >= scheduled) {
      samples = 0;
      return;
    }
    used[samples++ % used.size()] = laid;
  }
  uint32_t rows(uint32_t scheduled, uint32_t predicted, float floor) const {
    if (samples < used.size() || samples % 32 == 0 || floor <= 0 || scheduled < 5) return scheduled;
    const uint32_t want = std::max(predicted, *std::max_element(used.begin(), used.end())) + 1;
    return std::min(scheduled, want <= 4 ? 4u : want <= 8 ? 8u : scheduled);
  }
};
} // namespace splash::model
