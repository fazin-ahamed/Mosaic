#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$PWD/research/qwen4-35b-a3b/zup
o=$PWD/artifacts/goal_loop/run-20270101-zup
py=.venv-cu/bin/python
[[ -x $py ]] || py=.venv/bin/python
tag=${1:?fresh run name}; shift
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && ! -e "$o/$tag" && ! -e "$o/$tag.log" ]] || exit 2
[[ -z "$(systemctl --user list-units 'mosaic-worker-*' --no-legend)" ]] || exit 3
profile=smoke; ram=4; extra=()
case "$1" in
  studio-live)
    # The application owns its own mosaic_local_run.py scope and checks the
    # live desktop budgets again after verifying the model.
    a="$o/$tag"
    test -x studio/target/release/mosaic-studio
    mkdir -m700 "$a"
    sha256sum studio/target/release/mosaic-studio studio/msc.sha256 > "$a/build.sha256"
    nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_memory \
      --format=csv,noheader,nounits -l 1 > >(grep -F '/studio/runtime/linux-sm86-zup-v2/llama-server,' > "$a/gpu.log") &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" || true' EXIT
    MOSAIC_HOME="$a" ./studio/Mosaic --benchmark research/qwen4-35b-a3b/frontier/refresh/exact93 \
      > "$a/app.log" 2>&1 || { tail -5 "$a/app.log"; exit 1; }
    sha256sum --check --quiet "$a/build.sha256"
    tail -1 "$a/app.log"
    exit 0
    ;;
  long)
    profile=full; ram=10
    r=$PWD/research/qwen4-35b-a3b/frontier/refresh
    bundle=$PWD/studio/runtime/linux-sm86-zup-v2
    prefix=$PWD/artifacts/goal_loop/run-20261230-long100/prefix
    m=${MSC_BUILD:-$HOME/Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc}
    (cd "$bundle" && sha256sum -c "$d/../../../studio/msc.sha256" --quiet)
    grep -q '"count": 130048,' "$prefix/prefix.json"
    test -s "$prefix/key.txt" && test "$(stat -c %s "$prefix/prefix-130048.bin")" = 1308898464 || exit 4
    set -- env MSC_BUILD="$m" W="$(realpath "$r"/exact93/*00002-of*.gguf)" RING_LIB="$bundle/libllama.so.1" \
      GEOMETRY=22x19 LONG_STATE="$prefix" LONG_SUITE=1 LONG_CODE=1 PACE_UPLOAD=1 GGML_NO_BACKTRACE=1 \
      MOSAIC_PLE_AHEAD=1 MOSAIC_PLE_CACHE=segmented8 MOSAIC_ROOT_TILE=1 MOSAIC_ROOT_KEEP=1 \
      MOSAIC_ROOT_OVERLAP=1 MOSAIC_ROOT_BATCH_LOAD=1 MOSAIC_FUSED_PREP=1 MOSAIC_DENSE=1 \
      MOSAIC_Q8_ROWS=1 MOSAIC_HC_PREP=1 MOSAIC_HC_POST=1 MOSAIC_DIRECT_INDEX=1 \
      "$py" -B -u "$r/expert8200/model.py" "$bundle/libggml-cuda.so.1"
    ;;
  restore.py|ora-check)
    h="$d/../budget45"
    m=${MSC_BUILD:-$HOME/Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc}
    sensor=$(dirname "$(grep -l '^nvme$' /sys/class/hwmon/hwmon*/name | head -1)")
    profile=full; ram=6
    if [[ $1 == ora-check ]]; then
      ram=10
      set -- "$py" -u -B "$d/../ora/measure.py" prior --placement placementBuild3 --check
    fi
    extra=(--env HWMON="$sensor" --env MSC_BUILD="$m" --env BUDGET45_BUILD=build/df120 --env BUDGET45_EDGES=1
      --env LD_LIBRARY_PATH="$h/build/df120:$m/build/bin:/usr/local/cuda/lib64" --env BUDGET45_RAM=1
      --env MOSAIC_POOL_RESERVE=128 --env MOSAIC_POOL_ROWS=1 --env MOSAIC_PACKED_POOL=ring --env MOSAIC_KV=edges
      --env MOSAIC_SINGLE_ROWS=1 --env NUMPY_MADVISE_HUGEPAGE=0 --env GGML_NO_BACKTRACE=1 --env MOSAIC_PLE=read
      --env PYTHONPATH="$h:$h/../compact:$h/../wholemodel:$h/../frontier/refresh/publish/multicast" --env MALLOC_ARENA_MAX=3)
    ;;
  studio) shift; set -- cargo "$@" --manifest-path studio/Cargo.toml --target-dir studio/target --locked --offline -j 1 ;;
esac
if [[ $1 == *.py ]]; then script=$1; shift; set -- "$py" -u -B "$d/$script" "$@"; fi
"$py" scripts/mosaic_local_run.py --profile "$profile" --host-cap-gib "$ram" --seconds 1200 "${extra[@]}" \
  --run-dir "$o/$tag" --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --env PYTHONDONTWRITEBYTECODE=1 -- "$@" >"$o/$tag.log" 2>&1 || {
  tail -14 "$o/$tag/stderr.log" 2>/dev/null || tail -6 "$o/$tag.log"; exit 1; }
tail -5 "$o/$tag/stdout.log" | cut -c1-200
grep -E 'exit_code|stopped_reason|cgroup_swap_peak_bytes|cgroup_memory_peak_gib' "$o/$tag/supervisor.json"
