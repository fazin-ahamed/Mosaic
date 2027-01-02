#!/usr/bin/env bash
# Called only inside mosaic_local_run.py, which supplies the enforced envelope.
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${H2_OUTPUT_DIR:?}" "${H2_HOST_ENVELOPE_GIB:?}"
h=$PWD/research/qwen4-35b-a3b
r=$h/frontier/refresh
export MSC_BUILD="${MSC_BUILD:-$HOME/Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc}"
export BUDGET45_BUILD=build/df120 BUDGET45_EDGES=1 BUDGET45_RAM=1
export HWMON="$(dirname "$(grep -l '^nvme$' /sys/class/hwmon/hwmon*/name | head -1)")"
test -f "$HWMON/temp2_input"
export PYTHONPATH="$r/dflash120:$h/budget45:$h/compact:$h/wholemodel:$r/publish/multicast"
export LD_LIBRARY_PATH="$h/budget45/build/df120:$MSC_BUILD/build/bin:/usr/local/cuda/lib64"
unset MOSAIC_PAGED MOSAIC_VERIFIER
if [[ $1 == --paged || $1 == --pipeline || $1 == --shared ]]; then
    [[ $2 == 8192 || $2 == 131072 ]] || exit 2
    export MOSAIC_PAGED=$2
    if [[ $1 == --shared ]]; then
        export MOSAIC_VERIFIER=2 MOSAIC_DIRECT_INDEX=1
        export LD_LIBRARY_PATH="$PWD/artifacts/goal_loop/run-20270101-native/gpu1/work:$LD_LIBRARY_PATH"
        if [[ ${MOSAIC_WIDE:-} == 1 ]]; then
            export LD_LIBRARY_PATH="$PWD/artifacts/goal_loop/run-20270102-width/width-build21/work:$LD_LIBRARY_PATH"
        fi
    elif [[ $1 == --pipeline ]]; then
        [[ $2 == 131072 ]] || exit 2
        export MOSAIC_VERIFIER=1 MOSAIC_DIRECT_INDEX=1
        export LD_LIBRARY_PATH="$PWD/artifacts/goal_loop/run-20270101-verifier/gpu2/work:$LD_LIBRARY_PATH"
    else
        export LD_LIBRARY_PATH="$PWD/artifacts/goal_loop/run-20270101-spec128/gpu/work:$LD_LIBRARY_PATH"
    fi
    shift 2
fi
export MOSAIC_POOL_RESERVE=128 MOSAIC_POOL_ROWS=1 MOSAIC_PACKED_POOL=ring MOSAIC_KV=edges
export MOSAIC_SINGLE_ROWS=1 MOSAIC_PLE=read NUMPY_MADVISE_HUGEPAGE=0 GGML_NO_BACKTRACE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=3
py=.venv-cu/bin/python
[[ -x $py ]] || py=.venv/bin/python
if [[ $1 == split_cycle ]]; then exec "$py" -B -u "$h/spec/split_cycle.py"; fi
if [[ $1 == record_width ]]; then shift; exec "$py" -B -u "$h/spec/record_width.py" "$@"; fi
if [[ $1 == check_chat ]]; then exec "$py" -B -u "$h/spec/check_chat.py"; fi
if [[ $1 == check_mixed ]]; then exec "$py" -B -u "$h/spec/check_mixed.py"; fi
if [[ $1 == compare_width ]]; then exec "$py" -B -u "$h/spec/compare_width.py"; fi
if [[ $1 == check_trim ]]; then exec "$py" -B -u "$h/spec/check_trim.py"; fi
if [[ $1 == check_shadow ]]; then exec "$py" -B -u "$h/spec/check_shadow.py"; fi
if [[ $1 == traffic ]]; then exec "$py" -B -u "$h/spec/traffic.py"; fi
if [[ $1 == measure_bpw ]]; then exec "$py" -B -u "$h/spec/measure_bpw.py"; fi
exec "$py" -B -u "$h/spec/worker.py" "$@"
