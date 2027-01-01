#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
D=$PWD/research/qwen4-35b-a3b/budget45
T=$PWD/artifacts/goal_loop/run-20261227-live45
B=${MSC_BUILD:-$HOME/Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc}
host=8
extra=(--env GGML_CUDA_DISABLE_GRAPHS=1)
if [[ ${BUDGET45_RAM:-} == 1 ]]; then
    T=$PWD/artifacts/goal_loop/run-20261227-fast45
    host=10
    extra=(--env MOSAIC_POOL_RESERVE=128 --env MOSAIC_POOL_ROWS=1 --env MOSAIC_PACKED_POOL=decode)
    for arg in "$@"; do
        if [[ $arg == --window || $arg == --window=* ]]; then
            T=$PWD/artifacts/goal_loop/run-20261227-fast128
            # A long prompt allocates two 160 MiB NumPy arrays. Fault
            # ordinary pages instead of compacting fragmented desktop RAM.
            extra+=(--env MOSAIC_SINGLE_ROWS=1 --env NUMPY_MADVISE_HUGEPAGE=0)
            break
        fi
    done
fi
tag=${1:?fresh log tag}
shift
[[ $tag =~ ^[A-Za-z0-9_-]+$ && ! -e "$T/$tag" ]] || exit 2
sensor=$(dirname "$(grep -l '^nvme$' /sys/class/hwmon/hwmon*/name|head -1)")
exec .venv/bin/python scripts/mosaic_local_run.py --profile full --seconds 3500 --host-cap-gib "$host" \
 --run-dir "$T/$tag" --env HWMON="$sensor" --env MSC_BUILD="$B" \
 --env BUDGET45_BUILD="${BUDGET45_BUILD:-build}" --env LD_LIBRARY_PATH="$D/${BUDGET45_BUILD:-build}:$B/build/bin:/usr/local/cuda/lib64" \
 "${extra[@]}" --env GGML_NO_BACKTRACE=1 --env MOSAIC_PLE=read \
 --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 --env MALLOC_ARENA_MAX=3 \
 -- "$PWD/.venv/bin/python" -B -u "$D/live.py" "$@"
