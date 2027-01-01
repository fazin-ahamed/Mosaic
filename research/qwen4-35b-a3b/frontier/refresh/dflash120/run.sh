#!/usr/bin/env bash
# One process per run. Respect the project guard and keep all logs.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../../../../.."
h=$PWD/research/qwen4-35b-a3b/budget45
m=${MSC_BUILD:-$HOME/Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc}
out=$PWD/artifacts/goal_loop/run-20261230-dflash120
tag=${1:?fresh tag}; shift
[[ $tag =~ ^[A-Za-z0-9_-]+$ && ! -e "$out/$tag" && ! -e "$out/$tag.log" ]] || exit 2
mkdir -p "$out"
b=${BUILD:-df120}
[[ $b =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
sensor=$(dirname "$(grep -l '^nvme$' /sys/class/hwmon/hwmon*/name |head -1)")
mode=smoke; ram=4
case "${1:-}" in
    build) shift; set -- "$h/build.py" "${@:-speculative}";;
    suite|generate) mode=full; ram=10; set -- "$d/session.py" "$@";;
esac
py=.venv-cu/bin/python; [[ -x "$py" ]] || py=.venv/bin/python
"$py" scripts/mosaic_local_run.py --profile "$mode" --host-cap-gib "$ram" --seconds 1800 --run-dir "$out/$tag" \
 --env HWMON="$sensor" --env MSC_BUILD="$m" --env BUDGET45_BUILD="build/$b" --env BUDGET45_EDGES=1 \
 --env LD_LIBRARY_PATH="$h/build/$b:$m/build/bin:/usr/local/cuda/lib64" --env BUDGET45_RAM=1 \
 --env MOSAIC_POOL_RESERVE=128 --env MOSAIC_POOL_ROWS=1 --env MOSAIC_PACKED_POOL=ring --env MOSAIC_KV=edges \
 --env MOSAIC_SINGLE_ROWS=1 --env NUMPY_MADVISE_HUGEPAGE=0 --env GGML_NO_BACKTRACE=1 --env MOSAIC_PLE=read \
 --env PYTHONPATH="$h:$h/../compact:$h/../wholemodel:$d/../publish/multicast" --env OPENBLAS_NUM_THREADS=1 \
 --env OMP_NUM_THREADS=1 --env MALLOC_ARENA_MAX=3 -- "$py" -B -u "$@" >"$out/$tag.log" 2>&1 || {
    tail -14 "$out/$tag/stderr.log" |cut -c1-250 || true
    grep -E 'stopped_reason|exit_code|guard|refused' "$out/$tag.log"|cut -c1-150 || true
    exit 1
}
tail -10 "$out/$tag/stdout.log"|cut -c1-240
