#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
h=$PWD/research/qwen4-35b-a3b
d=$h/spec
o=$PWD/artifacts/goal_loop/run-20270101-native
if [[ ${1:-} == apple-* ]]; then o=$PWD/artifacts/goal_loop/run-20270101-apple; fi
if [[ ${1:-} == overlap-* ]]; then o=$PWD/artifacts/goal_loop/run-20270101-overlap; fi
if [[ ${1:-} == release-* ]]; then o=$PWD/artifacts/goal_loop/run-20270101-release; fi
if [[ ${1:-} == q8* ]]; then o=$PWD/artifacts/goal_loop/run-20270102-cache-lab; fi
if [[ ${1:-} == adaptive* ]]; then o=$PWD/artifacts/goal_loop/run-20270102-auto; fi
if [[ ${1:-} == elastic* ]]; then o=$PWD/artifacts/goal_loop/run-20270102-elastic; fi
if [[ ${1:-} == width-* ]]; then o=$PWD/artifacts/goal_loop/run-20270102-width; fi
if [[ ${1:-} == four-* ]]; then o=$PWD/artifacts/goal_loop/run-20270102-verify4; fi
py=.venv-cu/bin/python
[[ -x $py ]] || py=.venv/bin/python
tag=${1:?fresh run name}; shift
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && ! -e "$o/$tag" && ! -e "$o/$tag.log" ]] || exit 2
[[ -z "$(systemctl --user list-units 'mosaic-worker-*' --no-legend)" ]] || exit 3
profile=smoke; ram=4
case "$1" in
  bench_pages) set -- "$h/multicast/mlx-test/venv/bin/python" -B -u "$d/bench_pages.py" ;;
  check_ane_export)
    set -- "$(command -v uv)" run --no-project --isolated --python "$h/multicast/mlx-test/venv/bin/python" \
      --with coremltools==9.0 --with numpy==1.26.4 python -B -u "$d/check_ane_export.py" ;;
  mlx-test)
    shift
    [[ $1 =~ ^test_[a-z_]+\.py$ ]] || exit 2
    file=$h/frontier/refresh/publish/mlx/$1; shift
    set -- "$h/multicast/mlx-test/venv/bin/python" -B -u "$file" "$@" ;;
  app) shift; set -- cargo "$@" --manifest-path studio/Cargo.toml --target-dir studio/target --locked --offline -j 1 ;;
  draft_top) set -- "$py" -B -u "$d/draft_top.py" ;;
  packed_draft) set -- "$py" -B -u "$d/packed_draft.py" ;;
  build|wide|audit|check_app|check_weft|check_relay|tests|native_test|package_native|measure|verify_long|cuda_cache|lowmem|profile_gpu|replay_cache) action=$1; shift; set -- "$py" -B -u "$d/$action.py" "$@" ;;
  --compact) shift; ram=10; set -- "$d/worker.sh" --paged "$@" ;;
  --four)
    [[ $tag == four-* ]] || exit 2
    shift
    ram=6
    set -- env MOSAIC_PACKED_DRAFT=1 MOSAIC_AUTO_CACHE=1 MOSAIC_AUTO_WIDTH=1 \
      MOSAIC_STUDIO_SESSION=1 MOSAIC_EXPERT_AIO=1 MOSAIC_VRAM_MIB=4096 \
      "$d/worker.sh" --shared 8192 bench --packed-draft "$@" ;;
  measure_bpw|traffic) set -- "$d/worker.sh" --paged 131072 "$@" ;;
  bench|check_chat|--paged|--pipeline|--shared) profile=full; ram=10; set -- "$d/worker.sh" "$@" ;;
  *) exit 2 ;;
esac
if [[ $tag == q8* ]]; then ram=4; fi
if [[ $tag == adaptive* || $tag == elastic* ]]; then ram=6; fi
"$py" scripts/mosaic_local_run.py --profile "$profile" --host-cap-gib "$ram" --seconds 1200 \
 --run-dir "$o/$tag" --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 \
 --env MKL_NUM_THREADS=1 --env PYTHONDONTWRITEBYTECODE=1 -- "$@" >"$o/$tag.log" 2>&1 || {
    tail -12 "$o/$tag/stderr.log" 2>/dev/null || tail -5 "$o/$tag.log"
    grep -E 'stopped_reason|exit_code|refused' "$o/$tag.log" |cut -c1-120 || :
    exit 1
}
tail -4 "$o/$tag/stdout.log" | cut -c1-240
grep -E 'exit_code|stopped_reason|cgroup_swap_peak_bytes|cgroup_memory_peak_gib' "$o/$tag/supervisor.json"
