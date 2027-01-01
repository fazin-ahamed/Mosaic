#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == iq1 ]]; then shift; exec bash iq1/run.sh bench "$@"; fi
[[ $(uname -sm) == "Darwin arm64" ]] || { echo 'Use a native Apple silicon terminal.' >&2; exit 1; }
if [[ ! -e mlx/.venv ]]; then bash mosaic.sh mlx16 build; fi
[[ -f mlx/.venv/.mosaic-backend && $(cat mlx/.venv/.mosaic-backend) == mac ]] || {
    echo 'Use a fresh directory with the Mac environment.' >&2; exit 1;
}
mlx/.venv/bin/python -c 'import mlx.core as mx; assert mx.metal.is_available(), "Metal unavailable"'
case ${1:-standard} in
  m4) shift; exec mlx/.venv/bin/python mlx/m4_bench.py "$@" ;;
  pages4) export MOSAIC_TEST=duplex4 MOSAIC_PAGE_BENCH=1 ;;
  combined) export MOSAIC_TEST=duplex4 MOSAIC_PAGE_BENCH=1 MOSAIC_COMBINED=1 MOSAIC_MLX_ROUTE4=1
            export BOUNDED_SLOTS=${BOUNDED_SLOTS:-16} ;;
  standard|stationary|stationary-ane|direct|direct8|bounded|cache4|pipeline|duplex4|window) export MOSAIC_TEST=${1:-standard} ;;
  *) echo "Use bash benchmark-mac.sh [stationary|stationary-ane|window|pipeline|duplex4|pages4|combined|cache4|bounded|direct|direct8]" >&2; exit 2 ;;
esac
if [[ $MOSAIC_TEST == cache4 || $MOSAIC_TEST == pipeline || $MOSAIC_TEST == duplex4 || $MOSAIC_TEST == window ]]; then
    xcrun clang -fblocks -O3 -dynamiclib mlx/fill.c -o mlx/fill.dylib
fi
exec mlx/.venv/bin/python mlx/compare.py
