#!/bin/bash
# Run the separately built CUDA kernels without replacing the original libraries.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
export BUDGET45_BUILD=build/council
study=$here/../../../artifacts/goal_loop/run-20261228-council
mode=${2:?expected a log tag and a mode}
guided=0
prior=0
projector=0
for arg in "$@"; do
    case "$arg" in
        --answer-mode|--answer-mode=*) guided=1 ;;
        --placement-prior|--placement-prior=*) prior=1 ;;
        --mmproj|--mmproj=*) projector=1 ;;
    esac
done
if [[ $mode == generate && $guided == 1 ]]; then
    set -- "$@" --full-routes
    if [[ $prior == 0 ]]; then
        set -- "$@" --placement-prior "$study/residency/final/priors.npz"
    fi
elif [[ $mode == vision && $projector == 0 ]]; then
    set -- "$@" --mmproj "$study/vision/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
fi
exec bash "$here/fast.sh" "$@"
