#!/bin/bash
# Opt in to DFlash2. The batched verifier requires an explicit --block-verify.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
export BUDGET45_BUILD=build/math100_archive
tag=${1:?expected a fresh run tag}
shift
if [[ ${1:-} != generate ]]; then echo "usage: $0 TAG generate --prompt TEXT [options]" >&2; exit 2; fi
shift
guided=0
prior=0
margin=0
for arg in "$@"; do
    case "$arg" in
        --answer-mode|--answer-mode=*) guided=1 ;;
        --placement-prior|--placement-prior=*) prior=1 ;;
        --block-verify) margin=0.15 ;;
    esac
done
if (( guided )); then
    if (( !prior )); then
        set -- "$@" --placement-prior "$here/../../../artifacts/goal_loop/run-20261228-council/residency/final/priors.npz"
    fi
    set -- "$@" --pool-slots
fi
exec bash "$here/fast.sh" "$tag" generate --full-routes --dry 0 --speculate 3 --draft-margin "$margin" "$@"
