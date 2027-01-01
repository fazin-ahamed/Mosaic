#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
src=$here/.native/splash-iq1-v2
action=${1:-plan}
if [[ $# -gt 0 ]]; then shift; fi
unset MOSAIC_IQ1_SERIAL MOSAIC_IQ1_FAST MOSAIC_IQ1_TRIM PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 SPLASH_DATA_DIR="$here/.native/data"
case "$action" in
  plan) exec python3 "$here/checkpoint.py" ;;
  build|download|verify|bench|serve) ;;
  *) echo "Use iq1 plan, build, download, verify, bench or serve." >&2; exit 2 ;;
esac
[[ $(uname -sm) == 'Darwin arm64' ]] || { echo 'Native Metal requires an Apple silicon Mac.' >&2; exit 1; }
if [[ $action == build ]]; then
    for py in python3.13 python3.12 python3.14 python3; do
        if "$py" -c 'import sys; assert (3,12) <= sys.version_info[:2] < (3,15)' 2>/dev/null; then
            "$py" "$here/bootstrap.py"
            cd "$src"
            make platform-check
            make install-environment
            make -j4 all
            build/splash device-check
            xcrun -sdk macosx clang++ -std=c++20 -O2 -x objective-c++ -fobjc-arc -Iruntime \
                "$here/test_fast.cpp" -framework Foundation -framework Metal -o build/mosaic-check
            build/mosaic-check
            shasum -a 256 build/splash build/splash.metallib > build/mosaic-verified.sha256
            exit 0
        fi
    done
    echo 'Install Python 3.12 to 3.14.' >&2; exit 1
fi
[[ -x "$src/build/splash" && -x "$src/.venv/bin/python" ]] || {
    echo 'Run bash mosaic.sh iq1 build first.' >&2; exit 1;
}
export PYTHONPATH="$src"
if [[ $action == bench || $action == serve ]]; then
    (cd "$src" && shasum -a 256 -c build/mosaic-verified.sha256 > /dev/null) || {
        echo 'Run bash mosaic.sh iq1 build to check the native engine and Metal kernels.' >&2; exit 1;
    }
fi
if [[ $action == bench && $# -eq 0 ]]; then
    set -- diagnostics/iq1-128k.jsonl "iq1-$(date +%Y%m%d-%H%M%S)" --repeats 2
    echo "Writing the paired 128K benchmark to $2"
fi
exec "$src/.venv/bin/python" "$here/native.py" "$action" "$@"
