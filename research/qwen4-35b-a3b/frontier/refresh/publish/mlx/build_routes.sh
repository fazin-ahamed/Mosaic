#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -sm) == 'Darwin arm64' && $(cat .venv/.mosaic-backend) == mac ]] || { echo 'Build the native Mac MLX environment first' >&2; exit 1; }
export PATH="$PWD/.venv/bin:$PATH"
python -m pip install 'nanobind==3.1.0' 'cmake>=3.27'
cmake -S routes -B .venv/routes -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PWD/.venv/bin/python" -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$PWD"
cmake --build .venv/routes --parallel 2
