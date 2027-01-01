#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case ${1:-mac} in
 mac) extra=server ;;
 cpu|cuda12|cuda13) extra="server,$1";;
 *) echo 'Use mac, cuda12, cuda13 or cpu';exit 2;;
esac
python3 -c 'import sys;sys.exit(0 if sys.version_info >= (3,11) else "Use Python 3.11 or newer")'
python3 -m venv .venv
.venv/bin/python -m pip install "mlx==0.32.5" "mlx-lm[$extra] @ git+https://github.com/ml-explore/mlx-lm.git@c99e51b51c2914022b053df4c9dab71de7cfe123"
.venv/bin/python test_rows.py
printf "%s\n" "${1:-mac}" > .venv/.mosaic-backend
