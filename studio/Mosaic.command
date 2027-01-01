#!/bin/sh
export PATH="/opt/homebrew/bin:$HOME/.cargo/bin:$PATH"
exec python3 "$(dirname "$0")/native.py" "$@"
