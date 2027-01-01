#!/bin/bash
set -eu
export BUDGET45_RAM=1
exec bash "$(dirname "$0")/run.sh" "$@"
