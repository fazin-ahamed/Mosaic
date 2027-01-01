#!/bin/bash
# Use the fused single-token path with the same placement and vision defaults.
exec bash "$(dirname "$0")/dense.sh" --overlap "$@"
