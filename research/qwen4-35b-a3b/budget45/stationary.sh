#!/bin/bash
# Use the opt-in CUDA single-token kernels and pool only calibrated runs.
exec bash "$(dirname "$0")/dense.sh" --stationary "$@"
