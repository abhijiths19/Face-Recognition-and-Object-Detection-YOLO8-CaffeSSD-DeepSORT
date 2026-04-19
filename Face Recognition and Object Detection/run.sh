#!/bin/bash
# Launcher — sets threading env vars before Python starts (required for macOS + PyTorch + transformers)
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$(dirname "$0")"
exec python3 main.py "$@"
