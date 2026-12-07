#!/usr/bin/env bash
# Run once inside a new container (and again after changing kernel C++/CUDA code).
# All compiles stay at <= 4 jobs (MAX_JOBS / MAKEFLAGS are set in the image).
set -euo pipefail

echo "[dev_setup] MAX_JOBS=$MAX_JOBS MAKEFLAGS=$MAKEFLAGS"

# 1) Megatron C++ dataset helpers, built into the mounted host checkout
if [ -f /workspace/Megatron-LM/megatron/core/datasets/Makefile ]; then
  make -C /workspace/Megatron-LM/megatron/core/datasets -j4
fi

# 2) Custom GEMM extension (editable: Python edits apply immediately,
#    C++/CUDA edits need this step again)
if [ -f /workspace/kernels/custom_gemm/setup.py ]; then
  cd /workspace/kernels/custom_gemm
  MAX_JOBS=4 pip install --no-build-isolation -e . -v
  python -c "import custom_gemm; custom_gemm.self_test()"
fi
