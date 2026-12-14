#!/bin/bash
# Builds spike_run from the flash_attn 2.7.4 kernel sources (../fa_trace/src, tracing off). CPU only, about 1.5 minutes.
cd "$(dirname "$0")"
[ -d ../fa_trace/src ] || ../fa_trace/make_src.sh || exit 1
nvcc -O3 -std=c++17 -arch=sm_120 --expt-relaxed-constexpr --use_fast_math -I../fa_trace/src \
  -I/opt/pytorch/pytorch/third_party/flash-attention/csrc/cutlass/include -I/usr/local/lib/python3.12/dist-packages/torch/include -I/usr/local/lib/python3.12/dist-packages/torch/include/torch/csrc/api/include \
  -DFLASHATTENTION_DISABLE_ALIBI -DFLASHATTENTION_DISABLE_SOFTCAP -DFLASHATTENTION_DISABLE_LOCAL spike.cu -o spike_run \
  -L/usr/local/lib/python3.12/dist-packages/torch/lib -lc10_cuda -lc10 -ltorch_cpu -Xlinker -rpath,/usr/local/lib/python3.12/dist-packages/torch/lib 2>&1 | grep -E 'error' -A3
ls -la spike_run
