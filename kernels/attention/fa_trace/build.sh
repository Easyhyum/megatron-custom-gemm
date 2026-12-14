#!/bin/bash
# usage: build.sh <output> [extra -D flags]   (trace fork of flash_attn 2.7.4 kernels, sm_120)
[ -d "$(dirname "$0")/src" ] || "$(dirname "$0")/make_src.sh" || exit 1
out=$1; shift
nvcc -O3 -std=c++17 -arch=sm_120 --expt-relaxed-constexpr --use_fast_math -Isrc -I/opt/pytorch/pytorch/third_party/flash-attention/csrc/cutlass/include -I/usr/local/lib/python3.12/dist-packages/torch/include -I/usr/local/lib/python3.12/dist-packages/torch/include/torch/csrc/api/include \
  -DFLASHATTENTION_DISABLE_ALIBI -DFLASHATTENTION_DISABLE_SOFTCAP -DFLASHATTENTION_DISABLE_LOCAL "$@" main.cu -o $out -L/usr/local/lib/python3.12/dist-packages/torch/lib -lc10_cuda -lc10 -ltorch_cpu -Xlinker -rpath,/usr/local/lib/python3.12/dist-packages/torch/lib 2>&1 | grep -v 'warning\|^\s*$\|\^\|note:' | head -30
