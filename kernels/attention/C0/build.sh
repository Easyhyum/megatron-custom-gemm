#!/bin/bash
# Builds bench_base (original flash_attn 2.7.4 sources, read in place), bench_c0a (src_a) and bench_c0b (src_b). CPU only, about 1 minute.
cd "$(dirname "$0")"
[ -d src_a ] && [ -d src_b ] || ./make_src.sh || exit 1
ORIG=/opt/pytorch/pytorch/third_party/flash-attention/csrc/flash_attn/src
b() { nvcc -O3 -std=c++17 -arch=sm_120 --expt-relaxed-constexpr --use_fast_math -I$1 \
  -I/opt/pytorch/pytorch/third_party/flash-attention/csrc/cutlass/include -I/usr/local/lib/python3.12/dist-packages/torch/include -I/usr/local/lib/python3.12/dist-packages/torch/include/torch/csrc/api/include \
  -DFLASHATTENTION_DISABLE_ALIBI -DFLASHATTENTION_DISABLE_SOFTCAP -DFLASHATTENTION_DISABLE_LOCAL bench.cu -o $2 \
  -L/usr/local/lib/python3.12/dist-packages/torch/lib -lc10_cuda -lc10 -ltorch_cpu -Xlinker -rpath,/usr/local/lib/python3.12/dist-packages/torch/lib 2>&1 | grep -E 'error' -A3; }
b $ORIG bench_base & b src_a bench_c0a & b src_b bench_c0b & wait
ls -la bench_base bench_c0a bench_c0b
