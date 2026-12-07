#!/usr/bin/env bash
# Run inside the container: checks that every linear GEMM goes through custom_gemm.
# CUSTOM_GEMM=0 -> cuBLAS baseline,  CUSTOM_GEMM_CHECK=1 -> compare against cuBLAS
set -euo pipefail
cd /workspace/Megatron-LM

CUSTOM_GEMM_LOG=${CUSTOM_GEMM_LOG:-1} torchrun --nproc_per_node=1 pretrain_gpt.py \
  --num-layers 4 --hidden-size 2048 --ffn-hidden-size 8192 --num-attention-heads 16 \
  --seq-length 2048 --max-position-embeddings 2048 \
  --micro-batch-size 2 --global-batch-size 8 --train-iters 20 \
  --lr 1e-4 --bf16 --mock-data --tokenizer-type NullTokenizer --vocab-size 32000 \
  --transformer-impl local --no-gradient-accumulation-fusion --disable-bias-linear \
  --log-interval 1 "$@"
