#!/usr/bin/env bash
# Persistent dev container for Megatron-LM + custom GEMM kernels.
#  - First run creates the container; later runs re-attach (built kernels survive).
#  - Megatron-LM (submodule) and kernels/ are bind-mounted from this repo, so all
#    source changes stay under git on the host. Data/checkpoints live outside the repo.
#
# Usage: scripts/run.sh                       # GPU 3 (default)
#        GPUS='"device=2"' NAME=easyhyum-megatron-gemm-g2 scripts/run.sh
# GPU index = host nvidia-smi index; inside the container it appears as cuda:0.
# To change GPUs or mounts, remove the container first: docker rm easyhyum-megatron-gemm
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${IMAGE:-easyhyum/megatron-custom-gemm}
NAME=${NAME:-easyhyum-megatron-gemm}
GPUS=${GPUS:-'"device=3"'}
DATA_DIR=${DATA_DIR:-$HOME/megatron/data}
CKPT_DIR=${CKPT_DIR:-$HOME/megatron/checkpoints}

if [ ! -e "$REPO_ROOT/Megatron-LM/.git" ]; then
  echo "Megatron-LM submodule is missing. Run: git submodule update --init" >&2
  exit 1
fi
mkdir -p "$DATA_DIR" "$CKPT_DIR" "$HOME/.cache/huggingface"

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "[run] attaching to existing container $NAME"
  docker start -ai "$NAME"
  exit 0
fi

# --cap-add SYS_ADMIN : ncu can read GPU performance counters
# --ipc=host          : shared memory for dataloader / NCCL
docker run --gpus "$GPUS" -it \
  --name "$NAME" \
  --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --cap-add SYS_ADMIN \
  -v "$REPO_ROOT/Megatron-LM":/workspace/Megatron-LM \
  -v "$REPO_ROOT/kernels":/workspace/kernels \
  -v "$REPO_ROOT/experiments":/workspace/experiments \
  -v "$DATA_DIR":/workspace/data \
  -v "$CKPT_DIR":/workspace/checkpoints \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
  "$IMAGE" bash
