#!/usr/bin/env bash
# Persistent dev container for Megatron-LM + custom GEMM kernels.
#  - First run creates the container; later runs re-attach (built kernels survive).
#  - Megatron-LM (submodule) and kernels/ are bind-mounted from this repo, so all
#    source changes stay under git on the host. Data/checkpoints live outside the repo.
#  - Hugging Face models are stored in the shared /data/models (MODEL_DIR), same path inside the container.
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
# Models downloaded from the Hugging Face Hub go to the machine-wide shared folder, not to the
# per-user ~/.cache/huggingface. Only the hub cache (model files) is redirected: the login token
# stays in ~/.cache/huggingface, so it is never written into the shared folder.
MODEL_DIR=${MODEL_DIR:-/data/models}
# Personal Claude Code state (sessions, memory, login) kept outside the container and outside
# the host's own ~/.claude. Mounted only if the folder exists.
CLAUDE_DIR=${CLAUDE_DIR:-$HOME/megatron/claude-easyhyum}

if [ ! -e "$REPO_ROOT/Megatron-LM/.git" ]; then
  echo "Megatron-LM submodule is missing. Run: git submodule update --init" >&2
  exit 1
fi
mkdir -p "$DATA_DIR" "$CKPT_DIR" "$HOME/.cache/huggingface"
if [ ! -d "$MODEL_DIR" ] || [ ! -w "$MODEL_DIR" ]; then
  echo "model folder $MODEL_DIR is missing or not writable (set MODEL_DIR=... to use another one)" >&2
  exit 1
fi
EXTRA=()
# repo metadata, so git works inside the container (Megatron-LM is a submodule: its gitdir is ../.git/modules)
EXTRA+=(-v "$REPO_ROOT/.git":/workspace/.git)
if [ -d "$CLAUDE_DIR/.claude" ]; then
  EXTRA+=(-v "$CLAUDE_DIR/.claude":/root/.claude -e CLAUDE_CONFIG_DIR=/root/.claude)
fi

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
  -v "$MODEL_DIR":/data/models \
  -e HF_HUB_CACHE=/data/models \
  "${EXTRA[@]}" \
  "$IMAGE" bash
