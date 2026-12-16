#!/usr/bin/env bash
# Persistent dev container for Megatron-LM + custom GEMM kernels.
#  - First run creates the container; later runs re-attach (built kernels survive).
#  - Megatron-LM (submodule) and kernels/ are bind-mounted from this repo, so all
#    source changes stay under git on the host. Data/checkpoints live outside the repo.
#  - Hugging Face models are stored in the shared /data/models (MODEL_DIR), same path inside the container.
#
# Usage: scripts/run.sh                       # GPUs 0 and 1 (default)
#        GPUS='"device=1"' NAME=easyhyum-megatron-gemm-g1 scripts/run.sh
# GPU index = host nvidia-smi index; inside the container the chosen GPUs are numbered from cuda:0.
#
# Claude Code: conversations of this repo are shared with the host in both directions. The repo is
# also mounted at its host path (the start directory), because Claude files conversations by
# directory: run claude there, not in /workspace. Do not open one conversation on both sides at once.
# To change GPUs or mounts, remove the container first: docker rm easyhyum-megatron-gemm
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${IMAGE:-easyhyum/megatron-custom-gemm}
NAME=${NAME:-easyhyum-megatron-gemm}
GPUS=${GPUS:-'"device=0,1"'}
DATA_DIR=${DATA_DIR:-$HOME/megatron/data}
CKPT_DIR=${CKPT_DIR:-$HOME/megatron/checkpoints}
# Models downloaded from the Hugging Face Hub go to the machine-wide shared folder, not to the
# per-user ~/.cache/huggingface. Only the hub cache (model files) is redirected: the login token
# stays in ~/.cache/huggingface, so it is never written into the shared folder.
MODEL_DIR=${MODEL_DIR:-/data/models}
# The container's own Claude Code state (login, settings), kept outside the container so it
# survives docker rm. Created on first run.
CLAUDE_DIR=${CLAUDE_DIR:-$HOME/megatron/claude-easyhyum}
# The host's conversations and memory for this repo, shared with the container.
CLAUDE_KEY=$(printf '%s' "$REPO_ROOT" | sed 's/[^a-zA-Z0-9]/-/g')
HOST_PROJECT_DIR=${HOST_PROJECT_DIR:-$HOME/.claude/projects/$CLAUDE_KEY}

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
mkdir -p "$CLAUDE_DIR/.claude/projects/$CLAUDE_KEY" "$HOST_PROJECT_DIR"
chmod 700 "$CLAUDE_DIR/.claude"  # holds the login credentials
EXTRA+=(-v "$CLAUDE_DIR/.claude":/root/.claude -e CLAUDE_CONFIG_DIR=/root/.claude)
EXTRA+=(-v "$HOST_PROJECT_DIR":"/root/.claude/projects/$CLAUDE_KEY")
EXTRA+=(-v "$REPO_ROOT":"$REPO_ROOT" -w "$REPO_ROOT")
# The container runs as root and Claude writes conversations with mode 600, so the host user could
# not read them. Hand new files back to the host user every few seconds while the container runs.
EXTRA+=(-e SHARED_DIR="/root/.claude/projects/$CLAUDE_KEY" -e HOST_OWNER="$(id -u):$(id -g)")
# USB oscilloscope (Keysight DSOX1202A, /dev/usbtmc0, char device 180:0). The node is created inside
# the container instead of using --device, so the container also starts while the scope is off or
# unplugged, and works once it is connected.
EXTRA+=(--device-cgroup-rule 'c 180:0 rmw')
START='[ -e /dev/usbtmc0 ] || mknod -m 660 /dev/usbtmc0 c 180 0
(while :; do find "$SHARED_DIR" -uid 0 -exec chown -h "$HOST_OWNER" {} +; sleep 3; done) >/dev/null 2>&1 & exec bash'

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
  "$IMAGE" bash -c "$START"
