#!/usr/bin/env bash
# Build the dev image. Megatron dependencies are installed from the exact commit
# the Megatron-LM submodule points to, so image and mounted source always match.
#
# Usage: scripts/build.sh
#        BASE_IMAGE=nvcr.io/nvidia/pytorch:26.05-py3 CUTLASS_REF=<tag> scripts/build.sh
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${IMAGE:-easyhyum/megatron-custom-gemm}
BASE_IMAGE=${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.04-py3}   # host CUDA 13.2 -> 26.03~26.05
CUTLASS_REF=${CUTLASS_REF:-main}                              # pin to a tag verified with this CUDA
MCORE_EXTRAS=${MCORE_EXTRAS:-training}
BUILD_JOBS=${BUILD_JOBS:-4}                                   # parallel compile jobs, 1-4
if [ "$BUILD_JOBS" -lt 1 ] || [ "$BUILD_JOBS" -gt 4 ]; then echo "BUILD_JOBS must be 1-4" >&2; exit 1; fi

SUB="$REPO_ROOT/Megatron-LM"
if [ ! -e "$SUB/.git" ]; then
  echo "Megatron-LM submodule is missing. Run: git submodule update --init" >&2
  exit 1
fi
MEGATRON_REPO=$(git -C "$SUB" config --get remote.origin.url)
MEGATRON_REF=$(git -C "$SUB" rev-parse HEAD)
# The image clones Megatron from the remote, so the commit must be pushed first.
if [ -z "$(git -C "$SUB" branch -r --contains "$MEGATRON_REF" 2>/dev/null)" ]; then
  echo "Megatron-LM commit $MEGATRON_REF is not on the remote. Push it first:" >&2
  echo "  git -C Megatron-LM push origin HEAD" >&2
  exit 1
fi
if ! git -C "$SUB" diff --quiet; then
  echo "[build] note: Megatron-LM has uncommitted changes; the image installs deps from $MEGATRON_REF"
fi

echo "[build] base=$BASE_IMAGE megatron=$MEGATRON_REPO@$MEGATRON_REF cutlass=$CUTLASS_REF"
docker build \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg MEGATRON_REPO="$MEGATRON_REPO" \
  --build-arg MEGATRON_REF="$MEGATRON_REF" \
  --build-arg CUTLASS_REF="$CUTLASS_REF" \
  --build-arg MCORE_EXTRAS="$MCORE_EXTRAS" \
  --build-arg BUILD_JOBS="$BUILD_JOBS" \
  --label megatron.ref="$MEGATRON_REF" \
  --label repo.commit="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo none)" \
  -t "$IMAGE" "$REPO_ROOT/docker"
