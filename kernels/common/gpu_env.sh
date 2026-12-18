#!/usr/bin/env bash
# Backbone of every run script: identifies the GPU and points the script at that GPU's own folder.
# Source it (do not execute):   . kernels/common/gpu_env.sh
#   in : GPU      nvidia-smi index of the GPU to use (default 0)
#        GPU_TAG  folder name to use instead of the one derived from the GPU name (optional)
#   out: GPU_NAME      name as nvidia-smi prints it, e.g. "NVIDIA GeForce RTX 5090"
#        GPU_TAG       short folder name derived from it: rtx5090, rtxpro6000, ...
#        GPU_MEM_MIB   total memory of the GPU
#        GPU_MEM_GB90  90 % of that memory in GB (default memory limit of the decode experiments)
#        GPU_DIR       kernels/gpus/<GPU_TAG>: everything that belongs to this GPU model only
#                      (config.sh with its tuned parameters, results, logs, scope captures)
# The code itself (kernels, benches, run scripts) is shared by all GPUs and takes what differs between GPUs
# (SM count, memory size) from the device at run time. $GPU_DIR/config.sh is sourced last, when it exists.
GPU="${GPU:-0}"
_ge_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"     # kernels/
IFS=, read -r GPU_NAME GPU_MEM_MIB < <(nvidia-smi -i "$GPU" --query-gpu=name,memory.total --format=csv,noheader,nounits)
GPU_NAME="$(echo "$GPU_NAME" | xargs)"; GPU_MEM_MIB="$(echo "$GPU_MEM_MIB" | xargs)"
if [ -z "$GPU_NAME" ] || [ -z "$GPU_MEM_MIB" ]; then echo "gpu_env: cannot read GPU $GPU from nvidia-smi" >&2; return 1 2>/dev/null || exit 1; fi
# tag = the words of the name up to the model number, without "NVIDIA" / "GeForce", in lower case
GPU_TAG="${GPU_TAG:-$(echo "$GPU_NAME" | tr 'A-Z' 'a-z' | awk '{o=""; for(i=1;i<=NF;i++){ if($i=="nvidia"||$i=="geforce") continue; o=o $i; if($i ~ /[0-9]/) break } print o}')}"
GPU_MEM_GB90="$(awk -v m="$GPU_MEM_MIB" 'BEGIN{printf "%.1f", m * 1.048576 / 1000 * 0.9}')"
GPU_DIR="$_ge_root/gpus/$GPU_TAG"; mkdir -p "$GPU_DIR"
if [ -f "$GPU_DIR/config.sh" ]; then source "$GPU_DIR/config.sh"; fi
