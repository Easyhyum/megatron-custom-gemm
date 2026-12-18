#!/usr/bin/env bash
# Runs the three kernels one after the other with the same arguments, then prints the throughput comparison.
# usage: run_all.sh [single|burst|align|clock|all]      (same arguments and environment as <config>/run.sh)
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for cfg in as_is scatter_1kb ab_blocks; do
  echo "=== $cfg ==="
  "$T/$cfg/run.sh" "$@"
done
source "$T/../../../common/gpu_env.sh"
python3 "$T/summarize.py" "$GPU_DIR/throttle_gemm/scope_wave_align"
