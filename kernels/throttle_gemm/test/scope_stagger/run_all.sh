#!/usr/bin/env bash
# Runs the four configurations one after the other with the same arguments, then prints the comparison.
# usage: run_all.sh [op|all] [single|burst|freq|all]      (same arguments and environment as <config>/run.sh)
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for cfg in base g2s3_s2r base_sm g2s3_s2r_sm; do
  echo "=== $cfg ==="
  "$T/$cfg/run.sh" "$@"
done
source "$T/../../../common/gpu_env.sh"
python3 "$T/summarize.py" "$GPU_DIR/throttle_gemm/scope_stagger"
