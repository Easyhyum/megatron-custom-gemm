#!/usr/bin/env bash
# Regenerates the diffs between the CUTLASS originals (copied to include/throttled/original/)
# and the throttle_gemm forks. Run after editing a fork.
#   scripts/diff_original.sh           write include/throttled/original/*.diff and print a summary
#   scripts/diff_original.sh --check   also verify the copies still match the installed CUTLASS
set -euo pipefail
ARG="${1:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; D="$ROOT/include/throttled"
CUTLASS="${CUTLASS_PATH:-/opt/cutlass}/include/cutlass"
pairs=( "mma_multistage.h mma_multistage_throttled.h gemm/threadblock/mma_multistage.h"
        "gemm.h gemm_kernel_throttled.h gemm/kernel/gemm.h" )
for p in "${pairs[@]}"; do
  set -- $p
  diff -u --label "cutlass/$3" --label "throttled/$2" "$D/original/$1" "$D/$2" > "$D/original/${2%.h}.diff" || true
  add=$(grep -c '^+[^+]' "$D/original/${2%.h}.diff" || true); del=$(grep -c '^-[^-]' "$D/original/${2%.h}.diff" || true)
  printf '%-32s +%-4s -%-4s  %s\n' "$2" "$add" "$del" "include/throttled/original/${2%.h}.diff"
done
if [ "${ARG:-}" = --check ]; then
  for p in "${pairs[@]}"; do set -- $p; cmp -s "$D/original/$1" "$CUTLASS/$3" && echo "original/$1 matches $CUTLASS/$3" || echo "original/$1 DIFFERS from $CUTLASS/$3"; done
fi
