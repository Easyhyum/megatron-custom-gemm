#!/bin/bash
# All sizes of one kind (or of all three): ./run_all.sh <fwd|bwd|dec|all> [seconds=20] [burst_ms=4000] [gap_ms=2000]
#   Sizes come from kernels/gpus/<gpu>/attention/spike_check/sizes.txt when that file exists, else from sizes.txt. Before every size the script waits for Enter (set the scope, arm the trigger).
#   AUTO=1 runs without asking, pausing PAUSE seconds (default 5) between sizes. Other env as in run_one.sh.
cd "$(dirname "$0")"
want=${1:-all}; sec=${2:-20}; burst=${3:-4000}; gap=${4:-2000}
GPU=${GPU:-0}; . ../../common/gpu_env.sh || exit 1
sizes="$GPU_DIR/attention/spike_check/sizes.txt"; [ -f "$sizes" ] || sizes=sizes.txt; echo "sizes: $sizes"
GPU=$GPU ./check_gpu.sh || exit 1
grep -v '^\s*#' "$sizes" | grep -v '^\s*$' | while read kind B S; do
  [ "$want" != "all" ] && [ "$want" != "$kind" ] && continue
  if [ "${AUTO:-0}" = "1" ]; then sleep ${PAUSE:-5}
  else echo; read -p ">>> next: $kind  B=$B  S=$S   [Enter = run, s = skip, q = quit] " a < /dev/tty; [ "$a" = "q" ] && break; [ "$a" = "s" ] && continue; fi
  ./run_one.sh $kind $B $S $sec $burst $gap || { echo "stopped (GPU busy or run failed)"; break; }
done
