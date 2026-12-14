#!/bin/bash
# All sizes of one kind (or of all three): ./run_all.sh <fwd|bwd|dec|all> [seconds=20] [burst_ms=50] [gap_ms=50]
#   Sizes come from sizes.txt. Before every size the script waits for Enter (set the scope, arm the trigger).
#   AUTO=1 runs without asking, pausing PAUSE seconds (default 5) between sizes. Other env as in run_one.sh.
cd "$(dirname "$0")"
want=${1:-all}; sec=${2:-20}; burst=${3:-50}; gap=${4:-50}
GPU=${GPU:-0} ./check_gpu.sh || exit 1
grep -v '^\s*#' sizes.txt | grep -v '^\s*$' | while read kind B S; do
  [ "$want" != "all" ] && [ "$want" != "$kind" ] && continue
  if [ "${AUTO:-0}" = "1" ]; then sleep ${PAUSE:-5}
  else echo; read -p ">>> next: $kind  B=$B  S=$S   [Enter = run, s = skip, q = quit] " a < /dev/tty; [ "$a" = "q" ] && break; [ "$a" = "s" ] && continue; fi
  ./run_one.sh $kind $B $S $sec $burst $gap || { echo "stopped (GPU busy or run failed)"; break; }
done
