#!/bin/bash
# A/B run: original (bench_base) against C0a (bench_c0a) and C0b (bench_c0b) for the forward and decode sizes of spike_check/sizes.txt.
#   ./run_ab.sh [rounds=3]      results/<YYYYMMDD_HHMMSS>/raw.txt + report.md
# Each round runs base, c0a, c0b for every size, so slow drift (temperature, clock) hits both alike.
# Does not start when GPU 0 is in use (FORCE=1 to skip the check).
cd "$(dirname "$0")"; rounds=${1:-3}; GPU=${GPU:-0}
[ -x bench_base ] && [ -x bench_c0a ] && [ -x bench_c0b ] || ./build.sh || exit 1
dir=results/$(date +%Y%m%d_%H%M%S); mkdir -p $dir
for r in $(seq $rounds); do
  grep -E '^(fwd|dec) ' ../spike_check/sizes.txt | while read kind B S; do
    ok=0; for t in 1 2 3 4 5 6; do GPU=$GPU ../spike_check/check_gpu.sh > /dev/null && { ok=1; break; }; sleep 2; done   # our own previous run may still show as load for a moment
    [ $ok = 1 ] || { echo "GPU busy - stopped" | tee -a $dir/raw.txt; exit 1; }
    for v in base c0a c0b; do
      echo "round=$r build=$v $(CUDA_VISIBLE_DEVICES=$GPU ./bench_$v $kind $B $S | grep RESULT)" | tee -a $dir/raw.txt
    done
  done || exit 1
done
python3 make_report.py $dir && echo "report: $(pwd)/$dir/report.md"
