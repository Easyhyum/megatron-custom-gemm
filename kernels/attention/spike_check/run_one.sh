#!/bin/bash
# One experiment: ./run_one.sh <fwd|bwd|dec> <B> <S> [seconds=20] [burst_ms=50] [gap_ms=50]
#   Result folder: results/<YYYYMMDD_HHMMSS>_<kind>_B<B>_S<S>/  (report.md, run.log, nvml.csv)
#   env: GPU=0  FORCE=1 (skip the busy check)  LOCK_MHZ=1850 (lock the GPU clock for this run only; default = unlocked)
#        LAYERS=8 MEM_GB=40 (decode only: number of separate KV caches and their total memory limit)
cd "$(dirname "$0")"
[ $# -lt 3 ] && { sed -n 2,5p "$0"; exit 1; }
kind=$1; B=$2; S=$3; sec=${4:-20}; burst=${5:-50}; gap=${6:-50}; GPU=${GPU:-0}
[ -x ./spike_run ] || ./build.sh || exit 1
GPU=$GPU ./check_gpu.sh || exit 1
ts=$(date +%Y%m%d_%H%M%S); dir="results/${ts}_${kind}_B${B}_S${S}"; mkdir -p "$dir"
cleanup() { [ -n "$smi" ] && kill $smi 2>/dev/null; [ -n "$LOCK_MHZ" ] && nvidia-smi -i $GPU -rgc > /dev/null; }
trap cleanup EXIT
[ -n "$LOCK_MHZ" ] && nvidia-smi -i $GPU -lgc $LOCK_MHZ,$LOCK_MHZ > /dev/null
# NVML log is for reference only (100 ms update, about 25 ms averaging window): it cannot show spikes, the oscilloscope does.
nvidia-smi -i $GPU --query-gpu=timestamp,clocks.gr,power.draw,utilization.gpu,temperature.gpu --format=csv,nounits -lms 100 > "$dir/nvml.csv" 2>/dev/null & smi=$!
echo "=== $dir  (clock: ${LOCK_MHZ:-default, unlocked})"
start=$(date '+%Y-%m-%d %H:%M:%S')
CUDA_VISIBLE_DEVICES=$GPU ./spike_run $kind $B $S --seconds $sec --burst-ms $burst --gap-ms $gap --layers ${LAYERS:-8} --mem-gb ${MEM_GB:-40} 2>&1 | tee "$dir/run.log"
rc=${PIPESTATUS[0]}; end=$(date '+%Y-%m-%d %H:%M:%S'); kill $smi 2>/dev/null; smi=""; sleep 0.3
python3 make_report.py "$dir" "$kind" "$B" "$S" "$sec" "$burst" "$gap" "${LOCK_MHZ:-}" "$start" "$end" "$rc"
echo "report: $(pwd)/$dir/report.md"
exit $rc
