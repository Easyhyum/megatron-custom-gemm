#!/bin/bash
# One experiment: ./run_one.sh <fwd|bwd|dec> <B> <S> [seconds=20] [burst_ms=4000] [gap_ms=2000]
#   The load runs back to back for burst_ms, then the GPU idles for gap_ms. Keep burst_ms at 2000 or more when the NVML
#   power matters: on the RTX 5090 power.draw needs about 1.4 s of steady load before it is level (and as long to fall). launches.log holds the time of every kernel launch.
#   (the head of this comment is printed as the usage text)
#   Result folder: kernels/gpus/<gpu>/attention/spike_check/results/<YYYYMMDD_HHMMSS>_<kind>_B<B>_S<S>/  (report.md, run.log, nvml.csv)
#   env: GPU=0  FORCE=1 (skip the busy check)  LOCK_MHZ=1850 (lock the GPU clock for this run only; default = unlocked)
#        LAYERS=8 MEM_GB=<GB> (decode only: number of separate KV caches and their total memory limit;
#        MEM_GB defaults to 90 % of the memory of the chosen GPU)
#        SCOPE=1 (take one oscilloscope capture in the middle of the run: scope_burst.npz, scope.txt and the figure
#        scope_burst_analysis.png = scope, NVML, scope against NVML and the zooms on the start of a burst)
cd "$(dirname "$0")"
[ $# -lt 3 ] && { sed -n 2,11p "$0"; exit 1; }
kind=$1; B=$2; S=$3; sec=${4:-20}; burst=${5:-4000}; gap=${6:-2000}; GPU=${GPU:-0}
. ../../common/gpu_env.sh || exit 1          # GPU_TAG, GPU_DIR, GPU_MEM_GB90
[ -x ./spike_run ] || ./build.sh || exit 1
GPU=$GPU ./check_gpu.sh || exit 1
MEM_GB=${MEM_GB:-$GPU_MEM_GB90}
ts=$(date +%Y%m%d_%H%M%S); dir="$GPU_DIR/attention/spike_check/results/${ts}_${kind}_B${B}_S${S}"; mkdir -p "$dir"
cleanup() { [ -n "$smi" ] && kill $smi 2>/dev/null; [ -n "$LOCK_MHZ" ] && nvidia-smi -i $GPU -rgc > /dev/null; }
trap cleanup EXIT
[ -n "$LOCK_MHZ" ] && nvidia-smi -i $GPU -lgc $LOCK_MHZ,$LOCK_MHZ > /dev/null
# NVML log is for reference only (100 ms update, about 25 ms averaging window): it cannot show spikes, the oscilloscope does.
nvidia-smi -i $GPU --query-gpu=timestamp,clocks.gr,power.draw,utilization.gpu,temperature.gpu --format=csv,nounits -lms 100 > "$dir/nvml.csv" 2>/dev/null & smi=$!
echo "=== $dir  ($GPU_NAME, clock: ${LOCK_MHZ:-default, unlocked})"
# SCOPE=1: wait for two bursts in launches.log, then capture so that the start of the next burst is 50 ms into the record;
# repeat on later bursts (up to 4 times) until the record really holds the idle -> load edge
[ "${SCOPE:-0}" = "1" ] && { ( for try in 1 2 3 4; do
      python3 ../../common/dsox_capture.py "$dir/scope_burst" --no-plot --sync-file "$dir/launches.log" > "$dir/scope.txt" 2>&1 || break
      python3 ../../common/scope_plot.py "$dir/scope_burst" --check-edge && break; sleep 0.3; done ) & cap=$!; }
start=$(date '+%Y-%m-%d %H:%M:%S')
CUDA_VISIBLE_DEVICES=$GPU ./spike_run $kind $B $S --seconds $sec --burst-ms $burst --gap-ms $gap --layers ${LAYERS:-8} --mem-gb $MEM_GB --launch-log "$dir/launches.log" 2>&1 | tee "$dir/run.log"
rc=${PIPESTATUS[0]}; end=$(date '+%Y-%m-%d %H:%M:%S'); kill $smi 2>/dev/null; smi=""; sleep 0.3
[ -n "$cap" ] && { wait $cap; echo "scope:"; tail -n +2 "$dir/scope.txt" | sed 's/^/  /'; }
GPU=$GPU python3 make_report.py "$dir" "$kind" "$B" "$S" "$sec" "$burst" "$gap" "${LOCK_MHZ:-}" "$start" "$end" "$rc"
[ -n "$cap" ] && [ -f "$dir/scope_burst.npz" ] && python3 ../../common/scope_plot.py "$dir/scope_burst" --nvml "$dir/nvml.csv" --launch-log "$dir/launches.log" --size "attention $kind: B=$B, S=$S, 16 heads x 128, BF16" --title "$GPU_NAME  attention $kind B=$B S=$S  $burst ms on / $gap ms off" --info "$(sed -n 2,3p "$dir/run.log" | tr '\n' ' ')" $(grep -o 'one step = [0-9.]*' "$dir/run.log" | head -1 | awk '{print "--kernel-us " $4}') | tee -a "$dir/scope.txt"
echo "report: $dir/report.md"
exit $rc
