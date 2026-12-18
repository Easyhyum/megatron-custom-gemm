#!/usr/bin/env bash
# scope_c0: the C0 kernel against the two baselines on the oscilloscope, one GEMM shape at a time.
#   cublas  cuBLAS (what PyTorch runs)                      throttle_bench --cublas
#   base    CUTLASS kernel, unmodified issue order          --stagger 0
#   c0      C0: G2S 3-way split + S2R spread                --stagger 82003
# usage: test/scope_c0/run.sh [oproj|down|upgate|lmhead|all] ["cublas base c0"]
# Each run: 3 s idle, then launches back to back for BURST_MS and idle for GAP_MS, for BURST_SEC seconds. The time of
# every launch goes to launches.log; with SCOPE=1 (default) one capture is taken at the start of a burst and
# scope_analysis.png is drawn (scope, NVML, scope against NVML, zooms on the start, launches marked, throughput).
# At the end scope_compare.py puts the configurations of each shape into one figure: <shape>_compare.png / .md.
# Results: kernels/gpus/<gpu>/throttle_gemm/scope_c0/<time>/<shape>_<config>/
# environment: GPU (0), BURST_MS (4000), GAP_MS (2000), BURST_SEC (20), SCOPE (1), PAUSE_SEC (5), BENCH (build/throttle_bench)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; COMMON="$ROOT/../common"
source "$COMMON/gpu_env.sh"
BENCH="${BENCH:-$ROOT/build/throttle_bench}"; BURST_MS="${BURST_MS:-4000}"; GAP_MS="${GAP_MS:-2000}"; BURST_SEC="${BURST_SEC:-20}"; SCOPE="${SCOPE:-1}"; PAUSE_SEC="${PAUSE_SEC:-5}"
[ -x "$BENCH" ] || { echo "bench binary not found: $BENCH" >&2; exit 1; }
declare -A MNK=( [oproj]=8192,2048,2048 [down]=8192,2048,8192 [upgate]=8192,16384,2048 [lmhead]=8192,128256,2048 )
declare -A FLAGS=( [cublas]="--stagger 0 --cublas" [base]="--stagger 0" [c0]="--stagger 82003" )
OPS="${1:-upgate}"; [ "$OPS" = all ] && OPS="oproj down upgate lmhead"; CFGS="${2:-cublas base c0}"
OUT="$GPU_DIR/throttle_gemm/scope_c0/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT"; echo "GPU $GPU: $GPU_NAME ($GPU_TAG)   results: $OUT"
for op in $OPS; do
  [ -n "${MNK[$op]:-}" ] || { echo "unknown shape: $op" >&2; exit 1; }
  items=(); first=()
  for cfg in $CFGS; do
    [ -n "${FLAGS[$cfg]:-}" ] || { echo "unknown configuration: $cfg" >&2; exit 1; }
    if [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU $GPU is in use by another process: stopping" >&2; exit 1; fi
    d="$OUT/${op}_${cfg}"; mkdir -p "$d"
    nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.gr,power.draw,utilization.gpu,temperature.gpu --format=csv,nounits -lms 100 > "$d/nvml.csv" 2>/dev/null & smi=$!
    cap=""
    if [ "$SCOPE" = 1 ]; then ( set +e
        # capture 1: the very first burst (3 s after the set-up, GPU not warmed up); capture 2: the start of a later burst
        python3 "$COMMON/dsox_capture.py" "$d/scope_first" --no-plot --sync-file "$d/launches.log" --sync-first --sync-timeout 120 > "$d/scope_first.txt" 2>&1
        for try in 1 2 3 4; do
          python3 "$COMMON/dsox_capture.py" "$d/scope" --no-plot --sync-file "$d/launches.log" > "$d/scope.txt" 2>&1 || break
          python3 "$COMMON/scope_plot.py" "$d/scope" --check-edge && break; sleep 0.3; done ) & cap=$!; fi
    echo "[$(date +%H:%M:%S)] START $op $cfg  (${FLAGS[$cfg]})"
    rc=0; "$BENCH" --gpu "$GPU" --mode gemm --mnk "${MNK[$op]}" ${FLAGS[$cfg]} --power-sec 0 --check \
              --burst-ms "$BURST_MS" --gap-ms "$GAP_MS" --burst-sec "$BURST_SEC" --launch-log "$d/launches.log" > "$d/run.log" 2>&1 || rc=$?
    kill "$smi" 2>/dev/null || true; [ -n "$cap" ] && { wait "$cap" 2>/dev/null || true; }
    sum="$(grep BURST_SUMMARY "$d/run.log" | cut -c15- || true)"
    echo "[$(date +%H:%M:%S)] END   $op $cfg  rc=$rc  $(grep -o 'check: [A-Z]*' "$d/run.log" || echo 'check: ?')  $sum"
    for w in scope_first scope; do [ -f "$d/$w.npz" ] || continue; what="start of a later burst (GPU warmed up by the bursts before)"; [ $w = scope_first ] && what="FIRST burst after the set-up"
      python3 "$COMMON/scope_plot.py" "$d/$w" --nvml "$d/nvml.csv" --launch-log "$d/launches.log" \
        --title "$GPU_NAME  GEMM $op (M,N,K = ${MNK[$op]}, BF16)  $cfg  $BURST_MS ms on / $GAP_MS ms off" \
        --size "GEMM $op: C[M,N] = A[M,K] x B[K,N], M,N,K = ${MNK[$op]}, BF16" --flops "$(echo "${MNK[$op]}" | awk -F, '{printf "%.0f", 2 * $1 * $2 * $3}')" --info "capture: $what" --info "$cfg: $sum" --info "$(grep -o 'check: .*' "$d/run.log" | head -1 || true)" >> "$d/$w.txt" 2>&1 || true
    done
    if [ -f "$d/scope_analysis.json" ]; then items+=("$cfg=$d/scope"); fi
    if [ -f "$d/scope_first_analysis.json" ]; then first+=("$cfg=$d/scope_first"); fi
    sleep "$PAUSE_SEC"
  done
  if [ "${#items[@]}" -gt 0 ]; then python3 "$COMMON/scope_compare.py" "$OUT/${op}_compare.png" --title "$GPU_NAME  GEMM $op (M,N,K = ${MNK[$op]}, BF16)  $BURST_MS ms on / $GAP_MS ms off  -  start of a later burst (warmed up)" "${items[@]}"; fi
  if [ "${#first[@]}" -gt 0 ]; then python3 "$COMMON/scope_compare.py" "$OUT/${op}_compare_first.png" --title "$GPU_NAME  GEMM $op (M,N,K = ${MNK[$op]}, BF16)  -  FIRST burst after the set-up" "${first[@]}"; fi
done
echo "results: $OUT"
