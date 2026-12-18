#!/usr/bin/env bash
# Shared runner of the wave alignment test. Sourced by <config>/run.sh, which sets
#   STAGGER  kernel code of n1_bench (include/N1/README.md): 4000000 as is, 7000000 wave 0 scattered by up to one
#            k-block, 9000000 A/B blocks on the wave grid; add 82003 for the C0 load pattern
#   GRID_US  wave grid period in us (9000000 only; 0 elsewhere), BLOCK = waves per aligned / scattered block
# usage: run.sh [single|burst|align|clock|all]     (all = single, the scope test)
#   single = WARM_SEC s warm-up, then RUNS launches with IDLE_MS idle before each (scope trigger on the start edge)
#   burst  = BURST_SEC s of continuous launches
#   align  = one measurement; scripts/wave_align.py prints the alignment R of every wave        (no scope needed)
#   clock  = CLOCK_RUNS isolated launches with the SM clock recorded; scripts/wave_clock.py      (no scope needed)
# The operation is up+gate (8192,16384,2048; 21.8 waves). Other shapes: MNK=m,n,k and a matching GRID_US.
# environment overrides: BENCH (build_n1/n1_bench), GPU (0), RUNS (100), IDLE_MS (50), WARM_SEC (5), BURST_SEC (80),
#                        PAUSE_SEC (10, idle between tests so the scope capture can be re-armed), CLOCK_RUNS (200),
#                        MHZ (SM clock while the kernel runs, for the R of `align`; default 2272 = default clock)
# Logs go to kernels/gpus/<gpu>/throttle_gemm/scope_wave_align/<config>/logs/ (GPU_DIR of common/gpu_env.sh).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH="${BENCH:-$ROOT/build_n1/n1_bench}"
# with SCOPE=1 the isolated launches go on for longer (200 instead of 100), so that a capture is sure to fall among them
GPU="${GPU:-0}"; RUNS="${RUNS:-$([ "${SCOPE:-0}" = 1 ] && echo 200 || echo 100)}"; IDLE_MS="${IDLE_MS:-50}"; WARM_SEC="${WARM_SEC:-5}"
BURST_SEC="${BURST_SEC:-80}"; PAUSE_SEC="${PAUSE_SEC:-10}"; CLOCK_RUNS="${CLOCK_RUNS:-200}"; MHZ="${MHZ:-2272}"
MNK="${MNK:-8192,16384,2048}"; BLOCK="${BLOCK:-4}"; op=upgate
[ -x "$BENCH" ] || { echo "bench binary not found: $BENCH (build it, see README.md, or set BENCH=...)" >&2; exit 1; }

TEST="${1:-all}"
[ "$TEST" = all ] && TEST="single"
if [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU $GPU is in use by another process: not starting" >&2; exit 1; fi
source "$ROOT/../common/gpu_env.sh"
source "$ROOT/../common/scope_hook.sh"   # SCOPE=1: oscilloscope capture + figure for the single and burst tests
OUT="$GPU_DIR/throttle_gemm/scope_wave_align/$(basename "$HERE")/logs/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT"
echo "GPU $GPU: $GPU_NAME ($GPU_TAG)"
cd "$OUT"   # the bench writes ph_<STAGGER>.bin into the working directory

GRID_ARG=""; [ "$GRID_US" != 0 ] && GRID_ARG="--grid-us $GRID_US"
for t in $TEST; do
  case $t in
    single) targs="--single-runs $RUNS --idle-ms $IDLE_MS --warm-sec $WARM_SEC" ;;
    burst)  targs="--sustain-sec $BURST_SEC" ;;
    align)  targs="" ;;
    clock)  targs="--freq-trace $CLOCK_RUNS --idle-ms $IDLE_MS --warm-sec $WARM_SEC --freq-out $OUT/ft.bin" ;;
    *) echo "unknown test: $t" >&2; exit 1 ;;
  esac
  log="$OUT/${op}_${t}.log"
  echo "[$(date +%H:%M:%S)] START $op $t  stagger=$STAGGER grid_us=$GRID_US block=$BLOCK  -> $log"
  # n1_bench reads --sm-stagger-us as the wave grid period and --sm-stagger-group as the block length (codes 6, 9)
  scope_begin "$OUT/${op}_${t}" "$t"
  "$BENCH" --gpu "$GPU" --mode gemm --mnk "$MNK" --stagger "$STAGGER" --sm-stagger-us "$GRID_US" \
           --sm-stagger-group "$BLOCK" --power-sec 0 --check $targs > "$log" 2>&1
  echo "[$(date +%H:%M:%S)] END   $op $t  $(grep -o 'check: [A-Z]*' "$log" || echo 'check: ?')"
  scope_end "$OUT/${op}_${t}" "$log" "$GPU_NAME  GEMM $op $t  $(basename "$HERE") (stagger=$STAGGER, grid_us=$GRID_US, block=$BLOCK)" "$MNK"
  [ "$t" = single ] && grep SINGLE_SUMMARY "$log" | cut -c16-
  # SM count of this GPU as the bench reports it (waves are SMS CTAs long): 188 on RTX PRO 6000 Blackwell, 170 on RTX 5090
  SMS="$(grep -o 'SMs=[0-9]*' "$log" | head -1 | cut -d= -f2)"
  [ "$t" = align ] && { [ -n "$SMS" ] || { echo "no SMs= line in $log" >&2; exit 1; }; }
  [ "$t" = align ] && python3 "$ROOT/scripts/wave_align.py" "ph_${STAGGER}.bin" --sms "$SMS" --mhz "$MHZ" $GRID_ARG --block "$BLOCK" | tee "${op}_align.txt"
  [ "$t" = clock ] && python3 "$ROOT/scripts/wave_clock.py" "$OUT/ft.bin" $GRID_ARG --block "$BLOCK" | tee "${op}_clock.txt"
  sleep "$PAUSE_SEC"
done
echo "logs: $OUT"
