#!/usr/bin/env bash
# Shared runner for the oscilloscope test setups. Sourced by <config>/run.sh, which sets
#   STAGGER  kernel mode (82003 = G2S 3-way over 1.0 k-block + S2R spread over the full MMA step)
#   SM_US    per-operation SM stagger period in us (0 = off); groups of 16 SMs
# usage: run.sh [op|all] [single|burst|freq|all]
#   op:     oproj | down | upgate | lmhead | all      (default all)
#   test:   single = 5 s warm-up, then RUNS launches with IDLE_MS idle before each
#           burst  = BURST_SEC s of continuous launches (saturation)
#           freq   = RUNS isolated launches with the SM clock recorded on one SM (not part of `all`);
#                    writes $FREQ_DIR/ft_<op>_<config>.bin for scripts/ft_analyze.py
# environment overrides: BENCH, GPU (default 0), RUNS (100), IDLE_MS (50), WARM_SEC (5), BURST_SEC (80),
#                        PAUSE_SEC (10, idle between tests so the scope capture can be re-armed),
#                        FREQ_DIR (<GPU_DIR>/throttle_gemm/scope_stagger/freq_out, shared by all configurations)
# Logs go to kernels/gpus/<gpu>/throttle_gemm/scope_stagger/<config>/logs/ (GPU_DIR of common/gpu_env.sh).
# kernels/gpus/<gpu>/config.sh may set GPU_SM_US (periods tuned for that GPU); it replaces SM_US where the stagger is on.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH="${BENCH:-$ROOT/build/throttle_bench}"
# with SCOPE=1 the isolated launches go on for longer (200 instead of 100), so that a capture is sure to fall among them
GPU="${GPU:-0}"; RUNS="${RUNS:-$([ "${SCOPE:-0}" = 1 ] && echo 200 || echo 100)}"; IDLE_MS="${IDLE_MS:-50}"; WARM_SEC="${WARM_SEC:-5}"
BURST_SEC="${BURST_SEC:-80}"; PAUSE_SEC="${PAUSE_SEC:-10}"
source "$ROOT/../common/gpu_env.sh"
source "$ROOT/../common/scope_hook.sh"   # SCOPE=1: oscilloscope capture + figure for the single and burst tests
GDIR="$GPU_DIR/throttle_gemm/scope_stagger"
CFG="$(basename "$HERE")"; FREQ_DIR="${FREQ_DIR:-$GDIR/freq_out}"
if declare -p GPU_SM_US >/dev/null 2>&1; then for k in "${!GPU_SM_US[@]}"; do [ "${SM_US[$k]:-0}" != 0 ] && SM_US[$k]="${GPU_SM_US[$k]}"; done; fi
[ -x "$BENCH" ] || { echo "bench binary not found: $BENCH (build it or set BENCH=...)" >&2; exit 1; }

declare -A MNK=( [oproj]=8192,2048,2048 [down]=8192,2048,8192 [upgate]=8192,16384,2048 [lmhead]=8192,128256,2048 )
OPS="${1:-all}"; TEST="${2:-all}"
[ "$OPS" = all ] && OPS="oproj down upgate lmhead"
[ "$TEST" = all ] && TEST="single burst"
OUT="$GDIR/$CFG/logs/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT"
echo "GPU $GPU: $GPU_NAME ($GPU_TAG)"

for op in $OPS; do
  [ -n "${MNK[$op]:-}" ] || { echo "unknown op: $op" >&2; exit 1; }
  for t in $TEST; do
    case $t in
      single) targs="--single-runs $RUNS --idle-ms $IDLE_MS --warm-sec $WARM_SEC" ;;
      burst)  targs="--sustain-sec $BURST_SEC" ;;
      freq)   mkdir -p "$FREQ_DIR"
              targs="--freq-trace $RUNS --idle-ms $IDLE_MS --warm-sec $WARM_SEC --freq-out $FREQ_DIR/ft_${op}_${CFG}.bin" ;;
      *) echo "unknown test: $t" >&2; exit 1 ;;
    esac
    log="$OUT/${op}_${t}.log"
    echo "[$(date +%H:%M:%S)] START $op $t  stagger=$STAGGER sm_stagger_us=${SM_US[$op]}  -> $log"
    scope_begin "$OUT/${op}_${t}" "$t"
    "$BENCH" --gpu "$GPU" --mode gemm --mnk "${MNK[$op]}" --stagger "$STAGGER" --sm-stagger-us "${SM_US[$op]}" \
             --sm-stagger-group 16 --power-sec 0 --check $targs > "$log" 2>&1
    echo "[$(date +%H:%M:%S)] END   $op $t  $(grep -o 'check: [A-Z]*' "$log" || echo 'check: ?')"
    scope_end "$OUT/${op}_${t}" "$log" "$GPU_NAME  GEMM $op $t  $CFG (stagger=$STAGGER, sm_stagger_us=${SM_US[$op]})" "${MNK[$op]}"
    [ "$t" = single ] && grep SINGLE_SUMMARY "$log" | cut -c16-
    [ "$t" = burst ] && awk -F, '/^SUST,[0-9]/ {n++; s+=$3; if ($2>=60) {m++; ss+=$3; c+=$4; p+=$6; tt+=$9}}
        END {if (n) printf "  burst avg %.1f TFLOPS", s/n; if (m) printf ", last 20 s %.1f TFLOPS, %.0f MHz, %.1f W, %.0f C", ss/m, c/m, p/m, tt/m; print ""}' "$log"
    sleep "$PAUSE_SEC"
  done
done
echo "logs: $OUT"
