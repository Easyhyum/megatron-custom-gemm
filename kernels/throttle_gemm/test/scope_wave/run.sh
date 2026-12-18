#!/usr/bin/env bash
# scope_wave: GEMM size sweep by number of waves, on the oscilloscope (second matmul test; the first is test/scope_c0).
# A wave = every SM runs one CTA (tile 128 x 256, one CTA per SM). waves = CTAs / SMs, and the SM count is read from the GPU.
#   waves = INT + FRAC,  INT in INTS (0 1 2 4 8 16 32 64),  FRAC in FRACS (0.5 0.6 0.7 0.8 0.9 1.0)
#   FRAC is how full the last wave is (1.0 = every SM busy until the end). K is fixed (2048 = 64 k-blocks per CTA).
#   CTAs = round(waves x SMs) = grid_m x grid_n. With an SM count divisible by 10 (RTX 5090: 170) grid_n = SMs / 10 and
#   every size is exact; otherwise grid_n is the largest divisor of the CTA count up to 64.
# Per size and kernel, two runs:
#   single  isolated single launches (3 s idle first, 300 ms idle between them); the scope captures the FIRST one:
#           the whole kernel from the idle level, wave boundaries marked.            -> single/scope_analysis.png, scope_power.png
#   burst   BURST_S seconds of launches back to back (no gap; long enough for NVML, which needs about 1.4 s to level).
#           Scope: the start of the burst (scope_first) and a record 2.5 s before its end (scope_sat = saturated state).
#           NVML log every 100 ms: clock, power, temperature.                         -> burst/scope_*_analysis.png, *_power.png
# After every size, and at the end: overlay.py -> wave_overlay_<kernel>_2ms.png / _8ms.png (voltage, current, power of all
# sizes against the time since the kernel start), summarize.py -> summary.md / summary.png / index.html (saturated clock,
# TFLOPS, power, current per size). So the figures can be looked at while the run goes on.
# usage: test/scope_wave/run.sh ["base c0"]        kernels: base = CUTLASS order (--stagger 0), c0 = --stagger 82003
# environment: GPU (0), INTS, FRACS, K (2048), BURST_S (10), PAUSE_SEC (2), BENCH, OUT (to continue an earlier folder)
# Results: kernels/gpus/<gpu>/throttle_gemm/scope_wave/<time>/<kernel>/wave_<waves>/{single,burst}/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"; COMMON="$ROOT/../common"
source "$COMMON/gpu_env.sh"
BENCH="${BENCH:-$ROOT/build/throttle_bench}"; INTS="${INTS:-0 1 2 4 8 16 32 64}"; FRACS="${FRACS:-0.5 0.6 0.7 0.8 0.9 1.0}"; K="${K:-2048}"
BURST_S="${BURST_S:-10}"; PAUSE_SEC="${PAUSE_SEC:-2}"; CFGS="${1:-base}"
declare -A FLAGS=( [base]="--stagger 0" [c0]="--stagger 82003" )
[ -x "$BENCH" ] || { echo "bench binary not found: $BENCH" >&2; exit 1; }
SMS="$("$BENCH" --gpu "$GPU" --mode gemm --mnk 128,256,32 --power-sec 0 2>/dev/null | grep -o 'SMs=[0-9]*' | head -1 | cut -d= -f2)"
[ -n "$SMS" ] || { echo "could not read the SM count from the bench" >&2; exit 1; }
OUT="${OUT:-$GPU_DIR/throttle_gemm/scope_wave/$(date +%Y%m%d_%H%M%S)}"; mkdir -p "$OUT"
echo "GPU $GPU: $GPU_NAME ($GPU_TAG), $SMS SMs   results: $OUT"
smi_log() { nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.gr,power.draw,utilization.gpu,temperature.gpu --format=csv,nounits -lms 100 > "$1" 2>/dev/null & echo $!; }
plots=()
for cfg in $CFGS; do
  [ -n "${FLAGS[$cfg]:-}" ] || { echo "unknown kernel: $cfg" >&2; exit 1; }
  for I in $INTS; do for F in $FRACS; do
    read -r W CTAS GM GN NW <<< "$(python3 - "$I" "$F" "$SMS" <<'PY'
import sys, math
I, F, S = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); ctas = I * S + round(F * S)
gn = S // 10 if S % 10 == 0 and ctas % (S // 10) == 0 else max(d for d in range(1, 65) if ctas % d == 0)
print(f"{ctas / S:.3f} {ctas} {ctas // gn} {gn} {math.ceil(ctas / S)}")
PY
)"
    M=$((GM * 128)); N=$((GN * 256)); name="$(printf 'wave_%06.3f' "$W")"; d="$OUT/$cfg/$name"
    if [ -f "$d/burst/run.log" ] && grep -q BURST_SUMMARY "$d/burst/run.log"; then echo "skip $cfg $name (done)"; continue; fi
    if [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU $GPU is in use by another process: stopping" >&2; exit 1; fi
    mkdir -p "$d/single" "$d/burst"; FLOPS="$(awk -v m=$M -v n=$N -v k=$K 'BEGIN{printf "%.0f", 2 * m * n * k}')"
    size="GEMM $W waves = $CTAS CTAs / $SMS SMs (grid $GM x $GN), M,N,K = $M,$N,$K, BF16"
    echo "$W $CTAS $GM $GN $M $N $K $FLOPS $SMS $NW" > "$d/size.txt"
    echo "[$(date +%H:%M:%S)] $cfg $name  M,N,K=$M,$N,$K  CTAs=$CTAS"
    # ---- single: isolated launches, the scope takes the first one
    smi=$(smi_log "$d/single/nvml.csv")
    ( set +e; python3 "$COMMON/dsox_capture.py" "$d/single/scope" --no-plot --sync-file "$d/single/launches.log" --sync-first --sync-timeout 60 > "$d/single/scope.txt" 2>&1 ) & cap=$!
    "$BENCH" --gpu "$GPU" --mode gemm --mnk "$M,$N,$K" ${FLAGS[$cfg]} --power-sec 0 --check --burst-launches 1 --gap-ms 300 --burst-sec 1.2 \
             --launch-log "$d/single/launches.log" > "$d/single/run.log" 2>&1 || echo "  single: bench failed (see $d/single/run.log)"
    wait $cap 2>/dev/null || true; kill $smi 2>/dev/null || true
    echo "  single: $(grep -o 'check: [A-Z]*' "$d/single/run.log" || echo 'check: ?')  $(grep BURST_SUMMARY "$d/single/run.log" | cut -c15- || true)"
    sleep "$PAUSE_SEC"
    # ---- burst: back to back for BURST_S seconds; captures at the start and 2.5 s before the end
    smi=$(smi_log "$d/burst/nvml.csv")
    ( set +e; python3 "$COMMON/dsox_capture.py" "$d/burst/scope_first" --no-plot --sync-file "$d/burst/launches.log" --sync-first --sync-timeout 60 > "$d/burst/scope_first.txt" 2>&1
      python3 - "$d/burst/launches.log" "$BURST_S" <<'PY'
import sys, time
P = [float(l.split()[1]) for l in open(sys.argv[1]) if l.startswith('P ')]
if P: time.sleep(max(0.0, P[0] + float(sys.argv[2]) - 2.5 - time.time()))
PY
      python3 "$COMMON/dsox_capture.py" "$d/burst/scope_sat" --no-plot > "$d/burst/scope_sat.txt" 2>&1 ) & cap=$!
    "$BENCH" --gpu "$GPU" --mode gemm --mnk "$M,$N,$K" ${FLAGS[$cfg]} --power-sec 0 --burst-ms "$(awk -v b="$BURST_S" 'BEGIN{print b * 1000}')" --gap-ms 0 \
             --burst-sec "$(awk -v b="$BURST_S" 'BEGIN{print b - 0.5}')" --launch-log "$d/burst/launches.log" > "$d/burst/run.log" 2>&1 || echo "  burst: bench failed (see $d/burst/run.log)"
    wait $cap 2>/dev/null || true; sleep 0.5; kill $smi 2>/dev/null || true
    echo "  burst:  $(grep BURST_SUMMARY "$d/burst/run.log" | cut -c15- || true)"
    # ---- figures (CPU only, in the background while the next size runs)
    ( set +e; t="$GPU_NAME  $cfg  $name"
      [ -f "$d/single/scope.npz" ] && python3 "$COMMON/scope_plot.py" "$d/single/scope" --nvml "$d/single/nvml.csv" --launch-log "$d/single/launches.log" --power-png --waves "$NW" \
          --title "$t  single isolated launch (first after 3 s idle)" --size "$size" --flops "$FLOPS" --info "$(grep BURST_SUMMARY "$d/single/run.log" | cut -c15-)" --info "$(grep -o 'check: .*' "$d/single/run.log" | head -1)" >> "$d/single/scope.txt" 2>&1
      [ -f "$d/burst/scope_first.npz" ] && python3 "$COMMON/scope_plot.py" "$d/burst/scope_first" --nvml "$d/burst/nvml.csv" --launch-log "$d/burst/launches.log" --power-png --waves "$NW" \
          --title "$t  start of a $BURST_S s burst, launches back to back" --size "$size" --flops "$FLOPS" --info "$(grep BURST_SUMMARY "$d/burst/run.log" | cut -c15-)" >> "$d/burst/scope_first.txt" 2>&1
      [ -f "$d/burst/scope_sat.npz" ] && python3 "$COMMON/scope_plot.py" "$d/burst/scope_sat" --nvml "$d/burst/nvml.csv" --power-png \
          --title "$t  saturated: 2.5 s before the end of the $BURST_S s burst" --size "$size" --flops "$FLOPS" --info "$(grep BURST_SUMMARY "$d/burst/run.log" | cut -c15-)" >> "$d/burst/scope_sat.txt" 2>&1
      # the figures over all sizes measured so far, redrawn after every size (skipped while another redraw is running)
      flock -n "$OUT/.redraw.lock" sh -c "python3 '$HERE/overlay.py' '$OUT' --kernel '$cfg' --ms 2; python3 '$HERE/overlay.py' '$OUT' --kernel '$cfg' --ms 8; python3 '$HERE/summarize.py' '$OUT'" > /dev/null 2>&1 ) & plots+=($!)
    sleep "$PAUSE_SEC"
  done; done
done
for p in "${plots[@]}"; do wait "$p" 2>/dev/null || true; done
for cfg in $CFGS; do python3 "$HERE/overlay.py" "$OUT" --kernel "$cfg" --ms 2; python3 "$HERE/overlay.py" "$OUT" --kernel "$cfg" --ms 8; done
python3 "$HERE/summarize.py" "$OUT"
echo "results: $OUT"
