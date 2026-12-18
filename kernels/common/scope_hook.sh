#!/usr/bin/env bash
# Oscilloscope hook of the GEMM run scripts (source it after gpu_env.sh). It does nothing unless SCOPE=1.
#   scope_begin PREFIX TEST         before the bench starts: NVML log to PREFIX_nvml.csv, and a background capture
#   scope_end PREFIX LOG TITLE MNK  after the bench: PREFIX_scope_analysis.png with the throughput of LOG written into it
# single: captures start WARM_SEC + 3 s after the launch and repeat until a record holds an idle -> load edge (the
#         start of one isolated kernel launch), because the warm-up before the isolated launches is continuous load.
# burst : one capture in the middle of the burst. The scope settings are not changed (see dsox_capture.py).
_sc_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_sc_cap=""; _sc_smi=""
scope_begin() {
  _sc_cap=""; _sc_smi=""
  [ "${SCOPE:-0}" = 1 ] || return 0
  case "$2" in single|burst) ;; *) return 0 ;; esac
  nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.gr,power.draw,utilization.gpu,temperature.gpu --format=csv,nounits -lms 100 > "$1_nvml.csv" 2>/dev/null & _sc_smi=$!
  local delay tries pre="$1"
  if [ "$2" = single ]; then delay=$(awk -v w="${WARM_SEC:-5}" 'BEGIN{print w + 3}'); tries=8
  else delay=$(awk -v b="${BURST_SEC:-80}" 'BEGIN{print b / 2}'); tries=1; fi
  ( set +e; sleep "$delay"; n=0
    while [ $n -lt $tries ]; do
      python3 "$_sc_dir/dsox_capture.py" "${pre}_scope" --no-plot > "${pre}_scope.txt" 2>&1 || exit 1
      [ "$tries" = 1 ] && exit 0
      python3 "$_sc_dir/scope_plot.py" "${pre}_scope" --check-edge && exit 0
      n=$((n + 1)); sleep 0.7
    done; exit 0 ) & _sc_cap=$!
}
scope_end() {
  if [ -n "$_sc_smi" ]; then kill "$_sc_smi" 2>/dev/null || true; fi
  [ -n "$_sc_cap" ] || return 0
  wait "$_sc_cap" 2>/dev/null || true
  if [ ! -f "$1_scope.npz" ]; then echo "  scope: no capture (see $1_scope.txt)"; return 0; fi
  local info tf extra=()
  info="$(grep -o 'SINGLE_SUMMARY.*' "$2" | head -1 | cut -c16- || true)"
  tf="$(echo "$info" | grep -o 'median=[0-9.]*' | cut -d= -f2 || true)"
  if [ -z "$info" ]; then info="$(awk -F, '/^SUST,[0-9]/ {n++; s+=$3} END {if (n) printf "continuous burst: %.1f TFLOPS on average over %d s", s / n, n}' "$2")"; fi
  if [ -n "$tf" ]; then
    local kus; kus="$(awk -v mnk="$4" -v tf="$tf" 'BEGIN{split(mnk, a, ","); printf "%.1f", 2 * a[1] * a[2] * a[3] / (tf * 1e12) * 1e6}')"
    extra=(--kernel-us "$kus" --info "throughput: median $tf TFLOPS  ->  one launch = 2 M N K / TFLOPS = $kus us")
  fi
  python3 "$_sc_dir/scope_plot.py" "$1_scope" --nvml "$1_nvml.csv" --title "$3" --info "GEMM M,N,K = $4 (BF16)   $info" "${extra[@]}" 2>&1 | tee -a "$1_scope.txt" | sed 's/^/  /' || true
}
