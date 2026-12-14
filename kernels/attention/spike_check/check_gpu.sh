#!/bin/bash
# Exit 0 only when GPU 0 is free: no compute process, utilisation <= 5 %, memory <= 300 MiB. FORCE=1 skips the check.
GPU=${GPU:-0}
[ "${FORCE:-0}" = "1" ] && { echo "check_gpu: FORCE=1, skipping the check"; exit 0; }
apps=$(nvidia-smi -i $GPU --query-compute-apps=pid,name,used_memory --format=csv,noheader 2>/dev/null)
read util mem <<< "$(nvidia-smi -i $GPU --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
if [ -n "$apps" ] || [ "${util:-100}" -gt 5 ] || [ "${mem:-99999}" -gt 300 ]; then
  echo "check_gpu: GPU $GPU is in use (utilisation ${util} %, memory ${mem} MiB) - not starting."
  [ -n "$apps" ] && echo "$apps" | sed 's/^/  process: /'
  echo "  Run again when it is free, or set FORCE=1 to run anyway."
  exit 1
fi
echo "check_gpu: GPU $GPU is free (utilisation ${util} %, memory ${mem} MiB)"
