#!/bin/bash
# tools/ds_watch.sh: exits (wakes the agent that started it in the background) when the V3.3 chain exits, an upload fails (the chain goes on), or it stalls: no CPU time in its process tree and no network upload for STALL s
S=${LOG:-$HOME/.cache/ds_build}; STALL=${STALL:-900}
P=$(pgrep -of ds_run.sh || pgrep -of ds33.sh); [ -n "$P" ] || { echo "NO CHAIN"; exit; }
tree() { local q=$1; echo $q; for c in $(pgrep -P $q); do tree $c; done; }
cpu() { local t=0; for q in $(tree $P); do read -r -a f 2>/dev/null < /proc/$q/stat && t=$((t + f[13] + f[14] + f[15] + f[16])); done; echo $t; }
tx() { cat /sys/class/net/*/statistics/tx_bytes 2>/dev/null | paste -sd+ | bc; }
last=$(date +%s); c0=$(cpu); n0=$(tx); L0=$(wc -l < $S/ds.log)
while kill -0 $P 2>/dev/null; do
  sleep 60; c=$(cpu); n=$(tx)
  if [ $((c - c0)) -gt 600 ] || [ $((n - n0)) -gt 50000000 ]; then last=$(date +%s); fi  # > 6 CPU-s or > 50 MB sent in the minute
  c0=$c; n0=$n
  up=$(tail -n +$((L0 + 1)) $S/ds.log | grep "UPLOAD FAILED" | tail -3)
  [ -n "$up" ] && { echo "UPLOAD FAILED $(date +%T): $up"; break; }
  [ $(( $(date +%s) - last )) -gt $STALL ] && { echo "CHAIN STALLED $(date +%T): no CPU or upload for $STALL s"; break; }
done
kill -0 $P 2>/dev/null || echo "CHAIN EXITED $(date +%T)"
tail -15 $S/ds.log; grep -v "Warn\|warn\|nanmedian" $S/pipeline.log | tail -4
