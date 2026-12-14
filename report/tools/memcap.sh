#!/bin/bash
cap=$1; secs=$2; log=$3; shift 4
"$@" > "$log.app" 2>&1 &
pid=$!; start=$(date +%s)
while kill -0 $pid 2>/dev/null; do
  m=$(top -l 1 -pid $pid -stats mem | tail -1 | tr -d ' +-')
  mb=$(python3 -c "s='$m';u=s[-1];v=float(s[:-1]) if u in 'KMGB' else 0;print(int(v/1024 if u=='K' else v*1024 if u=='G' else v))" 2>/dev/null || echo 0)
  echo "$(( $(date +%s) - start ))s ${mb}MB" >> "$log"
  [ "$mb" -gt "$cap" ] && { echo "KILLED over cap" >> "$log"; kill -9 $pid; break; }
  [ $(( $(date +%s) - start )) -gt $secs ] && { echo "time limit" >> "$log"; kill $pid; break; }
  sleep 2
done
wait $pid 2>/dev/null
