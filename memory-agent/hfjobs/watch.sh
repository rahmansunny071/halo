#!/bin/bash
# Watch a GRPO pair, or one SFT job, on HF Jobs until it ends; survives the launching session.
#   nohup hfjobs/watch.sh <user> <trainer_job_id> [<vllm_job_id>] >> ~/.halo-budget/watch/<run>.log 2>&1 &
# Every 30 s: prints status changes; on a trainer ERROR/CANCELED/COMPLETED cancels vLLM (and the other way
# round), on a trainer log line with an error, a dropped step or a halt prints it; if the trainer is not
# RUNNING within 15 min of launch cancels both. Every failure raises a macOS desktop notification.
U=$1; T=$2; V=$3; start=$(date +%s); prev=""; seen=""; ran=0
LIMIT=${WATCH_START_LIMIT:-900}; POLL=${WATCH_POLL:-30}  # overridable for tests only
notify() { echo "ALERT: $1"; command -v osascript >/dev/null && osascript -e "display notification \"$1\" with title \"Halo training\"" >/dev/null 2>&1; }
st() { hf jobs inspect --format json "$U/$1" 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); d=d[0] if isinstance(d,list) else d; s=d.get("status",{}); print(s.get("stage",s) if isinstance(s,dict) else s)' 2>/dev/null || echo UNKNOWN; }
while true; do
  t=$(st "$T"); if [ -n "$V" ]; then v=$(st "$V"); else v=NONE; fi; cur="trainer=$t vllm=$v"
  [ "$t" = RUNNING ] && ran=1
  [ "$cur" != "$prev" ] && echo "$(date '+%F %H:%M') $cur" && prev=$cur
  logs=$(hf jobs logs "$U/$T" 2>/dev/null)
  bad=$( { grep -E "Error:|OutOfMemory|Killed" <<<"$logs" | grep -vE "WARNING|Traceback"; \
           grep -E "Every rollout in this step failed|Halting" <<<"$logs"; } | tail -1 | cut -c1-200)
  if [ -n "$bad" ] && [ "$bad" != "$seen" ]; then seen=$bad; notify "trainer log: $bad"; fi
  case $t in ERROR|CANCELED|CANCELLED|DELETED)
    [ -n "$V" ] && hf jobs cancel "$U/$V" >/dev/null 2>&1; notify "trainer $t; cancelled its partner"; exit 1;;
  COMPLETED) [ -n "$V" ] && hf jobs cancel "$U/$V" >/dev/null 2>&1; notify "trainer COMPLETED"; exit 0;; esac
  case $v in ERROR|CANCELED|CANCELLED|COMPLETED|DELETED)
    hf jobs cancel "$U/$T" >/dev/null 2>&1; notify "vLLM $v; cancelled trainer"; exit 1;; esac
  # Start watch only: once the trainer has run, a failed status read (UNKNOWN) never cancels it.
  if [ $ran = 0 ] && [ "$t" != RUNNING ] && [ $(( $(date +%s) - start )) -gt $LIMIT ]; then
    hf jobs cancel "$U/$T" >/dev/null 2>&1; [ -n "$V" ] && hf jobs cancel "$U/$V" >/dev/null 2>&1
    notify "trainer not running after 15 min; cancelled both"; exit 1; fi
  sleep "$POLL"
done
