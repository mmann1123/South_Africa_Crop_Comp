#!/usr/bin/env bash
# Re-run the two GPU ablations of E-004 under `lc run` on committed code, so the checklist can cite them.
#   1. step_deletion.py  (~13 min) overwrites its committed outputs; a crash restores them and retries
#   2. month_injection.py --out experiments/e004/results/month_injection_rerun.csv (~19 min), resumes per model
# Then compares both with the committed results. Safe to re-launch after a crash: finished steps are skipped.
# Logs: experiments/e004/logs/queue.log (steps), gpu.log (nvidia-smi every 30 s), <step>.log (output)
# usage: bash experiments/e004/queue_gpu_evidence.sh
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
PY=$HOME/miniconda3/envs/deep_field/bin/python3
LC="python3 $HOME/Documents/github/labcoat/scripts/labcoat_cli.py"
L=experiments/e004/logs; mkdir -p $L experiments/e004/results
log(){ echo "$(date '+%F %T') $*" | tee -a $L/queue.log; }

nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks.sm \
  --format=csv -l 30 >> $L/gpu.log 2>&1 &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
log "queue start, head $(git rev-parse --short HEAD), gpu monitor pid $MON"

SD_OUT="experiments/missingness/results/step_deletion.csv experiments/missingness/predictions/step_deletion"
step(){  # name, marker, restore paths ("" for none), command...
  local name=$1 marker=$2 restore=$3; shift 3
  if [ -f "$marker" ]; then log "$name: done earlier, skipping"; return 0; fi
  for try in 1 2 3; do
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      log "$name: tree dirty before try $try:"; git status --porcelain --untracked-files=no | tee -a $L/queue.log
      [ -n "$restore" ] && git checkout -- $restore 2>/dev/null && log "$name: restored $restore"
      [ -n "$(git status --porcelain --untracked-files=no)" ] && { log "$name: still dirty, stopping"; return 1; }
    fi
    log "$name: try $try"
    $LC run --experiment E-004 "$@" >> $L/$name.log 2>&1; rc=$?
    log "$name: exit $rc, $(ls -t labcoat/runs | head -1)"
    if [ $rc -eq 0 ]; then ls -t labcoat/runs | head -1 > "$marker"; return 0; fi
  done
  log "$name: failed 3 times, stopping"; return 1
}

step step_deletion $L/step_deletion.done "$SD_OUT" \
  --out experiments/missingness/results/step_deletion.csv -- $PY experiments/missingness/step_deletion.py || exit 1
CH=$(git status --porcelain --untracked-files=no)
if [ -n "$CH" ]; then
  log "step_deletion outputs differ from the committed files (kept for inspection; month_injection not started):"
  echo "$CH" | tee -a $L/queue.log; exit 2
fi
log "step_deletion: outputs identical to the committed files"

MI=experiments/e004/results/month_injection_rerun.csv
step month_injection $L/month_injection.done "" \
  --out $MI -- $PY experiments/missingness/month_injection.py --out $MI || exit 1

$PY - experiments/missingness/results/month_injection.csv $MI <<'EOF' 2>&1 | tee -a $L/queue.log
import sys, pandas as pd
a, b = (pd.read_csv(p) for p in sys.argv[1:])
k = ["model", "data", "month", "treatment"]
m = a.merge(b, on=k, how="outer", suffixes=("_committed", "_rerun"), indicator=True)
print("month_injection rows: committed", len(a), "rerun", len(b), "unmatched", int((m._merge != "both").sum()))
for c in ("f1m", "fields_changed"):
    d = (m[f"{c}_committed"] - m[f"{c}_rerun"]).abs()
    print(f"  {c}: rows differing {int((d > 0).sum())}, max abs diff {d.max()}")
EOF
log "queue finished"
