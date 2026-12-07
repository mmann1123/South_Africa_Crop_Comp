#!/usr/bin/env bash
# Re-run month injection after the GPU queue ends (its first run hit CUDA OOM at 84 rows, 2026-12-04,
# when another process took 8.7 GiB). month_injection.py resumes from rows already in its output.
QPID=$1
while kill -0 "$QPID" 2>/dev/null; do sleep 300; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 300; done
python $HOME/.claude/plugins/cache/labcoat/labcoat/0.2.0/scripts/labcoat_cli.py run --allow-dirty --experiment E-001 \
  --out experiments/missingness/results/month_injection.csv -- $HOME/miniconda3/envs/deep_field/bin/python3 \
  experiments/missingness/month_injection.py > experiments/e001/logs/gpu_injection_rerun.log 2>&1
echo "$(date) month_injection rerun exit $?"
