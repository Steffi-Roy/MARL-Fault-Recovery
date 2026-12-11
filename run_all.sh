#!/bin/bash
# Train VDN for 15k and 30k episodes, 5 seeds each, full and partial observability.
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
mkdir -p runs/logs
for obs in full partial; do
  for ep in 15000 30000; do
    for seed in 0 1 2 3 4; do
      $PY vdn.py --episodes $ep --seed $seed --obs $obs --out runs \
        > runs/logs/vdn_${obs}_${ep}ep_seed${seed}.txt 2>&1 &
    done
  done
  wait
done
echo ALL_DONE
