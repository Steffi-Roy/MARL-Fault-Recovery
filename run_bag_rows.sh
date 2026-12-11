#!/bin/bash
# Train VDN for 30k episodes, 5 seeds, full + partial, bag rows 2-4 (bag row 1 models are in runs/).
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
for r in 2 3 4; do mkdir -p runs/bag$r/logs; done
for r in 2 3 4; do for obs in full partial; do for seed in 0 1 2 3 4; do
  echo "$r $obs $seed"
done; done; done | xargs -P 10 -n 3 sh -c \
  "$PY vdn.py --episodes 30000 --seed \$2 --obs \$1 --bag-row \$0 --out runs/bag\$0 > runs/bag\$0/logs/vdn_\$1_30000ep_seed\$2.txt 2>&1"
echo ALL_DONE
