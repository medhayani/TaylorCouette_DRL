#!/bin/bash
# Evaluation deterministe (400 unites de temps, sans relache) des points de sauvegarde intermediaires du MARL
# (agent-k = episode 10k ; agent-50 = politique finale, evaluee par src/evaluate.py --name TC_MARL).
# Ces points de sauvegarde ne sont pas tous dans le depot (taille) : lancer d'abord src/train.py.
# Usage : bash scripts/sweep_marl.sh
cd "$(dirname "$0")/.."
for k in 3 5 6 8 10 12 15 18 20 22 25 30 32 34 36 38 40 42 44 46 48; do
  python -u src/evaluate.py --name TC_MARL --checkpoint agent-$k --tag ck$k --release 0 > runs/TC_MARL/eval_ck$k.out 2>&1
  grep -h "reduction_controlled_pct" runs/TC_MARL/evaluation_ck$k.json | sed "s/^/agent-$k /"
done
echo "balayage termine"
