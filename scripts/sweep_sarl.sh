#!/bin/bash
# Evaluation deterministe (400 unites de temps, sans relache) des points de sauvegarde intermediaires du SARL
# (agent-k = episode 20k ; agent-25 = politique finale, evaluee par src/evaluate.py --name TC_SARL).
# Ces points de sauvegarde ne sont pas tous dans le depot (taille) : lancer d'abord src/train.py.
# Usage : bash scripts/sweep_sarl.sh
cd "$(dirname "$0")/.."
for k in 3 6 9 12 15 18 21 23 24; do
  python -u src/evaluate.py --name TC_SARL --checkpoint agent-$k --tag ck$k --release 0 > runs/TC_SARL/eval_ck$k.out 2>&1
  grep -h "reduction_controlled_pct" runs/TC_SARL/evaluation_ck$k.json | sed "s/^/agent-$k /"
done
echo "balayage termine"
