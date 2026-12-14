# Contrôle de l'écoulement de Taylor–Couette par apprentissage par renforcement profond

Ce dépôt contient tous les codes et toutes les données de l'article « Contrôle de l'écoulement de Taylor–Couette par apprentissage par renforcement profond : l'approche multi-agent invariante fait fusionner les vortex ».

Le travail transpose à l'écoulement de Taylor–Couette la méthode de Vignon *et al.* (2023), conçue pour la convection de Rayleigh–Bénard 2D. L'agent est le même : PPO de Tensorforce, avec les mêmes hyperparamètres. Il est utilisé en multi-agent invariant (MARL) et en mono-agent (SARL). Le solveur spectral est écrit pour ce travail, avec NumPy.

## Problème étudié

- **Écoulement** : axisymétrique entre deux cylindres, η = r_i/r_o = 0,5. Le cylindre extérieur est fixe. La période axiale vaut L_z = 2π d.
- **Paramètre** : Re = 165, soit Ta/Ta_c = (Re/Re_c)² = 5,86, comme Ra/Ra_c dans le cas de Rayleigh–Bénard.
- **Actionneurs** : vitesse de rotation de 10 segments du cylindre intérieur. Leur moyenne est fixe et leur écart est borné à ±50 %.
- **Objectif** : réduire le couple normalisé G/G_lam, c'est-à-dire le couple rapporté au couple laminaire. Dans le code, cette grandeur garde le nom `Nu`, comme dans le code de Rayleigh–Bénard.

## Résultats principaux

- Le solveur est validé : Re_c = 68,186 et k_c = 3,1625. Les taux de croissance égalent la théorie linéaire à 10⁻⁵ près.
- Sans contrôle : 4 paires de vortex, G/G_lam = 1,6816. L'état à 3 paires donne 1,6109 (−4,2 %).
- MARL : −10,2 % dès l'épisode 80, en faisant fusionner les vortex. La politique de l'épisode 70 donne −10,0 % sous contrôle. Après la coupure du contrôle, il reste −4,2 % (3 paires).
- MARL, épisodes 360 à 440 : contrôle « doux », de −3 à −4,5 %, sans changer le nombre de vortex.
- SARL : −3,7 % au mieux en 500 épisodes.
- Les deux apprentissages s'effondrent en fin d'entraînement : les actions saturent. En MARL, à partir de l'épisode 461, les 10 agents choisissent tous −1. Le couple revient alors à la référence.

![Courbes d'apprentissage](figures/fig_learning.png)

![Fusion des vortex sous contrôle (politique MARL de l'épisode 70)](figures/fig_eval_spacetime_TC_MARL_ep70.png)

## Organisation

```
src/        codes Python : solveur, environnement, apprentissage, post-traitement
scripts/    balayages des points de sauvegarde, lanceur Windows (WSL)
data/       écoulement de référence et validation du solveur
runs/       données des apprentissages TC_MARL et TC_SARL, chiffres clés
figures/    figures (PDF et PNG)
```

| Fichier | Rôle |
|---|---|
| **Solveur** | |
| `src/parameters.py` | Tous les paramètres : physique, numérique, actionneurs, sondes, récompense, PPO |
| `src/tc_solver.py` | Solveur spectral Fourier–Chebyshev, formulation ψ–Ω–v, schéma SBDF2 (classe `TaylorCouette`) |
| `src/linear_stability.py` | Stabilité linéaire de l'écoulement de Couette : courbe neutre, Re_c, k_c |
| `src/validate.py` | Validation du solveur → `data/validation.json`, `data/validation_curves.npz` |
| `src/baseline.py` | Écoulement de référence → `data/baseline*.npz` |
| **Apprentissage** | |
| `src/actuators.py` | Profil de vitesse des 10 segments |
| `src/tc_env.py` | Environnement : simulation, sondes, couples global et locaux, recentrage |
| `src/train.py` | Apprentissage PPO (Tensorforce), MARL ou SARL → `runs/<nom>/` ; `--resume` reprend au dernier point de sauvegarde |
| `src/evaluate.py` | Évaluation déterministe d'une politique, puis coupure du contrôle |
| **Post-traitement** | |
| `src/bilan.py` | Chiffres clés → `runs/bilan.json`, `runs/resultats_chiffres.tex` |
| `src/make_figures.py` | Figures → `figures/` |
| **Scripts** | |
| `scripts/sweep_marl.sh`, `scripts/sweep_sarl.sh` | Évaluation des points de sauvegarde intermédiaires |
| `scripts/lancer_wsl.bat` | Lancement d'un script dans WSL depuis Windows |

## Installation

Les codes utilisent Python 3.8, TensorFlow 2.6 et Tensorforce 0.6.5, comme le code de Vignon *et al.*

```bash
conda create -n drlrbc2d python=3.8
conda activate drlrbc2d
pip install -r requirements.txt
```

Les figures utilisent le rendu LaTeX de matplotlib si `latex` est installé. Sinon, matplotlib utilise ses propres polices Computer Modern.

## Utilisation

Toutes les commandes se lancent depuis la racine du dépôt.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # un cœur par simulation (sinon environ 6 fois plus lent)

python src/linear_stability.py    # Re_c et k_c
python src/validate.py            # validation du solveur (quelques minutes)
python src/baseline.py            # écoulement de référence, 800 unités de temps

python src/train.py --mode marl --episodes 500 --workers 2 --name TC_MARL   # environ 1 h
python src/train.py --mode sarl --episodes 500 --workers 4 --name TC_SARL   # environ 30 min
python src/train.py --mode marl --episodes 500 --workers 2 --name TC_MARL --resume --seed 2   # reprise

python src/evaluate.py --name TC_MARL     # dernière politique, puis coupure du contrôle
python src/evaluate.py --name TC_SARL
python src/evaluate.py --name TC_MARL --checkpoint agent-7 --tag ep70 --duration 800
python src/evaluate.py --name TC_MARL --checkpoint agent-32 --tag ep320
bash scripts/sweep_marl.sh
bash scripts/sweep_sarl.sh

python src/bilan.py > runs/bilan.json
python src/make_figures.py tout
```

Sous Windows avec WSL : `scripts\lancer_wsl.bat src/train.py --mode marl --episodes 500 --workers 2 --name TC_MARL`.

Les apprentissages ne sont pas déterministes, car les simulations tournent en parallèle. Un nouvel apprentissage donne donc une autre courbe. Les données du dépôt sont celles de l'article.

## Données

`data/` :

- `baseline.npz`, `baseline_history.npz`, `baseline_snapshots.npz`, `baseline.json` : écoulement de référence (état final, historique du couple, instantanés).
- `validation.json`, `validation_curves.npz` : résultats de la validation.

`runs/TC_MARL/` et `runs/TC_SARL/` :

- `log.csv` : une ligne par épisode (couple G/G_lam moyen et sur les 20 dernières actions, récompense, temps écoulé).
- `history.npz` : couple et actions de chaque épisode.
- `meta.json` : paramètres de l'apprentissage. La liste `resumes` donne les reprises (épisode, graine, point de sauvegarde).
- `evaluation.*` : évaluation de la dernière politique.
- `evaluation_ck<k>.*` : évaluation du point de sauvegarde `agent-<k>` (balayage).
- `evaluation_ep70.*`, `evaluation_ep320.*` (MARL) : évaluations des politiques des épisodes 70 et 320.
- `log_avant_reprise.csv`, `meta_avant_reprise.json`, `history_avant_reprise.npz` (MARL) : état avant la reprise de l'épisode 320.
- `agent/` : points de sauvegarde Tensorforce des politiques étudiées. MARL : `agent-7`, `agent-8`, `agent-32`, `agent-50` (épisodes 70, 80, 320, 500). SARL : `agent-21`, `agent-25` (épisodes 420, 500).

Les autres points de sauvegarde (2,3 Go) ne sont pas dans le dépôt. `src/train.py` les recrée : un tous les 10 épisodes en MARL, tous les 20 en SARL. Les scripts de balayage en ont besoin.

`runs/bilan.json` et `runs/resultats_chiffres.tex` donnent les chiffres clés de l'article.

L'entraînement MARL s'est arrêté à l'épisode 328, faute de mémoire. Il a repris au point de sauvegarde de l'épisode 320. Une seconde reprise, à l'épisode 330, a réglé le nombre de fils de calcul.

## Références

- C. Vignon, J. Rabault, J. Vasanth, F. Alcántara-Ávila, M. Mortensen, R. Vinuesa, « Effective control of two-dimensional Rayleigh–Bénard convection: invariant multi-agent reinforcement learning is all you need », *Phys. Fluids* **35**, 065146 (2023). Code : https://github.com/KTH-FlowAI/DeepReinforcementLearning_RayleighBenard2D_Control
- A. Kuhnle, M. Schaarschmidt, K. Fricke, *Tensorforce: a TensorFlow library for applied reinforcement learning* (2017). https://github.com/tensorforce/tensorforce
- B. Eckhardt, S. Grossmann, D. Lohse, « Torque scaling in turbulent Taylor–Couette flow between independently rotating cylinders », *J. Fluid Mech.* **581**, 221–250 (2007).
