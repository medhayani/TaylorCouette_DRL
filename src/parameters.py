#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# parameters.py : tous les parametres du cas (physique, numerique, actionneurs, DRL).
# Les choix reprennent ceux du cas Rayleigh-Benard 2D (parameters_RB_2D_MARL.py) chaque
# fois qu'un equivalent existe.

import numpy as np

# ----------------------------------------------------------------------------- physique
eta = 0.5                 # rapport des rayons r_i / r_o  (r_i = 1, r_o = 2, d = 1)
Re = 165.0                # Re = Omega_i r_i d / nu ; Re_c = 68.19 -> (Re/Re_c)^2 = Ta/Ta_c = 5.86
                          # = Ra/Ra_c du cas RB (Ra = 1e4, Ra_c = 1708)
Lz = 2*np.pi              # periode axiale (2 pi comme la largeur du cas RB)
omega_o = 0.0             # cylindre exterieur fixe

# ----------------------------------------------------------------------------- numerique
Nr = 40                   # degre de Chebyshev en r (41 points de Gauss-Lobatto)
Nz = 64                   # modes de Fourier en z
dt = 0.02                 # pas de temps (unites d / U)
scheme = 'sbdf2'

# ----------------------------------------------------------------------------- reference
baseline_duration = 800.0  # duree de la simulation de reference depuis Couette + bruit
baseline_seed = 0

# ----------------------------------------------------------------------------- actionneurs
n_seg = 10                # segments sur le cylindre interieur (= agents en MARL)
ampl = 0.5                # ecart maximal de vitesse de paroi : v_i in [0.5, 1.5]
smooth_dx = 0.1           # demi-largeur du raccord cubique entre segments
ramp = 0.1                # duree du passage d'une consigne a la suivante

# ----------------------------------------------------------------------------- sondes
probes = (8, 40)          # 8 rayons x 40 positions axiales (4 colonnes par segment)
n_avg_obs = 4             # moyenne des sondes sur les 4 derniers pas (comme le cas RB)

# ----------------------------------------------------------------------------- episodes
delta_t_action = 2.0      # duree d'une action (unites d / U)
nb_actuations = 100       # actions par episode -> 200 unites de temps ~ 1.2 temps visqueux
alphaRestart = 0.9        # probabilite de repartir de la reference (sinon : fin de l'episode precedent)
nu_sample_every = 10      # Nu global echantillonne tous les 10 pas
nu_loc_sample_every = 25  # Nu local echantillonne tous les 25 pas

# ----------------------------------------------------------------------------- recompense
# MARL : r_i = m * ( n - [ (1 - beta) Nu + beta Nu_loc,i ] ),  SARL : r = m * (n - Nu)
# n = Nu de reference (lu dans le fichier de reference), m = 1 / (n - 1)
beta_local = 0.1

# ----------------------------------------------------------------------------- PPO (identique au cas RB)
network = [dict(type='dense', size=512), dict(type='dense', size=512)]
ppo = dict(batch_size=20, learning_rate=1e-3, subsampling_fraction=0.2, multi_step=25,
           likelihood_ratio_clipping=0.2, predict_terminal_values=True,
           entropy_regularization=0.01, discount=0.99,
           baseline_optimizer=dict(type='multi_step', num_steps=5,
                                   optimizer=dict(type='adam', learning_rate=1e-3)))


def solver_kwargs():
    return dict(eta=eta, Re=Re, Lz=Lz, Nr=Nr, Nz=Nz, dt=dt, omega_o=omega_o, scheme=scheme)
