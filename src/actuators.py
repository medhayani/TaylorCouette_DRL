#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# actuators.py : vitesse azimutale imposee sur le cylindre interieur par n_seg segments
# axiaux. Equivalent de Tfunc.py (temperature des segments chauffants) du cas Rayleigh-Benard :
#   - consigne de chaque segment : V_i = 1 + (C a_i - moyenne) / K,   a_i dans [-1, 1]
#   - K = max(1, max|C a_i - moyenne| / C) borne l'ecart a C
#   - la moyenne des V_i vaut exactement 1 (vitesse de rotation moyenne fixee)
#   - raccord cubique C1 (meme polynome que Tfunc.py) sur +/- dx autour de chaque jonction

import numpy as np


def segment_values(actions, ampl):
    """Vitesses des segments (moyenne 1, ecart a 1 borne par ampl)."""
    a = np.asarray(actions, float).ravel()
    values = ampl*a
    mean = values.mean()
    K = max(1.0, np.abs(values - mean).max()/ampl)
    return 1.0 + (values - mean)/K


def wall_profile(actions, z, Lz, ampl=0.5, dx=0.1):
    """Profil v(r_i, z) aux points z (grille de Fourier) pour les actions donnees."""
    V = segment_values(actions, ampl)
    n = len(V)
    seg = Lz/n
    prof = V[np.floor(z/seg).astype(int) % n].copy()
    for j in range(n):
        z0 = j*seg
        s = (z - z0 + 0.5*Lz) % Lz - 0.5*Lz       # distance signee (periodique) a la jonction
        m = np.abs(s) < dx
        t = (s[m] + dx)/(2.0*dx)
        prof[m] = V[j-1] + (V[j] - V[j-1])*(3.0*t**2 - 2.0*t**3)
    prof += 1.0 - prof.mean()                      # moyenne discrete exactement egale a 1
    return prof, V
