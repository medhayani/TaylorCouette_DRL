#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# linear_stability.py : stabilite lineaire de l'ecoulement de Couette circulaire vis-a-vis
# de perturbations axisymetriques exp(i k z + sigma t) (vortex de Taylor).
#
# Meme discretisation que le solveur non lineaire (Chebyshev, formulation psi-Omega-v).
# Avec psi = i phi et Omega = i Theta, le probleme est reel :
#   sigma Theta = nu E2 Theta + 2 k v0 v
#   0           = E2 phi + Theta
#   sigma v     = nu L v - (2 A k / r) phi
# phi = dphi/dr = 0 et v = 0 aux deux parois.
#
# Usage : python src/linear_stability.py

import numpy as np
from scipy.linalg import eig
from scipy.optimize import brentq, minimize_scalar
from tc_solver import cheb


def operators(eta, N):
    ri = eta/(1.0 - eta)
    ro = 1.0/(1.0 - eta)
    D, x = cheb(N)
    r = 0.5*(ri + ro) + 0.5*x
    D1 = 2.0*D
    D2 = D1 @ D1
    return r, D1, D2, ri, ro


def growth_rate(eta, Re, k, N=40, omega_o=0.0, return_vec=False):
    """Plus grand taux de croissance (partie reelle) pour le nombre d'onde axial k."""
    r, D1, D2, ri, ro = operators(eta, N)
    n = N + 1
    nu = 1.0/Re
    vi, vo = 1.0, omega_o*ro
    A = (vo*ro - vi*ri)/(ro**2 - ri**2)
    B = vi*ri - A*ri**2
    v0 = A*r + B/r
    I = np.eye(n)
    R1 = np.diag(1.0/r)
    E2 = D2 - R1 @ D1 - k**2*I
    L = D2 + R1 @ D1 - np.diag(1.0/r**2) - k**2*I

    Am = np.zeros((3*n, 3*n))
    Bm = np.zeros((3*n, 3*n))
    P, T, V = slice(0, n), slice(n, 2*n), slice(2*n, 3*n)
    # Theta
    Am[T, T] = nu*E2
    Am[T, V] = 2.0*k*np.diag(v0)
    Bm[T, T] = I
    # phi : E2 phi + Theta = 0
    Am[P, P] = E2
    Am[P, T] = I
    # v
    Am[V, V] = nu*L
    Am[V, P] = -2.0*A*k*np.diag(1.0/r)
    Bm[V, V] = I
    # conditions aux limites (remplacent les lignes de bord)
    for row in (n, 2*n - 1):          # lignes Theta aux parois -> dphi/dr = 0
        Am[row] = 0.0
        Bm[row] = 0.0
    Am[n, P] = D1[0]
    Am[2*n - 1, P] = D1[N]
    for row in (0, N):                # lignes phi aux parois -> phi = 0
        Am[row] = 0.0
        Bm[row] = 0.0
        Am[row, row] = 1.0
    for row in (2*n, 3*n - 1):        # lignes v aux parois -> v = 0
        Am[row] = 0.0
        Bm[row] = 0.0
        Am[row, row] = 1.0

    w, vecs = eig(Am, Bm)
    ok = np.isfinite(w) & (np.abs(w) < 1e4)
    w, vecs = w[ok], vecs[:, ok]
    i = np.argmax(w.real)
    if return_vec:
        return w[i], vecs[:, i], r
    return w[i].real


def critical_Re(eta, k, N=40, lo=10.0, hi=2000.0):
    return brentq(lambda Re: growth_rate(eta, Re, k, N), lo, hi, xtol=1e-6)


def critical_point(eta, N=40, kmin=1.5, kmax=6.0):
    res = minimize_scalar(lambda k: critical_Re(eta, k, N), bounds=(kmin, kmax),
                          method='bounded', options={'xatol': 1e-5})
    return res.fun, res.x


if __name__ == '__main__':
    for eta in (0.5, 0.875):
        for N in (24, 32, 40):
            Rec, kc = critical_point(eta, N)
            print('eta = {:5.3f}  N = {:2d}  Re_c = {:.4f}  k_c = {:.4f}'.format(eta, N, Rec, kc))
