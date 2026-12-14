#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# validate.py : tests de validation du solveur et de la physique. Resultats dans
#   data/validation.json (valeurs) et data/validation_curves.npz (courbes pour les figures).
#
#   1. Couette circulaire : solution stationnaire exacte (Nu_w = 1)
#   2. Stabilite lineaire : Re_c, k_c (eta = 0.5 et 0.875), courbe neutre
#   3. Taux de croissance de la simulation non lineaire vs stabilite lineaire
#   4. Schemas en temps : IMEX-RK3 (instable a long terme) vs SBDF2
#   5. Convergence en maillage et en pas de temps
#   6. Etats multiples : 3, 4 ou 5 paires de vortex
#   7. Forcages en boucle ouverte depuis l'etat de reference
#
# Usage : python src/validate.py   (quelques minutes sur 6 coeurs)

import json
import time
import warnings
import numpy as np
from multiprocessing import Pool
import parameters as P
from tc_solver import TaylorCouette
from linear_stability import growth_rate, critical_Re, critical_point
from actuators import wall_profile

warnings.simplefilter('ignore')


def seeded_run(args):
    """Simulation depuis Couette + perturbation d'un seul mode axial kk (ou bruit si kk = 0)."""
    kk, Nr, Nz, dt, T, scheme = args
    sim = TaylorCouette(eta=P.eta, Re=P.Re, Lz=P.Lz, Nr=Nr, Nz=Nz, dt=dt, scheme=scheme)
    if kk == 0:
        sim.initialize(amp=1e-3, seed=P.baseline_seed)
    else:
        sim.initialize(amp=0.0)
        sim.v[1:-1, kk] = 1e-2*(1 - sim.x[1:-1]**2)
    t, Nu = [], []
    every = max(1, int(round(1.0/dt)))
    for i in range(1, int(round(T/dt)) + 1):
        sim.step()
        if i % every == 0:
            t.append(sim.t)
            Nu.append(sim.nusselt()[0])
            if not np.isfinite(Nu[-1]):
                break
    kdom = int(np.argmax(np.linalg.norm(sim.psi, axis=0))) if np.isfinite(Nu[-1]) else -1
    return dict(args=args, t=t, Nu=Nu, kdom=kdom, Nu_final=Nu[-1])


def growth_run(args):
    """Taux de croissance des modes k = 3 et 4 a Re = 80 (regime lineaire)."""
    Re, Nr, Nz, dt = args
    sim = TaylorCouette(eta=P.eta, Re=Re, Lz=P.Lz, Nr=Nr, Nz=Nz, dt=dt)
    sim.initialize(amp=1e-6, seed=1)
    ts, A = [], []
    while sim.t < 150 - 1e-9:
        sim.step()
        if abs(round(sim.t) - sim.t) < 1e-9:
            ts.append(sim.t)
            A.append([np.linalg.norm(sim.psi[:, k]) for k in (3, 4)])
    ts, A = np.array(ts), np.array(A)
    msk = ts > 50
    return [float(np.polyfit(ts[msk], np.log(A[msk, j]), 1)[0]) for j in range(2)]


def forcing_run(kf):
    """Forcage fixe cos(2 pi kf z / Lz) par segments pendant 400, puis paroi uniforme pendant 400."""
    sim = TaylorCouette(**P.solver_kwargs())
    sim.load('data/baseline.npz')
    a = np.cos(2*np.pi*kf*(np.arange(P.n_seg) + 0.5)/P.n_seg)
    prof, V = wall_profile(a, sim.z, P.Lz, P.ampl, P.smooth_dx)
    t, Nu = [], []
    t0 = sim.t
    for phase, wall in (('force', prof), ('relache', np.ones(P.Nz))):
        sim.set_wall(wall, ramp=P.ramp)
        for i in range(int(round(400/P.dt))):
            sim.step()
            if (i + 1) % 50 == 0:
                t.append(sim.t - t0)
                Nu.append(sim.nusselt()[0])
        if phase == 'force':
            Nu_forced = float(np.mean(Nu[-20:]))
            k_forced = int(np.argmax(np.linalg.norm(sim.psi, axis=0)))
    return dict(kf=kf, V=V.tolist(), t=t, Nu=Nu, Nu_forced=Nu_forced, k_forced=k_forced,
                Nu_released=float(np.mean(Nu[-20:])), k_released=int(np.argmax(np.linalg.norm(sim.psi, axis=0))))


def main():
    t0 = time.time()
    res = {}
    curves = {}

    # 1. Couette circulaire
    sim = TaylorCouette(**P.solver_kwargs())
    sim.v[:] = 0.0
    sim.v[:, 0] = sim.v_lam
    for _ in range(500):
        sim.step()
    res['laminar'] = dict(Nu=sim.nusselt(), max_psi=float(np.abs(sim.psi).max()),
                          max_dv=float(np.abs(sim.v[:, 0] - sim.v_lam).max()))
    print('1. laminaire', res['laminar'], flush=True)

    # 2. Stabilite lineaire
    lsa = []
    for eta, ref in ((0.5, (68.19, 3.16)), (0.875, (118.16, 3.13))):
        for N in (24, 32, 40):
            Rec, kc = critical_point(eta, N)
            lsa.append(dict(eta=eta, N=N, Re_c=Rec, k_c=kc, Re_c_lit=ref[0], k_c_lit=ref[1]))
    res['lsa'] = lsa
    ks = np.linspace(1.2, 8.0, 60)
    curves['neutral_k'] = ks
    curves['neutral_Re'] = np.array([critical_Re(P.eta, k, 32) for k in ks])
    kk = np.linspace(0.25, 10.0, 80)
    curves['sigma_k'] = kk
    curves['sigma_Re165'] = np.array([growth_rate(P.eta, P.Re, k, 32) for k in kk])
    curves['sigma_Re80'] = np.array([growth_rate(P.eta, 80.0, k, 32) for k in kk])
    print('2. stabilite lineaire', [(d['eta'], d['N'], round(d['Re_c'], 4), round(d['k_c'], 4)) for d in lsa], flush=True)

    with Pool(6) as pool:
        # 3. taux de croissance
        gr = pool.map(growth_run, [(80.0, 32, 32, 0.02), (80.0, 40, 64, 0.02)])
        res['growth'] = dict(Re=80.0, dns_Nr32=gr[0], dns_Nr40=gr[1],
                             lsa=[growth_rate(P.eta, 80.0, 3, 40), growth_rate(P.eta, 80.0, 4, 40)])
        print('3. croissance', res['growth'], flush=True)

        # 4. schemas en temps (meme condition initiale que la reference)
        sch = pool.map(seeded_run, [(0, 40, 64, 0.05, 400, 'imexrk3'), (0, 40, 64, 0.02, 400, 'imexrk3'),
                                    (0, 56, 64, 0.05, 400, 'imexrk3'), (0, 40, 64, 0.02, 400, 'sbdf2'),
                                    (0, 40, 64, 0.04, 400, 'sbdf2')])
        res['schemes'] = [dict(Nr=s['args'][1], dt=s['args'][3], scheme=s['args'][5],
                               t_end=s['t'][-1], Nu_final=s['Nu_final']) for s in sch]
        for i, s in enumerate(sch):
            curves['scheme{}_t'.format(i)] = np.array(s['t'])
            curves['scheme{}_Nu'.format(i)] = np.array(s['Nu'])
        print('4. schemas', res['schemes'], flush=True)

        # 5. convergence (etat a 4 paires de vortex amorce par le mode k = 4)
        cfgs = [(4, 32, 64, 0.02, 400, 'sbdf2'), (4, 40, 64, 0.02, 400, 'sbdf2'), (4, 48, 64, 0.02, 400, 'sbdf2'),
                (4, 40, 96, 0.02, 400, 'sbdf2'), (4, 40, 64, 0.04, 400, 'sbdf2'), (4, 40, 64, 0.01, 400, 'sbdf2'),
                (4, 64, 128, 0.01, 400, 'sbdf2')]
        conv = pool.map(seeded_run, cfgs)
        res['convergence'] = [dict(Nr=c['args'][1], Nz=c['args'][2], dt=c['args'][3], Nu=c['Nu_final'], kdom=c['kdom'])
                              for c in conv]
        print('5. convergence', res['convergence'], flush=True)

        # 6. etats multiples
        st = pool.map(seeded_run, [(k, P.Nr, P.Nz, P.dt, 600, 'sbdf2') for k in (2, 3, 4, 5, 6)])
        res['states'] = [dict(seed_mode=s['args'][0], kdom=s['kdom'], Nu=s['Nu_final']) for s in st]
        print('6. etats', res['states'], flush=True)

        # 7. forcages en boucle ouverte
        fo = pool.map(forcing_run, [1, 2, 3, 4])
        res['forcing'] = [{k: v for k, v in f.items() if k not in ('t', 'Nu')} for f in fo]
        for f in fo:
            curves['forcing{}_t'.format(f['kf'])] = np.array(f['t'])
            curves['forcing{}_Nu'.format(f['kf'])] = np.array(f['Nu'])
        print('7. forcages', res['forcing'], flush=True)

    res['cpu_time'] = time.time() - t0
    with open('data/validation.json', 'w') as f:
        json.dump(res, f, indent=1)
    np.savez('data/validation_curves.npz', **curves)
    print('Termine en {:.0f} s'.format(res['cpu_time']))


if __name__ == '__main__':
    main()
