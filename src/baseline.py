#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# baseline.py : ecoulement de reference (sans controle), depuis l'ecoulement de Couette
# circulaire perturbe jusqu'aux vortex de Taylor etablis. Sauvegarde l'etat final
# (point de depart des episodes) et l'historique de Nu_w.
#
# Usage : python src/baseline.py [duree]   (depuis la racine du depot)

import os
import sys
import json
import time
import numpy as np
import parameters as P
from tc_solver import TaylorCouette


def run_baseline(duration=P.baseline_duration, outdir='data', snap_times=(25, 30, 35, 50, 100, 800)):
    os.makedirs(outdir, exist_ok=True)
    sim = TaylorCouette(**P.solver_kwargs())
    sim.initialize(amp=1e-3, seed=P.baseline_seed)
    edges = np.linspace(0.0, P.Lz, P.n_seg + 1)
    hist = dict(t=[], Nu=[], Nu_in=[], Nu_out=[], E=[])
    snaps = {}
    t0 = time.time()
    every = int(round(0.5/P.dt))
    nstep = int(round(duration/P.dt))
    for i in range(1, nstep + 1):
        sim.step()
        if i % every == 0:
            Nu, Nui, Nuo = sim.nusselt()
            hist['t'].append(sim.t)
            hist['Nu'].append(Nu)
            hist['Nu_in'].append(Nui)
            hist['Nu_out'].append(Nuo)
            hist['E'].append(sim.kinetic_energy())
        for ts in snap_times:
            if abs(sim.t - ts) < 0.5*P.dt:
                snaps[ts] = sim.fields()
        if i % int(round(100/P.dt)) == 0:
            print('t = {:6.1f}  Nu_w = {:.5f}  ({:.0f} s)'.format(sim.t, hist['Nu'][-1], time.time() - t0), flush=True)

    sim.save(os.path.join(outdir, 'baseline.npz'))
    t = np.array(hist['t'])
    Nu = np.array(hist['Nu'])
    m = t > t[-1] - 100.0
    info = dict(Nu_mean_last100=float(Nu[m].mean()), Nu_final=float(Nu[-1]),
                Nu_in=float(hist['Nu_in'][-1]), Nu_out=float(hist['Nu_out'][-1]),
                Nu_loc=sim.local_nusselt(edges).tolist(),
                kdom=int(np.argmax(np.linalg.norm(sim.psi, axis=0))),
                duration=duration, cpu_time=time.time() - t0)
    with open(os.path.join(outdir, 'baseline.json'), 'w') as f:
        json.dump(info, f, indent=1)
    np.savez(os.path.join(outdir, 'baseline_history.npz'), **{k: np.array(v) for k, v in hist.items()})
    np.savez(os.path.join(outdir, 'baseline_snapshots.npz'),
             times=np.array(sorted(snaps)), fields=np.array([snaps[k] for k in sorted(snaps)]),
             r=sim.r, z=sim.z)
    print(json.dumps(info, indent=1))
    return info


if __name__ == '__main__':
    d = float(sys.argv[1]) if len(sys.argv) > 1 else P.baseline_duration
    run_baseline(d)
