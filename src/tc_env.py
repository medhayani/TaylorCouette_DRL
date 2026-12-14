#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# tc_env.py : lien entre la simulation (tc_solver) et l'apprentissage (train.py).
#   - TCEnvironment : une simulation CFD avec ses actionneurs, ses sondes et le calcul de Nu_w.
#   - recentre      : decalage cyclique des sondes pour l'agent i (invariance par translation),
#                     equivalent de Environment2D.recentre_obs() du cas Rayleigh-Benard.
#   - worker        : boucle d'un processus CFD pilote par des messages (reset / step / end).
#
# Ce module n'importe pas TensorFlow : les processus CFD restent legers.

import numpy as np
import parameters as P
from tc_solver import TaylorCouette
from actuators import wall_profile


class TCEnvironment:
    """Une simulation CFD : n_seg actionneurs, sondes 8 x 40, Nu_w global et local."""

    def __init__(self, baseline_file='data/baseline.npz', seed=0):
        self.sim = TaylorCouette(**P.solver_kwargs())
        self.sim.make_probes(*P.probes)
        self.baseline = dict(np.load(baseline_file))
        self.edges = np.linspace(0.0, P.Lz, P.n_seg + 1)
        self.rng = np.random.RandomState(seed)
        self.last_state = None
        self.from_last = False
        self.nsteps = int(round(P.delta_t_action/P.dt))

    @staticmethod
    def normalize(pr):
        """Normalisation des sondes (u_r, u_z ~ 0.25 ; v dans [0, 1.5])."""
        out = np.array(pr, float)
        out[0] *= 4.0
        out[1] *= 4.0
        out[2] = 2.0*(out[2] - 0.5)
        return out

    def reset(self, from_last=None):
        """Debut d'episode : etat de reference (proba alphaRestart) ou fin de l'episode precedent."""
        if from_last is None:
            from_last = self.last_state is not None and self.rng.rand() > P.alphaRestart
        self.from_last = bool(from_last and self.last_state is not None)
        self.sim.set_state(self.last_state if self.from_last else self.baseline)
        return self.normalize(self.sim.probes())

    def step(self, actions, trace=None):
        """Applique une action (n_seg valeurs dans [-1, 1]) pendant delta_t_action.
        trace : liste optionnelle recevant (t, Nu, Nu_paroi_int, Nu_paroi_ext, E) a chaque echantillon."""
        prof, V = wall_profile(actions, self.sim.z, P.Lz, P.ampl, P.smooth_dx)
        self.sim.set_wall(prof, ramp=P.ramp)
        Nu_s, Nuloc_s, pr = [], [], []
        for i in range(1, self.nsteps + 1):
            self.sim.step()
            if i % P.nu_sample_every == 0:
                Nu3 = self.sim.nusselt()
                Nu_s.append(Nu3[0])
                if trace is not None:
                    trace.append((self.sim.t,) + Nu3 + (self.sim.kinetic_energy(),))
            if i % P.nu_loc_sample_every == 0:
                Nuloc_s.append(self.sim.local_nusselt(self.edges))
            if i > self.nsteps - P.n_avg_obs:
                pr.append(self.sim.probes())
        obs = self.normalize(np.mean(pr, axis=0))
        return obs, float(np.mean(Nu_s)), np.mean(Nuloc_s, axis=0), V

    def end_episode(self):
        self.last_state = self.sim.get_state()


def recentre(obs, i, n_seg=P.n_seg):
    """Sondes vues par l'agent i : son segment est place au centre (colonnes n_seg//2)."""
    cols = obs.shape[-1]//n_seg
    return np.roll(obs, (n_seg//2 - i)*cols, axis=-1)


def worker(conn, baseline_file, seed):
    """Processus CFD : execute les commandes recues par le tube `conn`."""
    env = TCEnvironment(baseline_file, seed)
    while True:
        cmd, data = conn.recv()
        if cmd == 'reset':
            conn.send(env.reset(data))
        elif cmd == 'step':
            conn.send(env.step(data))
        elif cmd == 'end':
            env.end_episode()
            conn.send(env.from_last)
        elif cmd == 'state':
            conn.send(env.sim.get_state())
        elif cmd == 'close':
            conn.close()
            break
