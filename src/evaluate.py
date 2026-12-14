#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# evaluate.py : evaluation deterministe d'une politique apprise (equivalent de deterministic.py).
#   1) depart de l'ecoulement de reference, politique appliquee pendant --duration
#   2) controle coupe (paroi uniforme) pendant --release : l'etat atteint persiste-t-il ?
#
# Usage : python src/evaluate.py --name TC_MARL --duration 400 --release 300
#         python src/evaluate.py --name TC_MARL --checkpoint agent-7 --tag ep70   (point de sauvegarde intermediaire)

import os
import json
import argparse
import numpy as np
import parameters as P
from tc_env import TCEnvironment, recentre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='TC_MARL')
    ap.add_argument('--duration', type=float, default=400.0)
    ap.add_argument('--release', type=float, default=300.0)
    ap.add_argument('--snap_every', type=float, default=50.0)
    ap.add_argument('--checkpoint', default=None, help='ex. agent-7 (defaut : dernier point de sauvegarde)')
    ap.add_argument('--tag', default='', help='suffixe des fichiers de sortie')
    args = ap.parse_args()

    out = os.path.join('runs', args.name)
    with open(os.path.join(out, 'meta.json')) as f:
        meta = json.load(f)
    marl = meta['mode'] == 'marl'

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    from tensorforce import Agent
    if args.checkpoint:
        agent = Agent.load(directory=os.path.join(out, 'agent'), filename=args.checkpoint, format='checkpoint')
    else:
        agent = Agent.load(directory=os.path.join(out, 'agent'), format='checkpoint')
    suffix = ('_' + args.tag) if args.tag else ''

    env = TCEnvironment('data/baseline.npz', seed=0)
    obs = env.reset(from_last=False)
    edges = env.edges
    trace, acts, Vs, Nu_act, Nuloc_act, snaps, snap_t = [], [], [], [], [], [], []

    def snapshot():
        snaps.append(env.sim.fields())
        snap_t.append(env.sim.t)
        Vs_now = env.sim.wall_profile()
        snaps_wall.append(Vs_now)

    snaps_wall = []
    t_start = env.sim.t
    snapshot()
    nA = int(round(args.duration/P.delta_t_action))
    nR = int(round(args.release/P.delta_t_action))
    k_snap = int(round(args.snap_every/P.delta_t_action))
    for a in range(nA + nR):
        if a < nA:
            if marl:
                states = np.array([recentre(obs, i).ravel() for i in range(P.n_seg)])
            else:
                states = obs.ravel()[None, :]
            act = np.asarray(agent.act(states=states, independent=True, deterministic=True)).reshape(P.n_seg)
        else:
            act = np.zeros(P.n_seg)            # controle coupe : paroi uniforme v = 1
        obs, Nu, Nuloc, V = env.step(act, trace=trace)
        acts.append(act)
        Vs.append(V)
        Nu_act.append(Nu)
        Nuloc_act.append(Nuloc)
        if (a + 1) % k_snap == 0 or a == nA - 1 or a == nA + nR - 1:
            snapshot()
        if (a + 1) % 25 == 0:
            print('t = {:6.1f}  Nu_w = {:.5f}  ({})'.format(env.sim.t - t_start, Nu,
                                                            'controle' if a < nA else 'relache'), flush=True)

    tr = np.array(trace)
    res = dict(t=tr[:, 0] - t_start, Nu=tr[:, 1], Nu_in=tr[:, 2], Nu_out=tr[:, 3], E=tr[:, 4],
               actions=np.array(acts), V=np.array(Vs), Nu_act=np.array(Nu_act), Nuloc_act=np.array(Nuloc_act),
               snaps=np.array(snaps), snap_t=np.array(snap_t) - t_start, snap_wall=np.array(snaps_wall),
               r=env.sim.r, z=env.sim.z, duration=args.duration, release=args.release, n_ref=meta['n_ref'])
    np.savez_compressed(os.path.join(out, 'evaluation' + suffix + '.npz'), **res)
    t = res['t']
    ctrl = (t > args.duration - 50) & (t <= args.duration)
    rel = (t > args.duration) & (t > args.duration + args.release - 50)
    summary = dict(Nu_ref=meta['n_ref'],
                   Nu_controlled_last50=float(res['Nu'][ctrl].mean()),
                   Nu_released_last50=float(res['Nu'][rel].mean()) if rel.any() else None)
    summary['reduction_controlled_pct'] = 100*(1 - summary['Nu_controlled_last50']/meta['n_ref'])
    if summary['Nu_released_last50'] is not None:
        summary['reduction_released_pct'] = 100*(1 - summary['Nu_released_last50']/meta['n_ref'])
    summary['checkpoint'] = args.checkpoint or 'dernier'
    with open(os.path.join(out, 'evaluation' + suffix + '.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
