#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# train.py : apprentissage PPO (tensorforce), mono-agent (SARL) ou multi-agent (MARL).
#
# MARL : les n_seg agents d'une meme simulation partagent une seule politique. Chacun voit les
#   sondes recentrees sur son segment et choisit la vitesse de son segment. Pour W simulations
#   en parallele, l'agent tensorforce gere W * n_seg interactions paralleles, appelees en lot
#   (agent.act / agent.observe avec parallel=[...]) : une seule simulation sert n_seg agents,
#   sans fichiers de synchronisation.
# SARL : un agent par simulation, qui voit toutes les sondes et choisit les n_seg vitesses.
#
# Usage :
#   python src/train.py --mode marl --episodes 500 --workers 2
#   python src/train.py --mode sarl --episodes 500 --workers 4
#   python src/train.py --mode marl --episodes 500 --workers 2 --resume --seed 1
#     (reprise d'un entrainement interrompu au dernier point de sauvegarde : agent, journal et
#      historique repartent de l'episode correspondant ; les episodes joues apres ce point sont refaits)

import os
import sys
import csv
import json
import time
import shutil
import argparse
import multiprocessing as mp
import numpy as np
import parameters as P
from tc_env import worker, recentre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['marl', 'sarl'], default='marl')
    ap.add_argument('--episodes', type=int, default=500, help='nombre d episodes CFD')
    ap.add_argument('--workers', type=int, default=2, help='simulations CFD en parallele')
    ap.add_argument('--nb_act', type=int, default=P.nb_actuations, help='actions par episode')
    ap.add_argument('--name', default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save_every', type=int, default=5, help='sauvegarde tous les n tours')
    ap.add_argument('--resume', action='store_true',
                    help='reprend un entrainement interrompu au dernier point de sauvegarde')
    args = ap.parse_args()

    marl = args.mode == 'marl'
    W = args.workers
    nb_act = args.nb_act
    name = args.name or 'TC_' + args.mode.upper()
    out = os.path.join('runs', name)
    os.makedirs(out, exist_ok=True)

    # Reprise : l'historique est ecrit en meme temps que l'agent, il donne donc le nombre
    # d'episodes deja faits au dernier point de sauvegarde.
    n_done, t_offset, kept_rows, hist_Nu, hist_act = 0, 0.0, [], [], []
    if args.resume:
        h = np.load(os.path.join(out, 'history.npz'))
        hist_Nu, hist_act = list(h['Nu']), list(h['actions'])
        n_done = len(hist_Nu)
        if n_done == 0 or n_done % (W*args.save_every):
            sys.exit('reprise impossible : {} episodes ne tombent pas sur un point de sauvegarde'.format(n_done))
        with open(os.path.join(out, 'log.csv'), newline='') as f:
            kept_rows = [r for r in list(csv.reader(f, delimiter=';'))[1:] if int(r[0]) <= n_done]
        if len(kept_rows) != n_done:
            sys.exit('reprise impossible : journal incomplet ({} lignes pour {} episodes)'.format(
                len(kept_rows), n_done))
        t_offset = float(kept_rows[-1][-1])
        for fn in ('log.csv', 'meta.json'):            # copies d'origine, gardees une seule fois
            dst = os.path.join(out, fn.replace('.', '_avant_reprise.'))
            if not os.path.exists(dst):
                shutil.copyfile(os.path.join(out, fn), dst)

    with open('data/baseline.json') as f:
        base = json.load(f)
    n_ref = base['Nu_mean_last100']            # Nu_w de reference
    m = 1.0/(n_ref - 1.0)                      # recompense 1 <=> retour au regime laminaire
    beta = P.beta_local

    # Processus CFD (lances avant TensorFlow, contexte 'spawn')
    ctx = mp.get_context('spawn')
    conns, procs = [], []
    for w in range(W):
        a, b = ctx.Pipe()
        p = ctx.Process(target=worker, args=(b, 'data/baseline.npz', 1000*args.seed + w), daemon=True)
        p.start()
        conns.append(a)
        procs.append(p)

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    from tensorforce import Agent

    nobs = 3*P.probes[0]*P.probes[1]
    nact = 1 if marl else P.n_seg
    Npar = W*P.n_seg if marl else W
    agent = Agent.create(
        agent='ppo',
        states=dict(type='float', shape=(nobs,)),
        actions=dict(type='float', shape=(nact,), min_value=-1.0, max_value=1.0),
        max_episode_timesteps=nb_act,
        network=P.network, baseline=P.network,
        parallel_interactions=Npar,
        **P.ppo)
    if args.resume:
        # le dernier point de sauvegarde doit correspondre a l'historique (agent-N <=> N*W*save_every episodes)
        ckpt = os.path.basename(tf.train.latest_checkpoint(os.path.join(out, 'agent')))
        if int(ckpt.split('-')[-1])*W*args.save_every != n_done:
            sys.exit('reprise impossible : {} ne correspond pas a {} episodes'.format(ckpt, n_done))
        # poids, etat de l'optimiseur et compteurs ; le compteur de sauvegardes est relu lui aussi,
        # les points suivants prennent donc les numeros suivants (rien n'est ecrase)
        agent.restore(directory=os.path.join(out, 'agent'), format='checkpoint')

    meta = dict(mode=args.mode, workers=W, episodes=args.episodes, nb_act=nb_act, n_ref=n_ref, m=m,
                beta=beta, parallel=Npar, params={k: getattr(P, k) for k in dir(P)
                                                   if not k.startswith('_') and isinstance(getattr(P, k), (int, float, str, tuple))})
    if args.resume:
        with open(os.path.join(out, 'meta.json')) as f:     # historique des reprises successives
            old = json.load(f)
        resumes = old.get('resumes', [])
        if not resumes and 'resumed_from_episode' in old:
            resumes = [dict(from_episode=old['resumed_from_episode'], seed=old.get('resume_seed'),
                            checkpoint=old.get('resume_checkpoint'))]
        resumes = [r for r in resumes if r['from_episode'] < n_done]    # reprises remplacees par celle-ci
        resumes.append(dict(from_episode=n_done, seed=args.seed, checkpoint=ckpt))
        meta.update(resumes=resumes, resume_checkpoint=ckpt)
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)

    logf = open(os.path.join(out, 'log.csv'), 'w', newline='')
    logw = csv.writer(logf, delimiter=';')
    logw.writerow(['episode', 'round', 'worker', 'from_last', 'Nu_mean', 'Nu_last20', 'Nu_final',
                   'reward_mean', 'wall_time'])
    logw.writerows(kept_rows)
    logf.flush()

    n_rounds = int(np.ceil(args.episodes/W))
    parallel = list(range(Npar))
    t0 = time.time() - t_offset
    episode = n_done
    print('Mode {} | {} simulations | {} interactions paralleles | Nu_ref = {:.5f}'.format(
        args.mode.upper(), W, Npar, n_ref), flush=True)
    if args.resume:
        print('Reprise a l\'episode {} ({}, mises a jour deja faites : {})'.format(
            n_done, meta['resume_checkpoint'], agent.updates), flush=True)

    for rnd in range(n_done//W, n_rounds):
        for c in conns:
            c.send(('reset', None))
        obs = [c.recv() for c in conns]
        Nu_traj = np.zeros((W, nb_act))
        act_traj = np.zeros((W, nb_act, P.n_seg))
        rew_sum = np.zeros(W)
        for t in range(nb_act):
            if marl:
                states = np.array([recentre(obs[w], i).ravel() for w in range(W) for i in range(P.n_seg)])
            else:
                states = np.array([obs[w].ravel() for w in range(W)])
            actions = np.asarray(agent.act(states=states, parallel=parallel)).reshape(W, P.n_seg)
            for w, c in enumerate(conns):
                c.send(('step', actions[w]))
            rewards = []
            for w, c in enumerate(conns):
                o, Nu, Nuloc, V = c.recv()
                obs[w] = o
                if marl:
                    r = m*(n_ref - ((1.0 - beta)*Nu + beta*Nuloc))
                else:
                    r = np.array([m*(n_ref - Nu)])
                rewards.extend(r.tolist())
                rew_sum[w] += r.mean()
                Nu_traj[w, t] = Nu
                act_traj[w, t] = actions[w]
            terminal = [1 if t == nb_act - 1 else 0]*Npar
            agent.observe(reward=rewards, terminal=terminal, parallel=parallel)
        for c in conns:
            c.send(('end', None))
        from_last = [c.recv() for c in conns]

        for w in range(W):
            episode += 1
            logw.writerow([episode, rnd + 1, w, int(from_last[w]), Nu_traj[w].mean(),
                           Nu_traj[w, -20:].mean(), Nu_traj[w, -1], rew_sum[w]/nb_act, time.time() - t0])
            hist_Nu.append(Nu_traj[w])
            hist_act.append(act_traj[w])
        logf.flush()
        print('tour {:4d} | episodes {:4d} | Nu (20 dernieres actions) = {} | {:.0f} s'.format(
            rnd + 1, episode, ' '.join('{:.4f}'.format(Nu_traj[w, -20:].mean()) for w in range(W)),
            time.time() - t0), flush=True)

        if (rnd + 1) % args.save_every == 0 or rnd == n_rounds - 1:
            agent.save(directory=os.path.join(out, 'agent'), format='checkpoint')
            np.savez_compressed(os.path.join(out, 'history.npz'), Nu=np.array(hist_Nu), actions=np.array(hist_act))

    logf.close()
    agent.close()
    for c in conns:
        c.send(('close', None))
    for p in procs:
        p.join(timeout=10)
    print('Termine en {:.0f} s'.format(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
