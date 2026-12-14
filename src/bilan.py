#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# bilan.py : rassemble les chiffres cles (reference, etats multiples, apprentissage, evaluation)
# et ecrit runs/resultats_chiffres.tex (macros LaTeX des chiffres cites dans l'article).
#
# Usage : python src/bilan.py > runs/bilan.json      (apres train.py et evaluate.py)

import os
import csv
import json
import numpy as np
import parameters as P

# Phases de l'evaluation longue du point de sauvegarde de l'episode 70 (limites en unites de temps) :
# I = vortex rendus inegaux, II = fusion, III = trois paires sous controle, IV = controle coupe.
PHASES_EP70 = ((0, 300, 'I'), (300, 500, 'II'), (500, 800, 'III'), (800, 1100, 'IV'))


def fr(x, nd=4):
    """Nombre au format francais pour LaTeX : 1{,}6816."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '--'
    s = ('{:.%df}' % nd).format(x)
    if float(s) == 0:                     # pas de "-0,0"
        s = s.lstrip('-')
    return s.replace('.', '{,}')


def load_log(name):
    f = os.path.join('runs', name, 'log.csv')
    if not os.path.exists(f):
        return None
    rows = list(csv.DictReader(open(f), delimiter=';'))
    return dict(nu=np.array([float(r['Nu_last20']) for r in rows]),
                wall=float(rows[-1]['wall_time']) if rows else 0.0)


def kdom_field(F):
    """Nombre de paires de vortex : mode axial dominant de psi a mi-entrefer."""
    psi = np.asarray(F[3])
    sp = np.abs(np.fft.rfft(psi[psi.shape[0]//2]))
    sp[0] = 0.0
    return int(np.argmax(sp))


def metriques(fn):
    """(Nu moyen sur la seconde moitie du controle, Nu moyen sur les 50 dernieres unites apres coupure)."""
    if not os.path.exists(fn):
        return None, None
    e = np.load(fn)
    t, Nu, dur, rel = e['t'], e['Nu'], float(e['duration']), float(e['release'])
    w = (t > dur/2) & (t <= dur)
    wr = (t > dur) & (t > dur + rel - 50)
    return float(Nu[w].mean()), (float(Nu[wr].mean()) if wr.any() else None)


def strategie(name):
    """Diagnostics de la politique evaluee : motif de paroi, stationnarite, nombre de vortex."""
    f = os.path.join('runs', name, 'evaluation.npz')
    if not os.path.exists(f):
        return None
    e = np.load(f)
    dur = float(e['duration'])
    V = np.asarray(e['V'])
    n_ctrl = int(round(dur/P.delta_t_action))
    Vc = V[:n_ctrl] - 1.0
    spec = np.abs(np.fft.rfft(Vc, axis=1))[:, 1:]
    half = Vc[n_ctrl//2:]
    d = dict(
        m_dominant=int(np.argmax(spec.mean(axis=0)) + 1),
        spectre_moyen=[round(float(x), 3) for x in spec.mean(axis=0)],
        ecart_spatial_moyen=float(np.abs(Vc).mean()),
        ecart_spatial_max=float(np.abs(Vc).max()),
        variation_temporelle=float(np.abs(np.diff(half, axis=0)).mean()),
        profil_final=[round(float(x), 3) for x in V[n_ctrl - 1]],
        paires=[(float(t), kdom_field(F)) for t, F in zip(e['snap_t'], e['snaps'])],
    )
    t, Nu = np.asarray(e['t']), np.asarray(e['Nu'])
    ctrl = t <= dur
    d['Nu_min_ctrl'] = float(Nu[ctrl].min())
    d['t_Nu_min'] = float(t[ctrl][np.argmin(Nu[ctrl])])
    return d


def main():
    ref = json.load(open('data/baseline.json'))['Nu_mean_last100']
    val = json.load(open('data/validation.json'))
    st = {d['kdom']: d['Nu'] for d in val['states']}
    out = {}
    lines = ['% Fichier genere par bilan.py -- ne pas modifier a la main.',
             '\\newcommand{\\NuRef}{%s}' % fr(ref)]
    for k, nom in ((3, 'Trois'), (5, 'Cinq'), (6, 'Six')):
        if k in st:
            lines.append('\\newcommand{\\Nu%s}{%s}' % (nom, fr(st[k])))
            lines.append('\\newcommand{\\Pct%s}{%s}' % (nom, fr(100*(1 - st[k]/ref), 1)))
    for name, tag in (('TC_MARL', 'MARL'), ('TC_SARL', 'SARL')):
        lg = load_log(name)
        ev_f = os.path.join('runs', name, 'evaluation.json')
        ev = json.load(open(ev_f)) if os.path.exists(ev_f) else {}
        d = {}
        if lg is not None and len(lg['nu']):
            nu = lg['nu']
            d['episodes'] = len(nu)
            d['debut'] = float(nu[:20].mean())
            d['fin'] = float(nu[-50:].mean())
            d['finPct'] = 100*(1 - d['fin']/ref)
            d['min'] = float(nu.min())
            d['minPct'] = 100*(1 - d['min']/ref)
            d['temps'] = lg['wall']/60
        d['ctrl'], d['rel'] = metriques(os.path.join('runs', name, 'evaluation.npz'))
        d['ctrlPct'] = 100*(1 - d['ctrl']/ref) if d['ctrl'] is not None else None
        d['relPct'] = 100*(1 - d['rel']/ref) if d['rel'] is not None else None
        st_ = strategie(name)
        if st_ is not None:
            d['strategie'] = st_
            pr = st_['paires']
            ctrl_k = [k for (tt, k) in pr if tt <= float(np.load(os.path.join('runs', name, 'evaluation.npz'))['duration']) + 1e-6]
            d['k_fin_ctrl'] = ctrl_k[-1] if ctrl_k else None
            d['k_fin'] = pr[-1][1]
        out[tag] = d
        lines += ['\\newcommand{\\Res%skctrl}{%s}' % (tag, d.get('k_fin_ctrl', '--')),
                  '\\newcommand{\\Res%skrel}{%s}' % (tag, d.get('k_fin', '--'))]
        lines += ['\\newcommand{\\Res%sepisodes}{%s}' % (tag, d.get('episodes', '--')),
                  '\\newcommand{\\Res%sdebut}{%s}' % (tag, fr(d.get('debut'))),
                  '\\newcommand{\\Res%sfin}{%s}' % (tag, fr(d.get('fin'))),
                  '\\newcommand{\\Res%sfinPct}{%s}' % (tag, fr(d.get('finPct'), 1)),
                  '\\newcommand{\\Res%smin}{%s}' % (tag, fr(d.get('min'))),
                  '\\newcommand{\\Res%sminPct}{%s}' % (tag, fr(d.get('minPct'), 1)),
                  '\\newcommand{\\Res%stemps}{%s}' % (tag, fr(d.get('temps'), 0)),
                  '\\newcommand{\\Res%sctrl}{%s}' % (tag, fr(d['ctrl'])),
                  '\\newcommand{\\Res%sctrlPct}{%s}' % (tag, fr(d['ctrlPct'], 1)),
                  '\\newcommand{\\Res%srel}{%s}' % (tag, fr(d['rel'])),
                  '\\newcommand{\\Res%srelPct}{%s}' % (tag, fr(d['relPct'], 1))]
    # politique intermediaire (point de sauvegarde de l'episode 70, evaluation longue)
    fn = os.path.join('runs', 'TC_MARL', 'evaluation_ep70.npz')
    if os.path.exists(fn):
        e = np.load(fn)
        c, r = metriques(fn)
        t, Nu, dur = e['t'], e['Nu'], float(e['duration'])
        w = t <= dur
        imin = int(np.argmin(Nu[w]))
        best = dict(ctrl=c, rel=r, ctrlPct=100*(1 - c/ref), relPct=100*(1 - r/ref) if r else None,
                    min=float(Nu[w][imin]), minPct=100*(1 - Nu[w][imin]/ref), tmin=float(t[w][imin]),
                    duree=dur, strategie=None)
        out['Best'] = best
        lines += ['\\newcommand{\\ResBestctrl}{%s}' % fr(c),
                  '\\newcommand{\\ResBestctrlPct}{%s}' % fr(best['ctrlPct'], 1),
                  '\\newcommand{\\ResBestrel}{%s}' % fr(r),
                  '\\newcommand{\\ResBestrelPct}{%s}' % fr(best['relPct'], 1),
                  '\\newcommand{\\ResBestmin}{%s}' % fr(best['min']),
                  '\\newcommand{\\ResBestminPct}{%s}' % fr(best['minPct'], 1),
                  '\\newcommand{\\ResBesttmin}{%s}' % fr(best['tmin'], 0),
                  '\\newcommand{\\ResBestduree}{%s}' % fr(dur, 0)]
        for a_, b_, lab in PHASES_EP70:
            best['phase' + lab] = float(Nu[(t > a_) & (t <= b_)].mean())
        lines += ['\\newcommand{\\ResPhaseI}{%s}' % fr(best['phaseI']),
                  '\\newcommand{\\ResPhaseIPct}{%s}' % fr(100*(1 - best['phaseI']/ref), 1),
                  '\\newcommand{\\ResPhaseIII}{%s}' % fr(best['phaseIII']),
                  '\\newcommand{\\ResPhaseIIIPct}{%s}' % fr(100*(1 - best['phaseIII']/ref), 1),
                  '\\newcommand{\\ResPhaseIIIvsTroisPct}{%s}' % fr(100*(1 - best['phaseIII']/st[3]), 1)]
    # balayage des points de sauvegarde (reduction sur la seconde moitie d'une evaluation de 400)
    import glob, re
    for name, tag, per in (('TC_MARL', 'MARL', 10), ('TC_SARL', 'SARL', 20)):
        files = [(int(re.search(r'_ck(\d+)\.npz$', fn).group(1))*per, fn)
                 for fn in glob.glob(os.path.join('runs', name, 'evaluation_ck*.npz'))]
        if os.path.exists(os.path.join('runs', name, 'evaluation_ep70.npz')):
            files.append((70, os.path.join('runs', name, 'evaluation_ep70.npz')))
        ck = open(os.path.join('runs', name, 'agent', 'checkpoint')).read()
        ep_last = int(re.search(r'agent-(\d+)', ck).group(1))*per
        lines.append('\\newcommand{\\Res%sdernierEp}{%d}' % (tag, ep_last))
        if os.path.exists(os.path.join('runs', name, 'evaluation.npz')):
            files.append((ep_last, os.path.join('runs', name, 'evaluation.npz')))
        pts = []
        for ep, fn in files:
            e = np.load(fn)
            w = (e['t'] > 200) & (e['t'] <= 400)
            pts.append((ep, 100*(1 - float(e['Nu'][w].mean())/ref)))
        if pts:
            pts.sort()
            out.setdefault('balayage', {})[tag] = pts
            kb = max(pts, key=lambda p: p[1])
            lines += ['\\newcommand{\\Res%sbalEp}{%d}' % (tag, kb[0]),
                      '\\newcommand{\\Res%sbalPct}{%s}' % (tag, fr(kb[1], 1))]
            if tag == 'MARL':                       # points cites dans l'article (figure des episodes)
                dp = dict(pts)
                for ep, mot in ((30, 'Trente'), (250, 'DeuxCentCinquante'), (320, 'TroisCentVingt'),
                                (440, 'QuatreCentQuarante')):
                    if ep in dp:
                        lines.append('\\newcommand{\\ResMARLep%sPct}{%s}' % (mot, fr(dp[ep], 1)))
    os.makedirs('runs', exist_ok=True)
    with open(os.path.join('runs', 'resultats_chiffres.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(json.dumps(dict(ref=ref, states=st, runs=out), indent=1))


if __name__ == '__main__':
    main()
