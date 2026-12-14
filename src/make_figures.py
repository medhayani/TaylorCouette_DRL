#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# make_figures.py : figures de l'article, du rapport et de la presentation (dossier figures/).
#
# Usage :
#   python src/make_figures.py physique      # figures independantes de l'apprentissage
#   python src/make_figures.py apprentissage # courbes d'apprentissage et evaluation (apres train/evaluate)
#   python src/make_figures.py article   # figures supplementaires de l'article (fig_art_*)
#   python src/make_figures.py tout

import os
import sys
import json
import shutil
import re
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import parameters as P
from tc_solver import TaylorCouette
from actuators import wall_profile

warnings.simplefilter('ignore')
FIG = 'figures'
os.makedirs(FIG, exist_ok=True)

# ----------------------------------------------------------------------------- style
# Style des articles de physique : textes composes par LaTeX (Computer Modern), courbes en noir,
# puis rouge, bleu, vert ; cadre noir complet, graduations vers l'interieur, pas de grille.
C1, C2, C3, C4, C5 = 'k', '#d62728', '#1f4fd6', '#2a9d2a', '#8e44ad'
INK, INK2, GRID, AXIS = 'k', '#333333', '#d0d0d0', 'k'
CMAP_V = plt.get_cmap('RdBu_r')                 # vitesse azimutale v
CMAP_DIV = plt.get_cmap('RdBu_r')               # vitesse de paroi, ecart a la moyenne
USETEX = shutil.which('latex') is not None      # LaTeX installe (MiKTeX sous Windows) : vrai rendu LaTeX
plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'font.family': 'serif',
    'axes.edgecolor': 'k', 'axes.labelcolor': 'k', 'axes.linewidth': 0.8, 'text.color': 'k',
    'xtick.color': 'k', 'ytick.color': 'k', 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True, 'axes.spines.top': True, 'axes.spines.right': True,
    'axes.grid': False, 'axes.axisbelow': True, 'lines.linewidth': 1.3, 'legend.frameon': False,
    'savefig.dpi': 200, 'figure.dpi': 110})
if USETEX:
    plt.rcParams.update({'text.usetex': True, 'font.serif': ['Computer Modern Roman'],
                         'text.latex.preamble': r'\usepackage{amsmath}'})
else:                                           # sans LaTeX (WSL) : polices Computer Modern de matplotlib
    plt.rcParams.update({'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                         'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False})
W_FULL = 6.3


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, name + '.png'), bbox_inches='tight')
    plt.close(fig)
    print('  ->', name, flush=True)


def end_label(ax, x, y, text, color=INK, dy=0.0, ha='left', outside=False):
    """Etiquette directe en bout de courbe (texte en encre, pas dans la couleur de la serie).
    outside=True : etiquette placee juste a droite du cadre, a la hauteur y."""
    if outside:
        ax.annotate(text, (1.0, y), xycoords=('axes fraction', 'data'), xytext=(4, dy),
                    textcoords='offset points', va='center', ha='left', fontsize=8, color=color)
        return
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords='offset points', va='center', ha=ha,
                fontsize=8, color=color)


def field_panel(ax, r, z, F, vmin=0.0, vmax=1.5, title=None, psi=True, wall=None):
    """Champ de vitesse azimutale v(z, r) + lignes de courant (isovaleurs de psi)."""
    zz = np.append(z, P.Lz)
    v = np.concatenate([F[2], F[2][:, :1]], axis=1)
    ps = np.concatenate([F[3], F[3][:, :1]], axis=1)
    Z, R = np.meshgrid(zz, r)
    im = ax.contourf(Z, R, v, levels=np.linspace(vmin, vmax, 31), cmap=CMAP_V, extend='both')
    if psi and np.abs(ps).max() > 1e-6:
        lev = np.linspace(-np.abs(ps).max(), np.abs(ps).max(), 14)
        lev = lev[np.abs(lev) > 1e-9]
        ax.contour(Z, R, ps, levels=lev, colors=INK, linewidths=0.45)
    ax.set_aspect('equal')
    ax.set_xlim(0, P.Lz)
    ax.set_ylim(r.min(), r.max())
    ax.grid(False)
    ax.set_yticks([1.0, 1.5, 2.0])
    ax.set_xticks(np.arange(0, 7))
    if title:
        ax.set_title(title, loc='left', fontsize=8, color=INK2, pad=2)
    return im


# ============================================================================= physique
def fig_neutral():
    cv = np.load('data/validation_curves.npz')
    val = json.load(open('data/validation.json'))
    lsa = [d for d in val['lsa'] if d['eta'] == 0.5 and d['N'] == 40][0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 2.4), gridspec_kw={'wspace': 0.36})
    a.plot(cv['neutral_k'], cv['neutral_Re'], color=C1)
    a.fill_between(cv['neutral_k'], cv['neutral_Re'], 400, color=C1, alpha=0.08, lw=0)
    a.plot(lsa['k_c'], lsa['Re_c'], 'o', color=C1, ms=5)
    a.annotate('$Re_c = {:.2f}$, $k_c = {:.3f}$'.format(lsa['Re_c'], lsa['k_c']), (lsa['k_c'], lsa['Re_c']),
               xytext=(1.35, 18), textcoords='data', fontsize=8,
               arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6, shrinkA=1, shrinkB=3))
    a.axhline(P.Re, color=INK2, ls='--', lw=1)
    a.text(1.35, P.Re + 8, '$Re = {:.0f}$ (this study)'.format(P.Re), ha='left', fontsize=8, color=INK2)
    a.text(5.4, 320, 'Taylor vortices\n(unstable Couette flow)', fontsize=8, color=INK2, ha='center')
    a.text(7.9, 52, 'stable Couette flow', fontsize=8, color=INK2, ha='right')
    a.set_xlim(1.2, 8)
    a.set_ylim(0, 400)
    a.set_xlabel('$k$')
    a.set_ylabel('$Re$')
    a.set_title('(a) neutral curve, $\\eta = 0.5$', loc='left')
    for key, col, lab in (('sigma_Re165', C1, '$Re = 165$'), ('sigma_Re80', C2, '$Re = 80$')):
        b.plot(cv['sigma_k'], cv[key], color=col, label=lab)
    b.axhline(0, color=AXIS, lw=0.8)
    ks = np.arange(1, 10)
    from linear_stability import growth_rate
    b.plot(ks, [growth_rate(P.eta, P.Re, k, 32) for k in ks], 'o', color=C1, ms=4,
           label='integer $k$ ($L_z = 2\\pi$)')
    b.set_xlabel('$k$')
    b.set_ylabel('$\\sigma$')
    b.set_title('(b) linear growth rate', loc='left')
    b.legend(loc='lower left', fontsize=7)
    b.set_ylim(-0.6, 0.4)
    b.set_xlim(0, 10.2)
    save(fig, 'fig_neutral')


def fig_baseline():
    h = np.load('data/baseline_history.npz')
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 2.3))
    a.semilogy(h['t'], h['E'], color=C1)
    from linear_stability import growth_rate
    s4 = growth_rate(P.eta, P.Re, 4, 32)
    t = np.array([5, 25])
    i = np.argmin(np.abs(h['t'] - 15))
    a.semilogy(t, h['E'][i]*np.exp(2*s4*(t - 15)), '--', color=INK2, lw=1)
    a.text(18, h['E'][i]*np.exp(2*s4*(10 - 15)), 'slope $2\\sigma_{k=4}$\n(linear theory)', fontsize=8, color=INK2,
           va='center')
    a.set_xlim(0, 120)
    a.set_xlabel('$t$')
    a.set_ylabel('$E$')
    a.set_title('(a) growth and saturation', loc='left')
    b.plot(h['t'], h['Nu'], color=C1)
    b.axhline(1.0, color=INK2, ls=':', lw=1)
    b.text(780, 1.03, 'laminar Couette flow, $G/G_\\mathrm{lam} = 1$', ha='right', fontsize=8, color=INK2)
    nu = json.load(open('data/baseline.json'))['Nu_mean_last100']
    end_label(b, 770, nu, '{:.4f}'.format(nu), dy=8, ha='right')
    b.set_xlim(0, 800)
    b.set_ylim(0.9, 2.1)
    b.set_xlabel('$t$')
    b.set_ylabel('$G/G_\\mathrm{lam}$')
    b.set_title('(b) normalized torque', loc='left')
    save(fig, 'fig_baseline')


def fig_snapshots():
    s = np.load('data/baseline_snapshots.npz')
    times, F, r, z = s['times'], s['fields'], s['r'], s['z']
    fig, axs = plt.subplots(len(times), 1, figsize=(W_FULL, 1.0*len(times) + 0.4), sharex=True)
    for ax, t, f in zip(axs, times, F):
        im = field_panel(ax, r, z, f, title='$t = {:.0f}$'.format(t))
        ax.set_ylabel('$r$')
    axs[-1].set_xlabel('$z$')
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02, ticks=[0, 0.5, 1.0, 1.5])
    cb.set_label('$v$')
    save(fig, 'fig_snapshots')


def fig_profiles():
    sim = TaylorCouette(**P.solver_kwargs())
    sim.load('data/baseline.npz')
    ur_h, _ = sim.velocity()
    om_h = sim.v/sim.rc
    conv = sim.r**3*sim.zmean_product(ur_h, om_h)/sim.J_lam
    diff = -sim.r**3*sim.nu*(sim.D1 @ np.real(om_h[:, 0]))/sim.J_lam
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 2.4))
    om_mean = np.real(om_h[:, 0])
    om_lam = sim.v_lam/sim.r
    a.plot(om_lam, sim.r, color=INK2, ls='--', lw=1.2, label='$\\omega_\\mathrm{lam}$')
    a.plot(om_mean, sim.r, color=C1, label='$\\langle\\omega\\rangle_z$')
    a.set_xlabel('$\\omega = v/r$')
    a.set_ylabel('$r$')
    a.set_title('(a) mean profile', loc='left')
    a.legend(loc='upper right')
    b.plot(conv, sim.r, color=C2, label='$r^3\\langle u_r\\omega\\rangle_z$')
    b.plot(diff, sim.r, color=C3, label='$-\\nu r^3\\partial_r\\langle\\omega\\rangle_z$')
    b.plot(conv + diff, sim.r, color=C1, label='$J^\\omega$')
    mid = len(sim.r)//2
    i_hi, i_lo = np.argmin(np.abs(sim.r - 1.57)), np.argmin(np.abs(sim.r - 1.43))
    b.text(diff[i_hi] + 0.07, sim.r[i_hi], 'diffusion', ha='left', va='center', fontsize=8)
    b.text(conv[i_lo] - 0.07, sim.r[i_lo], 'convection', ha='right', va='center', fontsize=8)
    b.text((conv + diff)[mid] + 0.06, 1.5, 'total\n$G/G_\\mathrm{{lam}} = {:.4f}$'.format((conv + diff).mean()),
           ha='left', va='center', fontsize=8)
    b.set_xlabel('$J^\\omega(r) / J^\\omega_\\mathrm{lam}$')
    b.set_title('(b) angular momentum transport', loc='left')
    b.set_xlim(-0.1, 2.45)
    b.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    save(fig, 'fig_profiles')


def fig_schemes():
    cv = np.load('data/validation_curves.npz')
    val = json.load(open('data/validation.json'))
    fig, ax = plt.subplots(figsize=(W_FULL, 2.4))
    cols = [C2, C3, C4, C1, C5]
    for i, s in enumerate(val['schemes']):
        t, Nu = cv['scheme{}_t'.format(i)], cv['scheme{}_Nu'.format(i)]
        ok = np.isfinite(Nu)
        lab = '{} ($N_r$={}, $\\Delta t$={})'.format('IMEX-RK3' if s['scheme'] == 'imexrk3' else 'SBDF2',
                                                    s['Nr'], s['dt'])
        ax.plot(t[ok], Nu[ok], color=cols[i], label=lab, lw=1.3 if s['scheme'] == 'sbdf2' else 1.1)
        if not ok.all() or Nu[ok][-1] > 2.5:
            ax.plot(t[ok][-1], min(Nu[ok][-1], 2.45), 'x', color=cols[i], ms=7, mew=1.6)
    ax.set_ylim(0.9, 2.5)
    ax.set_xlim(0, 400)
    ax.set_xlabel('$t$')
    ax.set_ylabel('$G/G_\\mathrm{lam}$')
    ax.legend(loc='lower right', ncol=2, fontsize=7)
    ax.set_title('Long-time stability ($\\times$: divergence)', loc='left')
    save(fig, 'fig_schemes')


def fig_states():
    val = json.load(open('data/validation.json'))
    st = {d['kdom']: d['Nu'] for d in val['states'] if d['kdom'] > 0}
    sim = TaylorCouette(**P.solver_kwargs())
    sim.initialize(amp=0.0)
    sim.v[1:-1, 3] = 1e-2*(1 - sim.x[1:-1]**2)
    for _ in range(int(round(600/P.dt))):
        sim.step()
    F3 = sim.fields()
    base = TaylorCouette(**P.solver_kwargs())
    base.load('data/baseline.npz')
    F4 = base.fields()
    fig = plt.figure(figsize=(W_FULL, 2.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1.15], wspace=0.28, hspace=0.35)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[1, 0])
    field_panel(a1, sim.r, sim.z, F4, title='4 vortex pairs (reference), $G/G_\\mathrm{{lam}} = {:.4f}$'.format(st.get(4, np.nan)))
    field_panel(a2, sim.r, sim.z, F3, title='3 vortex pairs, $G/G_\\mathrm{{lam}} = {:.4f}$'.format(st.get(3, np.nan)))
    a1.set_ylabel('$r$')
    a2.set_ylabel('$r$')
    a2.set_xlabel('$z$')
    b = fig.add_subplot(gs[:, 1])
    ks = sorted(st)
    pct = [100*(st[k]/st[4] - 1) for k in ks]
    cols = [INK2 if k == 4 else C1 for k in ks]
    b.bar(range(len(ks)), pct, color=cols, width=0.6)
    for i, (k, p) in enumerate(zip(ks, pct)):
        lab = 'ref.' if k == 4 else r'${:.1f}\%$'.format(p)
        b.text(i, p - 0.12 if p < -0.05 else 0.12, lab, ha='center', va='top' if p < -0.05 else 'bottom', fontsize=7)
    b.axhline(0, color=AXIS, lw=0.8)
    b.set_xticks(range(len(ks)))
    b.set_xticklabels([str(k) for k in ks])
    b.set_ylim(-5.4, 0.8)
    b.set_xlim(-0.8, len(ks) - 0.2)
    b.set_xlabel('vortex pairs')
    b.set_ylabel('$G/G_\\mathrm{ref} - 1$ ($\\%$)')
    b.set_title('stable states', loc='left')
    save(fig, 'fig_states')


def fig_forcing():
    cv = np.load('data/validation_curves.npz')
    val = json.load(open('data/validation.json'))
    nref = json.load(open('data/baseline.json'))['Nu_mean_last100']
    n3 = [d['Nu'] for d in val['states'] if d['kdom'] == 3][0]
    fig, ax = plt.subplots(figsize=(W_FULL, 2.6))
    cols = [C1, C2, C3, C4]
    for i, f in enumerate(val['forcing']):
        t, Nu = cv['forcing{}_t'.format(f['kf'])], cv['forcing{}_Nu'.format(f['kf'])]
        ax.plot(t, Nu, color=cols[i], label='$m = {}$'.format(f['kf']))
    ax.axvspan(0, 400, color=GRID, alpha=0.5, lw=0)
    ax.text(200, 2.07, 'fixed forcing, $a_i = \\cos(2\\pi m (i+1/2)/10)$', ha='center', fontsize=8, color=INK2)
    ax.text(600, 2.07, 'uniform wall (released)', ha='center', fontsize=8, color=INK2)
    ax.axhline(nref, color=INK2, ls='--', lw=1)
    ax.axhline(n3, color=INK2, ls=':', lw=1)
    ax.text(780, nref + 0.012, '4 pairs (reference): $m = 2, 4$', ha='right', fontsize=7, color=INK2)
    ax.text(780, n3 - 0.014, '3 pairs: $m = 1, 3$', ha='right', va='top', fontsize=7, color=INK2)
    ax.set_xlim(0, 800)
    ax.set_ylim(1.5, 2.12)
    ax.set_xlabel('$t$')
    ax.set_ylabel('$G/G_\\mathrm{lam}$')
    ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.62))
    save(fig, 'fig_forcing')


def fig_actuator():
    z = np.linspace(0, P.Lz, 2000, endpoint=False)
    rng = np.random.RandomState(3)
    a_rand = rng.uniform(-1, 1, P.n_seg)
    a_f1 = np.cos(2*np.pi*(np.arange(P.n_seg) + 0.5)/P.n_seg)
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.2), sharey=True)
    for ax, a, title in ((axs[0], a_rand, '(a) random actions'), (axs[1], a_f1, '(b) $m = 1$ pattern')):
        prof, V = wall_profile(a, z, P.Lz, P.ampl, P.smooth_dx)
        for j in range(P.n_seg + 1):
            ax.axvline(j*P.Lz/P.n_seg, color=GRID, lw=0.8, zorder=0)
        ax.plot(z, prof, color=C1)
        ax.axhline(1.0, color=INK2, ls='--', lw=1)
        ax.axhspan(1 - P.ampl, 1 + P.ampl, color=C1, alpha=0.06, lw=0)
        ax.set_title(title, loc='left')
        ax.text(0.98, 0.025, r'$\langle v(r_i, z) \rangle_z = {:.4f}$'.format(prof.mean()), transform=ax.transAxes,
                ha='right', va='bottom', fontsize=7.5, color=INK2)
        ax.set_xlabel('$z$')
        ax.set_xlim(0, P.Lz)
        ax.grid(False)
    axs[0].set_ylabel('$v(r_i, z)$')
    axs[0].set_ylim(0.4, 1.6)
    save(fig, 'fig_actuator')


def fig_probes():
    sim = TaylorCouette(**P.solver_kwargs())
    sim.load('data/baseline.npz')
    sim.make_probes(*P.probes)
    F = sim.fields()
    fig, ax = plt.subplots(figsize=(W_FULL, 1.6))
    im = field_panel(ax, sim.r, sim.z, F)
    R, Z = np.meshgrid(sim.rp, sim.zp, indexing='ij')
    ax.plot(Z.ravel(), R.ravel(), '.', color='#ffffff', ms=3.2, mec=INK, mew=0.3)
    for j in range(P.n_seg + 1):
        ax.axvline(j*P.Lz/P.n_seg, color=C2, lw=1.0)
    for j in range(P.n_seg):
        ax.text((j + 0.5)*P.Lz/P.n_seg, 2.04, str(j + 1), ha='center', va='bottom', fontsize=7, color=INK,
                clip_on=False)
    ax.text(0, 2.3, 'segment $j$', ha='left', va='bottom', fontsize=7, color=INK2, clip_on=False)
    ax.set_ylim(1.0, 2.0)
    ax.set_xlabel('$z$')
    ax.set_ylabel('$r$')
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01, ticks=[0, 0.5, 1.0, 1.5]).set_label('$v$')
    save(fig, 'fig_probes')


# ============================================================================= apprentissage
def load_log(name):
    import csv
    rows = list(csv.DictReader(open(os.path.join('runs', name, 'log.csv')), delimiter=';'))
    ep = np.array([int(r['episode']) for r in rows])
    nu = np.array([float(r['Nu_last20']) for r in rows])
    fl = np.array([int(r['from_last']) for r in rows])
    return ep, nu, fl


def moving(x, w):
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        out[i] = np.mean(x[max(0, i - w + 1):i + 1])
    return out


def fig_learning():
    nref = json.load(open('data/baseline.json'))['Nu_mean_last100']
    val = json.load(open('data/validation.json'))
    n3 = [d['Nu'] for d in val['states'] if d['kdom'] == 3][0]
    fig, ax = plt.subplots(figsize=(W_FULL, 2.7))
    for name, col, lab in (('TC_MARL', C1, 'MARL, 10 agents'), ('TC_SARL', C2, 'SARL, 1 agent')):
        if not os.path.exists(os.path.join('runs', name, 'log.csv')):
            continue
        ep, nu, fl = load_log(name)
        ax.plot(ep, nu, '.', color=col, ms=2.5, alpha=0.35)
        mv = moving(nu, 20)
        ax.plot(ep, mv, color=col, label=lab + ' (20-episode moving average)')
        end_label(ax, ep[-1], mv[-1], '{:.3f}'.format(mv[-1]), outside=True)
    ax.axhline(nref, color=INK2, ls='--', lw=1, label='reference (4 pairs)')
    ax.axhline(n3, color=INK2, ls=':', lw=1, label='3-pair state')
    meta_f = os.path.join('runs', 'TC_MARL', 'meta.json')
    resumes = json.load(open(meta_f)).get('resumes', []) if os.path.exists(meta_f) else []
    if resumes:                                   # reprise de l'entrainement MARL depuis un point de sauvegarde
        e0 = resumes[0]['from_episode']
        ax.axvline(e0, color=INK2, lw=0.8, ls='-.')
        ax.text(e0 + 4, 0.97, 'MARL resumed\n(episode {})'.format(e0), transform=ax.get_xaxis_transform(),
                ha='left', va='top', fontsize=7.5, color=INK2)
    ax.set_xlabel('CFD episode')
    ax.set_ylabel('$G/G_\\mathrm{lam}$')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, 'fig_learning')


def fig_evaluation(entries=None, fname='fig_evaluation'):
    """Nu_w pendant l'evaluation deterministe (zone grisee : controle actif), puis apres coupure."""
    if entries is None:
        entries = (('TC_MARL', '', C1, 'MARL, last checkpoint (episode {})'.format(dernier_point('TC_MARL', 10))),
                   ('TC_SARL', '', C2, 'SARL, final policy (episode {})'.format(dernier_point('TC_SARL', 20))))
    nref = json.load(open('data/baseline.json'))['Nu_mean_last100']
    val = json.load(open('data/validation.json'))
    n3 = [d['Nu'] for d in val['states'] if d['kdom'] == 3][0]
    fig, ax = plt.subplots(figsize=(W_FULL, 2.5))
    done = False
    for name, tag, col, lab in entries:
        f = os.path.join('runs', name, 'evaluation' + ('_' + tag if tag else '') + '.npz')
        if not os.path.exists(f):
            continue
        e = np.load(f)
        ax.plot(e['t'], e['Nu'], color=col, label=lab, lw=1.2)
        dur = float(e['duration'])
        done = True
    if not done:
        plt.close(fig)
        return
    ax.axvspan(0, dur, color=GRID, alpha=0.5, lw=0)
    ax.axhline(nref, color=INK2, ls='--', lw=1, label='reference (4 pairs)')
    ax.axhline(n3, color=INK2, ls=':', lw=1, label='3-pair state')
    lo, hi = ax.get_ylim()
    top = max(hi, nref) + 0.06*(max(hi, nref) - lo)
    ax.set_ylim(lo, top)
    ax.text(dur/2, 0.95, 'deterministic policy', ha='center', va='top', fontsize=8, color=INK2,
            transform=ax.get_xaxis_transform())
    ax.text(dur + 8, 0.95, 'control off', ha='left', va='top', fontsize=8, color=INK2,
            transform=ax.get_xaxis_transform())
    ax.set_xlim(0, e['t'][-1])
    ax.set_xlabel('$t$')
    ax.set_ylabel('$G/G_\\mathrm{lam}$')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5)
    save(fig, fname)


def dernier_point(name, ep_per_ck):
    """Episode du dernier point de sauvegarde (fichier checkpoint de Tensorforce)."""
    txt = open(os.path.join('runs', name, 'agent', 'checkpoint')).read()
    return int(re.search(r'agent-(\d+)', txt).group(1))*ep_per_ck


def fig_sweep():
    """Reduction du couple en evaluation deterministe (400 unites de temps) en fonction de l'episode."""
    import glob
    fig, ax = plt.subplots(figsize=(W_FULL, 2.4))
    any_ = False
    for name, col, lab, ep_per_ck in (('TC_MARL', C1, 'MARL', 10), ('TC_SARL', C2, 'SARL', 20)):
        pts = []
        files = [(int(re.search(r'_ck(\d+)\.npz$', fn).group(1))*ep_per_ck, fn)
                 for fn in glob.glob(os.path.join('runs', name, 'evaluation_ck*.npz'))]
        if os.path.exists(os.path.join('runs', name, 'evaluation_ep70.npz')):
            files.append((70, os.path.join('runs', name, 'evaluation_ep70.npz')))
        if os.path.exists(os.path.join('runs', name, 'evaluation.npz')):
            files.append((dernier_point(name, ep_per_ck), os.path.join('runs', name, 'evaluation.npz')))
        for ep, fn in files:
            e = np.load(fn)
            w = (e['t'] > 200) & (e['t'] <= 400)      # meme fenetre pour toutes les evaluations
            pts.append((ep, 100*(1 - e['Nu'][w].mean()/float(e['n_ref']))))
        if not pts:
            continue
        pts.sort()
        x, y = np.array(pts).T
        ax.plot(x, y, '-o', color=col, ms=4, label=lab)
        any_ = True
    if not any_:
        plt.close(fig)
        return
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel('checkpoint episode')
    ax.set_ylabel('$1 - \\overline{G}/G_\\mathrm{ref}$ ($\\%$)')
    ax.set_xlim(0, 510)
    ax.legend(loc='upper right')
    save(fig, 'fig_sweep')


def fig_eval_fields(name='TC_MARL', tag=''):
    f = os.path.join('runs', name, 'evaluation' + ('_' + tag if tag else '') + '.npz')
    suffix = name + ('_' + tag if tag else '')
    if not os.path.exists(f):
        return
    e = np.load(f)
    dur = float(e['duration'])
    # diagramme espace-temps de la vitesse de paroi
    V = e['V']
    ta = np.arange(1, len(V) + 1)*P.delta_t_action
    fig, ax = plt.subplots(figsize=(W_FULL, 2.4))
    segs = np.arange(P.n_seg + 1)*P.Lz/P.n_seg
    im = ax.pcolormesh(np.append(0, ta), segs, V.T, cmap=CMAP_DIV, vmin=1 - P.ampl, vmax=1 + P.ampl, shading='flat')
    ax.axvline(dur, color=INK, lw=1)
    ax.set_xlabel('$t$')
    ax.set_ylabel('$z$')
    ax.grid(False)
    fig.colorbar(im, ax=ax, pad=0.01).set_label('$v(r_i, z)$')
    save(fig, 'fig_eval_spacetime_' + suffix)
    # instantanes
    snaps, st = e['snaps'], e['snap_t']
    want = [0, dur/4, dur/2, 3*dur/4, dur, st[-1]]
    idx = [int(np.argmin(np.abs(st - w))) for w in want]
    fig, axs = plt.subplots(len(idx), 1, figsize=(W_FULL, 1.0*len(idx) + 0.4), sharex=True)
    for ax, i in zip(axs, idx):
        lab = '$t = {:.0f}$'.format(st[i]) + ('  (control off)' if st[i] > dur + 1 else '')
        im = field_panel(ax, e['r'], e['z'], snaps[i], title=lab)
        ax.set_ylabel('$r$')
    axs[-1].set_xlabel('$z$')
    fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02, ticks=[0, 0.5, 1.0, 1.5]).set_label('$v$')
    save(fig, 'fig_eval_snapshots_' + suffix)


# ============================================================================= article
# Figures supplementaires de l'article, sur le modele des figures de
# Vignon et al. (2023) : schema du domaine, profil des actionneurs, champs avec fleches de vitesse,
# phases du controle, comparaison de plusieurs points de sauvegarde.
FRAMES = (0, 200, 300, 350, 400, 450, 600, 800)              # instants de la figure de sequence (ep. 70)
from bilan import PHASES_EP70 as PHASES                   # limites des phases (bilan.py)


def field_arrows(ax, r, z, F, scale=None, title=None, vmin=0.0, vmax=1.5):
    """Vitesse azimutale v (couleur) et vitesse meridienne (u_z, u_r) en fleches."""
    zz = np.append(z, P.Lz)
    v = np.concatenate([F[2], F[2][:, :1]], axis=1)
    Z, R = np.meshgrid(zz, r)
    im = ax.contourf(Z, R, v, levels=np.linspace(vmin, vmax, 31), cmap=CMAP_V, extend='both')
    ps = np.concatenate([F[3], F[3][:, :1]], axis=1)
    if np.abs(ps).max() > 1e-6:
        lev = np.linspace(-np.abs(ps).max(), np.abs(ps).max(), 12)
        lev = lev[np.abs(lev) > 1e-9]
        ax.contour(Z, R, ps, levels=lev, colors=INK, linewidths=0.35)
    rq = np.linspace(1.1, 1.9, 6)
    zq = z[::2] + 0.5*(z[1] - z[0])
    ur = np.array([np.interp(rq, r[::-1], c[::-1]) for c in F[0].T]).T
    uz = np.array([np.interp(rq, r[::-1], c[::-1]) for c in F[1].T]).T
    ur = 0.5*(ur[:, ::2] + ur[:, 1::2])
    uz = 0.5*(uz[:, ::2] + uz[:, 1::2])
    Zq, Rq = np.meshgrid(zq, rq)
    if scale is None:
        scale = max(np.hypot(F[0], F[1]).max(), 1e-6)/0.17
    ax.quiver(Zq, Rq, uz, ur, angles='xy', scale_units='xy', scale=scale, color=INK,
              width=0.0016, headwidth=4.0, headlength=4.0, headaxislength=3.6, pivot='mid')
    ax.set_aspect('equal')
    ax.set_xlim(0, P.Lz)
    ax.set_ylim(r.min(), r.max())
    ax.grid(False)
    ax.set_yticks([1.0, 1.5, 2.0])
    ax.set_xticks(np.arange(0, 7))
    if title:
        ax.set_title(title, loc='left', fontsize=8, color=INK2, pad=2)
    return im


def ref_scale():
    """Echelle commune des fleches : vitesse meridienne maximale de l'etat de reference."""
    sim = TaylorCouette(**P.solver_kwargs())
    sim.load('data/baseline.npz')
    F = sim.fields()
    return np.hypot(F[0], F[1]).max()/0.17


def fig_art_domaine():
    """Schema du domaine (equivalent de la figure 1 de Vignon et al.)."""
    fig = plt.figure(figsize=(W_FULL, 2.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.75], wspace=0.06)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])
    # ---- (a) croquis des deux cylindres
    Ri, Ro, H, e = 0.45, 1.0, 2.6, 0.3

    def arc(R, y, t0, t1, n=120):
        t = np.linspace(t0, t1, n)
        return R*np.cos(t), y + e*R*np.sin(t)

    x, y = arc(Ro, H, 0, 2*np.pi)
    a.fill(np.r_[arc(Ro, 0, np.pi, 2*np.pi)[0], arc(Ro, H, 0, np.pi)[0]],
           np.r_[arc(Ro, 0, np.pi, 2*np.pi)[1], arc(Ro, H, 0, np.pi)[1]], color=GRID, alpha=0.35, lw=0)
    a.plot(*arc(Ro, 0, 0, np.pi), color=INK2, lw=0.7, ls=(0, (2, 2)))
    nb = P.n_seg
    for j in range(nb):
        y0, y1 = j*H/nb, (j + 1)*H/nb
        xb, yb = arc(Ri, y0, np.pi, 2*np.pi)
        xt, yt = arc(Ri, y1, 2*np.pi, np.pi)
        a.fill(np.r_[xb, xt], np.r_[yb, yt], color=C2 if j % 2 == 0 else C1, lw=0, alpha=0.9)
    a.fill(*arc(Ri, H, 0, 2*np.pi), color='#e8e8e8', lw=0.6, ec=INK2)
    a.fill([Ri, Ro, Ro, Ri], [0, 0, H, H], color=C1, alpha=0.12, lw=0)
    a.plot([Ri, Ro, Ro, Ri, Ri], [0, 0, H, H, 0], color=C1, lw=0.8)
    a.plot(*arc(Ro, 0, np.pi, 2*np.pi), color=INK2, lw=0.9)
    a.plot(x, y, color=INK2, lw=0.9)
    a.plot([-Ro, -Ro], [0, H], color=INK2, lw=0.9)
    a.plot([Ro, Ro], [0, H], color=INK2, lw=0.9)
    a.plot([0, 0], [-0.25, H + 0.75], color=INK2, lw=0.7, ls=(0, (4, 2)))
    a.annotate('', (0, H + 0.95), (0, H + 0.6), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.8))
    a.text(0.06, H + 0.9, '$z$', fontsize=8, color=INK2)
    xr, yr = arc(Ri + 0.12, H + 0.5, 1.12*np.pi, 1.88*np.pi, 60)
    a.plot(xr, yr, color=INK, lw=1.0)
    a.annotate('', (xr[-1], yr[-1]), (xr[-5], yr[-5]), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.0))
    a.text(xr[-1] + 0.06, yr[-1] + 0.04, '$\\Omega_i$', fontsize=9, ha='left', va='bottom')
    a.text(-Ro, -0.38, 'fixed outer cylinder', fontsize=7, ha='left', va='top', color=INK2)
    a.text(-Ro, -0.78, '$(z, r)$ plane: domain (b)', fontsize=7, ha='left', va='top', color=C1)
    a.set_xlim(-1.15, 1.35)
    a.set_ylim(-1.05, H + 1.1)
    a.set_aspect('equal')
    a.axis('off')
    a.set_title('(a)', loc='left', fontsize=9)
    # ---- (b) domaine de calcul (z, r)
    sim = TaylorCouette(**P.solver_kwargs())
    sim.make_probes(*P.probes)
    seg = P.Lz/P.n_seg
    b.add_patch(plt.Rectangle((0, 1), P.Lz, 1, color='#f5f8fd', lw=0))
    for j in range(P.n_seg):
        b.add_patch(plt.Rectangle((j*seg, 0.9), seg, 0.1, color=C2 if j % 2 == 0 else C1, lw=0))
        b.text((j + 0.5)*seg, 0.95, str(j + 1), ha='center', va='center', fontsize=6.5, color='white')
    b.add_patch(plt.Rectangle((0, 2.0), P.Lz, 0.1, color='#b9b9b9', lw=0))
    R, Z = np.meshgrid(sim.rp, sim.zp, indexing='ij')
    b.plot(Z.ravel(), R.ravel(), '.', color=INK, ms=2.2)
    for zb in (0, P.Lz):
        b.plot([zb, zb], [1, 2], color=INK2, lw=0.8, ls=(0, (3, 2)))
    b.text(P.Lz/2, 2.05, 'fixed outer cylinder: $v = 0$', ha='center', va='center', fontsize=7, color=INK)
    b.text(P.Lz/2 + 0.3, 0.8, r'inner cylinder: 10 segments, $\langle v(r_i, z) \rangle_z = 1$',
           ha='center', va='top', fontsize=7, color=INK)
    b.annotate('', (0, 2.27), (P.Lz, 2.27), arrowprops=dict(arrowstyle='<|-|>', color=INK2, lw=0.7,
                                                           shrinkA=0, shrinkB=0))
    b.text(P.Lz/2, 2.3, '$L_z = 2\\pi$ (periodic)', ha='center', va='bottom', fontsize=7.5, color=INK2)
    b.annotate('', (-0.18, 1), (-0.18, 2), arrowprops=dict(arrowstyle='<|-|>', color=INK2, lw=0.7,
                                                         shrinkA=0, shrinkB=0))
    b.text(-0.25, 1.5, '$d = 1$', ha='right', va='center', fontsize=7.5, color=INK2, rotation=90)
    b.text(P.Lz + 0.08, 1.0, '$r_i = 1$', ha='left', va='center', fontsize=7, color=INK2)
    b.text(P.Lz + 0.08, 2.0, '$r_o = 2$', ha='left', va='center', fontsize=7, color=INK2)
    b.annotate('', (0.05, 0.45), (-0.55, 0.45), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.7))
    b.annotate('', (-0.55, 0.8), (-0.55, 0.45), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.7))
    b.text(0.1, 0.45, '$z$', va='center', fontsize=7.5, color=INK2)
    b.text(-0.48, 0.8, '$r$', va='center', fontsize=7.5, color=INK2)
    b.set_xlim(-0.6, P.Lz + 0.65)
    b.set_ylim(0.35, 2.45)
    b.set_aspect(1.9)
    b.axis('off')
    b.set_title('(b)', loc='left', fontsize=9)
    save(fig, 'fig_art_domaine')


def fig_art_actionneurs():
    """Profil de vitesse impose (global et zoom sur un raccord ; figure 2 de Vignon et al.)."""
    z = np.linspace(0, P.Lz, 4000, endpoint=False)
    rng = np.random.RandomState(3)
    acts = rng.uniform(-1, 1, P.n_seg)
    prof, V = wall_profile(acts, z, P.Lz, P.ampl, P.smooth_dx)
    seg = P.Lz/P.n_seg
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 2.3), gridspec_kw={'width_ratios': [2.3, 1], 'wspace': 0.3})
    a.axhspan(1 - P.ampl, 1 + P.ampl, color=C1, alpha=0.06, lw=0)
    for j in range(P.n_seg + 1):
        a.axvline(j*seg, color=GRID, lw=0.8, zorder=0)
    for j in range(P.n_seg):
        a.plot([j*seg, (j + 1)*seg], [V[j], V[j]], color=INK2, lw=0.9, ls=(0, (2, 1.5)))
    a.plot(z, prof, color=C1)
    a.axhline(1.0, color=INK2, ls='--', lw=1)
    a.text(P.Lz - 0.05, 1.0 + 0.02, r'$\langle v(r_i, z) \rangle_z = 1$', ha='right', va='bottom', fontsize=7.5, color=INK2)
    jz = int(np.argmax(np.abs(np.diff(np.r_[V, V[0]]))))       # raccord le plus raide
    zj = (jz + 1)*seg
    a.add_patch(plt.Rectangle((zj - 0.3, 0.45), 0.6, 1.1, fill=False, ec=INK, lw=0.7))
    a.text(zj, 1.57, '(b)', ha='center', va='bottom', fontsize=7.5)
    a.set_xlim(0, P.Lz)
    a.set_ylim(0.4, 1.65)
    a.set_xlabel('$z$')
    a.set_ylabel('$v(r_i, z)$')
    a.set_title('(a) wall profile', loc='left')
    a.grid(False)
    w = (z > zj - 0.3) & (z < zj + 0.3)
    b.axvspan(zj - P.smooth_dx, zj + P.smooth_dx, color=C2, alpha=0.12, lw=0)
    b.plot([zj - 0.3, zj], [V[jz], V[jz]], color=INK2, lw=0.9, ls=(0, (2, 1.5)))
    b.plot([zj, zj + 0.3], [V[(jz + 1) % P.n_seg]]*2, color=INK2, lw=0.9, ls=(0, (2, 1.5)))
    b.plot(z[w], prof[w], color=C1)
    b.axvline(zj, color=GRID, lw=0.8, zorder=0)
    b.text(zj + 0.2, 0.5*(V[jz] + V[(jz + 1) % P.n_seg]), 'cubic\njunction\n$\\pm 0.1$',
           ha='center', va='center', fontsize=7, color=INK2)
    b.set_xlim(zj - 0.3, zj + 0.3)
    b.set_xlabel('$z$')
    b.set_title('(b) zoom on a junction', loc='left')
    b.grid(False)
    save(fig, 'fig_art_actionneurs')


def fig_art_reference():
    """Etat de reference : v en couleur, vitesse meridienne en fleches (figure 5 de Vignon et al.)."""
    sim = TaylorCouette(**P.solver_kwargs())
    sim.load('data/baseline.npz')
    F = sim.fields()
    nu = json.load(open('data/baseline.json'))['Nu_mean_last100']
    fig, ax = plt.subplots(figsize=(W_FULL, 1.45))
    im = field_arrows(ax, sim.r, sim.z, F, scale=ref_scale(),
                      title='4 vortex pairs, $G/G_\\mathrm{{lam}} = {:.4f}$'.format(nu))
    ax.set_xlabel('$z$')
    ax.set_ylabel('$r$')
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01, ticks=[0, 0.5, 1.0, 1.5]).set_label('$v$')
    save(fig, 'fig_art_reference')


def fig_art_sequence():
    """Sequence de champs sous le controle du point de sauvegarde de l'episode 70 (figure 8)."""
    e = np.load(os.path.join('runs', 'TC_MARL', 'evaluation_ep70.npz'))
    st, S = e['snap_t'], e['snaps']
    sc = ref_scale()
    fig, axs = plt.subplots(len(FRAMES), 1, figsize=(W_FULL, 0.93*len(FRAMES) + 0.45), sharex=True,
                            gridspec_kw={'hspace': 0.32})
    for k, (ax, tf) in enumerate(zip(axs, FRAMES)):
        i = int(np.argmin(np.abs(st - tf)))
        im = field_arrows(ax, e['r'], e['z'], S[i], scale=sc,
                          title='({})  $t = {:.0f}$'.format('abcdefgh'[k], st[i]))
        ax.set_ylabel('$r$')
    axs[-1].set_xlabel('$z$')
    fig.colorbar(im, ax=axs, shrink=0.5, pad=0.015, ticks=[0, 0.5, 1.0, 1.5]).set_label('$v$')
    save(fig, 'fig_art_sequence')


def phase_means():
    """Couple moyen de chaque phase de l'evaluation longue de l'episode 70."""
    e = np.load(os.path.join('runs', 'TC_MARL', 'evaluation_ep70.npz'))
    t, Nu = e['t'], e['Nu']
    out = {lab: float(Nu[(t > a) & (t <= b)].mean()) for a, b, lab in PHASES}
    out['final'] = float(Nu[t > t[-1] - 50].mean())          # etat atteint apres la coupure
    return out


def fig_art_phases():
    """Couple pendant l'evaluation longue de l'episode 70, decoupee en phases (figure 9)."""
    e = np.load(os.path.join('runs', 'TC_MARL', 'evaluation_ep70.npz'))
    t, Nu = e['t'], e['Nu']
    nref = float(e['n_ref'])
    pm = phase_means()
    fig, ax = plt.subplots(figsize=(W_FULL, 2.7))
    top = 1.72
    for k, (a, b, lab) in enumerate(PHASES):
        ax.axvspan(a, b, color='#f1f1f1' if k % 2 == 0 else '#e4e4e4', lw=0, zorder=0)
        ax.text(0.5*(a + b), 0.96, 'phase ' + lab, ha='center', va='top', fontsize=8, color=INK2,
                transform=ax.get_xaxis_transform())
    ax.axhline(nref, color=INK2, ls='--', lw=1)
    ax.text(1095, nref - 0.005, 'reference (4 pairs)', fontsize=7.5, color=INK2, va='top', ha='right')
    ax.plot(t, Nu, color=C1, lw=1.2, zorder=3)
    ax.hlines(pm['III'], 500, 800, color=INK, ls='--', lw=1.1, zorder=4)
    ax.text(650, 1.478, 'phase III mean', ha='center', va='top', fontsize=7.5)
    ax.hlines(pm['final'], 800, 1100, color=C2, ls='--', lw=1.1, zorder=4)
    ax.text(950, pm['final'] - 0.008, 'control off (3 pairs)', ha='center', va='top', fontsize=7.5)
    for k, tf in enumerate(FRAMES):
        i = int(np.argmin(np.abs(t - max(tf, t[0]))))
        ax.plot(t[i], Nu[i], 'o', color=C2, ms=5, mec='white', mew=0.8, zorder=5)
        below = k in (3, 4, 5)
        ax.annotate('({})'.format('abcdefgh'[k]), (t[i], Nu[i]), xytext=(6 if k == 0 else (-5 if k == len(FRAMES) - 1 else 0), -7 if below else 6),
                    textcoords='offset points',
                    ha='left' if k == 0 else ('right' if k == len(FRAMES) - 1 else 'center'), va='top' if below else 'bottom',
                    fontsize=7)
    ax.axvline(800, color=INK, lw=0.8)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(1.39, top)
    ax.set_xlabel('$t$')
    ax.set_ylabel('$G/G_\\mathrm{lam}$')
    save(fig, 'fig_art_phases')


def fig_art_relache():
    """Etat a trois paires qui persiste apres la coupure du controle (figure 10)."""
    e = np.load(os.path.join('runs', 'TC_MARL', 'evaluation_ep70.npz'))
    st, S = e['snap_t'], e['snaps']
    pm = phase_means()
    fig, ax = plt.subplots(figsize=(W_FULL, 1.45))
    im = field_arrows(ax, e['r'], e['z'], S[-1], scale=ref_scale(),
                      title='$t = {:.0f}$ (control off at $t = 800$): 3 pairs, $G/G_\\mathrm{{lam}} = {:.4f}$'.format(
                          st[-1], pm['final']))
    ax.set_xlabel('$z$')
    ax.set_ylabel('$r$')
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01, ticks=[0, 0.5, 1.0, 1.5]).set_label('$v$')
    save(fig, 'fig_art_relache')


def fig_art_episodes():
    """Couple en evaluation deterministe pour plusieurs points de sauvegarde MARL (figure 11)."""
    nref = json.load(open('data/baseline.json'))['Nu_mean_last100']
    val = json.load(open('data/validation.json'))
    n3 = [d['Nu'] for d in val['states'] if d['kdom'] == 3][0]
    last = dernier_point('TC_MARL', 10)
    entries = (('evaluation_ck3', 30, C1), ('evaluation_ck8', 80, C2), ('evaluation_ck25', 250, C3),
               ('evaluation', last, C4))
    fig, ax = plt.subplots(figsize=(W_FULL, 2.6))
    ax.axhline(nref, color=INK2, ls='--', lw=1, label='reference (4 pairs)')
    ax.axhline(n3, color=INK2, ls=':', lw=1, label='3-pair state (no control)')
    for fn, ep, col in entries:
        e = np.load(os.path.join('runs', 'TC_MARL', fn + '.npz'))
        w = e['t'] <= 400
        ax.plot(e['t'][w], e['Nu'][w], color=col, lw=1.2, label='episode {}'.format(ep))
    ax.set_xlim(0, 400)
    ax.set_xlabel('$t$')
    ax.set_ylabel('$G/G_\\mathrm{lam}$')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7.5)
    save(fig, 'fig_art_episodes')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'tout'
    if what.startswith('fig_'):               # une seule figure, ex. : python make_figures.py fig_forcing
        for w in sys.argv[1:]:
            globals()[w]()
        sys.exit(0)
    if what in ('physique', 'tout'):
        for f in (fig_neutral, fig_baseline, fig_snapshots, fig_profiles, fig_schemes, fig_states,
                  fig_forcing, fig_actuator, fig_probes):
            f()
    if what in ('apprentissage', 'tout'):
        fig_learning()
        fig_evaluation()
        fig_evaluation((('TC_MARL', 'ep70', C3, 'MARL, episode-70 checkpoint'),), 'fig_evaluation_ep70')
        fig_sweep()
        fig_eval_fields('TC_MARL')
        fig_eval_fields('TC_SARL')
        fig_eval_fields('TC_MARL', 'ep70')
        fig_eval_fields('TC_MARL', 'ep320')     # controle << doux >> d'une politique intermediaire
    if what in ('article', 'tout'):
        for f in (fig_art_domaine, fig_art_actionneurs, fig_art_reference, fig_art_sequence, fig_art_phases,
                  fig_art_relache, fig_art_episodes):
            f()
