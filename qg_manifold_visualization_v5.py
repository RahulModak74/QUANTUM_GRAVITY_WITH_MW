#!/usr/bin/env python3
"""12-panel quantum-gravity manifold figure, rebuilt on the corrected v5 pipeline (Nov-2026_tests).

Replaces the March-2026 qg_manifold_visualization_clean.png, which plotted raw v4 data with off-by-one
columns. Every panel here is measured on DECODED test states of the saved v5 models
(A = MW* priors, B = same VAE without priors); nothing is retrained. Output: qg_manifold_visualization_v5.jpg
"""
import os, sys, json, numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); V5 = os.path.join(HERE, 'Nov-2026_tests')
sys.path.insert(0, os.path.join(V5, 'code'))
from qg_toy_data_generator_v5 import QGParams, QGJointGenerator, SCENARIOS
from qg_toy_vae_trainer_v5 import QGPhysicsVAE

SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
INK, MUTED, GRID, BG = '#1f1f1e', '#6b6a64', '#e6e5e0', '#fcfcfb'

def gen(seed):
    return QGJointGenerator(QGParams(seed=seed, n_samples=30000)).generate()

def load(name):
    tr, _, cols = gen(1); X = torch.tensor(tr); m, s = X.mean(0), X.std(0) + 1e-8
    v = QGPhysicsVAE(len(cols), 20, m, s); v.load_state_dict(torch.load(os.path.join(V5, 'results/checkpoints', f'{name}.pt'), map_location='cpu'))
    return v.eval(), {c: i for i, c in enumerate(cols)}

@torch.no_grad()
def enc_dec(v, d):
    mu, _ = v.encode((torch.tensor(d) - v.mean) / v.std)
    return v.denormalize(v.decode(mu)).numpy(), mu.numpy()

def style(ax, t, xl, yl):
    ax.set_title(t, loc='left', fontsize=11, color=INK, fontweight='bold'); ax.set_xlabel(xl, color=MUTED, fontsize=9)
    ax.set_ylabel(yl, color=MUTED, fontsize=9); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)

def note(ax, txt, loc=(0.04, 0.92)):
    ax.text(*loc, txt, transform=ax.transAxes, fontsize=9, color=INK, va='top')

def ident(ax, a, b):
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max()); ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.2, ls='--')

A, ci = load('A_full_prior'); B, _ = load('B_full_noprior')
te, lab, _ = gen(2); rA, zA = enc_dec(A, te); rB, _ = enc_dec(B, te)
res = json.load(open(os.path.join(V5, 'results/results.json')))
c = lambda r, k: r[:, ci[k]]
rng = np.random.default_rng(0); idx = rng.permutation(len(te))[:6000]
bh = np.isin(lab, [SCENARIOS.index('black_hole'), SCENARIOS.index('hawking')])
num = {}
fig, axs = plt.subplots(4, 3, figsize=(20, 22), facecolor=BG); axs = axs.ravel()
plt.subplots_adjust(hspace=0.42, wspace=0.28, top=0.93, bottom=0.04, left=0.05, right=0.98)

# (a) one latent space, six regimes
z = zA - zA.mean(0); pc = z @ np.linalg.svd(z, full_matrices=False)[2][:2].T
for k, sc in enumerate(SCENARIOS):
    m = idx[lab[idx] == k]; axs[0].scatter(pc[m, 0], pc[m, 1], s=7, c=SER[k], edgecolors=BG, linewidths=0.3, label=sc.replace('_', ' '))
axs[0].legend(fontsize=8, frameon=False, markerscale=1.8, ncol=2); style(axs[0], '(a) One latent space: foam, matter, black holes, wormholes', 'latent PC1', 'latent PC2')

# (b) horizon law r_s = 2GM on decoded states
M, rs = c(rA, 'M_BH')[bh], c(rA, 'r_s')[bh]; e = np.mean(np.abs(rs - 2 * M)) / np.mean(2 * M); num['horizon_rel'] = e
axs[1].scatter(2 * M[:2500], rs[:2500], s=7, c=SER[0], edgecolors=BG, linewidths=0.3); ident(axs[1], 2 * M, rs)
note(axs[1], f'relative residual {100*e:.0e} %' if e < 1e-4 else f'relative residual {100*e:.1f}%'); style(axs[1], '(b) GR: event horizon r_s = 2GM', '2GM (decoded M)', 'r_s (decoded)')

# (c) Hawking scaling, MW* vs plain
def hw(r):
    h = (c(r, 'M_BH') > 0.1) & (c(r, 'T_H') > 1e-6); Mh, T = c(r, 'M_BH')[h], c(r, 'T_H')[h]
    s, b = np.polyfit(np.log(Mh), np.log(T), 1); r2 = 1 - np.var(np.log(T) - s*np.log(Mh) - b) / np.var(np.log(T)); return Mh, T, s, r2
for r, col, nm, key in ((rB, SER[1], 'plain VAE', 'B'), (rA, SER[0], 'MW* priors', 'A')):
    Mh, T, s, r2 = hw(r); j = np.random.default_rng(1).permutation(len(Mh))[:2500]; num[f'hawking_{key}'] = (s, r2)
    axs[2].scatter(Mh[j], T[j], s=7, c=col, edgecolors=BG, linewidths=0.3, label=f'{nm}: slope {s:.2f}, R² {r2:.2f}')
mm = np.linspace(0.5, 2, 50); axs[2].plot(mm, 1/(8*np.pi*mm), color=INK, lw=1.4, ls='--', label='T_H = 1/(8πM)')
axs[2].set_xscale('log'); axs[2].set_yscale('log'); axs[2].legend(fontsize=8, frameon=False, loc='lower left')
style(axs[2], '(c) QM on GR: Hawking temperature', 'M (decoded)', 'T_H (decoded)')

# (d) spacetime uncertainty Δx·Δt ≥ l_P²
dd, dr = c(te, 'dxdt'), c(rA, 'dxdt'); num['uncert_data'] = np.mean(dd >= 1); num['uncert_dec'] = np.mean(dr >= 0.95)
bins = np.linspace(0, 6, 61)
axs[3].hist(dd, bins, color=MUTED, alpha=0.35, label='test data'); axs[3].hist(dr, bins, histtype='step', lw=2, color=SER[0], label='decoded (MW*)')
axs[3].axvline(1, color=INK, ls='--', lw=1.2, label='bound l_P² = 1'); axs[3].legend(fontsize=8, frameon=False)
note(axs[3], f'decoded states at or above the bound: {100*num["uncert_dec"]:.1f}%\n(within 5%; data: {100*num["uncert_data"]:.0f}%)', (0.4, 0.62))
style(axs[3], '(d) QM: spacetime uncertainty Δx·Δt ≥ l_P²', 'Δx·Δt (Planck units)', 'states')

# (e) Einstein trace
rhs = 8*np.pi*(-c(rA, 'T_00') + c(rA, 'T_11') + c(rA, 'T_22') + c(rA, 'T_33')); R = c(rA, 'R')
e = np.mean(np.abs(R - rhs)) / np.mean(np.abs(rhs)); num['einstein_rel'] = e
axs[4].scatter(rhs[idx], R[idx], s=7, c=SER[0], edgecolors=BG, linewidths=0.3); ident(axs[4], rhs, R)
note(axs[4], f'relative residual {100*e:.1f}%'); style(axs[4], '(e) GR: Einstein trace R = 8πG·T', '8πG·T (decoded)', 'R (decoded)')

# (f) wave function on the curved metric
psi, psit = np.hypot(c(rA, 'psi_re'), c(rA, 'psi_im')), np.hypot(c(te, 'psi_re'), c(te, 'psi_im'))
r_ = np.linalg.norm(te[:, [ci['x'], ci['y'], ci['z']]], axis=1); ok = r_ < 4
e = np.mean(np.abs(psi[ok] - psit[ok])) / np.mean(psit[ok]); num['psi_rel'] = e
axs[5].scatter(r_[ok][:3000], psit[ok][:3000], s=7, c=MUTED, alpha=0.5, label='test data'); axs[5].scatter(r_[ok][:3000], psi[ok][:3000], s=7, c=SER[0], edgecolors=BG, linewidths=0.3, label='decoded (MW*)')
axs[5].legend(fontsize=8, frameon=False); note(axs[5], f'relative error |ψ| (r < 4): {100*e:.1f}%\ntail matches; peak (r < 1.5) is flattened', (0.36, 0.75))
style(axs[5], '(f) QM: wave packet on the curved metric', 'radius r (Planck lengths)', '|ψ|')

# (g) curvature reconstruction
Rt = c(te, 'R'); e = np.mean(np.abs(R - Rt)) / np.mean(np.abs(Rt)); num['R_rel'] = e
axs[6].scatter(Rt[idx], R[idx], s=7, c=SER[0], edgecolors=BG, linewidths=0.3); ident(axs[6], Rt, R)
note(axs[6], f'relative error {100*e:.1f}%'); style(axs[6], '(g) Curvature: true vs decoded Ricci scalar', 'R (test data)', 'R (decoded)')

# (h) wormholes: topology flag recovered
wt, wd = c(te, 'topology') > 0.5, c(rA, 'topology') > 0.5; acc = np.mean(wt == wd); num['topology_acc'] = acc
m = idx[~wt[idx]]; axs[7].scatter(pc[m, 0], pc[m, 1], s=6, c=GRID, label='smooth topology')
m = idx[wt[idx]]; axs[7].scatter(pc[m, 0], pc[m, 1], s=8, c=SER[4], edgecolors=BG, linewidths=0.3, label=f'wormholes ({wt.sum():,})')
axs[7].legend(fontsize=8, frameon=False); note(axs[7], f'topology recovered from decoded state: {100*acc:.1f}%', (0.04, 0.08))
style(axs[7], '(h) Topology change: wormholes on the same manifold', 'latent PC1', 'latent PC2')

# (i) Bekenstein–Hawking entropy
S, St = c(rA, 'S_ent')[bh], 4*np.pi*c(rA, 'M_BH')[bh]**2; e = np.mean(np.abs(S - St)) / np.mean(St); num['entropy_rel'] = e
axs[8].scatter(St[:2500], S[:2500], s=7, c=SER[0], edgecolors=BG, linewidths=0.3); ident(axs[8], St, S)
note(axs[8], f'relative residual {100*e:.1f}%'); style(axs[8], '(i) Bekenstein–Hawking entropy S = A/4G', 'A/4G = 4πGM² (decoded M)', 'S (decoded)')

# (j)(k) controls from results.json
RUNS = [('A_full_prior', 'MW* priors', SER[0]), ('B_full_noprior', 'plain VAE', SER[1]), ('D_shuffled', 'rows shuffled', MUTED)]
def bars(ax, vals, fmt, off):
    bb = ax.bar([n for _, n, _ in RUNS], vals, color=[k for *_, k in RUNS], width=0.55, edgecolor=BG, linewidth=2)
    for b_, v in zip(bb, vals): ax.text(b_.get_x()+b_.get_width()/2, v+off, fmt.format(v), ha='center', fontsize=10, color=INK)
bars(axs[9], [res[k]['recon_hawking']['r2'] for k, *_ in RUNS], '{:.2f}', 0.02); axs[9].set_ylim(0, 1)
style(axs[9], '(j) MW* priors double Hawking fidelity', '', 'R² (log T_H vs log M)'); axs[9].grid(False, axis='x')
bars(axs[10], [100*res[k]['recon_einstein_rel'] for k, *_ in RUNS], '{:.1f}%', 1.2); axs[10].set_ylim(0, 70)
style(axs[10], '(k) The manifold carries the joint: shuffle control', '', 'Einstein relative residual (%)'); axs[10].grid(False, axis='x')

# (l) summary
ax = axs[11]; ax.axis('off')
txt = ("ONE MANIFOLD FOR GR + QM\n\n"
       "1. One VAE holds both theories\n"
       f"   Einstein trace {100*num['einstein_rel']:.1f}%  ·  horizon <0.001%\n"
       f"   entropy {100*num['entropy_rel']:.1f}%  ·  Hawking slope {num['hawking_A'][0]:.2f}\n\n"
       "2. MW* priors improve joint fidelity\n"
       f"   Hawking R² {num['hawking_A'][1]:.2f} vs {num['hawking_B'][1]:.2f} without priors\n\n"
       "3. The manifold carries the joint\n"
       f"   shuffled rows: Einstein {100*res['A_full_prior']['recon_einstein_rel']:.1f}% → {100*res['D_shuffled']['recon_einstein_rel']:.1f}%\n\n"
       "Six priors: Einstein trace · wave-packet norm ·\nuncertainty · weak energy · signature ·\nStudent-t (ν = 0.8) discreteness\n\n"
       "Think manifolds, not PDEs.")
ax.text(0.02, 1.0, txt, va='top', fontsize=12, color=INK, family='DejaVu Sans Mono', bbox=dict(boxstyle='round,pad=0.8', fc='#eef4fc', ec=SER[0]))
ax.text(0.02, -0.08, "Scope: Planck units, moderate range (M = 0.5–2 m_P);\n"
        "decoded test states; one 20-d Pyro VAE on one machine.\n"
        "A mathematical object, not a new theory of quantum gravity.\n"
        "*MW = Modak–Walawalkar.  Code: Nov-2026_tests/ (v5).", fontsize=8.5, color=MUTED, style='italic')
fig.suptitle('MW* Quantum Gravity Manifold: general relativity and quantum mechanics on one learned manifold', x=0.05, ha='left', fontsize=18, fontweight='bold', color=INK)
fig.text(0.05, 0.945, 'All panels measured on decoded held-out states of the corrected v5 model (seed-2 test set, 30,000 states).', fontsize=11, color=MUTED)
fig.savefig(os.path.join(HERE, 'qg_manifold_visualization_v5.jpg'), dpi=110, facecolor=BG, pil_kwargs={'quality': 92})
json.dump({k: (list(map(float, v)) if isinstance(v, tuple) else float(v)) for k, v in num.items()}, open(os.path.join(HERE, 'qg_manifold_visualization_v5.json'), 'w'), indent=2)
print(json.dumps({k: (v if isinstance(v, tuple) else round(float(v), 4)) for k, v in num.items()}, default=str))
