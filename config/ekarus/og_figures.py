"""Figures of the calibrated optical gains (main_error_budget.py, levels of levels.py), 40x40 pyramid, 350 modes.

    python og_figures.py        (from config/ekarus; AO_DEVICE=cuda:0 or cuda:1)

Writes to E.OUT/controller_laws/:
- og_40x40_rmods:   OG vs mode, one row per rMod 0-5, one column per seeing 1/1.5/2", one curve per level;
- og_40x40_pca:     PCA per rMod over its 21 curves (7 levels x 3 seeings): eigenvalues, mean + 2 components;
- og_40x40_pca_all: PCA over all 126 curves (6 rMods): eigenvalues, mean + 3 components, reconstruction errors printed;
- og_40x40_vs_residual: OG vs mode at seeing 1.5", one panel per rMod, curves coloured by in-band residual.
Components are drawn times their rms score, i.e. at their typical amplitude.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import eb_ekarus as E

E.configure()                                                       # 40x40, 350 modes: sets E.OUT


RM, SE, m, COL = (0., 1., 2., 3., 4., 5.), (1.0, 1.5, 2.0), np.arange(1, 351), ('C0', 'C3', 'C2')


def save(fig, name):
    f = f'{E.OUT}/controller_laws/{name}'
    fig.tight_layout(); fig.savefig(f + '.png', dpi=100); fig.savefig(f + '.pdf'); plt.close(fig)


def pca(X):
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, S ** 2 / len(X), Vt * np.sign(Vt.sum(1, keepdims=True))


def pca_row(ae, ac, X, npc, label):
    mu, ev, Vt = pca(X)
    fr, n = ev / ev.sum(), min(len(ev), 25)
    ae.semilogy(np.arange(1, n + 1), np.maximum(fr[:n], 1e-12), 'ko-', ms=3.5)
    ae.set_ylim(1e-9, 2); ae.set_ylabel(f'{label}\nfraction of variance'); ae.grid(alpha=.3, which='both')
    ac.plot(m, mu, 'k', lw=1.5, label='mean')
    for k in range(npc):
        ac.plot(m, np.sqrt(ev[k]) * Vt[k], COL[k], lw=1.1, label=f'PC{k + 1} × rms score ({100 * fr[k]:.2f} %)')
    ac.axhline(0, color='grey', lw=.6); ac.set_xscale('log'); ac.set_ylim(-0.1, 1); ac.grid(alpha=.3, which='both')
    ac.legend(fontsize=7, loc='center', bbox_to_anchor=(0.5, 0.415), ncol=npc + 1, frameon=False)
    print(label, 'variance %', np.round(100 * fr[:5], 4))
    return mu, Vt


tab = {rm: [E.og_table(rm, s) for s in SE] for rm in RM}        # per seeing: (in-band residual^2, OG) of the 7 levels

fig, ax = plt.subplots(len(RM), 3, figsize=(15, 3 * len(RM)), sharex=True, sharey=True)
for i, rm in enumerate(RM):
    for j, (s, (r2, og)) in enumerate(zip(SE, tab[rm])):
        a = ax[i, j]
        for r, o, c in zip(r2, og, plt.cm.viridis(np.linspace(0, 0.9, len(r2)))):
            a.plot(m, o, color=c, lw=1.1, label=f'{np.sqrt(r):.0f}')
        a.set_xscale('log'); a.set_ylim(0, 1); a.grid(alpha=.3, which='both')
        a.legend(fontsize=6.5, ncol=4, loc='lower right', title='residual [nm]', title_fontsize=7)
        if i == 0: a.set_title(f'seeing {s:g}″')
        if j == 0: a.set_ylabel(f'rMod {rm:.0f}\noptical gain')
ax[-1, 1].set_xlabel('KL mode')
fig.suptitle('Optical gains, pyramid 40x40, 350 modes, the 7 levels of levels.py', y=0.995)
save(fig, 'og_40x40_rmods')

X = {rm: np.concatenate([og for _, og in tab[rm]]) for rm in RM}
fig, ax = plt.subplots(len(RM), 2, figsize=(13, 2.8 * len(RM)), gridspec_kw=dict(width_ratios=(1, 2.2)))
for i, rm in enumerate(RM):
    pca_row(ax[i, 0], ax[i, 1], X[rm], 2, f'rMod {rm:.0f}')
ax[0, 0].set_title('eigenvalues'); ax[0, 1].set_title('mean and first 2 principal components')
ax[-1, 0].set_xlabel('component'); ax[-1, 1].set_xlabel('KL mode')
fig.suptitle('PCA of the optical gains per rMod over 7 levels x 3 seeings (21 curves), 40x40, 350 modes', y=0.995)
save(fig, 'og_40x40_pca')

fig, ax = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw=dict(width_ratios=(1, 2.2)))
A = np.concatenate(list(X.values()))
mu, Vt = pca_row(ax[0], ax[1], A, 3, 'all rMods')
for k in (1, 2, 3, 5):
    e = mu + (A - mu) @ Vt[:k].T @ Vt[:k] - A
    print(f'  {k} components: worst rms error {np.sqrt((e ** 2).mean(1)).max():.4f}, worst single mode {np.abs(e).max():.3f}')
ax[0].set_title('eigenvalues'); ax[1].set_title('mean and first 3 principal components')
ax[0].set_xlabel('component'); ax[1].set_xlabel('KL mode')
fig.suptitle('PCA of the optical gains over rMod 0-5, 7 levels, 3 seeings (126 curves), 40x40, 350 modes')
save(fig, 'og_40x40_pca_all')

fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), sharex=True, sharey=True)
r15 = [np.sqrt(tab[rm][SE.index(1.5)][0]) for rm in RM]
norm = matplotlib.colors.LogNorm(min(r.min() for r in r15), max(r.max() for r in r15))
for a, rm, r in zip(ax.flat, RM, r15):
    for rk, o in zip(r, tab[rm][SE.index(1.5)][1]):
        a.plot(m, o, color=plt.cm.viridis(norm(rk)), lw=1)
    a.set_xscale('log'); a.set_ylim(0, 1); a.grid(alpha=.3, which='both'); a.set_title(f'rMod {rm:.0f}')
for a in ax[-1]: a.set_xlabel('KL mode')
for a in ax[:, 0]: a.set_ylabel('optical gain')
fig.suptitle('Optical gain vs mode, one curve per level (colour: in-band residual), seeing 1.5″, pyramid 40x40, 350 modes')
fig.tight_layout(rect=(0, 0, .93, 1))
fig.colorbar(matplotlib.cm.ScalarMappable(norm, 'viridis'), cax=fig.add_axes((.94, .1, .012, .8)), label='in-band residual [nm]')
f = f'{E.OUT}/controller_laws/og_40x40_vs_residual'
fig.savefig(f + '.png', dpi=100); fig.savefig(f + '.pdf'); plt.close(fig)
