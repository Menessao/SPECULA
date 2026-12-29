"""Check and PCA of the production optical gains (levels.CALIB_LEVELS: closed loops + perfect correction), all rMods, seeings and levels.
usage: python og_pca.py dx|sx|ekarus [check]     check: only verify that every curve is there, finite and positive (exit status 1 if not)
       python og_pca.py ekarus wide [check]      40x40 and 20x20 at rMod 2-6 and 1-2" in steps of 0.25"; 40x40 controlling 350 (OOPAO modes: 300) and 220 modes,
                                                 20x20 220 and 150, one flux more than the budget (curves of ekarus/og_extend.py, the same modes poked in both)
One figure per sampling, <results of the system>/og_pca/og_pca_<system>_<sampling>.png: curves, effect of the first 3 components, scores,
simulated against rebuilt curves; missing curves are left out and counted. og_pca_per_rmod_*: the same with one PCA for each rMod."""
import os
import sys
import numpy as np
from astropy.io import fits
from specula.mmlib.utils import seeing_tag

SYS, WIDE = sys.argv[1], 'wide' in sys.argv
LBT = SYS in ('dx', 'sx')
DM = {'sim': '', 'oopao_meas': '_oopao_meas', 'oopao_sim': '_oopao_sim'}[os.environ.get('EKARUS_DM', 'sim')]      # modes of the ekarus DM (ekarus_setup.py)
sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/{"lbt_eb" if LBT else "ekarus"}')
import levels as LV
CAL = f'/raid1/mmenessini/calibration/SOUL/eb_{SYS}' if LBT else f'/raid1/mmenessini/calibration/ekarus{DM}'
OUT = (f'/raid1/mmenessini/results/lbt/eb_lbt/{SYS}' if LBT else f'/raid1/mmenessini/results/ekarus{DM}') + '/og_pca'
CASES = ((40, 600), (40, 500), (20, 250), (13, 100), (10, 54)) if LBT else ((40, 300 if DM else 350), (20, 220), (10, 54))
RM, SEE = ((0, 2, 3, 4), (0.7, 1.0, 1.3)) if LBT else ((0, 1, 2, 3, 4, 5), (1.0, 1.5, 2.0))
if WIDE:
    CASES, RM, SEE = (CASES[0], (20, 220)), (2, 3, 4, 5, 6), (1.0, 1.25, 1.5, 1.75, 2.0)
EXTRA = {CASES[0]: (220,), (20, 220): (150,)} if WIDE else {}                         # other numbers of controlled modes in the same figure
LEVELS = LV.WIDE_LEVELS if WIDE else LV.CALIB_LEVELS
label = lambda lv: lv if isinstance(lv, str) else 'perfect'


def curves(n, N):
    """OG curves of the first N modes, their (rMod, seeing, level, controlled modes) and the number of missing or wrong ones"""
    X, K, bad = [], [], 0
    for c, rm, sg, lv in ((c, rm, sg, lv) for c in (N, *EXTRA.get((n, N), ())) for rm in RM for sg in SEE for lv in LEVELS[n]):
        t = f'pyr{rm:.1f}_{n}x{n}_s{seeing_tag(sg)}_{c}modes_'
        f = f'{CAL}/optgains/{t}{lv if isinstance(lv, str) else "c1.000-1.000-f1.00"}{"" if c == N else f"_poke{N}"}_og_pl.fits'
        x = fits.getdata(f)[:N].astype(float) if os.path.exists(f) and (label(lv) == 'perfect' or os.path.exists(f'{CAL}/loops/{t}{lv}.fits')) else np.zeros(1)
        if len(x) == N and np.isfinite(x).all() and x.min() > 0:
            X.append(x), K.append((rm, sg, lv, c))
        else:
            bad += 1
    print(f'{SYS} {n}x{n} {N} modes: {len(X)} curves, {bad} missing or wrong', flush=True)
    return np.array(X), K, bad


def figure(n, N, X, K):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m, mu = np.arange(1, N + 1), X.mean(0)
    _, sv, V = np.linalg.svd(X - mu, full_matrices=False)
    V = V * np.sign(V.sum(1, keepdims=True))
    sc, fr, mk = (X - mu) @ V.T, 100 * sv ** 2 / (sv ** 2).sum(), dict(zip(SEE, 'o^s' if len(SEE) == 3 else 'ov^Ds'))
    for k in (1, 2, 3):
        e = np.sqrt(((mu + sc[:, :k] @ V[:k] - X) ** 2).mean(1)); w = K[e.argmax()]
        print(f'   {k} components: {fr[:k].sum():.1f} % of the variance, worst rms error {e.max():.4f} (rMod {w[0]}, {w[1]}", {label(w[2])}, {w[3]} modes)')
    col = lambda r: plt.cm.viridis(0.9 * r / max(RM))
    key = [plt.Line2D([], [], marker='o', ls='-', color=col(r), label=f'rMod {r}') for r in RM]
    f, ax = plt.subplots(2, 3, figsize=(17, 9.5)); a = ax.flat
    for x, (r, _, _, c) in zip(X, K):
        a[0].semilogx(m, x, color=col(r), lw=1, alpha=.75, ls='-' if c == N else ':')
    a[0].semilogx(m, mu, 'k', lw=2.5)
    a[0].legend(handles=key + [plt.Line2D([], [], color='k', lw=2.5, label='mean')], fontsize=9, ncol=2)
    a[0].set_title(f'1. All {len(X)} simulated OG curves')
    for k in range(3):
        lo, hi = np.percentile(sc[:, k], [5, 95])
        a[k + 1].fill_between(m, mu + lo * V[k], mu + hi * V[k], color='#0072B2', alpha=.13, lw=0)
        for y, c, t in ((hi * V[k], '#0072B2', 'high score (95th percentile)'), (0, 'k', 'mean'), (lo * V[k], '#D55E00', 'low score (5th percentile)')):
            a[k + 1].semilogx(m, mu + y, color=c, lw=2, label=t)
        a[k + 1].set_title(f'{k + 2}. What PC{k + 1} does ({fr[k]:.1f} % of the variance)'); a[k + 1].legend(fontsize=9)
    for (r, s, _, c), z in zip(K, sc):
        a[4].plot(z[0], z[1], mk[s], ms=7, mew=1, mec=col(r), mfc=col(r) if c == N else 'none')
    a[4].legend(handles=key + [plt.Line2D([], [], marker=mk[s], ls='', color='grey', label=f'{s:g}"') for s in SEE], fontsize=9, ncol=2)
    a[4].set(title='5. Each curve as a point' + (f' (hollow, dotted in 1: {EXTRA[n, N][0]} controlled modes)' if (n, N) in EXTRA else ''), xlabel='PC1 score', ylabel='PC2 score')
    o = e.argsort()                                                 # error with 3 components
    for i, c, w in ((o[len(o) // 2], '#009E73', 'median'), (o[-1], '#D55E00', 'worst')):
        a[5].semilogx(m, X[i], color=c, lw=1.6, label=f'{w}: rMod {K[i][0]}, {K[i][1]}", {label(K[i][2])}, {K[i][3]} modes, rms {e[i]:.3f}')
        a[5].semilogx(m, mu + sc[i, :3] @ V[:3], 'k--', lw=1.4, label='rebuilt from 3 components' if w == 'worst' else None)
    a[5].legend(fontsize=9); a[5].set_title('6. Simulated vs rebuilt curves')
    for i in (0, 1, 2, 3, 5):
        a[i].set(xlabel='KL mode', ylabel='optical gain', ylim=(min(0, a[i].get_ylim()[0]), 1.05))
    for b in a:
        b.grid(alpha=.25); b.spines[['top', 'right']].set_visible(False)
    f.suptitle(f'{"LBT " if LBT else ""}{SYS}, {n}x{n}, {N} modes: PCA of the optical gains', fontsize=14); f.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    out = f'{OUT}/og_pca_{SYS}_{n}x{n}_{N}modes{"_rmod2-6" if WIDE else ""}.png'
    f.savefig(out, dpi=80); plt.close(f); print('  ', out)


def figure_rmod(n, N, X, K):
    """one PCA for each rMod (as in og_probes.py): a row per rMod with the curves, the effect of its first 2 components and the scores"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m, r_, lvs = np.arange(1, N + 1), np.array([k[0] for k in K]), [label(lv) for lv in LEVELS[n]]
    col = {lv: plt.cm.plasma(.88 * i / (len(lvs) - 1)) for i, lv in enumerate(lvs)}
    mk = dict(zip(SEE, 'o^s' if len(SEE) == 3 else 'ov^Ds'))
    f, ax = plt.subplots(len(RM), 4, figsize=(19, 3.7 * len(RM)), squeeze=False)
    for a, r in zip(ax, RM):
        x, k = X[r_ == r], [q for q in K if q[0] == r]
        mu = x.mean(0)
        _, sv, V = np.linalg.svd(x - mu, full_matrices=False)
        V = V * np.sign(V.sum(1, keepdims=True))
        sc, fr = (x - mu) @ V.T, 100 * sv ** 2 / (sv ** 2).sum()
        e = [np.sqrt(((mu + sc[:, :j] @ V[:j] - x) ** 2).mean(1)) for j in (1, 2, 3)]
        print(f'   rMod {r}: PC1-3 {fr[0]:.2f} {fr[1]:.2f} {fr[2]:.2f} %; worst rms error with 1, 2, 3 components ' + ' '.join(f'{q.max():.4f}' for q in e))
        for y, q in zip(x, k):
            a[0].semilogx(m, y, color=col[label(q[2])], lw=1, alpha=.8, ls='-' if q[3] == N else ':')
        a[0].semilogx(m, mu, 'k', lw=2.2)
        a[0].set_title(f'rMod {r}: {len(x)} curves and their mean')
        for j in (0, 1):
            lo, hi = np.percentile(sc[:, j], [5, 95])
            a[j + 1].fill_between(m, mu + lo * V[j], mu + hi * V[j], color='#0072B2', alpha=.13, lw=0)
            for y, c, t in ((hi * V[j], '#0072B2', 'high score (95th percentile)'), (0, 'k', 'mean'), (lo * V[j], '#D55E00', 'low score (5th percentile)')):
                a[j + 1].semilogx(m, mu + y, color=c, lw=1.8, label=t)
            a[j + 1].set_title(f'rMod {r}: PC{j + 1}, {fr[j]:.1f} % of the variance')
        for z, q in zip(sc, k):
            a[3].plot(z[0], z[1], mk[q[1]], ms=6, mec=col[label(q[2])], mfc=col[label(q[2])] if q[3] == N else 'none')
        a[3].set(title=f'rMod {r}: worst rms error with 2 PCs {e[1].max():.3f}', xlabel='PC1 score', ylabel='PC2 score')
        for b in a[:3]:
            b.set(xlabel='KL mode', ylabel='optical gain', ylim=(0.2, 1.05))
    ax[0, 0].legend(handles=[plt.Line2D([], [], color=col[lv], lw=2, label=lv if lv == 'perfect' else f'{lv[1:]} e-') for lv in lvs], fontsize=8, ncol=2, loc='lower right')
    ax[0, 1].legend(fontsize=8, loc='lower right')
    ax[0, 3].legend(handles=[plt.Line2D([], [], marker=mk[s], ls='', color='grey', label=f'{s:g}"') for s in SEE], fontsize=8)
    for b in ax.flat:
        b.grid(alpha=.25); b.spines[['top', 'right']].set_visible(False)
    t = f' (dotted, hollow: {EXTRA[n, N][0]} controlled modes)' if (n, N) in EXTRA else ''
    f.suptitle(f'{"LBT " if LBT else ""}{SYS}, {n}x{n}, {N} modes: one PCA for each rMod{t}', fontsize=14, y=.998); f.tight_layout()
    out = f'{OUT}/og_pca_per_rmod_{SYS}_{n}x{n}_{N}modes{"_rmod2-6" if WIDE else ""}.png'
    f.savefig(out, dpi=80); plt.close(f); print('  ', out)


if __name__ == '__main__':
    wrong = 0
    for n, N in CASES:
        X, K, bad = curves(n, N)
        wrong += bad
        if 'check' not in sys.argv and len(X) > 4:
            figure(n, N, X, K)
            figure_rmod(n, N, X, K)
    sys.exit(bool('check' in sys.argv and wrong))
