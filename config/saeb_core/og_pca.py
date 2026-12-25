"""Check and PCA of the production optical gains (levels.CALIB_LEVELS: closed loops + perfect correction), all rMods, seeings and levels.
usage: python og_pca.py dx|sx|ekarus [check]     check: only verify that every curve is there, finite and positive (exit status 1 if not)
One figure per sampling, <results of the system>/og_pca/og_pca_<system>_<sampling>.png: curves, effect of the first 3 components, scores,
simulated against rebuilt curves; missing curves are left out and counted."""
import os
import sys
import numpy as np
from astropy.io import fits
from specula.mmlib.utils import seeing_tag

SYS = sys.argv[1]
LBT = SYS in ('dx', 'sx')
sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/{"lbt_eb" if LBT else "ekarus"}')
import levels as LV
CAL = f'/raid1/mmenessini/calibration/SOUL/eb_{SYS}' if LBT else '/raid1/mmenessini/calibration/ekarus'
OUT = (f'/raid1/mmenessini/results/lbt/eb_lbt/{SYS}' if LBT else '/raid1/mmenessini/results/ekarus') + '/og_pca'
CASES = ((40, 600), (40, 500), (20, 250), (13, 100), (10, 54)) if LBT else ((40, 350), (20, 220), (10, 54))
RM, SEE = ((0, 2, 3, 4), (0.7, 1.0, 1.3)) if LBT else ((0, 1, 2, 3, 4, 5), (1.0, 1.5, 2.0))
label = lambda lv: lv if isinstance(lv, str) else 'perfect'


def curves(n, N):
    """OG curves, their (rMod, seeing, level) and the number of missing or wrong ones"""
    X, K, bad = [], [], 0
    for rm, s, lv in ((rm, s, lv) for rm in RM for s in SEE for lv in LV.CALIB_LEVELS[n]):
        t = f'pyr{rm:.1f}_{n}x{n}_s{seeing_tag(s)}_{N}modes_'
        f, loop = f'{CAL}/optgains/{t}{lv if isinstance(lv, str) else "c1.000-1.000-f1.00"}_og_pl.fits', f'{CAL}/loops/{t}{lv}.fits'
        x = fits.getdata(f)[:N].astype(float) if os.path.exists(f) and (label(lv) == 'perfect' or os.path.exists(loop)) else np.zeros(1)
        if np.isfinite(x).all() and x.min() > 0:
            X.append(x), K.append((rm, s, lv))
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
    sc, fr, mk = (X - mu) @ V.T, 100 * sv ** 2 / (sv ** 2).sum(), dict(zip(SEE, 'o^s'))
    for k in (1, 2, 3):
        e = np.sqrt(((mu + sc[:, :k] @ V[:k] - X) ** 2).mean(1)); w = K[e.argmax()]
        print(f'   {k} components: {fr[:k].sum():.1f} % of the variance, worst rms error {e.max():.4f} (rMod {w[0]}, {w[1]}", {label(w[2])})')
    col = lambda r: plt.cm.viridis(0.9 * r / max(RM))
    key = [plt.Line2D([], [], marker='o', ls='-', color=col(r), label=f'rMod {r}') for r in RM]
    f, ax = plt.subplots(2, 3, figsize=(17, 9.5)); a = ax.flat
    for x, (r, _, _) in zip(X, K):
        a[0].semilogx(m, x, color=col(r), lw=1, alpha=.75)
    a[0].semilogx(m, mu, 'k', lw=2.5)
    a[0].legend(handles=key + [plt.Line2D([], [], color='k', lw=2.5, label='mean')], fontsize=9, ncol=2)
    a[0].set_title(f'1. All {len(X)} simulated OG curves')
    for k in range(3):
        lo, hi = np.percentile(sc[:, k], [5, 95])
        a[k + 1].fill_between(m, mu + lo * V[k], mu + hi * V[k], color='#0072B2', alpha=.13, lw=0)
        for y, c, t in ((hi * V[k], '#0072B2', 'high score (95th percentile)'), (0, 'k', 'mean'), (lo * V[k], '#D55E00', 'low score (5th percentile)')):
            a[k + 1].semilogx(m, mu + y, color=c, lw=2, label=t)
        a[k + 1].set_title(f'{k + 2}. What PC{k + 1} does ({fr[k]:.1f} % of the variance)'); a[k + 1].legend(fontsize=9)
    for (r, s, _), z in zip(K, sc):
        a[4].plot(z[0], z[1], mk[s], color=col(r), ms=8, mec='white', mew=.7)
    a[4].legend(handles=key + [plt.Line2D([], [], marker=mk[s], ls='', color='grey', label=f'{s:g}"') for s in SEE], fontsize=9, ncol=2)
    a[4].set(title='5. Each curve as a point', xlabel='PC1 score', ylabel='PC2 score')
    o = e.argsort()                                                 # error with 3 components
    for i, c, w in ((o[len(o) // 2], '#009E73', 'median'), (o[-1], '#D55E00', 'worst')):
        a[5].semilogx(m, X[i], color=c, lw=1.6, label=f'{w}: rMod {K[i][0]}, {K[i][1]}", {label(K[i][2])}, rms {e[i]:.3f}')
        a[5].semilogx(m, mu + sc[i, :3] @ V[:3], 'k--', lw=1.4, label='rebuilt from 3 components' if w == 'worst' else None)
    a[5].legend(fontsize=9); a[5].set_title('6. Simulated vs rebuilt curves')
    for i in (0, 1, 2, 3, 5):
        a[i].set(xlabel='KL mode', ylabel='optical gain', ylim=(min(0, a[i].get_ylim()[0]), 1.05))
    for b in a:
        b.grid(alpha=.25); b.spines[['top', 'right']].set_visible(False)
    f.suptitle(f'{"LBT " if LBT else ""}{SYS}, {n}x{n}, {N} modes: PCA of the optical gains', fontsize=14); f.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    out = f'{OUT}/og_pca_{SYS}_{n}x{n}_{N}modes.png'
    f.savefig(out, dpi=80); plt.close(f); print('  ', out)


wrong = 0
for n, N in CASES:
    X, K, bad = curves(n, N)
    wrong += bad
    if 'check' not in sys.argv and len(X) > 4:
        figure(n, N, X, K)
sys.exit(bool('check' in sys.argv and wrong))
