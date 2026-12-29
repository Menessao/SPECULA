"""How many optical gain probes, on which modes and with which formula: the OG of a few modes is measured on sky, the whole curve is rebuilt
from the calibrated ones (og_pca.py). usage: python og_probes.py ekarus wide     figure and table: <results>/og_pca/og_probes_*
Curve of one rMod (known, so each rMod has its own mean mu and components V): g = mu + V c. Probes on the modes p, y = g_p + error.
- 'K PC': c = pinv(V_p) (y - mu_p), least squares on K components;
- 'MMSE': g = mu + C_:p (C_pp + s^2 I)^-1 (y - mu_p), C = covariance of the calibrated curves (all the components, damped by their variance).
Error: rms over the modes and the curves of one seeing never used in mu, V, C (each seeing in turn), + the propagated probe error.
Probe error s: absolute, equal for every mode. 'total': the probe power is shared, s sqrt(P) for each of P probes; 'each': s for each."""
import itertools
import sys
import numpy as np
import og_pca as G

STRAT = ((1, 1), (2, 1), (2, 2), (2, 0), (3, 2), (3, 3), (3, 0))      # (probes, components; 0: MMSE)
SIG = (0.003, 0.01, 0.02, 0.03, 0.05)
name = lambda P, k: f'{P} probe{"s" * (P > 1)}, ' + (f'{k} PC' if k else 'MMSE')


class Fold:
    """calibrated curves tr, test curves te"""
    def __init__(self, tr, te):
        self.mu = tr.mean(0)
        D = tr - self.mu
        self.D, self.V, self.C, self.te = D, np.linalg.svd(D, full_matrices=False)[2][:3], D.T @ D / len(D), te - self.mu

    def error(self, p, s, k):
        """mean square error of every test curve"""
        p = list(p)
        g = self.V[:k].T @ np.linalg.pinv(self.V[:k, p].T) if k else np.linalg.solve(self.C[np.ix_(p, p)] + max(s, 2e-3) ** 2 * np.eye(len(p)), self.C[p]).T
        return ((self.te[:, p] @ g.T - self.te) ** 2).mean(1) + s ** 2 * (g ** 2).sum(1).mean()


def folds(X, K, r):
    a = np.array([k[0] for k in K]) == r
    s = np.array([k[1] for k in K])
    return [Fold(X[a & (s != q)], X[a & (s == q)]) for q in np.unique(s[a])]


def rms(F, p, s, k):
    e = np.concatenate([f.error(p, s, k) for f in F])
    return e.mean() ** .5, e.max() ** .5


def best(F, m, P, s, k):
    return min(itertools.combinations(m, P), key=lambda p: rms(F, p, s, k)[0])


def dip(X, K, r):
    """median mode of the minimum of the smoothed curves of the closed loops (not of the perfect correction)"""
    w = [np.convolve(x, np.ones(5) / 5, 'valid')[3:].argmin() + 5 for x, k in zip(X, K) if k[0] == r and not isinstance(k[2], tuple)]
    return int(np.median(w))


def study(n, N):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    X, K, _ = G.curves(n, N)
    m2, m3 = (np.unique(np.round(np.geomspace(1, N, q)).astype(int)) - 1 for q in (22, 13))
    FF = {r: folds(X, K, r) for r in G.RM}
    f, ax = plt.subplots(1, 3, figsize=(17, 5)); a = ax.flat
    for how in ('total', 'each'):
        print(f' probe error s, {how}: rms error of the curve (mean over the rMods), best modes of each rMod\n   {"":18s}' + ''.join(f'{s:>9.3f}' for s in SIG))
        for i, (P, k) in enumerate(STRAT):
            y = []
            for s in SIG:
                q = s * P ** .5 if how == 'total' else s
                y.append(np.mean([rms(FF[r], best(FF[r], m2 if P < 3 else m3, P, q, k), q, k)[0] ** 2 for r in G.RM]) ** .5)
            print(f'   {name(P, k):18s}' + ''.join(f'{v:9.4f}' for v in y), flush=True)
            if how == 'total':
                a[0].loglog(SIG, y, color=('#999999', '#D55E00', '#0072B2')[P - 1], ls={0: '-', 1: ':', 2: '--', 3: '-.'}[k], marker='o', ms=4, label=name(P, k))
    a[0].set(title='1. Error of the rebuilt curve, seeing not in the calibration', xlabel='error of one probe with all the probe power', ylabel='rms OG error')
    a[0].legend(fontsize=9)
    s = 0.01 * 2 ** .5
    J, js = np.arange(N), [0, 1, 2, 4, 7, 11, 17, 25] + list(range(30, N, max(1, N // 60)))
    for r in G.RM:
        F, d, c = FF[r], dip(X, K, r) - 1, plt.cm.viridis(0.9 * r / max(G.RM))
        p = best(F, m2, 2, s, 2)
        hi = [rms(F, (d, j), s, 2)[0] if abs(j - d) > 2 else np.nan for j in js]
        a[1].semilogy(np.array(js) + 1, hi, color=c, label=f'rMod {r}: first probe on the dip, mode {d + 1}')
        fr = np.linalg.svd(X[[k[0] == r for k in K]] - X[[k[0] == r for k in K]].mean(0), full_matrices=False)[1] ** 2
        print(f'   rMod {r}: PC1-3 {np.round(100 * np.cumsum(fr)[:3] / fr.sum(), 2)} %; dip mode {d + 1}; best pair {[int(q) + 1 for q in p]} rms {rms(F, p, s, 2)[0]:.4f}; '
              f'dip + best second mode {js[int(np.nanargmin(hi))] + 1}: {np.nanmin(hi):.4f}; dip + mode {int(.6 * N)}: {rms(F, (d, int(.6 * N) - 1), s, 2)[0]:.4f}, worst curve {rms(F, (d, int(.6 * N) - 1), s, 2)[1]:.4f}')
    a[1].set(title='2. Two probes, 2 PC, s = 0.01 total: choice of the second mode', xlabel='mode of the second probe', ylabel='rms OG error', ylim=(None, .2)); a[1].legend(fontsize=9)
    r = 3
    c = np.array([k[0] == r for k in K]); mu = X[c].mean(0); V = np.linalg.svd(X[c] - mu, full_matrices=False)[2][:2]
    d = [dip(X, K, r) - 1, int(.6 * N) - 1]
    print('   formula, rMod 3: V_p =', np.round(V[:, d].T, 4).tolist(), ' condition number', round(float(np.linalg.cond(V[:, d].T)), 1))
    sel = [i for i in np.flatnonzero(c) if K[i][1] == 1.5]
    F = Fold(X[[i for i in np.flatnonzero(c) if K[i][1] != 1.5]], X[sel])
    g = F.V[:2].T @ np.linalg.inv(F.V[:2, d].T)
    for i in sel:
        col = plt.cm.plasma(.85 * G.LEVELS[n].index(K[i][2]) / (len(G.LEVELS[n]) - 1))
        a[2].semilogx(J + 1, X[i], color=col, lw=1.3, ls='-' if K[i][3] == N else ':')
        a[2].semilogx(J + 1, F.mu + g @ (X[i][d] - F.mu[d]), 'k--', lw=.9)
        a[2].plot(np.array(d) + 1, X[i][d], 'o', color=col, mec='k', ms=6)
    a[2].set(title=f'3. rMod 3, 1.5" not in the calibration: simulated, rebuilt (dashed) from 2 probes (dots)', xlabel='KL mode', ylabel='optical gain')
    for b in a:
        b.grid(alpha=.25, which='both'); b.spines[['top', 'right']].set_visible(False)
    f.suptitle(f'{G.SYS}, {n}x{n}, {N} modes: rebuilding the optical gains from probes'); f.tight_layout()
    out = f'{G.OUT}/og_probes_{G.SYS}_{n}x{n}_{N}modes{"_rmod2-6" if G.WIDE else ""}.png'
    f.savefig(out, dpi=80); plt.close(f); print('  ', out)


if __name__ == '__main__':
    for case in G.CASES:
        study(*case)
