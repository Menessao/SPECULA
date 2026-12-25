"""Does the optical gain depend on the controller, beyond the residual it leaves? LBT, 40x40, one seeing and one rMod: closed loops with
different controllers, corrected modes and fluxes, interaction matrix around the residual phases of each (as the simpc stage), PCA.
controllers  leaky, iir2: per-mode optimum of the budget (divided by the OG); int: integrator with one gain for all the modes (no OG
             correction), the best one with |S| <= 6 dB (as leaky, iir2); int_low / int_high: the same badly tuned, 0.3 x the best gain / half way to the stability limit
modes        600, 250, 100 controlled; the OG is always calibrated on the first 600; flux [e-/ms/subap40]: 1000, 1, 0.1
usage: python og_controllers.py loops|calib [K/NJOBS]   |   plot      (from config/lbt_eb; CUDA_VISIBLE_DEVICES picks the GPU)
Files: calibration/SOUL/eb_dx/loops/ctrl_*.fits (69 residual phases + variance per mode), optgains/ctrl_*_og_pl.fits, pcim/ctrl_*.
Figures: results/lbt/eb_lbt/dx/og_controllers/"""
import os
import sys
import types
import numpy as np
from astropy.io import fits
SIDE, NSUB, RM, SEE, N0 = 'dx', 40, 3.0, 1.0, 600
CTRL, MODES, FLUXES = ('leaky', 'iir2', 'int', 'int_low', 'int_high'), (600, 250, 100), (1000., 1., 0.1)
CASES = [(c, N, f) for f in FLUXES for N in MODES for c in CTRL]
LOST = 2000.0                                                       # [nm] in-band residual of a diverged loop: left out
ROOT = f'/raid1/mmenessini/calibration/SOUL/eb_{SIDE}'
HERE = os.path.dirname(os.path.abspath(__file__))
name = lambda c, N, f: f'ctrl_pyr{RM:.1f}_{NSUB}x{NSUB}_s{SEE:.1f}_{N}modes_f{f:g}_{c}'
mine = lambda: CASES[int(sys.argv[2].split('/')[0])::int(sys.argv[2].split('/')[1])] if len(sys.argv) > 2 else CASES


def loops():
    import specula
    specula.init(0)
    import eb_lbt as E, levels as LV, loop_levels as LL
    from specula.mmlib.compute_rec import compute_and_save_rec
    K = LL.LoopLevels(E, f'lbt_main_{SIDE}.yml', ROOT, lambda p, n: p['ocam'].update(binning=1), LV.GRID_LEVELS, side=SIDE)
    for N in MODES:
        t = f'pyr{RM:.1f}_{NSUB}x{NSUB}'
        if not os.path.exists(f'{ROOT}/rec/{t}_{N}modes.fits'):
            compute_and_save_rec(ROOT, im_tag=t + '_im', rec_tag=f'{t}_{N}modes', Nmodes=N, overwrite=True)
    for c, N, f in mine():
        out = f'{ROOT}/loops/{name(c, N, f)}.fits'
        if os.path.exists(out):
            continue
        K.configure(NSUB, N0)                                       # inputs of the design: the 600-mode products, first N modes
        fs = K.frame_rate(NSUB, N0, SEE, f)
        kind = c if c in ('leaky', 'iir2') else 'leaky'
        og = E.design(RM, SEE, fs, f, kind, 'em600')['og']
        nz = E.noise0(RM, SEE, f, fs, 'em600')
        B, A, J = [], [], []
        parts = [(m, E.loop(RM, SEE, fs, nz / og ** 2, m)) for m in np.array_split(np.arange(N), max(N // 100, 1))]
        if kind == c:
            for m, L in parts:
                with K.margin():
                    r = L.optimize(kind)
                B.append(r.b / og[m, None]), A.append(r.a), J.append(L.cost(r))
            b, a, J = np.concatenate(B), np.concatenate(A), np.concatenate(J)
        else:
            def cost(g):
                return np.concatenate([L.cost(types.SimpleNamespace(b=g * og[m, None], a=np.tile([1.0, -(1 - 1e-7)], (len(m), 1)), modes=m)) for m, L in parts])
            G = np.geomspace(0.002, 3, 90)
            T = np.array([cost(g).sum() for g in G])                 # nan if one mode is unstable
            ok = np.isfinite(T)
            Q = parts[0][1]; z, Pd = Q.z1.cpu().numpy()[1:], Q.Pd.cpu().numpy()[1:]
            peak = np.array([(1 / np.abs(1 + g * og[:N].max() / (1 - z) * Pd)).max() for g in G])       # the mode with the highest gain
            safe = ok & (peak <= 10 ** (LL.SENS_DB / 20))           # the margin of the other loops
            best = g = G[safe][np.argmin(T[safe])]
            g = dict(int=g, int_low=0.3 * g, int_high=0.5 * (g + G[ok].max()))[c]
            print(f'{name(c, N, f)}: gain {g:.3f} (best {best:.3f}, limit {G[ok].max():.2f})', flush=True)
            b, a, J = np.full((N, 1), g), np.tile([1.0, -(1 - 1e-7)], (N, 1)), cost(g)
        K.loop(out, RM, NSUB, SEE, N, f, fs, b, a, float(np.sum(J)), n_res=N0)


def calib():
    import loop_levels as LL
    K = LL.LoopLevels(None, f'lbt_main_{SIDE}.yml', ROOT, lambda p, n: p['ocam'].update(binning=1), None)
    for case in mine():
        src = f'{ROOT}/loops/{name(*case)}.fits'
        if not os.path.exists(src):
            continue
        if fits.getheader(src)['INBAND'] > LOST:
            print(f'{name(*case)}: loop lost, not calibrated', flush=True)
            continue
        K.calibrate(name(*case), src, RM, NSUB, N0)


def pca(X):
    """mean, variance of every component, components (sign: positive sum)"""
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, S ** 2 / len(X), Vt * np.sign(Vt.sum(1, keepdims=True))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = f'/raid1/mmenessini/results/lbt/eb_lbt/{SIDE}/og_controllers'
    os.makedirs(out, exist_ok=True)
    og = {c: fits.getdata(f'{ROOT}/optgains/{name(*c)}_og_pl.fits').astype(float) for c in CASES if os.path.exists(f'{ROOT}/optgains/{name(*c)}_og_pl.fits')}
    rv = {c: fits.getdata(f'{ROOT}/loops/{name(*c)}.fits', 'RV').astype(float) for c in og}
    print(f'{len(og)} of {len(CASES)} cases')
    x = np.arange(1, N0 + 1)
    col = dict(zip(CTRL, ('#0072B2', '#009E73', '#000000', '#E69F00', '#D55E00')))
    lab = dict(leaky='leaky', iir2='IIR2', int='integrator, best scalar gain', int_low='integrator, gain too low', int_high='integrator, gain too high')
    mk = dict(zip(MODES, 'os^'))
    tot = {c: np.sqrt(rv[c].sum()) for c in og}                       # modes 1-600, corrected or not
    e = np.unique(np.round(np.geomspace(1, N0 + 1, 40)).astype(int))
    xb = np.array([x[a - 1:b - 1].mean() for a, b in zip(e[:-1], e[1:])])
    bm = lambda v: np.array([v[a - 1:b - 1].mean() for a, b in zip(e[:-1], e[1:])])
    for what in ('residual', 'og'):
        f, ax = plt.subplots(3, 3, figsize=(16, 11.5), sharex=True, sharey=True)
        for i, fl in enumerate(FLUXES):
            for j, N in enumerate(MODES):
                a = ax[i, j]
                for c in CTRL:
                    k = (c, N, fl)
                    if k in og:
                        if what == 'og':
                            a.semilogx(xb, bm(og[k]), color=col[c], lw=1.6, label=f'{lab[c]} ({tot[k]:.0f} nm, {og[k].mean():.3f})')
                        else:
                            a.loglog(xb, np.sqrt(bm(rv[k])), color=col[c], lw=1.6, label=f'{lab[c]} ({tot[k]:.0f} nm)')
                a.axvline(N, color='grey', lw=.8, ls=':'); a.grid(alpha=.25, which='both'); a.legend(fontsize=8, loc='lower left' if what == 'residual' else 'best')
                a.set_title(f'{N} corrected modes, {fl:g} e-/ms/subap', fontsize=11)
        for a in ax[-1]: a.set_xlabel('KL mode')
        for a in ax[:, 0]: a.set_ylabel('residual per mode [nm rms]' if what == 'residual' else 'optical gain')
        if what == 'og': ax[0, 0].set_ylim(0, 1)
        f.suptitle(f'LBT {SIDE} {NSUB}x{NSUB}, rMod {RM:g}, {SEE:g}": ' + ('residual of the closed loops (total over modes 1-600)' if what == 'residual' else
                   'optical gain around the residual phases of each loop (total residual, mean OG)'))
        f.tight_layout(); f.savefig(f'{out}/{what}_controllers.png', dpi=100); plt.close(f)
    K = sorted(og, key=lambda c: tot[c]); X = np.array([og[c] for c in K]); r2 = np.array([tot[c] ** 2 for c in K]); m = X.mean(1)
    f, ax = plt.subplots(1, 2, figsize=(14, 5.4))
    p = np.polyfit(r2, np.log(m), 2); g = np.linspace(0, r2.max() * 1.02, 200)
    for k, r, v in zip(K, r2, m):
        ax[0].plot(np.sqrt(r), v, mk[k[1]], color=col[k[0]], ms=8, mec='white'); ax[1].plot(np.sqrt(r), 100 * (v / np.exp(np.polyval(p, r)) - 1), mk[k[1]], color=col[k[0]], ms=8, mec='white')
    ax[0].plot(np.sqrt(g), np.exp(np.polyval(p, g)), color='grey', lw=1.2, label='one curve of the total residual (fit)')
    for c in CTRL: ax[0].plot([], [], 'o', color=col[c], label=lab[c])
    for N in MODES: ax[0].plot([], [], mk[N], color='grey', label=f'{N} modes')
    ax[0].legend(fontsize=8.5); ax[0].set_ylabel('mean optical gain (modes 1-600)'); ax[1].set_ylabel('difference from the common curve [%]'); ax[1].axhline(0, color='grey', lw=.8)
    for a in ax: a.set_xlabel('total residual, modes 1-600 [nm rms]'); a.grid(alpha=.25)
    f.tight_layout(); f.savefig(f'{out}/og_vs_residual.png', dpi=110); plt.close(f)
    mu, ev, Vt = pca(X); fr = ev / ev.sum(); sc = (X - mu) @ Vt.T
    f, ax = plt.subplots(1, 3, figsize=(19, 5.2), gridspec_kw=dict(width_ratios=(1, 1.7, 1.3)))
    ax[0].semilogy(np.arange(1, 16), fr[:15], 'ko-', ms=4); ax[0].set_xlabel('component'); ax[0].set_ylabel('fraction of variance'); ax[0].set_title('eigenvalues')
    ax[1].semilogx(xb, bm(mu), 'k', lw=1.8, label='mean')
    for k, c in zip(range(3), ('#0072B2', '#D55E00', '#009E73')): ax[1].semilogx(xb, np.sqrt(ev[k]) * bm(Vt[k]), color=c, lw=1.6, label=f'PC{k + 1} x rms score ({100 * fr[k]:.2f} %)')
    ax[1].axhline(0, color='grey', lw=.6); ax[1].legend(fontsize=9); ax[1].set_xlabel('KL mode'); ax[1].set_title('mean and first 3 components')
    for q, k in enumerate(K): ax[2].plot(sc[q, 0], sc[q, 1], mk[k[1]], color=col[k[0]], ms=8, mec='white')
    ax[2].set_xlabel('PC1 score'); ax[2].set_ylabel('PC2 score'); ax[2].set_title('colour: controller, marker: corrected modes')
    for a in ax: a.grid(alpha=.25, which='both')
    f.tight_layout(); f.savefig(f'{out}/og_pca.png', dpi=110); plt.close(f)
    print('variance %', np.round(100 * fr[:5], 3))
    for k in (1, 2, 3):
        d = mu + sc[:, :k] @ Vt[:k] - X
        print(f'  {k} components: worst rms error {np.sqrt((d ** 2).mean(1)).max():.4f}, worst single mode {np.abs(d).max():.3f}')
    print('PC1 score vs total residual^2: correlation', np.round(np.corrcoef(r2, sc[:, 0])[0, 1], 4))
    dev = m / np.exp(np.polyval(p, r2)) - 1
    print(f'mean OG around one curve of the total residual: rms {100 * dev.std():.2f} %, worst {100 * np.abs(dev).max():.2f} % ({name(*K[int(np.abs(dev).argmax())])})')
    # the budget lookup: one loop per flux with the leaky integrator and the N of the case, ln OG linear in the residual variance
    for N in MODES:
        L = sorted((c for c in K if c[0] == 'leaky' and c[1] == N), key=lambda c: tot[c])
        if len(L) < 2:
            continue
        xl, yl = np.array([tot[c] ** 2 for c in L]), np.log([og[c] for c in L])
        for c in K:
            if c[1] == N and c[0] != 'leaky':
                i = int(np.clip(np.searchsorted(xl, tot[c] ** 2) - 1, 0, len(xl) - 2)); t = (tot[c] ** 2 - xl[i]) / (xl[i + 1] - xl[i])
                q = np.exp((1 - t) * yl[i] + t * yl[i + 1]) / og[c] - 1
                w = rv[c][:N] / rv[c][:N].sum()
                print(f'  lookup {N:3d} modes {c[2]:6g} {c[0]:9s} {tot[c]:4.0f} nm: OG {og[c].mean():.3f}, lookup mean {100 * q.mean():+5.1f} %, weighted by the residual {100 * (w * q[:N]).sum():+5.1f} %' + ('  (outside the leaky range)' if t < 0 or t > 1 else ''))
    print(out)


if __name__ == '__main__':
    os.chdir(HERE); sys.path.insert(0, HERE)
    import lbt_setup                                                 # config/saeb_core on the path
    dict(loops=loops, calib=calib, plot=plot)[sys.argv[1]]()
