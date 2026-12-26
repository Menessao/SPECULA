"""Comparison of the LBT budget with a pure integrator against the paper tables (see check_paper.py, paper_tables.py).
usage: python check_paper_cmp.py fixed|optim [--side dx]"""
import os, sys
from functools import lru_cache
import numpy as np
from astropy.io import fits
import check_paper as P
import eb_lbt as E
import ao_spectra as A
import levels as LV
from paper_tables import T2, T4

SIDE = sys.argv[sys.argv.index('--side') + 1] if '--side' in sys.argv else 'dx'
LG = np.log(P.GL)


@lru_cache(None)
def tab(tau, wind=1.0):
    d = np.load(f'{P.OUTP}/{SIDE}/costs_tau{tau:.2f}' + (f'_w{wind:.2f}' if wind != 1 else '') + '.npz')
    return {k: d[k] for k in d.files}


def _wt(s, a=0.7, b=1.0):
    return (s ** (5 / 3) - a ** (5 / 3)) / (b ** (5 / 3) - a ** (5 / 3))


@lru_cache(None)
def inputs(n, rm):
    """everything of one sampling and rMod that does not depend on fs: products of eb_lbt, per calibrated seeing"""
    P.setup(SIDE, n)
    N = P.SETS[n]
    see = (0.7, 1.0, 1.3)
    og = {s: E.og_table(rm, s) for s in see}
    al = {s: E.alias_var(rm, s) for s in see}
    lam = E.spectra(rm).var('pp')[:N].copy()                       # at 1.0"
    fit = np.load(f'{P.OUTP}/{SIDE}/fitting_kl_s1.0.npy') + A.unsampled_variance(A.atmosphere(E.L.YML[SIDE], 1.0), E.L.load_basis(SIDE)[1].shape[0])   # = eb_lbt.fitting
    R = fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_{n}x{n}_{N}modes.fits', 1).astype(float)
    nv = R.shape[1] // 2
    Rx, Ry = R[:, :nv], R[:, nv:]
    u, w = E.slope_weights(rm, 1.0)
    return dict(N=N, og=og, al=al, lam=lam, fit=fit, shot=((Rx ** 2 + Ry ** 2) @ u + 2 * (Rx * Ry) @ w) / 4,
                read=(Rx ** 2 + Ry ** 2).sum(1) / 4, npix=E.S.npix(SIDE, n), inp={s: E.inpupil(rm, s) for s in see})


def og_at(I, s, r2):
    """eb_lbt.og_of at a seeing without calibration: ln OG at the same mode-weighted residual, linear in seeing^(5/3) (0.7", 1.0")"""
    def one(q):
        x, og = I['og'][q]
        if r2 <= x[0]:
            return np.log(og[0])
        i = int(np.clip(np.searchsorted(x, r2) - 1, 0, len(x) - 2))
        t = min((r2 - x[i]) / (x[i + 1] - x[i]), 1.0 if r2 > x[-1] else 9)
        return (1 - t) * np.log(og[i]) + t * np.log(og[i + 1])
    if s in I['og']:
        return np.exp(one(s))
    t = _wt(s)
    return np.minimum(np.exp((1 - t) * one(0.7) + t * one(1.0)), 1.0)


def alias_at(I, s):
    if s in I['al']:
        return I['al'][s]
    t = np.log(s / 0.7) / np.log(1 / 0.7)
    return np.exp((1 - t) * np.log(I['al'][0.7]) + t * np.log(I['al'][1.0]))


def look(M, gl):
    """M (modes, GL) at gl per mode, linear in ln gl; inf when unstable"""
    x = np.interp(np.log(np.clip(gl, P.GL[0], P.GL[-1])), LG, np.arange(len(LG)))
    i = np.clip(x.astype(int), 0, len(LG) - 2)
    t, j = x - i, np.arange(len(gl)) if M.ndim == 2 else None
    a, b = (M[j, i], M[j, i + 1]) if M.ndim == 2 else (M[i], M[i + 1])
    return np.where(t == 0, a, (1 - t) * a + t * b)


def budget(tau, n, rm, fs, s, flux, nm, g, gtt=None, vib=None, og=None, f2=2.0, ron=0.4, usepup=True, al_scale=1.0, it=40, wind=1.0):
    """terms [nm^2] at total detected flux [ph/frame over the 4 pupils], nm controlled modes, gain g (gtt on tip-tilt).
    og: None = fixed point on the in-band residual; else a fixed vector. vib = (index in P.VIB, variance per axis)."""
    I, T = inputs(n, rm), tab(tau, wind)
    nm = min(int(nm), I['N'])
    fl = flux / I['npix'] * (np.mean([I['inp'][q] for q in (0.7, 1.0)]) if usepup else 1.0)
    nz = f2 * I['shot'] / fl + I['read'] * ron ** 2 / fl ** 2
    G = np.full(nm, float(g)); G[:2] = g if gtt is None else gtt
    k = s ** (5 / 3)
    Tn, An, Nn = T[f'T_{n}_{fs}'][:nm] * k, T[f'A_{n}_{rm:.0f}_{fs}'][:nm], T[f'N_{fs}']
    tail = I['lam'][nm:].sum() * k
    al = alias_at(I, s)[:nm] * al_scale
    r2, last = I['og'][1.0][0][0], None
    op = og_at(I, s, 0.0)[:nm]                               # aliasing: OG of the perfect-correction level
    for _ in range(it if og is None else 1):
        o = og_at(I, s, r2)[:nm] if og is None else og[:nm]
        gl = G * o
        with np.errstate(invalid='ignore'):
            t = look(Tn, gl); a = look(An, gl) * al / op ** 2; z = look(Nn, gl) * nz[:nm] / o ** 2
        if vib is not None:
            v = look(np.broadcast_to(T[f'V_{fs}'][vib[0]], (2, len(LG))), gl[:2]) * vib[1]
            t = t.copy(); t[:2] += v
        new = float(t.sum() + a.sum() + z.sum() + tail)
        w2 = E.LL.mode_weighted(np.r_[t + a + z, I['lam'][nm:] * k])       # the OG lookup
        if not np.isfinite(new):
            return None
        if last is not None and abs(w2 / r2 - 1) < 1e-4:
            break
        last, r2 = r2, w2
    return dict(fit=I['fit'][nm - 1] * k, time=t.sum(), noise=z.sum(), alias=a.sum(), og=o, inband=new,
                tot=I['fit'][nm - 1] * k + t.sum() + a.sum() + z.sum(), above=w2 > I['og'][1.0][0][-1])


def sr(v):
    return 100 * np.exp(-(2 * np.pi / 1650) ** 2 * v)


# sensitivity loss factor of the paper, fig. 3 (40x40), read by eye (+-0.02): total residual [nm] -> factor at the modes X3
X3 = (1, 5, 20, 50, 100, 200, 300, 400, 500)
FIG3 = {100: (.76, .72, .715, .72, .78, .84, .87, .90, .93), 120: (.67, .63, .615, .63, .70, .78, .82, .86, .895),
        150: (.60, .565, .55, .57, .65, .765, .82, .855, .89), 190: (.54, .48, .465, .485, .60, .72, .77, .80, .83),
        250: (.45, .42, .385, .415, .535, .66, .71, .74, .77), 350: (.38, .33, .315, .35, .47, .60, .65, .68, .71),
        450: (.36, .305, .30, .315, .43, .56, .61, .64, .67)}


def og_paper(tot):
    """fig. 3 factor at the nearest level of total residual (the paper picks one of 7 levels)"""
    r = min(FIG3, key=lambda k: abs(np.log(k / tot)))
    return np.interp(np.log(np.arange(1, 661)), np.log(X3), FIG3[r])


def line(r, b):
    if b is None:
        return 'UNSTABLE'
    q = {k: np.sqrt(b[k]) for k in ('fit', 'time', 'noise', 'alias', 'tot')}
    return ' '.join(f'{q[k]:6.1f}/{r[k]:<6.1f}' for k in ('fit', 'time', 'noise', 'alias', 'tot')) + \
        f" SR {sr(b['tot']):5.1f}/{r['sr']:<5.1f} OG {b['og'].min():.2f}-{b['og'].max():.2f} {'above' if b['above'] else ''}"


TAUS = (0, 0.35, 0.7, 1.05, 1.4)
if __name__ == '__main__' and sys.argv[1] == 'fixed':
    av = [r for r in T2 + T4 if os.path.exists(f"{E.L.ROOT[SIDE]}/optgains/pyr4.0_{int(r['nsub'])}x{int(r['nsub'])}_s1.3_{P.SETS[int(r['nsub'])]}modes_{LV.tag(E.GRID_LEVELS[int(r['nsub'])][-1])}_og_pl.fits")]
    print('ours/paper at the paper configuration (nm rms)   fit | time | noise | alias | total')
    for tau in TAUS:
        for rm in P.RM:
            e = []
            for r in av:
                b = budget(tau, int(r['nsub']), rm, int(r['fs']), r['see'], r['flux'], r['modes'], r['g'])
                e.append([np.nan] * 5 if b is None else [np.log(np.sqrt(b[k]) / r[k]) for k in ('fit', 'time', 'noise', 'alias', 'tot')])
            e = np.array(e)
            print(f'tau {tau} ms rMod {rm:.0f}: unstable {np.isnan(e[:, 0]).sum()}/{len(av)}; median ratio', np.round(np.exp(np.nanmedian(e, 0)), 2),
                  'rms ln time', np.round(np.sqrt(np.nanmean(e[:, 1] ** 2)), 2))
    for tau, rm in ((0.7, 3.0),):
        for r in av:
            print(tau, rm, r['see'], r['mag'], f"{int(r['nsub'])} {int(r['fs'])}Hz n{int(r['modes'])} g{r['g']}", line(r, budget(tau, int(r['nsub']), rm, int(r['fs']), r['see'], r['flux'], r['modes'], r['g'])))
