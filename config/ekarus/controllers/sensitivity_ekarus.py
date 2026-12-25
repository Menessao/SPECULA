"""
Sensitivity of the leaky / IIR2 coefficients optimised at a nominal condition to seeing, flux, wind speed and OG errors,
against the Wiener bound of the NEW condition (ekarus, inputs and model of eb_ekarus.py).

usage (from config/ekarus/controllers, specula env; AO_DEVICE=cuda:N picks the GPU):
  python sensitivity_ekarus.py check                      # OG files + validation against eb_ekarus (run it first)
  python sensitivity_ekarus.py frozen [FLUX ...]          # frozen controllers + Wiener at the nominal rMod / fs
  python sensitivity_ekarus.py grid                       # Wiener with rMod / fs re-optimised (full grid, all fluxes)
  python sensitivity_ekarus.py reopt [FLUX ...]           # leaky / IIR2 re-optimised, nominal rMod / fs
  python sensitivity_ekarus.py plot
Results: results/ekarus/eb_ekarus/40x40_350modes/sensitivity/ (json per stage and flux, figures, csv).

STATUS 2026-12-20: 1000 e- dropped from FLUXES, figures and csv on disk not redrawn yet (they still include it). To do:
pass fmax=FMAX / f to series() for 'flux' in plot() (points brighter than m = 0), then rerun plot.

Nominal: 1.5", nominal wind, FLUX e-/ms/subap40, rMod / fs / EMCCD gain of the Wiener optimum of eb_ekarus at that flux.
- seeing, flux, wind ('tracked' OG): the controller divides by the TRUE OG, which is the fixed point OG(residual) of the
  loop being scored. Closed-loop stability then depends on the plant only: a frozen controller cannot become unstable.
- 'ogest', wrong OG estimate: the controller divides by og_nom / g (fixed), the true OG follows the residual obtained:
  loop gain error g OG(r2) / og_nom. The Wiener bound is the nominal one.
- 'ogtrue', the true OG is g OG(residual) and the controller still divides by og_nom: same gain error, but the noise is
  divided by the true OG, so that the Wiener bound (which knows the OG) moves too.
  inf = OG runaway (higher residual -> lower OG -> more noise in phase units): no solution below the open loop.
  The last two can be unstable. The solution reported is the smallest residual r2 = J(OG(r2)) reached from below; 'lin' is
  False when the loop is unstable at the nominal OG: the residual then only stays finite because it lowers the OG.
- residuals are IN-BAND (350 modes), nm rms; fitting is common to all the curves and stored apart.
- seeing between / beyond the calibrations (OG 1, 1.5, 2"; aliasing and null frames 1 ... 2"): ln OG of each correction
  level quadratic in s^(5/3), ln aliasing linear in ln s, null frames linear in s. Outside 1-2" = extrapolation.
"""
import os
import sys
import copy
import csv
import json
import time
from functools import lru_cache
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # modules of config/ekarus
import numpy as np
import torch
from astropy.io import fits
import ekarus_setup as EK                    # first: puts config/saeb_core on the path, ekarus defaults
import _backend as bk
import ao_spectra as A
import ao_control as C
import saeb_figures as S
import eb_ekarus as E

NOM_S = 1.5
FLUXES = (1.0, 10.0, 100.0)                             # 1000 e- dropped: m = -2.2 with 24 phot/e-
FMAX = 137.6                                           # m = 0: no brighter star is computed
SEE = (0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8, 2.0, 2.25, 2.5)
FX = (0.0316, 0.0562, 0.1, 0.178, 0.316, 0.562, 1.0, 1.78, 3.16, 5.62, 10.0)
WIND = (1 / 3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
OGE = tuple(np.round(np.geomspace(0.5, 2.0, 25), 4))   # contains 1
OGT = tuple(np.round(np.geomspace(0.5, 1.4, 17), 4))
RE = dict(seeing=(0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5), flux=(0.0316, 0.1, 0.316, 1.0, 3.16, 10.0),
          wind=(1 / 3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0))
WITH_OG = False                                       # optical-gain errors (ogest, ogtrue) in frozen / plot
CAM = 'em600'
KINDS = ('leaky', 'iir2')
OUT = f'{E.ROOT}/40x40_350modes/sensitivity'
ALIAS_S = ('1.0', '1.2', '1.25', '1.5', '1.75', '1.8', '2.0')


def init():
    """eb_ekarus configuration without rewriting its config.json. Pole limit: the value this study was computed with.
    No limit on |S| (the 20 dB one was dropped on 2026-12-18; those results are in limit_20dB/)."""
    C.SENS_MAX_DB = np.inf
    C.RHO = C.RHO_LEAK = 0.9995
    E.N, E.NMODES, E.OUT = 40, 350, f'{E.ROOT}/40x40_350modes'
    E.SUBM = np.unique(np.round(np.geomspace(1, E.NMODES, 48)).astype(int)) - 1
    os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------------------------------------ inputs vs seeing
def lin(x, xs, Y):
    """piecewise linear, extrapolated with the end segments."""
    i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    t = (x - xs[i]) / (xs[i + 1] - xs[i])
    return (1 - t) * Y[i] + t * Y[i + 1]


@lru_cache(None)
def _cal(rm, what):
    return np.array([S.cal('aliasing', f'pyr{rm:.1f}_40x40_350modes_s{s}_{what}.fits').ravel() for s in ALIAS_S])


@lru_cache(None)
def alias_var(rm, s):
    return np.exp(2 * lin(np.log(s), np.log(np.array(ALIAS_S, float)), np.log(_cal(rm, 'aliasing'))))


@lru_cache(None)
def _inpupil(rm):
    ind = fits.getdata(f'{E.CAL}/pupils/pyr_pupdata_40x40.fits', 1)
    ind = ind[ind >= 0].astype(int)
    fr = _cal(rm, 'frame_null')
    return fr[:, ind].sum(1) / fr.sum(1)


@lru_cache(None)
def _noise_parts(rm, s):
    """(shot, read) variance for one photoelectron per valid pixel per frame."""
    R2 = fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_40x40_350modes.fits', 1).astype(float) ** 2
    enf, ron = E.CAMS[CAM]
    return enf * R2 @ lin(s, np.array(ALIAS_S, float), _cal(rm, 'slopes_null')), R2.sum(1) * ron


def noise(rm, s, flux, fs):
    sh, rd = _noise_parts(rm, s)
    fl = flux * E.SUB * 1000.0 / fs * lin(s, np.array(ALIAS_S, float), _inpupil(rm)) / S.npix(40)
    return sh / fl + rd / fl ** 2


@lru_cache(None)
def og_table(rm, s):
    raise SystemExit('to adapt before a rerun (2026-12-25): the OG lookup of eb_ekarus takes the mode-weighted residual (loop_levels.mode_weighted), '
                     'different at every seeing; here and in controller_laws.py / model_errors_ekarus.py r2 is the total one')
    x = np.array(E.og_table(rm, 1.5)[0]) * (s / 1.5) ** (5 / 3)
    L = [np.log(E.og_table(rm, c)[1]) for c in (1.0, 1.5, 2.0)]
    u, v = s ** (5 / 3), np.array([1.0, 1.5 ** (5 / 3), 2.0 ** (5 / 3)])
    w = [np.prod([(u - v[j]) / (v[i] - v[j]) for j in range(3) if j != i]) for i in range(3)]
    return x, sum(a * b for a, b in zip(w, L))


def og_perfect(rm, s):
    """OG of the aliasing calibration (perfect correction), as eb_ekarus.og_perfect"""
    x, L = og_table(rm, s)
    assert x[0] == 0
    return np.exp(L[0])


def og_of(rm, s, r2):
    x, L = og_table(rm, s)
    return np.exp(lin(r2, x, L))


# ------------------------------------------------------------------------------------------------ loops
class Cell:
    """Folded spectra of one (rMod, fs, wind scale): seeing, flux and OG only rescale / add to them."""

    def __init__(self, rm, fs, k=1.0):
        sp = E.spectra(rm)
        kw = dict(wind_scale=k, n_freq=2 ** 15)
        self.L = C.Loop(sp, fs, E.delay(fs), alias_scale=0.0, **kw)
        one = C.Loop(sp, fs, E.delay(fs), alias_scale=1.0, **kw)
        self.Aa = (one.Sp - self.L.Sp) / bk.t(sp.var('aa')[:E.NMODES], bk.F64, bk.DEV64)[:, None]
        self.rm, self.fs, self.r0 = rm, fs, sp.r0

    def loop(self, s, flux, og, g=1.0, modes=None):
        """og: OG(residual); g og: true OG (noise); the aliasing calibration is referred to phase by og_perfect."""
        kr = (A.r0_from_seeing(s) / self.r0) ** (-5 / 3)
        t = lambda x: bk.t(x, bk.F64, bk.DEV64)[:, None]
        new = copy.copy(self.L)
        m = slice(None) if modes is None else bk.t(np.asarray(modes), dev=bk.DEV64)
        new.Sp = (kr * self.L.Sp[m] + t(alias_var(self.rm, s) / og_perfect(self.rm, s) ** 2)[m] * self.Aa[m]
                  + t(noise(self.rm, s, flux, self.fs) / (g * og) ** 2)[m])
        new.Xi, new.var_phi = kr * self.L.Xi[m], kr * self.L.var_phi[m]
        if modes is not None:
            new.modes = np.asarray(modes)
        return new


def fixed_point(f, r2, tol=1e-5, n=200):
    """r2 = f(r2), iterated from below (f grows with r2: noise and aliasing increase as the OG drops)."""
    for _ in range(n):
        new = f(r2)
        if not np.isfinite(new) or new > 1e9:
            return np.inf
        if abs(new - r2) < tol * r2:
            return new
        r2 = new
    return np.nan


def wiener(cell, s, flux, g=1.0):
    f = lambda r2: float(cell.loop(s, flux, og_of(cell.rm, s, r2), g).bound('siso')['J'].sum())
    return fixed_point(f, og_table(cell.rm, s)[0][0])


def frozen(cell, ctrl, s, flux):
    """fixed controller, true OG tracked."""
    f = lambda r2: float(cell.loop(s, flux, og_of(cell.rm, s, r2)).cost(ctrl).sum())
    return fixed_point(f, og_table(cell.rm, s)[0][0])


def mistuned(cell, ctrl, flux, og_nom, g, true, r_nom):
    """controller dividing by og_nom / g (true = False) or by og_nom with a true OG g OG(r2) (true = True)."""
    s = NOM_S

    def J(r2):
        og = og_of(cell.rm, s, r2)
        v = cell.loop(s, flux, og, g if true else 1.0).cost(ctrl, gain=(g * og / og_nom)[:, None]).sum()
        return float(v) if np.isfinite(v) else np.inf

    x = np.geomspace(0.5, 3e3, 100) * r_nom
    lo = None
    for hi in x:
        if J(hi) < hi:
            break
        lo = hi
    else:
        return np.inf, False
    if lo is None:
        return np.nan, True
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if J(mid) < mid else (mid, hi)
    return hi, bool(np.isfinite(cell.loop(s, flux, og_nom).cost(ctrl, gain=g).sum()))


# ------------------------------------------------------------------------------------------------ nominal
def nominal(flux):
    p = json.load(open(f'{E.OUT}/search_wiener_s{NOM_S}.json'))['best'][f'{flux:.4g}']
    assert p['cam'] == CAM
    return p['rmod'], p['fs']


def controller(flux, kind):
    """coefficients at the nominal condition (all modes, own OG fixed point)."""
    rm, fs = nominal(flux)
    f = f'{OUT}/nominal_{kind}_flux{flux:.3g}.npz'     # not the best_*.npz of eb_ekarus: those have |S| <= 20 dB
    if os.path.exists(f):
        d = np.load(f)
        return C.Controller(kind, d['b'], d['a'], np.arange(E.NMODES)), d['og'], float(d['terms'].sum())
    print(f'designing {kind} at rMod {rm:.0f}, {fs:.0f} Hz, {flux:g} e-', flush=True)
    d = E.exact(rm, NOM_S, fs, flux, kind, CAM)
    np.savez(f, rmod=rm, fs=fs, cam=CAM, **{k: v for k, v in d.items() if k != 'og_extrap'})
    return controller(flux, kind)


def conditions(flux, grids=None):
    g = grids or dict(seeing=SEE, flux=FX, wind=WIND)
    out = [('seeing', v, v, flux, 1.0) for v in g['seeing']]
    fx = [v for v in g['flux'] if v * flux <= FMAX]
    if fx[-1] * flux < 0.9 * FMAX and fx[-1] < 10:
        fx.append(FMAX / flux)
    out += [('flux', v, NOM_S, v * flux, 1.0) for v in fx]
    return out + [('wind', v, NOM_S, flux, v) for v in g['wind']]


def key(par, v):
    return f'{par}|{v:.4g}'


def save(name, d):
    json.dump(d, open(f'{OUT}/{name}.json', 'w'), indent=0)


def load(name):
    f = f'{OUT}/{name}.json'
    return json.load(open(f)) if os.path.exists(f) else {}


# ------------------------------------------------------------------------------------------------ stages
def run_frozen(flux):
    rm, fs = nominal(flux)
    ct = {k: controller(flux, k) for k in KINDS}
    out, t0 = {}, time.time()
    cell = Cell(rm, fs)
    for par, v, s, x, k in conditions(flux):
        c = cell if k == 1 else Cell(rm, fs, k)
        out[key(par, v)] = dict(wiener=wiener(c, s, x), **{q: frozen(c, ct[q][0], s, x) for q in KINDS})
    for g in OGE if WITH_OG else ():
        out[key('ogest', g)] = dict(wiener=out[key('seeing', NOM_S)]['wiener'])
    for g in OGT if WITH_OG else ():
        out[key('ogtrue', g)] = dict(wiener=wiener(cell, NOM_S, flux, g))
    for q in KINDS if WITH_OG else ():
        r_nom = out[key('seeing', NOM_S)][q]
        og_nom = og_of(rm, NOM_S, r_nom)
        for par, gs in (('ogest', OGE), ('ogtrue', OGT)):
            for g in gs:
                r, ok = mistuned(cell, ct[q][0], flux, og_nom, g, par == 'ogtrue', r_nom)
                out[key(par, g)].update({q: r, q + '_lin': ok, q + '_above': bool(r > og_table(rm, NOM_S)[0][-1])})
    out['nominal'] = dict(rmod=rm, fs=fs, fitting={f'{s:.4g}': E.fitting(s) for s in SEE})
    save(f'frozen_{flux:g}', out)
    print(f'frozen {flux:g} e-: {time.time() - t0:.0f} s', flush=True)


def run_grid():
    """Wiener bound of every condition on the full (rMod, fs) grid."""
    out = load('grid')
    for k in sorted({c[4] for c in conditions(1.0)}, key=lambda k: abs(np.log(k))):
        todo = [(f, *c) for f in FLUXES for c in conditions(f) if c[4] == k]
        for rm in E.RMODS:
            for fs in E.FSS:
                cid = f'{rm:.0f}|{fs:.0f}'
                miss = [q for q in todo if cid not in out.get(f'{q[0]:g}|{key(q[1], q[2])}', {})]
                if not miss:
                    continue
                t0, cell = time.time(), Cell(rm, fs, k)
                for f, par, v, s, x, _ in miss:
                    out.setdefault(f'{f:g}|{key(par, v)}', {})[cid] = wiener(cell, s, x)
                del cell
                torch.cuda.empty_cache()
                save('grid', out)
                print(f'grid wind x{k:.2f} rMod {rm:.0f} {fs:.0f} Hz: {len(miss)} in {time.time() - t0:.0f} s', flush=True)


def reopt(cell, s, x, kind):
    """residual variance of the controller re-optimised in this cell (see run_reopt); inf = OG runaway."""
    M, r2 = np.log(np.arange(E.NMODES) + 1), wiener(cell, s, x)
    top = float(cell.loop(s, x, np.ones(E.NMODES)).var_phi.sum())
    for it in range(12):
        if r2 > 0.5 * top:
            return np.inf
        old, og = r2, og_of(cell.rm, s, r2)
        c = cell.loop(s, x, og, modes=E.SUBM).optimize(kind)
        Jb = cell.loop(s, x, og).bound('siso')['J']
        r2 = float((Jb * np.exp(np.interp(M, M[E.SUBM], np.log(c.J / Jb[E.SUBM])))).sum())
        if it and abs(r2 / old - 1) < 0.01:
            return r2
    return np.nan


def run_reopt(flux):
    """leaky / IIR2 re-optimised at the new condition (48 modes, interpolated ratio to Wiener, OG fixed point to 1 %)."""
    rm, fs = nominal(flux)
    out = load(f'reopt_{flux:g}')
    for par, v, s, x, k in conditions(flux, RE):
        q = key(par, v)
        if q in out:
            continue
        t0, cell, r = time.time(), Cell(rm, fs, k), {}
        for kind in KINDS:
            r[kind] = reopt(cell, s, x, kind)
        out[q] = r
        save(f'reopt_{flux:g}', out)
        torch.cuda.empty_cache()
        print(f'reopt {flux:g} e- {q}: {np.sqrt(r["leaky"]):.2f} {np.sqrt(r["iir2"]):.2f} nm, {time.time() - t0:.0f} s', flush=True)



def check():
    """OG files (range, file = diag(R . IM_PC), monotonic) and this module against eb_ekarus."""
    bad = 0
    for rm in E.RMODS:
        R = fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_40x40_350modes.fits', 1).astype(float)
        for s in (1.0, 1.5, 2.0):
            for c in E.GRID_LEVELS[E.N]:
                og = fits.getdata(E.og_file(rm, s, c)).astype(float)[:E.NMODES]
                P = fits.getdata(E.pcim_file(rm, s, c)).astype(float)[:, :E.NMODES]
                dev = np.abs(np.einsum('ij,ji->i', R, P) / og - 1).max()
                bad += bool(og.min() < 0.05 or og.max() > 1 or dev > 1e-3)
        for s in SEE:
            L = og_table(rm, s)[1]
            if L.max() > 0 or (np.diff(L.mean(1)) > 0).any():
                bad += 1
                print(f'  OG at {s}" rMod {rm:.0f}: unphysical interpolation', np.exp(L.mean(1)).round(3), np.exp(L.max()))
        m = np.array([og_table(rm, s)[1].mean(1) for s in SEE])
        bad += bool((np.diff(m, axis=0) > 0).any())
        print(f'rMod {rm:.0f}: mean OG at level 0.99, seeing {SEE[0]}..{SEE[-1]}":', np.exp(m[:, 1]).round(3))
    print('OG problems:', bad)
    for x in (1.0, 100.0):
        rm, fs = nominal(x)
        c = Cell(rm, fs)
        for s in (1.0, 1.5, 2.0):
            ref = json.load(open(f'{E.OUT}/search_wiener_s{s}.json'))['evals'][E._key(rm, fs, x)][CAM]['total'] - E.fitting(s)
            print(f'{x:g} e- {s}" wiener: here {np.sqrt(wiener(c, s, x)):.3f}, eb_ekarus {np.sqrt(ref):.3f} nm')
        ct, og, r2 = controller(x, 'iir2')
        print(f'{x:g} e- iir2 nominal: here {np.sqrt(frozen(c, ct, NOM_S, x)):.3f}, eb_ekarus {np.sqrt(r2):.3f} nm')
        a = float(E.loop(rm, NOM_S, fs, og, E.noise0(rm, NOM_S, x, fs, CAM) / og ** 2, wind_scale=2.0).cost(ct).sum())
        b = float(Cell(rm, fs, 2.0).loop(NOM_S, x, og).cost(ct).sum())
        print(f'{x:g} e- iir2 wind x2 at fixed OG: Cell {np.sqrt(b):.4f}, C.Loop {np.sqrt(a):.4f} nm')


# ------------------------------------------------------------------------------------------------ figures
XL = dict(seeing='Seeing [arcsec]', flux='Flux / nominal', wind='Wind speed / nominal',
          ogest='True nominal OG / OG estimate', ogtrue='True OG / nominal OG')
TI = dict(seeing='Seeing', flux='Flux', wind='Wind speed', ogest='OG estimate error', ogtrue='True OG change')


def series(fr, par, q, fmax=None):
    k = [a for a in fr if a.startswith(par + '|') and not (fmax and float(a.split('|')[1]) > fmax)]
    k.sort(key=lambda a: float(a.split('|')[1]))
    return np.array([float(a.split('|')[1]) for a in k]), np.array([fr[a].get(q, np.nan) for a in k], float), k


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
    grid = load('grid')
    FR = {f: load(f'frozen_{f:g}') for f in FLUXES}
    RO = {f: load(f'reopt_{f:g}') for f in FLUXES}
    best = lambda f, k: min(grid[f'{f:g}|{k}'].items(), key=lambda a: a[1])
    ticks = dict(seeing=(0.8, 1, 1.5, 2, 2.5), flux=(0.03, 0.1, 0.3, 1, 3, 10), wind=(0.33, 0.5, 1, 2, 3),
                 ogest=(0.5, 0.7, 1, 1.4, 2), ogtrue=(0.5, 0.7, 1, 1.4))
    num = FuncFormatter(lambda v, _: f'{v:g}')

    def figure(pars, ratio, name):
        fig, ax = S.fig_mm(60 * len(pars), 190, len(FLUXES), len(pars), squeeze=False, sharex='col',
                           sharey=True if ratio else 'row')
        for i, f in enumerate(FLUXES):
            for j, p in enumerate(pars):
                a, fr = ax[i, j], FR[f]
                x, w, ks = series(fr, p, 'wiener')
                y = lambda v, ref=w: np.sqrt(v / ref) if ratio else np.sqrt(v)
                if p == 'seeing':
                    for lo, hi in ((0.78, 1.0), (2.0, 2.56)):
                        a.axvspan(lo, hi, color='#000000', alpha=0.06, lw=0)
                a.plot(x, y(w), color=S.CTRL['wiener'], lw=1.6, label='Wiener, nominal rMod and fs')
                if p in ('seeing', 'flux', 'wind'):
                    a.plot(x, y(np.array([best(f, k)[1] for k in ks])), ':', color=S.CTRL['wiener'], lw=1.8,
                           label='Wiener, re-optimised rMod and fs')
                for q in KINDS:
                    _, v, _ = series(fr, p, q)
                    a.plot(x, y(np.where(np.isfinite(v), v, np.nan)), '-o', ms=3, color=S.CTRL[q], label=f'{S.NAME[q]}, frozen')
                    bad = ~np.isfinite(v)
                    if bad.any():
                        a.plot(x[bad], np.full(bad.sum(), 0.97 if q == 'leaky' else 0.92), 'x', ms=4, color=S.CTRL[q],
                               transform=a.get_xaxis_transform())
                    if p.startswith('og'):
                        un = np.array([not fr[k][q + '_lin'] for k in ks])
                        a.plot(x[un], y(v)[un], 'o', ms=3.4, mfc='white', color=S.CTRL[q])
                        if p == 'ogest':
                            a.axhline(y(v)[np.argmin(abs(x - 1))], ls='--', lw=0.9, color=S.CTRL[q])
                    else:
                        xr, vr, kr = series(RO[f], p, q)
                        wr = np.array([fr[k]['wiener'] for k in kr])
                        a.plot(xr, y(vr, wr), '--', lw=0.9, color=S.CTRL[q], label=f'{S.NAME[q]}, re-optimised')
                a.axvline(NOM_S if p == 'seeing' else 1, color=S.GREY, lw=0.7, ls=':')
                a.set_xscale('log')
                a.xaxis.set_major_locator(FixedLocator(ticks[p]))
                a.xaxis.set_major_formatter(num)
                a.xaxis.set_minor_formatter(NullFormatter())
                a.set_xlim(ticks[p][0] * 0.96, ticks[p][-1] * 1.04)
                if i == 0:
                    a.set_title(TI[p])
                if i == len(FLUXES) - 1:
                    a.set_xlabel(XL[p])
            n = fr['nominal']
            ax[i, 0].set_ylabel(f'{f:g} e$^-$/ms/subap\nrMod {n["rmod"]:.0f}, {n["fs"]:.0f} Hz\n'
                                + ('residual / Wiener' if ratio else 'in-band residual [nm]'))
            if ratio:
                ax[i, 0].set_ylim(0.8, 3)
            else:
                ax[i, 0].set_yscale('log')
                hi = max(np.sqrt(max(series(fr, p, q)[1][np.isfinite(series(fr, p, q)[1])].max() for q in KINDS))
                         for p in ('seeing', 'flux', 'wind') if p in pars) if 'seeing' in pars else None
                if hi:
                    ax[i, 0].set_ylim(0.9 * min(np.sqrt(best(f, k)[1]) for p in pars if p != 'ogest'
                                                for k in series(fr, p, 'wiener')[2]), 1.1 * hi)
                ax[i, 0].yaxis.set_major_locator(plt.LogLocator(subs=(1, 2, 5)))
                ax[i, 0].yaxis.set_major_formatter(num)
                ax[i, 0].yaxis.set_minor_formatter(NullFormatter())
        h, l = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc='outside lower center', ncol=3)
        fig.savefig(f'{OUT}/{name}.png')
        fig.savefig(f'{OUT}/{name}.pdf')
        plt.close(fig)

    main = ('seeing', 'flux', 'wind', 'ogest') if WITH_OG else ('seeing', 'flux', 'wind')
    figure(main, True, 'sensitivity_ratio')
    figure(main, False, 'sensitivity_nm')
    if WITH_OG:
        figure(('ogest', 'ogtrue'), True, 'sensitivity_og')
    with open(f'{OUT}/sensitivity.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow('flux_e parameter value wiener_nm wiener_reopt_nm reopt_rmod_fs leaky_nm iir2_nm leaky_reopt_nm '
                   'iir2_reopt_nm leaky_linear_stable iir2_linear_stable fitting_nm'.split())
        for f in FLUXES:
            for p in (*main, 'ogtrue'):
                for x, k in zip(*series(FR[f], p, 'wiener')[::2]):
                    d, r, o = FR[f][k], RO[f].get(k, {}), not p.startswith('og')
                    b = best(f, k) if o else ('', np.nan)
                    w.writerow([f, p, x, *(f'{np.sqrt(v):.3f}' for v in (d['wiener'], b[1])), b[0],
                                *(f'{np.sqrt(v):.3f}' for v in (d['leaky'], d['iir2'], r.get('leaky', np.nan), r.get('iir2', np.nan))),
                                d.get('leaky_lin', ''), d.get('iir2_lin', ''),
                                f'{np.sqrt(E.fitting(x if p == "seeing" else NOM_S)):.2f}'])
    print('saved', OUT)


if __name__ == '__main__':
    init()
    stage, fl = sys.argv[1], [float(x) for x in sys.argv[2:]] or FLUXES
    if stage in ('frozen', 'reopt'):
        for f_ in fl:
            dict(frozen=run_frozen, reopt=run_reopt)[stage](f_)
    else:
        dict(check=check, grid=run_grid, plot=plot)[stage]()
