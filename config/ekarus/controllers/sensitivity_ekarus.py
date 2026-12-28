"""
Sensitivity of the leaky / IIR2 coefficients optimised at a nominal condition to seeing, flux, wind speed and OG errors,
against the Wiener bound of the NEW condition (ekarus, inputs and model of eb_ekarus.py).

usage (from config/ekarus/controllers, specula env; AO_DEVICE=cuda:N picks the GPU):
  python sensitivity_ekarus.py check                      # OG files + validation against eb_ekarus (run it first)
  python sensitivity_ekarus.py frozen [FLUX ...]          # frozen controllers + Wiener at the nominal rMod / fs
  python sensitivity_ekarus.py reopt [FLUX ...]           # leaky / IIR2 re-optimised, nominal rMod / fs
  python sensitivity_ekarus.py plot
Results: results/ekarus/eb_ekarus/40x40_350modes/sensitivity/ (json per stage and flux, figures, csv).

2026-12-25: OG lookup of eb_ekarus (closed-loop levels, mode-weighted residual), aliasing referred to phase by og_perfect, pole limit
of the budget, no limit on |S| (user), fluxes 0.1 / 1 / 10 / 100 e-, seeing only between the calibrations (1-2"). Two losses:
frozen / re-optimised = cost of the wrong assumption; re-optimised / Wiener = limit of the controller type.

Nominal: 1.5", nominal wind, FLUX e-/ms/subap40, RMOD (3), fs of the Wiener optimum of
eb_ekarus at that rMod and flux, EMCCD gain 600.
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
- seeing between / beyond the calibrations (OG 1, 1.5, 2"; aliasing and null frames 1 ... 2"): ln OG quadratic in s^(5/3) at the
  same (mode-weighted residual) / s^(5/3), ln aliasing linear in ln s, null frames linear in s. Outside 1-2" = extrapolation.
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
import ekarus_setup                         # first: puts config/saeb_core on the path, ekarus defaults
import _backend as bk
import ao_spectra as A
import ao_control as C
import saeb_figures as S
import eb_ekarus as E
import loop_levels as LL

NOM_S = 1.5
RMOD = 3.0                                             # rMod of the nominal loops (user, 2026-12-25)
FLUXES = (0.1, 1.0, 10.0, 100.0)
SEE = (1.0, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8, 2.0)
FX = (0.1, 0.178, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0)
WIND = (0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5, 1.75, 2.0)
OGE = tuple(np.round(np.geomspace(0.5, 2.0, 25), 4))   # contains 1
OGT = tuple(np.round(np.geomspace(0.5, 1.4, 17), 4))
RE = dict(seeing=(1.0, 1.2, 1.5, 1.8, 2.0), fx=(0.1, 0.25, 0.5, 1.0, 2.0, 10.0), wind=(0.5, 0.7, 1.0, 1.2, 1.5, 2.0))
WITH_OG = True                                        # optical-gain errors (ogest, ogtrue) in frozen / plot
CAM = 'em600'
KINDS = ('leaky', 'iir2')
OUT = f'{E.ROOT}/40x40_{E.NMODES}modes/sensitivity'
ALIAS_S = ('1.0', '1.2', '1.25', '1.5', '1.75', '1.8', '2.0') if ekarus_setup.DM == 'sim' else ('1.0', '1.25', '1.5', '1.75', '2.0')


def init(n=40, nm=E.NMODES):
    """eb_ekarus configuration without rewriting its config.json. Pole limit of the budget; no limit on |S| (user,
    2026-12-18 and 2026-12-25; eb_ekarus has 20 dB)."""
    C.SENS_MAX_DB = np.inf
    E.N, E.NMODES, E.OUT = n, nm, f'{E.ROOT}/{n}x{n}_{nm}modes'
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
    return np.array([S.cal('aliasing', f'pyr{rm:.1f}_{E.N}x{E.N}_{E.NMODES}modes_s{s}_{what}.fits').ravel() for s in ALIAS_S])


@lru_cache(None)
def alias_var(rm, s):
    return np.exp(2 * lin(np.log(s), np.log(np.array(ALIAS_S, float)), np.log(_cal(rm, 'aliasing'))))


@lru_cache(None)
def _inpupil(rm):
    ind = fits.getdata(f'{E.CAL}/pupils/pyr_pupdata_{E.N}x{E.N}.fits', 1)
    ind = ind[ind >= 0].astype(int)
    fr = _cal(rm, 'frame_null')
    return fr[:, ind].sum(1) / fr.sum(1)


@lru_cache(None)
def _noise_parts(rm, s):
    """(shot, read) variance for one photoelectron per valid pixel per frame."""
    R2 = fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_{E.N}x{E.N}_{E.NMODES}modes.fits', 1).astype(float) ** 2
    enf, ron = E.CAMS[CAM]
    return enf * R2 @ lin(s, np.array(ALIAS_S, float), _cal(rm, 'slopes_null')), R2.sum(1) * ron


def noise(rm, s, flux, fs):
    """flux: photoelectrons per ms and per subaperture of the sampling E.N (E.SUB: number of 40x40 subapertures)."""
    sh, rd = _noise_parts(rm, s)
    fl = flux * (E.N / 40) ** 2 * E.SUB * 1000.0 / fs * lin(s, np.array(ALIAS_S, float), _inpupil(rm)) / S.npix(E.N)
    return sh / fl + rd / fl ** 2


def og_at(rm, s, w2):
    """OG at the mode-weighted residual w2 (LL.mode_weighted): the lookup of eb_ekarus at 1, 1.5 and 2"; in between, ln OG quadratic in
    s^(5/3) at the same w2 / s^(5/3) (the calibrated levels cover the same range of it at every seeing)."""
    c = np.array([1.0, 1.5, 2.0])
    if s in c:
        return E.og_of(rm, s, w2)[0]
    u, v = s ** (5 / 3), c ** (5 / 3)
    w = [np.prod([(u - v[j]) / (v[i] - v[j]) for j in range(3) if j != i]) for i in range(3)]
    return np.exp(sum(a * np.log(E.og_of(rm, q, w2 * z / u)[0]) for a, q, z in zip(w, c, v)))


def og_perfect(rm, s):
    """OG of the aliasing calibration (perfect correction), as eb_ekarus.og_perfect"""
    return og_at(rm, s, 0.0)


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


def fixed_point(f, tol=1e-5, n=200):
    """per-mode residuals J = f(w2) with w2 = mode_weighted(J), iterated from below (f grows with w2: the noise increases as the
    OG drops). Returns (J, w2); inf: no solution (runaway or unstable)."""
    w2 = 0.0
    for _ in range(n):
        J = f(w2)
        new = LL.mode_weighted(J)
        if not np.isfinite(new) or new > 1e9:
            return np.inf, np.inf
        if abs(new - w2) < tol * new:
            return J, new
        w2 = new
    return np.nan, np.nan


def wiener(cell, s, flux, g=1.0, full=False):
    """total variance; full: (per-mode variances, mode-weighted residual)"""
    r = fixed_point(lambda w2: cell.loop(s, flux, og_at(cell.rm, s, w2), g).bound('siso')['J'])
    return r if full else float(np.sum(r[0]))


def frozen(cell, ctrl, s, flux, full=False):
    """fixed controller, true OG tracked."""
    r = fixed_point(lambda w2: cell.loop(s, flux, og_at(cell.rm, s, w2)).cost(ctrl))
    return r if full else float(np.sum(r[0]))


def above(rm, s, w2):
    """OG extrapolated beyond the largest calibrated residual"""
    return bool(w2 / s ** (5 / 3) > min(E.og_table(rm, c)[0][-1] / c ** (5 / 3) for c in ((s,) if s in (1.0, 1.5, 2.0) else (1.0, 1.5, 2.0))))


def mistuned(cell, ctrl, flux, og_nom, g, true, w_nom):
    """controller dividing by og_nom / g (true = False) or by og_nom with a true OG g OG(w2) (true = True).
    Returns (total variance, w2, stable at the nominal OG)."""
    s = NOM_S

    def J(w2):
        og = og_at(cell.rm, s, w2)
        return cell.loop(s, flux, og, g if true else 1.0).cost(ctrl, gain=(g * og / og_nom)[:, None])

    def W(w2):
        v = LL.mode_weighted(J(w2))
        return v if np.isfinite(v) else np.inf

    ok = bool(np.isfinite(cell.loop(s, flux, og_nom).cost(ctrl, gain=g).sum()))
    lo = None
    for hi in np.geomspace(0.5, 3e3, 100) * w_nom:
        if W(hi) < hi:
            break
        lo = hi
    else:
        return np.inf, np.inf, ok
    if lo is None:
        return np.nan, np.nan, ok
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if W(mid) < mid else (mid, hi)
    return float(J(hi).sum()), float(hi), ok


# ------------------------------------------------------------------------------------------------ nominal
def nominal(flux):
    """(RMOD, best frame rate of the Wiener bound at that rMod), from the cached designs of eb_ekarus."""
    ev = json.load(open(f'{E.OUT}/search_wiener_s{NOM_S}.json'))['evals']
    T = {(RMOD, fs): ev[E._key(RMOD, fs, flux)] for fs in E.FSS}
    p = min(T, key=lambda k: min(c['total'] for c in T[k].values()))
    assert min(T[p], key=lambda c: T[p][c]['total']) == CAM
    return p


def controller(flux, kind):
    """coefficients at the nominal condition (all modes, own OG fixed point)."""
    rm, fs = nominal(flux)
    f = f'{OUT}/nominal_{kind}_flux{flux:.3g}.npz'     # not the best_*.npz of eb_ekarus: those have |S| <= 20 dB
    if os.path.exists(f):
        d = np.load(f)
        assert (float(d['rmod']), float(d['fs'])) == (rm, fs), f'{f}: designed at another rMod / fs, move it away'
        return C.Controller(kind, d['b'], d['a'], np.arange(E.NMODES)), d['og'], float(d['terms'].sum())
    print(f'designing {kind} at rMod {rm:.0f}, {fs:.0f} Hz, {flux:g} e-', flush=True)
    d = E.exact(rm, NOM_S, fs, flux, kind, CAM)
    np.savez(f, rmod=rm, fs=fs, cam=CAM, **{k: v for k, v in d.items() if k != 'og_extrap'})
    return controller(flux, kind)


def conditions(flux, seeing=SEE, fx=FX, wind=WIND):
    """(parameter, value, seeing, flux, wind scale)"""
    return ([('seeing', v, v, flux, 1.0) for v in seeing] + [('flux', v, NOM_S, v * flux, 1.0) for v in fx]
            + [('wind', v, NOM_S, flux, v) for v in wind])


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
        d = out[key(par, v)] = {}
        for q in ('wiener',) + KINDS:
            J, w2 = wiener(c, s, x, full=True) if q == 'wiener' else frozen(c, ct[q][0], s, x, full=True)
            d[q], d[q + '_above'] = float(np.sum(J)), above(rm, s, w2)
    for g in OGE if WITH_OG else ():
        out[key('ogest', g)] = dict(wiener=out[key('seeing', NOM_S)]['wiener'])
    for g in OGT if WITH_OG else ():
        out[key('ogtrue', g)] = dict(wiener=wiener(cell, NOM_S, flux, g))
    for q in KINDS if WITH_OG else ():
        w_nom = frozen(cell, ct[q][0], NOM_S, flux, full=True)[1]
        og_nom = og_at(rm, NOM_S, w_nom)
        for par, gs in (('ogest', OGE), ('ogtrue', OGT)):
            for g in gs:
                r, w2, ok = mistuned(cell, ct[q][0], flux, og_nom, g, par == 'ogtrue', w_nom)
                out[key(par, g)].update({q: r, q + '_lin': ok, q + '_above': above(rm, NOM_S, w2)})
    out['nominal'] = dict(rmod=rm, fs=fs, fitting={f'{s:.4g}': E.fitting(s) for s in SEE})
    save(f'frozen_{flux:g}', out)
    print(f'frozen {flux:g} e-: {time.time() - t0:.0f} s', flush=True)


def reopt(cell, s, x, kind):
    """per-mode variances of the controller re-optimised in this cell (see run_reopt); inf = OG runaway."""
    M, (J, w2), c = np.log(np.arange(E.NMODES) + 1), wiener(cell, s, x, full=True), None
    r2 = float(np.sum(J))
    if not np.isfinite(r2):
        return np.inf
    top = float(cell.loop(s, x, np.ones(E.NMODES)).var_phi.sum())
    for it in range(12):
        if r2 > 0.5 * top:
            return np.inf
        old, og = r2, og_at(cell.rm, s, w2)
        c = cell.loop(s, x, og, modes=E.SUBM).optimize(kind, start=c)
        Jb = cell.loop(s, x, og).bound('siso')['J']
        J = Jb * np.exp(np.interp(M, M[E.SUBM], np.log(c.J / Jb[E.SUBM])))
        r2, w2 = float(J.sum()), LL.mode_weighted(J)
        if it and abs(r2 / old - 1) < 2e-3:
            return J
    return np.nan


def run_reopt(flux):
    """leaky / IIR2 re-optimised at the new condition (48 modes, interpolated ratio to Wiener, OG fixed point to 0.2 %)."""
    rm, fs = nominal(flux)
    out = load(f'reopt_{flux:g}')
    for par, v, s, x, k in conditions(flux, **RE):
        q = key(par, v)
        if q in out:
            continue
        t0, cell, r = time.time(), Cell(rm, fs, k), {}
        for kind in KINDS:
            r[kind] = float(np.sum(reopt(cell, s, x, kind)))
        out[q] = r
        save(f'reopt_{flux:g}', out)
        torch.cuda.empty_cache()
        print(f'reopt {flux:g} e- {q}: {np.sqrt(r["leaky"]):.2f} {np.sqrt(r["iir2"]):.2f} nm, {time.time() - t0:.0f} s', flush=True)


def check():
    """OG files (range, file = diag(R . IM_PC), monotonic) and this module against eb_ekarus."""
    bad = 0
    for rm in E.RMODS:
        R = fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_{E.N}x{E.N}_{E.NMODES}modes.fits', 1).astype(float)
        for s in (1.0, 1.5, 2.0):
            for c in E.GRID_LEVELS[E.N]:
                og = fits.getdata(E.og_file(rm, s, c)).astype(float)[:E.NMODES]
                P = fits.getdata(E.pcim_file(rm, s, c)).astype(float)[:, :E.NMODES]
                dev = np.abs(np.einsum('ij,ji->i', R, P) / og - 1).max()
                bad += bool(og.min() < 0.05 or og.max() > 1 or dev > 1e-3)
        y = np.linspace(0, 65, 14) ** 2                                      # calibrated range of w2 / s^(5/3)
        L = np.array([[np.log(og_at(rm, s, v * s ** (5 / 3))) for v in y] for s in SEE])      # seeing, residual, mode
        if L.max() > 0 or (np.diff(L.mean(2), axis=0) > 0).any() or (np.diff(L.mean(2), axis=1) > 0).any():
            bad += 1
            print(f'  rMod {rm:.0f}: unphysical interpolation')
        print(f'rMod {rm:.0f}: mean OG at 30 nm x s^(5/6), seeing {SEE[0]}..{SEE[-1]}":', np.exp(L[:, 6].mean(1)).round(3))
    print('OG problems:', bad)
    for x in (0.1, 100.0):
        rm, fs = nominal(x)
        c = Cell(rm, fs)
        for s in (1.0, 1.5, 2.0):
            ref = json.load(open(f'{E.OUT}/search_wiener_s{s}.json'))['evals'][E._key(rm, fs, x)][CAM]['total'] - E.fitting(s)
            print(f'{x:g} e- {s}" wiener: here {np.sqrt(wiener(c, s, x)):.3f}, eb_ekarus {np.sqrt(ref):.3f} nm')
        ct, og, r2 = controller(x, 'iir2')
        print(f'{x:g} e- iir2 nominal: here {np.sqrt(frozen(c, ct, NOM_S, x)):.3f}, eb_ekarus {np.sqrt(r2):.3f} nm')
        a = float(C.Loop(E.spectra(rm), fs, E.delay(fs), alias_var=E.alias_var(rm, NOM_S), alias_og=E.og_perfect(rm, NOM_S), r0=A.r0_from_seeing(NOM_S),
                         noise=E.noise0(rm, NOM_S, x, fs, CAM) / og ** 2, wind_scale=2.0).cost(ct).sum())
        b = float(Cell(rm, fs, 2.0).loop(NOM_S, x, og).cost(ct).sum())
        print(f'{x:g} e- iir2 wind x2 at fixed OG: Cell {np.sqrt(b):.4f}, C.Loop {np.sqrt(a):.4f} nm')


# ------------------------------------------------------------------------------------------------ figures
XL = dict(seeing='Seeing [arcsec]', flux='Flux / nominal', wind='Wind speed / nominal',
          ogest='True nominal OG / OG estimate', ogtrue='True OG / nominal OG')
TI = dict(seeing='Seeing', flux='Flux', wind='Wind speed', ogest='OG estimate error', ogtrue='True OG change')


def series(fr, par, q):
    k = [a for a in fr if a.startswith(par + '|')]
    k.sort(key=lambda a: float(a.split('|')[1]))
    return np.array([float(a.split('|')[1]) for a in k]), np.array([fr[a].get(q, np.nan) for a in k], float), k


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
    FR = {f: load(f'frozen_{f:g}') for f in FLUXES}
    RO = {f: load(f'reopt_{f:g}') for f in FLUXES}
    ticks = dict(seeing=(1, 1.2, 1.5, 2), flux=(0.1, 0.25, 0.5, 1, 2, 4, 10), wind=(0.5, 0.7, 1, 1.5, 2),
                 ogest=(0.5, 0.7, 1, 1.4, 2), ogtrue=(0.5, 0.7, 1, 1.4))
    num = FuncFormatter(lambda v, _: f'{v:g}')

    def figure(pars, ratio, name, fit=False):
        """fit: fitting error of that seeing added to every residual, Wiener included"""
        fig, ax = S.fig_mm(60 * len(pars), 190, len(FLUXES), len(pars), squeeze=False, sharex='col',
                           sharey=True if ratio else 'row')
        for i, f in enumerate(FLUXES):
            for j, p in enumerate(pars):
                a, fr = ax[i, j], FR[f]
                x, w, ks = series(fr, p, 'wiener')
                F = lambda z: np.array([E.fitting(q if p == 'seeing' else NOM_S) for q in z]) if fit else 0.0
                y = lambda v, ref=w, z=x: np.sqrt((v + F(z)) / (ref + F(z))) if ratio else np.sqrt(v + F(z))
                a.plot(x, y(w), color=S.CTRL['wiener'], lw=1.6, label='Wiener bound')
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
                        a.plot(xr, y(vr, wr, xr), '--', lw=0.9, color=S.CTRL[q], label=f'{S.NAME[q]}, re-optimised')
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
                                + (('total' if fit else 'residual') + ' / Wiener' if ratio else 'in-band residual [nm]'))
            if ratio:
                ax[i, 0].set_ylim(0.95, 1.6 if fit else 2)
            else:
                ax[i, 0].set_yscale('log')
                hi = max(np.sqrt(max(series(fr, p, q)[1][np.isfinite(series(fr, p, q)[1])].max() for q in KINDS))
                         for p in ('seeing', 'flux', 'wind') if p in pars) if 'seeing' in pars else None
                if hi:
                    ax[i, 0].set_ylim(0.9 * min(np.sqrt(fr[k]['wiener']) for p in pars if p != 'ogest'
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
    figure(main, True, 'sensitivity_ratio_total', fit=True)
    figure(main, False, 'sensitivity_nm')
    if WITH_OG:
        figure(('ogest', 'ogtrue'), True, 'sensitivity_og')
    with open(f'{OUT}/sensitivity.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow('flux_e parameter value wiener_nm leaky_nm iir2_nm leaky_reopt_nm '
                   'iir2_reopt_nm leaky_over_wiener iir2_over_wiener leaky_reopt_over_wiener iir2_reopt_over_wiener leaky_loss_pct iir2_loss_pct leaky_linear_stable iir2_linear_stable fitting_nm '
                   'leaky_loss_total_pct iir2_loss_total_pct'.split())
        for f in FLUXES:
            for p in (*main, 'ogtrue'):
                for x, k in zip(*series(FR[f], p, 'wiener')[::2]):
                    d, r = FR[f][k], RO[f].get(k, {})
                    F = E.fitting(x if p == 'seeing' else NOM_S)
                    best = {q: FR[f][key('ogest', 1.0)][q] if p == 'ogest' else r.get(q, np.nan) for q in KINDS}      # see the comment below
                    w.writerow([f, p, x, *(f'{np.sqrt(v):.3f}' for v in (d['wiener'], d['leaky'], d['iir2'], r.get('leaky', np.nan), r.get('iir2', np.nan))),
                                *(f'{np.sqrt(u[q] / d["wiener"]) if q in u else np.nan:.4f}' for u in (d, r) for q in KINDS),
                                # frozen / re-optimised; a wrong OG estimate: re-optimised = the nominal controller
                                *(f'{100 * (np.sqrt(d[q] / best[q]) - 1):.2f}' for q in KINDS),
                                d.get('leaky_lin', ''), d.get('iir2_lin', ''),
                                f'{np.sqrt(F):.2f}', *(f'{100 * (np.sqrt((d[q] + F) / (best[q] + F)) - 1):.2f}' for q in KINDS)])
    print('saved', OUT)


if __name__ == '__main__':
    init()
    stage, fl = sys.argv[1], [float(x) for x in sys.argv[2:]] or FLUXES
    if stage in ('frozen', 'reopt'):
        for f_ in fl:
            dict(frozen=run_frozen, reopt=run_reopt)[stage](f_)
    else:
        dict(check=check, plot=plot)[stage]()
