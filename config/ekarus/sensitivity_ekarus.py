"""
Sensitivity of the leaky / IIR2 coefficients optimised at a nominal condition to seeing, flux, wind speed and OG errors,
against the Wiener bound of the NEW condition (ekarus, inputs and model of eb_ekarus.py).

usage (from config/ekarus, specula env; AO_DEVICE=cuda:N picks the GPU):
  python sensitivity_ekarus.py check                      # OG files + validation against eb_ekarus (run it first)
  python sensitivity_ekarus.py frozen [FLUX ...]          # frozen controllers + Wiener at the nominal rMod / fs
  python sensitivity_ekarus.py grid                       # Wiener with rMod / fs re-optimised (full grid, all fluxes)
  python sensitivity_ekarus.py reopt [FLUX ...]           # leaky / IIR2 re-optimised, nominal rMod / fs
  python sensitivity_ekarus.py plot
  python sensitivity_ekarus.py coeffs [FLUX ...]          # optimal leaky gain / leak per mode vs seeing and wind
  python sensitivity_ekarus.py smooth [FLUX ...]          # smooth laws of those coefficients, fitted on the residual
  python sensitivity_ekarus.py laws [FLUX ...]            # 1-2 parameter curves for gain and leak, tuned on the residual
  python sensitivity_ekarus.py cuts [FLUX ...]            # the same with own coefficients up to one cut-off mode (30 ... 100)
  python sensitivity_ekarus.py plotcoeffs
Results: results/ekarus/eb_ekarus/40x40_350modes/sensitivity/ (json per stage and flux, figures, csv).

STATUS 2026-12-20: 1000 e- dropped from FLUXES, figures and csv on disk not redrawn yet (they still include it). To do:
pass fmax=FMAX / f to series() for 'flux' in plot() (points brighter than m = 0), then rerun plot and plotcoeffs.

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
import json
import time
from functools import lru_cache
import numpy as np
import torch
from astropy.io import fits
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
    x = np.array(E.og_table(rm, 1.5)[0]) * (s / 1.5) ** (5 / 3)
    L = [np.log(E.og_table(rm, c)[1]) for c in (1.0, 1.5, 2.0)]
    u, v = s ** (5 / 3), np.array([1.0, 1.5 ** (5 / 3), 2.0 ** (5 / 3)])
    w = [np.prod([(u - v[j]) / (v[i] - v[j]) for j in range(3) if j != i]) for i in range(3)]
    return x, sum(a * b for a, b in zip(w, L))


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
        """og: OG(residual) (refers the aliasing calibration to phase); g og: true OG (noise)."""
        kr = (A.r0_from_seeing(s) / self.r0) ** (-5 / 3)
        t = lambda x: bk.t(x, bk.F64, bk.DEV64)[:, None]
        new = copy.copy(self.L)
        m = slice(None) if modes is None else bk.t(np.asarray(modes), dev=bk.DEV64)
        new.Sp = (kr * self.L.Sp[m] + t(alias_var(self.rm, s) / og ** 2)[m] * self.Aa[m]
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
        if abs(new / r2 - 1) < tol:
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
    out, cells, t0 = {}, {}, time.time()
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


CS, CW = (1.0, 1.25, 1.5, 1.75, 2.0), (0.5, 0.5 ** 0.5, 1.0, 2 ** 0.5, 2.0)


def run_coeffs(flux):
    """optimal leaky integrator, every mode, at the nominal rMod / fs: u[t] = leak u[t-1] + gain (measurement / OG)."""
    C.RHO_LEAK = 1 - 1e-9                              # leak capped at 1 (0.9995 in eb_ekarus and the other stages)
    rm, fs = nominal(flux)
    M = np.log(np.arange(E.NMODES) + 1)
    f = f'{OUT}/coeffs_leaky_{flux:g}.npz'
    out = dict(np.load(f)) if os.path.exists(f) else {}
    for par, v in [('seeing', x) for x in CS] + [('wind', x) for x in CW]:
        q = key(par, v)
        if q + '|gain' in out:
            continue
        t0 = time.time()
        s, cell = (v, Cell(rm, fs)) if par == 'seeing' else (NOM_S, Cell(rm, fs, v))
        r2 = wiener(cell, s, flux)
        for _ in range(12):
            old, og = r2, og_of(rm, s, r2)
            c = cell.loop(s, flux, og, modes=E.SUBM).optimize('leaky')
            Jb = cell.loop(s, flux, og).bound('siso')['J']
            r2 = float((Jb * np.exp(np.interp(M, M[E.SUBM], np.log(c.J / Jb[E.SUBM])))).sum())
            if abs(r2 / old - 1) < 3e-3:
                break
        og = og_of(rm, s, r2)
        cs = [cell.loop(s, flux, og, modes=np.arange(i, min(i + 50, E.NMODES))).optimize('leaky') for i in range(0, E.NMODES, 50)]
        out.update({q + '|gain': np.concatenate([c.b[:, 0] for c in cs]), q + '|leak': -np.concatenate([c.a[:, 1] for c in cs]),
                    q + '|J': np.concatenate([c.J for c in cs]), q + '|og': og})
        np.savez(f, **out)
        torch.cuda.empty_cache()
        print(f'coeffs {flux:g} e- {q}: {np.sqrt(out[q + "|J"].sum()):.2f} nm, {time.time() - t0:.0f} s', flush=True)


def smooth_law(p):
    """(gain, 1 - leak) per mode: ln gain quadratic and ln(1 - leak) linear in ln(mode)."""
    x = np.log(np.arange(E.NMODES) + 1) - 4
    return np.exp(np.polyval(p[:3], x)), np.minimum(np.exp(np.polyval(p[3:], x)), 0.97)


def run_smooth(flux):
    """5-parameter law minimising the total residual."""
    from scipy.optimize import minimize
    rm, fs = nominal(flux)
    d, out = dict(np.load(f'{OUT}/coeffs_leaky_{flux:g}.npz')), load(f'coeffs_smooth_{flux:g}')
    for par, v in [('seeing', x) for x in CS] + [('wind', x) for x in CW]:
        q = key(par, v)
        if q in out or q + '|gain' not in d:
            continue
        t0 = time.time()
        s, k = (v, 1.0) if par == 'seeing' else (NOM_S, v)
        L = Cell(rm, fs, k).loop(s, flux, d[q + '|og'])
        J0 = d[q + '|J']

        def cost(p):
            g, l1 = smooth_law(p)
            b = bk.t(g[:, None], bk.F64, bk.DEV64)
            a = bk.t(np.stack([np.ones(E.NMODES), l1 - 1], 1), bk.F64, bk.DEV64)
            ct = L._poly(b) / L._poly(a)
            S_ = 1 / (1 + ct * L.Pd)
            over = torch.relu(20 * torch.log10(S_.abs().amax(-1)) - 20.05)
            J = L.cost_F(ct * S_)
            return (J, over.sum()) if bool(L._cl_stable(b, a).all()) else (None, None)

        def f(p):
            J, over = cost(p)
            return 1e6 if J is None else float(J.sum()) / J0.sum() + 0.1 * float(over)

        x = np.log(np.arange(E.NMODES) + 1) - 4
        p = np.r_[np.polyfit(x, np.log(d[q + '|gain']), 2), np.polyfit(x, np.log(1 - d[q + '|leak']), 1)]
        while f(p) > 100:                              # unstable start: lower every gain
            p[2] -= 0.05
        for step in (0.1, 0.03):                       # restarted simplex
            sx = np.vstack([p, p + step * np.diag([0.5, 1, 1, 1, 2])])
            p = minimize(f, p, method='Nelder-Mead', options=dict(initial_simplex=sx, maxiter=300, xatol=1e-4, fatol=1e-6)).x
        J = bk.n(cost(p)[0])
        out[q] = dict(p=list(p), nm=float(np.sqrt(J.sum())), opt_nm=float(np.sqrt(J0.sum())), worst=float((J / J0).max()))
        save(f'coeffs_smooth_{flux:g}', out)
        print(f'smooth {flux:g} e- {q}: {out[q]["nm"]:.2f} nm, optimum {out[q]["opt_nm"]:.2f}, worst mode x{out[q]["worst"]:.2f}, '
              f'{time.time() - t0:.0f} s', flush=True)


G_TAB, L_TAB = np.geomspace(0.02, 1.6, 160), np.geomspace(1e-5, 0.999, 160)      # gain, 1 - leak
JG, JL = 45, 100                                       # last mode with its own gain / its own leak


def cost_table(L):
    """exact J (gain, 1 - leak, mode) of the leaky integrator; inf if unstable."""
    g = bk.t(G_TAB, bk.F64, bk.DEV64)
    A_, B_ = (L.wts * L.Gam * L.Sp).T, (L.wts * L.Xi).T
    T = np.empty((len(G_TAB), len(L_TAB), E.NMODES))
    for i, l1 in enumerate(L_TAB):
        a = bk.t(np.tile([1, l1 - 1], (len(g), 1)), bk.F64, bk.DEV64)
        ct = g[:, None] / (1 + (l1 - 1) * L.z1)
        S_ = 1 / (1 + ct * L.Pd)
        F = ct * S_
        J = L.var_phi + (F.abs() ** 2) @ A_ - 2 * (F @ B_).real
        ok = L._cl_stable(g[:, None], a)
        T[:, i] = bk.n(torch.where(ok[:, None], J, torch.full_like(J, np.inf)))
    return T


def table_at(T, g, l1, modes):
    """bilinear interpolation in (ln gain, ln(1 - leak)); inf cells count as 1e3 x the mode's best (a wall for the fits)."""
    m = np.asarray(modes)
    u = np.clip(np.log(g / G_TAB[0]) / np.log(G_TAB[1] / G_TAB[0]), 0, len(G_TAB) - 1.001)
    v = np.clip(np.log(l1 / L_TAB[0]) / np.log(L_TAB[1] / L_TAB[0]), 0, len(L_TAB) - 1.001)
    i, k = u.astype(int), v.astype(int)
    a, b = u - i, v - k
    w = lambda x: np.where(np.isfinite(x), x, 1e3)
    return ((1 - a) * ((1 - b) * w(T[i, k, m]) + b * w(T[i, k + 1, m])) + a * ((1 - b) * w(T[i + 1, k, m]) + b * w(T[i + 1, k + 1, m])))


def radial_n():
    from specula.mmlib.utils import radial_order
    return np.asarray(radial_order(np.arange(E.NMODES)), float)


# curves y(mode) with 1 or 2 parameters: p[0] = ln(value at the reference mode), p[1] = slope
LAWS = dict(one=(1, lambda p, x, n, fixed: p[0] + fixed * x),          # gain: constant; 1 - leak: proportional to the mode number
            pow=(2, lambda p, x, n, fixed: p[0] + p[1] * x),           # power law of the mode number
            exp=(2, lambda p, x, n, fixed: p[0] + p[1] * n),           # exponential of the radial order
            sqrt=(2, lambda p, x, n, fixed: p[0] + p[1] * np.exp(x / 2)),                # exponential of sqrt(mode)
            lin=(2, lambda p, x, n, fixed: p[0] + p[1] * np.exp(x)),                     # exponential of the mode number
            hyp=(2, lambda p, x, n, fixed: p[0] - np.log1p(np.exp(p[1] + x))),           # 1 / (1 + m / m0)
            sat=(2, lambda p, x, n, fixed: -np.log1p(np.exp(-(p[0] + p[1] * x)))))       # u / (1 + u), u = (m / m0)^p: < 1


CUTS = (30, 40, 50, 75, 100)
LAW = 'all|lin|sat'           # chosen, every mode: gain = g0 exp(-b m / 100), leak = 1 / (1 + (m / m1)^p)


def run_cuts(flux):
    """run_laws with the same cut-off mode for gains and leaks, and the best curve families."""
    run_laws(flux, {f'cut{c}': (c, c) for c in CUTS}, (('exp', 'one'), ('exp', 'pow'), ('pow', 'one'), ('pow', 'pow')), 'cuts')


def run_nocut(flux):
    """one smooth formula for every mode (no cut-off), 2 parameters per curve and per condition."""
    run_laws(flux, dict(all=(0, 0)), [(a, b) for a in ('exp', 'sqrt', 'lin', 'hyp') for b in ('pow', 'sat')], 'nocut')


def run_laws(flux, lead=None, fam=None, name='laws'):
    """Leaky integrator from 1- or 2-parameter curves for the gain and for 1 - leak, the parameters minimising the total
    residual (not a fit of the per-mode coefficients). Scopes: 'all' = curves for every mode; 'hybrid' = own gain for modes
    <= JG, own leak for modes <= JL (for modes JG+1..JL: the best leak with the gain of the curve), curves above."""
    from scipy.optimize import minimize
    rm, fs = nominal(flux)
    d, out, arr = dict(np.load(f'{OUT}/coeffs_leaky_{flux:g}.npz')), {}, {}
    allm = np.arange(E.NMODES)
    x, nr = np.log((allm + 1.0) / JL), (radial_n() - radial_n()[JL - 1]) / 10
    lead = lead or dict(all=(0, 0), hybrid=(JG, JL))
    fam = fam or [(a, b) for a in ('one', 'pow', 'exp') for b in ('one', 'pow', 'exp')]
    for par, v in [('seeing', q) for q in CS] + [('wind', q) for q in CW]:
        q, t0 = key(par, v), time.time()
        s, k = (v, 1.0) if par == 'seeing' else (NOM_S, v)
        L = Cell(rm, fs, k).loop(s, flux, d[q + '|og'])
        J0 = d[q + '|J']
        Tn = cost_table(L) / J0
        g0, l0 = d[q + '|gain'], 1 - d[q + '|leak']
        Lbest = np.where(np.isfinite(Tn), Tn, 1e3).min(1)              # best leak for each tabulated gain (gain, mode)
        r = dict(opt=float(np.sqrt(J0.sum())))
        for scope, (jg, jl) in lead.items():
            mid, hi, own = allm[jg:jl], allm[jl:], float(J0[:jg].sum())
            for kg, kl in fam:
                (ng, fg), (nl, fl) = LAWS[kg], LAWS[kl]
                curve = lambda p: (np.exp(fg(p[:ng], x, nr, 0.0)), np.minimum(np.exp(fl(p[ng:], x, nr, 1.0)), 0.97))

                def score(p):
                    g, l1 = curve(p)
                    u = np.clip(np.log(g[mid] / G_TAB[0]) / np.log(G_TAB[1] / G_TAB[0]), 0, len(G_TAB) - 1.001)
                    i = u.astype(int)
                    cm = (1 - u + i) * Lbest[i, mid] + (u - i) * Lbest[i + 1, mid]
                    return (own + float((cm * J0[mid]).sum() + (table_at(Tn, g[hi], l1[hi], hi) * J0[hi]).sum())) / J0.sum()

                best = None
                for ga in (0.7, 0.4):
                    for sg in ((0.0, -0.4) if ng == 2 else (0.0,)):
                        for la in (0.05, 0.2, 0.7):
                            p0 = np.r_[np.log(ga), [sg] * (ng - 1), np.log(la), [1.0] * (nl - 1)]
                            o = minimize(score, p0, method='Nelder-Mead', options=dict(maxiter=600, xatol=1e-4, fatol=1e-7))
                            best = o if best is None or o.fun < best.fun else best
                g, l1 = curve(best.x)
                g[:jg], l1[:jg] = g0[:jg], l0[:jg]
                for m in mid:
                    l1[m] = L_TAB[np.argmin(table_at(Tn, np.full(len(L_TAB), g[m]), L_TAB, np.full(len(L_TAB), m)))]
                J = L.cost(C.Controller('leaky', g[:, None], np.stack([np.ones(E.NMODES), l1 - 1], 1), allm))
                nm = f'{scope}|{kg}|{kl}'
                r[nm] = dict(nm=float(np.sqrt(J.sum())), worst=float(np.max(J / J0)), p=list(best.x))
                arr[f'{q}|{nm}|gain'], arr[f'{q}|{nm}|leak'] = g, 1 - l1
        out[q] = r
        save(f'coeffs_{name}_{flux:g}', out)
        np.savez(f'{OUT}/coeffs_{name}_{flux:g}.npz', **arr)
        print(f'{name} {flux:g} e- {q}: opt {r["opt"]:.2f} | ' + ' '.join(f'{n} {100 * (z["nm"] / r["opt"] - 1):.1f}%' for n, z in r.items() if n != 'opt')
              + f' ({time.time() - t0:.0f} s)', flush=True)


def run_shared(cuts=(30, 40, 50)):
    """One law for all 40 conditions: own gain and leak up to the cut-off mode c; above it gain(m) = g_c f(m), 1 - leak(m) = l_c h(m)
    with the same slopes for every flux, seeing and wind. 'level': g_c and l_c tuned per condition; 'anchor': g_c and l_c read
    from the last own modes (geometric mean over c-9..c, brought to c with the law), nothing to tune per condition."""
    from scipy.optimize import minimize
    allm, nr, cases = np.arange(E.NMODES), radial_n(), []
    for flux in FLUXES:
        rm, fs = nominal(flux)
        d = dict(np.load(f'{OUT}/coeffs_leaky_{flux:g}.npz'))
        for par, v in [('seeing', q) for q in CS] + [('wind', q) for q in CW]:
            q = key(par, v)
            s, k = (v, 1.0) if par == 'seeing' else (NOM_S, v)
            L = Cell(rm, fs, k).loop(s, flux, d[q + '|og'])
            cases.append(dict(n=f'{flux:g}|{q}', T=(cost_table(L) / d[q + '|J']).astype(np.float32), J0=d[q + '|J'],
                              g=d[q + '|gain'], l1=np.clip(1 - d[q + '|leak'], L_TAB[0], 0.97)))
        print(f'shared: tables {flux:g} e- done', flush=True)
    out, arr = load('coeffs_shared'), {}
    for c in cuts:
        hi, w = allm[c:], allm[c - 10:c]
        gx = dict(exp=lambda m: (nr[m] - nr[c - 1]) / 10, pow=lambda m: np.log((m + 1.0) / c))
        lx = lambda m: np.log((m + 1.0) / c)
        for kg in ('exp', 'pow'):
            def law(z, sl, lev, m=hi):
                return np.exp(np.minimum(lev[0] + sl[0] * gx[kg](m), 0.4)), np.exp(np.clip(lev[1] + sl[1] * lx(m), np.log(L_TAB[0]), np.log(0.97)))

            def anchor(z, sl):
                return [float(np.mean(np.log(z['g'][w]) - sl[0] * gx[kg](w))), float(np.mean(np.log(z['l1'][w]) - sl[1] * lx(w)))]

            def excess(z, sl, lev):
                g, l1 = law(z, sl, lev)
                return float((table_at(z['T'], g, l1, hi) * z['J0'][hi]).sum() + z['J0'][:c].sum()) / z['J0'].sum() - 1

            def level(z, sl):
                a = [z.get('lev'), anchor(z, sl)]
                o = [minimize(lambda p: excess(z, sl, p), p0, method='Nelder-Mead', options=dict(maxiter=200, xatol=1e-3, fatol=1e-6)) for p0 in a if p0 is not None]
                o = min(o, key=lambda r: r.fun)
                z['lev'] = list(o.x)
                return z['lev']

            for how, lv in (('anchor', anchor), ('level', level)):
                for kl in ('pow', 'one'):
                    for z in cases:
                        z.pop('lev', None)
                    full = (lambda p: p) if kl == 'pow' else (lambda p: [p[0], 1.0])
                    f = lambda p: float(np.mean([excess(z, full(p), lv(z, full(p))) for z in cases]))
                    o = min((minimize(f, p0[:2 if kl == 'pow' else 1], method='Nelder-Mead', options=dict(maxiter=60, xatol=3e-3, fatol=1e-6))
                             for p0 in (([-0.4, 1.0], [-0.1, 2.0]) if how == 'anchor' else ([-0.3, 1.5],))), key=lambda r: r.fun)
                    sl, nm = full(list(o.x)), f'cut{c}|{kg}|{kl}|{how}'
                    ex = {}
                    for z in cases:
                        lev = lv(z, sl)
                        g, l1 = law(z, sl, lev)
                        ex[z['n']] = dict(e=100 * (np.sqrt(1 + excess(z, sl, lev)) - 1), lev=list(lev))
                        arr[f'{nm}|{z["n"]}|gain'], arr[f'{nm}|{z["n"]}|leak'] = np.r_[z['g'][:c], g], 1 - np.r_[z['l1'][:c], l1]
                    e = np.array([q['e'] for q in ex.values()])
                    out[nm] = dict(slopes=list(map(float, sl)), mean=float(e.mean()), worst=float(e.max()), cases=ex)
                    print(f'shared {nm}: slopes {sl[0]:.3f} {sl[1]:.3f}, extra residual mean {e.mean():.2f}% worst {e.max():.2f}% ({list(ex)[int(e.argmax())]})', flush=True)
                    save('coeffs_shared', out)
                    np.savez(f'{OUT}/coeffs_shared.npz', **arr)


def plot_coeffs():
    import csv
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    j = np.arange(E.NMODES) + 1
    for flux in FLUXES:
        if not os.path.exists(f'{OUT}/coeffs_leaky_{flux:g}.npz'):
            continue
        d, (rm, fs) = dict(np.load(f'{OUT}/coeffs_leaky_{flux:g}.npz')), nominal(flux)     # conditions still missing: skipped
        f = f'{OUT}/coeffs_nocut_{flux:g}.npz'
        sm = dict(np.load(f)) if os.path.exists(f) else {}
        law = lambda k: (sm[f'{k}|{LAW}|gain'], 1 - sm[f'{k}|{LAW}|leak'])
        fig, ax = S.fig_mm(170, 120, 2, 2, sharex=True, sharey='row')
        for c, (par, vs, t) in enumerate((('seeing', CS, 'Seeing (nominal wind)'), ('wind', CW, 'Wind speed (1.5″ seeing)'))):
            for v, col in zip(vs, plt.cm.viridis(np.linspace(0, 0.9, 5))):
                if key(par, v) + '|gain' not in d:
                    continue
                kw = dict(color=col, lw=1.2, label=f'{v:g}″' if par == 'seeing' else f'×{v:.2g}')
                ax[0, c].plot(j, 1 - d[key(par, v) + '|leak'], **kw)
                ax[1, c].plot(j, d[key(par, v) + '|gain'], **kw)
                if sm:
                    g, l1 = law(key(par, v))
                    ax[0, c].plot(j, l1, '--', color=col, lw=1.1)
                    ax[1, c].plot(j, g, '--', color=col, lw=1.1)
            ax[0, c].set_title(t)
            ax[0, c].set(yscale='log', ylim=(1e-4, 1))
            ax[0, c].legend(loc='lower right', ncol=2)
            ax[1, c].set(xscale='log', xlabel='KL mode', xlim=(1, E.NMODES), ylim=(0, 1))
            ax[1, c].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax[0, 0].set_ylabel('1 − leak')
        if sm:
            h = [ax[1, 0].plot([], [], ls, color=S.GREY)[0] for ls in ('-', '--')]
            ax[1, 0].legend(h, ['optimal, per mode', 'law, 2 parameters per curve'], loc='lower left')
        ax[1, 0].set_ylabel('Gain (OG-compensated)')
        fig.suptitle(f'Leaky integrator, {flux:g} e$^-$/ms/subap, rMod {rm:.0f}, {fs:.0f} Hz', fontsize=10)
        fig.savefig(f'{OUT}/coeffs_leaky_{flux:g}.png')
        fig.savefig(f'{OUT}/coeffs_leaky_{flux:g}.pdf')
        plt.close(fig)
        with open(f'{OUT}/coeffs_leaky_{flux:g}.csv', 'w') as fh:
            w = csv.writer(fh)
            ks = [key('seeing', v) for v in CS] + [key('wind', v) for v in CW]
            ks = [k for k in ks if k + '|gain' in d]
            w.writerow(['mode'] + [f'{n} {k.replace("|", " ")}' for k in ks for n in ('leak', 'gain', 'og')]
                       + [f'{n} {k.replace("|", " ")}' for k in ks if sm for n in ('law leak', 'law gain')])
            lw = [z for k in ks if sm for g, l1 in [law(k)] for z in (1 - l1, g)]
            w.writerows([m, *(f'{d[k + "|" + n][m - 1]:.6f}' for k in ks for n in ('leak', 'gain', 'og')),
                         *(f'{z[m - 1]:.6f}' for z in lw)] for m in j)
    plot_laws()
    print('saved', OUT)


def plot_laws():
    """extra in-band residual of the law over the per-mode optimum for all conditions, and the table of its parameters."""
    import csv
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
    fig, ax = S.fig_mm(170, 75, 1, 2, sharey=True)
    rows = []
    for a, par, vs in zip(ax, ('seeing', 'wind'), (CS, CW)):
        for flux, col in zip(FLUXES, plt.cm.viridis(np.linspace(0, 0.9, 4))):
            d = load(f'coeffs_nocut_{flux:g}')
            e = [100 * (d[key(par, v)][LAW]['nm'] / d[key(par, v)]['opt'] - 1) for v in vs]
            a.plot(vs, e, '-o', ms=3, color=col, label=f'{flux:g} e$^-$/ms/subap')
            for v, x in zip(vs, e):
                p = d[key(par, v)][LAW]['p']
                rows.append([f'{flux:g}', par, f'{v:.4g}', f'{np.exp(p[0]):.4f}', f'{-p[1]:.4f}', f'{JL * np.exp(-p[2] / p[3]):.2f}', f'{p[3]:.4f}',
                             f'{d[key(par, v)]["opt"]:.3f}', f'{d[key(par, v)][LAW]["nm"]:.3f}', f'{x:.2f}'])
    ax[0].set(xlabel='Seeing [arcsec]', ylabel='Extra residual vs\nper-mode optimum [%]', ylim=(0, None))
    ax[1].set(xlabel='Wind speed / nominal', xscale='log')
    ax[1].xaxis.set_major_locator(FixedLocator((0.5, 0.7, 1, 1.4, 2)))
    ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax[1].xaxis.set_minor_formatter(NullFormatter())
    ax[1].legend(loc='upper left')
    fig.savefig(f'{OUT}/coeffs_laws.png')
    fig.savefig(f'{OUT}/coeffs_laws.pdf')
    plt.close(fig)
    with open(f'{OUT}/coeffs_laws.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['flux [e-/ms/subap]', 'parameter', 'value', 'g0', 'b', 'm1', 'p', 'per-mode residual [nm]', 'law residual [nm]', 'extra [%]'])
        w.writerows(rows)


def check():
    """OG files (range, file = diag(R . IM_PC), monotonic) and this module against eb_ekarus."""
    bad = 0
    for rm in E.RMODS:
        R = fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_40x40_350modes.fits', 1).astype(float)
        for s in (1.0, 1.5, 2.0):
            for c in S.LEVELS:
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
    import csv
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
    grid, rows = load('grid'), []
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
    if stage in ('frozen', 'reopt', 'coeffs', 'smooth', 'laws', 'cuts', 'nocut'):
        for f_ in fl:
            dict(frozen=run_frozen, reopt=run_reopt, coeffs=run_coeffs, smooth=run_smooth, laws=run_laws, cuts=run_cuts, nocut=run_nocut)[stage](f_)
    else:
        dict(check=check, shared=run_shared, grid=run_grid, plot=plot, plotcoeffs=plot_coeffs)[stage]()
