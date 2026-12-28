"""
Sensitivity of the nominal leaky / IIR2 controllers to errors of the spectra (companion of sensitivity_ekarus.py: same nominal
designs, OG tracked, frozen controllers vs re-optimised ones vs the Wiener bound of the true spectra), rMod 3, all its fluxes.

usage (config/ekarus/controllers, specula env, AO_DEVICE=cuda:N):
  python model_errors_ekarus.py library           # single-layer spectra, 10 m/s, for all the wind directions needed
  python model_errors_ekarus.py run [CASE ...]    # all the values and fluxes of the cases (resumable, one file per case)
  python model_errors_ekarus.py plot              # figures and model_errors.csv
  python model_errors_ekarus.py transfer [MODE ...]  # spectra, |RTF|^2 and |NTF|^2 of one KL mode (from 1): nominal and extreme values of every case, SFLUX
Cases, all at the nominal seeing (1.5") except the dome. Frozen flow: S(nu) = sum over layers and velocities of w S1(nu V1 / V;
direction) V1 / V, mixture of the library spectra S1 (pp and aa). The first three keep the effective wind speed
V_eff = (sum w V^(5/3))^(3/5) (all the speeds rescaled by one factor):
- spread:  log-normal speed spread of every layer, sigma(ln V);
- boiling: every layer = Gaussian cloud of velocity vectors, sigma_V / V per axis (speed and direction);
- jet:     Cn2 of the 16-34 m/s layers x the value, profile renormalised;
- dome:    extra layer, 0.5 m/s, L0 = 0.57 m, that fraction of the Cn2 ON TOP of the 1.5" (aliasing, noise and OG at the
           equivalent seeing 1.5 (1 + w)^(3/5));
- outer:   outer scale of all the layers [m], same r0 (nominal 25 m);
- scint:   Fresnel filtering cos^2(pi lambda h f^2) of the phase and aliasing spectra, layer heights x the value (nominal: none).
           Spectrum only (user, 2026-12-26): no amplitude-induced error, OG, flux and noise unchanged;
- alias:   aliasing spectrum alone stretched in frequency by the value (cutoff ratio to the turbulence), same power;
- slope_pp, slope_aa, slope_both: roll-off nu^-p of turbulence, aliasing, both, same variance per mode (user, 2026-12-26).
           Turbulence (nominal ~ nu^(-17/3)): spectrum x (nu / nu_c)^(17/3 - p) above the cutoff nu_c of each mode (95 % of int nu S).
           Aliasing: NOT nu^(-17/3) in the simulated spectra (flat to 40-50 Hz, then nu^-2 ... nu^-3.6, steeper only above ~400 Hz):
           replaced by nu^-p above its knee (half of the variance), so that -17/3 is a case too (2026-12-28; before, the tail started
           at 430-540 Hz and nothing changed).
Residuals are compared with the Wiener bound of the SAME condition: frozen / Wiener = total distance, frozen / re-optimised = cost of
the error, re-optimised / Wiener = limit of the controller type (summary.png, summary.csv: extreme values of every case).
Figures *_total: fitting error included in every residual (Wiener too); the others are in band.
"""
import csv
import json
import os
import sys
import time
from contextlib import contextmanager
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # modules of config/ekarus
import numpy as np
import torch
import ekarus_setup as EK                    # first: puts config/saeb_core on the path, ekarus defaults
import _backend as bk
import ao_spectra as A
import ao_control as C
import saeb_figures as S
import eb_ekarus as E
import sensitivity_ekarus as Q

OUT = f'{Q.OUT}/model_errors'
V1, SEE, DTH = 10.0, Q.NOM_S, 2.5
VDOME, LDOME = 0.5, 0.57
P0, P = 17 / 3, (11 / 3, 8 / 3)
CASES = dict(spread=(0.15, 0.3, 0.5), boiling=(0.1, 0.2, 0.35, 0.5), jet=(0.0, 0.5, 2.0, 3.0), dome=(0.1, 0.3, 0.6),
             outer=(10.0, 15.0, 50.0, 100.0), scint=(1.0, 2.0, 3.0), alias=(0.5, 0.7, 0.85, 1.2, 1.4, 2.0),
             slope_pp=P, slope_aa=(P0, *P), slope_both=P)
NOMINAL = dict(jet=1.0, outer=25.0, alias=1.0, slope_pp=P0)      # value of the nominal model (0: the others)
SFLUX, SMODES = 100.0, (10,)                                              # flux and KL modes of the transfer figures
LOW = 10                                                                   # low modes of the csv


def nominal_atm():
    a = A.atmosphere(EK.YML, SEE)
    return np.array(a['frac']), np.array(a['v']), np.array(a['theta'])


# ------------------------------------------------------------------------------------------------ spectra
@contextmanager
def shared_maps(fft_bytes):
    """the pyramid maps do not depend on the atmosphere: computed once in the block"""
    maps, size, memo = A.wfs_maps, A.FFT_BYTES, {}
    A.wfs_maps = lambda *a: memo.get(a[-1]) or memo.setdefault(a[-1], maps(*a))          # a[-1]: scint
    A.FFT_BYTES = fft_bytes
    try:
        yield
    finally:
        A.wfs_maps, A.FFT_BYTES = maps, size


def directions():
    """nominal directions (exact) and a grid for boiling; auto-spectra are the same at theta and theta + 180 deg."""
    return np.concatenate([np.unique(np.round(nominal_atm()[2] % 180, 6)), np.arange(0, 180, DTH)])


def build_library():
    sp, th = E.spectra(Q.RMOD), directions()
    one = dict(frac=[1.0], v=[V1], h=[0.0], beta=[11 / 3], n_block=0, verbose=False)
    pp, aa = [], []
    with shared_maps(8e8):
        for i, t in enumerate(th):
            s = sp.regenerate(theta=[float(t)], L0l=[25.0], **one)
            pp.append(s.S['pp']), aa.append(s.S['aa'])
            if i % 10 == 0:
                print(f'direction {i + 1}/{len(th)}', flush=True)
        d = sp.regenerate(theta=[0.0], L0l=[LDOME], **one)
    np.savez(f'{OUT}/library_rmod{Q.RMOD:.0f}.npz', nu=s.nu, pp=np.array(pp), aa=np.array(aa), nud=d.nu, ppd=d.S['pp'], aad=d.S['aa'])


class Library:
    def __init__(self):
        d = np.load(f'{OUT}/library_rmod{Q.RMOD:.0f}.npz')
        t = lambda x: torch.as_tensor(x.astype(x.dtype.newbyteorder('=')))      # host memory
        self.S, self.dnu = (t(d['pp']), t(d['aa'])), float(d['nu'][1])
        self.D, self.dnud = (t(d['ppd']), t(d['aad'])), float(d['nud'][1])
        self.ref, self.th = E.spectra(Q.RMOD), directions()
        self.nu = np.array(self.ref.nu, dtype=float)
        self.x = bk.t(self.nu, bk.F64, bk.DEV64)

    def mix(self, parts, dome=0.0):
        """parts: list of (speed, weights over the directions); dome: fraction on top of the total."""
        S_ = [[], []]
        for m0 in range(0, E.NMODES, 50):                                   # groups of modes: ~2 GB on the GPU
            for out, s, d in zip(S_, self.S, self.D):
                s = s[:, m0:m0 + 50].to(bk.DEV64)
                o = torch.zeros((s.shape[1], len(self.nu)), dtype=bk.F64, device=bk.DEV64)
                for v, w in parts:
                    i = np.flatnonzero(w)
                    w_ = torch.as_tensor(w[i], dtype=torch.float32, device=bk.DEV64)
                    m = torch.einsum('d,dmn->mn', w_, s[torch.as_tensor(i, device=bk.DEV64)] if len(i) < len(s) else s).double()
                    o += C._interp(m, self.dnu, self.x * V1 / v) * (V1 / v)
                if dome:
                    o += dome * C._interp(d[m0:m0 + 50].to(bk.DEV64).double(), self.dnud, self.x * V1 / VDOME) * (V1 / VDOME)
                out.append(bk.n(o))
        return A.ModalSpectra(self.nu, dict(pp=np.concatenate(S_[0]), aa=np.concatenate(S_[1])), params=self.ref.params)


def veff(parts):
    return sum(w.sum() * v ** (5 / 3) for v, w in parts) ** 0.6


def layers(lib, case=None, val=None):
    """velocity mixture of one case, at the nominal effective wind speed."""
    c, v, th = nominal_atm()
    v0 = np.sum(c * v ** (5 / 3)) ** 0.6
    n_ex = len(lib.th) - int(180 / DTH)
    unit = lambda t: np.eye(len(lib.th))[int(np.argmin(np.abs(lib.th[:n_ex] - t % 180)))]      # exact nominal direction
    if case == 'jet':
        c = np.where(v > 15, c * val, c)
        c = c / c.sum()
    if case == 'spread':
        z = np.linspace(-3.2, 3.2, 41)
        p = np.exp(-z ** 2 / 2)
        parts = [(vi * np.exp(val * zi), ci * pi / p.sum() * unit(t)) for ci, vi, t in zip(c, v, th) for zi, pi in zip(z, p)]
    elif case == 'boiling':
        r = np.linspace(max(0.05, 1 - 4 * val), 1 + 4 * val, 45)
        g, parts = lib.th[n_ex:], []
        for ci, vi, t in zip(c, v, th):
            W = sum(r[:, None] * np.exp(-(r[:, None] ** 2 - 2 * r[:, None] * np.cos(np.radians(g + o - t)) + 1) / (2 * val ** 2)) for o in (0, 180))
            W *= ci / W.sum()
            parts += [(vi * ri, np.concatenate([np.zeros(n_ex), w])) for ri, w in zip(r, W)]
    else:
        parts = [(vi, ci * unit(t)) for ci, vi, t in zip(c, v, th)]
    k = v0 / veff(parts)
    return [(vi * k, w) for vi, w in parts]


def roll_off(nu, S_, p, q=0.95):
    """S (modes x frequencies) with the high-frequency slope changed from -17/3 to -p above the cutoff of each mode (fraction q of
    int nu S; the steeper drop of the nominal spectra just above it is kept), same variance."""
    c = np.cumsum(S_ * nu, -1)
    nc = nu[np.argmax(c >= q * c[:, -1:], -1)][:, None]
    out = S_ * np.maximum(nu / nc, 1) ** (P0 - p)
    var = lambda x: x.sum(-1, keepdims=True) - x[:, :1] / 2
    return out * var(S_) / var(out)


def alias_slope(nu, S_, p):
    """aliasing (modes x frequencies) replaced by nu^-p above its knee (half of the variance), same variance."""
    c = np.cumsum(S_, -1)
    nk = nu[np.argmax(c >= c[:, -1:] / 2, -1)][:, None]
    level = np.where((nu > nk / 2) & (nu <= nk), S_, 0).sum(-1, keepdims=True) / ((nu > nk / 2) & (nu <= nk)).sum(-1, keepdims=True)
    out = np.where(nu <= nk, S_, level * np.maximum(nu / nk, 1) ** -p)
    var = lambda x: x.sum(-1, keepdims=True) - x[:, :1] / 2
    return out * var(S_) / var(out)


def spectra(lib, case, val):
    """true spectra of one case"""
    if case == 'dome':
        return lib.mix(layers(lib), dome=val)
    if case in ('spread', 'boiling', 'jet'):
        return lib.mix(layers(lib, case, val))
    if case == 'outer':
        return lib.ref.regenerate(L0=val, L0l=[val] * len(nominal_atm()[0]), n_block=0, verbose=False)
    if case == 'scint':
        sp = lib.ref.regenerate(h=[val * h for h in lib.ref.params['atm']['h']], scint=True, n_block=0, verbose=False)
        sp.S = {k: sp.S[k] for k in ('pp', 'aa')}                           # no amplitude-induced error
        return sp
    sp = lib.mix(layers(lib))
    if case.startswith('slope'):
        for k, tail in (('pp', roll_off), ('aa', alias_slope)):
            if case[6:] in (k, 'both'):
                sp.S[k] = tail(sp.nu, sp.S[k], val)
    return sp


class Cell(Q.Cell):
    """Q.Cell on other spectra, given at the seeing s of the loop (no r0 rescaling); kalias: aliasing cutoff factor."""

    def __init__(self, rm, fs, sp, s=SEE, kalias=1.0, n_freq=2 ** 15):
        loop = lambda a, k: C.Loop(sp, fs, E.delay(fs), alias_scale=a, wind_scale=k, n_freq=n_freq)
        self.L = loop(0.0, 1.0)
        a0 = self.L if kalias == 1 else loop(0.0, kalias)
        self.Aa = (loop(1.0, kalias).Sp - a0.Sp) / bk.t(sp.var('aa')[:E.NMODES], bk.F64, bk.DEV64)[:, None]
        self.rm, self.fs, self.r0 = rm, fs, A.r0_from_seeing(s)


# ------------------------------------------------------------------------------------------------ stages
def run(cases):
    """per-mode variances {flux|value: {wiener, leaky, iir2 (frozen), leaky_re, iir2_re}}; the spectra are shared by the fluxes,
    the folded ones by the fluxes with the same frame rate."""
    lib, nom = Library(), {f: Q.nominal(f) for f in Q.FLUXES}
    ct = {(f, k): Q.controller(f, k)[0] for f in Q.FLUXES for k in Q.KINDS}
    with shared_maps(A.FFT_BYTES):
        for case, val in [(c, v) for c in cases for v in CASES.get(c, (0.0,))]:
            f = f'{OUT}/run_{case}.json'
            out = json.load(open(f)) if os.path.exists(f) else {}
            todo = [x for x in Q.FLUXES if f'{x:g}|{val:.4g}' not in out]
            if not todo:
                continue
            t0, cells = time.time(), {}
            sp, s = spectra(lib, case, val), SEE * (1 + val) ** 0.6 if case == 'dome' else SEE
            for x in todo:
                rm, fs = nom[x]
                if fs not in cells:
                    cells.clear()                                           # the previous one frees the GPU
                    torch.cuda.empty_cache()
                    # 2^15 frequencies: Wiener bound of mode 1 wrong by 2-7 % at L0 = 100 m
                    cells[fs] = Cell(rm, fs, sp, s, val if case == 'alias' else 1.0, 2 ** 17 if case == 'outer' else 2 ** 15)
                r = dict(wiener=Q.wiener(cells[fs], s, x, full=True)[0])
                for k in Q.KINDS:
                    r[k], r[k + '_re'] = Q.frozen(cells[fs], ct[x, k], s, x, full=True)[0], Q.reopt(cells[fs], s, x, k)
                out[f'{x:g}|{val:.4g}'] = {k: [float(f'{j:.6g}') for j in np.atleast_1d(v)] for k, v in r.items()}
                json.dump(out, open(f, 'w'))
                print(f'{case} {val:.4g}, {x:g} e-: ' + ' '.join(f'{k} {np.sqrt(np.sum(v)):.2f}' for k, v in r.items())
                      + f', {time.time() - t0:.0f} s', flush=True)


def edges(lib):
    """(case, value, cell, seeing, flux, OG factor) of the nominal condition and of the lowest and highest value of every case"""
    rm, fs = Q.nominal(SFLUX)
    cell = Q.Cell(rm, fs)
    yield 'nominal', 1.0, cell, SEE, SFLUX, 1.0
    for s in (Q.SEE[0], Q.SEE[-1]):
        yield 'seeing', s, cell, s, SFLUX, 1.0
    for k in (Q.FX[0], Q.FX[-1]):
        yield 'flux', k, cell, SEE, k * SFLUX, 1.0
    for c, g in (('ogest', Q.OGE), ('ogtrue', Q.OGT)):
        for k in (g[0], g[-1]):
            yield c, k, cell, SEE, SFLUX, k
    for k in (Q.WIND[0], Q.WIND[-1]):
        yield 'wind', k, Q.Cell(rm, fs, k), SEE, SFLUX, 1.0
    with shared_maps(A.FFT_BYTES):
        for c in CASES:
            for v in (CASES[c][0], CASES[c][-1]):
                s = SEE * (1 + v) ** 0.6 if c == 'dome' else SEE
                yield c, v, Cell(rm, fs, spectra(lib, c, v), s, v if c == 'alias' else 1.0, 2 ** 17 if c == 'outer' else 2 ** 15), s, SFLUX, 1.0


def transfer(mode, kind, ctrl, case, cell, s, x, g):
    """spectra [nm^2/Hz, one-sided] of one mode as the loop sees them (aliasing and noise in phase units), |RTF|^2, |NTF|^2 and
    residual [nm] of the frozen controller, of the one re-optimised for these spectra (not in the OG cases) and of their Wiener bound"""
    rm, fs, m = cell.rm, cell.fs, mode - 1
    if case.startswith('og'):
        w_nom = Q.frozen(cell, ctrl, s, x, full=True)[1]
        _, w2, _ = Q.mistuned(cell, ctrl, x, Q.og_at(rm, s, w_nom), g, case == 'ogtrue', w_nom)
        og, gain = Q.og_at(rm, s, w2), g * Q.og_at(rm, s, w2) / Q.og_at(rm, s, w_nom)
        L = cell.loop(s, x, og, g if case == 'ogtrue' else 1.0)
        og = og * (g if case == 'ogtrue' else 1.0)
    else:
        og, gain = Q.og_at(rm, s, Q.frozen(cell, ctrl, s, x, full=True)[1]), np.ones(E.NMODES)
        L = cell.loop(s, x, og)

    ab = lambda F, L: [bk.n((T.abs() ** 2)[0]) for T in (1 - F * L.Pd, F * L.Pd)]

    def tf(L, c, i, k=1.0):
        F = (Fc := L._poly(k * c.b[i:i + 1]) / L._poly(c.a[i:i + 1])) / (1 + Fc * L.Pd)
        return ab(F, L)

    kr = (A.r0_from_seeing(s) / cell.r0) ** (-5 / 3)
    va = Q.alias_var(rm, s)[m] / Q.og_perfect(rm, s)[m] ** 2
    d = dict(f=bk.n(L.w) * fs, turbulence=bk.n(cell.L._S('pp', L.w)[m].real) * kr * 2 / fs, aliasing=bk.n(cell.Aa[m]) * va * 2 / fs,
             noise=np.full(len(L.w), 2 * Q.noise(rm, s, x, fs)[m] / og[m] ** 2 / fs), frozen=tf(L, ctrl, m, gain[m]),
             nm=dict(frozen=np.sqrt(L.cost(ctrl, gain=gain[:, None])[m])))
    gt = g if case == 'ogtrue' else 1.0                                     # Wiener bound of this condition, at its own OG
    L = cell.loop(s, x, Q.og_at(rm, s, Q.wiener(cell, s, x, gt, full=True)[1]), gt, modes=[m])
    W = L.bound('siso', return_filter=True)
    d['wiener'], d['nm']['wiener'] = ab(W['F'], L), np.sqrt(W['J'][0])
    if not case.startswith('og'):
        modes = np.union1d(E.SUBM, [m])
        L = cell.loop(s, x, Q.og_at(rm, s, Q.LL.mode_weighted(Q.reopt(cell, s, x, kind))), modes=modes)
        c, i = L.optimize(kind), int(np.searchsorted(modes, m))
        d['reopt'] = tf(L, c, i)
        d['nm']['reopt'] = np.sqrt(c.J[i])
    return d


LABEL = dict(seeing=('Seeing', '{:g}"', '1.5"'), flux=('Flux', '×{:g}', '×1'), ogest=('Wrong OG estimate (true OG / estimate)', '{:g}', '1'),
             ogtrue=('True OG changed (true / nominal)', '{:g}', '1'), wind=('Wind speed', '×{:g}', '×1'),
             spread=('Wind-speed spread', 'σ(ln V) {:g}', 'no spread'), boiling=('Boiling', 'σ$_V$/V {:g}', 'no boiling'),
             jet=('Cn² of the fast layers', '×{:g}', '×1'), dome=('Dome seeing', '+{:.0%} Cn²', 'no dome'), outer=('Outer scale', '{:g} m', '25 m'),
             scint=('Fresnel filtering', 'heights ×{:g}', 'none'), alias=('Aliasing cutoff', '×{:g}', '×1'),
             slope_pp=('Roll-off of the turbulence', '−{:.0f}/3', '−17/3'), slope_aa=('Roll-off of the aliasing', '−{:.0f}/3', 'simulated'),
             slope_both=('Roll-off of turbulence and aliasing', '−{:.0f}/3', 'simulated'))
CHANGES = dict(turbulence=('seeing', 'wind', 'spread', 'boiling', 'jet', 'dome', 'outer', 'scint', 'slope_pp', 'slope_both'),
               aliasing=('seeing', 'wind', 'spread', 'boiling', 'jet', 'dome', 'outer', 'scint', 'alias', 'slope_aa', 'slope_both'))


def plot_transfer(mode):
    """one page per case (layout of controller_laws.spectra): leaky and IIR2 in rows; turbulence and |RTF|^2, noise + aliasing and |NTF|^2"""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    rm, fs = Q.nominal(SFLUX)
    ct = {k: Q.controller(SFLUX, k)[0] for k in Q.KINDS}
    D = {}
    for c, v, cell, s, x, g in edges(Library()):
        D.setdefault(c, []).append((v, {k: transfer(mode, k, ct[k], c, cell, s, x, g) for k in Q.KINDS}))
        print(c, f'{v:.4g}', {k: {q: round(float(z), 3) for q, z in D[c][-1][1][k]['nm'].items()} for k in Q.KINDS}, flush=True)
        torch.cuda.empty_cache()
    rel = lambda d, q: f'{d["nm"][q]:.2f} nm ({d["nm"][q] / d["nm"]["wiener"]:.2f} W)'
    nom, cols = D.pop('nominal')[0][1], ('#2A78D6', '#D95319')
    os.makedirs(f'{OUT}/transfer', exist_ok=True)
    with PdfPages(f'{OUT}/transfer_mode{mode}.pdf') as pdf:
        for c, (title, fmt, v0) in LABEL.items():
            fig, ax = S.fig_mm(210, 170, 2, 2, sharex=True)
            t = [fmt.format(v * 3 if c.startswith('slope') else v) for v, _ in D[c]]
            for r, k in enumerate(Q.KINDS):
                n = nom[k]
                for a, names, tf, lim, lim_tf in ((ax[r, 0], ('turbulence',), 0, (1e-7, 1e5), (1e-9, 1e3)), (ax[r, 1], ('aliasing', 'noise'), 1, (1e-8, 1e2), (1e-6, 1e4))):
                    y = a.twinx()
                    for q in names:
                        col = '#8E6BBF' if q == 'aliasing' else '#8A8F98'
                        a.fill_between(n['f'][1:], n[q][1:], 1e-30, color=col, alpha=0.2, lw=0)
                        a.plot(n['f'][1:], n[q][1:], color=col, lw=0.9, label=f'{q}, {v0}')
                        for (_, d), e, lab in zip(D[c], cols, t):
                            d = d[k]
                            if c in CHANGES[q] if q != 'noise' else abs(d[q][0] / n[q][0] - 1) > 0.05:
                                a.plot(d['f'][1:], d[q][1:], color=e, lw=0.8, ls='-' if q != 'aliasing' else (0, (4, 1)), alpha=0.75, label=f'{q}, {lab}')
                    y.plot(n['f'][1:], n['frozen'][tf][1:], color='k', lw=1.7, label=f'design ({v0}): {rel(n, "frozen")}')
                    y.plot(n['f'][1:], n['wiener'][tf][1:], color='k', lw=1.0, ls=':', label=f'Wiener ({v0}): {n["nm"]["wiener"]:.2f} nm')
                    for (_, d), e, lab in zip(D[c], cols, t):
                        d = d[k]
                        og = 'reopt' not in d
                        y.plot(d['f'][1:], d['frozen' if og else 'reopt'][tf][1:], color=e, lw=1.6, ls='-' if og else (0, (5, 1.5)),
                               label=f'{lab}: frozen {rel(d, "frozen")}' + ('' if og else f', re-optimised {rel(d, "reopt")}'))
                        y.plot(d['f'][1:], d['wiener'][tf][1:], color=e, lw=1.1, ls=':', label=f'{lab}: Wiener {d["nm"]["wiener"]:.2f} nm')
                    y.axhline(1, color=S.GREY, lw=0.6, ls=':')
                    y.set(yscale='log', ylim=lim_tf, ylabel=('|RTF|$^2$', '|NTF|$^2$')[tf])
                    y.grid(False)
                    a.set(xscale='log', yscale='log', xlim=(0.1, fs / 2), ylim=lim, ylabel='PSD [nm$^2$/Hz]')
                    a.set_title(f'{S.NAME[k]}: ' + ('turbulence and |RTF|$^2$', 'noise, aliasing and |NTF|$^2$')[tf])
                    a.legend(loc='upper left' if tf else 'lower left', fontsize=7, frameon=False)
                    if not tf:
                        y.legend(loc='lower right', fontsize=6, frameon=True, framealpha=0.85, edgecolor='none')
            for a in ax[1]:
                a.set_xlabel('Frequency [Hz]')
            fig.suptitle(f'{title} — KL mode {mode}, {SFLUX:g} e$^-$/ms/subap, rMod {rm:.0f}, {fs:.0f} Hz', fontsize=10)
            pdf.savefig(fig)
            fig.savefig(f'{OUT}/transfer/mode{mode}_{c}.png')
            plt.close(fig)
    print('saved', f'{OUT}/transfer_mode{mode}.pdf')


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
    num = FuncFormatter(lambda v, _: f'{v:g}')
    R = {c: {k: {q: np.array(v) for q, v in d.items()} for k, d in json.load(open(f'{OUT}/run_{c}.json')).items()} for c in ('nominal', *CASES)}
    at = lambda c, x, v: R['nominal'][f'{x:g}|0'] if v == NOMINAL.get(c, 0.0) else R[c][f'{x:g}|{v:.4g}']
    grid = lambda c: [NOMINAL.get(c, 0.0), *CASES[c]] if c[:5] == 'slope' else sorted((*CASES[c], NOMINAL.get(c, 0.0)))
    info = dict(spread=('Wind-speed spread', 'σ(ln V)'), boiling=('Boiling', 'σ$_V$ / V'),
                jet=('Fast-layer Cn²', 'Cn² of the 16–34 m/s layers / nominal'), dome=('Dome seeing', 'Dome Cn² / atmosphere'),
                outer=('Outer scale', '$L_0$ [m]'), scint=('Fresnel filtering', 'Layer heights / nominal (0: none)'),
                alias=('Aliasing cutoff', 'Aliasing cutoff / nominal'), slope_pp=('Roll-off, turbulence', 'Slope'),
                slope_aa=('Roll-off, aliasing', 'Slope'), slope_both=('Roll-off, both', 'Slope'))

    def save(fig, a, name, ncol=5):
        fig.legend(*a.get_legend_handles_labels(), loc='outside lower center', ncol=ncol)
        fig.savefig(f'{OUT}/{name}.png')
        fig.savefig(f'{OUT}/{name}.pdf')
        plt.close(fig)

    F = lambda c, v: E.fitting(SEE * (1 + v) ** 0.6 if c == 'dome' else SEE)

    def figure(cases, name, fit=False):
        fig, ax = S.fig_mm(30 + 45 * len(cases), 22 + 45 * len(Q.FLUXES), len(Q.FLUXES), len(cases), sharey='row', sharex='col', squeeze=False)
        for i, x in enumerate(Q.FLUXES):
            for a, c in zip(ax[i], cases):
                v, slope = grid(c), c[:5] == 'slope'
                a.axhline(1, color=S.CTRL['wiener'], lw=1.6, label='Wiener bound')
                for n in Q.KINDS:
                    for e, st, lab in (('', '-o', 'frozen'), ('_re', '--', 're-optimised')):
                        y = [np.sqrt((at(c, x, z)[n + e].sum() + fit * F(c, z)) / (at(c, x, z)['wiener'].sum() + fit * F(c, z))) for z in v]
                        a.plot(range(len(v)) if slope else v, y, st, ms=3, lw=0.9 if e else 1.3, color=S.CTRL[n], label=f'{S.NAME[n]}, {lab}')
                if slope:
                    a.set_xticks(range(len(v)), ['sim.', *(f'−{3 * z:.0f}/3' for z in v[1:])])
                elif c in ('alias', 'outer'):
                    a.set_xscale('log')
                    a.xaxis.set_major_locator(FixedLocator((0.5, 0.7, 1, 1.4, 2) if c == 'alias' else v))
                    a.xaxis.set_major_formatter(num)
                    a.xaxis.set_minor_formatter(NullFormatter())
                if i == 0:
                    a.set_title(info[c][0])
                if i == len(Q.FLUXES) - 1:
                    a.set_xlabel(info[c][1])
            ax[i, 0].set_ylabel(f'{x:g} e$^-$/ms/subap, {Q.nominal(x)[1]:.0f} Hz\n' + ('total' if fit else 'residual') + ' / Wiener')
        save(fig, ax[0, 0], name)

    for fit in (False, True):
        figure(('spread', 'boiling', 'jet', 'dome', 'outer'), 'model_errors' + '_total' * fit, fit)
        figure(('alias', 'slope_pp', 'slope_aa', 'slope_both', 'scint'), 'spectrum_errors' + '_total' * fit, fit)
    fig, ax = S.fig_mm(170, 25 + 45 * len(Q.FLUXES), len(Q.FLUXES), 2, sharex=True, sharey='row', squeeze=False)      # low modes vs L0
    m, v = np.arange(30), grid('outer')
    for i, x in enumerate(Q.FLUXES):
        for a, n in zip(ax[i], Q.KINDS):
            for z, col in zip(v, plt.cm.viridis(np.linspace(0, 0.9, len(v)))):
                a.plot(m + 1, np.sqrt(at('outer', x, z)[n] / at('outer', x, z)['wiener'])[m], '-o', ms=2.5, color=col, label=f'$L_0$ = {z:g} m')
            a.axhline(1, color=S.CTRL['wiener'], lw=1.6, label='Wiener bound')
            a.set_xscale('log')
            a.xaxis.set_major_formatter(num)
            if i == 0:
                a.set_title(f'{S.NAME[n]}, frozen')
        ax[i, 0].set_ylabel(f'{x:g} e$^-$/ms/subap\nresidual / Wiener')
    for a in ax[-1]:
        a.set_xlabel('KL mode')
    save(fig, ax[0, 0], 'outer_scale', 3)
    with open(f'{OUT}/model_errors.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['flux_e', 'case', 'value', 'wiener_nm', *(f'{n}{e}_{u}' for u in ('nm', 'over_wiener') for e in ('', '_re') for n in Q.KINDS), 'leaky_loss_pct', 'iir2_loss_pct',
                    *(f'{n}_loss_modes1-{LOW}_pct' for n in Q.KINDS),
                    'fitting_nm', *(f'{n}_loss_total_pct' for n in Q.KINDS)])
        loss = lambda d, n, k=None: f'{100 * (np.sqrt(d[n][:k].sum() / d[n + "_re"][:k].sum()) - 1):.2f}'
        for x in Q.FLUXES:
            for c, z in [('nominal', 0.0)] + [(c, z) for c in CASES for z in CASES[c]]:
                d = R[c][f'{x:g}|{z:.4g}']
                w.writerow([x, c, f'{z:.4g}', *(f'{np.sqrt(d[q].sum()):.3f}' for q in ('wiener', 'leaky', 'iir2', 'leaky_re', 'iir2_re')),
                            *(f'{np.sqrt(d[n + e].sum() / d["wiener"].sum()):.4f}' for e in ('', '_re') for n in Q.KINDS),
                            *(loss(d, n) for n in Q.KINDS), *(loss(d, n, LOW) for n in Q.KINDS), f'{np.sqrt(F(c, z)):.2f}',
                            *(f'{100 * (np.sqrt((d[n].sum() + F(c, z)) / (d[n + "_re"].sum() + F(c, z))) - 1):.2f}' for n in Q.KINDS)])
    summary(R)
    print('saved', OUT)


def summary(R):
    """extreme values of every case, frozen and re-optimised, relative to the Wiener bound of the same condition"""
    import matplotlib.pyplot as plt
    rows, lab = [], lambda c, v: f'{LABEL[c][0]}, {LABEL[c][1].format(v * 3 if c[:5] == "slope" else v)}'
    for x in Q.FLUXES:
        fr, ro = Q.load(f'frozen_{x:g}'), Q.load(f'reopt_{x:g}')
        for c, v in (('seeing', (Q.SEE[0], Q.SEE[-1])), ('flux', (Q.FX[0], Q.FX[-1])), ('wind', (Q.WIND[0], Q.WIND[-1])),
                     ('ogest', (Q.OGE[0], Q.OGE[-1])), ('ogtrue', (Q.OGT[0], Q.OGT[-1]))):
            for z in v:
                d, e = fr[Q.key(c, z)], ro.get(Q.key(c, z), {})
                # a wrong OG estimate: the best controller is the nominal one with the right estimate
                best = {n: fr[Q.key('ogest', 1.0)][n] if c == 'ogest' else e.get(n, np.nan) for n in Q.KINDS}
                rows.append((x, 'estimate', c, z, lab(c, z), E.fitting(z if c == 'seeing' else SEE), d['wiener'], *(q[n] for n in Q.KINDS for q in (d, best))))
        for c, v in (('nominal', (0.0,)), *((c, v[-1:] if c in ('spread', 'boiling', 'dome', 'scint', 'slope_pp', 'slope_both') else (v[0], v[-1])) for c, v in CASES.items())):
            for z in v:
                d = R[c][f'{x:g}|{z:.4g}']
                rows.append((x, 'model', c, z, 'Nominal' if c == 'nominal' else lab(c, z), E.fitting(SEE * (1 + z) ** 0.6 if c == 'dome' else SEE), d['wiener'].sum(), *(d[n + e].sum() for n in Q.KINDS for e in ('', '_re'))))
    with open(f'{OUT}/summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['flux_e', 'type', 'case', 'value', 'wiener_nm', *(f'{n}_{q}' for n in Q.KINDS for q in ('frozen_nm', 'frozen_over_wiener', 'reopt_over_wiener', 'loss_vs_reopt_pct')),
                    'fitting_nm', *(f'{n}_{q}' for n in Q.KINDS for q in ('total_nm', 'total_over_wiener', 'loss_total_pct'))])
        for x, t, c, z, _, F, W, *J in rows:
            w.writerow([x, t, c, f'{z:.4g}', f'{np.sqrt(W):.2f}', *(u for i in (0, 2) for u in (
                f'{np.sqrt(J[i]):.2f}', f'{np.sqrt(J[i] / W):.3f}', f'{np.sqrt(J[i + 1] / W):.3f}', f'{100 * (np.sqrt(J[i] / J[i + 1]) - 1):.1f}')),
                        f'{np.sqrt(F):.1f}', *(u for i in (0, 2) for u in (f'{np.sqrt(J[i] + F):.1f}', f'{np.sqrt((J[i] + F) / (W + F)):.3f}',
                                                                          f'{100 * (np.sqrt((J[i] + F) / (J[i + 1] + F)) - 1):.1f}'))])
    for fit in (False, True):
        summary_figure(rows, fit)


def summary_figure(rows, fit, fluxes=(10.0, 100.0)):
    """distance from the Wiener bound: limit of the controller type (light) + loss of the frozen controller (dark), at the size of the note"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    small = ('dome', 'scint', 'outer', 'alias', 'slope_aa')
    show = ((0, 'Nominal', ('nominal',), None),
            (1.4, 'OG underestimated ×2', ('ogest',), 2), (2.4, 'OG overestimated ×2', ('ogest',), 0.5), (3.4, 'Flux ×0.1', ('flux',), 0.1), (4.4, 'Flux ×10', ('flux',), 10),
            (5.4, 'Wind ×2', ('wind',), 2), (6.4, 'Wind ×0.5', ('wind',), 0.5), (7.4, 'Seeing 1–2"', ('seeing',), None),
            (8.8, 'No fast layers', ('jet',), 0), (9.8, 'Turbulence roll-off −8/3', ('slope_pp',), None), (10.8, 'Wind-speed spread', ('spread',), None),
            (11.8, 'Boiling', ('boiling',), None), (12.8, 'All the others (worst)', small, None))
    top = 60 if fit else 115
    fig, ax = S.fig_mm(172, 118, 1, len(fluxes), sharey=True)
    for a, x in zip(ax, fluxes):
        for y, _, cs, z in show:
            sel = [r for r in rows if r[0] == x and r[2] in cs and (z is None or np.isclose(r[3], z))]
            assert sel, (x, cs, z)
            for n, k, dy in (('leaky', 7, -0.2), ('iir2', 9, 0.2)):
                f, r0 = max((tuple(100 * (np.sqrt((r[k + j] + fit * r[5]) / (r[6] + fit * r[5])) - 1) for j in (0, 1)) for r in sel), key=lambda q: q[0])
                r0 = min(r0, f)                                         # frozen and re-optimised equal within the optimiser tolerance
                a.barh(y + dy, min(r0, top), 0.38, color=S.CTRL[n], alpha=0.35, lw=0)
                a.barh(y + dy, min(f, top) - min(r0, top), 0.38, left=min(r0, top), color=S.CTRL[n], lw=0)
                if f > top:
                    a.text(top * 0.985, y + dy, f'{f:.0f} %', ha='right', va='center', fontsize=7, color='white', fontweight='bold')
        for y in (0.7, 8.1):
            a.axhline(y, color=S.GREY, lw=0.6)
        a.grid(axis='y', visible=False)
        a.set(xlim=(0, top), title=f'{x:g} e$^-$/ms/subap', xlabel=('Total residual' if fit else 'Residual') + ' above the Wiener bound [%]')
        a.tick_params(axis='y', length=0)
    ax[0].set_yticks([q[0] for q in show], [q[1] for q in show], fontsize=9)
    ax[0].set_ylim(13.4, -0.6)
    fig.legend(handles=[Patch(color=S.CTRL[n], alpha=al, lw=0, label=f'{S.NAME[n]}: {t}') for n in Q.KINDS for al, t in ((0.35, 're-optimised'), (1, 'added by freezing'))],
               loc='outside lower center', ncol=4, fontsize=8)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/summary{"_total" * fit}.{e}')
    plt.close(fig)


if __name__ == '__main__':
    Q.init()
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'run':
        run(sys.argv[2:] or ['nominal', *CASES])
    elif sys.argv[1] == 'transfer':
        for m_ in [int(x) for x in sys.argv[2:]] or SMODES:
            plot_transfer(m_)
    else:
        dict(library=build_library, plot=plot)[sys.argv[1]]()
