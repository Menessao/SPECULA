"""
Sensitivity of the nominal leaky / IIR2 controllers to errors of the turbulence model (companion of sensitivity_ekarus.py:
same nominal designs, OG tracked, frozen controllers vs re-optimised ones vs the Wiener bound of the true model).

usage (config/ekarus/controllers, specula env, AO_DEVICE=cuda:N):
  python model_errors_ekarus.py library RMOD   # single-layer spectra, 10 m/s, for all the wind directions needed
  python model_errors_ekarus.py run FLUX       # all the cases of one flux (10 or 1000)
  python model_errors_ekarus.py outer FLUX     # outer scale, low orders only
  python model_errors_ekarus.py plot
STATUS 2026-12-20: run for 10 and 1000 e-; 1000 e- dropped, plot now draws 10 e- only but has not been rerun or checked
(the figures on disk still include 1000 e-). 100 e- was never run.
Frozen flow: S(nu) = sum over layers and velocities of w S1(nu V1 / V; direction) V1 / V, so every case below is a mixture of
the library spectra S1 (pp and aa). Cases, at fixed seeing AND effective wind speed V_eff = (sum w V^(5/3))^(3/5) (all the
speeds rescaled by one factor), except the dome:
- spread:  log-normal speed spread of every layer, sigma(ln V);
- boiling: every layer = Gaussian cloud of velocity vectors, sigma_V / V per axis (speed and direction);
- jet:     Cn2 of the 16-34 m/s layers x the value, profile renormalised;
- profile: random Cn2 profiles, every layer fraction x exp(0.7 N(0, 1)), renormalised;
- dome:    extra layer, 0.5 m/s, L0 = 0.57 m, that fraction of the Cn2 ON TOP of the 1.5" (aliasing, noise and OG at the
           equivalent seeing 1.5 (1 + w)^(3/5));
- alias:   aliasing spectrum alone stretched in frequency by the value, at constant power; turbulence untouched.
"""
import os
import sys
import json
import time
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
V1, SEE, FLUXES = 10.0, Q.NOM_S, (10.0,)
DTH = 2.5
CASES = dict(spread=(0.15, 0.3, 0.5), boiling=(0.1, 0.2, 0.35, 0.5), jet=(0.0, 0.5, 2.0, 3.0), dome=(0.1, 0.3, 0.6),
             alias=(0.5, 0.7, 0.85, 1.2, 1.4, 2.0), profile=tuple(range(1, 11)))
L0S = (10.0, 15.0, 25.0, 50.0, 100.0)
VDOME, LDOME = 0.5, 0.57


def nominal_atm():
    a = A.atmosphere(EK.YML, SEE)
    return np.array(a['frac']), np.array(a['v']), np.array(a['theta'])


# ------------------------------------------------------------------------------------------------ library
def directions():
    """nominal directions (exact) and a grid for boiling; auto-spectra are the same at theta and theta + 180 deg."""
    return np.concatenate([np.unique(np.round(nominal_atm()[2] % 180, 6)), np.arange(0, 180, DTH)])


def build_library(rm):
    sp, th = E.spectra(rm), directions()
    one = dict(frac=[1.0], v=[V1], h=[0.0], beta=[11 / 3], n_block=0, verbose=False)
    pp, aa = [], []
    for i, t in enumerate(th):
        s = sp.regenerate(theta=[float(t)], L0l=[25.0], **one)
        pp.append(s.S['pp']), aa.append(s.S['aa'])
        if i % 10 == 0:
            print(f'rMod {rm:.0f} direction {i + 1}/{len(th)}', flush=True)
    d = sp.regenerate(theta=[0.0], L0l=[LDOME], **one)
    np.savez(f'{OUT}/library_rmod{rm:.0f}.npz', nu=s.nu, pp=np.array(pp), aa=np.array(aa), nud=d.nu, ppd=d.S['pp'], aad=d.S['aa'])


class Library:
    def __init__(self, rm):
        d = np.load(f'{OUT}/library_rmod{rm:.0f}.npz')
        t = lambda x: torch.as_tensor(x.astype(x.dtype.newbyteorder('=')), device=bk.DEV64)
        self.S, self.dnu = (t(d['pp']), t(d['aa'])), float(d['nu'][1])
        self.D, self.dnud = (t(d['ppd']), t(d['aad'])), float(d['nud'][1])
        self.nu = np.array(E.spectra(rm).nu, dtype=float)
        self.x = bk.t(self.nu, bk.F64, bk.DEV64)
        self.th, self.ref = directions(), E.spectra(rm)

    def mix(self, parts, dome=0.0):
        """parts: list of (speed, weights over the directions); dome: fraction on top of the total."""
        S_ = [torch.zeros((E.NMODES, len(self.nu)), dtype=bk.F64, device=bk.DEV64) for _ in range(2)]
        for v, w in parts:
            i = np.flatnonzero(w)
            w_ = torch.as_tensor(w[i], dtype=torch.float32, device=bk.DEV64)
            for out, s in zip(S_, self.S):
                m = torch.einsum('d,dmn->mn', w_, s[torch.as_tensor(i, device=bk.DEV64)]).double()
                out += C._interp(m, self.dnu, self.x * V1 / v) * (V1 / v)
        if dome:
            for out, s in zip(S_, self.D):
                out += dome * C._interp(s.double(), self.dnud, self.x * V1 / VDOME) * (V1 / VDOME)
        return A.ModalSpectra(self.nu, dict(pp=bk.n(S_[0]), aa=bk.n(S_[1])), params=self.ref.params)


def veff(parts):
    return sum(w.sum() * v ** (5 / 3) for v, w in parts) ** 0.6


def layers(lib, case=None, val=None):
    """velocity mixture of one case, at the nominal effective wind speed."""
    c, v, th = nominal_atm()
    n_ex = len(lib.th) - int(180 / DTH)
    at = lambda t: int(np.argmin(np.abs(lib.th[:n_ex] - t % 180)))      # exact nominal direction
    unit = lambda i: np.eye(len(lib.th))[i]
    if case == 'jet':
        c = np.where(v > 15, c * val, c)
    if case == 'profile':
        c = c * np.exp(0.7 * np.random.default_rng(100 + val).standard_normal(len(c)))
    c = c / c.sum()
    if case == 'spread':
        z = np.linspace(-3.2, 3.2, 41)
        p = np.exp(-z ** 2 / 2)
        parts = [(vi * np.exp(val * zi), ci * pi / p.sum() * unit(at(t))) for ci, vi, t in zip(c, v, th) for zi, pi in zip(z, p)]
    elif case == 'boiling':
        r = np.linspace(max(0.05, 1 - 4 * val), 1 + 4 * val, 45)
        g, parts = lib.th[n_ex:], []
        for ci, vi, t in zip(c, v, th):
            W = sum(r[:, None] * np.exp(-(r[:, None] ** 2 - 2 * r[:, None] * np.cos(np.radians(g + o - t)) + 1) / (2 * val ** 2)) for o in (0, 180))
            W *= ci / W.sum()
            parts += [(vi * ri, np.concatenate([np.zeros(n_ex), w])) for ri, w in zip(r, W)]
    else:
        parts = [(vi, ci * unit(at(t))) for ci, vi, t in zip(c, v, th)]
    v0 = np.sum(nominal_atm()[0] * nominal_atm()[1] ** (5 / 3)) ** 0.6
    k = v0 / veff(parts)
    return [(vi * k, w) for vi, w in parts]


class Cell(Q.Cell):
    """Q.Cell on other spectra, given at the seeing s of the loop (no r0 rescaling); kalias: aliasing cutoff factor."""

    def __init__(self, rm, fs, sp, s=SEE, kalias=1.0, n_freq=2 ** 15):
        kw = dict(n_freq=n_freq)
        self.L = C.Loop(sp, fs, E.delay(fs), alias_scale=0.0, **kw)
        a0 = self.L if kalias == 1 else C.Loop(sp, fs, E.delay(fs), alias_scale=0.0, wind_scale=kalias, **kw)
        a1 = C.Loop(sp, fs, E.delay(fs), alias_scale=1.0, wind_scale=kalias, **kw)
        self.Aa = (a1.Sp - a0.Sp) / bk.t(sp.var('aa')[:E.NMODES], bk.F64, bk.DEV64)[:, None]
        self.rm, self.fs, self.r0 = rm, fs, A.r0_from_seeing(s)


def cutoff(nu, S_, p=0.95):
    """frequency below which the fraction p of nu-weighted power lies, per mode (position of the knee)."""
    c = np.cumsum(S_ * nu, -1)
    return nu[np.argmax(c >= p * c[:, -1:], -1)]


# ------------------------------------------------------------------------------------------------ stages
def run(flux):
    rm, fs = Q.nominal(flux)
    lib, ct = Library(rm), {k: Q.controller(flux, k)[0] for k in Q.KINDS}
    f = f'{OUT}/run_{flux:g}.json'
    out = json.load(open(f)) if os.path.exists(f) else {}
    sp0 = lib.mix(layers(lib))
    ref = lib.ref
    k = np.array([0, 4, 20, 60, 150, 349])
    print('mixture / direct nominal variance, pp:', (sp0.var('pp')[k] / ref.var('pp')[k]).round(4), 'aa:',
          (sp0.var('aa')[k] / ref.var('aa')[k]).round(4))
    for case, vals in [('nominal', (0,)), *CASES.items()]:
        for val in vals:
            q = f'{case}|{val:g}'
            if q in out:
                continue
            t0, s = time.time(), SEE
            if case == 'dome':
                s = SEE * (1 + val) ** 0.6
                sp = lib.mix(layers(lib), dome=val)
            else:
                sp = sp0 if case in ('nominal', 'alias') else lib.mix(layers(lib, case, val))
            cell = Cell(rm, fs, sp, s, val if case == 'alias' else 1.0)
            r = dict(wiener=Q.wiener(cell, s, flux), **{n: Q.frozen(cell, ct[n], s, flux) for n in Q.KINDS})
            r.update({n + '_re': Q.reopt(cell, s, flux, n) for n in Q.KINDS})
            m = slice(20, 350)
            r['cut'] = [float(np.median(cutoff(sp.nu, sp.S[x])[m] / cutoff(sp0.nu, sp0.S[x])[m])) for x in ('pp', 'aa')]
            out[q] = r
            json.dump(out, open(f, 'w'), indent=0)
            torch.cuda.empty_cache()
            print(f'{flux:g} e- {q}: wiener {np.sqrt(r["wiener"]):.2f} | ' + ' | '.join(
                f'{n} frozen {np.sqrt(r[n]):.2f} re-opt {np.sqrt(r[n + "_re"]):.2f}' for n in Q.KINDS)
                + f' | cutoffs x{r["cut"][0]:.2f} x{r["cut"][1]:.2f}, {time.time() - t0:.0f} s', flush=True)


def outer(flux):
    """per-mode residuals vs L0 (OG of the nominal loop: the total residual moves by < 1 %)."""
    rm, fs = Q.nominal(flux)
    out, ct = {}, {k: Q.controller(flux, k) for k in Q.KINDS}
    og = Q.og_of(rm, SEE, ct['iir2'][2])
    for L0 in L0S:
        sp = E.spectra(rm) if L0 == 25 else E.spectra(rm).regenerate(L0=L0, L0l=[L0] * 10, n_block=0)
        M = np.arange(30)
        L = Cell(rm, fs, sp, n_freq=2 ** 17).loop(SEE, flux, og, modes=M)       # 2^15: Wiener bound of mode 1 wrong by 2-7 % at 100 m
        cut = lambda c: C.Controller(c.kind, c.b[:30], c.a[:30], M)
        out[f'{L0:g}'] = dict(turb=list(sp.var('pp')[:30].astype(float)), wiener=list(L.bound('siso')['J']),
                              **{k: list(L.cost(cut(ct[k][0]))) for k in Q.KINDS},
                              **{k + '_re': list(L.optimize(k).J) for k in Q.KINDS})
        print(f'{flux:g} e- L0 {L0:g} m: modes 1-30', {k: round(float(np.sqrt(np.sum(v))), 2) for k, v in out[f'{L0:g}'].items()}, flush=True)
        torch.cuda.empty_cache()
    json.dump(out, open(f'{OUT}/outer_{flux:g}.json', 'w'))


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
    num = FuncFormatter(lambda v, _: f'{v:g}')
    xl = dict(spread='σ(ln V)', boiling='σ$_V$ / V', jet='Cn² of the 16–34 m/s layers / nominal', dome='Dome Cn² / atmosphere',
              alias='Aliasing cutoff / nominal', profile='Random Cn² profile (sorted)')
    ti = dict(spread='Wind-speed spread', boiling='Boiling', jet='Fast-layer Cn²', dome='Dome seeing', alias='Aliasing cutoff', profile='Cn² profile')
    fig, ax = S.fig_mm(300, 22 + 45 * len(FLUXES), len(FLUXES), 6, sharey='row', sharex='col', squeeze=False)
    for i, flux in enumerate(FLUXES):
        R = json.load(open(f'{OUT}/run_{flux:g}.json'))
        rm, fs = Q.nominal(flux)
        for a, (case, vals) in zip(ax[i], CASES.items()):
            k = [f'{case}|{v:g}' for v in vals if f'{case}|{v:g}' in R]
            x = [float(z.split('|')[1]) for z in k]
            if case == 'profile':
                k = sorted(k, key=lambda z: R[z]['iir2'] / R[z]['wiener'])
                x = list(range(1, len(k) + 1))
            else:
                x0 = 1.0 if case in ('jet', 'alias') else 0.0
                o = np.argsort(x + [x0])
                k, x = [(k + ['nominal|0'])[z] for z in o], [(x + [x0])[z] for z in o]
            w = np.array([R[z]['wiener'] for z in k])
            a.axhline(1, color=S.CTRL['wiener'], lw=1.6, label='Wiener bound')
            for n in Q.KINDS:
                g = lambda e: np.sqrt(np.array([R[z][n + e] for z in k]) / w)
                a.plot(x, g(''), 'o' if case == 'profile' else '-o', ms=3, color=S.CTRL[n], label=f'{S.NAME[n]}, frozen')
                a.plot(x, g('_re'), '_' if case == 'profile' else '--', ms=7, lw=0.9, color=S.CTRL[n], label=f'{S.NAME[n]}, re-optimised')
            if case == 'alias':
                a.set_xscale('log')
                a.xaxis.set_major_locator(FixedLocator((0.5, 0.7, 1, 1.4, 2)))
                a.xaxis.set_major_formatter(num)
                a.xaxis.set_minor_formatter(NullFormatter())
            if i == 0:
                a.set_title(ti[case])
            if i == len(FLUXES) - 1:
                a.set_xlabel(xl[case])
        ax[i, 0].set_ylabel(f'{flux:g} e$^-$/ms/subap, rMod {rm:.0f}\nresidual / Wiener')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=5)
    fig.savefig(f'{OUT}/model_errors.png')
    fig.savefig(f'{OUT}/model_errors.pdf')
    plt.close(fig)
    fig, ax = S.fig_mm(170, 25 + 45 * len(FLUXES), len(FLUXES), 2, sharex=True, sharey='row', squeeze=False)
    for i, flux in enumerate(FLUXES):
        R = json.load(open(f'{OUT}/outer_{flux:g}.json'))
        for a, n in zip(ax[i], Q.KINDS):
            for L0, col in zip(L0S, plt.cm.viridis(np.linspace(0, 0.9, 5))):
                a.plot(np.arange(30) + 1, np.sqrt(np.array(R[f'{L0:g}'][n]) / np.array(R[f'{L0:g}']['wiener'])), '-o', ms=2.5, color=col, label=f'$L_0$ = {L0:g} m')
            a.axhline(1, color=S.CTRL['wiener'], lw=1.6, label='Wiener bound')
            a.set_xscale('log')
            a.xaxis.set_major_formatter(num)
            if i == 0:
                a.set_title(f'{S.NAME[n]}, frozen')
            if i == len(FLUXES) - 1:
                a.set_xlabel('KL mode')
        ax[i, 0].set_ylabel(f'{flux:g} e$^-$/ms/subap\nresidual / Wiener bound (same $L_0$)')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=3)
    fig.savefig(f'{OUT}/outer_scale.png')
    fig.savefig(f'{OUT}/outer_scale.pdf')
    plt.close(fig)
    print('saved', OUT)


if __name__ == '__main__':
    Q.init()
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'plot':
        plot()
    else:
        dict(library=build_library, run=run, outer=outer)[sys.argv[1]](float(sys.argv[2]))
