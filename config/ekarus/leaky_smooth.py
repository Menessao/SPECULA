"""
Optimal leaky integrator u[t] = leak u[t-1] + gain (measurement / OG), smooth along the KL modes, vs seeing, effective wind
speed and flux (ekarus 40x40 / 350 modes; inputs and loop model of sensitivity_ekarus.py / eb_ekarus.py).

usage (from config/ekarus, specula env; AO_DEVICE=cuda:N picks the GPU):
  python leaky_smooth.py run [WIND ...]      # optimisation, every flux and seeing (resumable: one npz per condition)
  python leaky_smooth.py plot                # coefficient figures, loss figure, csv
  python leaky_smooth.py spectra             # disturbance / noise / aliasing PSDs, RTF and NTF of the middle case
Results: results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/

- constraint: closed-loop stability only (Schur-Cohn on the exact plant), no limit on |S|; 0 <= leak <= 1.
- the per-mode optimum ('mode') has two near-equal minima above mode ~100 (fast: gain 0.8-1 and leak -> 0; slow: gain ~0.4
  and leak ~0.75) and flips between them. The smooth solutions are cubic B-splines in ln(mode), NC coefficients for
  ln(gain) and NC for logit(1 - leak), which minimise the TOTAL residual variance directly (not a fit of the per-mode values):
  'free' = no other constraint; 'mono' (CHOSEN) = 1 - leak never decreases and the gain never increases with the mode.
  Smoothness is required along the modes of one condition only; the branch may differ between conditions (user, 2026-12-20).
- wind: V_eff = (sum Cn2 V^(5/3))^(3/5); the whole profile (11.95 m/s) is scaled to the requested value.
- rMod 0, 1400 Hz, EMCCD gain 600 for every case: the Wiener optimum of eb_ekarus from 3 to 300 e-/ms/subap40 at 1-2" (checked
  again at 2 and 200 e-). Delay 1 frame + 1 ms = 2.4 frames.
- every solution at its own OG fixed point OG(residual). 200 e- is brighter than m = 0 with 24 phot/e- (FMAX = 137.6).
"""
import os
import sys
import csv
import time
import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.optimize import minimize
import _backend as bk
import ao_control as C
import saeb_figures as S
import eb_ekarus as E
import sensitivity_ekarus as Q

SEE, WIND, FLUX = (1.0, 1.5, 2.0), (10.0, 15.0, 20.0), (2.0, 10.0, 20.0, 50.0, 100.0, 200.0)
RM, FS, NC = 0.0, 1400.0, 7
KINDS, CHOSEN = ('free', 'mono'), 'mono'
G_T = np.geomspace(0.02, 1.6, 80)                                       # start table: gain, leak
L_T = 1 - np.r_[np.geomspace(1e-5, 0.1, 40), np.linspace(0.12, 0.9999, 50)]


def init():
    global OUT, V0, BAS
    Q.init()
    C.RHO = C.RHO_LEAK = 1 - 1e-9
    OUT = f'{E.OUT}/leaky_smooth'
    os.makedirs(OUT, exist_ok=True)
    a = E.spectra(RM).params['atm']
    V0 = float((np.array(a['frac']) @ np.array(a['v'], float) ** (5 / 3)) ** 0.6)
    x = np.log(np.arange(E.NMODES) + 1) / np.log(E.NMODES)
    t = np.r_[[0] * 3, np.linspace(0, 1, NC - 2), [1] * 3]
    BAS = BSpline.design_matrix(np.clip(x, 0, 1 - 1e-12), t, 3).toarray()


def fname(v, s, f):
    return f'{OUT}/V{v:g}_s{s:g}_f{f:g}.npz'


# ------------------------------------------------------------------------------------------------ optimisation
def per_mode(L):
    """global optimum of every mode: table minimum, then Newton on the full frequency grid."""
    Lc = L._resampled(2 ** 12)
    g, A_, B_ = bk.t(G_T, bk.F64, bk.DEV64), (Lc.wts * Lc.Gam * Lc.Sp).T, (Lc.wts * Lc.Xi).T
    T = []
    for l in L_T:
        ct = g[:, None] / (1 - l * Lc.z1)
        F = ct / (1 + ct * Lc.Pd)
        ok = Lc._cl_stable(g[:, None], bk.t(np.tile([1, -l], (len(g), 1)), bk.F64, bk.DEV64))
        T.append(torch.where(ok[:, None], Lc.var_phi + (F.abs() ** 2) @ A_ - 2 * (F @ B_).real, torch.inf))
    i = bk.n(torch.stack(T).reshape(-1, E.NMODES).argmin(0))
    th0 = np.stack([np.log(G_T[i % len(G_T)]), C._logit(L_T[i // len(G_T)])], -1)
    out = []
    for k in range(0, E.NMODES, 50):
        sel = np.arange(k, min(k + 50, E.NMODES))
        th = bk.t(th0[sel], bk.F64, bk.DEV64)[None]
        fam = torch.ones(th.shape[:2], dtype=torch.bool, device=bk.DEV64)
        jref = torch.clamp(L._siso_sel(sel), min=1e-30)
        th, _ = C._newton(L, 'leaky', th, fam, sel, jref, 0.0, 25)
        out.append(bk.n(th[0]))
    th = np.concatenate(out)
    return np.exp(th[:, 0]), C.RHO_LEAK / (1 + np.exp(-th[:, 1]))


def ctrl(g, l):
    return C.Controller('leaky', g[:, None], np.stack([np.ones_like(l), -l], 1), np.arange(E.NMODES))


def coefs(p, kind):
    """B-spline coefficients of ln(gain) and logit(1 - leak). A spline with monotonic coefficients is monotonic."""
    u, v = p[:NC], p[NC:]
    if kind == 'mono':
        u = u[0] - torch.cat([u[:1] * 0, torch.cumsum(u[1:] ** 2, 0)])
        v = v[0] + torch.cat([v[:1] * 0, torch.cumsum(v[1:] ** 2, 0)])
    return u, v


def curves(p, kind):
    u, v = coefs(p, kind)
    B = bk.t(BAS, bk.F64, bk.DEV64)
    return torch.exp(B @ u), torch.sigmoid(-(B @ v)) * C.RHO_LEAK


def fit(L, kind, starts):
    """minimum of the total residual variance over the spline coefficients (L-BFGS, exact gradient)."""
    ref = float(L.bound('siso')['J'].sum())

    def f(x):
        p = torch.tensor(x, dtype=bk.F64, device=bk.DEV64, requires_grad=True)
        g, l = curves(p, kind)
        a = torch.stack([torch.ones_like(l), -l], -1)
        if not bool(L._cl_stable(g[:, None].detach(), a.detach()).all()):
            return 1e3, np.zeros(len(x))                                # wall: the line search backs off
        ct = g[:, None] / (1 - l[:, None] * L.z1)
        J = L.cost_F(ct / (1 + ct * L.Pd)).sum() / ref
        J.backward()
        return float(J), bk.n(p.grad)

    best = None
    for x0 in starts:
        x = np.array(x0, float)
        while f(x)[0] >= 1e3:                                           # unstable start: lower the gain
            x[0 if kind == 'mono' else slice(0, NC)] -= 0.05
        for _ in range(3):
            o = minimize(f, x, jac=True, method='L-BFGS-B', options=dict(maxiter=300, ftol=1e-11, gtol=1e-8))
            x = o.x
        best = o if best is None or o.fun < best.fun else best
    return best.x


def starts(kind, g, l):
    """least-squares splines of the per-mode optimum and straight curves ending on the slow and on the fast branch."""
    v = C._logit(np.clip(1 - l, 1e-6, 0.95))
    fit_ = lambda y: np.linalg.lstsq(BAS, y, rcond=None)[0]
    z, out = np.linspace(0, 1, NC), [(fit_(np.log(g)), fit_(v))]
    for ge, le in ((0.4, 0.3), (0.8, 0.8), (0.15, 0.2)):
        out.append((np.log(0.7) + z ** 2 * np.log(ge / 0.7), v[0] + z * (C._logit(le) - v[0])))
    if kind == 'free':
        return [np.r_[a, b] for a, b in out]
    inc = lambda y: np.r_[y[0], np.sqrt(np.maximum(np.diff(np.maximum.accumulate(y)), 1e-2))]
    r = []
    for a, b in out:
        a = -inc(-a)
        a[1:] = -a[1:]
        r.append(np.r_[a, inc(b)])
    return r


def solve(cell, s, flux):
    """dict with, for mode / free / mono: gain, leak, J [nm^2], og, at the OG fixed point of each solution."""
    d, r_w = {}, Q.wiener(cell, s, flux)
    d['wiener'] = r_w
    r2 = r_w
    for kind in ('mode', *KINDS):
        x = None
        for it in range(15):
            og = Q.og_of(RM, s, r2)
            L = cell.loop(s, flux, og)
            if kind == 'mode':
                g, l = per_mode(L)
            else:
                x = fit(L, kind, starts(kind, d['mode|gain'], d['mode|leak']) if it == 0 else [x])
                g, l = (bk.n(y) for y in curves(torch.tensor(x, dtype=bk.F64, device=bk.DEV64), kind))
            J = L.cost(ctrl(g, l))
            assert np.isfinite(J).all(), 'unstable solution'
            old, r2 = r2, float(J.sum())
            if abs(r2 / old - 1) < 1e-4:
                break
        else:
            print('  OG fixed point not converged', kind, s, flux)
        ct = bk.t(g, bk.F64, bk.DEV64)[:, None] / (1 - bk.t(l, bk.F64, bk.DEV64)[:, None] * L.z1)
        d.update({f'{kind}|gain': g, f'{kind}|leak': l, f'{kind}|J': J, f'{kind}|og': og,
                  f'{kind}|smax': bk.n((1 / (1 + ct * L.Pd)).abs().amax(-1))})
        if x is not None:
            d[f'{kind}|coef'] = np.array([bk.n(y) for y in coefs(torch.tensor(x), kind)])
    return d


def run(winds):
    for v in winds:
        cell = None
        for s in SEE:
            for f in FLUX:
                if os.path.exists(fname(v, s, f)):
                    continue
                cell = cell or Q.Cell(RM, FS, v / V0)
                t0, d = time.time(), solve(cell, s, f)
                np.savez(fname(v, s, f), **d)
                nm = {k: np.sqrt(d[k + '|J'].sum()) for k in ('mode', *KINDS)}
                print(f'V {v:g} seeing {s:g} flux {f:g}: wiener {np.sqrt(d["wiener"]):.2f}, per mode {nm["mode"]:.2f} nm, '
                      + ', '.join(f'{k} +{100 * (nm[k] / nm["mode"] - 1):.2f}% (max |S| {20 * np.log10(d[k + "|smax"].max()):.1f} dB)' for k in KINDS)
                      + f', {time.time() - t0:.0f} s', flush=True)
        del cell
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ figures
COL = {10.0: '#86B6EF', 15.0: '#2A78D6', 20.0: '#0D366B'}                # wind: one hue, light -> dark
LS = {1.0: ':', 1.5: '-', 2.0: '--'}
BANDS = (('1-9', 0, 9), ('10-35', 9, 35), ('36-100', 35, 100), ('101-200', 100, 200), ('201-350', 200, 350), ('all', 0, 350))


def loss(d, i=0, j=None, kind=CHOSEN):
    """extra in-band residual [%] (rms over modes i..j) over the per-mode optimum."""
    return 100 * (np.sqrt(d[kind + '|J'][i:j].sum() / d['mode|J'][i:j].sum()) - 1)


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    D = {(v, s, f): dict(np.load(fname(v, s, f))) for v in WIND for s in SEE for f in FLUX if os.path.exists(fname(v, s, f))}
    print(len(D), 'conditions')
    m, num = np.arange(E.NMODES) + 1, FuncFormatter(lambda v, _: f'{v:g}')
    hs = [Line2D([], [], color=COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in WIND]
    hs += [Line2D([], [], color=S.GREY, ls=LS[s], lw=1.5, label=f'seeing {s:g}″') for s in SEE]
    for what, lab in (('leak', 'Leak'), ('gain', 'Gain (OG-compensated)')):
        fig, ax = S.fig_mm(190, 120, 2, 3, sharex=True, sharey=True)
        for a, f in zip(ax.flat, FLUX):
            for (v, s, fl), d in D.items():
                if fl == f:
                    a.plot(m, d[f'{CHOSEN}|{what}'], color=COL[v], ls=LS[s], lw=1.5)
            a.set(xscale='log', xlim=(1, E.NMODES), ylim=(0, 1), title=f'{f:g} e$^-$/ms/subap')
            a.xaxis.set_major_formatter(num)
        for a in ax[:, 0]:
            a.set_ylabel(lab)
        for a in ax[1]:
            a.set_xlabel('KL mode')
        fig.legend(handles=hs, loc='outside lower center', ncol=6, fontsize=9.5)
        fig.savefig(f'{OUT}/coeffs_{what}.png')
        fig.savefig(f'{OUT}/coeffs_{what}.pdf')
        plt.close(fig)

    # middle case and neighbours: per-mode optimum vs smooth
    fig, ax = S.fig_mm(190, 110, 2, 3, sharex=True, sharey=True)
    for c, v in enumerate(WIND):
        d = D.get((v, 1.5, 50.0))
        if d is None:
            continue
        for r, y in enumerate((lambda k: d[k + '|leak'], lambda k: d[k + '|gain'])):
            ax[r, c].plot(m, y('mode'), color='#B8BCC4', lw=0.9, label='optimum of each mode')
            ax[r, c].plot(m, y(CHOSEN), color=COL[15.0], lw=2, label='smooth (chosen)')
            ax[r, c].set(xscale='log', xlim=(1, E.NMODES), ylim=(0, 1))
            ax[r, c].xaxis.set_major_formatter(num)
        ax[0, c].set_title(f'$V_{{eff}}$ {v:g} m/s: +{loss(d):.1f} % residual')
        ax[1, c].set_xlabel('KL mode')
    ax[0, 0].set_ylabel('Leak')
    ax[1, 0].set_ylabel('Gain (OG-compensated)')
    ax[0, 0].legend(loc='lower left', fontsize=9)
    fig.suptitle('50 e$^-$/ms/subap, 1.5″', fontsize=11)
    fig.savefig(f'{OUT}/smooth_vs_per_mode.png')
    fig.savefig(f'{OUT}/smooth_vs_per_mode.pdf')
    plt.close(fig)

    # loss: total and low orders
    fig, ax = S.fig_mm(190, 70, 1, 3, sharey=True)
    for a, (t, i, j) in zip(ax, (('all 350 modes', 0, 350), ('modes 1–9', 0, 9), ('modes 10–35', 9, 35))):
        for v in WIND:
            for s in SEE:
                k = [f for f in FLUX if (v, s, f) in D]
                a.plot(k, [loss(D[v, s, f], i, j) for f in k], color=COL[v], ls=LS[s], marker='o', ms=3, lw=1.3)
        a.axhline(5, color=S.RED, lw=0.9)
        a.set(xscale='log', title=t, xlabel='Flux [e$^-$/ms/subap]', ylim=(0, 5.4))
        a.set_xticks(FLUX, [f'{f:g}' for f in FLUX])
        a.minorticks_off()
    ax[0].set_ylabel('Extra residual vs\nper-mode optimum [%]')
    fig.legend(handles=hs, loc='outside lower center', ncol=6, fontsize=9.5)
    fig.savefig(f'{OUT}/loss.png')
    fig.savefig(f'{OUT}/loss.pdf')
    plt.close(fig)

    ks = list(D)
    with open(f'{OUT}/coeffs.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['mode'] + [f'{q} V{v:g} s{s:g} f{f:g}' for v, s, f in ks for q in ('gain', 'leak', 'og')])
        w.writerows([i + 1, *(f'{D[k][f"{CHOSEN}|{q}"][i]:.6f}' for k in ks for q in ('gain', 'leak', 'og'))] for i in range(E.NMODES))
    with open(f'{OUT}/summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'wiener [nm]', 'per-mode leaky [nm]', 'smooth leaky [nm]', 'free spline [nm]']
                   + [f'extra % modes {b[0]}' for b in BANDS] + ['worst mode <= 35 [%]', 'max |S| [dB]'])
        for (v, s, f), d in D.items():
            w.writerow([v, s, f, *(f'{np.sqrt(x):.2f}' for x in (d['wiener'], d['mode|J'].sum(), d[CHOSEN + '|J'].sum(), d['free|J'].sum())),
                        *(f'{loss(d, i, j):.2f}' for _, i, j in BANDS),
                        f'{100 * (np.sqrt((d[CHOSEN + "|J"] / d["mode|J"])[:35].max()) - 1):.2f}', f'{20 * np.log10(d[CHOSEN + "|smax"].max()):.1f}'])
    for n, i, j in BANDS:
        x = [loss(d, i, j) for d in D.values()]
        print(f'modes {n}: extra residual mean {np.mean(x):.2f} %, worst {max(x):.2f} % at {ks[int(np.argmax(x))]}')


def spectra(v=15.0, s=1.5, flux=50.0, modes=(10, 70, 250), ctrls=None, og=None, name='spectra'):
    """PSDs one-sided [nm^2/Hz]; every controller at the same OG (default: of the smooth leaky solution).
    ctrls: {label: (colour, line style, b, a)}, all modes (default: smooth leaky and its per-mode optimum)."""
    import matplotlib.pyplot as plt
    d, cell, j = dict(np.load(fname(v, s, flux))), Q.Cell(RM, FS, v / V0), np.array(modes) - 1
    og = d[CHOSEN + '|og'] if og is None else og
    if ctrls is None:
        ctrls = {t: (c, ls, (q := ctrl(d[k + '|gain'], d[k + '|leak'])).b, q.a) for t, k, c, ls in (
            ('Leaky, smooth (chosen)', CHOSEN, '#000000', '-'), ('Leaky, optimum of this mode', 'mode', '#2A78D6', '--'))}
    L, kr = cell.loop(s, flux, og, modes=j), (E.A.r0_from_seeing(s) / cell.r0) ** (-5 / 3)
    W = L.bound('siso', return_filter=True)
    cell.L.modes = j
    cell.L.__dict__.pop('_St', None)
    f = bk.n(L.w) * FS
    turb = bk.n(cell.L._S('pp', L.w).real) * kr * 2 / FS
    va = Q.alias_var(RM, s)[j] / og[j] ** 2
    alias = bk.n(cell.Aa[bk.t(j, dev=bk.DEV64)]) * va[:, None] * 2 / FS
    nv = Q.noise(RM, s, flux, FS)[j] / og[j] ** 2
    from specula.mmlib.utils import radial_order
    n = np.asarray(radial_order(np.arange(E.NMODES)), int)[j]
    fig, ax = S.fig_mm(190, 215, len(j), 2)
    for r in range(len(j)):
        F = {}
        for k, (c, ls, nb, da) in ctrls.items():
            ct = L._poly(nb[j[r]]) / L._poly(da[j[r]])
            F[k] = c, ls, ct / (1 + ct * L.Pd)
        F['Wiener bound'] = ('#D62728', ':', W['F'][r])
        a, b = ax[r]
        for x, y, c, t in ((a, turb[r], '#8A8F98', f'disturbance, {np.sqrt(d_var(L, r)):.0f} nm rms'), (b, np.full(len(f), 2 * nv[r] / FS), '#8A8F98', f'noise, {nv[r]:.2g} nm$^2$/frame'),
                           (b, alias[r], '#8E6BBF', f'aliasing, {va[r]:.2g} nm$^2$')):
            x.fill_between(f[1:], y[1:], 1e-30, color=c, alpha=0.2, lw=0)
            x.loglog(f[1:], y[1:], color=c, lw=0.9, alpha=0.8, label=t)
        a.set(ylabel='PSD [nm$^2$/Hz]', ylim=(1e-7, 1e5))
        b.set(ylabel='PSD [nm$^2$/Hz]', ylim=(1e-7, 1e1))
        for x, rtf in ((a, True), (b, False)):
            y = x.twinx()
            for k, (c, ls, F_) in F.items():
                T = 1 - F_ * L.Pd if rtf else F_ * L.Pd
                J = float(L.cost_F(F_[None], slice(r, r + 1)))
                y.loglog(f[1:], bk.n(T.abs() ** 2).ravel()[1:], color=c, ls=ls, lw=1.5, label=f'{k}: {np.sqrt(J):.2f} nm' if rtf else k)
            y.set(ylabel='|RTF|$^2$' if rtf else '|NTF|$^2$', ylim=(1e-8, 1e2) if rtf else (1e-4, 1e2))
            y.grid(False)
            x.set(xlim=(f[1:][f[1:] >= 0.1][0], FS / 2), title=f'KL mode {modes[r]} (radial order {n[r]}): ' + ('disturbance, |RTF|$^2$' if rtf else 'noise, aliasing, |NTF|$^2$'))
            h, t = (p + q for p, q in zip(x.get_legend_handles_labels(), y.get_legend_handles_labels() if rtf else ([], [])))
            (y if rtf else x).legend(h, t, loc='lower center' if rtf else 'lower left', fontsize=8.5, frameon=True, framealpha=0.85, edgecolor='none')
            if r == len(j) - 1:
                x.set_xlabel('Frequency [Hz]')
        print(f'mode {modes[r]}: OG {og[j[r]]:.2f}; ' + ', '.join(f'{k} {np.sqrt(float(L.cost_F(q[2][None], slice(r, r + 1)))):.2f} nm' for k, q in F.items())
              + f'; PSD integral / variance: turbulence {np.trapezoid(turb[r], f) / d_var(L, r):.3f}, aliasing {np.trapezoid(alias[r], f) / va[r]:.3f}')
    fig.suptitle(f'{flux:g} e$^-$/ms/subap, seeing {s:g}″, $V_{{eff}}$ {v:g} m/s, rMod {RM:.0f}, {FS:.0f} Hz, delay {E.delay(FS):.1f} frames', fontsize=11)
    fig.savefig(f'{OUT}/{name}_V{v:g}_s{s:g}_f{flux:g}.png')
    fig.savefig(f'{OUT}/{name}_V{v:g}_s{s:g}_f{flux:g}.pdf')


def d_var(L, r):
    return float(L.var_phi[r])


if __name__ == '__main__':
    init()
    if sys.argv[1] == 'run':
        run([float(x) for x in sys.argv[2:]] or WIND)
    else:
        dict(plot=plot, spectra=spectra)[sys.argv[1]]()
