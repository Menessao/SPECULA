"""
Leaky integrator and IIR2: optimum of each mode up to mode N, curves of 3 coefficients above it that continue the trend of those modes.
Conditions of iir2_free.py; needs the files of leaky_smooth.py, iir2_families.py (minima) and
trend_branch.py full (only as a start of the IIR2 fit).

usage (config/ekarus, specula env, AO_DEVICE=cuda:N):
  python trend_curves.py run V [FLUX ...]  # leaky and IIR2 of one wind
  python trend_curves.py plot              # coefficients, residuals, csv
  python trend_curves.py spectra V SEEING FLUX [MODES ...]
Results: results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/curves_*

Rules (user, 2026-12-21):
- N = 20 at 2 e-/ms/subap, 30 at the other fluxes. Modes 1-N: own optimum; modes that flip away from the trend move onto the curve. The trend of the coefficients is
  read on the modes before the first flip (IIR2 at 20 m/s: the optimum jumps between two solutions from mode ~18 on).
- above N: leak, IIR2 poles (real), real and imaginary part of the IIR2 zeros on a curve of 3 coefficients each; the gain is the best one
  of every mode for those poles and zeros.
- the curves follow modes 1-N first (small distance from their optimum and small extra residual if applied to them, weight ~ mode
  number: they have to join at N); what the trend leaves free is tuned on the residual of the modes above N.
Curves, x = ln(mode): 1 - pole = e / (1 + exp(-k (x - x0))) (also 1 - leak, e <= 1); Re(zero) = z0 / (1 + exp(k (x - x0)));
Im(zero) = exp(c - w (x - x0)^2).
"""
import csv
import sys
import time
import numpy as np
import torch
from scipy.optimize import minimize
import _backend as bk
import ao_control as C
import sensitivity_ekarus as Q
import leaky_smooth as LS
import iir_smooth as I
import iir2_hybrid as H
import trend_branch as B

T, D, AR, FLUX = I.T, I.D, np.arange(350), tuple(H.CUT)
LM = np.log(AR + 1)
KMAX = 2.0                                                # largest k: steeper curves look like a jump
LAM = 0.01                                                # objective of a trend 1 sigma away from the optimum, vs relative variance
LOSS_OUT = 4.0                                            # a mode <= N moves onto the curve only if that costs it less than this [% rms]
SIG = dict(leak=0.15, p1=0.15, p2=0.05, zr=0.03, zi=0.03)  # leak and p1: of ln(1 - pole)
OUT_P2, OUT_ZI = 0.12, 0.08                              # distance from the curve that makes a mode <= N an outlier
EXAMPLES = ((15.0, 1.5, 50.0), (20.0, 1.5, 50.0), (20.0, 1.5, 2.0), (10.0, 1.5, 100.0))


def nlow(f):
    return 20 if f <= 2 else 30


def name(v, s, f):
    return f'{LS.OUT}/iir2_minima/curves_V{v:g}_s{s:g}_f{f:g}.npz'


def pole(q, x, top):                                      # -> 1 - pole
    return top * torch.sigmoid(q[2]) * torch.sigmoid(KMAX * torch.sigmoid(q[1]) * (x - q[0]))


def shapes(kind, t):
    """normalised b, a (b0 = 1) and the quantities on curves."""
    x = T(LM)
    if kind == 'leaky':
        y = pole(t[:3], x, 1.0)
        o = torch.ones_like(y)
        return o[:, None], torch.stack([o, y - 1], -1), dict(leak=y)
    y1, y2 = pole(t[:3], x, 1.0), pole(t[3:6], x, 1.95)
    zr = t[8] * torch.sigmoid(-KMAX * torch.sigmoid(t[7]) * (x - t[6]))
    zi = torch.exp(t[9] - torch.exp(t[11]) * (x - t[10]) ** 2)
    o, p1, p2 = torch.ones_like(y1), 1 - y1, 1 - y2
    return torch.stack([o, -2 * zr, zr ** 2 + zi ** 2], -1), torch.stack([o, -(p1 + p2), p1 * p2], -1), dict(p1=y1, p2=y2, zr=zr, zi=zi)


@torch.no_grad()
def best_gain(K, b, a, g0=None):
    """best stable gain of every mode for the shapes b, a: table, then Newton in ln(gain)."""
    r = torch.logspace(-2.3, 0.6, 60, base=10, dtype=bk.F64, device=D)[:, None].expand(-1, 350) if g0 is None else g0 * torch.linspace(0.6, 1.5, 15, dtype=bk.F64, device=D)[:, None]
    c0 = K._poly(b) / K._poly(a)
    J = torch.stack([K.cost_F(g[:, None] * c0 / (1 + g[:, None] * c0 * K.Pd)) for g in r])
    ok = K._cl_stable(r[..., None] * b, a.expand(r.shape + a.shape[-1:]))
    J = torch.where(ok & torch.isfinite(J), J, torch.inf)
    i = J.argmin(0)
    g, Jb = r.gather(0, i[None])[0], J.amin(0)
    for _ in range(4):
        d = 1 + g[:, None] * c0 * K.Pd
        F, F1, F2 = g[:, None] * c0 / d, c0 / d ** 2, -2 * c0 ** 2 * K.Pd / d ** 3
        j1 = 2 * ((F.conj() * F1).real * K.Sp - (F1 * K.Xi).real).sum(-1)
        j2 = 2 * ((F1.abs() ** 2 + (F.conj() * F2).real) * K.Sp - (F2 * K.Xi).real).sum(-1)
        n = g * torch.exp((-j1 / (g * j2.abs() + j1.abs() + 1e-300)).clamp(-0.1, 0.1))
        Jn = K.cost_F(n[:, None] * c0 / (1 + n[:, None] * c0 * K.Pd))
        up = (Jn < Jb) & K._cl_stable(n[:, None] * b, a)
        g, Jb = torch.where(up, n, g), torch.where(up, Jn, Jb)
    return g, Jb


FLIP = 0.3                                                # change of p2 from the 5 modes before: jump to the second solution


def first_flip(p2, n):
    """first mode (0-based, <= n) whose optimum jumps to the other solution; n if none."""
    for m in range(9, n):
        if abs(p2[m] - np.median(p2[m - 5:m])) > FLIP:
            return m
    return n


def distance(kind, y, ref, n, w=None):
    """weighted mean square distance from the optimum of modes 1 ... n, in SIG; robust: modes that flip count little."""
    w = T(np.arange(1, n + 1) / n if w is None else w)
    v = 0.0
    for k, r in ref.items():
        e = (torch.log(y[k][:n] / r[:n]) if k in ('leak', 'p1') else y[k][:n] - r[:n]) / SIG[k]
        v = v + (w * 4 * torch.log1p(e ** 2 / 4)).sum() / w.sum()
    return v


def quantities(b, a):
    (m, h), (zm, zh) = H.rts(a), H.rts(b)
    return dict(p1=1 - m - np.maximum(h, 0), p2=1 - m + np.maximum(h, 0), zr=zm, zi=np.maximum(-zh, 0))


def fit(kind, K, ref, J0, n, start=None, nt=None):
    """least LAM distance(modes <= n) + extra variance on the modes <= n (robust) + 0.5 (relative variance: total + mean of the
    modes above n). Gain: best of every mode."""
    start = start and {k: T(np.maximum(v, 1e-3)) for k, v in start.items()}
    nt = nt or n                                                                  # modes that define the trend of the coefficients
    wl = T(np.arange(1, n + 1) / (n * (n + 1) / 2))
    ref, J0, st = {k: T(v) for k, v in ref.items()}, T(J0), dict(g=None)

    def f(x, res):
        t = torch.tensor(x, dtype=bk.F64, device=D, requires_grad=True)
        b, a, y = shapes(kind, t)
        v = LAM * distance(kind, y, ref, nt) + 1e-5 * (t ** 2).sum()
        if res:
            g, Jg = best_gain(K, b.detach(), a.detach(), st['g'])
            if not bool(torch.isfinite(Jg).all()):
                g, Jg = best_gain(K, b.detach(), a.detach())
            st['g'] = g
            c = g[:, None] * K._poly(b) / K._poly(a)                             # envelope theorem: gradient at the best gain
            J = K.cost_F(c / (1 + c * K.Pd))
            v = v + 0.5 * J[n:].sum() / J0[n:].sum() + 0.5 * (J / J0)[n:].mean() - 1
            v = v + (wl * 0.05 * torch.log1p((J / J0)[:n].sub(1).clamp(min=0) / 0.05)).sum()   # what the curve costs on the modes 1 ... n
        v.backward()
        return float(v.detach()), np.nan_to_num(bk.n(t.grad))

    def f0(x, r, w):                                                              # curves on the quantities r, no residual
        t = torch.tensor(x, dtype=bk.F64, device=D, requires_grad=True)
        v = distance(kind, shapes(kind, t)[2], r, len(w), w) + 1e-4 * (t ** 2).sum()
        v.backward()
        return float(v.detach()), np.nan_to_num(bk.n(t.grad))

    lx, best, mi = np.log(100.0), None, lambda g, x, a, it: minimize(g, x, args=a, jac=True, method='L-BFGS-B', options=dict(maxiter=it, maxcor=30, ftol=1e-8))
    if kind == 'leaky':
        S0 = [mi(f0, (lx + e, 0.5, e), (ref, np.arange(1, n + 1) / n), 200).x for e in (0.0, 2.0)]
    else:
        wt = np.where(AR < nt, 1.0, 0.3) / (AR + 1) ** 0.5                         # trend up to mode n, smooth law of trend_branch.py above
        mix = {k: torch.where(T(AR) < nt, ref[k], start[k]) for k in ref}
        S0 = [mi(f0, (lx + 1.5, 0, -1, lx + d, 0.5, e, lx + 1, 0, 0.65, -0.7, 4.0, -1.5), (r, wt), 200).x for d, e, r in ((0, 0.5, start), (-1, 0.5, mix), (1, 2, start))]
    for x in S0:
        for _ in range(2):
            st['g'] = None
            o = mi(f, x, (True,), 80)
            x = o.x
        best = o if best is None or o.fun < best.fun else best
    x, (v, gr), mu, e = best.x, f(best.x, True), 1e-3, 1e-4                       # damped Newton, Hessian from differences of the gradient
    for _ in range(12):
        HH = np.array([(f(x + e * u, True)[1] - gr) / e for u in np.eye(len(x))])
        ev, V = np.linalg.eigh((HH + HH.T) / 2)
        for _ in range(8):
            dx = -V @ ((V.T @ gr) / (np.abs(ev) + mu))
            xn = x + dx * min(1, 1 / np.abs(dx).max())
            vn, gn = f(xn, True)
            if vn < v:
                break
            mu *= 5
        else:
            break
        dv, x, v, gr, mu = v - vn, xn, vn, gn, mu / 5
        if dv < 1e-6:
            break
    best.x, best.fun = x, v
    b, a, y = shapes(kind, T(best.x))
    g, J = best_gain(K, b, a)
    return best.x, bk.n(g[:, None] * b), bk.n(a), bk.n(J), {k: bk.n(v) for k, v in y.items()}, float(distance(kind, y, ref, nt))


def run(v, *flux):
    cell = Q.Cell(LS.RM, LS.FS, v / LS.V0)
    for c in [c for c in H.conds(v) if not flux or c[2] in flux]:
        t0, n, o, msg = time.time(), nlow(c[2]), {}, []
        (d, r, J0), lk = H.load(*c), np.load(LS.fname(*c))
        for kind in ('leaky', 'iir2'):
            if kind == 'leaky':
                og, W, q = lk['mode|og'], None, LS.ctrl(lk['mode|gain'], lk['mode|leak'])
                b0, a0, ref = q.b, q.a, dict(leak=1 - lk['mode|leak'])
            else:
                og, b0, a0 = d['og'], d['b'][r['best'], AR], d['a'][r['best'], AR]
                ref = quantities(b0, a0)
                z = np.load(B.name('iir2full', *c))
                start = quantities(z['all|b'], z['all|a'])
            K = I.Cond(cell.loop(c[1], c[2], og))
            ct = K._poly(T(b0)) / K._poly(T(a0))
            Jm = bk.n(K.cost_F(ct / (1 + ct * K.Pd)))
            nt = first_flip(ref['p2'], n) if kind == 'iir2' else n
            x, b, a, J, y, dist = fit(kind, K, ref, Jm, n, start if kind == 'iir2' else None, nt)
            low, l1 = AR < n, 100 * (np.sqrt(J / Jm) - 1)
            out = low & (AR >= 9) & ((l1 < LOSS_OUT) | (AR >= nt)) & ((np.abs(y['p2'] - ref['p2']) > OUT_P2) | (np.abs(y['zi'] - ref['zi']) > OUT_ZI)) if kind == 'iir2' else low & False
            keep = (low & ~out)[:, None]
            b, a, J = np.where(keep, b0, b), np.where(keep, a0, a), np.where(keep[:, 0], Jm, J)
            rms = lambda b, a: np.sqrt(Q.frozen(cell, C.Controller(kind, b, a, AR), c[1], c[2]))
            R, R0 = rms(b, a), rms(b0, a0)
            l = 100 * (np.sqrt(J / Jm) - 1)
            o.update({f'{kind}|{k}': z for k, z in dict(t=x, b=b, a=a, J=J, b_opt=b0, a_opt=a0, J_opt=Jm, og=og, out=out, rms=R, rms_opt=R0, loss=l, dist=dist).items()})
            msg.append(f'{kind} {R0:.2f} -> {R:.2f} nm ({100 * (R / R0 - 1):+.2f} %), worst mode {l.max():.1f} % ({l.argmax() + 1}), trend distance {np.sqrt(dist):.1f} sigma' + (f', first flip {nt + 1 if nt < n else None}, moved {[int(i) + 1 for i in np.where(out)[0]]}' if kind == 'iir2' else ''))
        np.savez(name(*c), wiener=lk['wiener'], W=d['W'], n=n, **o)
        print(*c, '; '.join(msg), f'{time.time() - t0:.0f} s', flush=True)


def per_mode(Y, R, n=False):
    """residual of every mode, leaky and IIR2 on the same axes. Y: {condition: {label: (line style, J leaky, J IIR2)}}."""
    from matplotlib.ticker import FuncFormatter
    S, m = LS.S, AR + 1
    fig, ax = S.fig_mm(230, 190, 2, 2, sharex=True)
    for x, (c, q) in zip(ax.flat, Y.items()):
        x.plot(m, np.sqrt(R[c]['W']), color='#D62728', lw=1, label=f'Wiener bound: {np.sqrt(R[c]["W"].sum()):.1f} nm')
        for i, (t, col) in enumerate((('Leaky', '#000000'), ('IIR2', '#2A78D6'))):
            for k, v in q.items():
                x.plot(m, np.sqrt(v[1 + i]), color=col, ls=v[0], lw=1.2 if v[0] == '-' else 1.0, label=f'{t}, {k}: {np.sqrt(v[1 + i].sum()):.1f} nm')
        if n:
            x.axvline(R[c]['n'] + 0.5, color='0.6', lw=0.7)
        x.set(xscale='log', yscale='log', xlim=(1, 350), title=f'$V_{{eff}}$ {c[0]:g} m/s, seeing {c[1]:g}″, {c[2]:g} e$^-$/ms/subap')
        for a in (x.xaxis, x.yaxis):
            a.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
        x.yaxis.set_minor_formatter(FuncFormatter(lambda u, _: f'{u:g}' if f'{u:e}'[0] in '235' else ''))
        x.legend(fontsize=8, loc='lower left')
    for x in ax[-1]:
        x.set_xlabel('KL mode')
    for x in ax[:, 0]:
        x.set_ylabel('Residual [nm rms]')
    return fig


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    S, m, cs = LS.S, AR + 1, [c for v in LS.WIND for c in H.conds(v)]
    R, fmt = {c: np.load(name(*c)) for c in cs}, FuncFormatter(lambda u, _: f'{u:g}')

    def save(fig, n):
        for e in ('png', 'pdf'):
            fig.savefig(f'{LS.OUT}/curves_{n}.{e}')
        plt.close(fig)

    def rows(kind, b, a):
        if kind == 'leaky':
            return [[b[:, 0]], [-a[:, 1]]]
        (pm, ph), (zm, zh) = H.rts(a), H.rts(b)
        return [[b[:, 0]], [pm + np.maximum(ph, 0)], [pm - np.maximum(ph, 0)], [np.maximum(-ph, 0)], [zm + np.maximum(zh, 0), zm - np.maximum(zh, 0)], [np.maximum(-zh, 0)]]

    labs = dict(leaky=(('Gain', (0, 1.25)), ('Leak', (-0.02, 1.02))),
                iir2=(('Gain $b_0$', (0, 2.6)), ('Pole 1, real part', (-0.02, 1.02)), ('Pole 2, real part', (-1.02, 1.02)), ('Poles, |imag. part|', (-0.01, 0.4)), ('Zeros, real part', (-0.5, 1.05)), ('Zeros, |imag. part|', (-0.02, 0.8))))
    for kind, lb in labs.items():
        fig, ax = S.fig_mm(230, 50 + 38 * len(lb), len(lb), len(FLUX), sharex=True, sharey='row')
        for c in cs:
            if c[1] == 1.5:
                q, k = R[c], FLUX.index(c[2])
                for r, (o, n) in enumerate(zip(rows(kind, q[kind + '|b_opt'], q[kind + '|a_opt']), rows(kind, q[kind + '|b'], q[kind + '|a']))):
                    for y in o:
                        ax[r, k].plot(m, y, color=LS.COL[c[0]], lw=0.7, ls=':', alpha=0.6, zorder=1)
                    for y in n:
                        ax[r, k].plot(m, y, color=LS.COL[c[0]], lw=1.4)
        for k, f in enumerate(FLUX):
            for r, (lab, yl) in enumerate(lb):
                x = ax[r, k]
                x.axvline(nlow(f) + 0.5, color=S.RED, lw=0.7)
                x.set(xscale='log', xlim=(1, 350), ylim=yl)
                x.xaxis.set_major_formatter(fmt)
                if k == 0:
                    x.set_ylabel(lab)
            ax[0, k].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
            ax[-1, k].set_xlabel('KL mode')
        hs = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
        hs += [Line2D([], [], color=S.GREY, lw=1.6, label='optimum, then curves of 3 coefficients'), Line2D([], [], color=S.GREY, ls=':', lw=1, label='optimum of each mode'), Line2D([], [], color=S.RED, lw=0.8, label='start of the curves')]
        fig.legend(handles=hs, loc='outside lower center', ncol=3, fontsize=9.5)
        fig.suptitle('Seeing 1.5″', fontsize=10.5)
        save(fig, f'{kind}_coeffs')

    fig, ax = S.fig_mm(200, 175, 3, 3, sharex=True, sharey=True)
    with open(f'{LS.OUT}/curves_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'N', 'wiener [nm]', 'leaky optimum [nm]', 'leaky curves [nm]', 'IIR2 optimum [nm]', 'IIR2 curves [nm]', 'leaky loss %', 'IIR2 loss %', 'IIR2 modes moved onto the curve'])
        for r, s in enumerate(LS.SEE):
            for j, v in enumerate(LS.WIND):
                Y = []
                for f in FLUX:
                    q = R[v, s, f]
                    wn, y = float(np.sqrt(q['wiener'])), [float(q[k]) for k in ('leaky|rms_opt', 'leaky|rms', 'iir2|rms_opt', 'iir2|rms')]
                    w.writerow([v, s, f, int(q['n']), *(f'{x:.2f}' for x in (wn, *y, 100 * (y[1] / y[0] - 1), 100 * (y[3] / y[2] - 1))), ' '.join(str(i + 1) for i in np.where(q['iir2|out'])[0])])
                    Y.append(np.array(y) / wn)
                Y, x = np.array(Y), ax[r, j]
                x.axhline(1, color='#D62728', ls=':', lw=1.6, label='Wiener bound')
                for i, (col, ls, t) in enumerate((('#8A8A8A', '--', 'Leaky, optimum of each mode'), ('#000000', '-', 'Leaky, curves'), ('#FF7F0E', '--', 'IIR2, optimum of each mode'), ('#2A78D6', '-', 'IIR2, curves'))):
                    x.plot(FLUX, Y[:, i], color=col, ls=ls, marker='o', ms=3.5, lw=1.6, label=t)
                x.set(xscale='log', ylim=(0.97, 1.5), title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
                x.set_xticks(FLUX, [f'{f:g}' for f in FLUX])
                x.xaxis.set_minor_locator(NullLocator())
                if j == 0:
                    x.set_ylabel('Residual / Wiener bound')
                if r == 2:
                    x.set_xlabel('Flux [e$^-$/ms/subap]')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=9.5)
    save(fig, 'residual')

    fig = per_mode({c: {'optimum of each mode': (':', R[c]['leaky|J_opt'], R[c]['iir2|J_opt']), 'curves': ('-', R[c]['leaky|J'], R[c]['iir2|J'])} for c in EXAMPLES}, R, True)
    save(fig, 'residual_per_mode')

    with open(f'{LS.OUT}/curves_parameters.csv', 'w') as fh:                      # the numbers of the curves, in the form of the docstring
        w, sg = csv.writer(fh), lambda x: 1 / (1 + np.exp(-x))
        w.writerow('V_eff,seeing,flux,N,leak_e,leak_k,leak_m0,p1_e,p1_k,p1_m0,p2_e,p2_k,p2_m0,zr_z0,zr_k,zr_m0,zi_max,zi_w,zi_m0'.split(','))
        for c in cs:
            a, t = R[c]['leaky|t'], R[c]['iir2|t']
            y = [sg(a[2]), KMAX * sg(a[1]), np.exp(a[0]), sg(t[2]), KMAX * sg(t[1]), np.exp(t[0]), 1.95 * sg(t[5]), KMAX * sg(t[4]), np.exp(t[3]), t[8], KMAX * sg(t[7]), np.exp(t[6]), np.exp(t[9]), np.exp(t[11]), np.exp(t[10])]
            w.writerow([*c, int(R[c]['n']), *(f'{x:.5g}' for x in y)])
    for k in ('leaky', 'iir2'):
        x = np.array([100 * (R[c][k + '|rms'] / R[c][k + '|rms_opt'] - 1) for c in cs])
        w = np.array([100 * (R[c][k + '|rms'] / np.sqrt(R[c]['wiener']) - 1) for c in cs])
        l = max((float(R[c][k + '|loss'].max()), int(R[c][k + '|loss'].argmax()) + 1, c) for c in cs)
        print(f'{k}: extra residual mean {x.mean():.2f}, max {x.max():.2f} % at {cs[int(x.argmax())]}; above Wiener {w.min():.1f}-{w.max():.1f} %; worst mode {l}')
        st = []
        for c in cs:                                                              # step at mode N against the scatter of the modes before it
            q, n = R[c], int(R[c]['n'])
            y = -q['leaky|a'][:, 1] if k == 'leaky' else 1 - quantities(q['iir2|b'], q['iir2|a'])['p2']
            st.append((abs(y[n] - y[n - 1]), np.abs(np.diff(y[9:n])).max(), np.abs(np.diff(y[n:])).max(), c))
        print('   step at N, largest step 10-N, largest above N:', *(np.round(max(x[i] for x in st), 3) for i in range(3)), 'at', max(st, key=lambda x: x[1])[3])


def spectra(v=20.0, s=1.5, f=50.0, *ms):
    ms, q = tuple(int(x) for x in ms) or (40, 130, 300), np.load(name(v, s, f))
    LS.spectra(v, s, f, modes=ms, og=q['iir2|og'], name='curves_spectra', ctrls={
        f'{t}, {l}': (col, ls, q[f'{k}|b{o}'], q[f'{k}|a{o}'])
        for k, t, col in (('leaky', 'Leaky', '#000000'), ('iir2', 'IIR2', '#2A78D6')) for l, ls, o in (('optimum', '--', '_opt'), ('curves', '-', ''))})


if __name__ == '__main__':
    LS.init()
    dict(run=run, plot=plot, spectra=spectra)[sys.argv[1]](*[float(x) for x in sys.argv[2:]])
