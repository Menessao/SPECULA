"""
Leaky integrator and IIR2 with every coefficient, gain included, on one smooth curve over all the modes, with a stability margin.
Conditions of trend_curves.py; needs its files (start of the fit, optimum of each mode).

usage (config/ekarus, specula env, AO_DEVICE=cuda:N):
  python smooth_law.py run V [FLUX [SEEING]]  # all the orders and margins
  python smooth_law.py plot                   # coefficients, residuals, cost of the margin, csv
  python smooth_law.py spectra V SEEING FLUX [MODES ...]
Results: results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/iir2_minima/smooth_V*_s*_f*.npz; smooth_*.png, pdf, csv

Law, the same function for every coefficient: y(mode) = top / (1 + exp(-(c0 T0(u) + c1 T1(u) + ...))), T: Chebyshev polynomials,
u = 2 ln(mode) / ln(350) - 1. leaky: gain, 1 - leak. IIR2: b0, 1 - pole 1, 1 - pole 2 (real poles), real and imaginary part of the zeros.
Fit: least 0.5 (total variance + mean over the modes of the variance), relative to the optimum of each mode.
Margin GM: peak of |RTF| = |1 / (1 + C P)| <= GM / (GM - 1) for every mode, so that the distance of the open loop from -1 is
>= 1 - 1 / GM: gain margin >= GM and phase margin >= 2 asin((1 - 1 / GM) / 2) (13, 19, 29 deg for 1.3, 1.5, 2).
"""
import sys
import time
import numpy as np
import torch
import _backend as bk
import ao_control as C
import sensitivity_ekarus as Q
import leaky_smooth as LS
import iir_smooth as I
import iir2_hybrid as H
import trend_curves as TC

T, D, AR = I.T, I.D, np.arange(350)
U = 2 * np.log(AR + 1) / np.log(350) - 1
TOP = dict(leaky=(1.5, 1.0), iir2=(3.0, 1.0, 1.95, 1.0, 1.0))
QS = dict(leaky=('gain', '1-leak'), iir2=('b0', '1-pole1', '1-pole2', 'Re(zero)', 'Im(zero)'))
ORDERS, GMS, RHO = (3, 4, 5), (0.0, 1.3, 1.5, 2.0), 300.0   # GM 0: no margin asked


CHOICE = (4, 1.3)                                         # parameters per coefficient, margin of the figures


def name(v, s, f):
    return f'{LS.OUT}/iir2_minima/smooth_V{v:g}_s{s:g}_f{f:g}.npz'


def basis(n):
    return T(np.polynomial.chebyshev.chebvander(U, n - 1))


def to_ba(kind, r):
    y = T(TOP[kind]) * torch.sigmoid(r)
    o = torch.ones_like(y[:, 0])
    if kind == 'leaky':
        return y[:, :1], torch.stack([o, y[:, 1] - 1], -1)
    g, p1, p2, zr, zi = y[:, 0], 1 - y[:, 1], 1 - y[:, 2], y[:, 3], y[:, 4]
    return g[:, None] * torch.stack([o, -2 * zr, zr ** 2 + zi ** 2], -1), torch.stack([o, -(p1 + p2), p1 * p2], -1)


def raw(kind, b, a):
    """inverse of to_ba (real poles, complex zeros)."""
    if kind == 'leaky':
        y = np.c_[b[:, 0], 1 + a[:, 1]]
    else:
        (m, h), (zm, zh) = H.rts(a), H.rts(b)
        h = np.maximum(h, 0)
        y = np.c_[b[:, 0], 1 - m - h, 1 - m + h, zm, np.maximum(-zh, 0)]
    y = np.clip(y / np.array(TOP[kind]), 1e-4, 1 - 1e-3)
    return np.log(y / (1 - y))


def peak(K, b, a):
    """max |RTF| of every mode."""
    return (1 / (1 + K._poly(b) / K._poly(a) * K.Pd)).abs().amax(-1)


def gain_margin(K, b, a):
    k = T(np.geomspace(1, 8, 800))
    ok = K._cl_stable(k[:, None, None] * b, a.expand((len(k),) + a.shape))
    return bk.n(k[(ok.to(torch.int64).cumprod(0).sum(0) - 1).clamp(min=0)])


def solve(K, kind, J0, B, c, ms, iters=60):
    """damped Newton on the coefficients c (order, quantity). The objective is a sum over the modes of phi(r), r = B c linear in c:
    the exact Hessian of every mode in r (a few backward passes) gives that of c."""
    n, J0 = c.shape[1], T(J0)

    def ev(c, grad=True):
        r = (B @ c).detach().requires_grad_(True)
        b, a = to_ba(kind, r)
        J = K.cost_F((k := K._poly(b) / K._poly(a)) / (1 + k * K.Pd))
        if not bool((K._cl_stable(b.detach(), a.detach()) & torch.isfinite(J)).all()):
            return np.inf, None, None
        v = (0.5 * J / J0.sum() + 0.5 * J / J0 / len(J0)).sum() - 1
        if ms:
            v = v + RHO * (torch.log(peak(K, b, a) / ms).clamp(min=0) ** 2).mean()
        v = v + 1e-7 * (r ** 2).mean()
        if not grad:
            return float(v.detach()), None, None
        g, = torch.autograd.grad(v, r, create_graph=True)
        h = torch.stack([torch.autograd.grad(g[:, i].sum(), r, retain_graph=True)[0] for i in range(n)], -1)
        return float(v.detach()), (B.mT @ g.detach()).reshape(-1), torch.einsum('mk,ml,mpq->kplq', B, B, h).reshape(c.numel(), c.numel())

    (v, g, h), mu = ev(c), 1e-3
    if not np.isfinite(v):
        return c, v
    for _ in range(iters):
        e, V = torch.linalg.eigh((h + h.mT) / 2)
        for _ in range(14):
            d = -V @ ((V.mT @ g) / (e.abs() + mu * 1e-2 * e.abs().max()))
            x = c + (d * min(1.0, 2.0 / float(d.abs().max()))).reshape(c.shape)
            vx = ev(x, False)[0]
            if vx < v:
                break
            mu *= 5
        else:
            break
        dv, c, mu = v - vx, x, max(mu / 5, 1e-9)
        v, g, h = ev(c)
        if dv < 1e-7:
            break
    return c, v


def lsq(kind, b, a, B):
    w = 1 / np.sqrt(AR + 1)[:, None]
    return T(np.linalg.lstsq(bk.n(B) * w, raw(kind, b, a) * w, rcond=None)[0])


def feasible(K, kind, B, c):
    """lowers the gain curve until every mode is stable."""
    for _ in range(60):
        if bool(K._cl_stable(*to_ba(kind, B @ c)).all()):
            return c
        c = c.clone()
        c[0, 0] -= 0.1
    return c


def run(v, flux=None, see=None):
    cell = Q.Cell(LS.RM, LS.FS, v / LS.V0)
    for c in [c for c in H.conds(v) if flux in (None, c[2]) and see in (None, c[1])]:
        t0, z, out = time.time(), np.load(TC.name(*c)), {}
        rms = lambda kind, b, a: float(np.sqrt(Q.frozen(cell, C.Controller(kind, b, a, AR), c[1], c[2])))
        for kind in ('leaky', 'iir2'):
            L = cell.loop(c[1], c[2], z[kind + '|og'])
            K, J0 = I.Cond(L), z[kind + '|J_opt']
            for k, t in (('opt', '_opt'), ('curves', '')):
                b, a = T(z[f'{kind}|b{t}']), T(z[f'{kind}|a{t}'])
                out.update({f'{kind}|{k}|ms': bk.n(peak(L, b, a)), f'{kind}|{k}|gm': gain_margin(L, b, a)})
            prev = {}
            for n in ORDERS:
                B, sol = basis(n), {}

                def fit(gm, x):
                    ms = t = gm / (gm - 1) if gm else 0
                    for _ in range(4):                                           # the penalty lets a small excess: tighten its target
                        x, val = solve(K, kind, J0, B, x, t)
                        if not ms or not np.isfinite(val) or (m := float(peak(L, *to_ba(kind, B @ x)).max())) <= ms * 1.002:
                            break
                        t *= ms / m * 0.999
                    b, a = to_ba(kind, B @ x)
                    J = K.cost_F((k := K._poly(b) / K._poly(a)) / (1 + k * K.Pd))
                    val = float((0.5 * J / T(J0).sum() + 0.5 * J / T(J0) / 350).sum()) - 1 if np.isfinite(val) else np.inf
                    if ms and float(peak(L, b, a).max()) > ms * 1.01:
                        val += 10                                                # margin not reached
                    if gm not in sol or val < sol[gm][0]:
                        sol[gm] = val, x

                S0 = [lsq(kind, z[kind + '|b' + t], z[kind + '|a' + t], B) for t in ('', '_opt')]
                for i, gm in enumerate(GMS):
                    st = S0 if i == 0 else [sol[GMS[i - 1]][1]] + ([S0[0]] if i == 1 else [])
                    if gm in prev:                                               # same margin, one parameter less
                        st = st + [torch.nn.functional.pad(prev[gm][1], (0, 0, 0, 1))]
                    for x in st:
                        fit(gm, feasible(K, kind, B, x))
                for i in range(len(GMS) - 2, -1, -1):
                    fit(GMS[i], sol[GMS[i + 1]][1])
                prev, msg = sol, []
                for gm, (val, x) in sol.items():
                    b, a = to_ba(kind, B @ x)
                    r = rms(kind, bk.n(b), bk.n(a))
                    J = K.cost_F((k := K._poly(b) / K._poly(a)) / (1 + k * K.Pd))
                    p, g = bk.n(peak(L, b, a)), gain_margin(L, b, a)
                    out.update({f'{kind}|{n}|{gm:g}|{q}': y for q, y in dict(c=bk.n(x), b=bk.n(b), a=bk.n(a), J=bk.n(J), ms=p, gm=g, rms=r).items()})
                    msg.append(f'GM {gm:g}: {100 * (r / float(z[kind + "|rms_opt"]) - 1):+.2f} % (peak {p.max():.2f}, gain margin {g.min():.2f})')
                print(*c, kind, n, 'parameters |', '; '.join(msg), f'| {time.time() - t0:.0f} s', flush=True)
            print(*c, kind, 'optimum / curves: smallest gain margin', *(f'{out[f"{kind}|{k}|gm"].min():.2f}' for k in ('opt', 'curves')), flush=True)
        np.savez(name(*c), **out)


def plot():
    import csv
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    S, m, cs, FL = LS.S, AR + 1, [c for v in LS.WIND for c in H.conds(v)], TC.FLUX
    R, Z, ch = {c: np.load(TC.name(*c)) for c in cs}, {c: np.load(name(*c)) for c in cs}, '{}|{}|{:g}|'.format('{}', *CHOICE)
    KIND = (('leaky', 'Leaky', '#000000'), ('iir2', 'IIR2', '#2A78D6'))
    lab = f'smooth law, margin {CHOICE[1]:g}'

    def save(fig, n):
        for e in ('png', 'pdf'):
            fig.savefig(f'{LS.OUT}/smooth_{n}.{e}')
        plt.close(fig)

    def rows(kind, b, a):
        if kind == 'leaky':
            return [[b[:, 0]], [-a[:, 1]]]
        (pm, ph), (zm, zh) = H.rts(a), H.rts(b)
        return [[b[:, 0]], [pm + np.maximum(ph, 0)], [pm - np.maximum(ph, 0)], [zm], [np.maximum(-zh, 0)]]

    def law(kind, c):                                                             # the curves themselves (the two poles may cross)
        y = np.array(TOP[kind]) / (1 + np.exp(-bk.n(basis(len(c))) @ c))
        return [[y[:, 0]], [1 - y[:, 1]]] + ([[1 - y[:, 2]], [y[:, 3]], [y[:, 4]]] if kind == 'iir2' else [])

    labs = dict(leaky=(('Gain', (0, 1.0)), ('Leak', (-0.02, 1.02))),
                iir2=(('Gain $b_0$', (0, 2.6)), ('Pole 1, real part', (0.4, 1.02)), ('Pole 2, real part', (-1.02, 1.02)), ('Zeros, real part', (-0.1, 1.0)), ('Zeros, |imag. part|', (-0.02, 0.8))))
    for kind, lb in labs.items():
        fig, ax = S.fig_mm(230, 50 + 38 * len(lb), len(lb), len(FL), sharex=True, sharey='row')
        for c in cs:
            if c[1] == 1.5:
                k, p = FL.index(c[2]), ch.format(kind)
                for r, (o, n) in enumerate(zip(rows(kind, R[c][kind + '|b_opt'], R[c][kind + '|a_opt']), law(kind, Z[c][p + 'c']))):
                    ax[r, k].plot(m, o[0], color=LS.COL[c[0]], lw=0.7, ls=':', alpha=0.6, zorder=1)
                    ax[r, k].plot(m, n[0], color=LS.COL[c[0]], lw=1.6)
        for k, f in enumerate(FL):
            for r, (t, yl) in enumerate(lb):
                ax[r, k].set(xscale='log', xlim=(1, 350), ylim=yl)
                ax[r, k].xaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
                if k == 0:
                    ax[r, k].set_ylabel(t)
            ax[0, k].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
            ax[-1, k].set_xlabel('KL mode')
        hs = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
        hs += [Line2D([], [], color=S.GREY, lw=1.6, label=f'{lab}, {CHOICE[0]} parameters per coefficient'), Line2D([], [], color=S.GREY, ls=':', lw=1, label='optimum of each mode')]
        fig.legend(handles=hs, loc='outside lower center', ncol=3, fontsize=9.5)
        fig.suptitle('Seeing 1.5″', fontsize=10.5)
        save(fig, f'{kind}_coeffs')

    fig, ax = S.fig_mm(200, 180, 3, 3, sharex=True, sharey=True)                  # total residual of every condition
    for r, s in enumerate(LS.SEE):
        for j, v in enumerate(LS.WIND):
            x = ax[r, j]
            x.axhline(1, color='#D62728', lw=1.2, label='Wiener bound')
            wn = [np.sqrt(float(R[v, s, f]['wiener'])) for f in FL]
            for kind, t, col in KIND:
                for l, ls, g in (('optimum of each mode', ':', lambda c: R[c][kind + '|rms_opt']), ('optimum, then curves', '--', lambda c: R[c][kind + '|rms']), (lab, '-', lambda c: Z[c][ch.format(kind) + 'rms'])):
                    x.plot(FL, [float(g((v, s, f))) / w for f, w in zip(FL, wn)], color=col, ls=ls, marker='o', ms=3, lw=1.5, label=f'{t}, {l}')
            x.set(xscale='log', title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
            x.set_xticks(FL, [f'{f:g}' for f in FL])
            x.xaxis.set_minor_locator(NullLocator())
            if j == 0:
                x.set_ylabel('Residual / Wiener bound')
            if r == 2:
                x.set_xlabel('Flux [e$^-$/ms/subap]')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=9)
    save(fig, 'residual')

    save(TC.per_mode({c: {'optimum of each mode': (':', R[c]['leaky|J_opt'], R[c]['iir2|J_opt']), lab: ('-', *(Z[c][ch.format(k) + 'J'] for k in ('leaky', 'iir2')))} for c in TC.EXAMPLES}, R), 'residual_per_mode')

    loss = lambda c, k, n, g: 100 * (float(Z[c][f'{k}|{n}|{g:g}|rms']) / float(R[c][k + '|rms_opt']) - 1)
    fig, ax = S.fig_mm(200, 85, 1, 2, sharey=True)                                # cost of the margin, mean of the winds and seeings
    for x, (kind, t, _) in zip(ax, KIND):
        for f, col in zip(FL, ('#9CC4F2', '#5598E7', '#2A78D6', '#0D366B')):
            Y = np.array([[loss(c, kind, CHOICE[0], g) for g in GMS] for c in cs if c[2] == f])
            x.fill_between(range(len(GMS)), Y.min(0), Y.max(0), color=col, alpha=0.15, lw=0)
            x.plot(range(len(GMS)), Y.mean(0), color=col, marker='o', ms=4, label=f'{f:g} e$^-$/ms/subap')
        x.set(title=t, xlabel='Gain margin asked')
        x.set_xticks(range(len(GMS)), ['none', *(f'{g:g}' for g in GMS[1:])])
    ax[0].set_ylabel('Extra residual vs optimum\nof each mode [%]')
    ax[0].legend(fontsize=8.5)
    save(fig, 'margin_cost')

    with open(f'{LS.OUT}/smooth_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'controller', 'parameters per coefficient', 'margin asked', 'wiener [nm]', 'optimum [nm]', 'curves [nm]', 'smooth [nm]', 'loss vs optimum %',
                    'gain margin optimum', 'gain margin curves', 'gain margin smooth', 'peak |RTF| smooth'])
        for c in cs:
            for k, _, _ in KIND:
                for n in ORDERS:
                    for g in GMS:
                        z, p = Z[c], f'{k}|{n}|{g:g}|'
                        w.writerow([*c, k, n, g or 'none', *(f'{float(x):.2f}' for x in (np.sqrt(R[c]['wiener']), R[c][k + '|rms_opt'], R[c][k + '|rms'], z[p + 'rms'], loss(c, k, n, g), z[k + '|opt|gm'].min(), z[k + '|curves|gm'].min(), z[p + 'gm'].min(), z[p + 'ms'].max()))])
    with open(f'{LS.OUT}/smooth_parameters.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff', 'seeing', 'flux', 'controller', 'margin asked', 'coefficient', 'top', *(f'c{i}' for i in range(CHOICE[0]))])
        for c in cs:
            for k, _, _ in KIND:
                for g in GMS:
                    for i, q in enumerate(QS[k]):
                        w.writerow([*c, k, g or 'none', q, TOP[k][i], *(f'{x:.6g}' for x in Z[c][f'{k}|{CHOICE[0]}|{g:g}|c'][:, i])])
    for k, _, _ in KIND:
        for n in ORDERS:
            for g in GMS:
                x, gm = np.array([loss(c, k, n, g) for c in cs]), np.array([Z[c][f'{k}|{n}|{g:g}|gm'].min() for c in cs])
                pk = max(Z[c][f'{k}|{n}|{g:g}|ms'].max() for c in cs)
                print(f'{k} {n} parameters, margin {g or "none"}: extra residual mean {x.mean():.2f}, max {x.max():.2f} % at {cs[int(x.argmax())]}; by flux', *(f'{x[[c[2] == f for c in cs]].mean():.1f}' for f in FL), f'; gain margin >= {gm.min():.2f}, peak <= {pk:.2f}')
        print(k, 'smallest gain margin: optimum', *(f'{min(Z[c][f"{k}|opt|gm"].min() for c in cs if c[2] == f):.2f}' for f in FL), '; curves', *(f'{min(Z[c][f"{k}|curves|gm"].min() for c in cs if c[2] == f):.2f}' for f in FL))


def spectra(v=20.0, s=1.5, f=50.0, *ms):
    q, z = np.load(TC.name(v, s, f)), np.load(name(v, s, f))
    p = '{}|%d|%g|' % CHOICE
    ct = {}
    for k, t, col in (('leaky', 'Leaky', '#000000'), ('iir2', 'IIR2', '#2A78D6')):
        ct[f'{t}, optimum'] = col, '--', q[k + '|b_opt'], q[k + '|a_opt']
        ct[f'{t}, smooth law'] = col, '-', z[p.format(k) + 'b'], z[p.format(k) + 'a']
    LS.spectra(v, s, f, modes=tuple(int(x) for x in ms) or (5, 40, 130, 300), og=q['iir2|og'], name='smooth_spectra', ctrls=ct)


if __name__ == '__main__':
    LS.init()
    dict(run=run, plot=plot, spectra=spectra)[sys.argv[1]](*[float(x) for x in sys.argv[2:]])
