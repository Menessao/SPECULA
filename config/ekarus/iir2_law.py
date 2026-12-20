"""
Smooth law along the KL modes for the DC gain, poles and zeros of the IIR2 controller (one condition; default: the middle case of
leaky_smooth.py, 15 m/s, 1.5", 50 e-/ms/subap40). Stability is the only constraint. Same loop model as leaky_smooth.py.

usage (config/ekarus, specula env, AO_DEVICE=cuda:N):  python iir2_law.py run | plot | spectra   [V SEEING FLUX]
  python iir2_law.py all K N      # every condition of leaky_smooth.py, part K of N (resumable)
  python iir2_law.py summary      # figures and iir2_law_summary.csv of all the conditions on disk
Results: results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/iir2_law_*

Structure fixed for every mode: two REAL poles p1, p2 and a complex-conjugate pair of zeros rho exp(+-i theta):
  C(z) = DC (1 - p1)(1 - p2) / (1 - 2 rho cos(theta) + rho^2) * (1 - 2 rho cos(theta) z^-1 + rho^2 z^-2) / ((1 - p1 z^-1)(1 - p2 z^-1))
The mode-by-mode optimum switches above mode ~110 to resonant complex poles (0.95 +- 0.1 i), which is why its coefficients jump; the
real-pole family exists at every mode, 0-4 % from that optimum. Laws, x = ln(mode): ln DC, logit p1, atanh p2, ln rho and
logit(theta / pi) have NC numbers each (NC <= 4: polynomial, NC > 4: cubic B-spline), tuned together on the TOTAL residual variance
(Newton, exact Hessian), not fitted to the mode-by-mode values. CHOSEN NC = 5, one knot at mode sqrt(350) = 18.7:
  y(x) = c0 + c1 x + c2 x^2 + c3 x^3 + c4 max(0, x - ln(350) / 2)^3         (c: iir2_law_*_coefficients.csv, law() evaluates it)
NC = 4 (plain cubic) loses 2.9 % on modes 1-9, NC = 5 0.8 %.
"""
import os
import csv
import sys
import time
import traceback
import numpy as np
import torch
from scipy.interpolate import BSpline
import _backend as bk
import ao_control as C
import eb_ekarus as E
import sensitivity_ekarus as Q
import leaky_smooth as LS
import iir_smooth as I

T, D, NCS, CHOSEN = I.T, I.D, (3, 4, 5, 7), 5
X = np.log(np.arange(350) + 1)
QN = ('ln DC', 'logit p1', 'atanh p2', 'ln rho', 'logit(theta/pi)')


def basis(nc):
    if nc <= 4:                                          # polynomial of degree nc - 1 (Bernstein basis)
        return BSpline.design_matrix(np.clip(X / X[-1], 0, 1 - 1e-12), np.r_[[0] * nc, [1] * nc], nc - 1).toarray()
    return BSpline.design_matrix(np.clip(X / X[-1], 0, 1 - 1e-12), np.r_[[0] * 3, np.linspace(0, 1, nc - 2), [1] * 3], 3).toarray()


def quantities(th):
    """DC, p1, p2, rho, theta."""
    return torch.exp(th[..., 0]), C.RHO * torch.sigmoid(th[..., 1]), C.RHO * torch.tanh(th[..., 2]), torch.exp(th[..., 3]), np.pi * torch.sigmoid(th[..., 4])


any_ba = I.to_ba


def to_ba(fam, th):
    if fam != 'law':
        return any_ba(fam, th)
    dc, p1, p2, rho, t = quantities(th)
    n1, n2 = -2 * rho * torch.cos(t), rho ** 2
    k = dc * (1 - p1) * (1 - p2) / (1 + n1 + n2)
    return torch.stack([k, k * n1, k * n2], -1), torch.stack([torch.ones_like(p1), -(p1 + p2), p1 * p2], -1)


I.to_ba = to_ba                                          # used by iir_smooth.cost / derivs / newton


def control(ba):
    b, a = (bk.n(x) for x in ba)
    return C.Controller('iir2', b, a, np.arange(E.NMODES))


def mode_by_mode(K):
    """global optimum of every mode, poles and zeros anywhere."""
    th0, fam0 = C._starts('iir2', 6, 1)
    b, a = (bk.n(x) for x in C._theta_to_ba('iir2', T(th0), torch.as_tensor(fam0, device=D)))
    J, B = np.full(E.NMODES, np.inf), [np.zeros((E.NMODES, 3)), np.zeros((E.NMODES, 3))]
    for m in np.array_split(np.arange(E.NMODES), 7):
        th, j = I.newton(K, 'any', T(I.from_ba('any', b, a))[:, None].expand(-1, len(m), -1).clone(), m, 40)
        i, ar = torch.nan_to_num(j, nan=torch.inf).argmin(0), torch.arange(len(m), device=D)
        for q, v in zip(B, to_ba('any', th[i, ar])):
            q[m] = bk.n(v)
        J[m] = bk.n(j[i, ar])
    return C.Controller('iir2', *B, np.arange(E.NMODES))


def newton(K, B, c, iters=150):
    """damped Newton on the (NC, 5) coefficients; cost sum J / sum Wiener."""
    sel, w = torch.arange(E.NMODES, device=D), K.W / K.W.sum()

    def ev(c):
        J, g, H = I.derivs(K, 'law', B @ c, sel)
        n = c.numel()
        return (float((J * w).sum()), torch.einsum('mi,mk->ik', B, g * w[:, None]).reshape(-1),
                torch.einsum('mi,mj,mkl->ikjl', B, B, H * w[:, None, None]).reshape(n, n))

    f, g, H = ev(c)
    mu, small = 1e-3, 0
    for _ in range(iters if np.isfinite(f) else 0):
        s = torch.diagonal(H).abs().clamp(min=1e-12).sqrt()
        A = H / s[:, None] / s
        if not bool(torch.isfinite(A).all()):            # keep the last finite-cost point
            print('  newton: non-finite Hessian, stopped at cost', round(f, 4), flush=True)
            break
        try:
            e, V = torch.linalg.eigh(A)
        except torch.linalg.LinAlgError:                 # the GPU solver can fail on ill-conditioned matrices
            print('  newton: GPU eigh failed, using the CPU', flush=True)
            e, V = (y.to(A.device) for y in torch.linalg.eigh(A.cpu()))
        x = c - ((V @ ((V.mT @ (g / s)) / (e.abs() + mu))) / s).reshape(c.shape)
        new = ev(x)
        if np.isfinite(new[0]) and new[0] < f:
            small = small + 1 if f - new[0] < 1e-7 else 0
            c, (f, g, H), mu = x, new, max(mu / 4, 1e-9)
            if small >= 4:
                break
        else:
            mu *= 5
            if mu > 1e7:
                break
    return c, f


def starts():
    """real-pole family read at a few modes of the mode-by-mode study; p2 with and without its dip below 0 near mode 100."""
    m = np.log([1, 3, 10, 20, 40, 70, 110, 175, 250, 350])
    lg = lambda x: np.log(np.array(x) / (1 - np.array(x)))
    dc = np.log([1400, 400, 89, 44, 20, 9.6, 6, 3.8, 1.9, 1.2])
    p1 = lg([0.995, 0.985, 0.955, 0.943, 0.93, 0.90, 0.88, 0.83, 0.76, 0.72])
    out = []
    for p2 in ([0.99, 0.965, 0.93, 0.83, 0.25, -0.28, -0.5, 0.2, 0.3, 0.1], [0.99, 0.965, 0.93, 0.83, 0.6, 0.5, 0.5, 0.5, 0.35, 0.2],
               [0.99, 0.965, 0.93, 0.8, 0.2, 0, 0, 0, 0, 0]):
        for z in ([0.70, 0.71, 0.72, 0.72, 0.69, 0.60, 0.45, 0.6, 0.66, 0.62], [0.70, 0.71, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.68, 0.65]):
            th = [0.36, 0.44, 0.51, 0.60, 0.80, 0.90, 0.80, 0.65, 0.75, 0.9]
            out.append(np.stack([np.interp(X, m, y) for y in (dc, p1, np.arctanh(p2), np.log(z), lg(np.array(th) / np.pi))], -1))
    return [T(y) for y in out]


def fit(K, pool):
    out, ar = {}, torch.arange(E.NMODES, device=D)
    for nc in NCS:
        B, r = T(basis(nc)), []
        for y in pool:
            c = torch.linalg.lstsq(B, y).solution
            for _ in range(60):                          # unstable start: lower the gain
                if bool(I.cost(K, 'law', B @ c, ar)[1].all()):
                    break
                c[:, 0] -= 0.05
            r.append(newton(K, B, c))
        r.sort(key=lambda x: x[1])
        out[nc], pool = r[0], pool + [B @ r[0][0]]
        print(f'  NC {nc}: cost / Wiener from each start', [round(x[1], 4) for x in r], flush=True)
    return out


def fname(v, s, f):
    return f'{LS.OUT}/iir2_law_V{v:g}_s{s:g}_f{f:g}.npz'


def run(v=15.0, s=1.5, flux=50.0):
    cell, t0 = Q.Cell(LS.RM, LS.FS, v / LS.V0), time.time()
    r2, sol = 1.15 * Q.wiener(cell, s, flux), None
    smooth = lambda n: control(to_ba('law', T(basis(n)) @ sol[n][0]))
    for it in range(12):
        og = Q.og_of(LS.RM, s, r2)
        L = cell.loop(s, flux, og)
        K = I.Cond(L)
        W = L.bound('siso')['J']
        K.W = T(W)
        sol = fit(K, starts() + near(v, s, flux)) if sol is None else {n: newton(K, T(basis(n)), c) for n, (c, _) in sol.items()}
        old, r2 = r2, float(L.cost(smooth(CHOSEN)).sum())
        if abs(r2 / old - 1) < 1e-4:
            break
    else:
        print('  OG fixed point not converged', v, s, flux)
    lk = np.load(LS.fname(v, s, flux))
    cs = dict(mode=mode_by_mode(K), leaky=LS.ctrl(lk['mono|gain'], lk['mono|leak']), **{f'nc{n}': smooth(n) for n in NCS})
    out, J0 = dict(og=og, W=W), None
    print(f'same OG for all; wiener {np.sqrt(W.sum()):.2f} nm; leaky at its own OG {np.sqrt(lk["mono|J"].sum()):.2f} nm')
    for k, q in cs.items():
        J = L.cost(q)
        J0 = J if J0 is None else J0
        ct = L._poly(T(q.b)) / L._poly(T(q.a))
        sm = 20 * np.log10(bk.n((1 / (1 + ct * L.Pd)).abs().amax(-1)).max())
        out.update({f'{k}|b': q.b, f'{k}|a': q.a, f'{k}|J': J})
        print(f'{k}: {np.sqrt(J.sum()):.2f} nm, max |S| {sm:.1f} dB, vs mode-by-mode IIR2: '
              + ', '.join(f'{n} {100 * (np.sqrt(J[i:j].sum() / J0[i:j].sum()) - 1):+.2f}%' for n, i, j in LS.BANDS)
              + f'; worst mode <= 35 {100 * (np.sqrt((J / J0)[:35].max()) - 1):+.1f}%', flush=True)
    for n in NCS:
        th = T(basis(n)) @ sol[n][0]
        out[f'nc{n}|q'] = np.stack([bk.n(x) for x in quantities(th)], 1)
        print(f'NC {n}, modes 1 3 10 20 40 70 110 175 250 350:')
        for name, y in zip(('DC', 'p1', 'p2', 'rho', 'theta'), out[f'nc{n}|q'].T):
            print(f'   {name:6s}', *(f'{y[i - 1]:.4g}' for i in (1, 3, 10, 20, 40, 70, 110, 175, 250, 350)))
    B = bk.n(T(basis(CHOSEN)) @ sol[CHOSEN][0])
    out['law'] = np.linalg.lstsq(terms(X), B, rcond=None)[0].T           # (5 quantities, 5 numbers), exact change of basis
    q = law(np.arange(E.NMODES) + 1, out['law'])
    J = L.cost(C.Controller('iir2', *ba(*q), np.arange(E.NMODES)))
    print(f'closed formula: {np.sqrt(J.sum()):.4f} nm')
    with open(fname(v, s, flux)[:-4] + '_coefficients.csv', 'w') as fh:
        fh.write('quantity,c0,c1,c2,c3,c4\n' + ''.join(f'{n},' + ','.join(f'{x:.8g}' for x in c) + '\n' for n, c in zip(QN, out['law'])))
    b, a = ba(*q)
    np.savetxt(fname(v, s, flux)[:-4] + '_per_mode.csv', np.c_[np.arange(E.NMODES) + 1, np.stack(q, 1), b, a[:, 1:], og], delimiter=',', comments='',
               fmt='%.9g', header='mode,DC,p1,p2,rho,theta,b0,b1,b2,a1,a2,og')
    np.savez(fname(v, s, flux)[:-4] + '.tmp.npz', **out)
    os.replace(fname(v, s, flux)[:-4] + '.tmp.npz', fname(v, s, flux))
    print(f'{it + 1} OG iterations, {time.time() - t0:.0f} s')


def terms(x):
    return np.stack([x ** 0, x, x ** 2, x ** 3, np.maximum(0, x - X[-1] / 2) ** 3], -1)


def law(m, c):
    """DC, p1, p2, rho, theta of modes m (from 1), c (5, 5) = iir2_law_*_coefficients.csv."""
    y, sg = terms(np.log(m)) @ c.T, lambda u: 1 / (1 + np.exp(-u))
    return np.exp(y[:, 0]), sg(y[:, 1]), np.tanh(y[:, 2]), np.exp(y[:, 3]), np.pi * sg(y[:, 4])


def ba(dc, p1, p2, rho, t):
    n1, n2 = -2 * rho * np.cos(t), rho ** 2
    return (dc * (1 - p1) * (1 - p2) / (1 + n1 + n2))[:, None] * np.stack([np.ones_like(n1), n1, n2], 1), np.stack([np.ones_like(p1), -(p1 + p2), p1 * p2], 1)


def plot(v=15.0, s=1.5, flux=50.0):
    """DC gain, poles and zeros: law and mode-by-mode optimum."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    S, d, m = LS.S, np.load(fname(v, s, flux)), np.arange(E.NMODES) + 1
    dc, p1, p2, rho, t = law(m, d['law'])
    b, a = d['mode|b'], d['mode|a']
    P, Z = (np.array([sorted(np.roots(x), key=lambda z: (z.real, z.imag)) for x in y]) for y in (a, b))
    fig, ax = S.fig_mm(190, 110, 2, 3, sharex=True)
    G, BL, OR = '#B8BCC4', '#2A78D6', '#EB6834'
    ax[0, 0].plot(m, b.sum(1) / a.sum(1), color=G, lw=0.9, label='optimum of each mode')
    ax[0, 0].plot(m, dc, color=BL, lw=2, label='smooth law')
    ax[0, 0].set(yscale='log', title='DC gain')
    ax[0, 0].legend(loc='lower left', fontsize=9)
    for c, (R, t1) in enumerate(((P, 'Poles'), (Z, 'Zeros')), 1):
        for r, (part, t2) in enumerate(((np.real, 'real part'), (np.imag, 'imaginary part'))):
            for k in (0, 1):
                ax[r, c].plot(m, part(R[:, k]), color=G, lw=0.9)
            ax[r, c].set(title=f'{t1}, {t2}', ylim=(-1.05, 1.05))
    ax[0, 1].plot(m, p1, color=BL, lw=2, label='$p_1$')
    ax[0, 1].plot(m, p2, color=OR, lw=2, label='$p_2$')
    ax[0, 1].legend(loc='lower left', fontsize=9)
    ax[1, 1].plot(m, 0 * m, color=BL, lw=2)
    ax[0, 2].plot(m, rho * np.cos(t), color=BL, lw=2)
    for g in (1, -1):
        ax[1, 2].plot(m, g * rho * np.sin(t), color=BL, lw=2)
    J = {k: np.sqrt(d[k + '|J']) for k in ('leaky', 'mode', f'nc{CHOSEN}')}
    w = np.sqrt(d['W'])
    for k, c, l in (('leaky', '#000000', 'leaky, smooth'), ('mode', G, 'IIR2, each mode'), (f'nc{CHOSEN}', BL, 'IIR2, law')):
        ax[1, 0].plot(m, J[k] / w, color=c, lw=1 if k == 'mode' else 1.6, label=l, zorder=3 if k == 'mode' else 2)
    ax[1, 0].set(title='Residual / Wiener bound', ylim=(0.9, 2.7))
    ax[1, 0].legend(loc='upper right', fontsize=9)
    for x in ax.flat:
        x.set(xscale='log', xlim=(1, E.NMODES))
        x.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    for x in ax[1]:
        x.set_xlabel('KL mode')
    fig.suptitle(f'IIR2, {flux:g} e$^-$/ms/subap, seeing {s:g}″, $V_{{eff}}$ {v:g} m/s', fontsize=11)
    fig.savefig(fname(v, s, flux)[:-4] + '.png')
    fig.savefig(fname(v, s, flux)[:-4] + '.pdf')


def spectra(v=15.0, s=1.5, flux=50.0):
    """figure of leaky_smooth.spectra with the chosen leaky and the IIR2 law, both at the OG of the IIR2 loop."""
    d = np.load(fname(v, s, flux))
    LS.spectra(v, s, flux, og=d['og'], name='spectra_leaky_iir2', ctrls={
        'Leaky, smooth': ('#000000', '-', d['leaky|b'], d['leaky|a']),
        'IIR2, smooth law': ('#EB6834', '-', *ba(*law(np.arange(E.NMODES) + 1, d['law'])))})


def near(v, s, f, n=3):
    """laws of the nearest conditions already solved, as extra starts."""
    c = [(abs(np.log(a / v)) + abs(np.log(b / s)) + abs(np.log(g / f)), a, b, g) for a in LS.WIND for b in LS.SEE for g in LS.FLUX
         if os.path.exists(fname(a, b, g)) and (a, b, g) != (v, s, f)]
    return [T(terms(X) @ np.load(fname(*q[1:]))['law'].T) for q in sorted(c)[:n]]


def run_all(k=0, n=1):
    c = [(v, s, f) for v in (15.0, 20.0, 10.0) for f in (50.0, 20.0, 100.0, 10.0, 200.0, 2.0) for s in (1.5, 1.0, 2.0)]
    for q in c[int(k)::int(n)]:
        if os.path.exists(fname(*q)):
            continue
        print('=== V {:g} m/s, seeing {:g}, flux {:g}'.format(*q), flush=True)
        try:
            run(*q)
        except Exception:                                # the other conditions go on; rerun 'all' to retry
            traceback.print_exc()
        torch.cuda.empty_cache()


def summary():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    S, m = LS.S, np.arange(E.NMODES) + 1
    R = {(v, s, f): dict(np.load(fname(v, s, f))) for v in LS.WIND for s in LS.SEE for f in LS.FLUX if os.path.exists(fname(v, s, f))}
    print(len(R), 'of 54 conditions; missing', [(v, s, f) for v in LS.WIND for s in LS.SEE for f in LS.FLUX if (v, s, f) not in R])
    hs = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
    hs += [Line2D([], [], color=S.GREY, ls=LS.LS[s], lw=1.5, label=f'seeing {s:g}″') for s in LS.SEE]
    for n, lab, fun, kw in (('dc', 'DC gain', lambda q: q[0], dict(yscale='log')), ('p1', 'Pole $p_1$', lambda q: q[1], dict(ylim=(0, 1.02))),
                            ('p2', 'Pole $p_2$', lambda q: q[2], dict(ylim=(-1.02, 1.02))),
                            ('zero_re', 'Zeros, real part', lambda q: q[3] * np.cos(q[4]), dict(ylim=(-1.02, 1.02))),
                            ('zero_im', 'Zeros, |imaginary part|', lambda q: q[3] * np.sin(q[4]), dict(ylim=(0, 1.02)))):
        fig, ax = S.fig_mm(190, 120, 2, 3, sharex=True, sharey=True)
        for a, f in zip(ax.flat, LS.FLUX):
            for (v, s, g), d in R.items():
                if g == f:
                    a.plot(m, fun(law(m, d['law'])), color=LS.COL[v], ls=LS.LS[s], lw=1.5)
            a.set(xscale='log', xlim=(1, E.NMODES), title=f'{f:g} e$^-$/ms/subap', **kw)
            a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
        for a in ax[:, 0]:
            a.set_ylabel(lab)
        for a in ax[1]:
            a.set_xlabel('KL mode')
        fig.legend(handles=hs, loc='outside lower center', ncol=6, fontsize=9.5)
        for e in ('png', 'pdf'):
            fig.savefig(f'{LS.OUT}/iir2_law_all_{n}.{e}')
        plt.close(fig)
    with open(f'{LS.OUT}/iir2_law_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'wiener [nm]', 'iir2 mode by mode [nm]', 'iir2 law [nm]', 'leaky smooth, own OG [nm]']
                   + [f'extra % modes {b[0]}' for b in LS.BANDS] + ['worst mode <= 35 [%]'] + [f'{n} {c}' for n in QN for c in ('c0', 'c1', 'c2', 'c3', 'c4')])
        tot = []
        for (v, s, f), d in R.items():
            J, J0 = d[f'nc{CHOSEN}|J'], d['mode|J']
            x = [100 * (np.sqrt(J[i:j].sum() / J0[i:j].sum()) - 1) for _, i, j in LS.BANDS]
            tot.append((x[-1], x[0], x[1], v, s, f))
            w.writerow([v, s, f, *(f'{np.sqrt(y.sum()):.2f}' for y in (d['W'], J0, J, np.load(LS.fname(v, s, f))['mono|J'])), *(f'{y:.2f}' for y in x),
                        f'{100 * (np.sqrt((J / J0)[:35].max()) - 1):.2f}', *(f'{y:.8g}' for y in d['law'].ravel())])
    for i, n in enumerate(('total', 'modes 1-9', 'modes 10-35')):
        b = max(tot, key=lambda t: t[i])
        print(f'extra residual vs mode by mode, {n}: mean {np.mean([t[i] for t in tot]):.2f} %, worst {b[i]:.2f} % at V, seeing, flux {b[3:]}')


if __name__ == '__main__':
    LS.init()
    dict(run=run, plot=plot, spectra=spectra, all=run_all, summary=summary)[sys.argv[1]](*[float(x) for x in sys.argv[2:]])
