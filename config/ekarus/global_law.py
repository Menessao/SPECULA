"""
One smooth law of every coefficient of the leaky integrator and of the IIR2 for all the modes, winds, seeings and fluxes, with a stability margin.
Function of the mode of smooth_law.py: y = top / (1 + exp(-(c0 T0(u) + c1 T1(u) + ...))). Here every c is a polynomial of
x_V = ln(V / 14.14) / 0.3466, x_s = ln(seeing / 1.414) / 0.3466, x_f = ln(flux / 14.14) / 1.956 (each in [-1, 1] on the grid), fitted on the 36 conditions at once.

usage (config/ekarus, specula env, AO_DEVICE=cuda:N):
  python global_law.py fit KIND [ORDER FEATS]  # leaky | iir2: orders in the mode and in the condition
  python global_law.py plot                # coefficients, residuals, csv
  python global_law.py spectra V SEEING FLUX [MODES ...]
  python global_law.py formulas            # the law written out, global_formulas.md
  python global_law.py check [ORDER]       # conditions between the grid points
  python global_law.py compare             # 3 against 4 parameters along the modes
MARGIN=none in the environment: closed-loop stability only (files global_stab_*).
See CONTROLLER_LAWS.md for the whole chain and the current results.
Needs the files of trend_curves.py and smooth_law.py. Results: leaky_smooth/global_*
"""
import os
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
import smooth_law as SL

T, D, AR = I.T, I.D, np.arange(350)
STAB = os.environ.get('MARGIN') == 'none'                                         # closed-loop stability only, no limit on |RTF|
GM = dict(leaky=0.0, iir2=0.0) if STAB else dict(leaky=1.3, iir2=1.5)
SUF = '_stab' if STAB else ''                                                     # files global{SUF}_*


def lim(kind):
    """largest |RTF| allowed."""
    return np.inf if STAB else GM[kind] / (GM[kind] - 1)
FEATS = dict(lin=((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)))                    # powers of x_V, x_s, x_f
FEATS['quad_f'] = FEATS['lin'] + ((0, 0, 2), (1, 0, 1))
FEATS['quad'] = FEATS['quad_f'] + ((2, 0, 0), (0, 2, 0), (1, 1, 0), (0, 1, 1))
FEATS['one_f'] = ((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 1))         # seeing and flux through one variable, see phi
BETA = 0.65                                                                       # seeing x 2 acts like flux x 2^BETA (noise against turbulence)
BETWEEN = [(v, s, f) for v in (10., 12.5, 15., 17.5, 20.) for s in (1., 2.) for f in (4.5, 14., 20., 27., 38., 70.)]   # only the margin is imposed here
SUB = np.r_[0:30, 30:350:10]                                                      # modes of BETWEEN
TRY = [(n, k) for n in (3, 4) for k in FEATS]


def conds():
    return [c for v in LS.WIND for c in H.conds(v)]


def phi(cs, feats):
    if feats.startswith('one'):                                                    # x_f of flux * (seeing / 1.414)^BETA, no seeing term
        cs = [(v, 2 ** 0.5, f * (s / 2 ** 0.5) ** BETA) for v, s, f in cs]
    x = np.log(np.array(cs, float) / np.sqrt([200, 2, 200])) / np.log([2 ** 0.5, 2 ** 0.5, 50 ** 0.5])
    return np.stack([np.prod(x ** np.array(p), 1) for p in FEATS[feats]], 1)


def law(kind, th, feats, cs):
    """coefficient curves (condition, mode, quantity), before the sigmoid."""
    c = np.einsum('cj,jkq->ckq', phi(cs, feats), th)
    return np.einsum('mk,ckq->cmq', bk.n(SL.basis(th.shape[1])), c)


def stack(cs, kind):
    """condensed loops of all the conditions, one after the other; J0: optimum of each mode."""
    cell, Ks, J0 = {}, [], []
    for c in cs:
        z = np.load(TC.name(*c))
        cell.setdefault(c[0], None)
        if cell[c[0]] is None:
            cell = {c[0]: Q.Cell(LS.RM, LS.FS, c[0] / LS.V0)}
        Ks.append(I.Cond(cell[c[0]].loop(c[1], c[2], z[kind + '|og'])))
        J0.append(z[kind + '|J_opt'])
    K = Ks[0]
    for k in ('Sp', 'Xi', 'var_phi'):
        setattr(K, k, torch.cat([getattr(x, k) for x in Ks]))
    return K, T(np.array(J0))


def solve(K, kind, J0, A, x, ms, iters=80):
    """damped Newton with the exact Hessian (see smooth_law.solve); A: (condition x mode, parameter)."""
    nq, W = x.shape[1], (0.5 / J0.sum(1, keepdim=True) + 0.5 / J0 / 350).reshape(-1) / len(J0)
    W = torch.nn.functional.pad(W, (0, len(A) - len(W)))                          # rows of BETWEEN: no residual

    def ev(x, grad=True):
        with torch.set_grad_enabled(grad):
            r = (A @ x).detach().requires_grad_(grad)
            b, a = SL.to_ba(kind, r)
            c = K._poly(b) / K._poly(a)
            J, S = K.cost_F(c / (1 + c * K.Pd)), 1 / (1 + c * K.Pd)
            if not bool((K._cl_stable(b.detach(), a.detach()) & torch.isfinite(J)).all()):
                return np.inf, None, None
            v = (W * J).sum() - 1 + (SL.RHO * (torch.log(S.abs().amax(-1) / ms).clamp(min=0) ** 2).mean() if np.isfinite(ms) else 0) + 1e-7 * (r ** 2).mean()
            if not grad:
                return float(v), None, None
            g, = torch.autograd.grad(v, r, create_graph=True)
            h = torch.stack([torch.autograd.grad(g[:, i].sum(), r, retain_graph=i < nq - 1)[0] for i in range(nq)], -1)
        P, HH = A.shape[1], torch.zeros(A.shape[1], nq, A.shape[1], nq, dtype=A.dtype, device=D)
        for p in range(nq):
            for q in range(nq):
                HH[:, p, :, q] = A.mT @ (h[:, p, q, None] * A)
        return float(v.detach()), (A.mT @ g.detach()).reshape(-1), HH.reshape(P * nq, P * nq)

    (v, g, h), mu = ev(x), 1e-3
    if not np.isfinite(v):
        return x, v
    for _ in range(iters):
        e, V = torch.linalg.eigh((h + h.mT) / 2)
        for _ in range(12):
            d = -V @ ((V.mT @ g) / (e.abs() + mu * 1e-2 * e.abs().max()))
            y = x + (d * min(1.0, 2.0 / float(d.abs().max()))).reshape(x.shape)
            vy = ev(y, False)[0]
            if vy < v:
                break
            mu *= 5
        else:
            break
        dv, x, mu = v - vy, y, max(mu / 5, 1e-9)
        v, g, h = ev(x)
        if dv < 1e-6:
            break
    return x, v


def fname(kind):
    return f'{LS.OUT}/global{SUF}_{kind}.npz'


def fit(kind, *only):
    """only: ORDER FEATS of one version, started from the smaller ones already on disk."""
    cs, out, best = conds(), {}, {}
    if only and os.path.exists(fname(kind)):
        out = dict(np.load(fname(kind)))
        best = {(int(k.split('|')[0]), k.split('|')[1]): (np.inf, v) for k, v in out.items() if k.endswith('th')}
    K, J0 = stack(cs, kind)
    for k in ('Sp', 'Xi', 'var_phi'):
        x = getattr(K, k)
        setattr(K, k, torch.cat([x, x.new_zeros((len(BETWEEN) * len(SUB),) + x.shape[1:])]))
    zs = [np.load(SL.name(*c)) for c in cs]
    ms = lim(kind)
    f = np.array(cs)[:, 2]
    for n, k in [(int(only[0]), only[1])] if only else TRY:
        old = best.pop((n, k), None)
        t0, F = time.time(), phi(cs, k)
        A = T(np.concatenate([np.einsum('cj,mk->cmjk', p, B).reshape(len(p) * len(B), -1) for B in [bk.n(SL.basis(n))] for p, B in ((F, B), (phi(BETWEEN, k), B[SUB]))]))
        c0 = np.array([z[f'{kind}|{n}|{GM[kind]:g}|c'] for z in zs])
        S0 = [old[1]] if old else []                                               # refit of a version on disk: starts from it
        for w in () if old else (np.ones(len(cs)), np.where(f > 2, 1, 1e-2)):                       # separate fits; those at 2 e- are irregular (IIR2)
            S0.append(np.linalg.lstsq(F * w[:, None], c0.reshape(len(cs), -1) * w[:, None], rcond=None)[0].reshape(-1, n, c0.shape[2]))
        for (n1, k1), (_, y) in best.items():                                       # smaller laws of the same family
            if n1 <= n and set(FEATS[k1]) <= set(FEATS[k]):
                e = np.zeros((F.shape[1], n, y.shape[2]))
                e[[FEATS[k].index(p) for p in FEATS[k1]], :n1] = y
                S0.append(e)
        for s in S0:
            x = T(s.reshape(-1, s.shape[2]))
            for _ in range(80):
                if bool(K._cl_stable(*SL.to_ba(kind, A @ x)).all()):
                    break
                x[0, 0] -= 0.1
            x, val = solve(K, kind, J0, A, x, ms)
            if (n, k) not in best or val < best[n, k][0]:
                best[n, k] = val, bk.n(x).reshape(s.shape)
        val, th = best[n, k]
        t = ms                                                                      # the penalty lets a small excess: tighten its target
        for _ in range(4):
            b, a = SL.to_ba(kind, A @ T(th.reshape(-1, th.shape[2])))
            m = float((1 / (1 + K._poly(b) / K._poly(a) * K.Pd)).abs().max())
            if m <= ms * 1.002:
                break
            t *= ms / m * 0.999
            th = bk.n(solve(K, kind, J0, A, T(th.reshape(-1, th.shape[2])), t)[0]).reshape(th.shape)
        best[n, k] = val, th
        c = K._poly(b) / K._poly(a)
        l = 100 * (np.sqrt(bk.n(K.cost_F(c / (1 + c * K.Pd)))[:36 * 350].reshape(36, 350).sum(1) / bk.n(J0).sum(1)) - 1)
        out[f'{n}|{k}|th'], out[f'{n}|{k}|loss'] = th, l
        print(f'{kind} order {n}, {k} ({th.shape[0]} x {n} numbers per coefficient): extra residual mean {l.mean():.2f}, max {l.max():.2f} % at {cs[int(l.argmax())]}; by flux',
              *(f'{l[f == x].mean():.1f}' for x in TC.FLUX), f'; peak {m:.2f}, {len(S0)} starts, {time.time() - t0:.0f} s', flush=True)
        np.savez(fname(kind), **out)


CHOICE = dict(leaky=(3, 'one_f'), iir2=(4, 'one_f'))
KIND = (('leaky', 'Leaky', '#000000'), ('iir2', 'IIR2', '#2A78D6'))
LABEL = dict(leaky=('Gain', 'Leak'), iir2=('Gain $b_0$', 'Pole 1', 'Pole 2', 'Zeros, real part', 'Zeros, |imag. part|'))


def ctrl(kind, cs, choice=None):
    """b, a (condition, mode, coefficient) and the quantities plotted, any condition."""
    n, k = choice or CHOICE[kind]
    r = law(kind, np.load(fname(kind))[f'{n}|{k}|th'], k, cs)
    b, a = SL.to_ba(kind, T(r.reshape(-1, r.shape[2])))
    y = np.array(SL.TOP[kind]) / (1 + np.exp(-r))
    y[..., 1 if kind == 'leaky' else slice(1, 3)] = 1 - y[..., 1 if kind == 'leaky' else slice(1, 3)]
    return bk.n(b).reshape(len(cs), 350, -1), bk.n(a).reshape(len(cs), 350, -1), y


def plot():
    import csv
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    S, m, cs, FL = LS.S, AR + 1, conds(), TC.FLUX
    R, fmt = {c: np.load(TC.name(*c)) for c in cs}, FuncFormatter(lambda u, _: f'{u:g}')
    G, cell = {}, {v: None for v in LS.WIND}
    for kind, _, _ in KIND:
        b, a, y = ctrl(kind, cs)
        for i, c in enumerate(cs):
            if cell[c[0]] is None:
                cell[c[0]] = Q.Cell(LS.RM, LS.FS, c[0] / LS.V0)
            q = C.Controller(kind, b[i], a[i], AR)
            L = cell[c[0]].loop(c[1], c[2], R[c][kind + '|og'])
            G[kind, c] = dict(b=b[i], a=a[i], y=y[i], J=L.cost(q), rms=float(np.sqrt(Q.frozen(cell[c[0]], q, c[1], c[2]))), gm=SL.gain_margin(L, T(b[i]), T(a[i])).min(), ms=float(SL.peak(L, T(b[i]), T(a[i])).max()))

    def save(fig, n):
        for e in ('png', 'pdf'):
            fig.savefig(f'{LS.OUT}/global{SUF}_{n}.{e}')
        plt.close(fig)

    def optimum(kind, q):
        b, a = q[kind + '|b_opt'], q[kind + '|a_opt']
        if kind == 'leaky':
            return [b[:, 0], -a[:, 1]]
        (pm, ph), (zm, zh) = H.rts(a), H.rts(b)
        return [b[:, 0], pm + np.maximum(ph, 0), pm - np.maximum(ph, 0), zm, np.maximum(-zh, 0)]

    YL = dict(leaky=((0, 1.0), (-0.02, 1.02)), iir2=((0, 2.6), (0.4, 1.02), (-1.02, 1.02), (-0.1, 1.0), (-0.02, 0.8)))
    win = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
    for kind, _, _ in KIND:
        nq = len(LABEL[kind])
        fig, ax = S.fig_mm(230, 50 + 38 * nq, nq, len(FL), sharex=True, sharey='row')     # along the modes
        for c in cs:
            if c[1] == 1.5:
                for r, o in enumerate(optimum(kind, R[c])):
                    x = ax[r, FL.index(c[2])]
                    x.plot(m, o, color=LS.COL[c[0]], lw=0.7, ls=':', alpha=0.6, zorder=1)
                    x.plot(m, G[kind, c]['y'][:, r], color=LS.COL[c[0]], lw=1.6)
                    x.set(xscale='log', xlim=(1, 350), ylim=YL[kind][r])
                    x.xaxis.set_major_formatter(fmt)
        for k, f in enumerate(FL):
            ax[0, k].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
            ax[-1, k].set_xlabel('KL mode')
        for r, t in enumerate(LABEL[kind]):
            ax[r, 0].set_ylabel(t)
        fig.legend(handles=win + [Line2D([], [], color=S.GREY, lw=1.6, label='one law for all the conditions' + ('' if STAB else f', margin {GM[kind]:g}')), Line2D([], [], color=S.GREY, ls=':', lw=1, label='optimum of each mode')], loc='outside lower center', ncol=3, fontsize=9.5)
        fig.suptitle('Seeing 1.5″', fontsize=10.5)
        save(fig, f'{kind}_coeffs')

        ms, fl = (3, 30, 100, 300), np.geomspace(2, 100, 40)                             # along the conditions
        fig, ax = S.fig_mm(230, 50 + 38 * nq, nq, len(ms), sharex=True, sharey='row')
        for v in LS.WIND:
            for s, ls in zip(LS.SEE, ('--', '-', ':')):
                y = ctrl(kind, [(v, s, f) for f in fl])[2]
                for j, i in enumerate(ms):
                    for r in range(nq):
                        ax[r, j].plot(fl, y[:, i - 1, r], color=LS.COL[v], ls=ls, lw=1.4)
        for j, i in enumerate(ms):
            ax[0, j].set_title(f'KL mode {i}', fontsize=9.5)
            ax[-1, j].set_xlabel('Flux [e$^-$/ms/subap]')
            for r, t in enumerate(LABEL[kind]):
                ax[r, j].set(xscale='log', ylim=YL[kind][r])
                ax[r, j].set_xticks(FL, [f'{f:g}' for f in FL])
                ax[r, j].xaxis.set_minor_locator(NullLocator())
                ax[r, 0].set_ylabel(t)
        fig.legend(handles=win + [Line2D([], [], color=S.GREY, ls=l, lw=1.5, label=f'seeing {s:g}″') for s, l in zip(LS.SEE, ('--', '-', ':'))], loc='outside lower center', ncol=3, fontsize=9.5)
        save(fig, f'{kind}_vs_conditions')

    fig, ax = S.fig_mm(200, 180, 3, 3, sharex=True, sharey=True)
    for r, s in enumerate(LS.SEE):
        for j, v in enumerate(LS.WIND):
            x, wn = ax[r, j], np.array([np.sqrt(float(R[v, s, f]['wiener'])) for f in FL])
            x.axhline(1, color='#D62728', lw=1.2, label='Wiener bound')
            for kind, t, col in KIND:
                x.plot(FL, [float(R[v, s, f][kind + '|rms_opt']) for f in FL] / wn, color=col, ls=':', marker='o', ms=3, lw=1.5, label=f'{t}, optimum of each mode')
                x.plot(FL, [float(np.load(SL.name(v, s, f))[f'{kind}|4|{GM[kind]:g}|rms']) for f in FL] / wn, color=col, ls='--', marker='o', ms=3, lw=1.2, label=f'{t}, separate smooth laws' + ('' if STAB else f', margin {GM[kind]:g}'))
                x.plot(FL, [G[kind, (v, s, f)]['rms'] for f in FL] / wn, color=col, marker='o', ms=3, lw=1.6, label=f'{t}, one law' + ('' if STAB else f', margin {GM[kind]:g}'))
            x.set(xscale='log', title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
            x.set_xticks(FL, [f'{f:g}' for f in FL])
            x.xaxis.set_minor_locator(NullLocator())
            if j == 0:
                x.set_ylabel('Residual / Wiener bound')
            if r == 2:
                x.set_xlabel('Flux [e$^-$/ms/subap]')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=9)
    save(fig, 'residual')
    save(TC.per_mode({c: {'optimum of each mode': (':', R[c]['leaky|J_opt'], R[c]['iir2|J_opt']), 'one law': ('-', G['leaky', c]['J'], G['iir2', c]['J'])} for c in TC.EXAMPLES}, R), 'residual_per_mode')

    with open(f'{LS.OUT}/global{SUF}_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'controller', 'wiener [nm]', 'optimum [nm]', 'one law [nm]', 'loss vs optimum %', 'smallest gain margin', 'peak |RTF|'])
        for kind, _, _ in KIND:
            l = []
            for c in cs:
                g, o = G[kind, c], float(R[c][kind + '|rms_opt'])
                l.append(100 * (g['rms'] / o - 1))
                w.writerow([*c, kind, *(f'{x:.2f}' for x in (float(np.sqrt(R[c]['wiener'])), o, g['rms'], l[-1], g['gm'], g['ms']))])
            print(f'{kind} {CHOICE[kind]}: extra residual mean {np.mean(l):.2f}, max {max(l):.2f} % at {cs[int(np.argmax(l))]}; by flux', *(f'{np.mean([x for x, c in zip(l, cs) if c[2] == f]):.1f}' for f in FL),
                  f'; gain margin >= {min(G[kind, c]["gm"] for c in cs):.2f}, peak <= {max(G[kind, c]["ms"] for c in cs):.2f}; examples', *(f'{c}: {G[kind, c]["rms"]:.1f}' for c in TC.EXAMPLES))
    with open(f'{LS.OUT}/global{SUF}_parameters.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['controller', 'coefficient', 'top', 'power of x_V', 'power of x_s', 'power of x_f', *(f'c{i}' for i in range(max(n for n, _ in CHOICE.values())))])
        for kind, _, _ in KIND:
            n, k = CHOICE[kind]
            th = np.load(fname(kind))[f'{n}|{k}|th']
            for q, t in enumerate(SL.QS[kind]):
                for j, p in enumerate(FEATS[k]):
                    w.writerow([kind, t, SL.TOP[kind][q], *p, *(f'{x:.6g}' for x in th[j, :, q])])


def spectra(v=20.0, s=1.5, f=50.0, *ms):
    v, s, f = float(v), float(s), float(f)
    q, ct = np.load(TC.name(v, s, f)), {}
    for k, t, col in KIND:
        b, a, _ = ctrl(k, [(v, s, f)])
        ct[f'{t}, optimum'] = col, '--', q[k + '|b_opt'], q[k + '|a_opt']
        ct[f'{t}, one law'] = col, '-', b[0], a[0]
    LS.spectra(v, s, f, modes=tuple(int(float(x)) for x in ms) or (5, 40, 130, 300), og=q['iir2|og'], name=f'global{SUF}_spectra', ctrls=ct)


def formulas():
    """the law in use, written out: leaky_smooth/global{SUF}_formulas.md."""
    nm = dict(zip(('1', 'x_V', 'x_s', 'x_f'), ('1', 'x_V', 'x_s', 'x_f')))
    o = ['# EKARUS polynomial law of the controller coefficients', '', 'V 10-20 m/s, seeing 1-2", flux 2-100 e-/ms/subap, KL modes m = 1-350. `config/ekarus/global_law.py`, '
         + ('closed-loop stability only.' if STAB else f'stability margin {GM["leaky"]:g} (leaky), {GM["iir2"]:g} (IIR2): |RTF| <= GM / (GM - 1).'), '', '```',
         'y(m) = top / (1 + exp(-z(m)))', 'z(m) = c0 + c1 u + c2 (2u^2 - 1) + c3 (4u^3 - 3u)        u = 2 ln(m) / ln(350) - 1',
         'c_i  = sum over the terms of the tables of a_i,term * term', 'x_V = ln(V / 14.142) / 0.34657     x_s = ln(seeing / 1.4142) / 0.34657     x_f = ln(flux / 14.142) / 1.95601']
    if any(k.startswith('one') for _, k in CHOICE.values()):
        o.append(f'one_f laws: x_f of flux * (seeing / 1.4142)^{BETA:g} in place of flux, no x_s term (seeing x 2 acts like flux x {2 ** BETA:.2f})')
    o += ['', 'Leaky: C(z) = g / (1 - leak z^-1)', 'IIR2:  C(z) = b0 (1 - 2 x z^-1 + (x^2 + y^2) z^-2) / ((1 - p1 z^-1)(1 - p2 z^-1))     x, y: real and imaginary part of the zeros', '```']
    for kind, t, _ in KIND:
        n, k = CHOICE[kind]
        th, tm = np.load(fname(kind))[f'{n}|{k}|th'], [' '.join(f'{v}^{p}' if p > 1 else v for v, p in zip(('x_V', 'x_s', 'x_f'), q) if p) or '1' for q in FEATS[k]]
        for q, c in enumerate(SL.QS[kind]):
            o += ['', f'## {t}: {c}, top = {SL.TOP[kind][q]:g}', '', '| | ' + ' | '.join(tm) + ' |', '|---' * (len(tm) + 1) + '|']
            o += [f'| c{i} | ' + ' | '.join(f'{x:.3f}' for x in th[:, i, q]) + ' |' for i in range(n)]
    open(f'{LS.OUT}/global{SUF}_formulas.md', 'w').write('\n'.join(o) + '\n')


def check(order=None):
    """conditions never used in the fit: residual against the Wiener bound, compared with the grid conditions around them; margins on a dense grid (the
    margin depends on the controller and on the delay only)."""
    if order:
        CHOICE.update({k: (int(order), CHOICE[k][1]) for k in CHOICE})
    cell = {v: Q.Cell(LS.RM, LS.FS, v / LS.V0) for v in (10.0, 12.5, 15.0, 17.5, 20.0)}
    L = cell[15.0].loop(1.5, 50.0, np.load(TC.name(15.0, 1.5, 50.0))['iir2|og'])
    dense = [(v, s, f) for v in np.linspace(10, 20, 9) for s in np.linspace(1, 2, 7) for f in np.geomspace(2, 100, 13)]
    for kind, _, _ in KIND:
        b, a, _ = ctrl(kind, dense)
        p = [float(SL.peak(L, T(x), T(y)).max()) for x, y in zip(b, a)]
        st = all(bool(L._cl_stable(T(x), T(y)).all()) for x, y in zip(b, a))
        print(f'{kind}: {len(dense)} conditions, all stable {st}, largest peak {max(p):.2f} (limit {lim(kind):.2f}) at {np.round(dense[int(np.argmax(p))], 2)}')
    W = {}

    def ratio(kind, c):
        if c not in W:
            W[c] = Q.wiener(cell[c[0]], c[1], c[2])
        b, a, _ = ctrl(kind, [c])
        return np.sqrt(Q.frozen(cell[c[0]], C.Controller(kind, b[0], a[0], AR), c[1], c[2]) / W[c])
    for v, s, f in ((12.5, 1.25, 4.5), (17.5, 1.75, 4.5), (12.5, 1.75, 22.0), (17.5, 1.25, 22.0), (12.5, 1.25, 70.0), (17.5, 1.75, 70.0)):
        n = [(x, y, z) for x in (v - 2.5, v + 2.5) for y in (s - 0.25, s + 0.25) for z in ({4.5: (2.0, 10.0), 22.0: (10.0, 50.0), 70.0: (50.0, 100.0)}[f])]
        print((v, s, f), *(f'{k}: residual / Wiener {ratio(k, (v, s, f)):.3f}, grid conditions around {min(x := [ratio(k, c) for c in n]):.3f}-{max(x):.3f} (mean {np.mean(x):.3f})' for k, _, _ in KIND), flush=True)


def compare(orders=(3, 4), feats='quad_f'):
    """the same law with 3 and 4 parameters along the modes: curves along the modes and the conditions, loss."""
    import csv
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    S, m, cs, FL, STY = LS.S, AR + 1, conds(), TC.FLUX, dict(zip(orders, ('--', '-')))
    R, cell, loss = {c: np.load(TC.name(*c)) for c in cs}, {v: Q.Cell(LS.RM, LS.FS, v / LS.V0) for v in LS.WIND}, {}
    YL = dict(leaky=((0, 1.0), (-0.02, 1.02)), iir2=((0, 2.2), (0.4, 1.02), (-1.02, 1.02), (-0.02, 1.0), (-0.02, 0.8)))
    hs = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND] + [Line2D([], [], color=S.GREY, ls=STY[n], lw=1.6, label=f'{n} parameters along the modes') for n in orders]

    def save(fig, n):
        for e in ('png', 'pdf'):
            fig.savefig(f'{LS.OUT}/global_3vs4_{n}.{e}')
        plt.close(fig)

    for kind, _, _ in KIND:
        nq, ms, fl = len(LABEL[kind]), (3, 30, 100, 300), np.geomspace(2, 100, 40)
        fig, ax = S.fig_mm(230, 50 + 38 * nq, nq, len(FL), sharex=True, sharey='row')
        fg, bx = S.fig_mm(230, 50 + 38 * nq, nq, len(ms), sharex=True, sharey='row')
        for n in orders:
            b, a, y = ctrl(kind, cs, (n, feats))
            for i, c in enumerate(cs):
                loss[kind, n, c] = 100 * (float(np.sqrt(Q.frozen(cell[c[0]], C.Controller(kind, b[i], a[i], AR), c[1], c[2]))) / float(R[c][kind + '|rms_opt']) - 1)
                if c[1] == 1.5:
                    for r in range(nq):
                        ax[r, FL.index(c[2])].plot(m, y[i, :, r], color=LS.COL[c[0]], ls=STY[n], lw=1.4)
            for v in LS.WIND:
                y = ctrl(kind, [(v, 1.5, f) for f in fl], (n, feats))[2]
                for j, i in enumerate(ms):
                    for r in range(nq):
                        bx[r, j].plot(fl, y[:, i - 1, r], color=LS.COL[v], ls=STY[n], lw=1.4)
        for r in range(nq):
            for k in range(4):
                ax[r, k].set(xscale='log', xlim=(1, 350), ylim=YL[kind][r])
                ax[r, k].xaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
                bx[r, k].set(xscale='log', ylim=YL[kind][r])
                bx[r, k].set_xticks(FL, [f'{f:g}' for f in FL])
                bx[r, k].xaxis.set_minor_locator(NullLocator())
            ax[r, 0].set_ylabel(LABEL[kind][r])
            bx[r, 0].set_ylabel(LABEL[kind][r])
        for k in range(4):
            ax[0, k].set_title(f'{FL[k]:g} e$^-$/ms/subap', fontsize=9.5)
            bx[0, k].set_title(f'KL mode {ms[k]}', fontsize=9.5)
            ax[-1, k].set_xlabel('KL mode')
            bx[-1, k].set_xlabel('Flux [e$^-$/ms/subap]')
        for f, t in ((fig, 'coeffs'), (fg, 'vs_conditions')):
            f.legend(handles=hs, loc='outside lower center', ncol=3, fontsize=9.5)
            f.suptitle('Seeing 1.5″', fontsize=10.5)
            save(f, f'{kind}_{t}')
    fig, ax = S.fig_mm(200, 170, 3, 3, sharex=True, sharey=True)
    for r, s in enumerate(LS.SEE):
        for j, v in enumerate(LS.WIND):
            x = ax[r, j]
            for kind, t, col in KIND:
                for n in orders:
                    x.plot(FL, [loss[kind, n, (v, s, f)] for f in FL], color=col, ls=STY[n], marker='o', ms=3, lw=1.5, label=f'{t}, {n} parameters')
            x.set(xscale='log', title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
            x.set_xticks(FL, [f'{f:g}' for f in FL])
            x.xaxis.set_minor_locator(NullLocator())
            if j == 0:
                x.set_ylabel('Extra residual [%]')
            if r == 2:
                x.set_xlabel('Flux [e$^-$/ms/subap]')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=4, fontsize=9)
    ax[0, 0].set_ylim(0, 1.05 * max(loss.values()))
    save(fig, 'loss')
    with open(f'{LS.OUT}/global_3vs4.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', *(f'{t}, {n} parameters: loss vs optimum %' for _, t, _ in KIND for n in orders)])
        for c in cs:
            w.writerow([*c, *(f'{loss[k, n, c]:.2f}' for k, _, _ in KIND for n in orders)])
    for kind, _, _ in KIND:
        for n in orders:
            x = np.array([loss[kind, n, c] for c in cs])
            print(f'{kind} {n} parameters: loss mean {x.mean():.2f}, max {x.max():.2f} % at {cs[int(x.argmax())]}; by flux', *(f'{x[[c[2] == f for c in cs]].mean():.1f}' for f in FL), '; 20 m/s by flux', *(f'{x[[c[2] == f and c[0] == 20 for c in cs]].mean():.1f}' for f in FL))


if __name__ == '__main__':
    LS.init()
    dict(fit=fit, plot=plot, spectra=spectra, formulas=formulas, check=check, compare=compare)[sys.argv[1]](*sys.argv[2:])
