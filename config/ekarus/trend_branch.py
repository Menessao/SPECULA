"""
Leaky integrator and IIR2 kept on the trend of the low modes (no switch to the second minimum); conditions of iir2_free.py.

usage (config/ekarus, specula env, AO_DEVICE=cuda:N); needs the files of leaky_smooth.py, iir2_families.py (minima), iir2_free.py:
  python trend_branch.py leaky [WIND ...]  # leaky integrator
  python trend_branch.py iir2 V [FLUX ...]  # IIR2 profiles of one wind (~10 s per condition, 14 GB: one process per GPU)
  python trend_branch.py choose [WIND ...] # IIR2: law of p2, other coefficients per mode
  python trend_branch.py full V [FLUX ...] # then: both poles, zeros and gain on smooth curves (needs choose)
  python trend_branch.py plot              # coefficients, residuals, per-mode loss, csv
  python trend_branch.py spectra V SEEING FLUX [MODES ...]
Results: results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/trend_*

The cost of a mode is profiled along the coefficient that jumps (leaky: the leak, best gain for each value; IIR2: the second pole p2,
real, best b0, b1, b2, p1 for each value). Leaky: the branch of the low modes is followed, the leak never grows and is held where the
branch ends. IIR2: p2 on a law of 3 parameters (law()), tuned on the profiles;
then both poles, the zeros and the gain on smooth curves (21 numbers), tuned together on the residual (full(), CHOSEN).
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

T, D, AR, FLUX = I.T, I.D, np.arange(350), tuple(H.CUT)
X_L = np.r_[np.geomspace(1e-6, 0.1, 100), np.linspace(0.105, 1.95, 370)]          # 1 - leak
G = np.geomspace(0.01, 1.9, 260)


def leaky_profile(K):
    """J (1 - leak, mode) at the best stable gain, and that gain."""
    J, g, w = [], [], T(G)[:, None]
    for x in X_L:
        F = w / (1 - (1 - x) * K.z1)
        F = F / (1 + F * K.Pd)
        j = K.var_phi + (F.abs() ** 2) @ K.Sp.T - 2 * (F @ K.Xi.T.to(F.dtype)).real
        ok = K._cl_stable(w, T(np.tile([1, x - 1], (len(G), 1))))
        j = torch.where(ok[:, None], j, torch.inf)
        i = j.argmin(0).clamp(1, len(G) - 2)
        a, b, c = (j.gather(0, (i + k)[None])[0] for k in (-1, 0, 1))              # parabola in ln(gain)
        q = torch.nan_to_num(0.5 * (a - c) / (a - 2 * b + c), nan=0.0, posinf=0.0, neginf=0.0).clamp(-0.5, 0.5)
        ok = torch.isfinite(a + c) & (torch.maximum(a, c) < 1.2 * b)                  # not next to the stability limit
        q, a, c = (torch.where(ok, y, 0 * b) for y in (q, a, c))
        g.append(bk.n(T(G)[i] * (G[1] / G[0]) ** q))
        J.append(bk.n(b - 0.25 * (a - c) * q))
    J = np.array(J)
    return np.where(np.isfinite(J), J, np.inf), np.array(g)


def follow(J, x, x0, lim=1.0, win=0.12):
    """index along the profile, starting from the optimum of mode 1: local minimum closest to the last one, x (= 1 - leak) never
    decreasing; where the branch has no local minimum any more, x is held. lim: largest x."""
    n = int(np.searchsorted(x, lim + 1e-9))
    P = J[:n]
    pad = np.pad(P, ((1, 1), (0, 0)), constant_values=np.inf)
    loc = (P <= pad[:-2]) & (P <= pad[2:]) & np.isfinite(P)                       # x = lim counts when the cost still falls there
    k, held, cur = np.zeros(P.shape[1], int), np.zeros(P.shape[1], bool), x0
    for m in range(P.shape[1]):
        i = np.where(loc[:, m])[0]
        if m < 10:
            k[m] = P[:, m].argmin()
            cur = max(cur, x[k[m]])
            continue
        near = i[(x[i] >= cur - win) & (x[i] <= cur + win)]
        q = near[np.abs(x[near] - cur).argmin()] if len(near) else -1
        if q < 0 or x[q] < cur - 0.03:
            i = np.where(np.isfinite(P[:, m]) & (x >= cur - 1e-12))[0]                  # first allowed value that is stable
            k[m], held[m] = i[0], True
        else:
            k[m] = q
            cur = max(cur, x[q])
    return k, held


def isotonic(J):
    """least total residual with a leak that never grows with the mode (exact, dynamic programming)."""
    P = np.where(np.isfinite(J), J, 1e30)
    lev, back = P[:, 0].copy(), []
    for m in range(1, P.shape[1]):
        c = np.minimum.accumulate(lev)
        i = np.where(lev <= c, np.arange(len(lev)), 0)
        back.append(np.maximum.accumulate(i))
        lev = P[:, m] + c
    k = [int(lev.argmin())]
    for b in back[::-1]:
        k.append(int(b[k[-1]]))
    return np.array(k[::-1])


def name(kind, v, s, f):
    return f'{LS.OUT}/iir2_minima/trend_{kind}_V{v:g}_s{s:g}_f{f:g}.npz'


def leaky(*winds):
    tot = []
    for v in winds or LS.WIND:
        cell = Q.Cell(LS.RM, LS.FS, v / LS.V0)
        for c in H.conds(v):
            d = np.load(LS.fname(*c))
            K = I.Cond(cell.loop(c[1], c[2], d['mode|og']))
            J, g = leaky_profile(K)
            n1 = int(np.searchsorted(X_L, 1.0 + 1e-9))
            o, r = {}, {}
            sol = dict(trend=follow(J, X_L, 0.0, 1.0), iso=(isotonic(J[:n1]), np.zeros(350, bool)))
            run = lambda g, l: np.sqrt(Q.frozen(cell, LS.ctrl(g, l), c[1], c[2]))
            r['mode'] = run(d['mode|gain'], d['mode|leak'])
            for k, (i, h) in sol.items():
                gg, ll = g[i, AR], 1 - X_L[i]
                r[k] = run(gg, ll)
                o.update({f'{k}|gain': gg, f'{k}|leak': ll, f'{k}|held': h, f'{k}|loss': 100 * (np.sqrt(J[i, AR] / J[:n1].min(0)) - 1), f'{k}|rms': r[k]})
            np.savez(name('leaky', *c), rms_mode=r['mode'], og=d['mode|og'], **o)
            tot.append([100 * (r[k] / r['mode'] - 1) for k in sol])
            h = sol['trend'][1]
            print(*c, f'per mode {r["mode"]:.2f} nm; ' + ', '.join(f'{k} {r[k]:.2f} ({x:+.2f} %)' for k, x in zip(sol, tot[-1])),
                  f'worst mode {o["trend|loss"].max():.1f} % ({o["trend|loss"].argmax() + 1}); leak held on {h.sum()} modes, min leak {o["trend|leak"].min():.2f}', flush=True)
    x = np.array(tot)
    print('mean', x.mean(0).round(2), 'worst', x.max(0).round(2))


X_P = np.r_[np.geomspace(1e-4, 0.1, 14), np.linspace(0.14, 1.96, 40)]             # 1 - p2
_to_ba = I.to_ba


def to_ba(fam, th):
    """'p2fix': b0, b1, b2, logit p1, p2 (constant)."""
    if fam != 'p2fix':
        return _to_ba(fam, th)
    p1, p2 = C.RHO * torch.sigmoid(th[..., 3]), th[..., 4].detach()
    return th[..., :3], torch.stack([torch.ones_like(p1), -(p1 + p2), p1 * p2], -1)


I.to_ba = to_ba


def iir2_profile(K, lk, own):
    """J / W (1 - p2, mode), b, p1. lk: (gain, leak) of the leaky; own: (b, p1), optimum with two real poles. K.W: Wiener."""
    p2 = np.repeat(1 - X_P[:, None], 350, 1)
    st = lambda b, p1: np.concatenate([b, H.lg(np.clip(p1, 0.02, 1 - 1e-6))[..., None], p2[..., None]], -1)
    g, l = (np.broadcast_to(x, p2.shape) for x in lk)
    S0 = np.stack([st(np.stack([g, -g * p2, 0 * g], -1), l), st(np.broadcast_to(own[0], p2.shape + (3,)), np.broadcast_to(own[1], p2.shape))])
    th, J = I.newton(K, 'p2fix', T(S0), AR, 25, 1e-5, 20000)

    def best(th, J):
        J = torch.where(torch.isfinite(J), J, torch.inf)
        J = torch.where(torch.sigmoid(th[..., 3]) < th[..., 4] - 1e-9, torch.inf, J)      # p1 >= p2: every filter only once
        i = J.argmin(0)
        return th.gather(0, i[None, ..., None].expand(1, -1, -1, 5))[0], J.amin(0)

    th, J = best(th, J)
    for _ in range(2):                                                            # solutions handed over to the neighbours
        c = [th]
        for dx, dm in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y = th[torch.arange(len(X_P), device=D).add(dx).clamp(0, len(X_P) - 1)][:, torch.arange(350, device=D).add(dm).clamp(0, 349)].clone()
            y[..., 4] = th[..., 4]
            c.append(y)
        t1, J1 = I.newton(K, 'p2fix', torch.stack(c[1:]), AR, 8, 1e-5, 20000)
        th, J = best(torch.cat([th[None], t1]), torch.cat([J[None], J1]))
    return bk.n(J), bk.n(th[..., :3]), C.RHO / (1 + np.exp(-bk.n(th[..., 3])))


def iir2(v, *flux):
    """profiles of one wind (one process per wind and flux: they are independent)."""
    for v in (v,):
        cell = Q.Cell(LS.RM, LS.FS, v / LS.V0)
        for c in [c for c in H.conds(v) if not flux or c[2] in flux]:
            t0, (d, r, J0), lk = time.time(), H.load(*c), np.load(name('leaky', *c))
            K = I.Cond(cell.loop(c[1], c[2], d['og']))
            K.W = T(d['W'])
            k = np.where(r['fast'] < 0, r['best'], r['fast'])
            m, h = H.rts(d['a'][k, AR])
            J, b, p1 = iir2_profile(K, (lk['trend|gain'], lk['trend|leak']), (d['b'][k, AR], m + np.maximum(h, 0)))
            np.savez(name('iir2_profile', *c), J=J, b=b, p1=p1, best=J0, fast=np.where(r['fast'] < 0, np.nan, d['J'][r['fast'], AR]))
            q = 100 * (np.sqrt(J.min(0) / J0) - 1)
            e = 100 * (np.sqrt(J.min(0) / np.where(r['fast'] < 0, np.nan, d['J'][r['fast'], AR])) - 1)
            print(*c, f'best real poles vs any poles: total {100 * (np.sqrt((J.min(0) * d["W"]).sum() / (J0 * d["W"]).sum()) - 1):+.2f} %, worst mode {q.max():.1f} % ({q.argmax() + 1}); '
                  f'vs known real minima: max {np.nanmax(e):.2f} %; {time.time() - t0:.0f} s', flush=True)


def law(t, m=AR + 1):
    """1 - p2 = xe u / (1 + u), u = (m / m0)^q; t = (ln m0, ln q, logit(xe / 1.95)). p2 falls from 1 to 1 - xe, no jump."""
    u = np.exp(np.clip(np.exp(t[1]) * (np.log(m) - t[0]), -28, 28))
    return 1.95 / (1 + np.exp(-t[2])) * u / (1 + u)


def fit_law(J, best, n):
    """law with the least mean loss (variance / best variance) of the modes 1 ... n, read on the profiles."""
    R = np.where(np.isfinite(J), J, np.nan) / best
    R = np.minimum(np.nan_to_num(R, nan=1e3), 1e3)[:, :n]
    lx, M = np.log(X_P), np.arange(n)

    def f(t):
        x = np.interp(np.log(np.clip(law(t)[:n], X_P[0], X_P[-1])), lx, np.arange(len(X_P)))
        i = np.minimum(x.astype(int), len(X_P) - 2)
        return ((1 - x + i) * R[i, M] + (x - i) * R[i + 1, M]).mean() + 1e-4 * (t[1] - 0.7) ** 2 + 1e-5 * t[2] ** 2

    r = [minimize(f, (np.log(m0), np.log(q), e), method='Nelder-Mead', options=dict(maxiter=600, xatol=1e-3, fatol=1e-7)) for m0 in (15, 40, 100) for q in (1.5, 3) for e in (0, 1.5)]
    return min(r, key=lambda o: o.fun).x


NOWN = 9
EXAMPLES = ((15.0, 1.5, 50.0), (20.0, 1.5, 50.0), (20.0, 1.5, 2.0), (10.0, 1.5, 100.0))


def choose(*winds):
    """IIR2: two real poles, p2 on a law without jumps, b0, b1, b2, p1 of every mode optimised for that p2. The law is
    tuned only on the modes before the first jump of the optimum and extrapolated above. low: law on every mode; trend (CHOSEN): modes
    1-NOWN on their own optimum (KL 9 fits no smooth curve). Solutions without static gain (zero at z = 1) are excluded."""
    tot = []
    for v in winds or LS.WIND:
        cell = Q.Cell(LS.RM, LS.FS, v / LS.V0)
        for c in H.conds(v):
            (d, r, J0), q = H.load(*c), np.load(name('iir2_profile', *c))
            K = I.Cond(cell.loop(c[1], c[2], d['og']))
            K.W = T(d['W'])
            J, o, res = q['J'], {}, {}
            run = lambda b, a: np.sqrt(Q.frozen(cell, C.Controller('iir2', b, a, AR), c[1], c[2]))
            res['mode'] = run(d['b'][r['best'], AR], d['a'][r['best'], AR])
            im = np.maximum(-H.rts(d['a'][r['best'], AR])[1], 0)
            jump = int(np.where(im > 0.04)[0][0])                                   # modes before the first jump to the complex poles
            lk = np.load(name('leaky', *c))
            dc = lk['trend|gain'] / (1 - lk['trend|leak'])
            t = fit_law(J, J0, jump)
            for k in ('trend', 'low'):
                x = np.maximum(law(t), X_P[0])
                g = np.clip(np.abs(np.log(X_P)[:, None] - np.log(x)).argmin(0) + np.arange(-3, 4)[:, None], 0, len(X_P) - 1)
                S0 = np.concatenate([q['b'][g, AR], H.lg(np.clip(q['p1'][g, AR], 0.02, 1 - 1e-6))[..., None], np.broadcast_to((1 - x)[:, None], g.shape + (1,))], -1)
                th, J1 = I.newton(K, 'p2fix', T(S0), AR, 40)
                b, a = (bk.n(y) for y in to_ba('p2fix', th))
                J1 = np.where(np.isfinite(bk.n(J1)), bk.n(J1), np.inf)
                J2 = np.where(b.sum(-1) / a.sum(-1) > 0.3 * dc, J1, np.inf)
                bad = ~np.isfinite(J2.min(0))
                i = np.where(bad, J1.argmin(0), J2.argmin(0))
                b, a, Jk = b[i, AR], a[i, AR], J1[i, AR]
                if k == 'trend':
                    n = np.arange(NOWN)
                    b[n], a[n], Jk[n] = d['b'][r['best'][n], n], d['a'][r['best'][n], n], J0[n]
                res[k] = run(b, a)
                ls = lambda n0, n1: 100 * (np.sqrt((Jk * d['W'])[n0:n1].sum() / (J0 * d['W'])[n0:n1].sum()) - 1)
                o.update({f'{k}|b': b, f'{k}|a': a, f'{k}|law': np.r_[np.exp(t[:2]), 1.95 / (1 + np.exp(-t[2]))], f'{k}|loss': 100 * (np.sqrt(Jk / J0) - 1), f'{k}|rms': res[k], f'{k}|bands': [ls(0, 9), ls(9, 35), ls(35, 100), ls(100, 350)]})
            np.savez(name('iir2', *c), rms_mode=res['mode'], og=d['og'], jump=jump, **o)
            tot.append([100 * (res[k] / res['mode'] - 1) for k in ('trend', 'low')] + [*o['trend|bands'][1:]])
            l, w = o['trend|loss'], o['trend|law']
            print(*c, f'per mode {res["mode"]:.2f} nm; ' + ', '.join(f'{k} {res[k]:.2f} ({x:+.2f} %)' for k, x in zip(('trend', 'low'), tot[-1])),
                  f'bands 1-9, 10-35, 36-100, 101-350: {np.round(o["trend|bands"], 2)} %; worst mode {l.max():.1f} % ({l.argmax() + 1}); law m0 {w[0]:.1f} q {w[1]:.2f} end p2 {1 - w[2]:.2f}; {bad.sum()} modes without static gain; first jump {jump + 1}; min DC {(o["trend|b"].sum(1) / o["trend|a"].sum(1)).min():.3f}', flush=True)
    x = np.array(tot)
    print('trend, low, trend modes 10-35, 36-100, 101-350: mean', x.mean(0).round(2), 'worst', x.max(0).round(2))


def basis(n):
    x = 2 * np.log(AR + 1) / np.log(350) - 1                                      # ln(mode) on [-1, 1]
    return np.polynomial.legendre.legvander(x, n)


def curves(t, B):
    """complete law -> b, a. t: 3 numbers for 1 - p1 and 3 for 1 - p2 (law()), then the polynomials in ln(mode) of the mean of the zeros,
    of ln |imag. part| of the zeros (always a complex pair) and of ln b0."""
    n, lm = B.shape[1], torch.log(torch.arange(1, 351, device=D, dtype=B.dtype))
    lw = lambda q: 1.95 * torch.sigmoid(q[2]) * torch.sigmoid(torch.exp(q[1]) * (lm - q[0]))
    p1, p2 = 1 - lw(t[:3]), 1 - lw(t[3:6])
    zm, zi, lg = (B @ t[6 + i * n:6 + (i + 1) * n] for i in range(3))
    zz = zm ** 2 + torch.exp(2 * zi)                                              # product of the zeros
    b = torch.exp(lg)[:, None] * torch.stack([torch.ones_like(zm), -2 * zm, zz], -1)
    return b, torch.stack([torch.ones_like(p1), -(p1 + p2), p1 * p2], -1)


ORDER = 4


def fit_full(K, J0, tr, starts=None, n=ORDER):
    """complete law with the least 0.5 (total variance / optimum) + 0.5 (mean ratio of the modes); J0 in units of K.W. -> value, t.
    starts: other laws to start from (default: smoothed p2-law solution tr)."""
    B, W, J0 = T(basis(n)), K.W, T(J0)
    if starts is None:
        b, a = tr['low|b'], tr['low|a']
        (pm, ph), (zm, zh) = H.rts(a), H.rts(b)
        x1, lm = np.clip(1 - pm - np.maximum(ph, 0), 1e-5, 1.9), np.log(AR + 1)
        f1 = lambda t: 1.95 / (1 + np.exp(-t[2])) / (1 + np.exp(-np.exp(t[1]) * (lm - t[0])))
        q1 = min((minimize(lambda t: ((np.log(f1(t)) - np.log(x1)) ** 2).mean() + 1e-4 * (t ** 2).sum(), (np.log(m0), 0, -1), method='Nelder-Mead', options=dict(maxiter=500)) for m0 in (50, 300)), key=lambda o: o.fun).x
        l2 = tr['low|law']
        q2 = np.array([np.log(l2[0]), np.log(l2[1]), np.log(l2[2] / (1.95 - l2[2]))])
        pf = lambda y: np.linalg.lstsq(basis(n), y, rcond=None)[0]
        starts = [np.r_[q1, q2, pf(np.clip(zm, -0.5, 1)), pf(np.log(np.where(zh < -0.05, -zh, zi))), pf(np.log(np.maximum(b[:, 0], 1e-3)))] for zi in (0.15, 0.4)]

    def f(x):
        t = torch.tensor(x, dtype=bk.F64, device=D, requires_grad=True)
        b, a = curves(t, B)
        if not bool(K._cl_stable(b.detach(), a.detach()).all()):
            return 1e3, np.zeros(len(x))                                          # wall: the line search backs off
        c = K._poly(b) / K._poly(a)
        J, w = K.cost_F(c / (1 + c * K.Pd)), J0 * W
        v = 0.5 * J.sum() / w.sum() + 0.5 * (J / w).mean()
        v.backward()
        v, g = float(v.detach()), bk.n(t.grad)
        return (v, g) if np.isfinite(v) and np.isfinite(g).all() else (1e3, np.zeros(len(x)))

    best = None
    for x in starts:
        x, k = np.array(x, float), 6 + 2 * (n + 1)
        while f(x)[0] >= 1e3:                                                     # unstable start: lower the gain
            x[k] -= 0.05
        for _ in range(3):
            o = minimize(f, x, jac=True, method='L-BFGS-B', options=dict(maxiter=400, maxcor=30, ftol=1e-10, gtol=1e-7))
            x = o.x
        best = o if best is None or o.fun < best.fun else best
    return best.fun, best.x


def full(v, *flux):
    """IIR2 with BOTH poles, the zeros and the gain on smooth curves. law: modes 1-NOWN on their own optimum (CHOSEN); all: curves on every mode."""
    cell = Q.Cell(LS.RM, LS.FS, v / LS.V0)
    for f in flux or FLUX:
        cs, L = [(v, s, f) for s in LS.SEE], []
        for c in cs:
            d, r, J0 = H.load(*c)
            K = I.Cond(cell.loop(c[1], c[2], d['og']))
            K.W = T(d['W'])
            L.append([d, r, J0, K, *fit_full(K, J0, np.load(name('iir2', *c)))])
        for i, q in enumerate(L):                                                 # again from the laws of the other seeings
            q += fit_full(q[3], q[2], None, [L[j][5] for j in range(3) if j != i])
        for c, (d, r, J0, K, v0, x0, v1, x1) in zip(cs, L):
            x = x0 if v0 <= v1 else x1
            b, a = (bk.n(y) for y in curves(T(x), T(basis(ORDER))))
            m, own, o = np.arange(NOWN), (d['b'][r['best'], AR], d['a'][r['best'], AR]), dict(t=x, og=d['og'], J0=J0 * d['W'], W=d['W'])
            run = lambda b, a: np.sqrt(Q.frozen(cell, C.Controller('iir2', b, a, AR), c[1], c[2]))
            ref = run(*own)
            for k in ('law', 'all'):
                bb, aa = b.copy(), a.copy()
                if k == 'law':
                    bb[m], aa[m] = own[0][m], own[1][m]
                ct = K._poly(T(bb)) / K._poly(T(aa))
                J = bk.n(K.cost_F(ct / (1 + ct * K.Pd)))
                o.update({f'{k}|b': bb, f'{k}|a': aa, f'{k}|J': J, f'{k}|loss': 100 * (np.sqrt(J / o['J0']) - 1), f'{k}|rms': run(bb, aa)})
            np.savez(name('iir2full', *c), rms_mode=ref, **o)
            ls = lambda i, j: 100 * (np.sqrt(o['all|J'][i:j].sum() / o['J0'][i:j].sum()) - 1)
            l = o['law|loss']
            print(*c, f'per mode {ref:.2f} nm; law {o["law|rms"]:.2f} ({100 * (o["law|rms"] / ref - 1):+.2f} %), all {o["all|rms"]:.2f} ({100 * (o["all|rms"] / ref - 1):+.2f} %); '
                  f'curves on 1-9, 10-35, 36-100, 101-350: {ls(0, 9):.2f} {ls(9, 35):.2f} {ls(35, 100):.2f} {ls(100, 350):.2f} %; worst mode {l.max():.1f} % ({l.argmax() + 1}); objective {v0 - 1:.4f} -> {min(v0, v1) - 1:.4f}', flush=True)


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    S, m, cs = LS.S, AR + 1, [c for v in LS.WIND for c in H.conds(v)]
    Dl, Di = {c: np.load(name('leaky', *c)) for c in cs}, {c: np.load(name('iir2full', *c)) for c in cs}
    Rl, Ri = {c: np.load(LS.fname(*c)) for c in cs}, {}
    for c in cs:
        d, r, _ = H.load(*c)
        Ri[c] = d['b'][r['best'], AR], d['a'][r['best'], AR]
    fmt = FuncFormatter(lambda u, _: f'{u:g}')

    def poles(b, a):
        (pm, ph), (zm, zh) = H.rts(a), H.rts(b)
        return [[b[:, 0]], [pm + np.maximum(ph, 0)], [pm - np.maximum(ph, 0)], [np.maximum(-ph, 0)], [zm + np.maximum(zh, 0), zm - np.maximum(zh, 0)], [np.maximum(-zh, 0)]]

    lk = lambda g, l: [[g], [l]]
    labs = dict(leaky=(('Gain', (0, 1.25)), ('Leak', (-0.02, 1.02))),
                iir2=(('Gain $b_0$', (0, 2.5)), ('Pole 1, real part', (-0.02, 1.02)), ('Pole 2, real part', (-1.02, 1.02)), ('Poles, |imag. part|', (-0.01, 0.4)), ('Zeros, real part', (-1.5, 1.5)), ('Zeros, |imag. part|', (-0.02, 1))))
    for kind, new, old in (('leaky', lambda c, k: lk(Dl[c][k + '|gain'], Dl[c][k + '|leak']), lambda c: lk(Rl[c]['mode|gain'], Rl[c]['mode|leak'])),
                           ('iir2', lambda c, k: poles(Di[c][k + '|b'], Di[c][k + '|a']), lambda c: poles(*Ri[c]))):
        for rule in (('trend', 'iso') if kind == 'leaky' else ('law',)):
            lb = labs[kind]
            fig, ax = S.fig_mm(230, 50 + 38 * len(lb), len(lb), len(FLUX), sharex=True, sharey='row')
            for c in cs:
                if c[1] != 1.5:
                    continue
                k = FLUX.index(c[2])
                for r, (o, n) in enumerate(zip(old(c), new(c, rule))):
                    for y in o:
                        ax[r, k].plot(m, y, color=LS.COL[c[0]], lw=0.7, ls=':', alpha=0.6, zorder=1)
                    for y in n:
                        ax[r, k].plot(m, y, color=LS.COL[c[0]], lw=1.4)
            for k, f in enumerate(FLUX):
                for r, (lab, yl) in enumerate(lb):
                    x = ax[r, k]
                    x.set(xscale='log', xlim=(1, 350), **(dict(yscale='log') if yl is None else dict(ylim=yl)))
                    x.xaxis.set_major_formatter(fmt)
                    if k == 0:
                        x.set_ylabel(lab)
                ax[0, k].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
                ax[-1, k].set_xlabel('KL mode')
            hs = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
            hs += [Line2D([], [], color=S.GREY, lw=1.6, label={'trend': 'on the trend of the low modes', 'iso': 'leak never grows, least residual', 'law': f'smooth law (modes 1-{NOWN}: own optimum)'}[rule]), Line2D([], [], color=S.GREY, ls=':', lw=1, label='optimum of each mode')]
            fig.legend(handles=hs, loc='outside lower center', ncol=5, fontsize=9.5)
            fig.suptitle('Seeing 1.5″', fontsize=10.5)
            for e in ('png', 'pdf'):
                fig.savefig(f'{LS.OUT}/trend_{kind}_coeffs{"" if rule in ("trend", "law") else "_" + rule}.{e}')
            plt.close(fig)

    fig, ax = S.fig_mm(200, 175, 3, 3, sharex=True, sharey=True)
    with open(f'{LS.OUT}/trend_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'wiener [nm]'] + [f'{n} {k} [nm]' for n, z in (('leaky', ('trend', 'iso')), ('IIR2', ('law', 'law on all modes'))) for k in ('per mode', *z)]
                   + [f'{n} {k} loss %' for n, z in (('leaky', ('trend', 'iso')), ('IIR2', ('law', 'law on all modes'))) for k in z])
        for r, s in enumerate(LS.SEE):
            for j, v in enumerate(LS.WIND):
                Y = []
                for f in FLUX:
                    c = v, s, f
                    a, b, wn = Dl[c], Di[c], float(np.sqrt(Rl[c]['wiener']))
                    y = [float(q[k]) for q, z in ((a, ('trend', 'iso')), (b, ('law', 'all'))) for k in ('rms_mode', *(u + '|rms' for u in z))]
                    w.writerow([*c, f'{wn:.2f}', *(f'{x:.2f}' for x in y), *(f'{100 * (y[i] / y[i // 3 * 3] - 1):.2f}' for i in (1, 2, 4, 5))])
                    Y.append(np.array(y) / wn)
                Y = np.array(Y)
                x = ax[r, j]
                x.axhline(1, color='#D62728', ls=':', lw=1.6, label='Wiener bound')
                for i, col, ls, t in ((0, '#8A8A8A', '--', 'Leaky, optimum of each mode'), (1, '#000000', '-', 'Leaky, trend of the low modes'), (3, '#FF7F0E', '--', 'IIR2, optimum of each mode'), (4, '#2A78D6', '-', 'IIR2, smooth law')):
                    x.plot(FLUX, Y[:, i], color=col, ls=ls, marker='o', ms=3.5, lw=1.6, label=t)
                x.set(xscale='log', ylim=(0.97, 1.5), title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
                x.set_xticks(FLUX, [f'{f:g}' for f in FLUX])
                x.xaxis.set_minor_locator(NullLocator())
                if j == 0:
                    x.set_ylabel('Residual / Wiener bound')
                if r == 2:
                    x.set_xlabel('Flux [e$^-$/ms/subap]')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=9.5)
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/trend_residual.{e}')
    plt.close(fig)

    fig, ax = S.fig_mm(230, 110, 2, len(FLUX), sharex=True, sharey='row')
    for c in cs:
        if c[1] == 1.5:
            for r, q in enumerate((Dl[c]['trend|loss'], Di[c]['law|loss'])):
                ax[r, FLUX.index(c[2])].plot(m, q, color=LS.COL[c[0]], lw=1.1, label=f'$V_{{eff}}$ {c[0]:g} m/s')
    for k, f in enumerate(FLUX):
        ax[0, k].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
        ax[1, k].set(xlabel='KL mode', xscale='log', xlim=(1, 350))
        ax[1, k].xaxis.set_major_formatter(fmt)
    ax[0, 0].set_ylabel('Leaky: extra\nresidual per mode [%]')
    ax[1, 0].set_ylabel('IIR2: extra\nresidual per mode [%]')
    ax[0, 0].legend(fontsize=8.5, loc='upper left')
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/trend_loss_per_mode.{e}')
    plt.close(fig)

    fig, ax = S.fig_mm(200, 150, 2, 2, sharex=True)                               # residual of every mode, example cases
    for x, c in zip(ax.flat, EXAMPLES):
        q = Di[c]
        for y, col, ls, t in ((q['W'], '#D62728', ':', 'Wiener bound'), (q['J0'], '#FF7F0E', '--', 'IIR2, optimum of each mode'), (q['law|J'], '#2A78D6', '-', 'IIR2, smooth law')):
            x.plot(m, np.sqrt(y), color=col, ls=ls, lw=1.2, label=f'{t}: {np.sqrt(y.sum()):.1f} nm')
        x.set(xscale='log', yscale='log', xlim=(1, 350), title=f'$V_{{eff}}$ {c[0]:g} m/s, seeing {c[1]:g}″, {c[2]:g} e$^-$/ms/subap')
        x.xaxis.set_major_formatter(fmt)
        x.yaxis.set_major_formatter(fmt)
        x.yaxis.set_minor_formatter(fmt)
        x.legend(fontsize=8.5, loc='lower left')
    for x in ax[1]:
        x.set_xlabel('KL mode')
    for x in ax[:, 0]:
        x.set_ylabel('Residual per mode [nm rms]')
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/trend_iir2_residual_per_mode.{e}')
    plt.close(fig)
    for z, t in (('law', 'law'), ('all', 'law on modes 1-9 too')):
        x = np.array([100 * (Di[c][z + '|rms'] / Di[c]['rms_mode'] - 1) for c in cs])
        w = np.array([Di[c][z + '|rms'] / np.sqrt(Rl[c]['wiener']) - 1 for c in cs]) * 100
        print(f'IIR2 {t}: extra residual mean {x.mean():.2f}, max {x.max():.2f} % at {cs[int(x.argmax())]}; above Wiener {w.min():.1f}-{w.max():.1f} %')
    print('worst single mode', max((float(Di[c]['law|loss'].max()), int(Di[c]['law|loss'].argmax()) + 1, c) for c in cs))


def spectra(v=20.0, s=1.5, f=50.0, *ms):
    """LS.spectra of leaky and IIR2, trend vs optimum of each mode, same OG (figure per controller)."""
    ms, lk, q, (d, r, _), o = tuple(int(x) for x in ms) or (20, 130, 300), np.load(name('leaky', v, s, f)), np.load(name('iir2full', v, s, f)), H.load(v, s, f), np.load(LS.fname(v, s, f))
    co = lambda g, l: (lambda x: (x.b, x.a))(LS.ctrl(g, l))
    LS.spectra(v, s, f, modes=ms, og=o['mode|og'], name='trend_spectra_leaky', ctrls={
        'Leaky, optimum of this mode': ('#FF7F0E', '--', *co(o['mode|gain'], o['mode|leak'])), 'Leaky, trend of the low modes': ('#000000', '-', *co(lk['trend|gain'], lk['trend|leak']))})
    LS.spectra(v, s, f, modes=ms, og=d['og'], name='trend_spectra_iir2', ctrls={
        'IIR2, optimum of this mode': ('#FF7F0E', '--', d['b'][r['best'], AR], d['a'][r['best'], AR]), 'IIR2, smooth law': ('#2A78D6', '-', q['law|b'], q['law|a'])})


if __name__ == '__main__':
    LS.init()
    dict(leaky=leaky, iir2=iir2, choose=choose, full=full, plot=plot, spectra=spectra)[sys.argv[1]](*[float(x) for x in sys.argv[2:]])
