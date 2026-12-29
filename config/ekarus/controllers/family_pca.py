"""
Leaky integrator and IIR2 optimised mode by mode inside one family of solutions, then compressed with a PCA over the conditions (see CONTROLLER_LAWS.md).

usage (config/ekarus/controllers, specula env, AO_DEVICE=cuda:N), after controller_laws.py run and fit:
  python family_pca.py trend KIND          # leaky | iir2: one smooth trend over modes and conditions, never turning back (the family)
  python family_pca.py spikes KIND         # every mode at its own optimum next to the trend: free up to mode 20, held to it above mode 40
  python family_pca.py pca KIND [K ...]    # K components (default COMPS); components over the conditions, polynomial fit of their scores, mean and components refined mode by mode
  python family_pca.py plot                # curves, components, scores, residuals, csv
  python family_pca.py check               # stability and margin on all of O.DENSE, residual between the grid points
  python family_pca.py laws.fit KIND + trend KIND + ...   # several steps in one process, laws.*: those of controller_laws.py (run_laws.sh)
  python family_pca.py spectra [V SEEING FLUX]   # optimum, polynomial law and PCA, one figure per controller
MARGIN=none in the environment: closed-loop stability only (files family_stab_*, with the MARGIN=none polynomial law). Results: controller_laws/family*

Family: logits r of the law parametrisation (controller_laws.py), started from the polynomial law. trend: mean over the modes of the relative variance
+ LAM * integral of (d2 r / dx2)^2 dx (x = ln mode: any straight trend in ln(mode) is free) + MONO * integral of the slope against O.SIGN (leak, poles and real
part of the zeros only fall with the mode: without it the curves pass from one solution to the other near mode 100 at 15-20 m/s and high flux)
+ ETA (r - quadratic fit over the conditions)^2, 3 rounds. spikes: no coupling of the modes, pull anchor() to the trend.
PCA in the metric of the residual (Hessian of each mode); scores = polynomials of the features PICK (FEATS); leaky: score coefficients refined with
the margin at MDENSE; then mean and components of every mode refined alone at fixed scores (margin on MARG).
"""
import sys
import csv
import time
import numpy as np
import torch
from functools import lru_cache
from scipy.linalg import solveh_banded
import controller_laws as O                                                     # first: path of the modules of config/ekarus
import ekarus_setup as EK                    # first: puts config/saeb_core on the path, ekarus defaults
import _backend as bk
T, D, AR, NM = O.T, O.D, O.AR, O.NM

X = np.log(AR + 1)
RHO = 300.0
LAM = dict(leaky=1e-2, iir2=1e-3)                                                # coupling of the modes in trend
MONO, ETA = 100.0, 0.01                                                           # weight of the reversed slope; pull to the trend of the conditions
PICK = dict(leaky='quad_f', iir2='quad')                                             # features of the scores
COMPS = dict(leaky=(2,), iir2=(3, 2))                                # components: the first is the default, the others are compared
ROUNDS = dict(leaky=0, iir2=3)                                       # pca: fits of the scores and of the components in turn
MDENSE = [(v, s, f) for v in O.DENSE_V for s in (1.0, 1.5, 2.0) for f in np.geomspace(2, 100, 9)]   # margin only
MARG = [c for c in MDENSE if c[1] != 1.5]
SUB = np.r_[0:30:2, 30:100:5, 100:NM:20, NM - 1]


def fname(t, kind):
    return f'{O.OUT}/family{O.SUF}_{t}{kind}.npz'                                # t: trend_, '' (spikes), pcaK_


def curvature():
    """P: r' P r = integral of (d2 r / dx2)^2 dx."""
    h = np.diff(X)
    w = (h[1:] + h[:-1]) / 2
    M, i = np.zeros((NM - 2, NM)), np.arange(NM - 2)
    M[i, i], M[i, i + 1], M[i, i + 2] = 1 / h[:-1] / w, -(1 / h[:-1] + 1 / h[1:]) / w, 1 / h[1:] / w
    return T(M.T @ (w[:, None] * M))


def rows(K, kind, r, W, ms, grad=True):
    """relative variance + margin penalty of every row (condition x mode), gradient and Hessian in r."""
    f = lambda x: O.to_ba(kind, x)
    b, a = f(r)
    ok = K._cl_stable(b, a)
    if grad:
        J, g, h, p, gp, hp = O.gh(K, b, a, ms=ms)
        g, h = O.chain(f, r, W[:, None] * g + RHO * gp, W[:, None, None] * h + RHO * hp, lambda x: 1e-6 * (x ** 2).sum())
    else:
        c = K._poly(b) / K._poly(a)
        F = 1 / (1 + c * K.Pd)
        J, p = K.cost_F(c * F), (torch.log(F.abs() / ms).clamp(min=0) ** 2).sum(-1)
    v = W * J + 1e-6 * (r ** 2).sum(-1) + RHO * p
    val = torch.where(ok & torch.isfinite(v), v, torch.inf)
    return (val, g, h) if grad else (val, J)


def banded(blk, P, w, g):
    """solution x (condition, mode x quantity) of A x = g, A = diagonal blocks blk (condition, mode, n, n) + P (modes, 5 diagonals) on every quantity
    + the slope terms w (condition, mode - 1, n) between a mode and the next."""
    nc, M, n = blk.shape[:3]
    ab = np.zeros((nc, 3 * n, M, n))                                             # lower band: ab[k, column] = A[column + k, column]
    for q in range(n):
        for p in range(q, n):
            ab[:, p - q, :, q] += blk[:, :, p, q]
    for k in range(3):
        ab[:, k * n, :M - k] += np.diagonal(P, -k)[:, None]
    if w is not None:
        ab[:, 0, :-1] += w
        ab[:, 0, 1:] += w
        ab[:, n, :-1] -= w
    return np.stack([solveh_banded(a.reshape(3 * n, -1), y, lower=True, check_finite=False) for a, y in zip(ab, g)])


def optimise(K, kind, r, W, ms, lam, nc, iters=30, tol=1e-6, ref=None, eta=0.0, mono=0.0):
    """r: (condition x mode, quantity). lam > 0: the modes of a condition move together (one step per condition); 0: every mode alone."""
    n, M = r.shape[1], NM
    P = bk.n(lam * M * curvature())
    Pt = T(P)
    lamP = lambda r: torch.einsum('ij,cjq->ciq', Pt, r.reshape(nc, M, n))        # gradient / 2 of the coupling of the modes
    grp, dx, sg = (nc, M) if lam else (nc * M, 1), T(np.diff(X))[:, None], T(O.signs(kind))
    e_ = torch.as_tensor(eta, dtype=bk.F64, device=D).expand(len(r))
    back = lambda r: (sg * r.reshape(nc, M, n).diff(dim=1)).clamp(max=0)        # slope against O.SIGN

    def ev(r, grad=True):
        o = rows(K, kind, r, W, ms, grad)
        v = o[0] + (0 if ref is None else e_ * ((r - ref) ** 2).sum(-1))
        t = v.reshape(grp).sum(1)
        if lam:
            t = t + (r.reshape(nc, M, n) * lamP(r)).sum((1, 2)) + mono * M * (back(r) ** 2 / dx).sum((1, 2))
        if not grad:
            return t
        if ref is None:
            return t, o[1], o[2]
        return t, o[1] + 2 * e_[:, None] * (r - ref), o[2] + 2 * e_[:, None, None] * torch.eye(n, dtype=bk.F64, device=D)

    (t, g, h), mu, still = ev(r), torch.full((grp[0],), 1e-3, dtype=bk.F64, device=D), 0
    for it in range(iters):
        e, V = torch.linalg.eigh(h)
        e = e.abs()
        if lam:                                                                 # banded system of every condition
            e = e + mu.repeat_interleave(M)[:, None] * e.mean()
            gt = g.reshape(nc, -1) + 2 * lamP(r).reshape(nc, -1)
            blk, w = bk.n((V @ (e[..., None] * V.mT)).reshape(nc, M, n, n)), None
            if mono:
                z = back(r)
                w, u = bk.n(2 * mono * M * sg ** 2 * (z < 0) / dx), 2 * mono * M * sg * z / dx
                gt = gt + (torch.nn.functional.pad(u, (0, 0, 1, 0)) - torch.nn.functional.pad(u, (0, 0, 0, 1))).reshape(nc, -1)
            d = T(-banded(blk, 2 * P, w, bk.n(gt))).reshape(-1, n)
            d = d * (0.7 / d.abs().reshape(nc, -1).amax(1)).clamp(max=1).repeat_interleave(M)[:, None]
        else:
            d = -(V @ ((V.mT @ g[..., None])[..., 0] / (e + mu[:, None] * e.amax(-1, keepdim=True)))[..., None])[..., 0]
            d = d * (0.5 / d.abs().amax(-1, keepdim=True)).clamp(max=1)
        tx = ev(r + d, False)
        up = tx < t
        gain = float((t - tx)[up].sum()) / nc / M if bool(up.any()) else 0.0
        r = torch.where(up.repeat_interleave(grp[1])[:, None], r + d, r)
        mu = torch.where(up, mu / 4, mu * 6).clamp(1e-9, 1e9)
        still = still + 1 if gain < tol else 0
        if still > 7:
            break
        t, g, h = ev(r)
    return r, it + 1


@lru_cache(None)
def setup(kind):
    K, J0, R = O.stack(kind)
    return O.conds(), K, J0, (NM / 2 / J0.sum(1, keepdim=True) + 0.5 / J0).reshape(-1)   # mean over the modes: 1 at the optimum of each mode


def report(kind, K, J0, r, cs, tag):
    b, a = O.to_ba(kind, r)
    J = rows(K, kind, r, torch.ones(len(r), dtype=bk.F64, device=D), np.inf, False)[1].reshape(len(cs), NM)
    l, f = 100 * (np.sqrt(bk.n(J.sum(1) / J0.sum(1))) - 1), np.array(cs)[:, 2]
    print(f'{kind} {tag}: extra residual (OG of the optimum) mean {l.mean():.2f}, max {l.max():.2f} %; by flux', *(f'{l[f == x].mean():.1f}' for x in O.FLUX),
          f'; peak {float(O.peak(K, b, a).max()):.2f}', end='', flush=True)


def trend(kind, rounds=3):
    cs, K, J0, W = setup(kind)
    r = ref = T(O.law(kind, cs).reshape(O.NC * NM, -1))
    H = T((F := O.phi(cs, 'quad')) @ np.linalg.pinv(F))
    for i in range(rounds):
        t0 = time.time()
        r, it = optimise(K, kind, r, W, O.lim(kind) * 0.99, LAM[kind], O.NC, ref=ref, eta=ETA, mono=MONO)
        ref = (H @ r.reshape(O.NC, -1)).reshape(r.shape)
        report(kind, K, J0, r, cs, f'round {i + 1}')
        print(f'; distance from the trend of the conditions (logit) {float((r - ref).std()):.3f}; {it} iterations, {time.time() - t0:.0f} s', flush=True)
        np.savez(fname('trend_', kind), r=bk.n(r).reshape(O.NC, NM, -1))


def anchor():
    """pull of every mode to the trend: 0.01 up to mode 20 (only the directions that do not change the residual are held), 100 from mode 40 (weaker: single high
    modes leave the trend, as spikes)."""
    return 10 ** np.interp(X, np.log([20, 40]), [-2, 2])


def spikes(kind):
    cs, K, J0, W = setup(kind)
    r0 = T(np.load(fname('trend_', kind))['r'].reshape(O.NC * NM, -1))
    r, it = optimise(K, kind, r0, W, O.lim(kind) * 0.99, 0, O.NC, ref=r0, eta=T(np.tile(anchor(), O.NC)))
    report(kind, K, J0, r, cs, 'spikes')
    print(f'; {it} iterations')
    np.savez(fname('', kind), r=bk.n(r).reshape(O.NC, NM, -1))


def components(kind, K, W, R):
    """PCA over the conditions of the curves R (condition, mode, quantity), in the metric of the residual: the Hessian of the relative variance of each
    mode, mean of the conditions. -> mean, components (component, mode, quantity), scores (condition, component), singular values."""
    nc, M, n = R.shape
    e, V = torch.linalg.eigh(rows(K, kind, T(R.reshape(-1, n)), W, np.inf)[2])
    e, V = np.linalg.eigh(bk.n((V @ (e.clamp(min=0)[..., None] * V.mT)).reshape(nc, M, n, n).mean(0)))
    e = np.sqrt(np.maximum(e, 1e-3 * e[:, -1:]))
    L, iL = np.einsum('mij,mj->mij', V, e), np.einsum('mij,mj->mij', V, 1 / e)       # y = (r - mean) L, r = mean + y iL'
    mean = R.mean(0)
    U, s, C = np.linalg.svd(np.einsum('cmi,mij->cmj', R - mean, L).reshape(nc, -1), full_matrices=False)
    return mean, np.einsum('kmj,mij->kmi', C.reshape(nc, M, n), iL), U * s, s


def padded(K, n):
    """copy of K with n empty rows more (margin only)."""
    K2 = type(K).__new__(type(K))
    K2.__dict__.update(K.__dict__)
    for q in ('Sp', 'Xi', 'var_phi'):
        x = getattr(K, q)
        setattr(K2, q, torch.cat([x, x.new_zeros((n,) + x.shape[1:])]))
    return K2


def polish(K, kind, W, mean, P, th, feats, ms, sub=SUB, iters=60):
    """coefficients th (feature, component) of the scores: least residual with the margin, imposed at MDENSE (modes sub) too. None: unstable start."""
    G0 = lambda cs, m: torch.einsum('cj,kmq->cmqjk', T(O.phi(cs, feats)), T(P[:, m])).reshape(len(cs) * len(m), mean.shape[1], -1)
    A, r0 = torch.cat([G0(O.conds(), AR), G0(MDENSE, sub)]), torch.cat([T(mean).repeat(O.NC, 1), T(mean[sub]).repeat(len(MDENSE), 1)])
    K2, W2 = padded(K, len(A) - len(W)), torch.nn.functional.pad(W, (0, len(A) - len(W)))
    ev = lambda x, g=True: rows(K2, kind, r0 + torch.einsum('rqp,p->rq', A, x), W2, ms, g)
    x, mu = T(th).reshape(-1), 1e-3
    v, g, h = ev(x)
    if not bool(torch.isfinite(v).all()):
        return None
    v = float(v.sum())
    for _ in range(iters):
        gp, HP = torch.einsum('rqp,rq->p', A, g), torch.einsum('rqp,rqs->ps', A, torch.einsum('rqt,rts->rqs', h, A))
        e, V = torch.linalg.eigh((HP + HP.T) / 2)
        for _ in range(12):
            y = x - V @ ((V.T @ gp) / (e.abs() + mu * e.abs().max() * 1e-2))
            vy = float(ev(y, False)[0].sum())
            if vy < v:
                break
            mu *= 5
        else:
            break
        dv, x, mu = v - vy, y, max(mu / 5, 1e-10)
        v, g, h = ev(x)
        v = float(v.sum())
        if dv < 1e-6 * len(W):
            break
    return bk.n(x).reshape(th.shape)


def over(K, kind, mean, P, th, feats, lim):
    """modes whose |RTF| peak is above lim somewhere in MDENSE."""
    p = []
    for c in np.array_split(np.array(MDENSE), 39):
        r = mean + np.einsum('cj,jk,kmq->cmq', O.phi(c, feats), th, P)
        p.append(bk.n(O.peak(K, *O.to_ba(kind, T(r.reshape(-1, r.shape[2]))))).reshape(len(c), NM).max(0))
    return np.flatnonzero(np.max(p, 0) > lim)


def smooth(kind, mean, P, th, feats, lam=1e-3, turn=1e4, iters=30):
    """mean and components smoothed along ln(mode) (penalty on the curvature), modes below 20 kept; above mode 40 the curves of the conditions
    (MDENSE and the fitted ones) follow the direction O.signs."""
    Z = np.c_[np.ones(O.NC + len(MDENSE)), O.phi(O.conds() + MDENSE, feats) @ th]
    Y0, k = np.concatenate([mean[None], P]).transpose(1, 0, 2), len(P) + 1       # mode, 1 + component, quantity
    w, G = 10 ** np.interp(X, np.log([20, 40]), [4, 0]) * np.gradient(X), Z.T @ Z / len(Z)
    H0 = np.kron(np.diag(w), G) + lam * np.kron(bk.n(curvature()), G)
    Df, sg, out = np.diff(np.eye(NM), axis=0) / np.sqrt(np.diff(X))[:, None], O.signs(kind) * (X[1:] > np.log(40))[:, None], Y0.copy()
    for q in range(mean.shape[1]):
        b, on = ((w[:, None] * Y0[..., q]) @ G).ravel(), None
        for _ in range(iters):
            y = Y0[..., q] if on is None else out[..., q]
            new = sg[:, q] * (Z @ (Df @ y).T) < 0                                # condition x (mode - 1): reversed slopes
            if on is not None and (new == on).all():
                break
            on = new
            A = np.einsum('cm,ci,cj->mij', on * 1.0, Z, Z) / len(Z)
            out[..., q] = np.linalg.solve(H0 + turn * np.einsum('ma,mij,mb->aibj', Df, A, Df, optimize=True).reshape(NM * k, -1), b).reshape(NM, k)
    return out[:, 0], out[:, 1:].transpose(1, 0, 2)


def refine(K, kind, W, mean, P, th, feats, ms, eta, iters=40):
    """scores F th kept, mean and components of every mode refined alone: least residual of the conditions with the margin on MARG, + eta (r - start)^2.
    Modes unstable at the start take the trend, fitted on the same scores. -> mean, components, those modes."""
    k, n = len(P), mean.shape[1]
    Z0 = np.c_[np.ones(O.NC), O.phi(O.conds(), feats) @ th]
    Z, nc = T(np.r_[Z0, np.c_[np.ones(len(MARG)), O.phi(MARG, feats) @ th]]), O.NC + len(MARG)
    X0 = np.concatenate([mean[None], P]).transpose(1, 0, 2)                      # mode, 1 + component, quantity
    Xs = np.einsum('jc,cmq->mjq', np.linalg.pinv(Z0), np.load(fname('trend_', kind))['r'])
    W, out, bad = W.reshape(O.NC, NM), X0.copy(), []
    for ms_ in np.array_split(AR, 5):
        M, i = len(ms_), torch.as_tensor(np.add.outer(np.arange(O.NC) * NM, ms_).ravel(), device=D)
        K2 = padded(K, 0)
        for q in ('Sp', 'Xi', 'var_phi'):
            x = getattr(K, q)[i]
            setattr(K2, q, torch.cat([x, x.new_zeros((len(MARG) * M,) + x.shape[1:])]))
        Wm = torch.cat([W[:, ms_].reshape(-1), W.new_zeros(len(MARG) * M)])
        full = lambda X: torch.einsum('cj,mjq->cmq', Z, X).reshape(nc * M, n)
        x, et = T(X0[ms_]), T(np.tile(eta[ms_], nc))

        def ev(X, grad=True):
            r = full(X)
            o = rows(K2, kind, r, Wm, ms, grad)
            v = (o[0] + et * ((r - ref) ** 2).sum(-1)).reshape(nc, M).sum(0)
            if not grad:
                return v
            g = (o[1] + 2 * et[:, None] * (r - ref)).reshape(nc, M, n)
            h = (o[2] + 2 * et[:, None, None] * torch.eye(n, dtype=bk.F64, device=D)).reshape(nc, M, n, n)
            return v, torch.einsum('cj,cmq->mjq', Z, g).reshape(M, -1), torch.einsum('cj,ci,cmqt->mjqit', Z, Z, h).reshape(M, (k + 1) * n, -1)

        ref = full(x)
        u = ~torch.isfinite(ev(x, False))
        bad += list(ms_[bk.n(u)])
        for t in (1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.35, 0.2, 0):                     # unstable: the trend, its components reduced until every condition is stable
            if not bool(u.any()):
                break
            x = torch.where(u[:, None, None], T(Xs[ms_] * np.r_[1, np.full(k, t)][None, :, None]), x)
            ref = full(x)
            u = ~torch.isfinite(ev(x, False))

        def descend(x):
            (v, g, h), mu, still = ev(x), torch.full((M,), 1e-3, dtype=bk.F64, device=D), 0
            for _ in range(iters):
                e, V = torch.linalg.eigh((h + h.mT) / 2)
                d = -(V @ ((V.mT @ g[..., None]) / (e.abs() + mu[:, None] * e.abs().amax(-1, keepdim=True) * 1e-2)[..., None]))[..., 0].reshape(x.shape)
                d = d * (0.7 / torch.einsum('cj,mjq->cmq', Z, d).abs().amax((0, 2))).clamp(max=1)[:, None, None]
                vy = ev(x + d, False)
                up = vy < v
                gain = float((v - vy)[up].sum()) / M / O.NC if bool(up.any()) else 0.0
                x, mu = torch.where(up[:, None, None], x + d, x), torch.where(up, mu / 4, mu * 6).clamp(1e-9, 1e9)
                still = still + 1 if gain < 1e-6 else 0
                if still > 5:
                    break
                v, g, h = ev(x)
            return x, ev(x, False)

        ref = full(x)
        x, v = descend(x)
        for _ in range(3):                                                      # a mode much worse than its neighbours (poor minimum near the stability limit): from the best one
            vn, xm = bk.n(v), np.arange(M)
            near = [np.arange(max(0, m - 3), min(M, m + 4)) for m in xm]
            j = np.array([q[np.argmin(vn[q])] for q in near])
            w = (vn > 1.2 * np.array([np.median(vn[q]) for q in near])) & (eta[ms_] <= 1)
            if not w.any():
                break
            old, w = ref, T(w).bool()
            x2 = torch.where(w[:, None, None], x[torch.as_tensor(j, device=D)], x)
            ref = torch.where(w.repeat(nc)[:, None], full(x2), ref)
            x2, v2 = descend(x2)
            up = w & (v2 < v)
            ref = torch.where(up.repeat(nc)[:, None], ref, old)
            x, v = torch.where(up[:, None, None], x2, x), torch.where(up, v2, v)
            if not bool(up.any()):
                break
        out[ms_] = bk.n(x)
    return out[:, 0], out[:, 1:].transpose(1, 0, 2), np.array(bad) + 1


def pca(kind, *ks):
    for k in ks or COMPS[kind]:
        pca1(kind, int(k))


def pca1(kind, k):
    cs, K, J0, W = setup(kind)
    feats, lim = PICK[kind], O.lim(kind)
    mean, P, sc, s = components(kind, K, W, np.load(fname('', kind))['r'])
    print(f'{kind}: variance (metric of the residual) in 1 ... 8 components [%]:', *(f'{100 * x:.1f}' for x in np.cumsum(s ** 2)[:8] / (s ** 2).sum()))
    F, P = O.phi(cs, feats), P[:k]
    th = np.linalg.lstsq(F, sc[:, :k], rcond=None)[0]
    print(kind, feats, 'R2 of the fit of the scores:', *(f'{1 - ((sc[:, i] - F @ th[:, i]) ** 2).sum() / (sc[:, i] ** 2).sum():.3f}' for i in range(k)))
    if kind == 'leaky':                                                         # score coefficients with the margin (start: PCA scores, else the law)
        law = O.law(kind, cs)
        th = polish(K, kind, W, mean, P, th, feats, lim * 0.985)
        if th is None:
            th = polish(K, kind, W, mean, P, np.linalg.lstsq(F, np.linalg.lstsq(P.reshape(k, -1).T, (law - mean).reshape(O.NC, -1).T, rcond=None)[0].T, rcond=None)[0], feats, lim * 0.985)
        sub = SUB
        for _ in range(5):                                                      # margin of the modes that are not in SUB
            new = np.setdiff1d(over(K, kind, mean, P, th, feats, lim * 1.01), sub)
            if not len(new):
                break
            sub = np.union1d(sub, new)
            th = polish(K, kind, W, mean, P, th, feats, lim * 0.985, sub)
    m, P, bad = refine(K, kind, W, mean, P, th, feats, lim * 0.985, np.minimum(anchor(), 1))    # modes alone: margin and residual
    for _ in range(ROUNDS[kind]):                                               # scores and components in turn
        th2 = polish(K, kind, W, m, P, th, feats, lim * 0.985)
        if th2 is None:
            break
        th = th2
        m, P, _b = refine(K, kind, W, m, P, th, feats, lim * 0.985, np.minimum(anchor(), 1))
    for _ in range(3):                                                          # then no spikes above mode 40: smooth, held to it
        m, P = smooth(kind, m, P, th, feats)
        m, P, b2 = refine(K, kind, W, m, P, th, feats, lim * 0.98, anchor())
        bad = np.union1d(bad, b2)
        if not len(over(K, kind, m, P, th, feats, lim * 1.01)):
            break
    report(kind, K, J0, T((m + np.einsum('cj,jk,kmq->cmq', F, th, P)).reshape(O.NC * NM, -1)), cs, f'PCA, {k} components, {feats} scores')
    print('; modes unstable at the start', bad, ', above the margin', over(K, kind, m, P, th, feats, lim * 1.01) + 1)
    np.savez(fname(f'pca{k}_', kind), mean=m, P=P, th=th, scores=sc[:, :k], s=s)


def curves(kind, cs, k=None):
    """logit curves (condition, mode, quantity) of the PCA law with k components, any condition."""
    d = np.load(fname(f'pca{k or COMPS[kind][0]}_', kind))
    return d['mean'] + np.einsum('cj,jk,kmq->cmq', O.phi(cs, PICK[kind]), d['th'], d['P'])


def ba(kind, r):
    b, a = O.to_ba(kind, T(r.reshape(-1, r.shape[-1])))
    return bk.n(b).reshape(len(r), NM, -1), bk.n(a).reshape(len(r), NM, -1)


def coef(kind, r):
    """plotted coefficients of logits r."""
    y = np.array(O.TOP[kind]) / (1 + np.exp(-r))
    i = slice(1, 2) if kind == 'leaky' else slice(1, 3)
    y[..., i] = 1 - y[..., i]
    return y


def plot():
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator
    S, m, cs, FL = O.S, AR + 1, O.conds(), O.FLUX
    R, cell, Rm, Jm = {c: np.load(O.name(*c)) for c in cs}, {v: O.cell(v) for v in O.WIND}, {}, {}
    base = (('law', '--', 'polynomial law'), ('mode', ':', 'one family, each mode'))
    ST = {k: base + tuple((n, '-' if i == 0 else '-.', f'one family, PCA {n}') for i, n in enumerate(COMPS[k])) for k, _, _ in O.KIND}    # keys: 'law', 'mode', number of components
    win = [Line2D([], [], color=O.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in O.WIND]
    YL = dict(leaky=((0, 1.0), (-0.02, 1.02)), iir2=((0, 2.6), (0.4, 1.02), (-1.02, 1.02), (-0.1, 1.0), (-0.02, 0.8)))
    save = lambda fig, n: O.save(fig, f'family{O.SUF}_{n}')
    for kind, _, _ in O.KIND:
        lab, feats, nk = O.LABEL[kind], PICK[kind], COMPS[kind][0]
        r = {'law': O.law(kind, cs), 'mode': np.load(fname('', kind))['r'], **{k: curves(kind, cs, k) for k in COMPS[kind]}}
        for t in r:
            b, a = ba(kind, r[t])
            for i, c in enumerate(cs):
                q = O.C.Controller(kind, b[i], a[i], AR)
                Rm[kind, t, c], Jm[kind, t, c] = float(np.sqrt(O.Q.frozen(cell[c[0]], q, c[1], c[2]))), cell[c[0]].loop(c[1], c[2], R[c][kind + '|og']).cost(q)
        ym, yp = coef(kind, r['mode']), [coef(kind, r[k]) for k in COMPS[kind]]
        fig, ax = S.fig_mm(230, 50 + 38 * len(lab), len(lab), len(FL), sharex=True, sharey='row')       # coefficients, seeing 1.5
        for i, c in enumerate(cs):
            if c[1] == 1.5:
                for q in range(len(lab)):
                    x = ax[q, FL.index(c[2])]
                    x.plot(m, ym[i, :, q], color=O.COL[c[0]], lw=1.1, ls='--')
                    for y, ls, lw in zip(yp, ('-', '-.'), (1.6, 0.9)):
                        x.plot(m, y[i, :, q], color=O.COL[c[0]], ls=ls, lw=lw)
                    O.logx(x, YL[kind][q])
        for j, f in enumerate(FL):
            ax[0, j].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
            ax[-1, j].set_xlabel('KL mode')
        for q, t in enumerate(lab):
            ax[q, 0].set_ylabel(t)
        fig.legend(handles=win + [Line2D([], [], color=S.GREY, ls=l, lw=w, label=t) for l, w, t in (*((l, w, f'PCA, {k} components, fitted scores') for l, w, k in zip(('-', '-.'), (1.6, 0.9), COMPS[kind])), ('--', 1.1, 'each mode optimised, one family'))], loc='outside lower center', ncol=2, fontsize=9.5)
        fig.suptitle(f'Seeing 1.5″, {O.FS:g} Hz', fontsize=10.5)
        save(fig, f'{kind}_coeffs')
        d, fl = np.load(fname(f'pca{nk}_', kind)), np.geomspace(2, 100, 40)
        sd, s2 = (O.phi(cs, feats) @ d['th']).std(0), d['s'] ** 2
        fig, ax = S.fig_mm(70 + 45 * nk, 45 + 36 * len(lab), len(lab), nk + 1, sharex=True)     # mean and components (change of logit for +1 rms of the score)
        for q, t in enumerate(lab):
            for j in range(nk + 1):
                x = ax[q, j]
                x.plot(m, coef(kind, d['mean'])[:, q] if j == 0 else d['P'][j - 1, :, q] * sd[j - 1], color='#2A78D6', lw=1)
                O.logx(x)
                if j:
                    x.axhline(0, color='k', lw=0.5)
                if q == 0:
                    x.set_title(f'Component {j} ({100 * s2[j - 1] / s2.sum():.1f} %)' if j else 'Mean (coefficient value)', fontsize=9.5)
                if q == len(lab) - 1:
                    x.set_xlabel('KL mode')
            ax[q, 0].set_ylabel(t)
            y = [a.get_ylim() for a in ax[q, 1:]]
            for a in ax[q, 1:]:
                a.set_ylim(min(v[0] for v in y), max(v[1] for v in y))
        save(fig, f'{kind}_components')
        fig, ax = S.fig_mm(230, 40 + 50 * len(O.SEE), len(O.SEE), nk, sharex=True, sharey='col')     # scores
        for i, s in enumerate(O.SEE):
            for j in range(nk):
                x = ax[i, j]
                for v in O.WIND:
                    x.plot(fl, (O.phi([(v, s, f) for f in fl], feats) @ d['th'])[:, j], color=O.COL[v], lw=1.4)
                    x.plot(FL, [d['scores'][cs.index((v, s, f)), j] for f in FL], color=O.COL[v], ls='', marker='o', ms=4)
                x.set_xscale('log')
                x.set_xticks(FL, [f'{f:g}' for f in FL])
                x.xaxis.set_minor_locator(NullLocator())
                if i == 0:
                    x.set_title(f'Component {j + 1} ({100 * s2[j] / s2.sum():.1f} %)', fontsize=9.5)
                if i == 2:
                    x.set_xlabel('Flux [e$^-$/ms/subap]')
                if j == 0:
                    x.set_ylabel(f'Score, seeing {s:g}″')
        fig.legend(handles=win + [Line2D([], [], color=S.GREY, ls='', marker='o', ms=4, label='PCA of the conditions'), Line2D([], [], color=S.GREY, lw=1.4, label='fit')],
                   loc='outside lower center', ncol=3, fontsize=9.5)
        save(fig, f'{kind}_scores')
    fig, ax = S.fig_mm(65 * len(O.WIND), 185, 3, len(O.WIND), sharex=True, sharey=True)
    for i, s in enumerate(O.SEE):
        for j, v in enumerate(O.WIND):
            x, wn = ax[i, j], np.array([np.sqrt(float(R[v, s, f]['wiener'])) for f in FL])
            x.axhline(1, color='#D62728', lw=1.2, label='Wiener bound')
            for kind, t, col in O.KIND:
                x.plot(FL, [float(R[v, s, f][kind + '|rms_opt']) for f in FL] / wn, color=col, lw=0.8, alpha=0.5, label=f'{t}, optimum of each mode')
                for k, ls, l in ST[kind]:
                    x.plot(FL, [Rm[kind, k, (v, s, f)] for f in FL] / wn, color=col, ls=ls, marker='o', ms=3, lw=1.5, label=f'{t}, {l}')
            x.set(xscale='log', title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
            x.set_xticks(FL, [f'{f:g}' for f in FL])
            x.xaxis.set_minor_locator(NullLocator())
            if j == 0:
                x.set_ylabel('Residual / Wiener bound')
            if i == 2:
                x.set_xlabel('Flux [e$^-$/ms/subap]')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=9)
    save(fig, 'residual')
    save(O.per_mode({c: {'polynomial law': ('--', Jm['leaky', 'law', c], Jm['iir2', 'law', c]), 'one family, PCA': ('-', *(Jm[k, COMPS[k][0], c] for k in ('leaky', 'iir2')))} for c in O.EXAMPLES}, R), 'residual_per_mode')
    fig, ax = S.fig_mm(230, 55 + 45 * len(O.KIND), len(O.KIND), len(O.EXAMPLES), sharex=True)       # where the loss is: cumulative over the modes
    for i, (kind, t, col) in enumerate(O.KIND):
        for j, c in enumerate(O.EXAMPLES):
            x = ax[i, j]
            for k, ls, l in ST[kind]:
                d = Jm[kind, k, c] - R[c][kind + '|J_opt']
                x.plot(m, np.cumsum(d), color=col, ls=ls, lw=1.3, label=f'{l}: {np.sqrt(Jm[kind, k, c].sum()) - np.sqrt(R[c][kind + "|J_opt"].sum()):+.2f} nm')
            x.axhline(0, color='grey', lw=.6); O.logx(x); x.legend(fontsize=7.5, loc='upper left')
            if i == 0:
                x.set_title(f'$V_{{eff}}$ {c[0]:g} m/s, seeing {c[1]:g}″, {c[2]:g} e$^-$/ms/subap', fontsize=9)
            if j == 0:
                x.set_ylabel(f'{t}: cumulative extra\nresidual [nm$^2$]')
            if i == len(O.KIND) - 1:
                x.set_xlabel('KL mode')
        for k, _, l in ST[kind]:
            f = np.array([[np.sum((Jm[kind, k, c] - R[c][kind + '|J_opt'])[q]) for q in (slice(0, 20), slice(20, 100), slice(100, NM))] for c in cs])
            print(f'{kind} {l}: share of the extra residual variance in modes 1-20 / 21-100 / 101-{NM} (mean of the conditions):',
                  ' / '.join(f'{100 * v:.0f} %' for v in (f / f.sum(1, keepdims=True)).mean(0)))
    save(fig, 'loss_per_mode')
    with open(f'{O.OUT}/family{O.SUF}_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'controller', 'wiener [nm]', 'optimum [nm]', 'curve', 'residual [nm]'])
        for c in cs:
            for kind, _, _ in O.KIND:
                for k, _, l in ST[kind]:
                    w.writerow([*c, kind, *(f'{x:.2f}' for x in (float(np.sqrt(R[c]['wiener'])), float(R[c][kind + '|rms_opt']))), l, f'{Rm[kind, k, c]:.2f}'])
    for kind, _, _ in O.KIND:
        for k, _, l in ST[kind]:
            x = np.array([100 * (Rm[kind, k, c] / float(R[c][kind + '|rms_opt']) - 1) for c in cs])
            print(f'{kind} {l}: loss mean {x.mean():.2f}, max {x.max():.2f} % at {cs[int(x.argmax())]}; by flux', *(f'{x[[c[2] == f for c in cs]].mean():.1f}' for f in FL),
                  '; examples', *(f'{Rm[kind, k, c]:.1f}' for c in O.EXAMPLES))


def spectra(*c):
    """optimum of each mode, polynomial law and PCA of one controller per figure, at the OG of its optimum; default: the 4 EXAMPLES."""
    for c in [tuple(float(x) for x in c)] if c else O.EXAMPLES:
        q = np.load(O.name(*c))
        for k, t, col in O.KIND:
            (bl, al), (b, a) = O.ctrl(k, [c]), ba(k, curves(k, [c]))
            O.spectra(c, k, {'optimum of each mode': ('#8A8F98', '-', q[k + '|b_opt'], q[k + '|a_opt']), 'polynomial law': ('#000000', '--', bl[0], al[0]),
                             'one family, PCA': ('#2A78D6', '-', b[0], a[0])}, tag=f'family{O.SUF}_')


def check():
    for i in range(max(len(COMPS[k]) for k, _, _ in O.KIND)):
        k = {q: v[min(i, len(v) - 1)] for q, v in COMPS.items()}
        O.check(lambda kind, cs: ba(kind, curves(kind, cs, k[kind])), f'PCA {k["leaky"]} / {k["iir2"]} components (leaky / IIR2)')


if __name__ == '__main__':
    O.init()
    steps = dict(trend=trend, spikes=spikes, pca=pca, plot=plot, spectra=spectra, check=check,
                 **{'laws.' + k: getattr(O, k) for k in ('run', 'fit', 'plot', 'formulas', 'check')})
    for c in ' '.join(sys.argv[1:]).split(' + '):                                # several steps in one process: a + b KIND + ...
        t0, (c, *a) = time.time(), c.split()
        steps[c](*a)
        print(f'[{c} {" ".join(a)}: {time.time() - t0:.0f} s]', flush=True)
