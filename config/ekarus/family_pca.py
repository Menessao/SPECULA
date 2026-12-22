"""
Leaky integrator and IIR2 optimised mode by mode inside one family of solutions, then compressed with a PCA over the conditions.

usage (config/ekarus, specula env, AO_DEVICE=cuda:N):
  python family_pca.py modes KIND          # leaky | iir2: optimum of every mode in the family, for several strengths of the coupling
  python family_pca.py conditions KIND [ETA]  # one trend over modes and conditions, never turning back: the smooth family used below
  python family_pca.py spikes KIND         # every mode at its own optimum next to those curves: the mode-to-mode structure is kept
  python family_pca.py pca KIND [short]    # components over the conditions, fit of their scores
  python family_pca.py refit KIND          # after pca: mean and components of every mode refined at fixed scores, margin mode by mode
  python family_pca.py plot                # curves, components, scores, residuals, csv
  python family_pca.py check               # conditions between the fitted ones
  python family_pca.py spectra [V SEEING FLUX MODES ...]
FAMILY in the environment: low (default; modes 1-20 at their own optimum, files family_low_*), spikes (all the modes held to the trend, family_spikes_*),
smooth (the trend alone, family_*; only for pca, plot, check).
MARGIN=none in the environment: closed-loop stability only, no limit on |RTF| (files family_stab_*; the polynomial law is then global_law.py's
MARGIN=none one). Order: conditions, spikes, pca short, refit for each KIND; FAMILY=smooth pca short (for the component figure); plot, check, spectra.
See CONTROLLER_LAWS.md.
Needs the files of trend_curves.py and global_law.py. Results: leaky_smooth/family_*

Family: parametrisation of smooth_law.py (IIR2: two real poles, a pair of complex zeros), minimum reached from the law of global_law.py, margin of
global_law.py on every mode. Coupling of the modes: mean over the modes of the relative variance + LAM * integral of (d2 r / dx2)^2 dx,
x = ln(mode), r = logit of every coefficient: modes that jump away from their neighbours cost, any straight trend in ln(mode) is free.
'conditions' also forbids the trend to turn back (leak, poles and real part of the zeros only fall with the mode): without it the curves pass from one
solution to the other near mode 100 at 15-20 m/s and high flux.
The coupling is weak at the low modes (their distance in ln(mode) is large) and strong at the high ones, where several solutions are equivalent.
Conditions: + ETA * mean (r - trend)^2, trend = quadratic polynomial in ln(wind), ln(seeing), ln(flux) of the previous round, first the global law.
"""
import os
import sys
import time
import numpy as np
import torch
import _backend as bk
import leaky_smooth as LS
import trend_curves as TC
import smooth_law as SL
import global_law as G

T, D, AR = G.T, G.D, np.arange(350)
X = np.log(AR + 1)
LAMS = (1e-3, 1e-4, 1e-5, 0.0)
RHO = 300.0
TAG = dict(smooth='', spikes='spikes_', low='low_')[os.environ.get('FAMILY', 'low')]        # version, see anchor()
DENSE = [(v, s, f) for v in np.linspace(10, 20, 9) for s in (1.0, 1.5, 2.0) for f in np.geomspace(2, 100, 9)]   # only the margin is imposed here
SUB = np.r_[0:30:2, 30:100:5, 100:350:20, 349]


def curvature():
    """P: r' P r = integral of (d2 r / dx2)^2 dx."""
    h = np.diff(X)
    w = (h[1:] + h[:-1]) / 2
    M = np.zeros((348, 350))
    i = np.arange(348)
    M[i, i], M[i, i + 1], M[i, i + 2] = 1 / h[:-1] / w, -(1 / h[:-1] + 1 / h[1:]) / w, 1 / h[1:] / w
    return T(M.T @ (w[:, None] * M))


def rows(K, kind, r, W, ms, grad=True):
    """relative variance + margin penalty of every row (condition x mode), gradient and Hessian in r."""
    n = r.shape[1]
    with torch.set_grad_enabled(grad):
        r = r.detach().requires_grad_(grad)
        b, a = SL.to_ba(kind, r)
        c = K._poly(b) / K._poly(a)
        F = 1 / (1 + c * K.Pd)
        J = K.cost_F(c * F)
        v = W * J + 1e-6 * (r ** 2).sum(-1)
        if np.isfinite(ms):                                                         # MARGIN=none: stability only
            v = v + RHO * (torch.log(F.abs() / ms).clamp(min=0) ** 2).sum(-1)
        ok = K._cl_stable(b.detach(), a.detach()) & torch.isfinite(v.detach())
        val = torch.where(ok, v.detach(), torch.inf)
        if not grad:
            return val, J.detach()
        g, = torch.autograd.grad(v.sum(), r, create_graph=True)
        h = torch.stack([torch.autograd.grad(g[:, i].sum(), r, retain_graph=i < n - 1)[0] for i in range(n)], -1)
    return val, g.detach(), h


LAM = dict(leaky=1e-2, iir2=1e-3)                                                # coupling of the modes in 'conditions'
MONO = 1.0                                                                      # weight of the integral of (reversed slope)^2 dx
SIGN = dict(leaky=(0, 1), iir2=(0, 1, 1, -1, 0))                                 # 1: the logit may only grow with the mode, -1: only fall, 0: free


def optimise(K, kind, r, W, ms, lam, nc, iters=100, tol=1e-6, ref=None, eta=0.0, mono=0.0):
    """r: (condition x mode, quantity). lam > 0: the modes of a condition move together; 0: every mode alone."""
    n, M = r.shape[1], 350
    P = lam * torch.kron(curvature(), torch.eye(n, dtype=bk.F64, device=D)) * M
    grp = (nc, M) if lam else (nc * M, 1)                                           # what a step is accepted on

    def pull(v, g=None, h=None):
        e = torch.as_tensor(eta, dtype=bk.F64, device=D).expand(len(r))              # one value, or one for every row
        return (v, g, h) if ref is None else (v + e * ((r - ref) ** 2).sum(-1), g + 2 * e[:, None] * (r - ref), h + 2 * e[:, None, None] * torch.eye(n, dtype=bk.F64, device=D))

    dx, sg = T(np.diff(X))[:, None], T(np.array(SIGN[kind], float))

    def back(r):
        """slope against SIGN, difference between neighbours (condition, mode, quantity)."""
        return (sg * r.reshape(nc, M, n).diff(dim=1)).clamp(max=0)

    def total(v, r):
        v = v.reshape(grp).sum(1)
        if not lam:
            return v
        return v + torch.einsum('ci,ij,cj->c', (y := r.reshape(nc, -1)), P, y) + mono * M * (back(r) ** 2 / dx).sum((1, 2))

    v, g, h = pull(*rows(K, kind, r, W, ms))
    t, mu, still = total(v, r), torch.full((grp[0],), 1e-3, dtype=bk.F64, device=D), 0
    for it in range(iters):
        e, V = torch.linalg.eigh(h)
        e = e.abs()
        if lam:
            e = e + mu.repeat_interleave(M)[:, None] * e.mean()
            A = torch.zeros(nc, M * n, M * n, dtype=bk.F64, device=D) + 2 * P
            B, i = (V @ (e[..., None] * V.mT)).reshape(nc, M, n, n), torch.arange(M, device=D)
            A = A.reshape(nc, M, n, M, n)
            A[:, i, :, i, :] += B.transpose(0, 1)
            gt = g.reshape(nc, -1) + 2 * r.reshape(nc, -1) @ P
            if mono:
                z = back(r)
                w, u = 2 * mono * M * (z < 0) / dx, 2 * mono * M * sg * z / dx
                gt = gt + (torch.nn.functional.pad(u, (0, 0, 1, 0)) - torch.nn.functional.pad(u, (0, 0, 0, 1))).reshape(nc, -1)
                for q in range(n):
                    j = i[:-1]
                    for a_, b_, c_ in ((j, j, 1), (j + 1, j + 1, 1), (j, j + 1, -1), (j + 1, j, -1)):
                        A[:, a_, q, b_, q] += c_ * w[:, :, q]
            d = -torch.cholesky_solve(gt[..., None], torch.linalg.cholesky(A.reshape(nc, M * n, M * n)))[..., 0].reshape(-1, n)
        else:
            d = -(V @ ((V.mT @ g[..., None])[..., 0] / (e + mu[:, None] * e.amax(-1, keepdim=True)))[..., None])[..., 0]
        d = d * (0.5 / d.abs().amax(-1, keepdim=True)).clamp(max=1) if not lam else d * (0.7 / d.abs().reshape(nc, -1).amax(1)).clamp(max=1).repeat_interleave(M)[:, None]
        x = r + d
        vx = rows(K, kind, x, W, ms, False)[0]
        tx = total(vx if ref is None else vx + eta * ((x - ref) ** 2).sum(-1), x)
        up = tx < t
        gain = float((t - tx)[up].sum()) / nc / M if bool(up.any()) else 0.0
        r = torch.where(up.repeat_interleave(grp[1])[:, None], x, r)
        t, mu = torch.where(up, tx, t), torch.where(up, mu / 4, mu * 6).clamp(1e-9, 1e9)
        still = still + 1 if gain < tol else 0
        if still > 7:
            break
        v, g, h = pull(*rows(K, kind, r, W, ms))
    return r, it + 1


def law_r(kind):
    """logit curves (condition, mode, quantity) of the default polynomial law of global_law.py."""
    n, k = G.CHOICE[kind]
    return G.law(kind, np.load(G.fname(kind))[f'{n}|{k}|th'], k, G.conds())


def fname(kind):
    return f'{LS.OUT}/family{G.SUF}_{kind}.npz'


def setup(kind):
    cs = G.conds()
    K, J0 = G.stack(cs, kind)
    W = 175 / J0.sum(1, keepdim=True) + 0.5 / J0                                   # mean over the modes: 1 at the optimum of each mode
    return cs, K, J0, W.reshape(-1)


def report(kind, K, J0, r, cs, tag):
    b, a = SL.to_ba(kind, r)
    J = rows(K, kind, r, torch.ones(len(r), dtype=bk.F64, device=D), 1e9, False)[1].reshape(len(cs), 350)
    l = 100 * (np.sqrt(bk.n(J.sum(1) / J0.sum(1))) - 1)
    pk, R = float(SL.peak(K, b, a).max()), bk.n(r).reshape(len(cs), 350, -1)
    st = np.abs(np.diff(R[:, 9:], axis=1))
    f = np.array(cs)[:, 2]
    print(f'{kind} {tag}: extra residual mean {l.mean():.2f}, max {l.max():.2f} %; by flux', *(f'{l[f == x].mean():.1f}' for x in TC.FLUX), f'; peak {pk:.2f}; step between modes > 10 (logit) mean {st.mean():.4f}, max {st.max():.2f}', end='', flush=True)
    return l


def modes(kind):
    cs, K, J0, W = setup(kind)
    n, k = G.CHOICE[kind]
    ms = G.lim(kind) * 0.99
    r = T(G.law(kind, np.load(G.fname(kind))[f'{n}|{k}|th'], k, cs).reshape(36 * 350, -1))
    out = dict(law=bk.n(r).reshape(36, 350, -1), loss_law=report(kind, K, J0, r, cs, 'law'))
    print()
    for lam in LAMS:
        t0 = time.time()
        r, it = optimise(K, kind, r, W, ms, lam, len(cs))
        out[f'{lam:g}'], out[f'loss_{lam:g}'] = bk.n(r).reshape(36, 350, -1), report(kind, K, J0, r, cs, f'coupling {lam:g}')
        print(f'; {it} iterations, {time.time() - t0:.0f} s', flush=True)
        np.savez(fname(kind), **out)


def conditions(kind, eta='0.01', rounds=3):
    cs, K, J0, W = setup(kind)
    eta, ms = float(eta), G.lim(kind) * 0.99
    r = ref = T(law_r(kind).reshape(36 * 350, -1))
    F = G.phi(cs, 'quad')
    H = T(F @ np.linalg.pinv(F))
    for i in range(rounds):
        t0 = time.time()
        r, it = optimise(K, kind, r, W, ms, LAM[kind], len(cs), 30, ref=ref, eta=eta, mono=MONO)
        ref = (H @ r.reshape(36, -1)).reshape(r.shape)
        report(kind, K, J0, r, cs, f'eta {eta:g} round {i + 1}')
        print(f'; distance from the trend of the conditions (logit) {float((r - ref).std()):.3f}; {it} iterations, {time.time() - t0:.0f} s', flush=True)
        np.savez(f'{LS.OUT}/family{G.SUF}_{kind}_trend.npz', r=bk.n(r).reshape(36, 350, -1))




def anchor():
    """pull of every mode to the smooth trend. 1: modes above ~ 75 stay on the trend (weaker: at high flux they leave it for the other solution);
    'low': 0.01 up to mode 20, only the directions that do not change the residual are held, then growing up to 1 at mode 40."""
    return np.ones(350) if TAG == 'spikes_' else 10 ** np.interp(X, np.log([20, 40]), [-2, 0])



def spikes(kind):
    """no coupling of the modes: each one moves alone from the smooth family, + anchor() (r - smooth family)^2. Printed: part of the differences from the 10 neighbours that follows a quadratic trend over the conditions."""
    cs, K, J0, W = setup(kind)
    fam = np.load(f'{LS.OUT}/family{G.SUF}_{kind}_trend.npz')['r']
    r0, F, k = T(fam.reshape(36 * 350, -1)), G.phi(cs, 'quad'), np.r_[np.ones(5), 0, np.ones(5)] / 10
    r, it = optimise(K, kind, r0, W, G.lim(kind) * 0.99, 0, 36, 30, 1e-6, ref=r0, eta=T(np.tile(anchor(), 36)))
    report(kind, K, J0, r, cs, 'spikes')
    r = bk.n(r).reshape(fam.shape)
    d = r - fam
    h = d[:, 5:-5] - np.apply_along_axis(lambda y: np.convolve(y, k, 'valid'), 1, d)
    t = np.einsum('ce,emq->cmq', F @ np.linalg.pinv(F), h)
    print(f'; {it} iterations\n  spikes that follow the conditions:', *(f'{x:.2f}' for x in (t ** 2).sum((0, 1)) / (h ** 2).sum((0, 1))))
    np.savez(f'{LS.OUT}/family{G.SUF}_{TAG}{kind}.npz', r=r)


def source(kind):
    return np.load(f'{LS.OUT}/family{G.SUF}_{TAG}{kind}.npz' if TAG else f'{LS.OUT}/family{G.SUF}_{kind}_trend.npz')['r']


NK = (1, 2, 3, 4, 5, 6)                                                         # components tried


def components(kind, K, W, R):
    """PCA over the conditions of the curves R (condition, mode, quantity), in the metric of the residual: the 5 x 5 (2 x 2) Hessian of the relative
    variance of each mode, mean of the conditions. -> mean, components (component, mode, quantity), scores (condition, component)."""
    nc, M, n = R.shape
    h = rows(K, kind, T(R.reshape(-1, n)), W, 1e9)[2]
    e, V = torch.linalg.eigh(h)
    A = bk.n((V @ (e.clamp(min=0)[..., None] * V.mT)).reshape(nc, M, n, n).mean(0))
    e, V = np.linalg.eigh(A)
    e = np.sqrt(np.maximum(e, 1e-3 * e[:, -1:]))
    L, iL = np.einsum('mij,mj->mij', V, e), np.einsum('mij,mj->mij', V, 1 / e)       # y = (r - mean) L, r = mean + y iL'
    mean = R.mean(0)
    U, s, C = np.linalg.svd(np.einsum('cmi,mij->cmj', R - mean, L).reshape(nc, -1), full_matrices=False)
    return mean, np.einsum('kmj,mij->kmi', C.reshape(nc, M, n), iL), U * s, s


def scores_of(kind, K, W, R, r, P, mean):
    """scores of other curves r on the components P."""
    A = P.reshape(len(P), -1).T
    return np.linalg.lstsq(A, (r - mean).reshape(len(r), -1).T, rcond=None)[0].T


def smooth_components(mean, P, order):
    """mean and components on Chebyshev polynomials of ln(mode)."""
    B = np.polynomial.chebyshev.chebvander(SL.U, order - 1)
    w = 1 / np.sqrt(AR + 1)[:, None]
    f = lambda y: B @ np.linalg.lstsq(B * w, y * w, rcond=None)[0]
    return f(mean), np.array([f(p) for p in P])


def polish(K, kind, W, mean, P, th, feats, ms, iters=60, SUB=SUB):
    """coefficients th (feature, component) of the scores: least residual with the margin, imposed between the conditions too."""
    n, ncs = mean.shape[1], len(W) // 350
    G0 = lambda cs, m: torch.einsum('cj,kmq->cmqjk', T(G.phi(cs, feats)), T(P[:, m])).reshape(len(cs) * len(m), n, -1)
    A = torch.cat([G0(G.conds(), AR), G0(DENSE, SUB)])
    r0 = torch.cat([T(mean).repeat(ncs, 1), T(mean[SUB]).repeat(len(DENSE), 1)])
    K2 = type(K).__new__(type(K))
    K2.__dict__.update(K.__dict__)
    ne = len(A) - len(W)
    for k in ('Sp', 'Xi', 'var_phi'):
        x = getattr(K, k)
        setattr(K2, k, torch.cat([x, x.new_zeros((ne,) + x.shape[1:])]))
    W2, x, mu = torch.cat([W, W.new_zeros(ne)]), T(th).reshape(-1), 1e-3
    ev = lambda x, g=True: rows(K2, kind, r0 + torch.einsum('rqp,p->rq', A, x), W2, ms, g)
    v, g, h = ev(x)
    if not bool(torch.isfinite(v).all()):
        return None
    v = float(v.sum())
    for _ in range(iters):
        gp = torch.einsum('rqp,rq->p', A, g)
        HP = torch.einsum('rqp,rqs->ps', A, torch.einsum('rqt,rts->rqs', h, A))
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
    """modes whose |RTF| peak is above lim on DENSE."""
    p = []
    for c in np.array_split(np.array(DENSE), 27):
        r = mean + np.einsum('cj,jk,kmq->cmq', G.phi(c, feats), th, P)
        p.append(bk.n(SL.peak(K, *SL.to_ba(kind, T(r.reshape(-1, r.shape[2]))))).reshape(len(c), 350).max(0))
    return np.flatnonzero(np.max(p, 0) > lim)


MARG = [c for c in DENSE if c[1] != 1.5]                                        # margin of refine


def refine(K, kind, W, mean, P, th, feats, ms, iters=40, eta=None):
    """scores F th kept, mean and components of every mode refined alone: least residual of the 36 conditions with the margin on MARG, so a mode at its
    margin does not hold the others back. eta: pull of every mode to the start (directions that do not change the residual). -> mean, components, modes unstable
    at the start (they take the curves of the smooth family, fitted on the same scores)."""
    cs, k, n = G.conds(), len(P), mean.shape[1]
    Z0 = np.c_[np.ones(36), G.phi(cs, feats) @ th]
    Z, nc = T(np.r_[Z0, np.c_[np.ones(len(MARG)), G.phi(MARG, feats) @ th]]), 36 + len(MARG)
    X0 = np.concatenate([mean[None], P]).transpose(1, 0, 2)                      # mode, 1 + component, quantity
    Xs = np.einsum('jc,cmq->mjq', np.linalg.pinv(Z0), np.load(f'{LS.OUT}/family{G.SUF}_{kind}_trend.npz')['r'])
    W, out, bad = W.reshape(36, 350), X0.copy(), []
    for ms_ in np.array_split(np.arange(350), 5):
        M, i = len(ms_), torch.as_tensor(np.add.outer(np.arange(36) * 350, ms_).ravel(), device=D)
        K2 = type(K).__new__(type(K))
        K2.__dict__.update(K.__dict__)
        for q in ('Sp', 'Xi', 'var_phi'):
            x = getattr(K, q)[i]
            setattr(K2, q, torch.cat([x, x.new_zeros((len(MARG) * M,) + x.shape[1:])]))
        Wm = torch.cat([W[:, ms_].reshape(-1), W.new_zeros(len(MARG) * M)])
        full = lambda X: torch.einsum('cj,mjq->cmq', Z, X).reshape(nc * M, n)
        x, et = T(X0[ms_]), T(np.tile(eta[ms_], nc))
        ref = full(x)

        def ev(X, grad=True):
            r = full(X)
            o = rows(K2, kind, r, Wm, ms, grad)
            v = (o[0] + et * ((r - ref) ** 2).sum(-1)).reshape(nc, M).sum(0)
            if not grad:
                return v
            g = (o[1] + 2 * et[:, None] * (r - ref)).reshape(nc, M, n)
            h = (o[2] + 2 * et[:, None, None] * torch.eye(n, dtype=bk.F64, device=D)).reshape(nc, M, n, n)
            return v, torch.einsum('cj,cmq->mjq', Z, g).reshape(M, -1), torch.einsum('cj,ci,cmqt->mjqit', Z, Z, h).reshape(M, (k + 1) * n, -1)

        u = ~torch.isfinite(ev(x, False))
        bad += list(ms_[bk.n(u)])
        x = torch.where(u[:, None, None], T(Xs[ms_]), x)
        ref = full(x)
        (v, g, h), mu, still = ev(x), torch.full((M,), 1e-3, dtype=bk.F64, device=D), 0
        for _ in range(iters):
            e, V = torch.linalg.eigh((h + h.mT) / 2)
            e = e.abs() + mu[:, None] * e.abs().amax(-1, keepdim=True) * 1e-2
            d = -(V @ ((V.mT @ g[..., None]) / e[..., None]))[..., 0].reshape(x.shape)
            d = d * (0.7 / torch.einsum('cj,mjq->cmq', Z, d).abs().amax((0, 2))).clamp(max=1)[:, None, None]
            vy = ev(x + d, False)
            up = vy < v
            gain = float((v - vy)[up].sum()) / M / 36 if bool(up.any()) else 0.0
            x, mu = torch.where(up[:, None, None], x + d, x), torch.where(up, mu / 4, mu * 6).clamp(1e-9, 1e9)
            still = still + 1 if gain < 1e-6 else 0
            if still > 5:
                break
            v, g, h = ev(x)
        out[ms_] = bk.n(x)
    return out[:, 0], out[:, 1:].transpose(1, 0, 2), np.array(bad) + 1


def pca(kind, short=None):
    cs, K, J0, W = setup(kind)
    d = dict(law=law_r(kind))
    d['trend'] = source(kind)
    ms, out = G.lim(kind) * 0.985, {}
    sh = lambda r: T(r.reshape(-1, r.shape[2]))
    for lam in ('trend',):
        mean, P, sc, s = components(kind, K, W, d[lam])
        print(f'{kind}: variance (metric of the residual) in 1 ... 8 components [%]:', *(f'{100 * x:.1f}' for x in np.cumsum(s ** 2)[:8] / (s ** 2).sum()))
        for k in NK if not short else ():
            report(kind, K, J0, sh(mean + np.einsum('ck,kmq->cmq', sc[:, :k], P[:k])), cs, f'{k} components, exact scores')
            print()
    out.update(mean=mean, P=P[:max(NK)], scores=sc[:, :max(NK)], s=s)
    for feats in ('quad_f', 'quad') if not short else (PICK[kind][0],):
        F = G.phi(cs, feats)
        q = np.linalg.lstsq(F, sc, rcond=None)[0]
        ql = np.linalg.lstsq(F, scores_of(kind, K, W, d['trend'], d['law'], P, mean), rcond=None)[0]   # second start: the global law
        print(kind, feats, 'R2 of the fit of the scores:', *(f'{1 - ((sc[:, i] - F @ q[:, i]) ** 2).sum() / ((sc[:, i]) ** 2).sum():.3f}' for i in range(max(NK))))
        for k in ((2, 3, 4, 5) if kind == 'leaky' else (3, 4, 5, 6)) if not short else (PICK[kind][1],):
            for order in (None, 7) if not short and not TAG else (None,):
                t0 = time.time()
                m1, P1 = (mean, P[:k]) if order is None else smooth_components(mean, P[:k], order)
                th = polish(K, kind, W, m1, P1, q[:, :k], feats, ms)
                if th is None:
                    th = polish(K, kind, W, m1, P1, ql[:, :k], feats, ms)
                if th is None:
                    print(f'{kind} {feats}, {k} components, order {order}: unstable start')
                    continue
                sub = SUB
                for _ in range(5):                                              # margin of the modes that are not in SUB
                    new = np.setdiff1d(over(K, kind, m1, P1, th, feats, G.lim(kind) * 1.01), sub)
                    if not len(new):
                        break
                    sub = np.union1d(sub, new)
                    th = polish(K, kind, W, m1, P1, th, feats, ms, SUB=sub)
                r = m1 + np.einsum('cj,jk,kmq->cmq', F, th, P1)
                out[f'{feats}|{k}|{order}|th'], out[f'{feats}|{k}|{order}|loss'] = th, report(kind, K, J0, sh(r), cs, f'{feats}, {k} components' + (f' of order {order}' if order else '') + ', fitted scores')
                print(f'; margin on {len(sub)} modes, {len(new)} left above; {time.time() - t0:.0f} s', flush=True)
                np.savez(f'{LS.OUT}/family{G.SUF}_{TAG}pca_{kind}.npz', **out)


PICK = dict(leaky=('quad_f', 2), iir2=('quad', 5))                              # terms of the scores, components of the figures


def final(kind, tag=None):
    """mean (mode, quantity), components (component, mode, quantity), coefficients of the scores (feature, component) of the law in use."""
    d, (f, k) = np.load(f'{LS.OUT}/family{G.SUF}_{TAG if tag is None else tag}pca_{kind}.npz'), PICK[kind]
    return (d['mean_r'], d['P_r'], d['th_r']) if 'mean_r' in d else (d['mean'], d['P'][:k], d[f'{f}|{k}|None|th'])


def curves(kind, cs):
    """logit curves (condition, mode, quantity) of the PCA law, any condition."""
    m, P, th = final(kind)
    return m + np.einsum('cj,jk,kmq->cmq', G.phi(cs, PICK[kind][0]), th, P)


def refit(kind):
    """after pca: refine() of the version in PICK. Scores: leaky, those already fitted with the margin; IIR2, plain fit of the PCA scores."""
    cs, K, J0, W = setup(kind)
    (f, k), n = PICK[kind], f'{LS.OUT}/family{G.SUF}_{TAG}pca_{kind}.npz'
    d, F, lim = dict(np.load(n)), G.phi(cs, PICK[kind][0]), G.lim(kind)
    th = d[f'{f}|{k}|None|th'] if kind == 'leaky' else np.linalg.lstsq(F, d['scores'][:, :k], rcond=None)[0]
    m, P, bad = refine(K, kind, W, d['mean'], d['P'][:k], th, f, lim * 0.985, eta=anchor())
    r = m + np.einsum('cj,jk,kmq->cmq', F, th, P)
    report(kind, K, J0, T(r.reshape(-1, r.shape[2])), cs, f'{f}, {k} components, refined')
    print('; modes unstable at the start', bad, ', above the margin', over(K, kind, m, P, th, f, lim * 1.01) + 1)
    np.savez(n, **{**d, 'mean_r': m, 'P_r': P, 'th_r': th})


def plot_components(kind, save, logx):
    """mean and components used, smooth family and family with the spikes; a component is the change of the logit for a score of + 1 rms."""
    import matplotlib.pyplot as plt
    F, S, m, lab = G.phi(G.conds(), PICK[kind][0]), LS.S, AR + 1, G.LABEL[kind]
    L, k = {}, PICK[kind][1]
    for t in ('', TAG) if TAG else ('',):
        mean, P, th = final(kind, t)
        L[t] = [values(kind, mean)] + list(P * (F @ th).std(0)[:, None, None])
    if TAG:                                                                     # same sign as the smooth ones
        L[TAG][1:] = [p * np.sign((p * q).sum()) for p, q in zip(L[TAG][1:], L[''][1:])]
    s = np.load(f'{LS.OUT}/family{G.SUF}_{TAG}pca_{kind}.npz')['s'] ** 2
    fig, ax = S.fig_mm(70 + 45 * k, 45 + 36 * len(lab), len(lab), k + 1, sharex=True)
    for q, t in enumerate(lab):
        for j in range(k + 1):
            x = ax[q, j]
            for u, l in L.items():
                x.plot(m, l[j][:, q], color='#2A78D6' if u == TAG else S.GREY, lw=0.8 if u == TAG else 1.4, ls='-' if u == TAG else '--', zorder=2 if u == TAG else 3, label='each mode at its own optimum in the family' if u else 'smooth family')
            logx(x)
            if j:
                x.axhline(0, color='k', lw=0.5)
            if q == 0:
                x.set_title(f'Component {j} ({100 * s[j - 1] / s.sum():.1f} %)' if j else 'Mean (coefficient value)', fontsize=9.5)
            if q == len(lab) - 1:
                x.set_xlabel('KL mode')
        ax[q, 0].set_ylabel(t)
        y = [a.get_ylim() for a in ax[q, 1:]]
        for a in ax[q, 1:]:
            a.set_ylim(min(v[0] for v in y), max(v[1] for v in y))
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=2, fontsize=9.5)
    save(fig, f'{kind}_components')


def ba(kind, r):
    b, a = SL.to_ba(kind, T(r.reshape(-1, r.shape[-1])))
    return bk.n(b).reshape(len(r), 350, -1), bk.n(a).reshape(len(r), 350, -1)


def values(kind, r):
    y = np.array(SL.TOP[kind]) / (1 + np.exp(-r))
    i = slice(1, 2) if kind == 'leaky' else slice(1, 3)
    y[..., i] = 1 - y[..., i]
    return y


def plot():
    import csv
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    S, m, cs, FL = LS.S, AR + 1, G.conds(), TC.FLUX
    R, cell = {c: np.load(TC.name(*c)) for c in cs}, {v: G.Q.Cell(LS.RM, LS.FS, v / LS.V0) for v in LS.WIND}
    Rm, Jm, ST = {}, {}, (('law', '--', 'polynomial law'), ('mode', ':', 'one family, each mode'), ('pca', '-', 'one family, PCA'))
    win = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
    YL = dict(leaky=((0, 1.0), (-0.02, 1.02)), iir2=((0, 2.6), (0.4, 1.02), (-1.02, 1.02), (-0.1, 1.0), (-0.02, 0.8)))

    def save(fig, n):
        for e in ('png', 'pdf'):
            fig.savefig(f'{LS.OUT}/family{G.SUF}_{TAG}{n}.{e}')
        plt.close(fig)

    def logx(x, yl=None):
        x.set(xscale='log', xlim=(1, 350))
        x.xaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
        if yl:
            x.set_ylim(yl)

    for kind, _, _ in G.KIND:
        n, k = G.CHOICE[kind]
        r = dict(law=G.law(kind, np.load(G.fname(kind))[f'{n}|{k}|th'], k, cs), mode=source(kind), pca=curves(kind, cs))
        for t in r:
            b, a = ba(kind, r[t])
            for i, c in enumerate(cs):
                q = G.C.Controller(kind, b[i], a[i], AR)
                Rm[kind, t, c], Jm[kind, t, c] = float(np.sqrt(G.Q.frozen(cell[c[0]], q, c[1], c[2]))), cell[c[0]].loop(c[1], c[2], R[c][kind + '|og']).cost(q)
        ym, yp, lab = values(kind, r['mode']), values(kind, r['pca']), G.LABEL[kind]
        fig, ax = S.fig_mm(230, 50 + 38 * len(lab), len(lab), len(FL), sharex=True, sharey='row')
        for i, c in enumerate(cs):
            if c[1] == 1.5:
                b, a = R[c][kind + '|b_opt'], R[c][kind + '|a_opt']
                if kind == 'leaky':
                    o = [b[:, 0], -a[:, 1]]
                else:
                    (pm, ph), (zm, zh) = G.H.rts(a), G.H.rts(b)
                    o = [b[:, 0], pm + np.maximum(ph, 0), pm - np.maximum(ph, 0), zm, np.maximum(-zh, 0)]
                for q in range(len(lab)):
                    x = ax[q, FL.index(c[2])]
                    x.plot(m, o[q], color=LS.COL[c[0]], lw=0.5, ls=':', alpha=0.45, zorder=1)
                    x.plot(m, ym[i, :, q], color=LS.COL[c[0]], lw=1.1, ls='--')
                    x.plot(m, yp[i, :, q], color=LS.COL[c[0]], lw=1.6)
                    logx(x, YL[kind][q])
        for j, f in enumerate(FL):
            ax[0, j].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
            ax[-1, j].set_xlabel('KL mode')
        for q, t in enumerate(lab):
            ax[q, 0].set_ylabel(t)
        fig.legend(handles=win + [Line2D([], [], color=S.GREY, ls=l, lw=w, label=t) for l, w, t in (('-', 1.6, f'PCA, {PICK[kind][1]} components, fitted scores'), ('--', 1.1, 'each mode optimised, one family'), (':', 0.7, 'each mode optimised, free'))], loc='outside lower center', ncol=2, fontsize=9.5)
        fig.suptitle('Seeing 1.5″', fontsize=10.5)
        save(fig, f'{kind}_coeffs')

        d, fl, nk = np.load(f'{LS.OUT}/family{G.SUF}_{TAG}pca_{kind}.npz'), np.geomspace(2, 100, 40), PICK[kind][1]
        q = final(kind)[2]
        plot_components(kind, save, logx)
        fig, ax = S.fig_mm(230, 40 + 50 * len(LS.SEE), len(LS.SEE), nk, sharex=True, sharey='col')
        for i, s in enumerate(LS.SEE):
            for j in range(nk):
                x = ax[i, j]
                for v in LS.WIND:
                    x.plot(fl, (G.phi([(v, s, f) for f in fl], PICK[kind][0]) @ q)[:, j], color=LS.COL[v], lw=1.4)
                    x.plot(FL, [d['scores'][cs.index((v, s, f)), j] for f in FL], color=LS.COL[v], ls='', marker='o', ms=4)
                x.set_xscale('log')
                x.set_xticks(FL, [f'{f:g}' for f in FL])
                x.xaxis.set_minor_locator(NullLocator())
                if i == 0:
                    x.set_title(f'Component {j + 1} ({100 * d["s"][j] ** 2 / (d["s"] ** 2).sum():.1f} %)', fontsize=9.5)
                if i == 2:
                    x.set_xlabel('Flux [e$^-$/ms/subap]')
                if j == 0:
                    x.set_ylabel(f'Score, seeing {s:g}″')
        fig.legend(handles=win + [Line2D([], [], color=S.GREY, ls='', marker='o', ms=4, label='PCA of the 36 conditions'), Line2D([], [], color=S.GREY, lw=1.4, label='polynomial in ln(wind), ln(seeing), ln(flux)')], loc='outside lower center', ncol=3, fontsize=9.5)
        save(fig, f'{kind}_scores')

    fig, ax = S.fig_mm(200, 185, 3, 3, sharex=True, sharey=True)
    for i, s in enumerate(LS.SEE):
        for j, v in enumerate(LS.WIND):
            x, wn = ax[i, j], np.array([np.sqrt(float(R[v, s, f]['wiener'])) for f in FL])
            x.axhline(1, color='#D62728', lw=1.2, label='Wiener bound')
            for kind, t, col in G.KIND:
                x.plot(FL, [float(R[v, s, f][kind + '|rms_opt']) for f in FL] / wn, color=col, lw=0.8, alpha=0.5, label=f'{t}, free optimum, no margin')
                for k, ls, l in ST:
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
    save(TC.per_mode({c: {l: (ls, Jm['leaky', k, c], Jm['iir2', k, c]) for k, ls, l in ST if k != 'mode'} for c in TC.EXAMPLES}, R), 'residual_per_mode')
    with open(f'{LS.OUT}/family{G.SUF}_{TAG}summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'controller', 'wiener [nm]', 'free optimum [nm]', *(f'{l} [nm]' for _, _, l in ST)])
        for c in cs:
            for kind, _, _ in G.KIND:
                w.writerow([*c, kind, *(f'{x:.2f}' for x in (float(np.sqrt(R[c]['wiener'])), float(R[c][kind + '|rms_opt']), *(Rm[kind, k, c] for k, _, _ in ST)))])
    for kind, _, _ in G.KIND:
        for k, _, l in ST:
            x = np.array([100 * (Rm[kind, k, c] / float(R[c][kind + '|rms_opt']) - 1) for c in cs])
            print(f'{kind} {l}: loss mean {x.mean():.2f}, max {x.max():.2f} % at {cs[int(x.argmax())]}; by flux', *(f'{x[[c[2] == f for c in cs]].mean():.1f}' for f in FL), '; examples', *(f'{Rm[kind, k, c]:.1f}' for c in TC.EXAMPLES))


def spectra(v=20.0, s=1.5, f=50.0, *ms):
    """optimum of the mode, polynomial law and PCA of both controllers, at the OG of the IIR2 optimum."""
    c, q, ct = (float(v), float(s), float(f)), np.load(TC.name(float(v), float(s), float(f))), {}
    for k, t, _ in G.KIND:
        o, (bl, al, _), (b, a) = dict(leaky=('#9AA0A6', '#000000'), iir2=('#8DBBEA', '#1F5FB4'))[k], G.ctrl(k, [c]), ba(k, curves(k, [c]))
        ct[f'{t}, optimum'] = o[0], '-', q[k + '|b_opt'], q[k + '|a_opt']
        ct[f'{t}, polynomial'] = o[1], '--', bl[0], al[0]
        ct[f'{t}, PCA'] = o[1], '-', b[0], a[0]
    LS.spectra(*c, modes=tuple(int(float(x)) for x in ms) or (5, 20, 100, 300), og=q['iir2|og'], name=f'family_{TAG}spectra', ctrls=ct)


def check():
    cell = {v: G.Q.Cell(LS.RM, LS.FS, v / LS.V0) for v in (12.5, 15.0, 17.5)}
    L = cell[15.0].loop(1.5, 50.0, np.load(TC.name(15.0, 1.5, 50.0))['iir2|og'])
    dense = [(v, s, f) for v in np.linspace(10, 20, 9) for s in np.linspace(1, 2, 7) for f in np.geomspace(2, 100, 13)]
    for kind, _, _ in G.KIND:
        b, a = ba(kind, curves(kind, dense))
        p = np.array([bk.n(SL.peak(L, T(x), T(y))) for x, y in zip(b, a)])
        st = all(bool(L._cl_stable(T(x), T(y)).all()) for x, y in zip(b, a))
        i, j = np.unravel_index(p.argmax(), p.shape)
        lim = G.lim(kind)
        print(f'{kind}: {len(dense)} conditions, all stable {st}, largest peak {p.max():.2f} (limit {lim:.2f}) at {np.round(dense[i], 1)} mode {j + 1}; conditions above the limit by > 2 %: {(p.max(1) > 1.02 * lim).sum()}')
    for c in ((12.5, 1.25, 4.5), (17.5, 1.75, 4.5), (12.5, 1.75, 22.0), (17.5, 1.25, 22.0), (12.5, 1.25, 70.0), (17.5, 1.75, 70.0)):
        W, o = G.Q.wiener(cell[c[0]], c[1], c[2]), []
        for kind, _, _ in G.KIND:
            for t, (b, a) in (('law', G.ctrl(kind, [c])[:2]), ('PCA', ba(kind, curves(kind, [c])))):
                o.append(f'{kind} {t} {np.sqrt(G.Q.frozen(cell[c[0]], G.C.Controller(kind, b[0], a[0], AR), c[1], c[2]) / W):.3f}')
        print('between', c, 'residual / Wiener:', ', '.join(o), flush=True)


if __name__ == '__main__':
    LS.init()
    dict(modes=modes, conditions=conditions, spikes=spikes, pca=pca, refit=refit, plot=plot, spectra=spectra, check=check)[sys.argv[1]](*sys.argv[2:])
