"""
IIR2 controllers with coefficients that vary smoothly along the modes (nominal conditions of sensitivity_ekarus.py).

usage (config/ekarus, specula env, AO_DEVICE=cuda:N):  python iir_smooth.py run [FLUX ...] | plot
1. loop folded on 2^17 frequencies, condensed into ~750 bins (the spectra are summed in each bin, the filter is constant
   in a bin): J of a mode right to < 1e-3;
2. multistart per mode -> a few local minima; Viterbi choice of the sequence with the least J + penalty;
3. joint Newton on all the modes: sum J_m / W_m + penalty on the trend of f along the modes, W = Wiener bound, f = features below.
Families: 'any' = poles anywhere in the unit disk, 'real' = two real poles, 'slowXX' = complex-conjugate (at most coincident)
poles of modulus > 0.XX for every mode.

STATUS 2026-12-20: UNFINISHED, no setting chosen. Goal: same setting at 1 / 10 / 100 e-, no large lasting jump of the poles AND
zeros along the modes (spikes of single modes are fine), <= 2-3 % on the total in-band residual, not from the low modes.
- 'any', lam 30: +0.07 / 0.10 / 0.31 % (modes 1-30: 0.16 / 0.03 / 0.03 %). 100 e-: transition spread over modes ~150-210;
  still steep at 10 e- (modes ~65-75) and 1 e- (~24-27). Best compromise so far.
- larger lam with LAM_SPIKE 0.3: the jumps come back (a step passes as scatter around the trend).
- slow80 / slow90: the jump only moves to the zeros and to the pole frequency; up to +2.5 % at 100 e-.
- next to try: raise LAM_SPIKE (3 ... 30) together with lam (30 ... 1000), family 'any'.
CHOICE is a placeholder; coeffs_iir2_smooth.{png,pdf,csv} on disk show slow90|10 with older penalty weights: not a result.
"""
import os
import sys
import time
import numpy as np
import torch
import _backend as bk
import ao_control as C
import eb_ekarus as E
import sensitivity_ekarus as Q

N_FINE, BIN, WMAX = 2 ** 17, 0.02, 1e-3
W_DC = 0.2                                              # weight of ln(DC gain) in the features
LAMS = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
LAM_SPIKE, LOW = 0.3, 100
RMIN = dict(slow80=0.80, slow85=0.85, slow90=0.90, slow93=0.93)
FAMS = ('any', 'slow80', 'slow90')
CHOICE = 'slow90|10'                                  # placeholder, see STATUS
D = bk.DEV64


def T(x):
    return bk.t(np.asarray(x, float), bk.F64, D)


# ------------------------------------------------------------------------------------------------ condensed loop
class Cond:
    """Loop seen by the controller cost: same interface as C.Loop for _poly, cost_F, _cl_stable."""
    _poly, cost_F, _cl_stable = C.Loop._poly, C.Loop.cost_F, C.Loop._cl_stable

    def __init__(self, L):
        e = [0.5]
        while e[-1] < L.N / 2 + 0.5:
            e.append(e[-1] + max(1, round(min(BIN * e[-1], WMAX * L.N))))
        n = torch.as_tensor(np.searchsorted(np.array(e), np.arange(L.N // 2 + 1)), device=D)
        K = int(n.max()) + 1
        add = lambda x: torch.zeros(x.shape[:-1] + (K,), dtype=x.dtype, device=D).index_add_(-1, n, x)
        self.Sp, self.Xi = add(L.wts * L.Gam * L.Sp), add(L.wts * L.Xi)
        self.Gam = self.wts = torch.ones(K, dtype=bk.F64, device=D)
        self.var_phi, self.num, self.den = L.var_phi, L.num, L.den
        self.z1 = torch.exp(-2j * np.pi * add(L.wts * L.w) / add(L.wts))
        self.Pd = self._poly(self.num) / self._poly(self.den)


def fine_loop(flux):
    rm, fs = Q.nominal(flux)
    ct, og, _ = Q.controller(flux, 'iir2')
    sp, c = E.spectra(rm), object.__new__(Q.Cell)
    c.L = C.Loop(sp, fs, E.delay(fs), alias_scale=0.0, n_freq=N_FINE)
    one = C.Loop(sp, fs, E.delay(fs), alias_scale=1.0, n_freq=N_FINE)
    c.Aa = (one.Sp - c.L.Sp) / T(sp.var('aa')[:E.NMODES])[:, None]
    c.rm, c.fs, c.r0 = rm, fs, sp.r0
    return c.loop(Q.NOM_S, flux, og), ct


# ------------------------------------------------------------------------------------------------ parametrisations
def to_ba(fam, th):
    """'any': a2 = tanh, a1 = (1 + a2) tanh (the whole stability triangle); 'pair': a2 = sigmoid, a1 = -2 sqrt(a2) tanh."""
    if fam == 'any':
        a2 = torch.tanh(th[..., 3])
        a1 = (1 + a2) * torch.tanh(th[..., 4])
    elif fam == 'real':                                  # two real poles, sum and difference of their artanh
        p1, p2 = torch.tanh(th[..., 3] + torch.nn.functional.softplus(th[..., 4])), torch.tanh(th[..., 3])
        a1, a2 = -(p1 + p2), p1 * p2
    else:
        r2 = RMIN.get(fam, 0.0) ** 2
        a2 = r2 + (1 - r2) * torch.sigmoid(th[..., 3])
        a1 = 2 * a2.sqrt() * torch.tanh(th[..., 4])
    return th[..., :3], torch.stack([torch.ones_like(a1), C.RHO * a1, C.RHO ** 2 * a2], -1)


def from_ba(fam, b, a):
    t = lambda x: np.arctanh(np.clip(x, -1 + 1e-7, 1 - 1e-7))
    a1, a2 = a[..., 1] / C.RHO, a[..., 2] / C.RHO ** 2
    if fam == 'any':
        u, v = t(a2), t(a1 / (1 + a2))
    elif fam == 'real':
        h = np.sqrt(np.maximum(a1 ** 2 / 4 - a2, 1e-6))
        u = t(np.clip(-a1 / 2 - h, -0.999, 0.999))
        d = np.maximum(t(np.clip(-a1 / 2 + h, -0.999, 0.9999)) - u, 1e-3)
        v = np.log(np.expm1(d))
    else:
        r2 = RMIN.get(fam, 0.0) ** 2
        a2 = np.clip(a2, r2 + 0.02 * (1 - r2), 1 - 1e-5)
        u, v = np.log((a2 - r2) / (1 - a2)), t(np.clip(a1 / 2 / np.sqrt(a2), -0.9999, 0.9999))
    return np.concatenate([b, np.stack([u, v], -1)], -1)


def feat(fam, th):
    b, a = to_ba(fam, th)
    dc = b.sum(-1) / a.sum(-1)
    return torch.cat([b, a[..., 1:], W_DC * torch.log(dc.clamp(min=1e-3))[..., None]], -1)


def cost(L, fam, th, sel):
    b, a = to_ba(fam, th)
    c = L._poly(b) / L._poly(a)
    J = L.cost_F(c / (1 + c * L.Pd), sel) / L.W[sel]
    return J, L._cl_stable(b, a) & torch.isfinite(J) & (b.sum(-1) > 0)


# ------------------------------------------------------------------------------------------------ optimisers
def derivs_autograd(L, fam, th, sel):
    """reference for derivs (6 backward passes over every frequency: ~10x slower)."""
    th = th.detach().requires_grad_(True)
    J, ok = cost(L, fam, th, sel)
    g, = torch.autograd.grad(J.sum(), th, create_graph=True)
    H = torch.stack([torch.autograd.grad(g[..., i].sum(), th, retain_graph=i < 4)[0] for i in range(5)], -1)
    return torch.where(ok, J.detach(), torch.inf), torch.nan_to_num(g.detach()), torch.nan_to_num(0.5 * (H + H.mT).detach())


@torch.no_grad()
def _derivs_ba(L, b, a, sel):
    """J / W, gradient and Hessian in y = (b0, b1, b2, a1, a2), closed form. F = N / D, D = A + N P (N, A: polynomials b, a):
    dF/dN = A / D^2, dF/dA = -N / D^2, and every y_i multiplies a power of z^-1, so that all the sums are moments in z^-k."""
    Z = L.z1[:, None] ** torch.arange(5, device=D)
    N, A = b.to(Z.dtype) @ Z[:, :3].mT, a.to(Z.dtype) @ Z[:, :3].mT
    iD = 1 / (A + N * L.Pd)
    F, S = N * iD, L.Sp[sel]
    G = F.conj() * S - L.Xi[sel]
    J = L.var_phi[sel] + ((F.conj() * S - 2 * L.Xi[sel]) * F).real.sum(-1)
    u, v = A * iD ** 2, -N * iD ** 2
    g = 2 * torch.cat([((G * u) @ Z[:, :3]).real, ((G * v) @ Z[:, 1:3]).real], -1)
    G3 = G * iD
    nn, na, aa = (2 * (G3 * x @ Z).real for x in (-2 * L.Pd * u, (N * L.Pd - A) * iD ** 2, -2 * v))
    uu, vv, uv = ((x * S).to(Z.dtype) for x in (u.abs() ** 2, v.abs() ** 2, u.conj() * v))
    uu, vv, up, um = (2 * (x @ y).real for x, y in ((uu, Z[:, :3]), (vv, Z[:, :3]), (uv, Z[:, :3]), (uv, Z[:, :3].conj())))
    H = torch.zeros(J.shape + (5, 5), dtype=J.dtype, device=J.device)
    k = (0, 1, 2, 1, 2)                                  # power of z^-1 of each y_i
    for i in range(5):
        for j in range(i, 5):
            d = k[j] - k[i]
            h = (nn[..., k[i] + k[j]] + uu[..., abs(d)] if j < 3 else aa[..., k[i] + k[j]] + vv[..., abs(d)] if i > 2
                 else na[..., k[i] + k[j]] + (up[..., d] if d >= 0 else um[..., -d]))
            H[..., i, j] = H[..., j, i] = h
    W = L.W[sel]
    return J / W, g / W[..., None], H / W[..., None, None]


def derivs(L, fam, th, sel):
    """J / W, gradient and Hessian in th: closed form in (b, a), then the chain rule of the parametrisation (small tensors)."""
    th = th.detach().requires_grad_(True)
    b, a = to_ba(fam, th)
    y = torch.cat([b, a[..., 1:].expand(b.shape[:-1] + (2,))], -1)
    J, gy, Hy = _derivs_ba(L, b.detach(), a.detach(), sel)
    ok = L._cl_stable(b.detach(), a.detach()) & torch.isfinite(J) & (b.detach().sum(-1) > 0)
    gr = lambda x, **k: torch.autograd.grad(x, th, allow_unused=True, **k)[0]
    Dy = torch.stack([gr(y[..., i].sum(), retain_graph=True) for i in range(5)], -2)      # dy_i / dth_j
    s = gr((gy * y).sum(), create_graph=True)
    C2 = [gr(s[..., i].sum(), retain_graph=True) if s.requires_grad else None for i in range(5)]
    H = Dy.mT @ Hy @ Dy + torch.stack([torch.zeros_like(th) if x is None else x for x in C2], -1)
    return torch.where(ok, J, torch.inf), torch.nan_to_num(s.detach()), torch.nan_to_num(0.5 * (H + H.mT).detach())


def newton(L, fam, th, sel, iters=25, tol=1e-9, chunk=6000):
    """independent damped Newton of every (start, mode) (th: starts x modes x 5, or modes x 5). An element stops after two steps
    with a relative gain < tol, or when the damping explodes; all the elements still moving are one batch."""
    sel = torch.as_tensor(np.asarray(bk.n(sel) if torch.is_tensor(sel) else sel), device=D).expand(th.shape[:-1]).reshape(-1)
    shape, th = th.shape, th.detach().reshape(-1, th.shape[-1]).clone()
    Jo = torch.empty(len(th), dtype=th.dtype, device=D)
    for part in torch.arange(len(th), device=D).split(chunk):
        idx, x0 = part, th[part]
        J, g, H = derivs(L, fam, x0, sel[idx])
        mu0 = 1e-3 * torch.linalg.eigvalsh(H).abs().amax(-1).clamp(min=1e-12)
        mu, small = mu0.clone(), torch.zeros(len(idx), device=D)
        Jo[idx] = J
        for _ in range(iters):
            e, V = torch.linalg.eigh(H)
            x = x0 - (V @ ((V.mT @ g[..., None]) / (e.abs() + mu[..., None])[..., None]))[..., 0]
            Jx, gx, Hx = derivs(L, fam, x, sel[idx])
            ok = Jx < J
            small = torch.where(ok & (J - Jx < tol * J.abs()), small + 1, torch.where(ok, 0 * small, small))
            x0, J, g, H = (torch.where(ok.reshape(ok.shape + (1,) * (n.dim() - 1)), n, o) for n, o in ((x, x0), (Jx, J), (gx, g), (Hx, H)))
            mu = torch.where(ok, mu / 3, mu * 4)
            th[idx], Jo[idx] = x0, J
            go = (small < 2) & (mu < 1e12 * mu0)
            if not bool(go.any()):
                break
            idx, x0, J, g, H, mu, mu0, small = (q[go] for q in (idx, x0, J, g, H, mu, mu0, small))
    return th.reshape(shape), Jo.reshape(shape[:-1])


def penalty(M, lam):
    """matrix of min over the trend t of sum |f - t|^2 LAM_SPIKE / lam + sum w |t_m - t_(m-1)|^2: the trend pays lam for its
    steps, the scatter of the single modes around it only LAM_SPIKE; w ~ mode: the trend is smooth in ln(mode)."""
    w = torch.arange(1, M, device=D, dtype=bk.F64) / LOW
    z = torch.zeros(M, dtype=bk.F64, device=D)
    d = z.clone()
    d[:-1] += w
    d[1:] += w
    A, c = torch.diag(d) - torch.diag(w, 1) - torch.diag(w, -1), LAM_SPIKE / lam
    I = torch.eye(M, dtype=bk.F64, device=D)
    return c * (I - c * torch.linalg.inv(c * I + A))


def joint(L, fam, th, lam, iters=150):
    """all the modes at once (dense 5 M x 5 M system, Gauss-Newton for the penalty)."""
    M, sel = len(th), torch.arange(len(th), device=D)
    DT = penalty(M, lam)
    pen = lambda f: lam * (f * (DT @ f)).sum()
    J, g, H = derivs(L, fam, th, sel)
    f, mu = feat(fam, th), 1e-3
    tot = float(J.sum() + pen(f))
    for it in range(iters):
        Jf = torch.func.vmap(torch.func.jacfwd(lambda t: feat(fam, t)))(th)                   # (M, 6, 5)
        e, V = torch.linalg.eigh(H)
        A = 2 * lam * torch.einsum('mki,mn,nkj->minj', Jf, DT, Jf).reshape(5 * M, 5 * M)
        B = V @ torch.diag_embed(e.abs()) @ V.mT
        A = A + torch.block_diag(*B)
        rhs = g + 2 * lam * torch.einsum('mki,mn,nk->mi', Jf, DT, f)
        acc = False
        for _ in range(12):
            x = th - torch.linalg.solve(A + mu * torch.diag(torch.diagonal(A) + 1e-9), rhs.reshape(-1)).reshape(M, 5)
            Jx, ok = cost(L, fam, x, sel)
            fx = feat(fam, x)
            new = float(Jx.sum() + pen(fx)) if bool(ok.all()) else np.inf
            if new < tot:
                acc = True
                break
            mu *= 4
        if not acc:
            break
        th, f, mu, d, tot = x, fx, mu / 5, tot - new, new
        if d < 1e-6:
            break
        J, g, H = derivs(L, fam, th, sel)
    return th, it + 1


def viterbi(f, ex, lam):
    """f (start, mode, feature), ex (start, mode): start chosen for every mode."""
    V, P = ex[:, 0], []
    for m in range(1, ex.shape[1]):
        v, p = (V[None] + lam * ((f[:, None, m] - f[None, :, m - 1]) ** 2).sum(-1)).min(1)
        P.append(p)
        V = v + ex[:, m]
    k = [int(V.argmin())]
    for p in P[::-1]:
        k.append(int(p[k[-1]]))
    return torch.as_tensor(k[::-1], device=D)


def poles_zeros(b, a, fs):
    """moduli (sorted) and frequency [Hz] of the poles and zeros."""
    out = {}
    for n, c in (('p', a), ('z', b)):
        r = np.array([np.roots(x) for x in c])
        m = np.sort(np.abs(r), 1)
        out.update({f'{n}2': m[:, 0], f'{n}1': m[:, 1], f'{n}f': np.abs(np.angle(r)).max(1) * fs / 2 / np.pi})
    return out


def jumps(b, a, fs, k=6):
    """largest lasting change (median of the k modes after - median of the k before) of every quantity, with its mode."""
    q = dict(dc=np.log10(b.sum(1) / a.sum(1)), **poles_zeros(b, a, fs))
    s = {}
    for n, x in q.items():
        d = np.array([abs(np.median(x[m:m + k]) - np.median(x[m - k:m])) for m in range(k, len(x) - k)])
        s[n] = f'{d.max():.2f}@{d.argmax() + k + 1}'
    return ' '.join(f'{n} {v}' for n, v in s.items())


def run(flux):
    L, ct = fine_loop(flux)
    K, M = Cond(L), np.arange(E.NMODES)
    W = L.bound('siso')['J']
    K.W = T(W)
    J0, out = L.cost(ct), dict(W=W, b0=ct.b, a0=ct.a, J0=L.cost(ct))
    th0, fam0 = C._starts('iir2', 6, 1)
    b, a = (bk.n(x) for x in C._theta_to_ba('iir2', T(th0), torch.as_tensor(fam0, device=D)))
    pick = [0, 1, 2, 3, 5, 7, 8, 13]
    for fam in FAMS:
        t0 = time.time()
        r = [newton(K, fam, T(from_ba(fam, b[pick], a[pick]))[:, None].expand(-1, len(m), -1).clone(), m) for m in np.array_split(M, 7)]
        TH, J = torch.cat([x[0] for x in r], 1), torch.cat([x[1] for x in r], 1)
        ex = torch.nan_to_num(J - J.amin(0), nan=1e6, posinf=1e6)
        Jb = float((J.amin(0) * K.W).sum())
        print(f'{flux:g} e- {fam}: best of every mode {100 * (np.sqrt(Jb / J0.sum()) - 1):+.3f}% ({time.time() - t0:.0f} s)', flush=True)
        th = None
        for lam in LAMS:
            t0, best = time.time(), None
            for x in [TH[viterbi(feat(fam, TH), ex, lam), torch.arange(len(M), device=D)]] + ([th] if th is not None else []):
                y, it = joint(K, fam, x, lam)
                f = feat(fam, y)
                v = float(cost(K, fam, y, torch.arange(len(M), device=D))[0].sum() + lam * (f * (penalty(len(M), lam) @ f)).sum())
                best = (v, y, it) if best is None or v < best[0] else best
            th = best[1]
            bb, aa = (bk.n(x) for x in to_ba(fam, th))
            J = L.cost(C.Controller('iir2', bb, aa, M))
            d = np.abs(np.diff(np.c_[bb, aa[:, 1:]], axis=0)).max(1)
            dc = np.abs(np.diff(np.log(bb.sum(1) / aa.sum(1))))
            print(f'  lam {lam:g}: total {100 * (np.sqrt(J.sum() / J0.sum()) - 1):+.3f}%, worst mode variance {100 * ((J / J0).max() - 1):+.1f}% '
                  f'(mode {(J / J0).argmax() + 1}), largest coefficient step {d.max():.3f} at {d.argmax() + 2}, DC gain step x{np.exp(dc.max()):.2f}, '
                  f'{best[2]} it, {time.time() - t0:.0f} s', flush=True)
            band = lambda i, j: 100 * (np.sqrt(J[i:j].sum() / J0[i:j].sum()) - 1)
            print(f'      residual change, modes 1-10 {band(0, 10):+.2f}%, 1-30 {band(0, 30):+.2f}%, 31-100 {band(30, 100):+.2f}%, 101-350 {band(100, 350):+.2f}%')
            print('      jumps:', jumps(bb, aa, Q.nominal(flux)[1]), flush=True)
            out.update({f'{fam}|{lam:g}|b': bb, f'{fam}|{lam:g}|a': aa, f'{fam}|{lam:g}|J': J})
            np.savez(f'{Q.OUT}/iir2_smooth_{flux:g}.npz', **out)


def plot():
    import csv
    import matplotlib.pyplot as plt
    import saeb_figures as S
    m, rows = np.arange(E.NMODES) + 1, []
    fig, ax = S.fig_mm(230, 250, 6, 3, sharex=True, sharey='row')
    for j, flux in enumerate((1.0, 10.0, 100.0)):
        d, fs = np.load(f'{Q.OUT}/iir2_smooth_{flux:g}.npz'), Q.nominal(flux)[1]
        for b, a, col, lw, lb in ((d['b0'], d['a0'], '0.7', 0.6, 'mode by mode'), (d[CHOICE + '|b'], d[CHOICE + '|a'], S.CTRL['iir2'], 1.1, 'smooth')):
            z, dc = poles_zeros(b, a, fs), b.sum(1) / a.sum(1)
            for i, qs in enumerate(((dc,), (z['p1'], z['p2']), (z['pf'],), (z['z1'],), (z['z2'],), (z['zf'],))):
                for k, q in enumerate(qs):
                    ax[i, j].plot(m, q, color=col, lw=lw, label=lb if k == 0 else None)
        rows.append((flux, dc, z, d[CHOICE + '|b'], d[CHOICE + '|a']))
        ax[0, j].set(xscale='log', yscale='log', title=f'{flux:g} e$^-$/ms/subap')
        ax[5, j].set_xlabel('KL mode')
    for i, t in enumerate(('DC gain', 'Pole moduli', 'Pole freq. [Hz]', 'Larger zero\nmodulus', 'Smaller zero\nmodulus', 'Zero freq. [Hz]')):
        ax[i, 0].set_ylabel(t)
    ax[1, 0].set_ylim(0, 1.05)
    ax[2, 0].set_ylim(-3, 80)
    ax[3, 0].set_ylim(0, 1.3)
    ax[4, 0].set_ylim(0, 1.05)
    ax[5, 0].set_ylim(-10, 250)
    ax[0, 0].legend(loc='lower left')
    fig.savefig(f'{Q.OUT}/coeffs_iir2_smooth.png')
    fig.savefig(f'{Q.OUT}/coeffs_iir2_smooth.pdf')
    plt.close(fig)
    with open(f'{Q.OUT}/coeffs_iir2_smooth.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow('flux mode dc_gain pole_mod_1 pole_mod_2 pole_freq_Hz zero_mod_1 zero_mod_2 zero_freq_Hz b0 b1 b2 a1 a2'.split())
        for flux, dc, z, b, a in rows:
            for i in range(E.NMODES):
                w.writerow([f'{flux:g}', i + 1] + [f'{v:.6g}' for v in (dc[i], *(z[n][i] for n in ('p1', 'p2', 'pf', 'z1', 'z2', 'zf')), *b[i], *a[i, 1:])])


if __name__ == '__main__':
    Q.init()
    if sys.argv[1] == 'plot':
        plot()
        sys.exit()
    for x in [float(v) for v in sys.argv[2:]] or (1.0, 10.0, 100.0):
        run(x)
