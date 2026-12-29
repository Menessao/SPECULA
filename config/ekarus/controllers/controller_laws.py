"""
Leaky / IIR2 coefficient laws of EKARUS (see CONTROLLER_LAWS.md): conditions, loop model, per-mode optimum, law parametrisation, polynomial law, figures.
rMod 3; NSUB, NMODES, FS [Hz], LAT [us], EKARUS_DM in the environment (default 40x40, 1400 Hz, delay 1 frame + 1 ms); run_laws.sh runs everything; loop model of sensitivity_ekarus.py. family_pca.py builds the PCA law on top.

usage (config/ekarus/controllers, specula env, AO_DEVICE=cuda:N):
  python controller_laws.py run [WIND ...]   # per-mode optimum of both controllers, every condition of the winds (resumable: skips existing files)
  python controller_laws.py fit KIND         # polynomial law, leaky, then iir2 (it starts from the leaky law of the same margin)
  python controller_laws.py plot             # coefficients along the modes and the conditions, residuals, csv
  python controller_laws.py formulas         # the law written out: global_formulas.md
  python controller_laws.py check            # stability and margin on all of DENSE, residual at 9 conditions between the grid points
MARGIN=none in the environment: closed-loop stability only, no limit on |RTF| (files global_stab_*); otherwise |RTF| <= GM / (GM - 1).
Flux: photoelectrons per ms and per subaperture OF THE SAMPLING (1 e-/ms/subap at 20x20 = 0.25 at 40x40).
Results: results/ekarus/eb_ekarus/NxN_MODESmodes/controller_laws/. opt_V*_s*_f*.npz: wiener (fixed point), W (per-mode Wiener at the IIR2 OG),
KIND|b_opt, a_opt, J_opt (per mode), og, rms_opt (OG tracked); KIND = leaky, iir2.

Per-mode optimum, closed-loop stability only, at the OG fixed point of the controller itself. Leaky: table of (gain, leak) then Newton.
IIR2 (poles and zeros anywhere): multistart Newton (ao_control starts + the leaky optimum), then the best minima of the neighbouring modes as starts.
Polynomial law: every coefficient y = top / (1 + exp(-(c0 T0(u) + c1 T1(u) + ...))), T Chebyshev polynomials of u = 2 ln(mode) / ln(350) - 1;
every c is a polynomial of x_V = ln(V / 14.14) / 0.3466, x_f = ln(z / 14.14) / 1.956, z = flux (seeing / 1.414)^BETA (features 'one_f'),
fitted on the residual of all the conditions at once, with the margin imposed at BETWEEN conditions too.
"""
import os
import sys
import csv
import time
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # modules of config/ekarus
import numpy as np
import torch
import ekarus_setup as EK                    # first: puts config/saeb_core on the path, ekarus defaults
import _backend as bk
import ao_control as C
import saeb_figures as S
import eb_ekarus as E
import sensitivity_ekarus as Q

SEE, WIND, FLUX = (1.0, 1.5, 2.0), (5.0, 10.0, 15.0, 20.0), (2.0, 10.0, 50.0, 100.0)
NC = len(SEE) * len(WIND) * len(FLUX)                                       # conditions
NSUB = int(os.environ.get('NSUB', 40))                                      # pyramid sampling
NM = int(os.environ.get('NMODES', EK.NM[NSUB]))                               # KL modes (NMODES=220: fewer than the default of the sampling)
RM, FS, D, AR = 3.0, float(os.environ.get('FS', 1400)), bk.DEV64, np.arange(NM)     # FS=500 in the environment: frame rate [Hz], results in controller_laws_500Hz/
LAT = float(os.environ.get('LAT', 1000))                                    # LAT=720: delay = 1 frame + LAT [us], results in controller_laws_<FS>Hz_720us/
LAWS = 'controller_laws' + ('' if FS == 1400 and LAT == 1000 else f'_{FS:g}Hz') + ('' if LAT == 1000 else f'_{LAT:g}us')
EXAMPLES = ((15.0, 1.5, 50.0), (20.0, 1.5, 50.0), (20.0, 1.5, 2.0), (10.0, 1.5, 100.0))
COL = {5.0: '#F2A65A', 10.0: '#86B6EF', 15.0: '#2A78D6', 20.0: '#0D366B'}                   # wind
STAB = os.environ.get('MARGIN') == 'none'
SUF = '_stab' if STAB else ''
KIND = (('leaky', 'Leaky', '#000000'), ('iir2', 'IIR2', '#2A78D6'))
LABEL = dict(leaky=('Gain', 'Leak'), iir2=('Gain $b_0$', 'Pole 1', 'Pole 2', 'Zeros, real part', 'Zeros, |imag. part|'))
G_T = np.geomspace(0.02, 1.6, 80)                                           # leaky start table: gain, leak
L_T = 1 - np.r_[np.geomspace(1e-5, 0.1, 40), np.linspace(0.12, 0.9999, 50)]


def init():
    global OUT, V0
    Q.init(NSUB, NM)
    E.LAT = LAT * 1e-6
    C.RHO = C.RHO_LEAK = 1 - 1e-9
    OUT = f'{E.OUT}/{LAWS}'
    os.makedirs(OUT, exist_ok=True)
    a = E.spectra(RM).params['atm']
    V0 = float((np.array(a['frac']) @ np.array(a['v'], float) ** (5 / 3)) ** 0.6)    # V_eff of the profile, scaled to the wind asked


def T(x):
    return bk.t(np.asarray(x, float), bk.F64, D)


def conds():
    return [(v, s, f) for v in WIND for f in FLUX for s in SEE]


def name(v, s, f):
    return f'{OUT}/opt_V{v:g}_s{s:g}_f{f:g}.npz'


def cell(v):
    return Q.Cell(RM, FS, v / V0)


# ------------------------------------------------------------------------------------------------ condensed loop
class Cond:
    """Loop seen by the controller cost, frequencies summed in ~750 bins (J of a mode right to < 1e-3): interface of C.Loop for _poly, cost_F,
    _cl_stable. Cond.cat: several of them as one, condition after condition."""
    _poly, cost_F, _cl_stable = C.Loop._poly, C.Loop.cost_F, C.Loop._cl_stable

    @staticmethod
    def bins(L, BIN=0.02, WMAX=1e-3):
        """bin of every frequency, sum over the bins"""
        e = [0.5]
        while e[-1] < L.N / 2 + 0.5:
            e.append(e[-1] + max(1, round(min(BIN * e[-1], WMAX * L.N))))
        n = torch.as_tensor(np.searchsorted(np.array(e), np.arange(L.N // 2 + 1)), device=D)
        return n, lambda x: torch.zeros(x.shape[:-1] + (int(n.max()) + 1,), dtype=x.dtype, device=D).index_add_(-1, n, x)

    def __init__(self, L):
        n, add = self.bins(L)
        self.Sp, self.Xi, self.var_phi, self.num, self.den = add(L.wts * L.Gam * L.Sp), add(L.wts * L.Xi), L.var_phi, L.num, L.den
        self.Gam = self.wts = torch.ones(self.Sp.shape[-1], dtype=bk.F64, device=D)
        self.z1 = torch.exp(-2j * np.pi * add(L.wts * L.w) / add(L.wts))
        self.Pd = self._poly(self.num) / self._poly(self.den)

    @staticmethod
    def cat(Ks):
        K = Ks[0]
        for k in ('Sp', 'Xi', 'var_phi'):
            setattr(K, k, torch.cat([getattr(x, k) for x in Ks]))
        return K


# ------------------------------------------------------------------------------------------------ per-mode optimum
def gh(K, b, a, sel=slice(None), ms=None, chunk=4000):
    """J of every row (controller b, a on the mode sel), exact gradient and Hessian in the coefficients (b_0 ..., a_1 ...): F = B / D, D = A + B P_d.
    ms: also those of pen = sum over the frequencies of log(|RTF| / ms)^2 where |RTF| = |A / D| > ms. -> [J, g, H] + [pen, g, H]."""
    if len(b) > chunk:
        i = torch.arange(len(K.Sp), device=D)[sel]
        out = [gh(K, b[q], a[q], i[q], ms) for q in torch.arange(len(b), device=D).split(chunk)]
        return [torch.cat(x) for x in zip(*out)]
    nb, na = b.shape[1], a.shape[1] - 1
    z = K.z1[None] ** torch.arange(max(nb, na + 1) * 2 - 1, device=D)[:, None]                 # z^s
    S, X = (K.wts * K.Gam) * K.Sp[sel], K.wts * K.Xi[sel]
    B, A = b.to(z.dtype) @ z[:nb], a.to(z.dtype) @ z[:na + 1]
    iD = 1 / (A + B * K.Pd)
    F = B * iD
    J = K.var_phi[sel] + (S * F.abs() ** 2 - 2 * (F * X).real).sum(-1)
    E, U, V = S * F.conj() - X, A * iD ** 2, -F * iD                             # dF / db_i = z^i U, dF / da_j = z^j V
    m = lambda y: (y @ z.T).real                                                 # sum over the frequencies of y z^s
    ib, ja = torch.arange(nb, device=D), torch.arange(1, na + 1, device=D)
    g = 2 * torch.cat([m(E * U)[:, ib], m(E * V)[:, ja]], 1)
    lag = lambda y, d: torch.where(d >= 0, (y @ z.T).real[:, d.abs()], (y.conj() @ z.T).real[:, d.abs()])     # sum of y z^d, d of any sign
    fill = lambda bb, ba, aa: torch.cat([torch.cat([bb, ba], 2), torch.cat([ba.mT, aa], 2)], 1)
    sb, sm, sa = ib[:, None] + ib, ib[:, None] + ja, ja[:, None] + ja
    E3 = E * iD ** 3
    H = 2 * fill(lag((S * U.abs() ** 2).to(z.dtype), ib[:, None] - ib) - 2 * m(E3 * A * K.Pd)[:, sb],
                 lag(S * U * V.conj(), ib[:, None] - ja) + m(E3 * (B * K.Pd - A))[:, sm],
                 lag((S * V.abs() ** 2).to(z.dtype), ja[:, None] - ja) + 2 * m(E3 * B)[:, sa])
    if ms is None:
        return [J, g, H]
    t = torch.log((A * iD).abs() / ms).clamp(min=0)
    p, gp, Hp = (t ** 2).sum(-1), torch.zeros_like(g), torch.zeros_like(H)
    q = torch.nonzero(p > 0)[:, 0]                                               # few rows are at the margin
    if len(q):
        t, iD, A = t[q], iD[q], A[q]
        dt = torch.cat([-(K.Pd * iD)[:, None] * z[:nb], (1 / A - iD)[:, None] * z[1:na + 1]], 1).real * (t > 0)[:, None]
        gp[q] = 2 * (dt * t[:, None]).sum(-1)
        w = t * iD ** 2
        Hp[q] = 2 * (dt @ dt.mT + fill(m(w * K.Pd ** 2)[:, sb], m(w * K.Pd)[:, sm], m(w - t / A ** 2)[:, sa]))
    return [J, g, H, p, gp, Hp]


def chain(f, th, gc, Hc, extra=None):
    """gradient and Hessian in the parameters th of a function of the coefficients (b, a) = f(th), from those in the coefficients; extra(th): added to it."""
    if (f is any_ba and th.shape[1] == 5 or f is leaky_ba) and extra is None:    # closed form, the hot path of newton
        Jc, H2 = (jac_leaky if f is leaky_ba else jac_iir2)(th, gc)
        return (gc[..., None] * Jc).sum(1), H2 + Jc.mT @ Hc @ Jc
    with torch.enable_grad():
        x = th.detach().requires_grad_(True)
        b, a = f(x)
        c = torch.cat([b, a[:, 1:]], 1)
        Jc = torch.stack([torch.autograd.grad(c[:, i].sum(), x, create_graph=True)[0] for i in range(c.shape[1])], 1)
        g = (gc[..., None] * Jc).sum(1)
        if extra is not None:
            g = g + torch.autograd.grad(extra(x), x, create_graph=True)[0]
        H = torch.stack([torch.autograd.grad(g[:, i].sum(), x, retain_graph=True)[0] for i in range(x.shape[1])], -1)
    Jc = Jc.detach()
    return g.detach(), H + Jc.mT @ Hc @ Jc


def jac_leaky(th, gc):
    """leaky_ba: Jacobian of the coefficients, sum over them of gc * second derivatives."""
    g, y = torch.exp(th[:, 0]), torch.sigmoid(th[:, 1])
    d = -C.RHO_LEAK * y * (1 - y)
    return torch.diag_embed(torch.stack([g, d], -1)), torch.diag_embed(torch.stack([gc[:, 0] * g, gc[:, 1] * d * (1 - 2 * y)], -1))


def jac_iir2(th, gc):
    """the same for any_ba of order 2: a1 = (1 + k2) k1 RHO, a2 = k2 RHO^2, k = tanh(th)."""
    k2, k1, r = torch.tanh(th[:, 3]), torch.tanh(th[:, 4]), C.RHO
    s2, s1 = 1 - k2 ** 2, 1 - k1 ** 2
    Jc, H = torch.zeros(len(th), 5, 5, dtype=th.dtype, device=th.device), torch.zeros(len(th), 5, 5, dtype=th.dtype, device=th.device)
    Jc[:, range(3), range(3)] = 1.0
    Jc[:, 3, 3], Jc[:, 3, 4], Jc[:, 4, 3] = s2 * k1 * r, (1 + k2) * s1 * r, s2 * r ** 2
    H[:, 3, 3] = -2 * k2 * s2 * (gc[:, 3] * k1 * r + gc[:, 4] * r ** 2)
    H[:, 3, 4] = H[:, 4, 3] = gc[:, 3] * s2 * s1 * r
    H[:, 4, 4] = -2 * gc[:, 3] * (1 + k2) * k1 * s1 * r
    return Jc, H


class LeakyTable:
    """J of every mode on the (gain, leak) table at any condition of one Cell: it is linear in the turbulence, the aliasing and the noise."""

    def __init__(self, cl):
        L, z, (n, add) = cl.L, None, Cond.bins(cl.L)
        z = torch.exp(-2j * np.pi * add(L.wts * L.w) / add(L.wts))
        Pd = L._poly(L.num, z) / L._poly(L.den, z)
        St, Sa, X, one = add(L.wts * L.Gam * L.Sp).T, add(L.wts * L.Gam * cl.Aa).T, add(L.wts * L.Xi).T, add(L.wts * L.Gam)
        g, out = T(G_T), []
        for l in L_T:
            ct = g[:, None] / (1 - l * z)
            F = ct / (1 + ct * Pd)
            F2 = F.abs() ** 2
            ok = L._cl_stable(g[:, None], T(np.tile([1, -l], (len(g), 1))))
            out.append((torch.where(ok[:, None], F2 @ St - 2 * (F @ X).real, torch.inf), F2 @ Sa, F2 @ one))
        self.turb, self.alias, self.noise = (torch.stack(x) for x in zip(*out))      # leak, gain(, mode)

    def starts(self, kr, va, nv):
        """(2, modes, 2) logits of (gain, leak): the best point and the best one of another local minimum along the leak."""
        J = kr * self.turb + va * self.alias + nv * self.noise[..., None]
        m, i = J.min(1)                                                          # best gain of every leak
        lo = (m <= torch.nn.functional.pad(m, (0, 0, 1, 0), value=torch.inf)[:-1]) & (m <= torch.nn.functional.pad(m, (0, 0, 0, 1), value=torch.inf)[1:])
        k = torch.where(lo, m, torch.inf).topk(2, 0, largest=False)[1]
        return torch.stack([torch.log(T(G_T))[i.gather(0, k)], T(C._logit(L_T))[k]], -1)


def leaky_ba(th):
    g, l = torch.exp(th[:, :1]), C.RHO_LEAK * torch.sigmoid(th[:, 1:])
    return g, torch.cat([torch.ones_like(l), -l], 1)


def leaky_modes(L, K, th):
    """best minimum of every mode from the starts th (n, NM, 2)."""
    n = len(th)
    x, _ = newton(K, th.reshape(-1, 2), np.tile(AR, n), f=leaky_ba)
    b, a = leaky_ba(x)
    J = torch.nan_to_num(torch.stack([L.cost_F((ct := L._poly(p) / L._poly(q)) / (1 + ct * L.Pd), slice(None)) for p, q in zip(b.reshape(n, NM, 1), a.reshape(n, NM, 2))]), nan=torch.inf)
    i = J.argmin(0)
    x = x.reshape(n, NM, 2)[i, T(AR).long()]
    return x[None], *(bk.n(y) for y in leaky_ba(x))


def any_ba(th):
    """IIR of order n = (P - 1) / 2, poles anywhere inside the unit circle: th = (b_0..b_n, atanh k_n, ..., atanh k_1), k reflection
    coefficients (step-up recursion; IIR2: a2 = k2, a1 = (1 + k2) k1)."""
    n = (th.shape[-1] - 1) // 2
    a = torch.ones_like(th[..., :1])
    for m in range(1, n + 1):
        k = torch.tanh(th[..., 2 * n + 1 - m])[..., None]
        a = torch.cat([a, 0 * k], -1) + k * torch.cat([0 * k, a.flip(-1)], -1)
    return th[..., :n + 1], a * C.RHO ** torch.arange(n + 1, device=th.device)


def any_th(b, a):
    """inverse of any_ba (step-down recursion)."""
    n = a.shape[-1] - 1
    a, ks = a / C.RHO ** np.arange(n + 1), []
    for m in range(n, 0, -1):
        k = np.clip(a[..., m], -1 + 1e-7, 1 - 1e-7)
        ks.append(np.arctanh(k))
        a = (a[..., :m] - k[..., None] * a[..., m:0:-1]) / (1 - k[..., None] ** 2)
    return np.concatenate([b, np.stack(ks, -1)], -1)


def derivs(K, th, sel, f=any_ba):
    """J / W, gradient and Hessian of every element of th (controller f(th) on the mode sel)."""
    b, a = f(th)
    J, gc, Hc = (x / K.W[sel].reshape((-1,) + (1,) * (x.dim() - 1)) for x in gh(K, b, a, sel))
    g, H = chain(f, th, gc, Hc)
    ok = K._cl_stable(b, a) & torch.isfinite(J) & (b.sum(-1) > 0)
    return torch.where(ok, J, torch.inf), torch.nan_to_num(g), torch.nan_to_num(0.5 * (H + H.mT))


def newton(K, th, sel, iters=50, tol=1e-9, chunk=8000, f=any_ba):
    """independent damped Newton of every element of th (n x P) on the mode sel[i]; an element stops after two small steps."""
    sel, th = torch.as_tensor(sel, device=D), th.detach().clone()
    Jo = torch.empty(len(th), dtype=bk.F64, device=D)
    for idx in torch.arange(len(th), device=D).split(chunk):
        x0 = th[idx]
        J, g, H = derivs(K, x0, sel[idx], f)
        mu0 = 1e-3 * torch.linalg.eigvalsh(H).abs().amax(-1).clamp(min=1e-12)
        mu, small = mu0.clone(), torch.zeros(len(idx), device=D)
        Jo[idx] = J
        for _ in range(iters):
            e, V = torch.linalg.eigh(H)
            x = x0 - (V @ ((V.mT @ g[..., None]) / (e.abs() + mu[..., None])[..., None]))[..., 0]
            Jx, gx, Hx = derivs(K, x, sel[idx], f)
            ok = Jx < J
            small = torch.where(ok & (J - Jx < tol * J.abs()), small + 1, torch.where(ok, 0 * small, small))
            x0, J, g, H = (torch.where(ok.reshape(ok.shape + (1,) * (n.dim() - 1)), n, o) for n, o in ((x, x0), (Jx, J), (gx, g), (Hx, H)))
            mu = torch.where(ok, mu / 3, mu * 4)
            th[idx], Jo[idx] = x0, J
            go = (small < 2) & (mu < 1e12 * mu0)
            if not bool(go.any()):
                break
            idx, x0, J, g, H, mu, mu0, small = (q[go] for q in (idx, x0, J, g, H, mu, mu0, small))
    return th, Jo


def iir2_modes(K, starts):
    """best minimum of every mode from starts (n, NM, P), then from the best minima of the modes 1, 2 and 6 away."""
    P = starts.shape[-1]

    def best(th):
        n = len(th)
        th, J = newton(K, th.reshape(-1, P), np.tile(AR, n))
        th, J = th.reshape(n, NM, P), J.reshape(n, NM)
        i = torch.nan_to_num(J, nan=torch.inf).argmin(0)
        return th[i, T(AR).long()], J[i, T(AR).long()]
    th, J = best(starts)
    nb = torch.stack([th[np.clip(AR + d, 0, NM - 1)] for d in (-6, -2, -1, 1, 2, 6)])
    th2, J2 = best(nb)
    return torch.where((J2 < J)[:, None], th2, th)


def optimum(c, cl):
    """both controllers at the OG fixed point of each."""
    v, s, f = c
    (Jw, wn), out = Q.wiener(cl, s, f, full=True), {}                          # wn: mode-weighted residual, the variable of the OG lookup
    out['wiener'] = float(np.sum(Jw))
    cl.table = getattr(cl, 'table', None) or LeakyTable(cl)
    kr, va = (E.A.r0_from_seeing(s) / cl.r0) ** (-5 / 3), T(Q.alias_var(RM, s) / Q.og_perfect(RM, s) ** 2)
    th0, fam0 = C._starts('iir2', 10, 1)
    sb, sa = (bk.n(x) for x in C._theta_to_ba('iir2', T(th0), torch.as_tensor(fam0, device=D)))
    for kind in ('leaky', 'iir2'):
        w2, th = wn, None
        for it in range(15):
            og = Q.og_at(RM, s, w2)
            L = cl.loop(s, f, og)
            K = Cond(L)
            K.W = T(L.bound('siso')['J'])
            if kind == 'leaky':
                th, b, a = leaky_modes(L, K, cl.table.starts(kr, va, T(Q.noise(RM, s, f, FS) / og ** 2)))
            else:
                if th is None:
                    st = np.concatenate([np.repeat(any_th(sb, sa)[:, None], NM, 1), any_th(np.c_[out['leaky|b_opt'], 0 * out['leaky|a_opt']],
                                                                                              np.c_[out['leaky|a_opt'], 0 * AR])[None]])
                    th = iir2_modes(K, T(st))
                else:
                    th = newton(K, th, AR)[0]
                b, a = (bk.n(x) for x in any_ba(th))
                out['W'] = bk.n(K.W)
            J = L.cost(C.Controller(kind, b, a, AR))
            assert np.isfinite(J).all(), f'{kind}: unstable optimum'
            old, w2 = w2, Q.LL.mode_weighted(J)
            if abs(w2 / old - 1) < 1e-4:
                break
        else:
            print('  OG fixed point not converged', kind, c)
        out.update({f'{kind}|b_opt': b, f'{kind}|a_opt': a, f'{kind}|J_opt': J, f'{kind}|og': og,
                    f'{kind}|rms_opt': np.sqrt(Q.frozen(cl, C.Controller(kind, b, a, AR), s, f))})
    return out


def run(*winds):
    for v in winds or WIND:
        cl = None
        for c in [c for c in conds() if c[0] == v and not os.path.exists(name(*c))]:
            cl, t0 = cl or cell(v), time.time()
            d = optimum(c, cl)
            np.savez(name(*c), **d)
            print(*c, f'Wiener {np.sqrt(d["wiener"]):.2f}, leaky {d["leaky|rms_opt"]:.2f}, IIR2 {d["iir2|rms_opt"]:.2f} nm, {time.time() - t0:.0f} s', flush=True)
        del cl
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ law parametrisation
U = 2 * np.log(AR + 1) / np.log(NM) - 1
TOP = dict(leaky=(1.5, 1.0), iir2=(3.0, 1.0, 1.95, 1.0, 1.0))
QS = dict(leaky=('gain', '1-leak'), iir2=('b0', '1-pole1', '1-pole2', 'Re(zero)', 'Im(zero)'))


# direction of the logits along the modes (1: may only grow, -1: only fall, 0: free), up to mode HIGH and above it: one family, no curve turns back
SIGN = dict(leaky=((0, 1), (-1, 1)), iir2=((0, 1, 1, -1, 0), (-1, 1, 1, -1, -1)))
HIGH = 100
TURN, ORDER = 100.0, 100.0                                                  # polynomial law: weights of a reversed slope, of pole 2 above pole 1


def signs(kind):
    """(modes - 1, quantity): direction allowed between a mode and the next."""
    return np.where((AR[1:] + 1 > HIGH)[:, None], SIGN[kind][1], SIGN[kind][0]).astype(float)


def basis(n):
    """Chebyshev polynomials of u = 2 ln(mode) / ln(NM) - 1."""
    return T(np.polynomial.chebyshev.chebvander(U, n - 1))


def to_ba(kind, r):
    """logits r (rows, quantity) of QS -> b, a. Every coefficient y = TOP / (1 + exp(-r)); IIR2: two real poles, a pair of complex zeros."""
    y = T(TOP[kind]) * torch.sigmoid(r)
    o = torch.ones_like(y[:, 0])
    if kind == 'leaky':
        return y[:, :1], torch.stack([o, y[:, 1] - 1], -1)
    g, p1, p2, zr, zi = y[:, 0], 1 - y[:, 1], 1 - y[:, 2], y[:, 3], y[:, 4]
    return g[:, None] * torch.stack([o, -2 * zr, zr ** 2 + zi ** 2], -1), torch.stack([o, -(p1 + p2), p1 * p2], -1)


def rts(x):
    """roots of x0 + x1 z^-1 + x2 z^-2: mean and signed half distance (> 0: two real roots, < 0: imaginary part of a pair)."""
    x0 = np.where(np.abs(x[..., 0]) < 1e-12, 1e-12, x[..., 0])
    m = -x[..., 1] / x0 / 2
    d = m ** 2 - x[..., 2] / x0
    return m, np.sign(d) * np.sqrt(np.abs(d))


def values(kind, b, a):
    """plotted coefficients of any b, a (rows, coefficient): gain, leak / b0, pole 1, pole 2, Re and |Im| of the zeros."""
    if kind == 'leaky':
        return np.stack([b[:, 0], -a[:, 1]], -1)
    (pm, ph), (zm, zh) = rts(a), rts(b)
    return np.stack([b[:, 0], pm + np.maximum(ph, 0), pm - np.maximum(ph, 0), zm, np.maximum(-zh, 0)], -1)


def logits(kind, b, a):
    """inverse of to_ba (approximate where the optimum has complex poles or real zeros), clipped."""
    y = values(kind, b, a)
    y = np.c_[y[:, :1], 1 - y[:, 1:2]] if kind == 'leaky' else np.c_[y[:, :1], 1 - y[:, 1:3], y[:, 3:]]
    y = np.clip(y / np.array(TOP[kind]), 1e-4, 1 - 1e-3)
    return np.log(y / (1 - y))


def peak(K, b, a):
    """max |RTF| of every mode."""
    return (1 / (1 + K._poly(b) / K._poly(a) * K.Pd)).abs().amax(-1)


def gain_margin(K, b, a):
    k = T(np.geomspace(1, 8, 800))
    ok = K._cl_stable(k[:, None, None] * b, a.expand((len(k),) + a.shape))
    return bk.n(k[(ok.to(torch.int64).cumprod(0).sum(0) - 1).clamp(min=0)])


def rms(cl, kind, b, a, s, f):
    """residual [nm] of fixed coefficients, OG tracked."""
    return float(np.sqrt(Q.frozen(cl, C.Controller(kind, b, a, AR), s, f)))


# ------------------------------------------------------------------------------------------------ figures
def logx(x, yl=None):
    from matplotlib.ticker import FuncFormatter
    x.set(xscale='log', xlim=(1, NM))
    x.xaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
    if yl:
        x.set_ylim(yl)


def save(fig, n):
    import matplotlib.pyplot as plt
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{n}.{e}')
    plt.close(fig)


def per_mode(Y, R):
    """residual of every mode, leaky and IIR2 on the same axes. Y: {condition: {label: (line style, J leaky, J IIR2)}}, R: opt files."""
    from matplotlib.ticker import FuncFormatter
    fig, ax = S.fig_mm(230, 190, 2, 2, sharex=True)
    for x, (c, q) in zip(ax.flat, Y.items()):
        x.plot(AR + 1, np.sqrt(R[c]['W']), color='#D62728', lw=1, label=f'Wiener bound: {np.sqrt(R[c]["W"].sum()):.1f} nm')
        for i, (t, col) in enumerate((('Leaky', '#000000'), ('IIR2', '#2A78D6'))):
            for k, v in q.items():
                x.plot(AR + 1, np.sqrt(v[1 + i]), color=col, ls=v[0], lw=1.2 if v[0] == '-' else 1.0, label=f'{t}, {k}: {np.sqrt(v[1 + i].sum()):.1f} nm')
        x.set(yscale='log', title=f'$V_{{eff}}$ {c[0]:g} m/s, seeing {c[1]:g}″, {c[2]:g} e$^-$/ms/subap')
        logx(x)
        x.yaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
        x.legend(fontsize=8, loc='lower left')
    for x in ax[-1]:
        x.set_xlabel('KL mode')
    for x in ax[:, 0]:
        x.set_ylabel('Residual [nm rms]')
    return fig


def spectra(c, kind, ctrls, modes=(5, 20, 100, 300 if NM >= 300 else 200), tag=''):
    """disturbance, noise and aliasing PSDs [nm^2/Hz, one-sided], |RTF|^2 and |NTF|^2 of one controller; every curve at the OG of its optimum.
    ctrls: {label: (colour, line style, b, a)} (all the modes)."""
    v, s, f = c
    d, cl, j = np.load(name(*c)), cell(v), np.array(modes) - 1
    og = d[kind + '|og']
    L, kr = cl.loop(s, f, og, modes=j), (E.A.r0_from_seeing(s) / cl.r0) ** (-5 / 3)
    W = L.bound('siso', return_filter=True)
    cl.L.modes = j
    cl.L.__dict__.pop('_St', None)
    fr = bk.n(L.w) * FS
    turb = bk.n(cl.L._S('pp', L.w).real) * kr * 2 / FS
    va = Q.alias_var(RM, s)[j] / Q.og_perfect(RM, s)[j] ** 2
    alias = bk.n(cl.Aa[bk.t(j, dev=D)]) * va[:, None] * 2 / FS
    nv = Q.noise(RM, s, f, FS)[j] / og[j] ** 2
    from specula.mmlib.utils import radial_order
    n = np.asarray(radial_order(np.arange(E.NMODES)), int)[j]
    fig, ax = S.fig_mm(190, 215, len(j), 2)
    for r in range(len(j)):
        F = {k: (col, ls, (ct := L._poly(T(nb[j[r]])) / L._poly(T(da[j[r]]))) / (1 + ct * L.Pd)) for k, (col, ls, nb, da) in ctrls.items()}
        F['Wiener bound'] = ('#D62728', ':', W['F'][r])
        a, b = ax[r]
        for x, y, col, t in ((a, turb[r], '#8A8F98', f'disturbance, {np.sqrt(float(L.var_phi[r])):.0f} nm rms'), (b, np.full(len(fr), 2 * nv[r] / FS), '#8A8F98', f'noise, {nv[r]:.2g} nm$^2$/frame'),
                             (b, alias[r], '#8E6BBF', f'aliasing, {va[r]:.2g} nm$^2$')):
            x.fill_between(fr[1:], y[1:], 1e-30, color=col, alpha=0.2, lw=0)
            x.loglog(fr[1:], y[1:], color=col, lw=0.9, alpha=0.8, label=t)
        a.set(ylabel='PSD [nm$^2$/Hz]', ylim=(1e-7, 1e5))
        b.set(ylabel='PSD [nm$^2$/Hz]', ylim=(1e-7, 1e1))
        for x, rtf in ((a, True), (b, False)):
            y = x.twinx()
            for k, (col, ls, F_) in F.items():
                TF = 1 - F_ * L.Pd if rtf else F_ * L.Pd
                y.loglog(fr[1:], bk.n(TF.abs() ** 2).ravel()[1:], color=col, ls=ls, lw=1.5,
                         label=f'{k}: {np.sqrt(float(L.cost_F(F_[None], slice(r, r + 1)))):.2f} nm' if rtf else k)
            y.set(ylabel='|RTF|$^2$' if rtf else '|NTF|$^2$', ylim=(1e-8, 1e2) if rtf else (1e-4, 1e2))
            y.grid(False)
            x.set(xlim=(fr[1:][fr[1:] >= 0.1][0], FS / 2), title=f'KL mode {modes[r]} (radial order {n[r]}): ' + ('disturbance, |RTF|$^2$' if rtf else 'noise, aliasing, |NTF|$^2$'))
            h, t = (p + q for p, q in zip(x.get_legend_handles_labels(), y.get_legend_handles_labels() if rtf else ([], [])))
            (y if rtf else x).legend(h, t, loc='lower center' if rtf else 'lower left', fontsize=8.5, frameon=True, framealpha=0.85, edgecolor='none')
            if r == len(j) - 1:
                x.set_xlabel('Frequency [Hz]')
    fig.suptitle(f'{dict((k, t) for k, t, _ in KIND)[kind]}: {f:g} e$^-$/ms/subap, seeing {s:g}″, $V_{{eff}}$ {v:g} m/s, rMod {RM:.0f}, {FS:.0f} Hz, delay {E.delay(FS):.1f} frames', fontsize=11)
    save(fig, f'{tag}spectra_{kind}_V{v:g}_s{s:g}_f{f:g}')




# ------------------------------------------------------------------------------------------------ polynomial law (global)
GM = dict(leaky=1.25, iir2=1.5)                                                 # gain margin >= GM, phase margin >= 11.5 / 19 deg (leaky 1.3 until 2026-12-29)
FEATS = dict(quad_f=((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 2), (1, 0, 1)))    # powers of x_V, x_s, x_f
FEATS['quad'] = FEATS['quad_f'] + ((2, 0, 0), (0, 2, 0), (1, 1, 0), (0, 1, 1))
FEATS['one_f'] = ((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 1))          # seeing and flux through one variable
FEATS['one_fv'] = FEATS['one_f'] + ((2, 0, 0),)
BETA = 0.65                                                                       # seeing x 2 acts like flux x 2^BETA (noise against turbulence)
CHOICE = dict(leaky=(3, 'one_f'), iir2=(4, 'one_fv'))      # Chebyshev terms along the modes, features of the conditions (IIR2: x_V^2 needed from 5 to 20 m/s)
BETWEEN = [(v, s, f) for v in (5., 7., 10., 12.5, 15., 17.5, 20.) for s in (1., 2.) for f in (4.5, 14., 20., 27., 38., 70.)] + [(v, s, 100.) for v in (6., 7.5, 8.75, 12.5, 17.5) for s in (1., 2.)]   # margin only
SUB = np.r_[0:30, 30:NM:10]                                                      # modes of BETWEEN
DENSE_V = np.r_[5, 6.25, 7.5, 8.75, np.linspace(10, 20, 9)]
DENSE = [(v, s, f) for v in DENSE_V for s in np.linspace(1, 2, 7) for f in np.geomspace(2, 100, 13)]
RHO = 300.0                                                                       # weight of the margin penalty


def lim(kind):
    """largest |RTF| allowed."""
    return np.inf if STAB else GM[kind] / (GM[kind] - 1)


def fname(kind):
    return f'{OUT}/global{SUF}_{kind}.npz'


def phi(cs, feats):
    if feats.startswith('one_f'):
        cs = [(v, 2 ** 0.5, f * (s / 2 ** 0.5) ** BETA) for v, s, f in cs]
    x = np.log(np.array(cs, float) / np.sqrt([200, 2, 200])) / np.log([2 ** 0.5, 2 ** 0.5, 50 ** 0.5])
    return np.stack([np.prod(x ** np.array(p), 1) for p in FEATS[feats]], 1)


def law(kind, cs, th=None):
    """logit curves (condition, mode, quantity) of the law in use (or of th)."""
    n, k = CHOICE[kind]
    th = np.load(fname(kind))['th'] if th is None else th
    return np.einsum('mk,ckq->cmq', bk.n(basis(n)), np.einsum('cj,jkq->ckq', phi(cs, k), th))


def ctrl(kind, cs):
    """b, a (condition, mode, coefficient) of the law."""
    r = law(kind, cs)
    b, a = to_ba(kind, T(r.reshape(-1, r.shape[2])))
    return bk.n(b).reshape(len(cs), NM, -1), bk.n(a).reshape(len(cs), NM, -1)


def stack(kind, cs=None):
    """condensed loops of the conditions one after the other (at the OG of the optimum), optimum of every mode, opt files."""
    cs, Ks, R, cl = cs or conds(), [], [], {}
    for c in cs:
        R.append(np.load(name(*c)))
        cl = cl if c[0] in cl else {c[0]: cell(c[0])}
        Ks.append(Cond(cl[c[0]].loop(c[1], c[2], R[-1][kind + '|og'])))
    return Cond.cat(Ks), T(np.array([q[kind + '|J_opt'] for q in R])), R


def solve(K, kind, J0, A, x, ms, slope, iters=80):
    """damped Newton with the exact Hessian; r = A x (condition x mode, parameter). Rows past J0 (BETWEEN): margin only.
    slope: (S, sign), S x = slope of the logits along ln(mode)."""
    S_, sg = slope
    nq, W = x.shape[1], (0.5 / J0.sum(1, keepdim=True) + 0.5 / J0 / NM).reshape(-1) / len(J0)
    W = torch.nn.functional.pad(W, (0, len(A) - len(W)))

    def extra(r):                                                               # size of the logits; IIR2: pole 1 >= pole 2
        v = 1e-7 * (r ** 2).mean()
        return v if kind != 'iir2' else v + ORDER * ((TOP[kind][2] * torch.sigmoid(r[:, 2]) - torch.sigmoid(r[:, 1])).clamp(max=0) ** 2).mean()

    def ev(x, grad=True):
        r = A @ x
        b, a = to_ba(kind, r)
        z = (sg * (S_ @ x)).clamp(max=0)
        turn, m = TURN * (z ** 2).mean(0).sum(), RHO / K.Sp.numel()
        if grad:
            J, g, h, p, gp, hp = gh(K, b, a, ms=ms)
        else:
            c = K._poly(b) / K._poly(a)
            F = 1 / (1 + c * K.Pd)
            J, p = K.cost_F(c * F), (torch.log(F.abs() / ms).clamp(min=0) ** 2).sum(-1)
        if not bool((K._cl_stable(b, a) & torch.isfinite(J)).all()):
            return np.inf, None, None
        v = float((W * J).sum() - 1 + m * p.sum() + extra(r) + turn)
        if not grad:
            return v, None, None
        g, h = chain(lambda r: to_ba(kind, r), r, W[:, None] * g + m * gp, W[:, None, None] * h + m * hp, extra)
        HH = torch.einsum('rp,rij,rq->piqj', A, h, A)
        for q in range(nq):
            HH[:, q, :, q] += 2 * TURN / len(S_) * (S_.mT * ((z[:, q] < 0) * sg[:, q] ** 2)) @ S_
        gt = 2 * TURN / len(S_) * S_.mT @ (sg * z)
        return v, (A.mT @ g + gt).reshape(-1), HH.reshape(A.shape[1] * nq, -1)

    (v, g, h), mu = ev(x), 1e-3
    for _ in range(iters if np.isfinite(v) else 0):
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


def fit(kind):
    """starts: per-condition Chebyshev fits of the optimum fitted over the conditions (all, and with the 2 e- conditions weak); MARGIN=none: also
    the law with the margin (run that first)."""
    cs, (n, k) = conds(), CHOICE[kind]
    t0, (K, J0, R), ms, F, B = time.time(), stack(kind), lim(kind), phi(cs, k), bk.n(basis(n))
    for q in ('Sp', 'Xi', 'var_phi'):
        x = getattr(K, q)
        setattr(K, q, torch.cat([x, x.new_zeros((len(BETWEEN) * len(SUB),) + x.shape[1:])]))
    A = T(np.concatenate([np.einsum('cj,mk->cmjk', p, b).reshape(len(p) * len(b), -1) for p, b in ((F, B), (phi(BETWEEN, k), B[SUB]))]))
    i = np.unique(np.geomspace(1, NM - 1, 60).astype(int)) - 1                      # slopes: these modes, all the conditions of the fit
    dB = (B[i + 1] - B[i]) / np.diff(np.log(AR + 1))[i][:, None]
    slope = (T(np.concatenate([np.einsum('cj,mk->cmjk', p, dB).reshape(len(p) * len(i), -1) for p in (F, phi(BETWEEN, k))])),
             T(np.tile(signs(kind)[i], (len(F) + len(BETWEEN), 1))))
    c0 = np.array([np.linalg.lstsq(B, logits(kind, q[kind + '|b_opt'], q[kind + '|a_opt']), rcond=None)[0] for q in R]).reshape(len(cs), -1)
    f, mg = np.array(cs)[:, 2], fname(kind).replace('_stab', '')
    starts = [T(np.linalg.lstsq(F * w[:, None], c0 * w[:, None], rcond=None)[0].reshape(-1, len(QS[kind]))) for w in (np.ones(len(cs)), np.where(f > 2, 1, 1e-2))]
    starts += [T(np.load(mg)['th'].reshape(-1, len(QS[kind])))] if STAB and os.path.exists(mg) else []
    if kind == 'iir2':                                                              # the leaky law as an IIR2 (pole 2 = 0, zeros near 0): stable
        g, l = (bk.n(y).reshape(len(cs), NM) for y in torch.sigmoid(T(law('leaky', cs))).unbind(-1))
        y = np.stack([g * TOP['leaky'][0] / TOP[kind][0], l, *(np.full_like(g, v / t) for v, t in zip((1, 0.05, 0.05), TOP[kind][2:]))], -1).clip(1e-4, 1 - 1e-3)
        safe = T(np.linalg.lstsq(F, np.linalg.lstsq(B, np.log(y / (1 - y)).transpose(1, 0, 2).reshape(NM, -1), rcond=None)[0].reshape(n, len(cs), -1)
                                 .transpose(1, 0, 2).reshape(len(cs), -1), rcond=None)[0].reshape(-1, len(QS[kind])))
        starts.append(safe)
    best, stable = None, lambda x: bool(K._cl_stable(*to_ba(kind, A @ x)).all())
    for x in starts:
        if kind == 'iir2':                                                          # unstable start: towards the leaky law
            x = next((y for t in np.linspace(1, 0, 21) if stable(y := safe + t * (x - safe))), x)
        for _ in range(80):                                                         # still unstable: lower the gains
            if stable(x):
                break
            x[0, 0] -= 0.1
        x, val = solve(K, kind, J0, A, x, ms, slope)
        print(f'  {kind} start: cost {val:.4f}')
        best = (val, x) if best is None or val < best[0] else best
    x, t = best[1], ms
    for _ in range(4):                                                              # the penalty lets a small excess: tighten its target
        b, a = to_ba(kind, A @ x)
        m = float(peak(K, b, a).max())
        if m <= ms * 1.002:
            break
        t *= ms / m * 0.999
        x = solve(K, kind, J0, A, x, t, slope)[0]
    th = bk.n(x).reshape(F.shape[1], n, -1)
    c = K._poly(b) / K._poly(a)
    l = 100 * (np.sqrt(bk.n(K.cost_F(c / (1 + c * K.Pd)))[:NC * NM].reshape(NC, NM).sum(1) / bk.n(J0).sum(1)) - 1)
    np.savez(fname(kind), th=th)
    print(f'{kind}: extra residual (OG of the optimum) mean {l.mean():.2f}, max {l.max():.2f} %; peak {m:.2f}, {time.time() - t0:.0f} s', flush=True)


def plot():
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator
    m, cs, FL = AR + 1, conds(), FLUX
    R, cl, G = {c: np.load(name(*c)) for c in cs}, {v: cell(v) for v in WIND}, {}
    YL = dict(leaky=((0, 1.0), (-0.02, 1.02)), iir2=((0, 2.6), (0.4, 1.02), (-1.02, 1.02), (-0.1, 1.0), (-0.02, 0.8)))
    win = [Line2D([], [], color=COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in WIND]
    mg = '' if STAB else ', margin {:g}'
    for kind, _, _ in KIND:
        b, a = ctrl(kind, cs)
        for i, c in enumerate(cs):
            L = cl[c[0]].loop(c[1], c[2], R[c][kind + '|og'])
            G[kind, c] = dict(J=L.cost(C.Controller(kind, b[i], a[i], AR)), rms=rms(cl[c[0]], kind, b[i], a[i], c[1], c[2]),
                              gm=gain_margin(L, T(b[i]), T(a[i])).min(), pk=float(peak(L, T(b[i]), T(a[i])).max()), y=values(kind, b[i], a[i]))
        nq, ms, fl = len(LABEL[kind]), (3, 30, 100, NM - 50), np.geomspace(2, 100, 40)
        fig, ax = S.fig_mm(230, 50 + 38 * nq, nq, len(FL), sharex=True, sharey='row')              # along the modes
        fg, bx = S.fig_mm(230, 50 + 38 * nq, nq, len(ms), sharex=True, sharey='row')               # along the conditions
        fam = f'{OUT}/family{SUF}_{kind}.npz'                                       # family_pca.py spikes: the free optimum jumps between two near-equal solutions
        fam = np.load(fam)['r'] if os.path.exists(fam) else None
        for c in [c for c in cs if c[1] == 1.5]:
            o = values(kind, *((R[c][kind + '|b_opt'], R[c][kind + '|a_opt']) if fam is None else (bk.n(z) for z in to_ba(kind, T(fam[cs.index(c)])))))
            for r in range(nq):
                x = ax[r, FL.index(c[2])]
                x.plot(m, o[:, r], color=COL[c[0]], lw=0.9, ls='--', alpha=0.7, zorder=1)
                x.plot(m, G[kind, c]['y'][:, r], color=COL[c[0]], lw=1.6)
                logx(x, YL[kind][r])
        for v in WIND:
            for s, ls in zip(SEE, ('--', '-', ':')):
                bb, aa = (z[:, np.array(ms) - 1] for z in ctrl(kind, [(v, s, f) for f in fl]))
                y = np.stack([values(kind, bb[:, j], aa[:, j]) for j in range(len(ms))], 1)
                for j in range(len(ms)):
                    for r in range(nq):
                        bx[r, j].plot(fl, y[:, j, r], color=COL[v], ls=ls, lw=1.4)
        for j in range(4):
            ax[0, j].set_title(f'{FL[j]:g} e$^-$/ms/subap', fontsize=9.5)
            bx[0, j].set_title(f'KL mode {ms[j]}', fontsize=9.5)
            ax[-1, j].set_xlabel('KL mode')
            bx[-1, j].set_xlabel('Flux [e$^-$/ms/subap]')
            for r in range(nq):
                bx[r, j].set(xscale='log', ylim=YL[kind][r])
                bx[r, j].set_xticks(FL, [f'{f:g}' for f in FL])
                bx[r, j].xaxis.set_minor_locator(NullLocator())
        for r, t in enumerate(LABEL[kind]):
            ax[r, 0].set_ylabel(t)
            bx[r, 0].set_ylabel(t)
        fig.legend(handles=win + [Line2D([], [], color=S.GREY, lw=1.6, label='polynomial law' + mg.format(GM[kind])), Line2D([], [], color=S.GREY, ls='--', lw=0.9, label='each mode optimised' + (', free' if fam is None else ', one family'))],
                   loc='outside lower center', ncol=3, fontsize=9.5)
        fg.legend(handles=win + [Line2D([], [], color=S.GREY, ls=l, lw=1.5, label=f'seeing {s:g}″') for s, l in zip(SEE, ('--', '-', ':'))], loc='outside lower center', ncol=3, fontsize=9.5)
        for f, t in ((fig, 'coeffs'), (fg, 'vs_conditions')):
            f.suptitle(f'Seeing 1.5″, {FS:g} Hz', fontsize=10.5) if t == 'coeffs' else None
            save(f, f'global{SUF}_{kind}_{t}')
    fig, ax = S.fig_mm(65 * len(WIND), 180, 3, len(WIND), sharex=True, sharey=True)
    for r, s in enumerate(SEE):
        for j, v in enumerate(WIND):
            x, wn = ax[r, j], np.array([np.sqrt(float(R[v, s, f]['wiener'])) for f in FL])
            x.axhline(1, color='#D62728', lw=1.2, label='Wiener bound')
            for kind, t, col in KIND:
                x.plot(FL, [float(R[v, s, f][kind + '|rms_opt']) for f in FL] / wn, color=col, ls=':', marker='o', ms=3, lw=1.5, label=f'{t}, optimum of each mode')
                x.plot(FL, [G[kind, (v, s, f)]['rms'] for f in FL] / wn, color=col, marker='o', ms=3, lw=1.6, label=f'{t}, polynomial law' + mg.format(GM[kind]))
            x.set(xscale='log', title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
            x.set_xticks(FL, [f'{f:g}' for f in FL])
            x.xaxis.set_minor_locator(NullLocator())
            if j == 0:
                x.set_ylabel('Residual / Wiener bound')
            if r == 2:
                x.set_xlabel('Flux [e$^-$/ms/subap]')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=9)
    save(fig, f'global{SUF}_residual')
    save(per_mode({c: {'optimum of each mode': (':', R[c]['leaky|J_opt'], R[c]['iir2|J_opt']), 'polynomial law': ('-', G['leaky', c]['J'], G['iir2', c]['J'])} for c in EXAMPLES}, R),
           f'global{SUF}_residual_per_mode')
    with open(f'{OUT}/global{SUF}_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'controller', 'wiener [nm]', 'optimum [nm]', 'law [nm]', 'loss vs optimum %', 'smallest gain margin', 'peak |RTF|'])
        for kind, _, _ in KIND:
            l = []
            for c in cs:
                g, o = G[kind, c], float(R[c][kind + '|rms_opt'])
                l.append(100 * (g['rms'] / o - 1))
                w.writerow([*c, kind, *(f'{x:.2f}' for x in (float(np.sqrt(R[c]['wiener'])), o, g['rms'], l[-1], g['gm'], g['pk']))])
            print(f'{kind}: extra residual mean {np.mean(l):.2f}, max {max(l):.2f} % at {cs[int(np.argmax(l))]}; by flux', *(f'{np.mean([x for x, c in zip(l, cs) if c[2] == f]):.1f}' for f in FL),
                  f'; gain margin >= {min(G[kind, c]["gm"] for c in cs):.2f}, peak <= {max(G[kind, c]["pk"] for c in cs):.2f}; examples', *(f'{G[kind, c]["rms"]:.1f}' for c in EXAMPLES))


def formulas():
    o = ['# EKARUS polynomial law of the controller coefficients', '', 'V 5-20 m/s, seeing 1-2", flux 2-100 e-/ms/subap, KL modes m = 1-' + f'{NM} ({NSUB}x{NSUB} pyramid, {FS:g} Hz, delay {E.delay(FS):.2f} frames). `config/ekarus/controllers/controller_laws.py`, '
         + ('closed-loop stability only.' if STAB else f'stability margin {GM["leaky"]:g} (leaky), {GM["iir2"]:g} (IIR2): |RTF| <= GM / (GM - 1).'), '', '```',
         'y(m) = top / (1 + exp(-z(m)))', 'z(m) = c0 + c1 u + c2 (2u^2 - 1) + c3 (4u^3 - 3u)        u = 2 ln(m) / ln(' + f'{NM}) - 1',
         'c_i  = sum over the terms of the tables of a_i,term * term', 'x_V = ln(V / 14.142) / 0.34657     x_f = ln(flux_eff / 14.142) / 1.95601',
         f'flux_eff = flux * (seeing / 1.4142)^{BETA:g}   (seeing x 2 acts like flux x {2 ** BETA:.2f})', '',
         'Leaky: C(z) = g / (1 - leak z^-1)', 'IIR2:  C(z) = b0 (1 - 2 x z^-1 + (x^2 + y^2) z^-2) / ((1 - p1 z^-1)(1 - p2 z^-1))     x, y: real and imaginary part of the zeros', '```']
    for kind, t, _ in KIND:
        n, k = CHOICE[kind]
        th, tm = np.load(fname(kind))['th'], [' '.join(f'{v}^{p}' if p > 1 else v for v, p in zip(('x_V', 'x_s', 'x_f'), q) if p) or '1' for q in FEATS[k]]
        for q, c in enumerate(QS[kind]):
            o += ['', f'## {t}: {c}, top = {TOP[kind][q]:g}', '', '| | ' + ' | '.join(tm) + ' |', '|---' * (len(tm) + 1) + '|']
            o += [f'| c{i} | ' + ' | '.join(f'{x:.3f}' for x in th[:, i, q]) + ' |' for i in range(n)]
    open(f'{OUT}/global{SUF}_formulas.md', 'w').write('\n'.join(o) + '\n')


def check(law_ba=None, label='law'):
    """margin and stability on DENSE (they depend on the controller and the delay only), residual / Wiener at 9 conditions never fitted."""
    law_ba = law_ba or ctrl
    cl = {v: cell(v) for v in (7.0, 12.5, 15.0, 17.5)}
    L = cl[15.0].loop(1.5, 50.0, np.load(name(15.0, 1.5, 50.0))['iir2|og'])
    for kind, _, _ in KIND:
        b, a = law_ba(kind, DENSE)
        p, st = [], True
        for x, y in ((T(b[i:i + 4].reshape(-1, b.shape[2])), T(a[i:i + 4].reshape(-1, a.shape[2]))) for i in range(0, len(b), 4)):
            p.append(bk.n(peak(L, x, y)).reshape(-1, NM))
            st &= bool(L._cl_stable(x, y).all())
        p = np.concatenate(p)
        i, j = np.unravel_index(p.argmax(), p.shape)
        print(f'{label} {kind}: {len(DENSE)} conditions, all stable {st}, largest peak {p.max():.2f} (limit {lim(kind):.2f}) at {np.round(DENSE[i], 2)} mode {j + 1}')
    for c in ((7.0, 1.25, 4.5), (7.0, 1.75, 22.0), (7.0, 1.25, 70.0), (12.5, 1.25, 4.5), (17.5, 1.75, 4.5), (12.5, 1.75, 22.0), (17.5, 1.25, 22.0), (12.5, 1.25, 70.0), (17.5, 1.75, 70.0)):
        wn = Q.wiener(cl[c[0]], c[1], c[2])
        print(c, 'residual / Wiener:', ', '.join(f'{kind} {np.sqrt(rms(cl[c[0]], kind, *(x[0] for x in law_ba(kind, [c])), c[1], c[2]) ** 2 / wn):.3f}' for kind, _, _ in KIND), flush=True)


if __name__ == '__main__':
    init()
    f = dict(run=run, fit=fit, plot=plot, formulas=formulas, check=check)[sys.argv[1]]
    f(*[float(x) for x in sys.argv[2:]] if f is run else sys.argv[2:])
