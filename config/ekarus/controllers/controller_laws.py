"""
Leaky / IIR2 coefficient laws of EKARUS (see CONTROLLER_LAWS.md): conditions, loop model, per-mode optimum, law parametrisation, polynomial law, figures.
40x40 pyramid, 350 KL modes (NSUB=20 in the environment: 20x20, 220 modes), rMod 3, 1400 Hz, delay 1 frame + 1 ms; loop model of sensitivity_ekarus.py. family_pca.py builds the PCA law on top.

usage (config/ekarus/controllers, specula env, AO_DEVICE=cuda:N):
  python controller_laws.py run [WIND ...]   # per-mode optimum of both controllers, every condition of the winds (resumable: skips existing files)
  python controller_laws.py iir3 [WIND ...]  # IIR3 optimum of each mode added to the opt files (check: distance to Wiener)
  python controller_laws.py fit KIND         # polynomial law, leaky | iir2 | iir3 (iir3: MARGIN=none only, after iir3 and fit iir2)
  python controller_laws.py plot             # coefficients along the modes and the conditions, residuals, csv
  python controller_laws.py formulas         # the law written out: global_formulas.md
  python controller_laws.py check            # stability and margin on 819 conditions, residual at 6 conditions between the grid points
MARGIN=none in the environment: closed-loop stability only, no limit on |RTF| (files global_stab_*); otherwise |RTF| <= GM / (GM - 1).
Flux: photoelectrons per ms and per subaperture OF THE SAMPLING (1 e-/ms/subap at 20x20 = 0.25 at 40x40).
Results: results/ekarus/eb_ekarus/NxN_MODESmodes/controller_laws/. opt_V*_s*_f*.npz: wiener (fixed point), W (per-mode Wiener at the IIR2 OG),
KIND|b_opt, a_opt, J_opt (per mode), og, rms_opt (OG tracked); KIND = leaky, iir2 and, after `iir3`, iir3.

Per-mode optimum, closed-loop stability only, at the OG fixed point of the controller itself. Leaky: table of (gain, leak) then Newton.
IIR2 (poles and zeros anywhere): multistart Newton (ao_control starts + the leaky optimum), then the best minima of the neighbouring modes as starts.
Polynomial law: every coefficient y = top / (1 + exp(-(c0 T0(u) + c1 T1(u) + ...))), T Chebyshev polynomials of u = 2 ln(mode) / ln(350) - 1;
every c is a polynomial of x_V = ln(V / 14.14) / 0.3466, x_f = ln(z / 14.14) / 1.956, z = flux (seeing / 1.414)^BETA (features 'one_f'),
fitted on the residual of the 36 conditions at once, with the margin imposed at BETWEEN conditions too.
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

SEE, WIND, FLUX = (1.0, 1.5, 2.0), (10.0, 15.0, 20.0), (2.0, 10.0, 50.0, 100.0)
NSUB = int(os.environ.get('NSUB', 40))                                      # pyramid sampling
NM = EK.NM[NSUB]                                               # KL modes
RM, FS, D, AR = 3.0, 1400.0, bk.DEV64, np.arange(NM)
EXAMPLES = ((15.0, 1.5, 50.0), (20.0, 1.5, 50.0), (20.0, 1.5, 2.0), (10.0, 1.5, 100.0))
COL = {10.0: '#86B6EF', 15.0: '#2A78D6', 20.0: '#0D366B'}                   # wind: one hue, light -> dark
STAB = os.environ.get('MARGIN') == 'none'
SUF = '_stab' if STAB else ''
KIND = (('leaky', 'Leaky', '#000000'), ('iir2', 'IIR2', '#2A78D6'))
if STAB and os.path.exists(f'{E.ROOT}/{NSUB}x{NSUB}_{NM}modes/controller_laws/global_stab_iir3.npz'):      # IIR3: stability only, once its law is fitted
    KIND += (('iir3', 'IIR3', '#E8871E'),)
LABEL = dict(leaky=('Gain', 'Leak'), iir2=('Gain $b_0$', 'Pole 1', 'Pole 2', 'Zeros, real part', 'Zeros, |imag. part|'),
             iir3=('Gain $b_0$', 'Pole pair, mean', 'Pole pair, product', 'Real pole', 'Zeros, real part', 'Zeros, |imag. part|', 'Real zero'))
G_T = np.geomspace(0.02, 1.6, 80)                                           # leaky start table: gain, leak
L_T = 1 - np.r_[np.geomspace(1e-5, 0.1, 40), np.linspace(0.12, 0.9999, 50)]


def init():
    global OUT, V0
    Q.init(NSUB, NM)
    C.RHO = C.RHO_LEAK = 1 - 1e-9
    OUT = f'{E.OUT}/controller_laws'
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

    def __init__(self, L, BIN=0.02, WMAX=1e-3):
        e = [0.5]
        while e[-1] < L.N / 2 + 0.5:
            e.append(e[-1] + max(1, round(min(BIN * e[-1], WMAX * L.N))))
        n = torch.as_tensor(np.searchsorted(np.array(e), np.arange(L.N // 2 + 1)), device=D)
        add = lambda x: torch.zeros(x.shape[:-1] + (int(n.max()) + 1,), dtype=x.dtype, device=D).index_add_(-1, n, x)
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
def leaky_modes(L):
    """global optimum of every mode: table minimum on 4096 frequencies, then Newton on the full grid."""
    Lc = L._resampled(2 ** 12)
    g, A_, B_ = T(G_T), (Lc.wts * Lc.Gam * Lc.Sp).T, (Lc.wts * Lc.Xi).T
    J = []
    for l in L_T:
        ct = g[:, None] / (1 - l * Lc.z1)
        F = ct / (1 + ct * Lc.Pd)
        ok = Lc._cl_stable(g[:, None], T(np.tile([1, -l], (len(g), 1))))
        J.append(torch.where(ok[:, None], Lc.var_phi + (F.abs() ** 2) @ A_ - 2 * (F @ B_).real, torch.inf))
    i = bk.n(torch.stack(J).reshape(-1, NM).argmin(0))
    th0, out = np.stack([np.log(G_T[i % len(G_T)]), C._logit(L_T[i // len(G_T)])], -1), []
    for sel in np.array_split(AR, 7):
        th = T(th0[sel])[None]
        th, _ = C._newton(L, 'leaky', th, torch.ones(th.shape[:2], dtype=torch.bool, device=D), sel, torch.clamp(L._siso_sel(sel), min=1e-30), 0.0, 25)
        out.append(bk.n(th[0]))
    th = np.concatenate(out)
    g, l = np.exp(th[:, 0]), C.RHO_LEAK / (1 + np.exp(-th[:, 1]))
    return np.c_[g], np.c_[np.ones(NM), -l]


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


def derivs(K, th, sel):
    """J / W, gradient and Hessian of every (start, mode) in th (autograd on the condensed loop)."""
    th = th.detach().requires_grad_(True)
    b, a = any_ba(th)
    c = K._poly(b) / K._poly(a)
    J = K.cost_F(c / (1 + c * K.Pd), sel) / K.W[sel]
    ok = K._cl_stable(b.detach(), a.detach()) & torch.isfinite(J.detach()) & (b.detach().sum(-1) > 0)
    g, = torch.autograd.grad(J.sum(), th, create_graph=True)
    P = th.shape[-1]
    H = torch.stack([torch.autograd.grad(g[..., i].sum(), th, retain_graph=i < P - 1)[0] for i in range(P)], -1)
    return torch.where(ok, J.detach(), torch.inf), torch.nan_to_num(g.detach()), torch.nan_to_num(0.5 * (H + H.mT).detach())


def newton(K, th, sel, iters=50, tol=1e-9, chunk=3000):
    """independent damped Newton of every element of th (n x P) on the mode sel[i]; an element stops after two small steps."""
    sel, th = torch.as_tensor(sel, device=D), th.detach().clone()
    Jo = torch.empty(len(th), dtype=bk.F64, device=D)
    for idx in torch.arange(len(th), device=D).split(chunk):
        x0 = th[idx]
        J, g, H = derivs(K, x0, sel[idx])
        mu0 = 1e-3 * torch.linalg.eigvalsh(H).abs().amax(-1).clamp(min=1e-12)
        mu, small = mu0.clone(), torch.zeros(len(idx), device=D)
        Jo[idx] = J
        for _ in range(iters):
            e, V = torch.linalg.eigh(H)
            x = x0 - (V @ ((V.mT @ g[..., None]) / (e.abs() + mu[..., None])[..., None]))[..., 0]
            Jx, gx, Hx = derivs(K, x, sel[idx])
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
    th0, fam0 = C._starts('iir2', 10, 1)
    sb, sa = (bk.n(x) for x in C._theta_to_ba('iir2', T(th0), torch.as_tensor(fam0, device=D)))
    for kind in ('leaky', 'iir2'):
        w2, th = wn, None
        for it in range(15):
            og = Q.og_at(RM, s, w2)
            L = cl.loop(s, f, og)
            if kind == 'leaky':
                b, a = leaky_modes(L)
            else:
                K = Cond(L)
                K.W = T(L.bound('siso')['J'])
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


def iir3(c, cl, d):
    """IIR3 optimum of each mode at its own OG fixed point: starts from the IIR2 optimum (b3 = k3 = 0, the same controller) and with k3 = +-0.3, +-0.7."""
    v, s, f = c
    st = any_th(np.c_[d['iir2|b_opt'], 0 * AR], np.c_[d['iir2|a_opt'], 0 * AR])
    st = np.stack([st] + [np.c_[st[:, :4], np.full(NM, np.arctanh(k)), st[:, 5:]] for k in (-0.7, -0.3, 0.3, 0.7)])
    w2, th = Q.LL.mode_weighted(d['iir2|J_opt']), None
    for it in range(15):
        og = Q.og_at(RM, s, w2)
        L = cl.loop(s, f, og)
        K = Cond(L)
        K.W = T(L.bound('siso')['J'])
        th = iir2_modes(K, T(st)) if th is None else newton(K, th, AR)[0]
        b, a = (bk.n(x) for x in any_ba(th))
        J = L.cost(C.Controller('iir3', b, a, AR))
        assert np.isfinite(J).all(), 'iir3: unstable optimum'
        old, w2 = w2, Q.LL.mode_weighted(J)
        if abs(w2 / old - 1) < 1e-4:
            break
    else:
        print('  OG fixed point not converged iir3', c)
    return {'iir3|b_opt': b, 'iir3|a_opt': a, 'iir3|J_opt': J, 'iir3|og': og, 'iir3|rms_opt': np.sqrt(Q.frozen(cl, C.Controller('iir3', b, a, AR), s, f))}


def run3(*winds):
    """IIR3 optimum added to the opt files (check of how much closer to Wiener a third pole and zero gets)."""
    for v in winds or WIND:
        cl = None
        for c in [c for c in conds() if c[0] == v and 'iir3|rms_opt' not in np.load(name(*c))]:
            cl, t0 = cl or cell(v), time.time()
            d = dict(np.load(name(*c)))
            d.update(iir3(c, cl, d))
            np.savez(name(*c), **d)
            print(*c, f'Wiener {np.sqrt(d["wiener"]):.2f}, IIR2 {d["iir2|rms_opt"]:.2f}, IIR3 {d["iir3|rms_opt"]:.2f} nm, {time.time() - t0:.0f} s', flush=True)
        del cl
        torch.cuda.empty_cache()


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
TOP = dict(leaky=(1.5, 1.0), iir2=(3.0, 1.0, 1.95, 1.0, 1.0), iir3=(3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0))
QS = dict(leaky=('gain', '1-leak'), iir2=('b0', '1-pole1', '1-pole2', 'Re(zero)', 'Im(zero)'),
          iir3=('b0', '1-m', '(1-q)/(2(1-|m|))', '(1+p3)/2', 'Re(zero)', 'Im(zero)', '(1+z3)/2'))


def basis(n):
    """Chebyshev polynomials of u = 2 ln(mode) / ln(NM) - 1."""
    return T(np.polynomial.chebyshev.chebvander(U, n - 1))


def to_ba(kind, r):
    """logits r (rows, quantity) of QS -> b, a. Every coefficient y = TOP / (1 + exp(-r)); IIR2: two real poles, a pair of complex zeros;
    IIR3: a pole pair (mean m, product q: real or complex, always stable) and a real pole p3, a pair of complex zeros and a real zero z3."""
    y = T(TOP[kind]) * torch.sigmoid(r)
    o = torch.ones_like(y[:, 0])
    if kind == 'leaky':
        return y[:, :1], torch.stack([o, y[:, 1] - 1], -1)
    if kind == 'iir3':
        g, m, p3, zr, zi, z3 = y[:, 0], 1 - y[:, 1], 2 * y[:, 3] - 1, y[:, 4], y[:, 5], 2 * y[:, 6] - 1
        q = 1 - 2 * (1 - m.abs()) * y[:, 2]                                          # stable pair: 2|m| - 1 < q < 1
        cv = lambda x, r: torch.stack([x[:, 0], x[:, 1] - r * x[:, 0], x[:, 2] - r * x[:, 1], -r * x[:, 2]], -1)
        return g[:, None] * cv(torch.stack([o, -2 * zr, zr ** 2 + zi ** 2], -1), z3), cv(torch.stack([o, -2 * m, q], -1), p3)
    g, p1, p2, zr, zi = y[:, 0], 1 - y[:, 1], 1 - y[:, 2], y[:, 3], y[:, 4]
    return g[:, None] * torch.stack([o, -2 * zr, zr ** 2 + zi ** 2], -1), torch.stack([o, -(p1 + p2), p1 * p2], -1)


def rts(x):
    """roots of x0 + x1 z^-1 + x2 z^-2: mean and signed half distance (> 0: two real roots, < 0: imaginary part of a pair)."""
    x0 = np.where(np.abs(x[..., 0]) < 1e-12, 1e-12, x[..., 0])
    m = -x[..., 1] / x0 / 2
    d = m ** 2 - x[..., 2] / x0
    return m, np.sign(d) * np.sqrt(np.abs(d))


def split3(x, pole):
    """cubic x0 + x1 z^-1 + x2 z^-2 + x3 z^-3 per row: (single real root r, mean and product of the other two). Single root: poles (pole),
    the real root of least real part; zeros, the real root of least modulus."""
    out = []
    for row in x:
        z = np.roots(row)
        re = np.where(np.abs(z.imag) < 1e-9)[0]
        i = re[np.argmin(z[re].real if pole else np.abs(z[re]))]
        p = np.delete(z, i)
        out.append((z[i].real, p.real.mean(), np.prod(p).real))
    return np.array(out)


def plotted3(y):
    """IIR3 quantities y = TOP * sigmoid(logit) -> plotted: b0, pole pair mean and product, real pole, Re and |Im| of the zeros, real zero."""
    m = 1 - y[..., 1]
    return np.stack([y[..., 0], m, 1 - 2 * (1 - np.abs(m)) * y[..., 2], 2 * y[..., 3] - 1, y[..., 4], y[..., 5], 2 * y[..., 6] - 1], -1)


def quant3(b, a):
    (p3, m, q), (z3, zr, zq) = split3(a, True).T, split3(b / b[:, :1], False).T
    return np.stack([b[:, 0], 1 - m, (1 - q) / (2 * np.maximum(1 - np.abs(m), 1e-6)), (1 + p3) / 2, zr, np.sqrt(np.maximum(zq - zr ** 2, 0)), (1 + z3) / 2], -1)


def values(kind, b, a):
    """plotted coefficients of any b, a (rows, coefficient): gain, leak / b0, pole 1, pole 2, Re and |Im| of the zeros / plotted3."""
    if kind == 'leaky':
        return np.stack([b[:, 0], -a[:, 1]], -1)
    if kind == 'iir3':
        return plotted3(quant3(b, a))
    (pm, ph), (zm, zh) = rts(a), rts(b)
    return np.stack([b[:, 0], pm + np.maximum(ph, 0), pm - np.maximum(ph, 0), zm, np.maximum(-zh, 0)], -1)


def logits(kind, b, a):
    """inverse of to_ba (approximate where the optimum has complex poles or real zeros), clipped."""
    if kind == 'iir3':
        y = quant3(b, a)
    else:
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
GM = dict(leaky=1.3, iir2=1.5, iir3=1.5)                                                  # gain margin >= GM, phase margin >= 13 / 19 deg
FEATS = dict(quad_f=((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 2), (1, 0, 1)))    # powers of x_V, x_s, x_f
FEATS['quad'] = FEATS['quad_f'] + ((2, 0, 0), (0, 2, 0), (1, 1, 0), (0, 1, 1))
FEATS['one_f'] = ((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 1))          # seeing and flux through one variable
BETA = 0.65                                                                       # seeing x 2 acts like flux x 2^BETA (noise against turbulence)
CHOICE = dict(leaky=(3, 'one_f'), iir2=(4, 'one_f'), iir3=(4, 'one_f'))                             # Chebyshev terms along the modes, features of the conditions
BETWEEN = [(v, s, f) for v in (10., 12.5, 15., 17.5, 20.) for s in (1., 2.) for f in (4.5, 14., 20., 27., 38., 70.)]   # margin only
SUB = np.r_[0:30, 30:NM:10]                                                      # modes of BETWEEN
DENSE = [(v, s, f) for v in np.linspace(10, 20, 9) for s in np.linspace(1, 2, 7) for f in np.geomspace(2, 100, 13)]
RHO = 300.0                                                                       # weight of the margin penalty


def lim(kind):
    """largest |RTF| allowed."""
    return np.inf if STAB else GM[kind] / (GM[kind] - 1)


def fname(kind):
    return f'{OUT}/global{SUF}_{kind}.npz'


def phi(cs, feats):
    if feats == 'one_f':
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


def solve(K, kind, J0, A, x, ms, iters=80):
    """damped Newton with the exact Hessian; r = A x (condition x mode, parameter). Rows past J0 (BETWEEN): margin only."""
    nq, W = x.shape[1], (0.5 / J0.sum(1, keepdim=True) + 0.5 / J0 / NM).reshape(-1) / len(J0)
    W = torch.nn.functional.pad(W, (0, len(A) - len(W)))

    def ev(x, grad=True):
        with torch.set_grad_enabled(grad):
            r = (A @ x).detach().requires_grad_(grad)
            b, a = to_ba(kind, r)
            c = K._poly(b) / K._poly(a)
            J, S = K.cost_F(c / (1 + c * K.Pd)), 1 / (1 + c * K.Pd)
            if not bool((K._cl_stable(b.detach(), a.detach()) & torch.isfinite(J)).all()):
                return np.inf, None, None
            v = (W * J).sum() - 1 + 1e-7 * (r ** 2).mean() + (RHO * (torch.log(S.abs().amax(-1) / ms).clamp(min=0) ** 2).mean() if np.isfinite(ms) else 0)
            if not grad:
                return float(v), None, None
            g, = torch.autograd.grad(v, r, create_graph=True)
            h = torch.stack([torch.autograd.grad(g[:, i].sum(), r, retain_graph=i < nq - 1)[0] for i in range(nq)], -1)
        HH = torch.einsum('rp,rij,rq->piqj', A, h, A).reshape(A.shape[1] * nq, -1)
        return float(v.detach()), (A.mT @ g.detach()).reshape(-1), HH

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
    c0 = np.array([np.linalg.lstsq(B, logits(kind, q[kind + '|b_opt'], q[kind + '|a_opt']), rcond=None)[0] for q in R]).reshape(len(cs), -1)
    f, mg = np.array(cs)[:, 2], fname(kind).replace('_stab', '')
    starts = [T(np.linalg.lstsq(F * w[:, None], c0 * w[:, None], rcond=None)[0].reshape(-1, len(QS[kind]))) for w in (np.ones(len(cs)), np.where(f > 2, 1, 1e-2))]
    starts += [T(np.load(mg)['th'].reshape(-1, len(QS[kind])))] if STAB and os.path.exists(mg) else []
    if kind == 'iir3':                                                              # the IIR2 law as an IIR3 (p3 = z3 = 0): never worse
        b2, a2 = ctrl('iir2', cs)
        c2 = np.array([np.linalg.lstsq(B, logits('iir3', np.c_[x, 0 * AR], np.c_[y, 0 * AR]), rcond=None)[0] for x, y in zip(b2, a2)]).reshape(len(cs), -1)
        starts.append(T(np.linalg.lstsq(F, c2, rcond=None)[0].reshape(-1, len(QS[kind]))))
    best = None
    for x in starts:
        for _ in range(80):                                                         # unstable start: lower the gains
            if bool(K._cl_stable(*to_ba(kind, A @ x)).all()):
                break
            x[0, 0] -= 0.1
        x, val = solve(K, kind, J0, A, x, ms)
        best = (val, x) if best is None or val < best[0] else best
    x, t = best[1], ms
    for _ in range(4):                                                              # the penalty lets a small excess: tighten its target
        b, a = to_ba(kind, A @ x)
        m = float(peak(K, b, a).max())
        if m <= ms * 1.002:
            break
        t *= ms / m * 0.999
        x = solve(K, kind, J0, A, x, t)[0]
    th = bk.n(x).reshape(F.shape[1], n, -1)
    c = K._poly(b) / K._poly(a)
    l = 100 * (np.sqrt(bk.n(K.cost_F(c / (1 + c * K.Pd)))[:36 * NM].reshape(36, NM).sum(1) / bk.n(J0).sum(1)) - 1)
    np.savez(fname(kind), th=th)
    print(f'{kind}: extra residual (OG of the optimum) mean {l.mean():.2f}, max {l.max():.2f} %; peak {m:.2f}, {time.time() - t0:.0f} s', flush=True)


def plot():
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator
    m, cs, FL = AR + 1, conds(), FLUX
    R, cl, G = {c: np.load(name(*c)) for c in cs}, {v: cell(v) for v in WIND}, {}
    YL = dict(leaky=((0, 1.0), (-0.02, 1.02)), iir2=((0, 2.6), (0.4, 1.02), (-1.02, 1.02), (-0.1, 1.0), (-0.02, 0.8)),
              iir3=((0, 2.6), (-1.02, 1.02), (-1.02, 1.02), (-1.02, 1.02), (-0.1, 1.0), (-0.02, 0.8), (-1.02, 1.02)))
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
        for c in [c for c in cs if c[1] == 1.5]:
            o = values(kind, R[c][kind + '|b_opt'], R[c][kind + '|a_opt'])
            for r in range(nq):
                x = ax[r, FL.index(c[2])]
                x.plot(m, o[:, r], color=COL[c[0]], lw=0.7, ls=':', alpha=0.6, zorder=1)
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
        fig.legend(handles=win + [Line2D([], [], color=S.GREY, lw=1.6, label='polynomial law' + mg.format(GM[kind])), Line2D([], [], color=S.GREY, ls=':', lw=1, label='optimum of each mode')],
                   loc='outside lower center', ncol=3, fontsize=9.5)
        fg.legend(handles=win + [Line2D([], [], color=S.GREY, ls=l, lw=1.5, label=f'seeing {s:g}″') for s, l in zip(SEE, ('--', '-', ':'))], loc='outside lower center', ncol=3, fontsize=9.5)
        for f, t in ((fig, 'coeffs'), (fg, 'vs_conditions')):
            f.suptitle('Seeing 1.5″', fontsize=10.5) if t == 'coeffs' else None
            save(f, f'global{SUF}_{kind}_{t}')
    fig, ax = S.fig_mm(200, 180, 3, 3, sharex=True, sharey=True)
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
    o = ['# EKARUS polynomial law of the controller coefficients', '', 'V 10-20 m/s, seeing 1-2", flux 2-100 e-/ms/subap, KL modes m = 1-' + f'{NM} ({NSUB}x{NSUB} pyramid). `config/ekarus/controllers/controller_laws.py`, '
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
    """margin and stability on DENSE (they depend on the controller and the delay only), residual / Wiener at 6 conditions never fitted."""
    law_ba = law_ba or ctrl
    cl = {v: cell(v) for v in (12.5, 15.0, 17.5)}
    L = cl[15.0].loop(1.5, 50.0, np.load(name(15.0, 1.5, 50.0))['iir2|og'])
    for kind, _, _ in KIND:
        b, a = law_ba(kind, DENSE)
        p = np.array([bk.n(peak(L, T(x), T(y))) for x, y in zip(b, a)])
        st = all(bool(L._cl_stable(T(x), T(y)).all()) for x, y in zip(b, a))
        i, j = np.unravel_index(p.argmax(), p.shape)
        print(f'{label} {kind}: {len(DENSE)} conditions, all stable {st}, largest peak {p.max():.2f} (limit {lim(kind):.2f}) at {np.round(DENSE[i], 2)} mode {j + 1}')
    for c in ((12.5, 1.25, 4.5), (17.5, 1.75, 4.5), (12.5, 1.75, 22.0), (17.5, 1.25, 22.0), (12.5, 1.25, 70.0), (17.5, 1.75, 70.0)):
        wn = Q.wiener(cl[c[0]], c[1], c[2])
        print(c, 'residual / Wiener:', ', '.join(f'{kind} {np.sqrt(rms(cl[c[0]], kind, *(x[0] for x in law_ba(kind, [c])), c[1], c[2]) ** 2 / wn):.3f}' for kind, _, _ in KIND), flush=True)


if __name__ == '__main__':
    init()
    f = dict(run=run, iir3=run3, fit=fit, plot=plot, formulas=formulas, check=check)[sys.argv[1]]
    f(*[float(x) for x in sys.argv[2:]] if f in (run, run3) else sys.argv[2:])
