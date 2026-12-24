"""
Sampled-data single-mode AO model for controller sensitivity studies.
(Reference implementation: ao_control.py generalises it. Its parametric Turbulence and Aliasing
models are superseded by ao_spectra.py and are kept only for the README_sensitivity regression.)

Time in frames (T = 1/fs), frequency in cycles/frame. Consistent with wiener_bound.py:
  - WFS averages over the frame (sinc^2 weighting, folded over aliases f_n = w + n)
  - command held (ZOH) for one frame, latency tau_c after end of exposure, Delta = 1 + tau_c
  - DM ideal (G = 1)  ->  Gamma(w) = sum_n sinc^2(f_n) = 1
  - cost = variance of the CONTINUOUS residual phi(t) - DM(t)

Pseudo-open-loop measurement p_k = <phi + a>_frame + n_k, with
  S_p(w) = sum_n sinc^2(f_n) [S_phi + S_a](f_n) + sigma_n^2
  Xi(w)  = sum_n sinc^2(f_n) exp(-2 i pi f_n Delta) S_phi(f_n)
WFS-seen plant P_d(z) = sum_m Lambda(m - Delta) z^-m   (Lambda = unit triangle) -> z^-2 for Delta = 2.
Any linear causal controller acts as u = F p with F = C / (1 + C P_d), and
  J(F) = var_phi + < |F|^2 S_p > - 2 Re < F Xi >          (<.> = mean over w in [0,1))
Bound: S_p = |L|^2 (L causal min-phase), K = conj(Xi)/conj(L), J* = var_phi - sum_{l>=0} |k_l|^2.

Turbulence: frozen-flow von Karman line integral (Conan et al. 1995) for a Zernike radial order n
(azimuthally averaged), optional Fresnel (weak scintillation) filter cos^2(pi lambda h k^2), layers,
boiling (isotropic velocity dispersion sigma_V/V) and knee broadening (log-normal speed spread).
Aliasing: parametric, flat up to f_a = V/(2d) then (f/f_a)^slope, optionally blended with a
'shoulder' shape that vanishes at DC; one term per layer, weighted like the turbulence.
"""
import os
import numpy as np
from scipy.special import jv
from scipy.optimize import minimize

# ============================================================================ turbulence

_G_CACHE = {}


def g_profile(n, D, L0, lam_h=0.0):
    """Spatial line integral g(x) = int W(sqrt(x^2 + ky^2)) dky, x in cycles/m. Returns (x, g)."""
    key = (n, D, L0, lam_h)
    if key in _G_CACHE:
        return _G_CACHE[key]
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gcache",
                      f"g_n{n}_D{D:g}_L0{L0:g}_lh{lam_h:.6g}.npz")
    if os.path.exists(fn):
        dat = np.load(fn)
        _G_CACHE[key] = (dat["x"], dat["g"])
        return _G_CACHE[key]
    k_peak = max((n + 1) / (np.pi * D), 1.0 / L0)
    kmax = 60.0 * k_peak
    dk = min(0.01 / D, k_peak / 400.0)
    ky = np.arange(0.0, kmax, dk) + dk / 2
    x = np.logspace(np.log10(k_peak) - 4.0, np.log10(kmax), 500)

    def W(k):
        arg = np.pi * D * k
        filt = (2.0 * jv(n + 1, arg) / arg) ** 2
        vk = (k ** 2 + L0 ** -2) ** (-11.0 / 6.0)
        fres = np.cos(np.pi * lam_h * k ** 2) ** 2 if lam_h > 0 else 1.0
        return vk * filt * fres

    # W is tabulated once on a fine radial grid and interpolated (it is smooth on the scale dk)
    kr = np.arange(dk / 4, np.sqrt(x[-1] ** 2 + kmax ** 2) + dk, dk / 4)
    Wr = W(kr)
    g = np.array([2.0 * np.sum(np.interp(np.sqrt(xi ** 2 + ky ** 2), kr, Wr)) * dk for xi in x])
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez(fn, x=x, g=g)
    _G_CACHE[key] = (x, g)
    return x, g


def _interp_loglog(x, y, xq):
    """log-log interpolation with flat extrapolation below and power-law extrapolation above."""
    lx, ly = np.log(x), np.log(np.maximum(y, 1e-300))
    slope = (ly[-1] - ly[-6]) / (lx[-1] - lx[-6])
    lq = np.log(np.maximum(xq, x[0]))
    out = np.interp(lq, lx, ly)
    hi = lq > lx[-1]
    out[hi] = ly[-1] + slope * (lq[hi] - lx[-1])
    return np.exp(out)


def _speed_nodes(V, boil, kb, nq=9):
    """Quadrature (speeds, weights) for |V| under isotropic dispersion boil*V and log-normal spread kb."""
    xg, wg = np.polynomial.hermite_e.hermegauss(nq)
    wg = wg / wg.sum()
    if boil > 0:
        vx = V + boil * V * xg[:, None]
        vy = boil * V * xg[None, :]
        sp = np.sqrt(vx ** 2 + vy ** 2).ravel()
        ws = (wg[:, None] * wg[None, :]).ravel()
    else:
        sp, ws = np.array([V]), np.array([1.0])
    if kb > 0:
        sp = (sp[:, None] * np.exp(kb * xg[None, :] - 0.5 * kb ** 2)).ravel()
        ws = (ws[:, None] * wg[None, :]).ravel()
    return sp, ws


class Turbulence:
    """Continuous two-sided temporal PSD of one mode, normalised to unit variance."""

    def __init__(self, n, D, L0, layers, fs, boil=0.0, kb=0.0, wavelength=None):
        # layers: list of dict(w=weight, v=speed [m/s], h=altitude [m])
        self.parts = []
        for L in layers:
            lam_h = wavelength * L["h"] if (wavelength and L.get("h", 0) > 0) else 0.0
            x, g = g_profile(n, D, L0, lam_h)
            var1 = 2.0 * np.trapezoid(g, x)                       # variance of g(|f|/V)/V
            sp, ws = _speed_nodes(L["v"] / fs, boil, kb)          # m/frame
            self.parts.append((L["w"], x, g / var1, sp, ws))

    def __call__(self, f):
        af = np.abs(f)
        out = np.zeros_like(af)
        for w, x, g, sp, ws in self.parts:
            for v, wv in zip(sp, ws):
                out += w * wv * _interp_loglog(x, g, af / v) / v
        tot = sum(p[0] for p in self.parts)
        return out / tot


class Aliasing:
    """Parametric aliasing PSD, unit variance. Knee f_a = V/(2d) per layer (cycles/frame)."""

    def __init__(self, layers, fs, d, slope=-17.0 / 3.0, blend=0.0, knee_mult=1.0):
        self.terms = [(L["w"], knee_mult * L["v"] / fs / (2.0 * d)) for L in layers]
        self.slope, self.blend = slope, blend
        self.norm = [self._shape_var(fa) for _, fa in self.terms]

    def _shape(self, af, fa):
        roll = (1.0 + (af / fa) ** 2) ** (self.slope / 2.0)
        if self.blend == 0.0:
            return roll, None
        r = (af / (0.5 * fa)) ** 2
        return roll, r / (1.0 + r) * roll

    def _shape_var(self, fa):
        f = np.logspace(np.log10(fa) - 6, np.log10(fa) + 4, 20000)
        flat, sh = self._shape(f, fa)
        v_flat = 2 * np.trapezoid(flat, f)
        v_sh = 2 * np.trapezoid(sh, f) if sh is not None else 1.0
        return v_flat, v_sh

    def __call__(self, f):
        af = np.abs(f)
        out = np.zeros_like(af)
        for (w, fa), (vf, vs) in zip(self.terms, self.norm):
            flat, sh = self._shape(af, fa)
            s = flat / vf if sh is None else (1 - self.blend) * flat / vf + self.blend * sh / vs
            out += w * s
        return out / sum(t[0] for t in self.terms)


# ============================================================================ loop quantities

class Condition:
    """Folded spectra for one operating condition on the grid w = m/N."""

    def __init__(self, S_phi, S_a, var_T, var_A, var_N, Delta=2.0, N=2 ** 15, nfold=40):
        w = np.arange(N) / N
        w = np.where(w >= 0.5, w - 1.0, w)                   # symmetric frequencies, same ordering
        Sp = np.zeros(N)
        Xi = np.zeros(N, complex)
        Sf = np.zeros(N)
        for k in range(-nfold, nfold + 1):
            fk = w + k
            s2 = np.sinc(fk) ** 2
            sphi = var_T * S_phi(fk)
            Sf += sphi
            Sp += s2 * (sphi + var_A * S_a(fk))
            Xi += s2 * np.exp(-2j * np.pi * fk * Delta) * sphi
        self.Sp = Sp + var_N
        self.Xi = Xi
        # variance of phi with the SAME quadrature as the other terms, so that discretisation
        # errors cancel in J = var_phi + <|F|^2 Sp> - 2 Re <F Xi> (matters when J << var_phi)
        self.var_phi = np.mean(Sf)
        self.N, self.w, self.Delta = N, w, Delta
        self.z1 = np.exp(-2j * np.pi * w)                    # z^-1
        m = np.arange(int(np.floor(Delta)) - 1, int(np.ceil(Delta)) + 2)
        lam = np.clip(1 - np.abs(m - Delta), 0, None)
        self.p_num = np.zeros(m.max() + 1)
        self.p_num[m[lam > 0]] = lam[lam > 0]                # P_d coefficients in z^-1
        self.Pd = np.polyval(self.p_num[::-1], self.z1)

    def bound(self):
        L = _cepstral(self.Sp)
        K = np.conj(self.Xi) / np.conj(L)
        k = np.fft.ifft(K)[: self.N // 2]
        return self.var_phi - np.sum(np.abs(k) ** 2)

    def cost_F(self, F):
        return self.var_phi + np.mean(np.abs(F) ** 2 * self.Sp) - 2.0 * np.real(np.mean(F * self.Xi))

    def stable(self, b, a, ms_guard=True):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        if len(a) > 1 and np.max(np.abs(np.roots(a))) >= 0.9995:
            return False
        char = np.polyadd(a[::-1], np.convolve(b, self.p_num)[::-1])[::-1]
        char = np.trim_zeros(char, "b")
        if np.max(np.abs(np.roots(char))) >= 1.0:
            return False
        if ms_guard:
            L = self._C(b, a) * self.Pd
            if np.min(np.abs(1.0 + L) ** 2) < 0.005:           # |S| < 23 dB
                return False
        return True

    def _C(self, b, a):
        return np.polyval(np.asarray(b)[::-1], self.z1) / np.polyval(np.asarray(a)[::-1], self.z1)

    def cost(self, b, a, gain=1.0):
        """Cost of controller C = gain * B/A in feedback; nan if unstable."""
        b = gain * np.asarray(b, float)
        if not self.stable(b, a, ms_guard=False):
            return np.nan
        C = self._C(b, a)
        return self.cost_F(C / (1.0 + C * self.Pd))

    def _obj(self, b, a):
        if not self.stable(b, a):
            return 1e9
        C = self._C(b, a)
        return self.cost_F(C / (1.0 + C * self.Pd))


def _cepstral(S):
    N = S.shape[0]
    c = np.fft.ifft(np.log(S)).real
    cp = np.zeros(N)
    cp[0] = c[0] / 2
    cp[1:N // 2] = c[1:N // 2]
    cp[N // 2] = c[N // 2] / 2
    return np.exp(np.fft.fft(cp))


# ============================================================================ optimisers

def _nm(obj, x0, maxiter=4000):
    return minimize(obj, x0, method="Nelder-Mead",
                    options={"maxiter": maxiter, "xatol": 1e-8, "fatol": 1e-12, "adaptive": True})


def optimize_leaky(cond, extra=()):
    def obj(x):
        g, lam = x
        if g <= 0 or not (0.0 < lam < 0.9995):
            return 1e9
        return cond._obj([g, 0.0, 0.0], [1.0, -lam, 0.0])
    inits = [[g, l] for g in (0.1, 0.3, 0.6) for l in (0.9, 0.99, 0.999)] + [list(e) for e in extra]
    best = min((_nm(obj, x0) for x0 in inits), key=lambda r: r.fun)
    return np.array([best.x[0], 0.0, 0.0]), np.array([1.0, -best.x[1], 0.0])


def optimize_iir2(cond, extra=(), n_random=6, seed=1, defaults=True):
    rng = np.random.default_rng(seed)
    inits = [list(e) for e in extra] + ([] if not defaults else [
        [0.50, -0.50, 0.10, -1.90, 0.91], [0.40, -0.35, 0.05, -1.85, 0.88],
        [0.35, -0.25, 0.05, -1.60, 0.70], [0.70, -0.50, 0.20, -0.95, 0.05],
        [0.3, 0.0, 0.0, -0.999, 0.0], [0.5, -0.2, 0.0, -1.2, 0.2]])
    # resonant starts: complex pole pair near z = 1 (low-frequency resonance, cf. RTF notch)
    for rad in ((0.998, 0.9993) if defaults else ()):
        for th in 2 * np.pi * np.array([1e-3, 3e-3, 1e-2]):
            a_ = np.real(np.poly(rad * np.exp(1j * th * np.array([1, -1]))))
            inits.append([0.2, -0.35, 0.155, a_[1], a_[2]])
    for _ in range(n_random):
        poles = rng.uniform(0.2, 0.999, 2) * np.exp(1j * rng.uniform(-0.35, 0.35, 2))
        inits.append(np.concatenate([[rng.uniform(0.05, 0.75)], rng.uniform(-0.6, 0.6, 2),
                                     np.real(np.poly(poles))[1:]]))

    def obj(x):
        return cond._obj(x[:3], np.concatenate([[1.0], x[3:]]))
    res = [_nm(obj, x0) for x0 in inits]
    best = min(res, key=lambda r: r.fun)
    best = _nm(obj, best.x)                                  # polish restart
    return best.x[:3], np.concatenate([[1.0], best.x[3:]])
