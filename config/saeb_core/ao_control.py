"""
Loop condition, Wiener bounds and leaky / IIR controllers on the spectra of ao_spectra.py.

Sampled-data model (= wiener_bound.py, sd_model.py): time in frames, w in cycles/frame, f_n = w + n.
  WFS averages over the frame (sinc^2, folded), command held (ZOH), total delay Delta = 1 + tau_c frames
  (SPECULA: Integrator delay + 1), DM G(f) (ideal, or 2nd order (f_res [Hz], zeta)); the cost is the
  variance of the CONTINUOUS residual. Pseudo-open-loop measurement p = <phi + a (+ e)>_frame + n:
    S_p(w)   = sum_n sinc^2(f_n) S_{phi+a}(f_n) + noise,   Gamma(w) = sum_n sinc^2(f_n) |G(f_n)|^2
    Xi(w)    = sum_n sinc^2(f_n) exp(-2 i pi f_n Delta) G(f_n) [S_phi + S_a,phi](f_n)
    P_d(z)   = WFS-seen plant (ZOH -> delay -> DM -> frame average -> sample), exact rational in z
  any controller u = F p, F = C / (1 + C P_d):  J = var_phi + <Gamma |F|^2 S_p> - 2 Re <F Xi>.
Optical gain: m = og (c + a) + R n (diffraction-limited reconstructor R). The loop works in phase units
(m / og): aliasing a is og-free, the noise is divided by og^2. An e2e aliasing variance (alias_var,
which measures og a) is divided by og^2, or by alias_og^2 (the OG of its own calibration) when given. loop.cost(ctrl, gain=og_true / og_design) scores an OG error.
r0 scales turbulence AND aliasing by r0^(-5/3): here r0 never changes the aliasing shape or the
aliasing / turbulence ratio. Wind: S(nu / k) / k; speed spread: log-normal mixture of such copies.
"""
import time
import numpy as np
import torch
from scipy.linalg import expm
import _backend as bk

# ============================================================================ inputs


class FuncSpectra:
    """Analytic spectra (callables of nu [Hz], two-sided, same convention as ModalSpectra):
    per-mode lists pp, aa, pa (pa: complex or None) and optional block callables
    bpp, baa, bpa(nu) -> (Nnu, K, K). Used for validation and parametric studies."""

    def __init__(self, pp, aa=None, pa=None, bpp=None, baa=None, bpa=None, r0=1.0, numax=None):
        self.f = dict(pp=list(pp), aa=list(aa) if aa else None, pa=list(pa) if pa else None)
        self.bf = dict(pp=bpp, aa=baa, pa=bpa)
        self.r0, self.numax, self.M = r0, numax, len(self.f['pp'])
        self.K = 0 if bpp is None else bpp(np.zeros(1)).shape[1]


# ============================================================================ helpers

def _interp(S, dnu, x):
    """Linear interpolation of S (..., Nnu) on the uniform grid k dnu at x >= 0 (zero beyond)."""
    i = x / dnu
    i0 = torch.clamp(i.floor().long(), 0, S.shape[-1] - 2)
    t = (i - i0)
    ok = (i <= S.shape[-1] - 1)
    out = S[..., i0] * (1 - t) + S[..., i0 + 1] * t
    return out * ok


def _schur_stable(p):
    """p (..., n+1) polynomial coefficients in z^-1 (p0 != 0): True where all roots of
    z^n p(1/z) are strictly inside the unit circle (Schur-Cohn step-down recursion)."""
    a = p / p[..., :1]
    ok = torch.ones(p.shape[:-1], dtype=torch.bool, device=p.device)
    for k in range(p.shape[-1] - 1, 0, -1):
        kk = a[..., k]
        ok &= kk.abs() < 1
        d = torch.where(ok, 1 - kk * kk, torch.ones_like(kk))
        a = (a[..., :k] - kk[..., None] * a[..., 1:k + 1].flip(-1)) / d[..., None]
    return ok


def plant(Delta, dm=None, fs=1.0):
    """Exact WFS-seen discrete plant P_d(z) = num(z^-1) / den(z^-1): ZOH, delay Delta - 1 after the
    end of the frame, DM (None or (f_res [Hz], zeta)), frame average, sample. Coefficients ascending."""
    tau = Delta - 1.0
    d = int(np.floor(tau + 1e-12))
    eps = tau - d
    if dm is None:
        num = np.zeros(d + 3)
        num[d + 1], num[d + 2] = 1 - eps, eps
        return np.trim_zeros(num, 'b'), np.array([1.0])
    w0 = 2 * np.pi * dm[0] / fs
    Ac = np.array([[0, 1], [-w0 ** 2, -2 * dm[1] * w0]])
    Aa = np.zeros((4, 4))
    Aa[:2, :2], Aa[2, 0], Aa[:2, 3] = Ac, 1.0, [0, w0 ** 2]      # [x; integral of x1; u]

    def step(T):
        E = expm(Aa * T)
        return E[:3, :3], E[:3, 3]
    P1, G1 = step(eps)
    P2, G2 = step(1 - eps)
    Ph, B1, B2 = P2 @ P1, P2 @ G1, G2
    A, Cb = Ph[:2, :2], Ph[2, :2]
    den = np.array([1.0, -np.trace(A), np.linalg.det(A)])
    adj = [[np.array([1, -A[1, 1]]), np.array([0, A[0, 1]])], [np.array([0, A[1, 0]]), np.array([1, -A[0, 0]])]]
    num = np.convolve([B2[2], B1[2]], den)                          # (D2 + D1 z^-1) den
    for i in range(2):
        for j in range(2):
            num = _padd(num, np.convolve(np.convolve([0, Cb[i]], adj[i][j]), [B2[j], B1[j]]))
    return np.concatenate([np.zeros(d + 1), num]), den


def _padd(a, b):
    n = max(len(a), len(b))
    return np.pad(a, (0, n - len(a))) + np.pad(b, (0, n - len(b)))


def _cep_min_phase(S, N):
    """Minimum-phase factor L (half grid) of a positive spectrum S on the half grid (real cepstrum)."""
    c = torch.fft.irfft(torch.log(S), n=N, dim=-1)
    c[..., 0] /= 2
    c[..., N // 2] /= 2
    c[..., N // 2 + 1:] = 0
    return torch.exp(torch.fft.rfft(c, dim=-1))


def _slices(n, c):
    return [slice(a, min(n, a + c)) for a in range(0, n, c)]


def _causal_(g, N, dev, cols=None):
    """Wilson's [.]_+ in place on half-grid matrix spectra g (Nh, K, K) (any storage device), computed on
    dev in column chunks: causal lags only, lag 0 -> strict upper triangle + half diagonal."""
    K = g.shape[-1]
    cols = cols or max(1, int(1.5e9 / (g.shape[0] * K * g.element_size() * 3)))
    r = torch.arange(K, device=dev)[:, None]
    for sl in _slices(K, cols):
        gam = torch.fft.irfft(g[:, :, sl].to(dev), n=N, dim=0)
        gam[N // 2:] = 0
        c = torch.arange(sl.start, sl.stop, device=dev)[None]
        gam[0] *= (r < c) + 0.5 * (r == c)
        g[:, :, sl] = torch.fft.rfft(gam, dim=0).to(g.device)


def wilson(S, N, tol=1e-12, maxit=100, dev=None, ch=None):
    """S (Nh, K, K) Hermitian PD half-spectrum of a real process (Nh = N/2 + 1) -> (Lam, psi, iterations)
    with S = L L^H, L = diag(Lam) psi causal minimum phase. Each channel is first whitened by its scalar
    minimum-phase factor Lam (exact, keeps causality) so that Wilson's (1972) Newton iteration only sees
    the coherence structure: needed when S spans many decades (tip/tilt vs noise).
    S is whitened in place. Arrays stay on S's device (e.g. host RAM), the work runs on dev in chunks
    of ch frequencies (out-of-core when K x K x Nh does not fit the GPU)."""
    dev = dev or S.device
    Nh, K, _ = S.shape
    ch = ch or max(1, int(1.5e9 / (6 * K * K * S.element_size())))
    if S.dtype == bk.C64:
        tol = max(tol, 1e-5)
    Lam = _cep_min_phase(torch.diagonal(S, dim1=1, dim2=2).real.T.to(dev), N).T          # (Nh, K) on dev
    for sl in _slices(Nh, ch):
        S[sl] = (S[sl].to(dev) / (Lam[sl, :, None] * Lam[sl].conj()[:, None, :])).to(S.device)
    R0 = ((S[0] + S[-1]).real + 2 * S[1:-1].real.sum(0)).to(dev) / N                     # lag 0
    psi = torch.linalg.cholesky(0.5 * (R0 + R0.T)).to(S.dtype).to(S.device).expand_as(S).clone()
    g = torch.empty_like(S)
    I = torch.eye(K, dtype=S.dtype, device=dev)
    prev = np.inf
    for it in range(maxit):
        for sl in _slices(Nh, ch):
            Pi = torch.linalg.inv(psi[sl].to(dev))
            g[sl] = (Pi @ S[sl].to(dev) @ Pi.mH + I).to(S.device)
        _causal_(g, N, dev)
        err = 0.0
        for sl in _slices(Nh, ch):
            p = psi[sl].to(dev)
            new = p @ g[sl].to(dev)
            err = max(err, float((torch.linalg.matrix_norm(new - p) / torch.linalg.matrix_norm(p)).max()))
            psi[sl] = new.to(S.device)
        if err < tol or (it > 5 and err < 1e-3 and err > 0.5 * prev):      # converged / round-off floor
            break
        prev = err
    del g
    res = 0.0
    for sl in _slices(Nh, ch):
        p, Sc = psi[sl].to(dev), S[sl].to(dev)
        res = max(res, float((torch.linalg.matrix_norm(p @ p.mH - Sc) / torch.linalg.matrix_norm(Sc)).max()))
    if res > (1e-6 if S.dtype == bk.C128 else 1e-3):
        import warnings
        warnings.warn(f'Wilson factorisation residual {res:.1e} after {it + 1} iterations')
    return Lam, psi, it


# ============================================================================ loop

class Loop:
    """One operating condition (see module docstring). All per-mode quantities are cached on the
    half grid w = m / n_freq, m = 0..n_freq/2 (real processes)."""

    def __init__(self, spectra, fs, delay=2.0, dm=None, alias_var=None, alias_scale=None, og=None,
                 rec=None, ron=0.0, photon=None, flux=None, noise=None, r0=None, wind_scale=1.0,
                 speed_spread=0.0, vibrations=None, cross=False, n_freq=2 ** 15, modes=None,
                 n_spread=9, nfold=None, alias_og=None):
        """spectra: ModalSpectra or FuncSpectra; fs [Hz]; delay = Delta [frames]; dm: None or
        (f_res [Hz], zeta); alias_var: e2e aliasing variance (og a) [nm^2] per mode, or alias_scale:
        factor s_j on the model aliasing (default 1); og: optical gains; rec (modes x signals) [nm per
        signal], ron [e-^2 per pixel per frame (variance)], photon (per signal, normalised intensity),
        flux [photons per valid pixel per frame]: per-signal variance photon/flux + ron/flux^2;
        noise: per-mode noise variance [nm^2/frame] instead; r0 [m] at 500 nm; wind_scale k;
        speed_spread: sigma of ln(speed) (shared by all layers); vibrations: list of (mode, f0 [Hz],
        zeta, variance [nm^2]); cross: include phi x (measurement error) in Sp and Xi;
        modes: indices of the modes handled (default all); alias_og: optical gains of the calibration that
        measured alias_var (controlled modes perfectly removed), which refer it to phase whatever the loop residual
        (default: og, the gains of the loop)."""
        self.sp, self.fs, self.Delta, self.dm, self.cross = spectra, float(fs), float(delay), dm, cross
        self.N = int(n_freq)
        self.modes = np.arange(spectra.M) if modes is None else np.asarray(modes)
        M = len(self.modes)
        self.kr0 = 1.0 if r0 is None else (r0 / spectra.r0) ** (-5 / 3)
        xg, wg = np.polynomial.hermite_e.hermegauss(n_spread)
        self.speeds = ([(wind_scale * np.exp(speed_spread * x - speed_spread ** 2 / 2), w / wg.sum())
                        for x, w in zip(xg, wg)] if speed_spread > 0 else [(wind_scale, 1.0)])
        og = np.ones(spectra.M) if og is None else np.asarray(og, float)
        self.og = og
        # aliasing scale s_j: model a -> physical a (og-free)
        if alias_var is not None:
            ag = og if alias_og is None else np.asarray(alias_og, float)
            self.s = np.asarray(alias_var, float)[self.modes] / (ag[self.modes] ** 2 * self.kr0 * self._model_var('aa'))
        else:
            s = np.ones(spectra.M) if alias_scale is None else np.broadcast_to(np.asarray(alias_scale, float), (spectra.M,))
            self.s = np.asarray(s)[self.modes]
        # noise (per signal variance = photon / flux + ron / flux^2), phase units (/ og^2)
        self.rec, self.photon, self.ron, self.flux = rec, photon, ron, flux
        if noise is not None:
            self.noise = np.broadcast_to(np.asarray(noise, float), (spectra.M,))[self.modes].copy()
        elif rec is not None and flux:
            R2 = np.asarray(rec)[self.modes] ** 2
            ph = np.ones(R2.shape[1]) if photon is None else np.asarray(photon)
            self.noise = (R2 @ ph / flux + R2.sum(1) * ron / flux ** 2) / og[self.modes] ** 2
        else:
            self.noise = np.zeros(M)
        self.vib, self.nfold = vibrations or [], nfold
        self.num, self.den = plant(self.Delta, dm, self.fs)
        self._fold()

    def with_noise(self, noise):
        """the same loop with another per-mode noise variance [nm^2/frame] (all the modes of the spectra): the folded spectra are reused"""
        new = object.__new__(Loop)
        new.__dict__.update(self.__dict__)
        new.noise = np.broadcast_to(np.asarray(noise, float), (self.sp.M,))[self.modes].copy()
        new.Sp = self.Sp0 + bk.t(new.noise, bk.F64, self.Sp0.device)[:, None]
        return new

    # -- spectra access
    def _model_var(self, name):
        sp = self.sp
        if isinstance(sp, FuncSpectra):
            nu = np.linspace(0, sp.numax or 50 * self.fs, 2 ** 20)
            return np.array([2 * np.trapezoid(sp.f[name][j](nu).real, nu) for j in self.modes])
        return sp.var(name)[self.modes]

    def _S(self, name, f):
        """Two-sided continuous spectrum [nm^2 per cycle/frame] of the handled modes at f (frames),
        with r0, wind and speed spread applied (nominal aliasing scale, no og)."""
        sp, out = self.sp, 0
        af = f.abs()
        for k, w in self.speeds:
            x = af * self.fs / k                                       # Hz on the nominal spectrum
            if isinstance(sp, FuncSpectra):
                fn = sp.f[name]
                if fn is None:
                    return 0
                v = torch.stack([bk.t(np.asarray(fn[j](bk.n(x)), np.complex128), dev=bk.DEV64) for j in self.modes])
            else:
                if name not in sp.S:
                    return 0
                if not hasattr(self, '_St'):
                    self._St = {}
                if name not in self._St:
                    a = sp.S[name][self.modes]
                    self._St[name] = bk.t(a.astype(np.complex128 if np.iscomplexobj(a) else np.float64), dev=bk.DEV64)
                v = _interp(self._St[name], sp.dnu, x)
            out = out + w * v * (self.fs / k)
        out = out * self.kr0
        if torch.is_complex(out) and name != 'pp':
            out = torch.where(f < 0, out.conj(), out)
        return out

    def _nfold(self):
        if self.nfold:
            return self.nfold
        nmax = getattr(self.sp, 'numax', None)
        if nmax is None and hasattr(self.sp, 'nu'):
            nmax = self.sp.nu[-1]
        if nmax is None:
            return 40
        kmax = max(k for k, _ in self.speeds)
        return int(np.ceil(nmax * kmax / self.fs)) + 1

    def _G(self, f):
        if self.dm is None:
            return torch.ones_like(f, dtype=bk.C128)
        w0 = self.dm[0] / self.fs
        s = 2j * np.pi * f
        return w0 ** 2 * (2 * np.pi) ** 2 / (s * s + 2 * self.dm[1] * (2 * np.pi * w0) * s + (2 * np.pi * w0) ** 2)

    def _fold(self):
        N, dev = self.N, bk.DEV64
        w = torch.arange(N // 2 + 1, device=dev, dtype=bk.F64) / N
        Sp, Xi, Gam, Sf = 0, 0, 0, 0
        s = bk.t(self.s, bk.F64, dev)[:, None]
        nf = self._nfold()
        for n in range(-nf, nf + 1):
            f = w + n
            s2 = torch.sinc(f) ** 2
            G = self._G(f)
            pp = self._S('pp', f).real
            pp = pp + self._vib(f)
            aa = self._S('aa', f)
            aa = aa.real * s if torch.is_tensor(aa) else 0
            meas = aa
            xa = 0
            if self.cross:
                pa = self._S('pa', f)
                if torch.is_tensor(pa):
                    meas = meas + 2 * (pa * s.sqrt()).real
                    xa = (pa * s.sqrt()).conj()
            if hasattr(self.sp, 'S') and 'ee' in self.sp.S:                # scintillation error
                ee, ae = self._S('ee', f).real, self._S('ae', f)
                meas = meas + ee + 2 * (ae * s.sqrt()).real
                if self.cross:
                    pe = self._S('pe', f)
                    meas = meas + 2 * pe.real
                    xa = xa + pe.conj()
            Sp = Sp + s2 * (pp + meas)
            Xi = Xi + s2 * torch.exp(-2j * np.pi * f * self.Delta) * G * (pp + xa)
            Sf = Sf + pp
        self.wts = torch.full((N // 2 + 1,), 2.0 / N, device=dev, dtype=bk.F64)
        self.wts[0] = self.wts[-1] = 1.0 / N
        self.Sp0, self.Sp = Sp, Sp + bk.t(self.noise, bk.F64, dev)[:, None]
        self.Xi, self.Gam = Xi, self._gamma(w)
        self.var_phi = (Sf * self.wts).sum(-1)
        self.w = w
        self.z1 = torch.exp(-2j * np.pi * w)
        self.Pd = self._poly(self.num) / self._poly(self.den)

    def _gamma(self, w, nf=4000):
        """Gamma(w) = sum_n sinc^2 |G|^2: exactly 1 for the ideal DM (the full alias sum), else
        folded over +-nf aliases (|G|^2 sinc^2 decays as f^-6)."""
        if self.dm is None:
            return torch.ones_like(w)
        G = 0
        for n0 in range(-nf, nf + 1, 500):
            f = w[None] + torch.arange(n0, min(n0 + 500, nf + 1), device=w.device, dtype=bk.F64)[:, None]
            G = G + (torch.sinc(f) ** 2 * self._G(f).abs() ** 2).sum(0)
        return G

    def _vib(self, f):
        out = torch.zeros((len(self.modes), f.shape[0]), device=f.device, dtype=bk.F64)
        for (m, f0, z, var) in self.vib:
            j = np.flatnonzero(self.modes == m)
            if len(j):
                f0 = f0 / self.fs
                out[j[0]] += var * 2 * z * f0 ** 3 / np.pi / ((f0 ** 2 - f ** 2) ** 2 + (2 * z * f0 * f) ** 2)
        return out

    def _poly(self, c, z1=None):
        z1 = self.z1 if z1 is None else z1
        c = bk.t(np.asarray(c, float), bk.F64, z1.device) if not torch.is_tensor(c) else c
        k = torch.arange(c.shape[-1], device=z1.device)
        return (c[..., None].to(bk.C128) * z1 ** k[:, None]).sum(-2)

    # -- cost of a closed-form transfer F (per mode, half grid)
    def cost_F(self, F, sel=slice(None)):
        return self.var_phi[sel] + (self.wts * (self.Gam * F.abs() ** 2 * self.Sp[sel] - 2 * (F * self.Xi[sel]).real)).sum(-1)

    # ======================================================================= bounds
    def bound(self, kind='siso', k=None, return_filter=False, n_mimo=None, correct=True, dev=None, single=True):
        """Causal Wiener bound. kind 'siso' (all modes), 'mimo' (first k block modes) or 'mixed'
        (MIMO on the first k, SISO on the rest). Returns dict(rms: per-mode residual [nm], total: rms of
        all the modes [nm], J: per-mode variance [nm^2] (adds up over modes), F: optimal filter (siso)).
        MIMO: Wilson on n_mimo frequencies (default: power of 2 spanning >= 32 s, needed for the long
        tip/tilt memory, see README), corrected by SISO(fine per-mode) - SISO(block diagonal);
        dev: device of the K x K linear algebra (default DEV64, the CPU if it does not fit);
        single: complex64 MIMO linear algebra, lags and J in float64 (default; vs double: 1e-4 on the total,
        1.5e-3 per mode, half the memory). The SISO quantities are always float64 (J << var_phi)."""
        if kind == 'siso':
            out = self._siso(self.Sp, self.Xi, self.Gam, self.var_phi, self.N, return_filter)
        else:
            k = k or self.sp.K
            n_mimo = n_mimo or int(2 ** max(12, np.ceil(np.log2(32 * self.fs))))
            Jm = self._mimo(k, n_mimo, correct, dev, single)
            out = self._siso(self.Sp, self.Xi, self.Gam, self.var_phi, self.N)
            out['J'][:k] = Jm
            if kind == 'mimo':
                out['J'] = out['J'][:k]
        out['rms'] = np.sqrt(np.maximum(out['J'], 0))
        out['total'] = rms(out['J'])
        return out

    @staticmethod
    def _siso(Sp, Xi, Gam, var, N, return_filter=False):
        L = _cep_min_phase(Sp, N)
        Mg = _cep_min_phase(Gam, N)
        K = Xi.conj() / (L.conj() * Mg.conj())
        k = torch.fft.irfft(K, n=N, dim=-1)[..., :N // 2]
        J = var - (k ** 2).sum(-1)
        out = dict(J=bk.n(J))
        if return_filter:
            kp = torch.zeros(K.shape[:-1] + (N,), dtype=bk.F64, device=K.device)
            kp[..., :N // 2] = k
            out['F'] = torch.fft.rfft(kp, dim=-1) / (Mg * L)
        return out

    def _fold_block(self, k, N, dev=None, single=False):
        """Folded K x K S_p (with noise) and Xi of the first k modes on the half grid of N points, from the
        block spectra. The arrays live on the GPU if they fit, else in host RAM (work streamed through
        the GPU). Returns dict(Sp, Xi, var, Gam, w, wts, dev, store, N, k, cdt)."""
        sp = self.sp
        Nh = N // 2 + 1
        cdt = bk.C64 if single else bk.C128
        dev = dev or bk.DEV64
        need = 5 * Nh * k * k * (8 if single else 16)
        store = dev if (dev.type != 'cuda' or need < 0.6 * torch.cuda.mem_get_info(dev)[1]) else torch.device('cpu')
        self.mimo_dev = f'{dev} (arrays on {store})'
        assert list(self.modes[:k]) == list(range(k)), 'MIMO needs the leading modes'
        w = torch.arange(Nh, device=dev, dtype=bk.F64) / N
        sq = bk.t(np.sqrt(self.s[:k]), bk.F64, dev)
        Sp = torch.empty((Nh, k, k), dtype=cdt, device=store)
        Xi = torch.empty_like(Sp)
        Bt = None
        names = ('pp', 'aa', 'pa') if self.cross else ('pp', 'aa')
        if isinstance(sp, FuncSpectra):
            get = lambda nm, x: (bk.t(sp.bf[nm](bk.n(x)), cdt, dev)[:, :k, :k] if sp.bf[nm] else None)
        else:
            Bt = {nm: bk.t(sp.B[nm][:, :k, :k], bk.C64, dev).permute(1, 2, 0) for nm in names if nm in sp.B}
            dnub = sp.nub[1] - sp.nub[0]
            get = lambda nm, x: (_interp(Bt[nm], dnub, x.to(bk.F32 if single else bk.F64)).permute(2, 0, 1).to(cdt)
                                 if nm in Bt else None)
        nf = self._nfold()
        noise = bk.t(self.noise_cov(k), cdt, dev)[None]
        var = torch.zeros((Nh, k), dtype=bk.F64, device=dev)
        fc = max(16, int(2.5e8 / (k * k * 8)))
        for sl in _slices(Nh, fc):                            # frequency chunks: bounded temporaries
            wc = w[sl]
            Spc, Xic = 0, 0
            for n in range(-nf, nf + 1):
                f = wc + n
                s2 = (torch.sinc(f) ** 2)[:, None, None]
                neg = (f < 0)[:, None, None]
                pp, aa, pa = 0, 0, 0
                for kk, wk in self.speeds:
                    x = f.abs() * self.fs / kk
                    c = wk * self.fs / kk * self.kr0
                    pp = pp + c * get('pp', x)
                    a_ = get('aa', x)
                    aa = aa + (c * a_ if a_ is not None else 0)
                    if self.cross:
                        p_ = get('pa', x)
                        pa = pa + (c * p_ if p_ is not None else 0)
                pp = torch.where(neg, pp.conj(), pp) + torch.diag_embed(self._vib(f)[:k].T.to(cdt))
                meas = torch.where(neg, aa.conj(), aa) * sq[:, None] * sq[None, :] if torch.is_tensor(aa) else 0
                xa = 0
                if self.cross and torch.is_tensor(pa):
                    pa = torch.where(neg, pa.conj(), pa) * sq[None, :]
                    meas = meas + pa + pa.mH
                    xa = pa.mH
                Spc = Spc + s2.to(var.dtype) * (pp + meas)
                Xic = Xic + (s2 * torch.exp(-2j * np.pi * f * self.Delta)[:, None, None]
                             * self._G(f)[:, None, None]).to(cdt) * (pp + xa)
                var[sl] += torch.diagonal(pp, dim1=1, dim2=2).real
            Spc = Spc + noise
            Sp[sl] = (0.5 * (Spc + Spc.mH)).to(store)          # exact Hermitian symmetry
            Xi[sl] = Xic.to(store)
        del get, Bt
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        wts = torch.full((Nh,), 2.0 / N, device=dev, dtype=bk.F64)
        wts[0] = wts[-1] = 1.0 / N
        var = (var * wts[:, None]).sum(0)
        Gam = self._gamma(w)
        return dict(Sp=Sp, Xi=Xi, var=var, Gam=Gam, w=w, wts=wts, dev=dev, store=store, N=N, k=k, cdt=cdt)

    def _mimo(self, k, n_mimo, correct, dev=None, single=False):
        """MIMO bound on the first k modes (block spectra, n_mimo grid), SISO fine-minus-coarse corrected.
        single: complex64 linear algebra (lags and J accumulated in float64)."""
        b = self._fold_block(k, n_mimo, dev, single)
        Sp, Xi, var, Gam, w, dev, store, N, cdt = (b[x] for x in ('Sp', 'Xi', 'var', 'Gam', 'w', 'dev', 'store', 'N', 'cdt'))
        del b
        Nh = N // 2 + 1
        dSp = torch.diagonal(Sp, dim1=1, dim2=2).T.real.to(dev, bk.F64).clone()     # Sp is whitened in place below
        dXi = torch.diagonal(Xi, dim1=1, dim2=2).T.to(dev, bk.C128).clone()
        Lam, psi, it = wilson(Sp, N, dev=dev)                # Sp is whitened in place
        del Sp
        self.wilson_it = it
        Mg = _cep_min_phase(Gam.real, N).to(cdt)
        # K = Xi^H L^-H / conj(M), L^-1 = psi^-1 diag(Lam)^-1  (stored in place of Xi)
        ch = max(1, int(1.5e9 / (6 * k * k * Xi.element_size())))
        for sl in _slices(Nh, ch):
            Pi = torch.linalg.inv(psi[sl].to(dev))
            Xi[sl] = ((Pi @ (Xi[sl].to(dev) / Lam[sl, :, None])).mH / Mg[sl].conj()[:, None, None]).to(store)
        del psi
        J = var.clone()
        rows = max(1, int(1e9 / (N * k * 8)))
        for sl in _slices(k, rows):                           # causal lags, in row chunks
            kl = torch.fft.irfft(Xi[:, sl].to(dev), n=N, dim=0)[:N // 2]
            J[sl] -= (kl.double() ** 2).sum((0, 2))
        del Xi
        J = bk.n(J)
        if correct:      # SISO on the same coarse block spectra vs SISO on the fine per-mode spectra
            Jc = self._siso(dSp, dXi, Gam.real, var, N)['J']
            Jf = self._siso(self.Sp[:k], self.Xi[:k], self.Gam, self.var_phi[:k], self.N)['J']
            self.mimo_raw = J.copy()
            J = J + (Jf - Jc)
        return J

    # ======================================================================= FIR on POL (AR / VAR)
    def _ar_moments(self, order, sel=slice(None)):
        """Per-mode lag moments on the fine grid: G[m, d] = <Gamma S_p cos(2 pi w d)>, d = 0..order,
        X[m, l] = Re <Xi exp(-2 i pi w l)>, l = 0..order (float64)."""
        d = torch.arange(order + 1, device=self.w.device, dtype=bk.F64)
        c = torch.cos(2 * np.pi * self.w[:, None] * d)                       # (Nh, o+1)
        e = torch.exp(-2j * np.pi * self.w[:, None] * d)
        G = (self.Sp[sel] * (self.wts * self.Gam)) @ c
        X = ((self.Xi[sel] * self.wts) @ e).real
        return G, X

    def _var_moments(self, k, order, n_mimo, single):
        """Block lag moments of the first k modes: G[d] = <Gamma S_p e^{2 i pi w d}> (d = -order..order),
        X[l] = <Xi e^{-2 i pi w l}> (l = 0..order), real (k x k), float64."""
        key = (k, order, n_mimo, single)
        if getattr(self, '_vm_cache', (None,))[0] == key:
            return self._vm_cache[1]
        b = self._fold_block(k, n_mimo, None, single)
        dev, w, wts, Gam = b['dev'], b['w'], b['wts'], b['Gam']
        dd = torch.arange(-order, order + 1, device=dev, dtype=bk.F64)
        ll = torch.arange(order + 1, device=dev, dtype=bk.F64)
        G = torch.zeros((2 * order + 1, k, k), dtype=bk.F64, device=dev)
        X = torch.zeros((order + 1, k, k), dtype=bk.F64, device=dev)
        for sl in _slices(len(w), max(16, int(2.5e8 / (k * k * 16)))):
            ws = (wts * Gam)[sl]
            G += torch.einsum('fd,fij->dij', ws[:, None] * torch.exp(2j * np.pi * w[sl, None] * dd), b['Sp'][sl].to(dev, bk.C128)).real
            X += torch.einsum('fl,fij->lij', wts[sl, None] * torch.exp(-2j * np.pi * w[sl, None] * ll), b['Xi'][sl].to(dev, bk.C128)).real
        self._vm_cache = (key, (G, X, b['var']))
        return G, X, b['var']

    @staticmethod
    def _stack(G, X, order, k):
        """Normal equations of a k-input FIR of order 'order': GG (k(o+1) x k(o+1)), XX (k(o+1) x k)."""
        GG = torch.cat([torch.cat([G[order + m - l] for m in range(order + 1)], 1) for l in range(order + 1)], 0)
        XX = torch.cat([X[l] for l in range(order + 1)], 0)
        return 0.5 * (GG + GG.T), XX

    def optimize_fir(self, kind='var', order=2, k=None, n_inputs=None, n_mimo=None, single=True, min_gain=0.0):
        """Optimal FIR filter on the pseudo-open-loop measurements, u_o(t) = sum_{l=0..order} sum_i
        F_l[o, i] p_i(t - l) (order + 1 lags), closed form from the model spectra (normal equations).
        kind 'ar': each mode uses only its own measurements (all modes, fine per-mode spectra).
        kind 'var': the first k block modes (default all of the block) use the measurements of all k
        modes (n_inputs=None) or of themselves + n_inputs - 1 other modes chosen by greedy forward
        selection on the cost J itself (see select_inputs; min_gain: stop adding inputs to a mode when the
        next one reduces its variance by less than min_gain x the MEAN AR variance of the modes, i.e. one
        absolute threshold for all the modes, which places the inputs where they reduce the total most);
        AR on the
        remaining modes. The VAR diagonal is
        corrected by AR(fine) - AR(block), as the MIMO bound. In feedback the filter is
        C = (I - P_d F)^-1 F (a matrix IIR); an RTC can also run F directly on the POL measurements."""
        o = order
        G1, X1 = self._ar_moments(o)
        T = torch.stack([torch.stack([G1[:, abs(m - l)] for m in range(o + 1)], -1) for l in range(o + 1)], -2)
        f_ar = torch.linalg.solve(T, X1[..., None])[..., 0]                    # (M, o+1)
        J_ar = bk.n(self.var_phi - (f_ar * X1).sum(-1))
        ctrl = FirController('ar', o, self.modes, bk.n(f_ar), J_ar)
        if kind == 'ar':
            return ctrl
        k = k or self.sp.K
        n_mimo = n_mimo or int(2 ** max(12, np.ceil(np.log2(8 * self.fs))))      # FIR moments: 8 s grid is enough (README)
        G, X, var = self._var_moments(k, o, n_mimo, single)
        GG, XX = self._stack(G, X, o, k)
        if n_inputs is None:
            inputs = np.tile(np.arange(k), (k, 1))
            D = GG.diagonal().sqrt()
            F = (torch.linalg.solve(GG / D[:, None] / D[None], XX / D[:, None]) / D[:, None]).T     # (k, k(o+1))
        else:
            inputs, gains = self._greedy(GG, XX, var, o, k, n_inputs, min_gain)
            F = torch.zeros((k, k * (o + 1)), dtype=bk.F64, device=GG.device)
            for n in np.unique((inputs >= 0).sum(1)):          # outputs with the same number of inputs
                rows = np.flatnonzero((inputs >= 0).sum(1) == n)
                sel = inputs[rows, :n]
                idx = torch.tensor((np.arange(o + 1)[None, :, None] * k + sel[:, None, :]).reshape(len(rows), -1),
                                   device=GG.device)
                r_ = torch.tensor(rows, device=GG.device)
                Gs = GG[idx[:, :, None], idx[:, None, :]]                       # (r, n(o+1), n(o+1))
                xs = XX[idx, r_[:, None]]                                       # (r, n(o+1))
                D = torch.diagonal(Gs, dim1=1, dim2=2).sqrt()
                y = torch.linalg.solve(Gs / D[:, :, None] / D[:, None], (xs / D)[..., None])[..., 0] / D
                F[r_[:, None], idx] = y
            self.var_gains = gains
        Jv = bk.n(var - (F * XX.T).sum(-1))
        # AR on the block diagonal (same grid) -> fine-minus-block correction
        Tb = torch.stack([torch.stack([torch.diagonal(G[o + m - l]) for m in range(o + 1)], -1) for l in range(o + 1)], -2)
        xb = torch.stack([torch.diagonal(X[l]) for l in range(o + 1)], -1)
        Jarb = bk.n(var - (torch.linalg.solve(Tb, xb[..., None])[..., 0] * xb).sum(-1))
        J = J_ar.copy()
        J[:k] = Jv + (J_ar[:k] - Jarb)
        ctrl = FirController('var', o, self.modes, bk.n(f_ar), J, F=bk.n(F), inputs=inputs, n_mimo=n_mimo)
        self.var_raw = Jv
        return ctrl

    def select_inputs(self, n_inputs, order=2, k=None, n_mimo=None, single=True, min_gain=0.0):
        """Greedy forward selection of the VAR inputs of the first k modes on the cost J (see _greedy).
        Returns inputs (k, n_inputs) (column 0 = the mode itself, -1 = not used) and gains (k, n_inputs):
        variance reduction [nm^2] of each added input (column 0: own-AR gain over no correction)."""
        k = k or self.sp.K
        n_mimo = n_mimo or int(2 ** max(12, np.ceil(np.log2(8 * self.fs))))      # FIR moments: 8 s grid is enough (README)
        G, X, var = self._var_moments(k, order, n_mimo, single)
        GG, XX = self._stack(G, X, order, k)
        return self._greedy(GG, XX, var, order, k, n_inputs, min_gain)

    @staticmethod
    def _greedy(GG, XX, var, o, k, n, min_gain=0.0):
        """Forward stepwise selection, all outputs in one batch. Output m starts from its own measurements
        (AR); at each step the candidate i with the largest exact reduction of J_m given the inputs already
        chosen is added: with A = G_SS, y = A^-1 x_S, B = G_S,i, the gain is r^T (G_ii - B^T A^-1 B)^-1 r,
        r = x_i - B^T y (Schur complement of the normal equations; = conditional Granger gain for Gaussian
        signals). It accounts for the mode's own past, for redundancy between candidates, and for the
        frequency weighting of the loop (noise, delay, DM), which a cross-spectrum threshold does not."""
        P = o + 1
        dev = GG.device
        D = GG.diagonal().sqrt()
        Gb = (GG / D[:, None] / D[None]).reshape(P, k, P, k).permute(1, 3, 0, 2)    # (i, j, P, P), scaled
        Xb = (XX / D[:, None]).reshape(P, k, k).permute(2, 1, 0)                   # (out, in, P)
        ar = torch.arange(k, device=dev)
        sel = ar[:, None].clone()                                                  # (k, 1)
        y0 = torch.linalg.solve(Gb[ar, ar], Xb[ar, ar][..., None])[..., 0]
        Jc = var - (y0 * Xb[ar, ar]).sum(-1)
        gains = [var - Jc]
        thr = min_gain * Jc.mean()                            # one absolute threshold: min_gain x mean AR variance
        active = torch.ones(k, dtype=torch.bool, device=dev)
        I = torch.eye(P, dtype=GG.dtype, device=dev)
        for t in range(1, min(n, k)):
            T = sel.shape[1]
            A = Gb[sel[:, :, None], sel[:, None, :]].permute(0, 1, 3, 2, 4).reshape(k, T * P, T * P)
            b = Xb[ar[:, None], sel].reshape(k, T * P)
            y = torch.linalg.solve(A, b[..., None])[..., 0]
            B = Gb[sel].permute(0, 1, 3, 2, 4).reshape(k, T * P, k, P)               # (out, TP, cand, P)
            AiB = torch.linalg.solve(A, B.reshape(k, T * P, k * P)).reshape(k, T * P, k, P)
            Sc = Gb[ar, ar][None] - torch.einsum('ozca,ozcb->ocab', B, AiB)           # (out, cand, P, P)
            r = Xb - torch.einsum('ozca,oz->oca', B, y)                               # (out, cand, P)
            used = torch.zeros((k, k), dtype=torch.bool, device=dev)
            used[ar[:, None], sel] = True
            Sc[used] = I
            g = (r * torch.linalg.solve(Sc, r[..., None])[..., 0]).sum(-1)
            g[used] = -np.inf
            gbest, best = g.max(1)
            active &= gbest > thr
            sel = torch.cat([sel, best[:, None]], 1)          # inactive outputs: kept for shape, marked -1 below
            Jc = Jc - torch.where(active, gbest, 0)
            gains.append(torch.where(active, gbest, 0))
        inputs = bk.n(sel).copy()
        g = np.stack([bk.n(x) for x in gains], 1)
        inputs[:, 1:][g[:, 1:] <= 0] = -1                                          # inputs not used
        return inputs, g

    def _cost_fir(self, ctrl):
        o = ctrl.order
        G1, X1 = self._ar_moments(o)
        f = bk.t(ctrl.f_ar, bk.F64, G1.device)
        T = torch.stack([torch.stack([G1[:, abs(m - l)] for m in range(o + 1)], -1) for l in range(o + 1)], -2)
        J = bk.n(self.var_phi + torch.einsum('ml,mln,mn->m', f, T, f) - 2 * (f * X1).sum(-1))
        if ctrl.kind == 'var':
            k = ctrl.F.shape[0]
            G, X, var = self._var_moments(k, o, ctrl.n_mimo, True)
            GG, XX = self._stack(G, X, o, k)
            F = bk.t(ctrl.F, bk.F64, GG.device)
            Jv = var + ((F @ GG) * F).sum(-1) - 2 * (F * XX.T).sum(-1)
            # diagonal correction: own-mode taps on the fine grid minus on the block grid
            fo = F.reshape(k, o + 1, k)[torch.arange(k), :, torch.arange(k)]   # (k, o+1)
            Tb = torch.stack([torch.stack([torch.diagonal(G[o + m - l]) for m in range(o + 1)], -1) for l in range(o + 1)], -2)
            xb = torch.stack([torch.diagonal(X[l]) for l in range(o + 1)], -1)
            Jdb = var + torch.einsum('ml,mln,mn->m', fo, Tb, fo) - 2 * (fo * xb).sum(-1)
            Jdf = self.var_phi[:k] + torch.einsum('ml,mln,mn->m', fo.to(T.device), T[:k], fo.to(T.device)) - 2 * (fo.to(T.device) * X1[:k]).sum(-1)
            J[:k] = bk.n(Jv) + bk.n(Jdf - Jdb)
        return J

    def noise_cov(self, k):
        """k x k noise covariance [nm^2/frame] of the first k handled modes (phase units)."""
        if self.rec is None or not self.flux:
            return np.diag(self.noise[:k])
        R = np.asarray(self.rec)[self.modes[:k]]
        ph = np.ones(R.shape[1]) if self.photon is None else np.asarray(self.photon)
        C = (R * ph) @ R.T / self.flux + R @ R.T * self.ron / self.flux ** 2
        return C / np.outer(self.og[self.modes[:k]], self.og[self.modes[:k]])

    # ======================================================================= controllers
    def cost(self, ctrl, gain=1.0):
        """Per-mode residual VARIANCE [nm^2] of a fixed controller (gain multiplies it); nan if unstable.
        np.sqrt(J) per mode, rms(J) for the total, in nm."""
        if isinstance(ctrl, FirController):
            if gain != 1.0:
                raise NotImplementedError('gain error with a POL filter changes the POL reconstruction: '
                                          'only gain = 1 is implemented for AR / VAR')
            assert np.array_equal(self.modes, ctrl.modes), 'AR / VAR controllers need the same modes'
            return self._cost_fir(ctrl)
        idx = np.searchsorted(self.modes, ctrl.modes)
        assert np.all(self.modes[idx] == ctrl.modes), 'controller modes not handled by this loop'
        b = bk.t(ctrl.b * gain, bk.F64, bk.DEV64)
        a = bk.t(ctrl.a, bk.F64, bk.DEV64)
        C = self._poly(b) / self._poly(a)
        F = C / (1 + C * self.Pd)
        J = self.cost_F(F, bk.t(idx, dev=bk.DEV64))
        ok = self._cl_stable(b, a)
        return np.where(bk.n(ok), bk.n(J), np.nan)

    def _cl_stable(self, b, a):
        num, den = (bk.t(np.asarray(x, float), bk.F64, b.device) for x in (self.num, self.den))
        ch = _conv(a, den) if len(self.den) > 1 else a
        bn = _conv(b, num)
        n = max(ch.shape[-1], bn.shape[-1])
        ch = torch.nn.functional.pad(ch, (0, n - ch.shape[-1])) + torch.nn.functional.pad(bn, (0, n - bn.shape[-1]))
        return _schur_stable(ch)

    def optimize(self, kind='iir2', modes=None, sens_max_db=None, n_coarse=2 ** 12, n_random=6,
                 iters=(60, 30, 30), seed=1, verbose=False, start=None):
        """Batched optimisation of one SISO controller per mode ('int', 'leaky', 'iir2', 'iir3'): all modes
        and starts at once (damped Newton with exact Hessians on a stable-pole parametrisation;
        closed-loop stability by Schur-Cohn, |S| <= sens_max_db (default SENS_MAX_DB, inf = no limit) as a stiff penalty). Coarse grid
        (n_coarse), warm start from the neighbouring modes, polish on this loop's grid.
        iters: Newton iterations of the three phases. start: controller of the same kind and modes optimised in a similar condition
        (another noise): replaces the start set, first phase skipped."""
        t0 = time.time()
        sel = np.arange(len(self.modes)) if modes is None else np.searchsorted(self.modes, modes)
        coarse = self if n_coarse >= self.N else self._resampled(n_coarse)
        smin = 10 ** (-(SENS_MAX_DB if sens_max_db is None else sens_max_db) / 10)
        jref = torch.clamp(coarse._siso_sel(sel), min=1e-30)
        ar = torch.arange(len(sel), device=bk.DEV64)
        if start is not None:
            best, fb = start.theta
        else:
            th0, fam0 = _starts(kind, n_random, seed)                    # (S, P), (S,)
            th = bk.t(th0, bk.F64, bk.DEV64)[:, None].expand(-1, len(sel), -1)
            fam = bk.t(fam0, dev=bk.DEV64)[:, None].expand(-1, len(sel))
            th, J = _newton(coarse, kind, th, fam, sel, jref, smin, iters[0], tol=1e-8)
            ib = J.argmin(0)
            best, fb = th[ib, ar], fam[ib, ar]
        # each mode also restarts from the best of its neighbours
        th = torch.stack([best] + [best.roll(s, 0) for s in (1, -1, 2, -2)])
        fam = torch.stack([fb] + [fb.roll(s, 0) for s in (1, -1, 2, -2)])
        th, J = _newton(coarse, kind, th, fam, sel, jref, smin, iters[1], tol=1e-8)
        ib = J.argmin(0)
        best, fb = th[ib, ar][None], fam[ib, ar][None]
        jref = torch.clamp(self._siso_sel(sel), min=1e-30)
        th, J = _newton(self, kind, best, fb, sel, jref, smin, iters[2])
        b, a = _theta_to_ba(kind, th[0], fb[0])
        ctrl = Controller(kind, bk.n(b), bk.n(a), self.modes[sel], bk.n(J[0] * jref))
        ctrl.J, ctrl.theta = self.cost(ctrl), (th[0], fb[0])
        if verbose:
            print(f'{kind}: {len(sel)} modes optimised in {time.time() - t0:.1f}s')
        return ctrl

    def _siso_sel(self, sel):
        return bk.t(self._siso(self.Sp[sel], self.Xi[sel], self.Gam, self.var_phi[sel], self.N)['J'], bk.F64, bk.DEV64)

    def _resampled(self, N):
        """Same loop on a coarser grid (subsampling the cached folded spectra, exact at the nodes)."""
        new = object.__new__(Loop)
        new.__dict__.update(self.__dict__)
        r = self.N // N
        new.N = N
        new.Sp, new.Xi, new.Gam, new.w = self.Sp[:, ::r], self.Xi[:, ::r], self.Gam[::r], self.w[::r]
        new.wts = torch.full((N // 2 + 1,), 2.0 / N, device=self.w.device, dtype=bk.F64)
        new.wts[0] = new.wts[-1] = 1.0 / N
        new.z1 = self.z1[::r]
        new.Pd = self.Pd[::r]                            # var_phi: exact (fine) value, kept
        return new


def _conv(a, b):
    """batched polynomial product (..., na) x (nb,) -> (..., na + nb - 1)."""
    out = torch.zeros(a.shape[:-1] + (a.shape[-1] + b.shape[-1] - 1,), dtype=a.dtype, device=a.device)
    for i in range(b.shape[-1]):
        out[..., i:i + a.shape[-1]] += a * b[i]
    return out


# ============================================================================ controllers

def rms(J):
    """Total rms residual [nm] of per-mode variances J [nm^2] (nan = unstable mode -> nan)."""
    return float(np.sqrt(np.sum(J)))


class Controller:
    """One SISO controller per mode, each optimised on its own mode's cost:
    C(z) = sum b_k z^-k / sum a_k z^-k (a_0 = 1). J: per-mode variance [nm^2] in the design loop;
    rms: per-mode residual [nm]; total: rms over the modes [nm]."""

    def __init__(self, kind, b, a, modes, J=None):
        self.kind, self.b, self.a, self.modes, self.J = kind, b, a, np.asarray(modes), J

    rms = property(lambda s: np.sqrt(s.J))
    total = property(lambda s: rms(s.J))

    def __repr__(self):
        return f'Controller({self.kind}, {len(self.modes)} modes)'


class FirController:
    """FIR filters on the pseudo-open-loop measurements (order + 1 lags). f_ar (M, order+1): per-mode
    AR taps (all modes). kind 'var': F (k, k (order+1)) for the first k modes, F[o, l k + i] = tap of lag l
    from input mode i (inputs: the modes used by each output); the other modes use f_ar.
    J: per-mode variance [nm^2]; rms [nm]; total [nm rms]."""

    def __init__(self, kind, order, modes, f_ar, J, F=None, inputs=None, n_mimo=None):
        self.kind, self.order, self.modes, self.f_ar, self.J = kind, order, np.asarray(modes), f_ar, J
        self.F, self.inputs, self.n_mimo = F, inputs, n_mimo

    rms = property(lambda s: np.sqrt(s.J))
    total = property(lambda s: rms(s.J))

    def taps(self):
        """VAR taps as (order + 1, k, k) matrices F_l (u = sum_l F_l p(t - l))."""
        k = self.F.shape[0]
        return self.F.reshape(k, self.order + 1, k).transpose(1, 0, 2)

    def __repr__(self):
        return f'FirController({self.kind}({self.order}), {len(self.modes)} modes)'


RHO = 1 - 1e-9          # controller pole radius limit: 1 (not exactly, to keep C / (1 + C P) finite at DC); 0.9995 until 2026-12-18
RHO_LEAK = RHO          # the same for the leak of the leaky integrator
SENS_MAX_DB = 20.0      # default limit on |S| in Loop.optimize; np.inf: none
INT_POLE = 1 - 1e-9     # 'int': pure integrator; the pole is not exactly 1 only to keep C / (1 + C P) finite at DC


def _theta_to_ba(kind, th, fam=None):
    """Stable-pole parametrisation. leaky: (log g, logit(lambda / RHO_LEAK)). iir2: (b0, b1, b2, u, v)
    with the pole pair either complex (fam True: r = RHO sigmoid(u), angle = pi sigmoid(v)) or real
    (p_i = RHO tanh(u), RHO tanh(v)); iir3: (b0..b3, w, u, v), extra real pole RHO tanh(w)."""
    if kind == 'leaky':
        g, lam = torch.exp(th[..., 0]), RHO_LEAK * torch.sigmoid(th[..., 1])
        return g[..., None], torch.stack([torch.ones_like(g), -lam], -1)
    if kind == 'int':                                                # (log g,): g / (1 - z^-1)
        g = torch.exp(th[..., 0])
        return g[..., None], torch.stack([torch.ones_like(g), torch.full_like(g, -INT_POLE)], -1)
    u, v = th[..., -2], th[..., -1]
    r, ang = RHO * torch.sigmoid(u), np.pi * torch.sigmoid(v)
    p1, p2 = RHO * torch.tanh(u), RHO * torch.tanh(v)
    fam = fam[(...,) + (None,) * (th.dim() - 1 - fam.dim())] if fam is not None else torch.ones_like(u, dtype=torch.bool)
    a1 = torch.where(fam, -2 * r * torch.cos(ang), -(p1 + p2))
    a2 = torch.where(fam, r * r, p1 * p2)
    one = torch.ones_like(a1)
    if kind == 'iir2':
        return th[..., :3], torch.stack([one, a1, a2], -1)
    c = -RHO * torch.tanh(th[..., -3])                               # (1 + c z^-1), pole at -c
    return th[..., :4], torch.stack([one, a1 + c, a2 + c * a1, c * a2], -1)


def _logit(x):
    x = np.clip(x, 1e-9, 1 - 1e-9)
    return np.log(x / (1 - x))


def _ba_to_theta(kind, b, a):
    """inverse of _theta_to_ba (starts): returns (theta, family)."""
    if kind == 'leaky':
        return np.array([np.log(b[0]), _logit(-a[1] / RHO_LEAK)]), True
    if kind == 'int':
        return np.array([np.log(b[0])]), True
    rts = np.roots(a[:3]) if len(a) > 2 and a[2] != 0 else np.array([-a[1], 0.0])
    if np.iscomplexobj(rts) and abs(rts[0].imag) > 0:
        z = rts[np.argmax(rts.imag)]
        uv = [_logit(abs(z) / RHO), _logit(np.angle(z) / np.pi)]
        fam = True
    else:
        p = np.clip(np.real(rts) / RHO, -0.999999, 0.999999)
        uv, fam = list(np.arctanh(p)), False
    return np.concatenate([b[:3], uv]), fam


def _starts(kind, n_random, seed):
    """Start set (theta (S, P), family (S,)) from sd_model's: defaults, resonant, random."""
    rng = np.random.default_rng(seed)
    if kind == 'leaky':
        th = [_ba_to_theta('leaky', [g], [1, -l])[0] for g in (0.1, 0.3, 0.6) for l in (0.9, 0.99, 0.999)]
        return np.array(th), np.ones(len(th), bool)
    if kind == 'int':
        th = [[np.log(g)] for g in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7)]
        return np.array(th), np.ones(len(th), bool)
    ba = [([0.50, -0.50, 0.10], [1, -1.90, 0.91]), ([0.40, -0.35, 0.05], [1, -1.85, 0.88]),
          ([0.35, -0.25, 0.05], [1, -1.60, 0.70]), ([0.70, -0.50, 0.20], [1, -0.95, 0.05]),
          ([0.3, 0.0, 0.0], [1, -0.999, 0.0]), ([0.5, -0.2, 0.0], [1, -1.2, 0.2]),
          ([0.05, 0.0, 0.0], [1, -0.99, 0.0]), ([0.15, 0.0, 0.0], [1, -0.999, 0.0])]
    for rad in (0.998, 0.9993):                                         # resonant starts (sd_model)
        for t in 2 * np.pi * np.array([1e-3, 3e-3, 1e-2]):
            ba.append(([0.2, -0.35, 0.155], np.real(np.poly(rad * np.exp(1j * t * np.array([1, -1]))))))
    for _ in range(n_random):
        poles = rng.uniform(0.2, 0.999, 2) * np.exp(1j * rng.uniform(-0.35, 0.35, 2))
        ba.append((np.concatenate([[rng.uniform(0.05, 0.75)], rng.uniform(-0.6, 0.6, 2)]), np.real(np.poly(poles))))
    tf = [_ba_to_theta('iir2', np.asarray(b, float), np.asarray(a, float)) for b, a in ba]
    th, fam = np.array([t for t, _ in tf]), np.array([f for _, f in tf])
    if kind == 'iir3':        # b3 = 0 and an extra real pole at 0 or 0.9
        th = np.concatenate([th[:, :3], np.zeros((len(th), 2)), th[:, 3:]], 1)
        th2 = th.copy()
        th2[:, 4] = np.arctanh(0.9)
        th, fam = np.concatenate([th, th2]), np.concatenate([fam, fam])
    return th, fam


def _objective(loop, kind, th, fam, sel, jref, smin):
    b, a = _theta_to_ba(kind, th, fam)
    C = loop._poly(b) / loop._poly(a)
    Lw = C * loop.Pd
    F = C / (1 + Lw)
    J = loop.cost_F(F, sel) / jref
    # sensitivity limit as a stiff quadratic penalty on the log margin (violation ~1e-3 dB)
    if smin > 0:
        marg = torch.log((1 + Lw).abs() ** 2).amin(-1) - np.log(smin)
        J = J + 1e3 * torch.relu(-marg) ** 2
    ok = loop._cl_stable(b, a) & torch.isfinite(J)
    return J, ok


def _newton(loop, kind, th, fam, sel, jref, smin, iters, tol=1e-12, max_rej=12):
    """Batched damped Newton (all modes x starts at once). Exact per-element gradient and Hessian
    (autograd; the elements are independent), saddle-free step -V (|e| + lam)^-1 V^T g, a step is
    accepted per element if the closed loop stays stable and J decreases (lam / 3), else lam x 4.
    An element is left out of the next iterations once it converged: relative decrease < tol, or max_rej
    rejected steps in a row (lam x 4^max_rej: no descent left)."""
    shape, P = th.shape[:-1], th.shape[-1]
    sel = bk.t(sel, dev=th.device).expand(shape).reshape(-1)
    th, fam, jref = th.reshape(-1, P).clone(), fam.reshape(-1), jref.expand(shape).reshape(-1)

    def ev(x, i):
        x = x.detach().requires_grad_(True)
        J, ok = _objective(loop, kind, x, fam[i], sel[i], jref[i], smin)
        g, = torch.autograd.grad(torch.where(ok, J, 0 * J).sum(), x, create_graph=True)
        H = torch.autograd.grad(g, x, eye[:, None].expand(P, len(x), P), is_grads_batched=True)[0].movedim(0, -1)
        return torch.where(ok, J.detach(), torch.full_like(J, np.inf)), ok, torch.nan_to_num(g.detach()), \
            torch.nan_to_num(0.5 * (H + H.mT).detach())
    eye = torch.eye(P, dtype=th.dtype, device=th.device)
    i = torch.arange(len(th), device=th.device)
    J, ok, g, H = ev(th, i)
    lam = 1e-3 * torch.linalg.eigvalsh(H).abs().amax(-1).clamp(min=1e-12)
    rej = torch.zeros_like(i)
    i = i[torch.isfinite(J)]                                          # an unstable start never moves
    for it in range(iters):
        if not len(i):
            break
        e, V = torch.linalg.eigh(H[i])
        x = th[i] - (V @ ((V.mT @ g[i][..., None]) / (e.abs() + lam[i][..., None])[..., None]))[..., 0]
        Jx, okx, gx, Hx = ev(x, i)
        acc = okx & (Jx < J[i])
        done = acc & ((J[i] - Jx) < tol * J[i].abs())
        k = i[acc]
        th[k], J[k], g[k], H[k] = x[acc], Jx[acc], gx[acc], Hx[acc]
        lam[i] = torch.where(acc, lam[i] / 3, lam[i] * 4)
        rej[i] = torch.where(acc, 0, rej[i] + 1)
        i = i[~done & (rej[i] < max_rej)]
    return th.reshape(*shape, P), J.reshape(shape)


# ============================================================================ studies

def sweep(spectra, kinds=('iir2',), loop_kw=None, opt_kw=None, bound=True, **grids):
    """Build one Loop per point of the grid product (Loop keyword -> list of values) from the same
    spectra, compute the SISO bound and optimise each controller kind. Returns a list of dicts
    (params, loop, bound: SISO bound dict (rms [nm]), ctrl: {kind: Controller})."""
    import itertools
    keys = list(grids)
    out = []
    for vals in itertools.product(*[grids[k] for k in keys]):
        kw = {**(loop_kw or {}), **dict(zip(keys, vals))}
        loop = Loop(spectra, **kw)
        r = dict(params=dict(zip(keys, vals)), loop=loop)
        if bound:
            r['bound'] = loop.bound('siso')
        r['ctrl'] = {k: loop.optimize(k, **(opt_kw or {})) for k in kinds}
        out.append(r)
    return out
