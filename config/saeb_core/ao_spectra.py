"""
Nominal temporal spectra of turbulence and pyramid aliasing on KL modes (multi-layer frozen flow).

One engine (line_spectra) for every quantity that is linear in the phase, x = sum_pix X phi / N_pix:
    S_xy(nu) = sum_l c_l / v_l  G_l(nu / v_l),   G(q) = int dp W(f) X~(f) Y~*(f),  f = q u + p u_perp
u = unit vector of the direction the layer moves toward (phi(r, t) = phi_0(r - v t)), X~ = FT with
exp(-2 i pi f.r), W = OPD spectrum [nm^2 m^2]. Convention (= wiener_bound.py; the old notebook used the
conjugate one): E[x(t + tau) y(t)] = int S_xy(nu) exp(+2 i pi nu tau) dnu.  G(-q) = conj G(q), so
S_xy(-nu) = conj S_xy(nu): only nu >= 0 is stored (two-sided density values, NOT doubled).

Geometry: pupil arrays [row, col] = [y, x]; wind direction theta [deg] from +x (columns) toward +y (rows).
Units: OPD nm, KL modes 1 nm rms each (coefficient = mean over the pupil of map * phi), r0 at 500 nm
along the line of sight, frequencies Hz, spectra nm^2/Hz.
Layers sharing (direction, L0, beta) and without scintillation share one projection G(q).
The spatial frequency is limited to |fx|, |fy| < 1/(2 dx) (pupil grid, as in the e2e), so every spectrum
is EXACTLY zero above sqrt(2) fmax v_max: any wind scaling is exact without extrapolation.
"""
import json
import os
import time
import warnings
import numpy as np
import torch
import yaml
from astropy.io import fits
from scipy.special import j1
import _backend as bk
from pyramid import Pyramid

# von Karman constant (exact: 0.0229 = Gamma(11/6)^2 / (2 pi^(11/3)) (24/5 Gamma(6/5))^(5/6)), x nm^2 / rad^2
NM500 = (500.0 / (2 * np.pi)) ** 2 * 0.022895587


# ============================================================================ inputs

def r0_from_seeing(seeing, lam=500e-9):
    return 0.98 * lam / np.radians(seeing / 3600)


def atmosphere(src, seeing=None, **changes):
    """Plain-dict atmosphere: r0 [m, 500 nm, LOS], L0, D, and per layer frac, h [m, LOS], v [m/s],
    theta [deg], beta, L0l. src: SPECULA yml (heights at zenith -> LOS with the airmass) or dict."""
    if isinstance(src, dict):
        a = {k: (list(v) if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in src.items()}
    else:
        with open(src) as f:
            y = yaml.safe_load(f)
        am = 1 / np.cos(np.radians(y['main'].get('zenithAngleInDeg', 0.0)))
        s = y['seeing']['constant'] if seeing is None else seeing
        frac = np.array(y['atmo']['Cn2'], float)
        a = dict(r0=float(r0_from_seeing(s) * am ** -0.6), L0=float(y['atmo']['L0']),
                 D=float(y['main']['pixel_pupil'] * y['main']['pixel_pitch']),
                 frac=list(frac / frac.sum()), h=list(np.array(y['atmo']['heights'], float) * am),
                 v=list(np.array(y['wind_speed']['constant'], float)),
                 theta=list(np.array(y['wind_direction']['constant'], float)))
        seeing = None
    if seeing is not None:
        a['r0'] = float(r0_from_seeing(seeing))
    a.update({k: (list(v) if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in changes.items()})
    nl = len(a['frac'])
    for k, d in (('beta', 11 / 3), ('L0l', a['L0'])):
        if a.get(k) is None or np.isscalar(a[k]):
            a[k] = [float(a.get(k) or d)] * nl
    a['frac'] = list(np.array(a['frac']) / np.sum(a['frac']))
    return a


def load_basis(basis):
    """Modes (n, n_valid) [1 rms] and pupil mask. basis: dict(root, ifunc, m2c) of SPECULA products,
    (modes, mask) arrays, or a FITS file (HDU1 modes, HDU2 mask)."""
    if isinstance(basis, dict):
        fi = os.path.join(basis['root'], 'ifunc', basis['ifunc'] + '.fits')
        IF, mask = fits.getdata(fi, 1), fits.getdata(fi, 2).astype(bool)
        m2c = fits.getdata(os.path.join(basis['root'], 'm2c', basis['m2c'] + '.fits'), 1)
        return (IF @ m2c).T, mask
    if isinstance(basis, str):
        return fits.getdata(basis, 1), fits.getdata(basis, 2).astype(bool)
    return np.asarray(basis[0]), np.asarray(basis[1], bool)


def resample(modes, mask, n):
    """Block-average modes to an n x n pupil grid (integer factor); re-orthonormalised."""
    f = mask.shape[0] // n
    if f == 1:
        return modes, mask
    assert f * n == mask.shape[0], 'basis grid must be an integer multiple of the pyramid grid'
    g = np.zeros((len(modes),) + mask.shape)
    g[:, mask] = modes
    cnt = mask.reshape(n, f, n, f).sum((1, 3))
    m2 = cnt > f * f / 2
    g = g.reshape(len(modes), n, f, n, f).sum((2, 4))[:, m2] / cnt[m2]
    g -= g.mean(1, keepdims=True)
    q, _ = np.linalg.qr(g.T)
    return q.T * np.sqrt(m2.sum()) * np.sign(np.sum(q.T * g, 1, keepdims=True)), m2


def projection(modes, tol=1e-3):
    """Maps p with <p_i, phase> = least-squares coefficient of mode i: the modes themselves if orthonormal, else inv(Gram) modes. The
    coefficients of the first n modes depend on n: pass the controlled modes only"""
    G = modes @ modes.T / modes.shape[1]
    return modes if np.abs(G - np.eye(len(G))).max() < tol else np.linalg.solve(G, modes)


def remove_piston(modes, tol=1e-6):
    """Pupil mean removed from the modes, re-orthonormalised (1 rms), when any |mean| > tol (unchanged otherwise).
    A basis with piston (e.g. KL modes from measured influence functions on an obstructed pupil, LBT: up to 0.011 rms)
    makes the model count the unseen turbulent piston (microns on 8 m) as aliasing of those modes (m = 0 modes)."""
    p = modes.mean(1, keepdims=True)
    if np.abs(p).max() <= tol:
        return modes
    g = modes - p
    q, _ = np.linalg.qr(g.T)
    return q.T * np.sqrt(modes.shape[1]) * np.sign(np.sum(q.T * g, 1, keepdims=True))


# ============================================================================ turbulence

def _pupil_ft2(f, D, eps):
    x = np.maximum(np.pi * D * f, 1e-12)
    a = 2 * j1(x) / x
    if eps > 0:
        xe = np.maximum(np.pi * D * eps * f, 1e-12)
        a = (a - eps ** 2 * 2 * j1(xe) / xe) / (1 - eps ** 2)
    return a ** 2


def _beta_norm(beta, L0, D, eps):
    """Constant making the piston-removed variance of (f^2 + L0^-2)^(-beta/2) equal to von Karman's."""
    if abs(beta - 11 / 3) < 1e-12:
        return 1.0
    f = np.geomspace(1e-5 / D, 1e4 / D, 200000)
    pr = (1 - _pupil_ft2(f, D, eps)) * 2 * np.pi * f
    v = lambda b: np.trapezoid((f ** 2 + L0 ** -2) ** (-b / 2) * pr, f)
    return v(11 / 3) / v(beta)


def wspec(r0, L0, beta=11 / 3, c=1.0):
    """W(f) [nm^2 m^2] on tensors (f [cycles/m])."""
    k = c * NM500 * r0 ** (-5 / 3)
    return lambda f: k * (f * f + L0 ** -2) ** (-beta / 2)


def unsampled_variance(atm, n):
    """Phase variance [nm^2] of the turbulence that a grid of n pixels across D cannot carry (outside |fx|, |fy| < n / 2D):
    to add to a fitting error measured on sampled screens. Checked on 1.0" LBT screens, 197 -> 394 px (2026-12-24)."""
    th = (np.arange(500) + 0.5) / 500 * np.pi / 4
    f = np.geomspace(1, 300, 2000)[:, None] * n / (2 * atm['D']) / np.cos(th)
    w = bk.n(wspec(atm['r0'], atm['L0'])(bk.t(f, bk.F64)))
    return float(2 * np.pi * np.trapezoid(w * f, f, axis=0).mean())


def groups(atm, eps=0.0, lam_nm=None, scint=False):
    """Layers -> projection groups. Layers share a group (one G(q)) when direction, L0 and beta
    coincide and there is no altitude-dependent filter (scintillation)."""
    out = {}
    for i, (c, h, v, th, b, L0) in enumerate(zip(atm['frac'], atm['h'], atm['v'], atm['theta'],
                                                 atm['beta'], atm['L0l'])):
        lamh = (lam_nm * 1e-9 * h) if (scint and h > 0) else 0.0
        key = (round(th % 360, 6), L0, b, lamh, i if lamh else -1)
        if key not in out:
            out[key] = dict(u=(np.cos(np.radians(th)), np.sin(np.radians(th))), lamh=lamh,
                            W=wspec(atm['r0'], L0, b, _beta_norm(b, L0, atm['D'], eps)), layers=[])
        out[key]['layers'].append((c, v))
    return list(out.values())


def scint_index(atm, lam_nm):
    """Weak-turbulence scintillation index 4 sigma_chi^2 (pupil-integrated over all f)."""
    f = np.geomspace(1e-4, 1e4, 400000)
    k = 2 * np.pi / lam_nm
    tot = 0.0
    for c, h, b, L0 in zip(atm['frac'], atm['h'], atm['beta'], atm['L0l']):
        W = c * NM500 * atm['r0'] ** (-5 / 3) * _beta_norm(b, L0, atm['D'], 0) * (f ** 2 + L0 ** -2) ** (-b / 2)
        tot += np.trapezoid(W * np.sin(np.pi * lam_nm * 1e-9 * h * f ** 2) ** 2 * 2 * np.pi * f, f)
    return 4 * k ** 2 * tot


# ============================================================================ engine

def noll_nm(j):
    n, j1 = 0, j - 1
    while j1 > n:
        n += 1
        j1 -= n
    return n, (-1) ** j * ((n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2))


def zernike_ft(js, D):
    """Analytic FT of Noll Zernike polynomials (1 rms over a disc of diameter D), same convention
    as MapFT: resp(fx, fy, lamh=0) -> (len(js), ...) complex tensor."""
    from scipy.special import jv
    nm = [noll_nm(j) for j in js]

    def resp(fx, fy, lamh=0.0):
        f = np.maximum(np.hypot(bk.n(fx), bk.n(fy)), 1e-12)
        t = np.arctan2(bk.n(fy), bk.n(fx))
        out = []
        for n, m in nm:
            a = abs(m)
            ang = 1.0 if m == 0 else np.sqrt(2) * (np.cos(a * t) if m > 0 else np.sin(a * t))
            out.append(np.sqrt(n + 1) * 2 * jv(n + 1, np.pi * D * f) / (np.pi * D * f) * (-1) ** a * 1j ** n * ang)
        return bk.t(np.stack(out).astype(np.complex64))
    return resp


class MapFT:
    """Fourier responses X~(f) = sum_pix map / N_pix exp(-2 i pi f.r) of pupil maps (r from the
    pupil centre), on a pad-times oversampled grid, bilinear interpolation; 0 outside |fx|,|fy| < fmax."""

    def __init__(self, maps, mask, dx, pad=8):
        n = mask.shape[0]
        Np = pad * n
        # bilinear interpolation of the FT = FT of the map times sinc^2(x/L) sinc^2(y/L) (L = Np dx,
        # x from the pupil centre), plus far ghosts: pre-dividing removes the bias (1.2 % at pad 8)
        c = (np.arange(n) - (n - 1) / 2) / Np
        apo = (np.sinc(c)[:, None] * np.sinc(c)[None, :]) ** 2
        maps = bk.t((np.asarray(maps, np.float64) / apo[mask] / mask.sum()).astype(np.float32))
        g = torch.zeros((maps.shape[0], Np, Np), dtype=bk.C64, device=bk.DEV)
        idx = bk.t(np.flatnonzero(mask))
        gv = g[:, :n, :n].reshape(maps.shape[0], -1)
        gv[:, idx] = maps.to(bk.C64)
        g[:, :n, :n] = gv.reshape(-1, n, n)
        f1 = (torch.arange(Np, device=bk.DEV) - Np // 2) / (Np * dx)
        sh = torch.exp(2j * np.pi * f1 * (n - 1) / 2 * dx).to(bk.C64)
        self.G = torch.fft.fftshift(torch.fft.fft2(g), dim=(1, 2)) * sh[None, :, None] * sh[None, None, :]
        del g
        self.Np, self.dx, self.fmax, self.C = Np, dx, 1 / (2 * dx), maps.shape[0]

    def __call__(self, fx, fy, sel=slice(None)):
        Np = self.Np
        ix, iy = fx * Np * self.dx + Np // 2, fy * Np * self.dx + Np // 2
        i0, j0 = ix.floor().long(), iy.floor().long()
        ok = (i0 >= 0) & (i0 < Np - 1) & (j0 >= 0) & (j0 < Np - 1) & (fx.abs() < self.fmax) & (fy.abs() < self.fmax)
        i0, j0 = torch.where(ok, i0, 0), torch.where(ok, j0, 0)
        tx, ty = (ix - i0).float() * ok, (iy - j0).float() * ok
        G = self.G[sel].reshape(-1, Np * Np)
        k = j0 * Np + i0
        g = lambda kk: G[:, kk.ravel()].reshape((G.shape[0],) + kk.shape)
        return ((1 - tx) * (1 - ty) * g(k) + tx * (1 - ty) * g(k + 1)
                + (1 - tx) * ty * g(k + Np) + tx * ty * g(k + Np + 1)) * ok


def nodes(qmax, D, L0, ppd=8):
    """Non-negative integration nodes: step 1/(8 L0) below 16/L0 (outer scale), 1/(ppd D) above."""
    L0 = min(L0, 1e3)
    qf = min(qmax, 16 / L0)
    a = np.arange(0, qf, 1 / (8 * L0))
    b = np.arange(a[-1] + 1 / (ppd * D), qmax + 1 / (ppd * D), 1 / (ppd * D))
    return np.concatenate([a, b])


def trapz_w(x):
    w = np.zeros_like(x)
    d = np.diff(x)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def _interp_mat(q, nu, layers):
    """(Nnu, Nq) matrix: S(nu) = sum_l c_l / v_l G(nu / v_l), linear interpolation in q."""
    A = torch.zeros((len(nu), len(q)), dtype=bk.F32, device=bk.DEV)
    qt, nut = bk.t(q, bk.F64), bk.t(nu, bk.F64)
    for c, v in layers:
        x = nut / v
        i = torch.searchsorted(qt, x, right=True).clamp(1, len(q) - 1) - 1
        t = ((x - qt[i]) / (qt[i + 1] - qt[i])).clamp(0, 1)
        ok = (x <= qt[-1]).double()
        r = torch.arange(len(nu), device=bk.DEV)
        A.index_put_((r, i), ((1 - t) * ok * c / v).float(), accumulate=True)
        A.index_put_((r, i + 1), (t * ok * c / v).float(), accumulate=True)
    return A


def line_spectra(resp, grps, q, p, nu, out='block', nch=1, mem=4e8):
    """Engine. resp(fx, fy, lamh) -> (C, ...) complex responses at spatial frequencies (tensors).
    grps: from groups(); q >= 0 nodes of G(q); p nodes across the wind (trapezoid weights).
    out='block': CPSD matrices of nch channel groups (C = nch Kc): dict (a, b) -> (Nnu, Kc, Kc), a <= b
    (S_ba = S_ab^H); nch = 1 gives {(0, 0): full matrix}. out='diag': channels ordered (nch, Mc) -> per-mode blocks
    (nch, nch, Mc, Nnu), pairs a <= b filled (S_ba = conj S_ab). mem: bytes per chunk of responses."""
    qt, pt = bk.t(q, bk.F32), bk.t(p, bk.F32)
    wp = bk.t(trapz_w(p), bk.F32)
    S = None
    for g in grps:
        ux, uy = g['u']
        A = _interp_mat(q, nu, g['layers'])
        Gq, i0, qc = None, 0, 1
        while i0 < len(q):
            i1 = min(len(q), i0 + qc)
            qq = qt[i0:i1, None]
            fx, fy = qq * ux - pt[None] * uy, qq * uy + pt[None] * ux
            W = g['W'](torch.sqrt(fx * fx + fy * fy)) * wp[None]
            X = resp(fx, fy, g['lamh'])                                     # (C, qc, np)
            C = X.shape[0]
            if out == 'block':                 # nch channel groups: only the blocks a <= b
                Kc = C // nch
                Xr = X.reshape(nch, Kc, i1 - i0, -1)
                if S is None:
                    S = {(a, b): torch.zeros((len(nu), Kc, Kc), dtype=bk.C64, device=bk.DEV)
                         for a in range(nch) for b in range(a, nch)}
                Aq = A[:, i0:i1].to(bk.C64)
                for (a, b), Sab in S.items():
                    Gb = (Xr[a] * W).permute(1, 0, 2) @ Xr[b].permute(1, 2, 0).conj()   # (qc, Kc, Kc)
                    Sab.view(len(nu), -1).addmm_(Aq, Gb.reshape(i1 - i0, -1))       # in place: no (Nnu, Kc^2) temporary
            else:
                Xr = X.reshape(nch, C // nch, i1 - i0, -1)
                if Gq is None:
                    Gq = torch.zeros((nch, nch, C // nch, len(q)), dtype=bk.C64, device=bk.DEV)
                for a in range(nch):
                    for b in range(a, nch):
                        Gq[a, b, :, i0:i1] = ((Xr[a] * Xr[b].conj()) * W).sum(-1)
            i0, qc = i1, max(1, int(mem / (8 * C * len(p))))
        if out != 'block':
            blk = torch.einsum('nq,abmq->abmn', A.to(bk.C64), Gq)
            S = blk if S is None else S.add_(blk)
    return S


# ============================================================================ modal spectra

PAIRS = {'pp': (0, 0), 'aa': (1, 1), 'pa': (0, 1), 'ee': (2, 2), 'pe': (0, 2), 'ae': (1, 2)}


class ModalSpectra:
    """Continuous two-sided spectra on nu >= 0 (S(-nu) = conj S(nu)), nm^2/Hz, at r0 = params atm r0.
    S: per mode (all M modes): 'pp' phi-phi, 'aa' aliasing, 'pa' = S_phi,a (E[phi(t+tau) a(t)]);
       with scintillation also 'ee' (chi-induced measurement error), 'pe', 'ae'.
    B: K x K block (nub grid): 'pp', 'aa', 'pa' (with scintillation 'aa'/'pa' hold a + e).
    params: generating parameters (regenerate(**changes) recomputes with some of them changed)."""

    def __init__(self, nu, S, nub=None, B=None, params=None, info=None):
        self.nu, self.S, self.nub, self.B = nu, S, nub, (B or {})
        self.params, self.info = params or {}, info or {}

    M = property(lambda s: s.S['pp'].shape[0])
    K = property(lambda s: s.B['pp'].shape[1] if s.B else 0)
    r0 = property(lambda s: s.params['atm']['r0'])
    dnu = property(lambda s: s.nu[1] - s.nu[0])

    def var(self, name='pp', block=False):
        """Continuous variance int S dnu (both signs) per mode."""
        S, nu = (np.einsum('nii->in', self.B[name]).real, self.nub) if block else (self.S[name].real, self.nu)
        d = nu[1] - nu[0]
        return 2 * S.sum(-1) * d - S[..., 0] * d

    def save(self, path):
        hdr = fits.Header()
        hdr['PARAMS'] = json.dumps(_jsonable(self.params))
        hdr['INFO'] = json.dumps(_jsonable(self.info))
        hdr['R0'], hdr['M'], hdr['K'] = self.r0, self.M, self.K
        hl = [fits.PrimaryHDU(header=hdr), fits.ImageHDU(self.nu, name='NU')]
        for d, pre in ((self.S, ''), (self.B, 'B')):
            for k, v in d.items():
                if np.iscomplexobj(v):
                    hl += [fits.ImageHDU(v.real, name=pre + k + '_RE'), fits.ImageHDU(v.imag, name=pre + k + '_IM')]
                else:
                    hl.append(fits.ImageHDU(v, name=pre + k))
        if self.nub is not None:
            hl.append(fits.ImageHDU(self.nub, name='NUB'))
        fits.HDUList(hl).writeto(path, overwrite=True)

    @classmethod
    def load(cls, path):
        with fits.open(path, memmap=False) as h:
            hdr = h[0].header
            S, B, nub = {}, {}, None
            for x in h[1:]:
                nm = x.name.lower()
                if nm in ('nu', 'nub'):
                    continue
                d, nm = (B, nm[1:]) if nm.startswith('b') else (S, nm)
                if nm.endswith('_re'):
                    d[nm[:-3]] = x.data + 1j * h[x.name[:-3] + '_IM'].data
                elif not nm.endswith('_im'):
                    d[nm] = x.data
            nub = h['NUB'].data if 'NUB' in h else None
            return cls(h['NU'].data, S, nub, B, json.loads(hdr['PARAMS']), json.loads(hdr['INFO']))

    def regenerate(self, **changes):
        """New ModalSpectra with some generating parameters changed: atmosphere keys (r0, L0, beta,
        L0l, v, theta, h, frac), pyramid keys (mod_amp, pup_diam, pup_dist, wavelengthInNm) or
        compute() arguments (n_modes, n_block, scint, pad, ...)."""
        p = json.loads(json.dumps(_jsonable(self.params)))
        if 'basis_arrays' in self.info:
            p['basis'] = self.info['basis_arrays']
        for k, v in changes.items():
            if k in p['atm'] or k in ('beta', 'L0l'):
                p['atm'][k] = v
            elif k in ('mod_amp', 'pup_diam', 'pup_dist', 'wavelengthInNm'):
                p['pyramid']['overrides'][k] = v
            else:
                p[k] = v
        p['atm'] = atmosphere(p['atm'])
        return compute(**p)


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if not isinstance(v, (np.ndarray, torch.Tensor)) or v.size < 1000}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def wfs_maps(py, modes, mask, M, lam_nm, scint=False):
    """Measurement maps of the pyramid + reconstructor pinv(IM of the first M modes):
    returns (aliasing maps A = meas - mode, chi-error maps or None, reconstructor), maps per nm."""
    k = 2 * np.pi / lam_nm
    npx = mask.sum()
    img = torch.zeros((M, py.n, py.n), dtype=bk.F64, device=bk.DEV)
    img.view(M, -1)[:, bk.t(np.flatnonzero(mask))] = bk.t(modes[:M] * k, bk.F64)
    IM = py.signal_lin(img).T                                          # (signals, M) per nm
    Rec = torch.linalg.pinv(IM)                                        # (M, signals)
    idx = bk.t(np.flatnonzero(mask))
    meas = (k * npx) * py.signal_lin_T(Rec).reshape(M, -1)[:, idx]
    err = np.abs(bk.n(meas) @ modes[:M].T / npx - np.eye(M)).max()
    assert err < 1e-3, f'reconstructor does not invert its own modes ({err:.1e})'
    A = bk.n(meas) - projection(modes[:M])
    E = bk.n((k * npx) * py.amp_T(Rec).reshape(M, -1)[:, idx]) if scint else None
    return A, E, Rec


FFT_BYTES = 2.5e9        # Fourier maps of one group of modes on the GPU (peak about 4x); any value gives the same spectra


def compute(atm=None, pyramid=None, basis=None, n_modes=375, n_block=100, scint=False,
            pad=8, pad_block=6, dnu_block=0.2, verbose=True):
    """Nominal modal spectra. atm: atmosphere() dict or yml path; pyramid: dict(yml,
    overrides, pupdata[, binning]) for Pyramid.from_specula; basis: see load_basis; n_modes M; n_block K (0 =
    none); scint: weak scintillation (Rytov) at the WFS wavelength; pad / pad_block: FT oversampling
    for per-mode / block; dnu_block: block frequency step [Hz] (convergence test in README: the MIMO
    bound is within ~2 % for <= 0.4 Hz, 7 % off at 3.4 Hz; memory 24 K^2 nu_max / dnu_block bytes)."""
    t0 = time.time()
    assert atm is not None and pyramid is not None and basis is not None, 'atm, pyramid and basis are required'
    atm = atmosphere(atm)
    K = min(n_modes, n_block)
    params = dict(atm=atm, pyramid=pyramid, basis=basis if not isinstance(basis, (tuple, list)) else 'arrays',
                  n_modes=n_modes, n_block=K, scint=scint, pad=pad, pad_block=pad_block, dnu_block=dnu_block)
    modes, mask = load_basis(basis)
    py = Pyramid.from_specula(pyramid['yml'], pyramid.get('overrides'), pupdata=pyramid.get('pupdata'),
                              binning=pyramid.get('binning'),
                              pupil=resample(modes[:1], mask, int(yaml.safe_load(open(pyramid['yml']))['main']['pixel_pupil']))[1])
    modes, mask = resample(modes, mask, py.n)
    modes = remove_piston(modes)
    lam = py.lam_nm
    A, E, Rec = wfs_maps(py, modes, mask, n_modes, lam, scint)
    modes = projection(modes[:n_modes])                                 # from here: maps of the modal coefficients
    t_maps = time.time() - t0
    if scint:
        si = scint_index(atm, lam)
        if si > 0.3:
            warnings.warn(f'scintillation index {si:.2f} > 0.3: weak-perturbation (Rytov) model doubtful')
    D, n = atm['D'], py.n
    dx = D / n
    qmax = np.sqrt(2) / (2 * dx)
    L0m, vmin, vmax = min(atm['L0l']), min(atm['v']), max(atm['v'])
    q = nodes(qmax, D, L0m)
    p = np.concatenate([-q[:0:-1], q])
    dnu = vmin / (4 * min(L0m, 1e3))
    nu = np.arange(0, qmax * vmax + 2 * dnu, dnu)
    eps = np.sqrt(max(0.0, 1 - mask.sum() * dx * dx / (np.pi * D * D / 4)))
    grps = groups(atm, eps, lam, scint)
    nch = 3 if scint else 2

    def make_resp(ft, combine):
        def resp(fx, fy, lamh):
            X = ft(fx, fy)
            if not lamh:
                return X if not combine else X[:2 * X.shape[0] // nch]
            x = np.pi * lamh * (fx * fx + fy * fy)
            c, s = torch.cos(x), torch.sin(x)
            Xr = X.reshape(nch, -1, *fx.shape)
            if combine:                                 # block: phi, a + e
                return torch.cat([Xr[0] * c, Xr[1] * c + Xr[2] * s])
            return torch.cat([Xr[0] * c, Xr[1] * c, Xr[2] * s])
        return resp

    S = {k: [] for k in list(PAIRS)[:3 if not scint else 6]}
    mc = max(1, int(FFT_BYTES / (8 * (pad * n) ** 2 * nch)))
    for m0 in range(0, n_modes, mc):
        m1 = min(n_modes, m0 + mc)
        ch = [modes[m0:m1], A[m0:m1]] + ([E[m0:m1]] if scint else [])
        ft = MapFT(np.concatenate(ch), mask, dx, pad)
        Sd = line_spectra(make_resp(ft, False), grps, q, p, nu, out='diag', nch=nch)
        for k in S:
            a, b = PAIRS[k]
            v = bk.n(Sd[a, b])
            S[k].append(v.real.astype(np.float32) if a == b else v.astype(np.complex64))
        del ft, Sd
    S = {k: np.concatenate(v) for k, v in S.items()}
    t_pm = time.time() - t0 - t_maps
    B, nub = {}, None
    if K:
        db = max(dnu, dnu_block)
        nub = np.arange(0, qmax * vmax + 2 * db, db)
        ch = [modes[:K], A[:K]] + ([E[:K]] if scint else [])
        ft = MapFT(np.concatenate(ch), mask, dx, pad_block)
        Sb = line_spectra(make_resp(ft, True), grps, q, p, nub, out='block', nch=2)
        del ft
        B = {nm: bk.n(Sb.pop(ab)) for nm, ab in (('pp', (0, 0)), ('aa', (1, 1)), ('pa', (0, 1)))}
        del Sb
    info = dict(t_maps=t_maps, t_permode=t_pm, t_block=time.time() - t0 - t_maps - t_pm,
                peak_gb=bk.peak_mem_gb(), n_groups=len(grps), nq=len(q), np=len(p), device=str(bk.DEV),
                pyramid=py.geometry, n_valid=py.nv)
    if isinstance(basis, (tuple, list)):
        info['basis_arrays'] = basis
    if verbose:
        print(f"ModalSpectra M={n_modes} K={K}: maps {t_maps:.1f}s, per-mode {t_pm:.1f}s, block "
              f"{info['t_block']:.1f}s, {len(grps)} projection groups, peak GPU {info['peak_gb']:.1f} GB")
    out = ModalSpectra(nu, S, nub, B, params, info)
    out.rec = bk.n(Rec)
    return out
