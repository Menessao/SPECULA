"""
Temporal spectrum of the pyramid aliasing INCLUDING its nonlinear part (E2E reference of aliasing_spectra.ipynb).

Frozen-flow screens (SPECULA's own, 10 layers) minus a perfect correction of the N modes go through the full
nonlinear pyramid model (pyramid.py, SPECULA geometry), without noise and lag: y(t) = R s(phi_res(t)). The linear
aliasing a(t) = <A phi_res(t)> is computed on the same phases. Welch spectra of y, a and their cross spectrum give,
per mode: y = beta a + e, with e the part uncorrelated with a.

usage: python alias_nonlinear.py [rMod ...] [--nsub 40] [--modes 375] [--seeings 1.0 1.5 2.0 2.5]
(existing files are kept: delete them to recompute)
output: results/ekarus/ao_spectra/alias_nl_pyr{rMod}_{n}x{n}_{N}modes_s{seeing}.npz, two-sided PSDs [nm^2/Hz], nu >= 0
"""
import argparse
import os
import time
import numpy as np
import torch
from astropy.io import fits
from scipy.ndimage import spline_filter
import ekarus_setup as EK                    # first: puts config/saeb_core on the path, ekarus defaults
import _backend as bk
import ao_spectra as A
from pyramid import Pyramid

OUT = '/raid1/mmenessini/results/ekarus/ao_spectra'
SEEINGS = (1.0, 1.5, 2.0, 2.5)
FS, T, NSEG = 2000.0, 32.0, 4096             # sampling [Hz], duration [s], Welch segment (2 s: 0.49 Hz resolution)
D, SEEDS = 1.82, (42, 43, 1)


def fname(rmod, seeing, n_sub=40, N=375):
    return os.path.join(OUT, f'alias_nl_pyr{rmod:.1f}_{n_sub}x{n_sub}_{N}modes_s{seeing:.1f}.npz')


def r0_specula(s):
    return 0.9759 * 0.5 / (s * 4.848)


def make_pyramid(rmod, mask, n_sub=40):
    return Pyramid.from_specula(EK.YML, dict(pup_diam=float(n_sub), pup_dist=float(max(14, 1.5 * n_sub)), mod_amp=float(rmod)),
                                pupil=mask, pupdata=os.path.join(EK.ROOT, 'pupils', f'pyr_pupdata_{n_sub}x{n_sub}.fits'))


class NonlinearWFS:
    """y = R s(phi), full diffractive pyramid in single precision. phi (B, n_valid) [nm] -> (B, N) [nm]."""

    def __init__(self, rmod, modes, mask, n_sub=40, N=375):
        self.py = py = make_pyramid(rmod, mask, n_sub)
        Am, _, _ = A.wfs_maps(py, modes, mask, N, py.lam_nm)
        self.A = bk.t(Am.astype(np.float32)) / int(mask.sum())
        R = fits.getdata(os.path.join(EK.ROOT, 'rec', f'pyr{rmod:.1f}_{n_sub}x{n_sub}_{N}modes.fits'), 1)
        self.R = bk.t(R.astype(np.float32))
        self.idx = bk.t(np.flatnonzero(mask))
        self.E, self.m = py.E.to(bk.C64), py.mask.to(bk.C64)

    def signals(self, phi, fft_batch=96):
        py, out = self.py, []
        x = torch.zeros((len(phi), py.n * py.n), device=bk.DEV)
        x[:, self.idx] = phi * (2 * np.pi / py.lam_nm)
        c = torch.polar(torch.ones_like(x), x).reshape(-1, 1, py.n, py.n)
        nb = max(1, fft_batch // len(self.E))
        for i in range(0, len(phi), nb):
            F = c[i:i + nb] * self.E
            g = torch.zeros(F.shape[:2] + (py.N, py.N), dtype=bk.C64, device=bk.DEV)
            g[..., py.o0:py.o0 + py.n, py.o0:py.o0 + py.n] = F
            I = (torch.fft.ifft2(self.m * torch.fft.fft2(g)).abs() ** 2).mean(1)
            b = py._bin(I)
            out.append(b / (b.sum(-1, keepdim=True) / (4 * py.nv)))
        return torch.cat(out)

    def __call__(self, phi):
        return self.signals(phi) @ self.R.T


class FrozenFlow:
    """Pupil phase [nm, r0 = 1 px] of the 10 layers at any time: cubic-spline shifts of periodic SPECULA screens."""

    def __init__(self, atm, mask, seed=0):
        self.n, self.idx, self.atm = mask.shape[0], bk.t(np.flatnonzero(mask)), atm
        self.dx = D / self.n
        sc = [fits.getdata(os.path.join(EK.ROOT, 'phasescreens', f'ps_seed{s}_dim8192_pixpit0.011_L025.0000_single.fits'))
              for s in SEEDS]
        self.sc = [bk.t(spline_filter(s.astype(np.float32) * 500 / (2 * np.pi), order=3, mode='grid-wrap', output=np.float32))
                   for s in sc]
        self.start = np.random.default_rng(seed).uniform(0, 8192, (len(atm['v']), 2))

    @staticmethod
    def _w(f):
        return torch.stack([(1 - f) ** 3, 3 * f ** 3 - 6 * f ** 2 + 4, -3 * f ** 3 + 3 * f ** 2 + 3 * f + 1, f ** 3], -1) / 6

    def __call__(self, t):
        out, a = 0, self.atm
        for l, (c, v, th) in enumerate(zip(a['frac'], a['v'], np.radians(a['theta']))):
            y = self.start[l, 0] - v * np.sin(th) * t / self.dx
            x = self.start[l, 1] - v * np.cos(th) * t / self.dx
            iy, ix = np.floor(y), np.floor(x)
            wy, wx = (self._w(bk.t((u - iu).astype(np.float32))) for u, iu in ((y, iy), (x, ix)))
            k = torch.arange(-1, self.n + 2, device=bk.DEV)
            r, q = ((bk.t(i.astype(np.int64))[:, None] + k) % 8192 for i in (iy, ix))
            P = self.sc[l % len(self.sc)][r[:, :, None], q[:, None, :]]                  # (B, n+3, n+3)
            P = sum(wy[:, m, None, None] * P[:, m:m + self.n] for m in range(4))
            P = sum(wx[:, m, None, None] * P[:, :, m:m + self.n] for m in range(4))
            out = out + np.sqrt(c) * P.reshape(len(t), -1)[:, self.idx]
        return out


def spectra(y, a):
    """Welch (Hann, 50 % overlap) two-sided PSDs of y, a and the cross spectrum <Y A*>. y, a (time, modes)."""
    w = torch.hann_window(NSEG, periodic=True, device=bk.DEV)
    S, k = [0, 0, 0], 0
    for i in range(0, len(y) - NSEG + 1, NSEG // 2):
        Y, X = (torch.fft.rfft((u[i:i + NSEG] - u.mean(0)) * w[:, None], dim=0) for u in (y, a))
        S = [S[0] + Y.abs() ** 2, S[1] + X.abs() ** 2, S[2] + Y * X.conj()]; k += 1
    return [bk.n(s).T / (k * FS * float((w ** 2).sum())) for s in S]


def main(rmods, n_sub=40, N=375, seeings=SEEINGS):
    modes, mask = EK.load_basis()
    Npix = int(mask.sum())
    M = bk.t(modes[:N].astype(np.float32))
    flow = FrozenFlow(A.atmosphere(EK.YML), mask)
    t = np.arange(int(T * FS)) / FS
    for rm in rmods:
        if all(os.path.exists(fname(rm, s, n_sub, N)) for s in seeings):
            continue
        t0, wfs = time.time(), NonlinearWFS(rm, modes, mask, n_sub, N)
        Y, X = {s: [] for s in seeings}, []
        for i in range(0, len(t), 64):
            phi = flow(t[i:i + 64])
            phi = phi - phi.mean(1, keepdim=True)
            X.append(phi @ wfs.A.T)
            res = phi - (phi @ M.T / Npix) @ M
            for s in seeings:
                Y[s].append(wfs(res * (flow.dx / r0_specula(s)) ** (5 / 6)))
        X = torch.cat(X)
        for s in seeings:
            y, a = torch.cat(Y[s]).double(), X.double() * (flow.dx / r0_specula(s)) ** (5 / 6)
            y, a = y - y.mean(0), a - a.mean(0)
            beta = (y * a).sum(0) / (a * a).sum(0)
            Syy, Saa, Sya = spectra(y, a)
            See, _, _ = spectra(y - beta * a, a)
            np.savez(fname(rm, s, n_sub, N), nu=np.arange(NSEG // 2 + 1) * FS / NSEG, Syy=Syy.astype(np.float32), Saa=Saa.astype(np.float32),
                     Sya=Sya.astype(np.complex64), See=See.astype(np.float32), beta=bk.n(beta),
                     rms_y=bk.n(y.std(0)), rms_a=bk.n(a.std(0)), rms_e=bk.n((y - beta * a).std(0)))
        print(f'rMod {rm}, {n_sub}x{n_sub}, {N} modes: {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('rmods', nargs='*', type=int)
    p.add_argument('--nsub', type=int, default=40)
    p.add_argument('--modes', type=int, default=375)
    p.add_argument('--seeings', nargs='+', type=float, default=SEEINGS)
    a = p.parse_args()
    main(a.rmods or range(6), a.nsub, a.modes, a.seeings)
