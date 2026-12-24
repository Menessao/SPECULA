"""Test 2: sign of the cross spectrum, E[x(t+tau) y(t)] = int S_xy exp(+2 i pi nu tau) dnu, proven
with a time-domain frozen-flow simulation (one layer moving along +x by one pixel per step)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import _backend as bk
import ao_spectra as A
import ekarus_setup as EK                    # ekarus reference products


def test_cross_spectrum_sign():
    modes, mask = EK.load_basis()
    dx, L0, n = 1.82 / 160, 3.0, 160
    atm = A.atmosphere(dict(r0=0.1, L0=L0, D=1.82, frac=[1.0], h=[0.0], v=[dx], theta=[0.0]))
    sel = [0, 2]                                     # pair with a large delayed (odd) correlation
    ft = A.MapFT(modes[sel], mask, dx, 8)
    q = A.nodes(np.sqrt(2) / (2 * dx), 1.82, L0); p = np.concatenate([-q[:0:-1], q])
    Nx = 8192
    nu = np.arange(0, 0.75, 1 / Nx)
    S = A.line_spectra(lambda fx, fy, lh: ft(fx, fy), A.groups(atm), q, p, nu)[0, 0]    # (Nnu, 2, 2)
    tau = np.arange(-300, 301)
    e = np.exp(2j * np.pi * nu[None, :] * tau[:, None]) / Nx
    R = 2 * np.real(np.einsum('tn,nij->tij', e, bk.n(S))) - np.real(bk.n(S)[0])[None] / Nx
    # simulation: periodic screens (Ny x Nx px) with the same W, pupil window, shift 1 px / step
    g = torch.Generator(device=bk.DEV).manual_seed(0)
    Ny = 1024
    fy_ = torch.fft.fftfreq(Ny, dx, device=bk.DEV)[:, None]; fx_ = torch.fft.fftfreq(Nx, dx, device=bk.DEV)[None]
    amp = torch.sqrt(A.wspec(atm['r0'], L0)(torch.sqrt(fx_ ** 2 + fy_ ** 2)) / (Ny * Nx * dx * dx)) * Ny * Nx
    Rs = 0
    K = np.zeros((2, n, n)); K[:, mask] = modes[sel] / mask.sum()
    Kf = torch.fft.fft(bk.t(K)[:, :, :].double(), n=Nx, dim=2)                  # (2, n, Nx)
    for _ in range(4):
        z = torch.randn((Ny, Nx), generator=g, device=bk.DEV, dtype=torch.float64) * (1 + 0j)
        z = z + 1j * torch.randn((Ny, Nx), generator=g, device=bk.DEV, dtype=torch.float64)
        scr = torch.fft.ifft2(z * amp)                   # real and imag parts: independent, full power
        for ph in (scr.real[:n], scr.imag[:n]):
            # x_j(t) = sum K_j[i, c] phi0[i, c - t]  (pattern moving toward +x)
            c = torch.fft.ifft((Kf.conj() * torch.fft.fft(ph, dim=1)[None]).sum(1), dim=1).real   # corr
            x = c[:, (-torch.arange(Nx, device=bk.DEV)) % Nx]                     # x_j(t) for t = 0..Nx-1
            X = torch.fft.fft(x, dim=1)
            Rs = Rs + bk.n(torch.fft.ifft(X[:, None] * X[None].conj(), dim=2).real) / Nx / 8  # E[x_i(t+tau) x_j(t)]
    Rsim = np.stack([Rs[:, :, t % Nx] for t in tau])
    odd_m, odd_s = R[:, 0, 1] - R[::-1, 0, 1], Rsim[:, 0, 1] - Rsim[::-1, 0, 1]
    c = odd_m @ odd_s / np.linalg.norm(odd_m) / np.linalg.norm(odd_s)
    print('odd-part correlation model vs simulation', c, ' max |odd|/sqrt(var):',
          np.abs(odd_m).max() / np.sqrt(R[300, 0, 0] * R[300, 1, 1]))
    assert c > 0.9                                   # the conjugate convention would give c ~ -1
    print('variance sim / model', Rsim[300, 0, 0] / R[300, 0, 0], Rsim[300, 1, 1] / R[300, 1, 1])
    assert abs(Rsim[300, 0, 0] / R[300, 0, 0] - 1) < 0.2


if __name__ == '__main__':
    test_cross_spectrum_sign()
