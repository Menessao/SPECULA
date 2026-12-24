"""Does the calibrated aliasing (controlled modes perfectly removed) hold in partial correction once divided by the OG?
Nonlinear pyramid model (saeb_core/pyramid.py) on random von Karman screens: phase = uncontrolled turbulence + in-band
residual of each level of levels.py. Aliasing of a level: a_L = R s(phase) - G_L x (x in-band residual, G_L = R IM_PC of the
SPECULA pcim file, full matrix). OG: random-sign probe of all the modes (+-0.5 nm), compared with the SPECULA files.
usage: python check_alias_og.py SIDE NSUB SEEING RMOD [NSCREENS]   (AO_DEVICE=cuda:N)"""
import sys, time
import numpy as np
import torch
from astropy.io import fits
import eb_lbt as E
import lbt_setup as L
import lbt_common as S
import _backend as bk
import ao_spectra as A
import levels as LV
from pyramid import Pyramid

side, n, s, rm = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
ns = int(sys.argv[5]) if len(sys.argv) > 5 else 300
N = L.NMODES[n][0]
E.ROOTS = '/raid1/mmenessini/results/lbt/eb_lbt_paper'
E.configure(side=side, nsub=n, nmodes=N, check=False)
modes, mask = L.load_basis(side)
modes = A.remove_piston(modes)[:N]
M = bk.t(modes, bk.F64); idx = bk.t(np.flatnonzero(mask))
p = L.pyramid(side, n, rm)
py = Pyramid.from_specula(p['yml'], overrides=p['overrides'], pupil=mask, pupdata=p['pupdata'], binning=p['binning'])
k = 2 * np.pi / py.lam_nm
R = bk.t(fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_{n}x{n}_{N}modes.fits', 1).astype(float), bk.F64)
lev = list(LV.GRID_LEVELS[n])
C = [torch.ones(N, dtype=bk.F64, device=bk.DEV)] + [bk.t(LV.correction(c, side, N)[:N].copy(), bk.F64) for c in lev]
G = [None] + [R @ bk.t(fits.getdata(E.pcim_file(rm, s, c)).astype(float)[:, :N], bk.F64) for c in lev]
eps, gen = 0.5, torch.Generator(bk.DEV).manual_seed(5)


def meas(ph):                                                     # (B, npix) nm -> modes [nm]
    x = torch.zeros((ph.shape[0], py.n * py.n), dtype=bk.F64, device=bk.DEV)
    x[:, idx] = ph * k
    return torch.cat([py.signal(v.reshape(py.n, py.n))[None] for v in x]) @ R.T


t0, m, og, X = time.time(), [[] for _ in C], [0] * len(C), []
for ph in S.screens(A.atmosphere(L.YML[side], s), mask, ns // 2, seed=11):
    ph = ph.double()
    a = ph @ M.T / M.shape[1]
    out = ph - a @ M
    X.append(a)
    z = torch.randint(0, 2, a.shape, generator=gen, device=bk.DEV).double() * 2 - 1
    for q, c in enumerate(C):
        f = out + (a * (1 - c)) @ M
        d = eps * z @ M
        m[q].append(meas(f))
        og[q] = og[q] + (z * (meas(f + d) - meas(f - d))).sum(0) / (2 * eps)
m, X = [torch.cat(v) for v in m], torch.cat(X)
nn = X.shape[0]
og = [o / nn for o in og]
v0 = m[0].var(0)
cal = bk.t(E.alias_var(rm, s), bk.F64)
nm = lambda v: float(v.sum().sqrt())
print(f'== {side} {n}x{n} {N} modes, {s}", rMod {rm:.0f}, {nn} screens, {time.time() - t0:.0f} s')
print(f'measured aliasing, no in-band residual: model {nm(v0):.1f} nm, SPECULA calibration {nm(cal):.1f}; true (/ OG_perfect^2): {nm(v0 / og[0] ** 2):.1f} nm; '
      f'median OG_perfect {float(og[0].median()):.3f}')
for q, c in enumerate(lev, 1):
    x = X * (1 - C[q])
    a = m[q] - x @ G[q].T
    file = bk.t(E.og_calibrated(rm, s, c), bk.F64)
    v = a.var(0)
    a0 = m[0] - m[0].mean(0); ac = a - a.mean(0)
    beta = (ac * a0).mean(0) / (a0 ** 2).mean(0)
    coh = (beta ** 2) * v0
    print(f'{c:9s} in-band {nm(x.var(0)):5.0f} nm | OG model {float(og[q].median()):.3f} file {float(file.median()):.3f} | measured aliasing {nm(v):5.1f} | '
          f'TRUE input: seen in the loop {nm(v / og[q] ** 2):5.1f}  proposal {nm(v0 / og[0] ** 2):5.1f}  current {nm(v0 / og[q] ** 2):5.1f} | '
          f'part following the no-residual aliasing {nm(coh / og[q] ** 2):5.1f}, new part {nm((v - coh).clamp(min=0) / og[q] ** 2):5.1f} | '
          f'median beta / (OG/OG_perfect) {float((beta / (og[q] / og[0])).median()):.2f}', flush=True)
