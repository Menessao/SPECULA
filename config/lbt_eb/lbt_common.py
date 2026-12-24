"""Helpers of eb_lbt.py: the subset of config/ekarus/saeb_figures.py that eb_ekarus.py uses (style, calibrated
products, correction profiles, KL fitting variance), for the LBT sides. Imported as S, as saeb_figures in eb_ekarus."""
from functools import lru_cache
import numpy as np
import torch
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import lbt_setup as L                        # first: puts config/saeb_core on the path
import _backend as bk
import ao_spectra as A
from specula.mmlib.save_correction_vector import correction_profile, level_ncorr

SEE = 1.0                                    # reference seeing of the spectra and of the fitting [arcsec]
OBS = 0.11                                   # LBT central obstruction (flux unit only)
SUB = np.pi / 4 * 40 ** 2 * (1 - OBS ** 2)   # 40x40 subapertures: fluxes quoted in phot/ms/subap
# MATLAB default colour order (as saeb_figures)
MB, MO, MY, MP, MG, MC, MR = '#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F'
GREY = '#6B7280'
CTRL = dict(leaky=MP, iir2=MO, iir3=MY, iir6=MR, wiener=MB)
NAME = dict(leaky='leaky', iir2='IIR2', iir3='IIR3', iir6='IIR6', wiener='Wiener')
plt.rcParams.update({
    'font.family': 'Nimbus Sans', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Nimbus Sans',
    'mathtext.it': 'Nimbus Sans:italic', 'mathtext.bf': 'Nimbus Sans:bold', 'font.size': 11, 'axes.titlesize': 11,
    'legend.fontsize': 9.5, 'legend.frameon': False, 'lines.linewidth': 1.2, 'axes.linewidth': 0.7, 'axes.edgecolor': GREY,
    'xtick.color': '#444444', 'ytick.color': '#444444', 'grid.color': '#E3E6EA', 'grid.linewidth': 0.6, 'axes.grid': True,
    'axes.axisbelow': True, 'savefig.dpi': 300, 'figure.constrained_layout.use': True})
PPI = 470


def fig_mm(w, h, *a, ppi=PPI, **k):
    """figure that is shown w x h mm on a slide: same font size on every figure (as saeb_figures)."""
    return plt.subplots(*a, figsize=(w / 25.4 * ppi / 300, h / 25.4 * ppi / 300), **k)


def cal(side, *p):
    return fits.getdata('/'.join((L.ROOT[side],) + p)).astype(float)


@lru_cache(None)
def npix(side, n):
    """valid pixels (4 x subapertures) of a sampling."""
    return int((fits.getdata(f'{L.ROOT[side]}/pupils/pyr_pupdata_{n}x{n}.fits', 1) >= 0).sum())


def corr_profile(c, N, Nm):
    """correction of the N controlled modes at level c: the vector simulated by main_error_budget_lbt.py (Nm KL modes)"""
    return correction_profile(c[0], c[1], Nm, level_ncorr(c, N))[:N]


def screens(atm, mask, n_pairs, seed=1):
    """Pairs of independent von Karman screens on the pupil [nm], piston removed (screen side: 8 pupils)."""
    n, dx, idx = mask.shape[0], atm['D'] / mask.shape[0], bk.t(np.flatnonzero(mask))
    Ng = 8 * n
    fr = np.fft.fftfreq(Ng, dx)
    amp = torch.sqrt(A.wspec(atm['r0'], atm['L0'])(bk.t(np.hypot(*np.meshgrid(fr, fr)), bk.F32))) / (Ng * dx)
    g = torch.Generator(bk.DEV).manual_seed(seed)
    for _ in range(n_pairs):
        z = torch.fft.fft2(amp * torch.complex(*torch.randn((2, Ng, Ng), generator=g, device=bk.DEV)))
        ph = torch.stack([z.real, z.imag])[:, :n, :n].reshape(2, -1)[:, idx]
        yield ph - ph.mean(1, keepdim=True)


def fitting_variance(side, n_pairs=1000):
    """Variance [nm^2] left after removing the first 1..N_KL modes of the side, at SEE (Monte Carlo)."""
    modes, mask = L.load_basis(side)
    M, v = bk.t(modes.astype(np.float32)), 0
    for ph in screens(A.atmosphere(L.YML[side], SEE), mask, n_pairs):
        c = (ph @ M.T / M.shape[1]).double()
        v = v + ((ph.double() ** 2).mean(1, keepdim=True) - torch.cumsum(c ** 2, 1)).mean(0)
    return bk.n(v) / n_pairs
