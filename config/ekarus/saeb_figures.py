"""
Figures of the SAEB seminar deck (results/ekarus/saeb) from the ekarus calibrations and ao_spectra / ao_control.
usage: python saeb_figures.py [fig ...]      (names of the functions below without 'fig_'; default: all)
Operating point: 1.82 m, pyramid rMod 5 at 750 nm, 1.5", 1 kHz, 2-frame delay, RON 0.4 e-, flux in detected phot/ms.
The optical gains are a fixed point: calibrated OG(in-band residual) <-> residual of the loop designed with that OG.
"""
import os
import sys
from functools import lru_cache
import numpy as np
import torch
from astropy.io import fits
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ekarus_setup as EK                    # first: puts config/saeb_core on the path, ekarus defaults
import _backend as bk
import ao_spectra as A
import ao_control as C
from levels import LEVELS, GRID_LEVELS, PERFECT
GRID_LEVELS = {n: tuple(c for c in v if c != PERFECT) for n, v in GRID_LEVELS.items()}   # the deck predates the perfect level
from specula.mmlib.utils import seeing_tag
from specula.mmlib.save_correction_vector import correction_profile, level_ncorr, level_tag

OUT = f'{EK.RES}/saeb'                         # caches (spectra, controllers, grids)
DECK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saeb')   # saeb.tex + img/ (img gitignored)
CAL = EK.ROOT
FS, DELTA, RON, SEE, RMOD = 1000.0, 2.0, 0.4 ** 2, 1.5, 5.0
NM = EK.NM
SUB = np.pi / 4 * 40 ** 2 * (1 - 0.32 ** 2)               # 40x40 subapertures: fluxes quoted in phot/ms/subap
PHI = {'hi': 1e3 * SUB, 'mid': 1e2 * SUB, 'lo': 1e1 * SUB}   # detected photons per ms on the whole detector
PHIS = SUB * np.logspace(0, 3.5, 8)
VIB = [(0, 45.0, 0.01, 20.0 ** 2), (0, 100.0, 0.01, 10.0 ** 2)]   # illustrative: mode, f0, damping, variance [nm^2]
# MATLAB default colour order
MB, MO, MY, MP, MG, MC, MR = '#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F'
NAVY, TEAL, ORANGE, PLUM, LEAF, GREY, RED = MB, MB, MO, MY, MP, '#6B7280', MR
SEQ = (MB, MO, MY, MP)
CTRL = dict(leaky=MP, iir2=MO, iir3=MY, iir6=MR, wiener=MB)
NAME = dict(leaky='leaky', iir2='IIR2', iir3='IIR3', iir6='IIR6', wiener='Wiener')
plt.rcParams.update({
    'font.family': 'Nimbus Sans', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Nimbus Sans',
    'mathtext.it': 'Nimbus Sans:italic', 'mathtext.bf': 'Nimbus Sans:bold', 'font.size': 11, 'axes.titlesize': 11,
    'legend.fontsize': 9.5, 'legend.frameon': False, 'lines.linewidth': 1.2, 'axes.linewidth': 0.7, 'axes.edgecolor': GREY,
    'xtick.color': '#444444', 'ytick.color': '#444444', 'grid.color': '#E3E6EA', 'grid.linewidth': 0.6, 'axes.grid': True,
    'axes.axisbelow': True, 'savefig.dpi': 300, 'figure.constrained_layout.use': True})


PPI = 470          # rendered px per displayed inch: 11 pt in matplotlib = 7 pt on the slide, for every figure


def fig_ax(wpx, hpx, *a, **k):
    return plt.subplots(*a, figsize=(wpx / 300, hpx / 300), **k)


def fig_mm(w, h, *a, ppi=PPI, **k):
    """figure that is shown w x h mm on the slide (\\includegraphics[width=w mm]): same font size on every slide."""
    return plt.subplots(*a, figsize=(w / 25.4 * ppi / 300, h / 25.4 * ppi / 300), **k)


def save(f, name):
    f.savefig(f'{DECK}/img/{name}.png')
    plt.close(f)
    torch.cuda.empty_cache()
    print('saved', name, flush=True)


def flux_tex(x):
    """x: detected phot/ms on the whole detector -> label in phot/ms/subap (40x40 subapertures)."""
    v = x / SUB
    e = int(np.floor(np.log10(v) + 1e-9))
    m = v / 10 ** e
    return (f'{v:.0f}' if abs(m - 1) < 1e-6 else f'{v:.3g}') + ' phot/ms/subap'


# ------------------------------------------------------------------------------------------------ data
cal = lambda *p: fits.getdata(os.path.join(CAL, *p)).astype(float)


@lru_cache(None)
def basis():
    return EK.load_basis()


@lru_cache(None)
def spectra(n=40):
    f = f'{OUT}/spectra_{n}_{NM[n]}modes.fits'
    if os.path.exists(f):
        return A.ModalSpectra.load(f)
    sp = EK.ekarus(n, RMOD, SEE, n_modes=NM[n], n_block=50 if n == 40 else 1)
    sp.save(f)
    return sp


def tag(n, s=SEE, rm=RMOD):
    return f'pyr{rm:.1f}_{n}x{n}_{NM[n]}modes_s{seeing_tag(s)}'


def inpupil(n, s=SEE, rm=RMOD):
    fr, ind = cal('aliasing', tag(n, s, rm) + '_frame_null.fits'), fits.getdata(f'{CAL}/pupils/pyr_pupdata_{n}x{n}.fits', 1)
    if n != 40:                     # the pixel grid of the 20x20 indices does not matter at rMod 5: same optics as 40x40
        return inpupil(40, s, rm)
    return fr.ravel()[ind[ind >= 0].astype(int)].sum() / fr.sum()


@lru_cache(None)
def npix(n):
    return int((fits.getdata(f'{CAL}/pupils/pyr_pupdata_{n}x{n}.fits', 1) >= 0).sum())


@lru_cache(None)
def noise_terms(n, phi, ron=RON, rm=RMOD):
    """Per-mode (shot, read) noise variances [nm^2 per frame] at unit optical gain; phi: detected phot/ms, all the detector."""
    R2 = fits.getdata(f'{CAL}/rec/pyr{rm:.1f}_{n}x{n}_{NM[n]}modes.fits', 1).astype(float) ** 2
    ph, fl = cal('aliasing', tag(n, rm=rm) + '_slopes_null.fits'), phi / FS * 1000 * inpupil(n, rm=rm) / npix(n)
    return R2 @ ph / fl, R2.sum(1) * ron / fl ** 2


def noise0(n, phi, ron=RON, rm=RMOD):
    """Per-mode noise variance [nm^2 per frame] at unit optical gain; phi: detected phot/ms, all the detector."""
    return sum(noise_terms(n, phi, ron, rm))


@lru_cache(None)
def alias_var(n, s=SEE):
    return cal('aliasing', tag(n, s) + '_aliasing.fits') ** 2


def og_file(n, s, c, kind='og'):
    return f"{CAL}/{'optgains' if kind == 'og' else 'pcim'}/pyr{RMOD:.1f}_{n}x{n}_s{seeing_tag(s)}_{NM[n]}modes_{level_tag(c)}_{kind}_pl.fits"


def corr_profile(c, N):
    """correction of the N controlled modes at level c: the vector simulated by main_error_budget.py"""
    return correction_profile(c[0], c[1], EK.n_projected(N), level_ncorr(c, N))[:N]


@lru_cache(None)
def og_table(n, s=SEE):
    """in-band residual variance [nm^2] and OG of the calibrated profiles, sorted by residual."""
    lam = spectra(n).var('pp') * (s / SEE) ** (5 / 3)
    r2 = np.array([np.sum((1 - corr_profile(c, NM[n])) ** 2 * lam) for c in GRID_LEVELS[n]])
    og = np.array([fits.getdata(og_file(n, s, c))[:NM[n]] for c in GRID_LEVELS[n]], float)
    i = np.argsort(r2)
    return r2[i], og[i]


def og_of(n, r2, s=SEE):
    """OG per mode at the in-band residual variance r2: ln OG linear in r2 (Marechal) between the calibrated points."""
    x, og = og_table(n, s)
    i = int(np.clip(np.searchsorted(x, r2) - 1, 0, len(x) - 2))
    t = (r2 - x[i]) / (x[i + 1] - x[i])
    return np.exp((1 - t) * np.log(og[i]) + t * np.log(og[i + 1]))


def design(n, phi, kind='wiener', noise_scale=1.0):
    return (_design if kind == 'wiener' else _design_fixed)(n, phi, kind, noise_scale)


@lru_cache(None)
def _design_fixed(*a):
    return dict(_design.__wrapped__(*a), loop=None)                 # the loop would stay on the GPU


@lru_cache(3)
def _design(n, phi, kind, noise_scale):
    """Fixed point OG <-> residual. Returns dict(loop, J per mode, og, F (wiener) or ctrl, n_iter)."""
    r2 = og_table(n)[0][0]
    sub = np.unique(np.round(np.geomspace(1, NM[n], 48)).astype(int)) - 1      # fixed controllers: these modes, J/bound interpolated
    for it in range(25):
        og = og_of(n, r2)
        loop = C.Loop(spectra(n), FS, DELTA, alias_var=alias_var(n), og=og, noise=noise_scale * noise0(n, phi) / og ** 2)
        if kind == 'wiener':
            b = loop.bound('siso', return_filter=True)
            J, F, ctrl = b['J'], b['F'], None
        else:
            ls = C.Loop(spectra(n), FS, DELTA, alias_var=alias_var(n), og=og, noise=noise_scale * noise0(n, phi) / og ** 2, modes=sub)
            ctrl, Jb = ls.optimize(kind), loop.bound('siso')['J']
            J, F = Jb * np.exp(np.interp(np.log(np.arange(len(Jb)) + 1), np.log(sub + 1), np.log(ctrl.J / Jb[sub]))), None
        new = float(J.sum())
        if abs(new / r2 - 1) < 1e-3:
            break
        r2 = new
    print(f'  {n}x{n} {phi:.0e} {kind}: {np.sqrt(new):.1f} nm, OG {og.min():.2f}-{og.max():.2f}, {it + 1} iterations', flush=True)
    return dict(loop=loop, J=J, og=og, F=F, ctrl=ctrl, rms=np.sqrt(new))


def transfer(loop, ctrl):
    CC = loop._poly(bk.t(ctrl.b, bk.F64, bk.DEV64)) / loop._poly(bk.t(ctrl.a, bk.F64, bk.DEV64))
    return CC / (1 + CC * loop.Pd)


def diag(maps, atm, nu, filt=None, nch=1):
    """Spectra (nch, nch, 1, Nnu) of single maps for any list of layers (filt(x) with x = pi lam h f^2)."""
    modes, mask = basis()
    dx = atm['D'] / mask.shape[0]
    q = A.nodes(np.sqrt(2) / (2 * dx), atm['D'], min(atm['L0l']))
    p = np.concatenate([-q[:0:-1], q])
    ft = A.MapFT(np.atleast_2d(maps), mask, dx, 8)
    lam = atm.get('lam')

    def resp(fx, fy, lamh):
        X = ft(fx, fy)
        return X * filt(np.pi * lamh * (fx * fx + fy * fy)) if filt else X
    eps = np.sqrt(max(0.0, 1 - mask.sum() * dx * dx / (np.pi * atm['D'] ** 2 / 4)))
    return bk.n(A.line_spectra(resp, A.groups(atm, eps, lam, lam is not None), q, p, nu, out='diag', nch=nch))


def layers(c, v, th, h=None, L0=25.0):
    a = A.atmosphere(EK.YML, SEE)
    n = len(c)
    L0 = np.broadcast_to(np.asarray(L0, float), (n,))
    return dict(r0=a['r0'], L0=25.0, D=a['D'], frac=list(c), v=list(v), theta=list(th), h=list(h if h is not None else [0.0] * n),
                beta=[11 / 3] * n, L0l=list(L0))


def psd_axes(ax, ylab=None, xl=(0.1, 500), yl=None):
    ax.set(xscale='log', yscale='log', xlabel='Frequency [Hz]', xlim=xl)
    if ylab:
        ax.set_ylabel(ylab)
    if yl:
        ax.set_ylim(yl)


# ------------------------------------------------------------------------------------------------ no optical gains needed
def fig_s05():
    a = A.atmosphere(EK.YML, SEE)
    h = np.array(a['h']) / 1e3
    f, ax = fig_mm(50, 62)
    ax.plot(a['frac'], h, '-o', color=NAVY, ms=4)
    ax.set(xlabel='$C_n^2$ fraction', ylabel='Altitude [km]', xlim=(0, 0.65), ylim=(0.08, 22), yscale='log')
    ax.set_yticks([0.1, 0.3, 1, 3, 10], ['0.1', '0.3', '1', '3', '10'])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.label.set_color(NAVY)
    b = ax.twiny()
    b.plot(a['v'], h, '-o', color=ORANGE, ms=4)
    b.set(xlabel='Wind speed [m/s]', xlim=(0, 39))
    b.xaxis.label.set_color(ORANGE)
    b.grid(False)
    save(f, 's05_fig')
    # telescope pupil and DM actuator map: 24 x 24 grid (pitch D/23.1, from the influence functions) cut at 12.25 pitches = 468
    pup = [x.data for x in fits.open(f'{CAL}/pupilstop/dm468_160pix_160pixels.fits') if x.data is not None][0] > 0
    g = np.arange(24) - 11.5
    X, Y = np.meshgrid(g, g)
    keep = np.hypot(X, Y) <= 12.25
    print('actuators:', keep.sum())
    pitch = 6.92 / 160                              # actuator pitch in pupil diameters (influence-function centroids)
    f, ax = fig_mm(30, 62, 2, 1)
    ax[0].imshow(pup, cmap='gray', vmin=0, vmax=1, origin='lower', extent=(-0.5, 0.5, -0.5, 0.5))
    ax[0].set_title(f'Pupil, {a["D"]:.2f} m', pad=2)
    th = np.linspace(0, 2 * np.pi, 200)
    for r_ in (0.5, 0.5 * 0.32):
        ax[1].plot(r_ * np.cos(th), r_ * np.sin(th), color=GREY, lw=0.8)
    ax[1].plot(X[keep] * pitch, Y[keep] * pitch, 'o', color=NAVY, ms=1.6, mew=0)
    ax[1].set_title(f'DM, {keep.sum()} actuators', pad=2)
    for x in ax:
        x.set(xlim=(-0.56, 0.56), ylim=(-0.56, 0.56), aspect='equal')
        x.axis('off')
    save(f, 's05_sys')


def fig_s11():
    sp, a = spectra(), A.atmosphere(EK.YML, SEE)
    f, ax = fig_mm(144, 58, 1, 2)
    Vm = np.sum(np.array(a['frac']) * np.array(a['v']))
    from specula.mmlib.utils import radial_order
    for j, c in zip((1, 5, 41, 301), SEQ):
        S = sp.S['pp'][j - 1]
        fc = 0.3 * (radial_order(j) + 1) * Vm / a['D']
        ax[0].plot(sp.nu, S, color=c, label=f'KL {j}' + (' (tip)' if j == 1 else ''))
        ax[0].plot(fc, np.interp(fc, sp.nu, S), 'o', mfc='w', color=c, ms=5)
    psd_axes(ax[0], 'PSD [nm$^2$/Hz]', yl=(1e-8, 1e6))
    ax[0].set_title('Turbulence')
    ax[0].legend(loc='lower left')
    nu = np.geomspace(0.1, 500, 400)
    Am = aliasing_map(40, 41)
    s = alias_var(40)[40] / sp.var('aa')[40]
    ax[1].plot(sp.nu, sp.S['aa'][40] * s, color=MB, lw=1.8, label='KL 41, all layers')
    d = a['D'] / 40
    i = np.argsort([-c / v for c, v in zip(a['frac'], a['v'])])[:4]
    for l, c in zip(sorted(i), (MO, MY, MP, MG)):
        S = diag(Am, layers([a['frac'][l]], [a['v'][l]], [a['theta'][l]]), nu)[0, 0, 0].real * s
        ax[1].plot(nu, S, '--', color=c, label=f"{a['h'][l] / 1e3:.1f} km, {a['v'][l]:.0f} m/s")
    psd_axes(ax[1], yl=(1e-11, 1e-2))
    ax[1].set_title('Aliasing (40×40), per layer')
    ax[1].legend(loc='lower left')
    save(f, 's11_fig')


@lru_cache(None)
def aliasing_map(n, j):
    modes, mask = basis()
    from alias_nonlinear import make_pyramid
    py = make_pyramid(RMOD, mask, n)
    return A.wfs_maps(py, modes, mask, NM[n], py.lam_nm)[0][j - 1]


def fig_s12():
    sp = spectra()
    f, ax = fig_mm(144, 56, 1, 2)
    s = np.sqrt(alias_var(40)[:50] / sp.var('aa')[:50])
    nu = sp.nub
    # the block step is 0.2 Hz: tilt auto-spectra and cross-spectra start there
    for k, c, lab in ((2, TEAL, 'tilt × tilt'), (1, ORANGE, 'tilt × tip'), (8, PLUM, 'tilt × KL 8'), (41, LEAF, 'tilt × KL 41')):
        lw = 1.8 if k == 2 else 1.0
        ax[0].plot(nu[1:], np.abs(sp.B['pp'][1:, 1, k - 1]), color=c, lw=lw, label=lab)
        ax[1].plot(nu[1:], np.abs(sp.B['aa'][1:, 1, k - 1]) * s[1] * s[k - 1], color=c, lw=lw, label=lab)
    psd_axes(ax[0], '$|S_{jk}|$ [nm$^2$/Hz]', xl=(0.2, 500), yl=(1e-9, 1e6))
    psd_axes(ax[1], xl=(0.2, 500), yl=(1e-9, 1e6))
    for x, t, loc in zip(ax, ('Turbulence', 'Aliasing (40×40)'), ('lower left', 'upper right')):
        x.set_title(t)
        x.legend(loc=loc)
    save(f, 's12_fig')


def fig_s13():
    sp, j = spectra(), 40
    k0 = (2.5 / 1.5) ** (5 / 3)
    nu, pp, aa = sp.nu, sp.S['pp'][j].real, sp.S['aa'][j].real * alias_var(40)[j] / sp.var('aa')[j]
    fast = lambda S: np.interp(nu / 2, nu, S) / 2
    f, ax = fig_mm(144, 58, 1, 2, sharey=True)
    for x, S, c in ((ax[0], pp, NAVY), (ax[1], aa, ORANGE)):
        x.plot(nu, S, color=c, lw=1.6, label='nominal: 1.5″, V')
        x.plot(nu, S * k0, '--', color=c, lw=1, label='seeing 2.5″')
        x.plot(nu, fast(S), ':', color=c, lw=1.2, label='wind 2V')
        psd_axes(x, xl=(0.1, 2100), yl=(1e-10, 1e3))
        x.axvline(FS / 2, color=GREY, lw=0.8, ls=(0, (4, 3)))
        x.text(FS / 2 * 1.08, 2e2, 'Nyquist', color=GREY, fontsize=9, va='top')
        x.legend(loc='lower left')
    ax[0].set(ylabel='PSD [nm$^2$/Hz]', title='Turbulence, KL 41')
    ax[1].set_title('Aliasing and noise, KL 41')
    N = [noise0(40, p * SUB)[j] / FS for p in (1, 2, 4)]
    for v in N:
        ax[1].plot([0.1, FS / 2], [v, v], color=GREY, lw=1.1)
    ax[1].plot([], [], color=GREY, lw=1.1, label='noise')
    ax[1].legend(loc='lower left', ncol=2)

    def arr(x, p0, p1, text, c='k', tx=None, ha='left', va='center', alpha=1.0, fs=10):
        x.annotate('', p1, p0, arrowprops=dict(arrowstyle='-|>,head_width=0.18,head_length=0.4', lw=0.9, color=c,
                                                shrinkA=0, shrinkB=0, alpha=alpha))
        if tx is None:
            tx = (np.sqrt(p0[0] * p1[0]) * 1.12, np.sqrt(p0[1] * p1[1]))
        x.text(*tx, text, color=c, ha=ha, va=va, fontsize=fs, alpha=alpha, linespacing=1.0)

    def cross(S, y):                    # first frequency (above 2 Hz) where S drops below y
        i = np.flatnonzero((nu > 2) & (S < y))[0]
        return nu[i]
    # seeing: vertical, crossing the three curves (label above the head; aliasing panel: below the tail)
    x0 = 0.25
    for x, S, up in ((ax[0], pp, True), (ax[1], aa, False)):
        v0 = np.interp(x0, nu, S)
        arr(x, (x0, v0 / 4), (x0, v0 * k0 * 2), 'seeing', ha='center', va='bottom' if up else 'top',
            tx=(x0, v0 * k0 * 2.6) if up else (x0, v0 / 5))
    # wind: horizontal, from before the nominal to after the 2V curve; label after the head
    for x, S, y in ((ax[0], pp, 1e-4), (ax[1], aa, 2e-6)):
        xa, xb = cross(S, y), cross(fast(S), y)
        arr(x, (xa / 1.6, y), (xb * 1.6, y), 'wind', tx=(xb * 1.9, y), ha='left')
    v1 = np.interp(1.2, nu, aa)
    arr(ax[1], (1.5, v1 / 4), (1.5, v1 * k0 * 2), 'residual', c=MP, tx=(1.5, v1 / 5), ha='center', va='top')
    ax[1].text(1.5, v1 / 5 / 5, '(1/OG$^2$)', color=MP, ha='center', va='top', fontsize=8)
    top, bot = max(N), min(N)
    arr(ax[1], (5.0, top * 3), (5.0, bot / 3), 'flux', tx=(5.0, top * 4), ha='center', va='bottom')
    arr(ax[1], (20.0, bot / 3), (20.0, top * 3), 'RON', c=GREY, alpha=0.6, tx=(20.0, top * 4), ha='center', va='bottom')
    arr(ax[1], (150.0, bot / 3), (150.0, top * 3), 'residual', c=MP, tx=(150.0, top * 4 * 5), ha='center', va='bottom')
    ax[1].text(150.0, top * 4, '(1/OG$^2$)', color=MP, ha='center', va='bottom', fontsize=8)
    save(f, 's13_fig')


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


def fitting_variance(n_pairs=1000):
    """Variance [nm^2] left after removing the first 1..all KL modes (Monte Carlo, modes removed screen by screen)."""
    modes, mask = basis()
    if A.projection(modes) is not modes:                      # not orthogonal: orthonormal modes of the same nested spaces
        modes = np.linalg.qr(modes.T)[0].T * np.sqrt(modes.shape[1])
    M, v = bk.t(modes.astype(np.float32)), 0
    for ph in screens(A.atmosphere(EK.YML, SEE), mask, n_pairs):
        c = (ph @ M.T / M.shape[1]).double()
        v = v + ((ph.double() ** 2).mean(1, keepdim=True) - torch.cumsum(c ** 2, 1)).mean(0)
    return bk.n(v) / n_pairs


def fig_s14():
    v = fitting_variance()
    a, (modes, mask) = A.atmosphere(EK.YML, SEE), basis()
    o2 = 1 - mask.sum() * (a['D'] / mask.shape[0]) ** 2 / (np.pi * a['D'] ** 2 / 4)
    N = np.arange(10, len(v) + 1)
    kl = np.sqrt(v[N - 1])
    rad = 500 / (2 * np.pi)
    asm = rad * np.sqrt(0.27 * (a['D'] / np.sqrt(N / (np.pi / 4 * (1 - o2))) / a['r0']) ** (5 / 3))
    noll = rad * np.sqrt(0.2944 * N ** (-np.sqrt(3) / 2) * (a['D'] / a['r0']) ** (5 / 3))
    i = NM[40] - 10
    print(f'fitting at {NM[40]}: KL {kl[i]:.1f}, ASM {asm[i]:.1f}, Noll {noll[i]:.1f} nm; obstruction {np.sqrt(o2):.3f}')
    f, ax = fig_mm(64, 40)
    ax.loglog(N, kl, color=MB, lw=1.8, label='KL covariance')
    ax.loglog(N, asm, color=MO, label='ASM')
    ax.loglog(N, noll, '--', color=MY, label='Noll, J = N')
    ax.set(xlabel='Number of corrected modes N', ylabel='$\\sigma_{fit}$ [nm rms]', xlim=(10, 443))
    t = [50, 100, 200, 300]
    ax.set_yticks(t, [str(x) for x in t])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc='lower left')
    save(f, 's14_fig1')
    f, ax = fig_mm(76, 50, 3, 5)
    for x, j in zip(ax.ravel(), (1, 2, 3, 4, 5, 25, 50, 75, 100, 125, 150, 200, 250, 300, 350)):
        g = np.full(mask.shape, np.nan)
        g[mask] = modes[j - 1]
        v = np.nanpercentile(np.abs(g), 99.5)
        x.imshow(g, cmap='RdBu_r', vmin=-v, vmax=v, origin='lower')
        x.set_title(f'KL {j}', fontsize=10, pad=2)
        x.axis('off')
    save(f, 's14_fig2')


def fig_s15():
    f, ax = fig_mm(84, 50)
    hs = []
    for p, c in zip(SUB * np.array([1e3, 1e2, 1e1, 1.0]), SEQ):
        for n, ls, lw in ((40, '-', 1.1), (20, (0, (4, 2)), 1.0), (10, ':', 1.4)):
            s = noise0(n, p)
            ax.loglog(np.arange(1, len(s) + 1), s, ls=ls, color=c, lw=lw)
        hs.append(matplotlib.patches.Patch(color=c, label=f'{p / SUB:.0f}'))
    hw = [ax.plot([], [], color='#444444', ls=ls, lw=lw, label=f'{n}×{n}, {NM[n]} modes')[0]
          for n, ls, lw in ((40, '-', 1.1), (20, (0, (4, 2)), 1.0), (10, ':', 1.4))]
    ax.set(xlabel='KL mode', ylabel='$\\sigma_n^2$ [nm$^2$/frame]', title='Noise per mode: RON 0.4 e$^-$', xlim=(1, NM[40]), ylim=(1e-2, 3e4))
    l1 = ax.legend(handles=hs, title='phot/ms/subap', loc='upper left', bbox_to_anchor=(1.01, 1.0), handlelength=1.0)
    ax.add_artist(l1)
    ax.legend(handles=hw, loc='lower left', bbox_to_anchor=(1.01, 0.0), fontsize=8.5, handlelength=2.2)
    save(f, 's15_fig')
    print('flux per valid pixel at 100 phot/ms/subap:', [round(100 * SUB * inpupil(n) / npix(n), 1) for n in (40, 20, 10)])


def fig_s16():
    """Aliasing slide, two steps: power (variance per mode + residual screens fed to the E2E), then shape
    (analytical spectra vs sampling, E2E validation)."""
    sp = spectra()
    # step 1: power
    f = plt.figure(figsize=(120 / 25.4 * PPI / 300, 45 / 25.4 * PPI / 300))
    sl, sr = f.subfigures(1, 2, width_ratios=(1.2, 1), wspace=0.16)
    ax = sl.subplots()
    for nm_, ls in ((220, (0, (5, 2))), (54, (0, (2, 1.5)))):
        v = cal('aliasing', f'pyr{RMOD:.1f}_40x40_{nm_}modes_s{SEE:.1f}_aliasing.fits') ** 2
        ax.loglog(np.arange(1, nm_ + 1), v, ls=ls, color=GREY, lw=1)
        print(f'aliasing 40x40, {nm_} modes: {np.sqrt(v.sum()):.1f} nm')
    for n, c in ((40, NAVY), (20, ORANGE), (10, PLUM)):
        ax.loglog(np.arange(1, NM[n] + 1), alias_var(n), color=c, lw=1.1, label=f'{n}×{n}, {NM[n]} modes')
        print(f'aliasing {n}x{n}: {np.sqrt(alias_var(n).sum()):.1f} nm')
    ax.plot([], [], color=GREY, lw=1, ls=(0, (5, 2)), label='40×40, 220 / 54 modes')
    ax.set(xlabel='KL mode', ylabel='$\\sigma_a^2$ [nm$^2$]', title='Aliasing variance per mode', xlim=(1, NM[40]), ylim=(8e-3, 2e4))
    ax.legend(loc='upper right', ncol=2, fontsize=8, columnspacing=1.0, handlelength=1.6)
    modes, mask = basis()
    M = bk.t(modes.astype(np.float32))
    ph = next(screens(A.atmosphere(EK.YML, SEE), mask, 1, seed=3))[0]
    ax = sr.subplots(1, 2)
    for x, N in zip(ax, (54, 350)):
        r = ph - (ph @ M[:N].T / M.shape[1]) @ M[:N]
        g = np.full(mask.shape, np.nan)
        g[mask] = bk.n(r)
        v = np.nanpercentile(np.abs(g), 99.5)
        x.imshow(g, cmap='RdBu_r', vmin=-v, vmax=v, origin='lower')
        x.set_title(f'first {N} removed\n{np.nanstd(g):.0f} nm rms', fontsize=9, pad=2)
        x.axis('off')
    sr.suptitle('Residual screens (E2E input)', fontsize=11)
    save(f, 's16_pow')
    # step 2: shape
    d = design(40, PHI['mid'])
    ntf = bk.n((d['F'] * d['loop'].Pd).abs() ** 2)
    w = bk.n(d['loop'].w) * FS
    f, ax = fig_mm(120, 45, 1, 2, sharey=True)
    f.get_layout_engine().set(wspace=0.18)
    for n, c in ((40, NAVY), (20, ORANGE), (10, PLUM)):
        m = spectra(n)
        ax[0].plot(m.nu, m.S['aa'][40].real * alias_var(n)[40] / m.var('aa')[40], color=c, label=f'{n}×{n}')
    psd_axes(ax[0], 'PSD [nm$^2$/Hz]', yl=(1e-8, 1e-1))
    ax[0].set_title('Analytical spectra, KL 41')
    ax[0].legend(loc='lower left', fontsize=9)
    for n, K in ((40, ((1, TEAL), (41, ORANGE), (201, PLUM))), (20, ())):
        z = np.load(f'{os.path.dirname(OUT)}/ao_spectra/alias_nl_pyr{RMOD:.1f}_{n}x{n}_{NM[n]}modes_s{SEE:.1f}.npz')
        nu, E, m = z['nu'], z['Syy'].astype(float), spectra(n)
        an = np.array([np.interp(nu, m.nu, u) for u in m.S['aa']]) * (alias_var(n) / m.var('aa'))[:, None]
        print(f'{n}x{n}: rms E2E time series {np.sqrt((z["rms_y"] ** 2).sum()):.2f}, calibrated {np.sqrt(alias_var(n).sum()):.2f} nm')
        ib = (nu > 0) & (nu < 500)
        if n == 40:
            L = [np.sqrt(sum(np.trapezoid(np.interp(nu[ib], w, ntf[k]) * S[k, ib], nu[ib]) * 2 for k in range(NM[n]))) for S in (E, an)]
            print(f'after the Wiener loop (NTF): E2E {L[0]:.2f}, analytical {L[1]:.2f} nm')
        for j, c in K:
            ax[1].plot(nu[1:], E[j - 1, 1:], color=c, lw=0.7, alpha=0.55)
            ax[1].plot(m.nu, m.S['aa'][j - 1] * alias_var(n)[j - 1] / m.var('aa')[j - 1], '--', color=c, lw=1.5, label=f'KL {j}')
    ax[1].plot([], [], color=GREY, lw=0.8, label='E2E')
    ax[1].plot([], [], '--', color=GREY, lw=1.5, label='analytical')
    psd_axes(ax[1], yl=(1e-8, 1e-1))
    ax[1].set_title('E2E validation, 40×40')
    ax[1].legend(loc='lower left', ncol=2, fontsize=9)
    save(f, 's16_shape')


def fig_s23():
    f, ax = fig_mm(47, 38)
    see = (1.0, 1.5, 2.0)
    for rm, c in zip(range(6), plt.cm.viridis(np.linspace(0, 0.9, 6))):
        v = [100 * inpupil(40, s, rm) for s in see]
        ax.plot(see, v, '-o', ms=3, color=c, label=f'{rm} λ/D')
        print(f'in-pupil rMod {rm}:', np.round(v, 1))
    ax.set(xlabel='Seeing [arcsec]', ylabel='In-pupil flux [%]', ylim=(0, 105), xlim=(0.9, 2.1), xticks=see)
    ax.legend(title='$r_{mod}$', loc='lower right', ncol=2, fontsize=8, title_fontsize=8, columnspacing=0.8, handlelength=1.2)
    save(f, 's23_Picture4')
    for rm, nm in ((0, 's23_Picture6'), (5, 's23_Picture8')):
        fr = cal('aliasing', tag(40, SEE, rm) + '_frame_null.fits')
        f, ax = fig_mm(44, 38)
        im = ax.imshow(fr / fr.sum() * npix(40), cmap='magma', origin='lower', vmin=0)
        ax.set_title(f'{100 * inpupil(40, SEE, rm):.0f}% in-pupil flux')
        ax.axis('off')
        f.colorbar(im, ax=ax, shrink=0.85)
        save(f, nm)


def _cond():
    a = A.atmosphere(EK.YML, SEE)
    return np.geomspace(0.1, 1000, 400), np.array(a['frac']), np.array(a['v']), np.array(a['theta']), np.array(a['h'])


def _vary(ax, nu, base, curves, title, first):
    ax.plot(nu, base, color=MB, lw=1.8, label='phase, frozen flow')
    for (S, lab), c in zip(curves, (MO, MY, MP)):
        ax.plot(nu, S, color=c, label=lab)
    psd_axes(ax, 'PSD [1/Hz] (nominal variance = 1)' if first else None, xl=(0.1, 1000), yl=(1e-9, 1e1))
    ax.set_title(title)
    ax.legend(loc='lower left', fontsize=8.5)


def fig_s38():
    nu, c, v, th, _ = _cond()
    m = basis()[0]
    var = spectra().var('pp')
    S = lambda j, at: diag(m[j - 1], at, nu)[0, 0, 0].real / var[j - 1]
    x, w = np.polynomial.hermite_e.hermegauss(21)
    w = w / w.sum()

    def spread(s):
        k = np.exp(s * x - s * s / 2)
        return S(41, layers(np.outer(c, w).ravel(), np.outer(v, k).ravel(), np.repeat(th, len(x))))

    def boil(s):
        X, Y = np.meshgrid(x[np.abs(x) < 5], x[np.abs(x) < 5])
        W = np.outer(w[np.abs(x) < 5], w[np.abs(x) < 5])
        z = (1 + s * X + 1j * s * Y).ravel()
        return S(41, layers(np.outer(c, W.ravel()).ravel(), np.outer(v, np.abs(z)).ravel(),
                            (th[:, None] + np.degrees(np.angle(z))[None]).ravel()))
    base, tip = S(41, layers(c, v, th)), S(1, layers(c, v, th))
    f, ax = fig_ax(2440, 792, 1, 3, sharey=True)
    _vary(ax[0], nu, base, [(spread(s), f'$\\sigma_{{lnV}}$ = {s}') for s in (0.2, 0.5, 1)], 'Wind-speed spread', True)
    _vary(ax[1], nu, base, [(boil(s), f'$\\sigma_V/V$ = {s}') for s in (0.2, 0.5, 1)], 'Boiling', False)
    _vary(ax[2], nu, tip, [(S(1, layers(c, v, th, L0=L)), f'$L_0$ = {L} m') for L in (10, 50, 100)], 'Outer scale (tip)', False)
    save(f, 's38_fig')


def fig_s39():
    nu, c, v, th, h = _cond()
    m, var = basis()[0][40], spectra().var('pp')[40]
    base = diag(m, layers(c, v, th), nu)[0, 0, 0].real / var
    dome = lambda w: diag(m, layers([*c, w], [*v, 0.5], [*th, 0.0], L0=[25.0] * len(c) + [0.57]), nu)[0, 0, 0].real / var
    sc = lambda lam, fn: diag(m, {**layers(c, v, th, h), 'lam': lam}, nu, fn)[0, 0, 0].real / var
    f, ax = fig_ax(2440, 792, 1, 3, sharey=True)
    rng, nd = np.random.default_rng(3), 20
    Sd = [diag(m, layers(c, v, rng.uniform(-180, 180, len(th))), nu)[0, 0, 0].real / var for _ in range(nd)]
    _vary(ax[0], nu, base, [], 'Wind directions', True)
    ax[0].fill_between(nu, np.min(Sd, 0), np.max(Sd, 0), color=MO, alpha=0.35, lw=0, label=f'{nd} draws (min–max)')
    ax[0].legend(loc='lower left', fontsize=8.5)
    _vary(ax[1], nu, base, [(dome(w), f'+{100 * w:.0f}% at 0.5 m/s') for w in (0.1, 0.3, 0.6)], 'Dome seeing', False)
    L = ((500, '500 nm'), (750, '750 nm'), (1000, '1 μm'))
    _vary(ax[2], nu, base, [(sc(l, torch.cos), f'λ = {t}') for l, t in L], 'Scintillation: phase (—), χ (- -)', False)
    Sc = [(sc(l, torch.cos), sc(l, torch.sin)) for l, _ in L]
    for (p_, x_), col in zip(Sc, (MO, MY, MP)):
        ax[2].plot(nu, x_, '--', color=col)
    ax[0].set_ylim(1e-12, 1e1)
    # small inset zoom on the high frequencies, where scintillation and phase differ
    z, hf = ax[2].inset_axes([0.505, 0.11, 0.26, 0.29]), (nu >= 300) & (nu <= 450)
    z.loglog(nu[hf], base[hf], color=MB, lw=1.2)
    for (p_, x_), col in zip(Sc, (MO, MY, MP)):
        z.loglog(nu[hf], p_[hf], color=col, lw=0.9)
        z.loglog(nu[hf], x_[hf], '--', color=col, lw=0.9)
    z.set_xlim(300, 450)
    z.set_xticks([300, 450], ['300', '450'])
    z.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    z.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    z.tick_params(labelsize=6.5, length=2, pad=1, labelleft=False)
    z.set_title('300–450 Hz', fontsize=7, pad=2)
    ax[2].indicate_inset_zoom(z, edgecolor='#444444', alpha=0.7)
    hh, ll = ax[2].get_legend_handles_labels()
    ax[2].legend(hh[1:], ll[1:], loc='lower left', fontsize=8)
    ax[0].legend(loc='lower left', fontsize=8)
    ax[1].legend(loc='lower left', fontsize=8)
    save(f, 's39_fig')


# ------------------------------------------------------------------------------------------------ error-budget build-up popups
POP = dict(kl=(80, 41), dist=(80, 41), e2e=(80, 41), noise=(80, 44), alias=(80, 32), og=(80, 44))   # mm on the slide


def _kl_maps(fig, js):
    modes, mask = basis()
    ax = fig.subplots(2, 2)
    for x, j in zip(ax.ravel(), js):
        g = np.full(mask.shape, np.nan)
        g[mask] = modes[j - 1]
        v = np.nanpercentile(np.abs(g), 99.5)
        x.imshow(g, cmap='RdBu_r', vmin=-v, vmax=v, origin='lower')
        x.set_title(f'KL {j}', fontsize=9, pad=1)
        x.axis('off')


def fig_eb_pop():
    """Popups of the 'Error budget, Arcetri style' build-up (one per step), sized by POP."""
    sp = spectra()
    j = np.arange(1, NM[40] + 1)
    # KL covariance: variance per mode + a few modes
    f = plt.figure(figsize=(POP['kl'][0] / 25.4 * PPI / 300, POP['kl'][1] / 25.4 * PPI / 300))
    sl, sr = f.subfigures(1, 2, width_ratios=(1.45, 1))
    ax = sl.subplots()
    ax.loglog(j, sp.var('pp')[:NM[40]], color=MB, lw=1.6)
    ax.set(xlabel='KL mode j', ylabel='$\\sigma^2_{\\phi,j}$ [nm$^2$]', title='Turbulence variance per KL mode', xlim=(1, NM[40]))
    _kl_maps(sr, (1, 5, 41, 301))
    save(f, 'eb_kl')
    # disturbance spectra (tip with the illustrative vibrations)
    f, ax = fig_mm(*POP['dist'])
    nu = sp.nu
    vib = sum(var * 2 * z * f0 ** 3 / np.pi / ((f0 ** 2 - nu ** 2) ** 2 + (2 * z * f0 * nu) ** 2) for (_, f0, z, var) in VIB)
    ax.plot(nu, sp.S['pp'][0].real + vib, color=MB, lw=1.4, label='KL 1 (tip) + vibrations')
    for jj, c in zip((5, 41, 301), (MO, MY, MP)):
        ax.plot(nu, sp.S['pp'][jj - 1].real, color=c, label=f'KL {jj}')
    psd_axes(ax, 'PSD [nm$^2$/Hz]', yl=(1e-8, 1e6))
    ax.set_title('Temporal spectra, 1.5″')
    ax.legend(loc='lower left', fontsize=8.5)
    save(f, 'eb_dist')
    # E2E: pyramid reference frame (I, throughput) and calibrated aliasing variance per mode
    f = plt.figure(figsize=(POP['e2e'][0] / 25.4 * PPI / 300, POP['e2e'][1] / 25.4 * PPI / 300))
    sl, sr = f.subfigures(1, 2, width_ratios=(1, 1.5))
    ax = sl.subplots()
    fr = cal('aliasing', tag(40) + '_frame_null.fits')
    ax.imshow(fr / fr.max(), cmap='magma', origin='lower', vmin=0, vmax=1)
    ax.set_title(f'Pyramid frame, 40×40\nin-pupil flux {100 * inpupil(40):.0f} %', fontsize=10, pad=2)
    ax.axis('off')
    ax = sr.subplots()
    for n, c in ((40, MB), (20, MO), (10, MP)):
        ax.loglog(np.arange(1, NM[n] + 1), alias_var(n), color=c, lw=1.1, label=f'{n}×{n}')
    ax.set(xlabel='KL mode', ylabel='$\\sigma_a^2$ [nm$^2$]', title='Aliasing variance per mode', xlim=(1, NM[40]))
    ax.set_ylim(top=ax.get_ylim()[1] * 30)              # headroom: the legend sits above the curves
    ax.legend(loc='upper center', ncol=3, fontsize=8.5, handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    save(f, 'eb_e2e')
    # noise: shot (left) and read (right) noise per mode vs modulation, 40x40 at 100 phot/ms/subap
    f, ax = fig_mm(*POP['noise'], 1, 2, sharey=True)
    for rm, c in zip((0, 1, 2, 3, 5), (MB, MO, MY, MP, MG)):
        sh, rd = noise_terms(40, PHI['mid'], rm=float(rm))
        ax[0].loglog(j, sh, color=c, label=f'{rm}')
        ax[1].loglog(j, rd, color=c)
    ax[0].set(xlabel='KL mode', ylabel='$\\sigma_n^2$ [nm$^2$/frame]', title='Shot noise', xlim=(1, NM[40]))
    ax[1].set(xlabel='KL mode', title='Read noise, 0.4 e$^-$', xlim=(1, NM[40]))
    ax[1].legend(*ax[0].get_legend_handles_labels(), title='$r_{mod}$ [$\\lambda/D$]', ncol=3, loc='upper right',
                 fontsize=8.5, handlelength=1.2, columnspacing=0.8)
    f.suptitle('40×40, 100 phot/ms/subap', fontsize=9, color=GREY)
    save(f, 'eb_noise')
    # aliasing spectra (analytical, calibrated power): a low- and a high-order mode, three samplings
    f, ax = fig_mm(*POP['alias'], 1, 2, sharey=True)
    for x, jj, t in ((ax[0], 2, 'KL 2 (tilt)'), (ax[1], 50, 'KL 50')):
        for n, c in ((40, MB), (20, MO), (10, MP)):
            m = spectra(n)
            x.plot(m.nu, m.S['aa'][jj - 1].real * alias_var(n)[jj - 1] / m.var('aa')[jj - 1], color=c, label=f'{n}×{n}')
        psd_axes(x, 'PSD [nm$^2$/Hz]' if jj == 2 else None, yl=(1e-6, 1e2))
        x.set_title(f'Aliasing, {t}', pad=2)
    ax[0].legend(loc='lower left', fontsize=8.5)
    save(f, 'eb_alias')
    # optical gains
    see = (1.0, 1.5, 2.0)
    f, ax = fig_mm(*POP['og'])
    for s_, c in zip(see, (MB, MO, MP)):
        for i, l in enumerate(LEVELS):
            ax.plot(j, fits.getdata(og_file(40, s_, l)), color=c, lw=1, alpha=0.3 + 0.7 * i / (len(LEVELS) - 1),
                    label=f'{s_:g}″' if i == len(LEVELS) - 1 else None)
    ax.set(xlabel='KL mode', ylabel='Optical gain', title='OG = diag(R · IM$_{PC}$)', xlim=(1, NM[40]))
    ax.legend(title='seeing (darker: larger residual)', ncol=3, loc='lower right')
    save(f, 'eb_og')


# ------------------------------------------------------------------------------------------------ optical gains
def fig_og():
    see = (1.0, 1.5, 2.0)
    G = {(s, l): fits.getdata(og_file(40, s, l)) for s in see for l in LEVELS}
    M = fits.getdata(f'{CAL}/rec/pyr{RMOD:.1f}_40x40_{NM[40]}modes.fits', 1) @ fits.getdata(og_file(40, SEE, LEVELS[3], 'simpc'))
    j = np.arange(1, NM[40] + 1)
    f, ax = fig_mm(135, 53, 1, 2, width_ratios=(1.6, 1))
    for s, c in zip(see, (TEAL, PLUM, ORANGE)):
        for i, l in enumerate(LEVELS):
            ax[0].plot(j, G[s, l], color=c, lw=1, alpha=0.3 + 0.7 * i / (len(LEVELS) - 1),
                       label=f'{s:g}″' if i == len(LEVELS) - 1 else None)
    ax[0].set(xlabel='KL mode', ylabel='Optical gain', title='OG = diag(R · IM$_{PC}$)')
    ax[0].legend(title='seeing (darker: larger residual)', ncol=3, loc='lower right')
    im = ax[1].imshow(np.log10(np.abs(M) + 1e-12), cmap='magma', vmin=-4, vmax=0, extent=(1, NM[40], NM[40], 1))
    ax[1].set(xlabel='mode', ylabel='mode', title=f'log$_{{10}}$ |R · IM$_{{PC}}$|, 1.5″, {np.sqrt(og_table(40)[0][-1]):.0f} nm residual')
    ax[1].grid(False)
    f.colorbar(im, ax=ax[1], shrink=0.9)
    save(f, 's17_fig')
    # thumbnail: 5-pixel maxima keep the diagonal and the crosstalk visible at 6 mm
    T = np.log10(np.abs(M)[:350, :350].reshape(70, 5, 70, 5).max((1, 3)))
    plt.imsave(f'{DECK}/img/s09_Picture65.png', np.kron(T, np.ones((5, 5))), cmap='magma', vmin=-2.5, vmax=0)
    # SVD on the 3 seeings x len(LEVELS) residual levels
    K = [(s, l) for s in see for l in LEVELS]
    Y = np.array([G[k] for k in K], float)
    mu = Y.mean(0)
    U, s, Vt = np.linalg.svd(Y - mu, full_matrices=False)
    i = (79, 299)                   # KL 80 and 300
    W = (np.linalg.inv(Vt[:2][:, i]) @ Vt[:2]).T          # OG^ - mean = W (OG_p - mean_p)
    amp = np.linalg.norm(W, axis=1)  # error on mode j per unit independent probe error
    print(f'probe-error amplification: max {amp.max():.2f} (KL {amp.argmax() + 1}), rms {np.sqrt(np.mean(amp ** 2)):.2f}')
    print('eigenvalues s_k^2:', np.array2string(s ** 2, precision=3), 'first two:', (s[:2] ** 2).sum() / (s ** 2).sum())

    def loo(k):
        Z = np.delete(Y, k, 0)
        m, B = Z.mean(0), np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][:2]
        return m + np.linalg.solve(B[:, i].T, (Y[k] - m)[list(i)]) @ B
    err = [np.abs(loo(k) - Y[k]).max() for k in range(len(Y))]
    f, ax = fig_mm(136, 46, 1, 3)
    nz = len(s) - 1                 # mean removed: rank len(Y) - 1, the last eigenvalue is 0 (round-off)
    ax[0].bar(np.arange(1, nz + 1), s[:nz] ** 2 / s[0] ** 2, color=NAVY, width=0.7)
    ax[0].set(yscale='log', xlabel='component k', ylabel='$s_k^2\\,/\\,s_1^2$', title=f'Eigenvalues ({len(Y)} curves)')
    sg = np.sign(Vt[:2].sum(1))
    ax[1].plot(j, mu - mu.mean(), color=MB, lw=1.4, label='$\\overline{\\mathbf{OG}}$')
    for q, c in ((0, MO), (1, MY)):
        y = sg[q] * Vt[q] * s[q]
        ax[1].plot(j, y - y.mean(), color=c, label=f'$s_{q + 1} \\mathbf{{v}}_{q + 1}$')
    ax[1].axhline(0, color='#444444', lw=0.6)
    ax[1].set(xlabel='KL mode', title='Mean and first two components')
    ax[1].set_ylim(top=ax[1].get_ylim()[1] + 0.045)
    ax[1].legend(loc='upper right', ncol=3, columnspacing=0.8, handlelength=1.2)
    for k, c in ((K.index((1.0, LEVELS[0])), NAVY), (K.index((2.0, LEVELS[-1])), ORANGE)):
        ax[2].plot(j, Y[k], color=c, lw=3, alpha=0.35, label=f'true, {K[k][0]:g}″, {level_tag(K[k][1])}')
        ax[2].plot(j, loo(k), '--', color=c, lw=1, label='2-point rec.')
        ax[2].plot(j[list(i)], Y[k][list(i)], 'o', color=c, ms=5)
    ax[2].set(xlabel='KL mode', ylabel='Optical gain', title='Two-probe reconstruction')
    print(f'leave-one-out max error {max(err):.4f}')
    ax[2].legend(fontsize=8, loc='lower right', labelspacing=0.25)
    save(f, 's25_fig')
    x, og = og_table(40)
    print('OG table, in-band residual [nm]:', np.round(np.sqrt(x)), 'mean OG:', np.round(og.mean(1), 3))


# ------------------------------------------------------------------------------------------------ loop
def fig_fix():
    """Fixed point OG <-> residual: loop residual out vs residual assumed for the OG, and the OG curves from OG = 1."""
    def loop_rms(og, s, phi):
        sp = spectra()
        L = C.Loop(sp, FS, DELTA, alias_var=alias_var(40, s), og=og, noise=noise0(40, phi) / og ** 2, r0=sp.r0 * SEE / s)
        return float(np.sqrt(L.bound('siso')['J'].sum()))
    lo = 1 * SUB
    f, ax1 = fig_mm(92, 50)
    xo, og_cal = og_table(40, 2.0)
    for s, c in ((1.0, TEAL), (1.5, PLUM), (2.0, ORANGE)):
        for phi, ls in ((PHI['mid'], '-'), (lo, '--')):
            og, h = np.ones(NM[40]), []
            for it in range(6):
                h.append(loop_rms(og, s, phi))
                if s == 2.0 and phi == lo and it < 3:
                    ax1.plot(np.arange(1, NM[40] + 1), og, lw=1.4, color=plt.cm.viridis(it / 2.6), label=f'iteration {it}', zorder=3)
                og = og_of(40, h[-1] ** 2, s)
            print(f'fixed point {s}", {phi / SUB:g} phot/ms/subap: residual per iteration', np.round(h, 2), 'mean OG', round(float(og.mean()), 3))
    for k, (r, g) in enumerate(zip(np.sqrt(xo), og_cal)):
        ax1.plot(np.arange(1, NM[40] + 1), g, color=GREY, lw=0.7, alpha=0.8, zorder=1,
                 label='calibrated' if k == 0 else None)
    ax1.set(xlabel='KL mode', ylabel='Optical gain', title='2″, ' + flux_tex(lo), xlim=(1, NM[40]))
    ax1.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.97), ncol=2, columnspacing=1.0)
    save(f, 's17_fix')


def iir6(loop, c2):
    """IIR2 times (1 + (p + q z^-1) / D_l(z)) per vibration line, D_l = the oscillator of the line (known f0, damping)."""
    D = []
    for (_, f0, z, _) in VIB:
        w, r = 2 * np.pi * f0 / FS, np.exp(-z * 2 * np.pi * f0 / FS)
        D.append(np.array([1, -2 * r * np.cos(w), r * r]))

    def make(x):
        b, a = x[:3], np.concatenate([[1.0], x[3:5]])
        for d, (p, q) in zip(D, x[5:].reshape(-1, 2)):
            b, a = np.convolve(b, d + [p, q, 0]), np.convolve(a, d)
        return C.Controller('iir6', b[None], a[None], [0])

    def cost(x):
        if np.any(np.abs(np.roots([1, x[3], x[4]])) >= 1):
            return 1e9
        c = make(x)
        CC = np.polynomial.polynomial.polyval(z1, c.b[0]) / np.polynomial.polynomial.polyval(z1, c.a[0])
        F = CC / (1 + CC * Pd)
        ch = np.zeros(max(len(c.a[0]) + len(den) - 1, len(c.b[0]) + len(num) - 1))
        for u in (np.convolve(c.a[0], den), np.convolve(c.b[0], num)):
            ch[:len(u)] += u
        if np.any(np.abs(np.roots(ch)) >= 1):
            return 1e9
        J = v0 + np.sum(wts * (Gam * np.abs(F) ** 2 * Sp - 2 * (F * Xi).real))
        return np.log(J) if np.isfinite(J) and J > 0 else 1e9
    z1, Pd, wts, Gam, Sp, Xi = (np.asarray(bk.n(x)).squeeze() for x in (loop.z1, loop.Pd, loop.wts, loop.Gam, loop.Sp[0], loop.Xi[0]))
    v0, num, den = float(loop.var_phi[0]), np.atleast_1d(np.asarray(loop.num, float)), np.atleast_1d(np.asarray(loop.den, float))
    print('iir6 check, numpy vs Loop.cost:', np.exp(cost(np.concatenate([c2.b[0][:3], c2.a[0][1:3], np.zeros(4)]))), c2.J[0])
    best = None
    import itertools
    per_line = [(sg * g, sg2) for g in (0.003, 0.03, 0.3) for sg in (1, -1) for sg2 in (1, -1)]
    for combo in itertools.product(per_line, repeat=len(D)):
        if True:
            x = np.concatenate([c2.b[0][:3], c2.a[0][1:3], np.concatenate([[g, -sg2 * g] for g, sg2 in combo])])
            for _ in range(2):
                r = minimize(cost, x, method='Nelder-Mead', options=dict(maxiter=2000, maxfev=2000, xatol=1e-9, fatol=1e-8, adaptive=True))
                x = r.x
            if best is None or r.fun < best.fun:
                best = r
    c = make(best.x)
    c.J = loop.cost(c)
    return c


def _tip(vib, kinds, name, filt=None, j=0, phi=PHI['mid'], record=True):
    d = design(40, phi)
    og = d['og']
    L = C.Loop(spectra(), FS, DELTA, alias_var=alias_var(40), og=og, noise=noise0(40, phi) / og ** 2, modes=[j],
               vibrations=VIB if vib else None)
    if filt is None:
        b = L.bound('siso', return_filter=True)
        c2 = L.optimize('iir2')
        filt = dict(leaky=L.optimize('leaky'), iir2=c2, iir3=L.optimize('iir3'), wiener=b)
        if vib and record:              # record=False: plot only (no IIR6 search, table untouched)
            filt['iir6'] = iir6(L, c2)
        res = {k: float(x['J'][0] if k == 'wiener' else x.J[0]) for k, x in filt.items()}
        print(f"mode {j + 1}, vib {vib}:", {k: round(v, 2) for k, v in res.items()}, 'nm^2')
        import json
        fj = f'{OUT}/ctrl_table.json'
        if record:
            tab = json.load(open(fj)) if os.path.exists(fj) else {}
            tab[f'KL{j + 1}' + ('_vib' if vib else '') + f'_{phi / SUB:.0f}'] = res
            json.dump(tab, open(fj, 'w'), indent=1)
    sp = spectra()
    nu, f = sp.nu, bk.n(L.w) * FS
    pp = sp.S['pp'][j].real
    fig, ax = fig_mm(134, 48, 1, 2)
    fine = np.geomspace(0.1, 500, 6000)
    turb = np.interp(fine, nu, pp)
    ax[0].fill_between(fine, turb, 1e-30, color='#D5D9DF', lw=0)
    if vib:
        v = bk.n(L._vib(bk.t(fine / FS)))[0] / FS
        ax[0].fill_between(fine, turb + v, turb, color=RED, alpha=0.45, lw=0)
    al = sp.S['aa'][j].real * L.s[0]
    ax[1].fill_between(nu, al, 1e-30, color='#F6D9C5', lw=0)
    ax[1].axhline(L.noise[0] / FS, color='#444444', ls=':', lw=1.2)
    psd_axes(ax[0], 'PSD [nm$^2$/Hz]', yl=(1e-9, 1e8))         # same limits for every mode (slides side by side)
    psd_axes(ax[1], yl=(1e-9, 1e1))
    tw = []
    for x, lab in zip(ax, ('|RTF|$^2$', '|NTF|$^2$')):
        y = x.twinx()
        tw.append(y)
        for k in kinds:
            F = filt[k]['F'] if k == 'wiener' else transfer(L, filt[k])
            T = F * L.Pd if 'NTF' in lab else 1 - F * L.Pd
            y.loglog(f[1:], bk.n(T.abs() ** 2)[0, 1:], color=CTRL[k], ls='--' if k == 'wiener' else '-', label=NAME[k],
                     zorder=4 if k == 'wiener' else 3)
        y.set(ylabel=lab, ylim=(1e-8, 1e2))
        y.grid(False)
    # one legend, right panel (left panel kept free for the vibration note)
    hs = [matplotlib.lines.Line2D([], [], color=CTRL[k], ls='--' if k == 'wiener' else '-', label=NAME[k]) for k in kinds]
    hs += [matplotlib.patches.Patch(color='#F6D9C5', label='aliasing'), matplotlib.lines.Line2D([], [], color='#444444', ls=':', lw=1.2, label='noise')]
    y.legend(handles=hs, loc='lower left', ncol=3, columnspacing=0.8, handlelength=1.3, handletextpad=0.4, fontsize=9,
             frameon=True, framealpha=0.9, edgecolor='none')
    ax[0].set_title('Disturbance and rejection')
    ax[1].set_title('Aliasing, noise and NTF')
    save(fig, name)
    return filt


def fig_tip():
    hi = PHI['hi']
    _tip(False, ('leaky', 'iir2', 'wiener'), 's27_fig', phi=hi)
    fl = _tip(True, ('leaky', 'iir2', 'wiener'), 's28_fig_noiir6', phi=hi)
    _tip(True, ('leaky', 'iir2', 'iir6', 'wiener'), 's28_fig', fl, phi=hi)
    _tip(False, ('leaky', 'iir2', 'wiener'), 's28_kl200', j=199)


def _moments(Sp, Xi, N, n):
    """lag moments r(tau), x(l) of half-grid spectra (Loop conventions)."""
    r = torch.fft.irfft(Sp, n=N)
    x = torch.fft.irfft(Xi.conj(), n=N)
    return r, x[..., :n]


def fir_bound(S, Xi, var, N, n):
    """Optimal causal n-tap filters on the channels: S[i][j] folded spectra of (y_i, y_j), common Xi. Returns J."""
    nc = len(S)
    i = torch.arange(n, device=Xi.device)
    G = torch.cat([torch.cat([_moments(S[a][b], Xi, N, n)[0][(i[None] - i[:, None]) % N] for b in range(nc)], 1) for a in range(nc)], 0)
    G = 0.5 * (G + G.T)
    x = _moments(S[0][0], Xi, N, n)[1].repeat(nc)
    return float(var - x @ torch.linalg.solve(G, x))


def fig_s43():
    d, j = design(40, PHI['mid']), 40
    L = d['loop']
    n = np.unique(np.geomspace(1, 300, 28).astype(int))
    J = [fir_bound([[L.Sp[j]]], L.Xi[j], L.var_phi[j], L.N, int(k)) for k in n]
    f, ax = fig_ax(1267, 817)
    ax.loglog(n, J, '-o', color=MB, ms=3, label='optimal causal F of order n')
    ax.axhline(d['J'][j], color=MB, ls='--', label='Wiener bound (n → ∞)')
    for k in ('iir2', 'leaky'):
        ax.axhline(L.optimize(k).J[j], color=CTRL[k], label=f'{NAME[k]} (optimised)')
    ax.set(xlabel='order n of F(z)', ylabel='$\\sigma^2_{loop}$ [nm$^2$]')
    ax.legend()
    save(f, 's43_fig')
    print('fir(300)/bound', J[-1] / d['J'][j])


def fig_s42():
    d, j = design(40, PHI['mid']), 40
    L = d['loop']
    f, ax = fig_mm(56, 70, 2, 1, height_ratios=(1.25, 1))
    w = bk.n(L.w) * FS
    ax[0].plot(w[1:], bk.n(L.Sp[j])[1:] / FS, color=MB, label='$S_p$: measured')
    ax[0].plot(w[1:], bk.n(L.Xi[j].abs())[1:] / FS, color=MO, label='|Ξ|: to predict')
    psd_axes(ax[0], '[nm$^2$/Hz]')
    ax[0].set_title('Folded spectra (KL 41)')
    ax[0].legend(loc='lower left')
    k = bk.n(torch.fft.irfft(L.Xi[j].conj() / C._cep_min_phase(L.Sp[j:j + 1], L.N)[0].conj(), n=L.N)) ** 2
    var = float(L.var_phi[j])
    l = np.arange(-15, 31)
    kk = k[l] / var
    ax[1].bar(l[l < 0], 100 * kk[l < 0], color='#BFC4CB', width=0.8, label='anti-causal: lost')
    ax[1].bar(l[l >= 0], 100 * kk[l >= 0], color=MB, width=0.8, label='causal: used')
    ax[1].axvline(-0.5, color='#444444', lw=0.8, ls='--')
    ax[1].set(xlabel='lag l [frames]', ylabel='$|k_l|^2/\\sigma_\\phi^2$ [%]', xlim=(-15.5, 30.5))
    ax[1].set_ylim(0, 100 * kk.max() * 1.45)
    ax[1].legend(loc='upper right', handlelength=1.0, fontsize=8.5)
    causal, allk = k[:L.N // 2].sum(), k.sum()
    print('s42: corrected / causality / noise [%]', [round(100 * x, 2) for x in (causal / var, (allk - causal) / var, (var - allk) / var)],
          'J*/var', 1 - causal / var, 'bound J/var', d['J'][j] / var)
    save(f, 's42_fig')


def all_modes(phi, kind, n=40, chunk=50):
    """Residual variance of EVERY mode (no interpolation) at the converged OG; cached on disk."""
    f = f'{OUT}/ctrl_{kind}_{n}x{n}_{NM[n]}modes_{phi:.2e}.npy'
    if not os.path.exists(f):
        if kind == 'wiener':
            J = design(n, phi)['J']
        else:
            og, J = design(n, phi, kind)['og'], []
            for i in range(0, NM[n], chunk):
                L = C.Loop(spectra(n), FS, DELTA, alias_var=alias_var(n), og=og, noise=noise0(n, phi) / og ** 2,
                           modes=np.arange(i, min(i + chunk, NM[n])))
                J.append(L.optimize(kind).J)
                del L
                torch.cuda.empty_cache()
            J = np.concatenate(J)
        np.save(f, J)
    J = np.load(f)
    print(f'  all modes, {phi:.1e} {kind}: {np.sqrt(J.sum()):.1f} nm', flush=True)
    return J


def fig_s32():
    phis, j = PHIS, np.arange(1, NM[40] + 1)
    kinds = ('wiener', 'iir3', 'iir2', 'leaky')
    R = {k: [all_modes(p, k) for p in phis] for k in kinds}
    f, ax = fig_mm(144, 56, 1, 2)
    for p in (PHI['hi'], SUB * 1.0):
        i = int(np.argmin(np.abs(phis / p - 1)))
        for k in kinds[::-1]:
            ax[0].loglog(j, np.sqrt(R[k][i]), color=CTRL[k], lw=1.3 if k == 'wiener' else 0.9, ls='--' if k == 'wiener' else '-',
                         label=NAME[k] if p == PHI['hi'] else None, zorder=4 if k == 'wiener' else 3)
        ax[0].text(6, np.sqrt(R['wiener'][i][5]), f'{p / SUB:.0f}', fontsize=8.5, color='#222222', ha='center', va='center', zorder=6,
                   bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9))
    ax[0].set(xlabel='KL mode', ylabel='$\\sigma_{loop}$ per mode [nm]', xlim=(1, NM[40]), ylim=(0.5, 80), title='phot/ms/subap: 1000, 1')
    ax[0].set_yticks([1, 2, 5, 10, 20, 50], ['1', '2', '5', '10', '20', '50'])
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].legend(loc='upper right', ncol=2)
    for k, m in (('wiener', 'o'), ('iir3', 'D'), ('iir2', 's'), ('leaky', '^')):
        ax[1].semilogx(phis / SUB, [np.sqrt(J.sum()) for J in R[k]], '-' + m, ms=4, color=CTRL[k], label=NAME[k])
        print(k, 'sigma_loop at', [round(p / SUB) for p in phis], np.round([np.sqrt(J.sum()) for J in R[k]], 1))
    ax[1].set(xlabel='Flux [phot/ms/subap]', ylabel='$\\sigma_{loop}$ [nm rms]')
    ax[1].set_ylim(bottom=0)
    ax[1].legend()
    save(f, 's32_fig')


def fig_s29():
    d, j = design(40, PHI['lo']), 40
    L, og = d['loop'], d['og']
    r = np.array([0.5, 0.75, 1, 1.5, 2, 3, 5, 10])
    J, J2 = [], []
    for x in r:
        for ns, out in ((L.noise.copy() / (1 + 1 / x ** 2), J), (L.noise.copy() * x ** 2, J2)):
            out.append(C.Loop(spectra(), FS, DELTA, alias_var=alias_var(40), og=og, noise=ns, modes=[j]).bound('siso')['J'][0])
    f, ax = fig_mm(66, 44)
    ax.semilogx(r, J2, '-o', ms=4, color=GREY, mfc='w', label='WFS 2 alone')
    ax.semilogx(r, J, '-o', ms=4, color=ORANGE, label='WFS 1 + WFS 2, fused')
    ax.axhline(d['J'][j], color=NAVY, label='WFS 1 alone')
    ax.set(xlabel='$\\sigma_2/\\sigma_1$', ylabel='$\\sigma^2_{loop}$ [nm$^2$] (Wiener)', title='KL 41, ' + flux_tex(PHI['lo']))
    ax.set_xticks([0.5, 1, 2, 5, 10], ['0.5', '1', '2', '5', '10'])
    ax.set_ylim(top=2.6 * d['J'][j])
    hh, ll = ax.get_legend_handles_labels()
    order = [ll.index(k) for k in ('WFS 2 alone', 'WFS 1 alone')] + [i for i, k in enumerate(ll) if k not in ('WFS 2 alone', 'WFS 1 alone')]
    ax.legend([hh[i] for i in order], [ll[i] for i in order], loc='upper left', fontsize=8.5, handlelength=1.4,
              borderaxespad=0.2, labelspacing=0.25)
    save(f, 's29_fig')


@lru_cache(None)
def _cross(n2, j=41):
    """Aliasing spectra (40x40, n2 x n2, cross), Hz grid, unit-OG model rescaled to the simulated power (without 1/og^2).
    10x10: in the combined system the 40x40 corrects modes 1-350, so its map is made blind to them too (*_dm350_* power)."""
    a, nu = A.atmosphere(EK.YML, SEE), spectra().nu.astype(float)
    m2 = aliasing_map(n2, j)
    if n2 == 10:
        K = basis()[0][:NM[40]]
        m2 = m2 - (m2 @ K.T / K.shape[1]) @ K
        v2 = cal('aliasing', f'pyr{RMOD:.1f}_10x10_54modes_dm350_s{SEE:.1f}_aliasing.fits')[j - 1] ** 2
    else:
        v2 = alias_var(n2)[j - 1]
    S = diag(np.stack([aliasing_map(40, j), m2]), a, nu, nch=2)[:, :, 0]
    dn = nu[1] - nu[0]
    s = [v / ((2 * S[i, i].real.sum() - S[i, i, 0].real) * dn) for i, v in ((0, alias_var(40)[j - 1]), (1, v2))]
    return nu, S[0, 0].real * s[0], S[1, 1].real * s[1], S[0, 1] * np.sqrt(s[0] * s[1])


def _fold(nu, S, L):
    out = 0
    St = bk.t(S, bk.C128)
    for n in range(-L._nfold(), L._nfold() + 1):
        f = L.w + n
        v = C._interp(St[None], nu[1] - nu[0], f.abs() * FS)[0] * FS
        out = out + torch.sinc(f) ** 2 * torch.where(f < 0, v.conj(), v)
    return out


def fig_s30():
    import saeb_multi as MU
    j, p = 41, PHI['hi']
    d40 = design(40, p)
    o1 = d40['og'][j - 1]
    f, ax = fig_mm(88, 66, 2, 2, sharex=True, height_ratios=(1.7, 1))
    for k, (n2, c2) in enumerate(((20, MO), (10, MO))):
        nu, a1, a2, a12 = _cross(n2, j)
        o2 = design(20, p)['og'][j - 1] if n2 == 20 else MU.og10(RMOD, d40['rms'] ** 2)[j - 1]
        S1, S2 = a1 / o1 ** 2 + noise0(40, p)[j - 1] / o1 ** 2 / FS, a2 / o2 ** 2 + noise0(n2, p)[j - 1] / o2 ** 2 / FS
        X = a12 / o1 / o2
        den = (S1 + S2 - 2 * X.real)
        Sf, w1, w2 = (S1 * S2 - np.abs(X) ** 2) / den, ((S2 - X) / den).real, ((S1 - X) / den).real
        dn = nu[1] - nu[0]
        rho = float((X.real.sum() * 2 - X[0].real) * dn * o1 * o2 /
                    np.sqrt((2 * a1.sum() - a1[0]) * dn * (2 * a2.sum() - a2[0]) * dn))
        print(f'KL {j}, 40x40 + {n2}x{n2}: aliasing correlation {rho:.3f}, OG {o1:.2f} / {o2:.2f}')
        x = ax[0, k]
        x.plot(nu, S1, color=NAVY, label='40×40: aliasing + noise')
        x.plot(nu, S2, color=c2, label='second WFS: aliasing + noise')
        x.plot(nu, X.real, ':', color=GREY, lw=1.6, label='Re $S_{a,12}$: common aliasing')
        x.plot(nu, Sf, color=MP, lw=1.8, label='fused $S_f$')
        psd_axes(x, 'PSD [nm$^2$/Hz]' if k == 0 else None, yl=(1e-7, 1e-1))
        x.set(xlabel='', title=f'40×40 + {n2}×{n2}:  ρ = {rho:.2f}')
        ax[1, k].plot(nu, w1, color=NAVY)
        ax[1, k].plot(nu, w2, color=c2)
        ax[1, k].set(xlabel='Frequency [Hz]', ylabel='weight' if k == 0 else None, ylim=(-0.1, 1.1))
    f.suptitle(f'KL {j}, ' + flux_tex(p), fontsize=11)
    f.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=2, fontsize=9, columnspacing=1.2)
    save(f, 's30_fig')


# ------------------------------------------------------------------------------------------------ image
PAD = 4


@lru_cache(None)
def halos(nmc=400):
    """|FT mode|^2 [contrast per nm^2], radial profiles, and the fitting halo [contrast] from Monte Carlo screens."""
    modes, mask = basis()
    n, a = mask.shape[0], A.atmosphere(EK.YML, SEE)
    k2 = (2 * np.pi / 750) ** 2
    idx = bk.t(np.flatnonzero(mask))

    def ft2(x):
        g = torch.zeros((len(x), n * n), device=bk.DEV)
        g[:, idx] = x
        F = torch.fft.fft2(g.reshape(-1, n, n), s=(PAD * n, PAD * n)).abs() ** 2 / mask.sum() ** 2
        return torch.fft.fftshift(F, dim=(1, 2))
    y, x = np.indices((PAD * n, PAD * n)) - PAD * n // 2
    ir = np.round(np.hypot(x, y)).astype(int)
    nb = 30 * PAD
    cnt = np.bincount(ir.ravel())[:nb]
    prof = lambda I: np.bincount(ir.ravel(), I.ravel())[:nb] / cnt
    M = bk.t(modes[:NM[40]].astype(np.float32))
    H = np.concatenate([bk.n(ft2(m)) for m in M.split(25)]) * k2
    fit, var = 0, 0
    for ph in screens(a, mask, nmc // 2):
        ph = ph - (ph @ M.T / len(idx)) @ M
        var += float((ph ** 2).mean())
        fit = fit + ft2(ph).sum(0)
    print(f'fitting halo: {np.sqrt(var / (nmc // 2)):.1f} nm')
    fit = bk.n(fit) / (2 * (nmc // 2)) * k2
    dl = bk.n(ft2(torch.ones((1, len(idx)), device=bk.DEV)))[0]
    return H, fit, dl, prof, np.arange(nb) / PAD


def fig_s19():
    d = design(40, PHI['mid'])
    H, fit, dl, prof, r = halos()
    lam = spectra().var('pp')
    f, ax = fig_mm(35, 29, ppi=560)
    j = np.arange(1, NM[40] + 1)
    ax.loglog(j, lam, color=GREY, label='open loop')
    ax.loglog(j, d['J'], color=NAVY, label='closed loop')
    ax.set(xlabel='KL mode j', ylabel='[nm$^2$]', xlim=(1, NM[40]), xticks=(1, 10, 100), yticks=(1e-1, 1e1, 1e3, 1e5))
    ax.legend(loc='upper right', fontsize=8.5, handlelength=1.2, borderaxespad=0.2)
    save(f, 's19_Picture8')
    halo = np.tensordot(d['J'], H, 1) + fit
    ift = lambda I: np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(I))).real * I.size
    otf, B = ift(dl), ift(halo)
    B = np.where(otf > 1e-3 * otf.max(), B / np.maximum(otf, 1e-3 * otf.max()), 0)
    s2 = B.max()
    psf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(otf * np.exp(-(s2 - B))))).real / otf.size
    S = np.exp(-s2)
    coro = psf - S * dl
    print(f'Strehl {psf.max():.2f}, residual {np.sqrt(s2) * 750 / 2 / np.pi:.1f} nm')
    c, w = halo.shape[0] // 2, 20 * PAD
    cut = lambda I: np.log10(np.maximum(I[c - w:c + w + 1, c - w:c + w + 1], 1e-12))
    for I, nm, t, v, lab in ((halo, 's19_Picture13', 'Residual phase PSD', (-5.5, -3), 'log$_{10}$ Φ$_{res}$/A'),
                             (psf, 's20_Picture8', f'Long-exposure PSF (Strehl {psf.max():.2f})', (-6, 0), 'log$_{10}$ (DL peak)'),
                             (coro, 's20_Picture14', 'Perfect coronagraph', (-6, 0), 'log$_{10}$ (DL peak)')):
        f, ax = fig_mm(33, 29, ppi=560)
        im = ax.imshow(cut(I), cmap='turbo', vmin=v[0], vmax=v[1], extent=(-20.1, 20.1, -20.1, 20.1), origin='lower')
        ax.set(xlabel='λ/D', xticks=(-20, 0, 20), yticks=(-20, 0, 20))
        ax.grid(False)
        f.colorbar(im, ax=ax, shrink=0.9, ticks=np.arange(int(np.ceil(v[0])), v[1] + 0.01))
        save(f, nm)


def terms(d):
    """lag, aliasing, noise variances per mode of the Wiener design."""
    og, F = d['og'], d['F']
    L0 = C.Loop(spectra(), FS, DELTA, alias_scale=0.0)
    La = C.Loop(spectra(), FS, DELTA, alias_var=alias_var(40), og=og)
    lag, al = bk.n(L0.cost_F(F)), bk.n(La.cost_F(F))
    return lag, al - lag, d['J'] - al


def ctrl_terms(phi, kind, chunk=50):
    """lag and aliasing + noise per mode [nm^2] of the optimised fixed controller (re-optimised, cached)."""
    f = f'{OUT}/terms_{kind}_40x40_{NM[40]}modes_{phi:.2e}.npy'
    if not os.path.exists(f):
        og, out = design(40, phi, kind)['og'], []
        for i in range(0, NM[40], chunk):
            m = np.arange(i, min(i + chunk, NM[40]))
            L = C.Loop(spectra(), FS, DELTA, alias_var=alias_var(40), og=og, noise=noise0(40, phi) / og ** 2, modes=m)
            c = L.optimize(kind)
            lag = C.Loop(spectra(), FS, DELTA, alias_scale=0.0, modes=m).cost(c)
            out.append(np.stack([lag, L.cost(c) - lag]))
            del L
            torch.cuda.empty_cache()
        np.save(f, np.concatenate(out, 1))
    T = np.load(f)
    print(f'  terms {kind} {phi / SUB:g} phot/ms/subap: lag {np.sqrt(T[0].sum()):.1f}, alias + noise {np.sqrt(T[1].sum()):.1f} nm', flush=True)
    return T


def _contrast_axes(x, r, title):
    x.set(xlabel='Separation [λ/D]', xlim=(0.5, 24), ylim=(1e-8, 1e-1), title=title)


def _coro(halo, dl):
    """perfect-coronagraph long-exposure image of a residual phase PSD halo [contrast per pixel units of halos()]."""
    ift = lambda I: np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(I))).real * I.size
    otf, B = ift(dl), ift(halo)
    B = np.where(otf > 1e-3 * otf.max(), B / np.maximum(otf, 1e-3 * otf.max()), 0)
    s2 = B.max()
    psf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(otf * np.exp(-(s2 - B))))).real / otf.size
    return psf - np.exp(-s2) * dl


def coro_image(J):
    """2-D raw contrast (perfect coronagraph) of the per-mode residual J [nm^2] + fitting, as in fig_s19."""
    H, fit, dl, prof, r = halos()
    halo = np.tensordot(J, H, 1) + fit
    ift = lambda I: np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(I))).real * I.size
    otf, B = ift(dl), ift(halo)
    B = np.where(otf > 1e-3 * otf.max(), B / np.maximum(otf, 1e-3 * otf.max()), 0)
    s2 = B.max()
    psf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(otf * np.exp(-(s2 - B))))).real / otf.size
    return psf - np.exp(-s2) * dl


def _multi_sel(g, m=2, rm=0):
    return int(np.flatnonzero(g['ms'] == m)[0]), int(np.flatnonzero(g['rms'] == rm)[0])


def fig_s33():
    """error terms, controllers, fusion vs cascade (raw contrast, perfect coronagraph), coronagraphic images."""
    import saeb_multi as MU
    H, fit, dl, prof, r = halos()
    P = np.array([prof(h) for h in H])
    pf = prof(fit)
    print('fitting contrast at 1, 2, 3, 5, 8, 10, 12 lambda/D:', ['%.1e' % np.interp(x, r, pf) for x in (1, 2, 3, 5, 8, 10, 12)])
    fl = (PHI['hi'], PHI['lo'])
    # error terms
    f, ax = fig_mm(124, 56, 1, 2, sharey=True)
    for x, p in zip(ax, fl):
        d = design(40, p)
        t = terms(d)
        print(f'{p / SUB:g} phot/ms/subap: lag, aliasing, noise', [round(float(np.sqrt(v.sum())), 1) for v in t], 'nm')
        # exact long-exposure PSF (perfect coronagraph) of the total and of each term ALONE (not additive)
        exact = lambda J, kf: prof(_coro(np.tensordot(J, H, 1) + kf * fit, dl))
        z = np.zeros_like(d['J'])
        x.semilogy(r, exact(d['J'], 1.0), color=MB, lw=2, label='total (Wiener)')
        x.semilogy(r, exact(z, 1.0), '--', color=MR, lw=1.8, label='fitting', zorder=5)
        for v, c, lab in zip(t, (MO, MY, MP), ('lag', 'aliasing', 'noise')):
            x.semilogy(r, exact(v, 0.0), color=c, label=lab)
        _contrast_axes(x, r, flux_tex(p))
        x.set_ylim(1e-8, 1e-1)
        x.legend(ncol=2, loc='upper right')
    ax[0].set_ylabel('Raw contrast (perfect coronagraph)')
    save(f, 's33_terms')
    # controllers: what differs is the split lag / (aliasing + noise)
    f, ax = fig_mm(124, 56, 1, 2, sharey=True)
    for x, p in zip(ax, fl):
        d = design(40, p)
        lag, al, no = terms(d)
        T = dict(wiener=np.stack([lag, al + no]), iir2=ctrl_terms(p, 'iir2'), leaky=ctrl_terms(p, 'leaky'))
        for k in ('leaky', 'iir2', 'wiener'):
            c = CTRL[k]
            x.semilogy(r, prof(_coro(np.tensordot(T[k].sum(0), H, 1) + fit, dl)), color=c, lw=2 if k == 'wiener' else 1.5)
            x.semilogy(r, prof(_coro(np.tensordot(T[k][0], H, 1), dl)), '--', color=c, lw=1)     # lag alone, long-exposure
        h1 = [matplotlib.lines.Line2D([], [], color=CTRL[k], lw=1.8, label=NAME[k]) for k in ('leaky', 'iir2', 'wiener')]
        h2 = [matplotlib.lines.Line2D([], [], color=GREY, ls=ls, lw=lw, label=lab)
              for ls, lw, lab in (('-', 1.5, 'total'), ('--', 1, 'lag alone'))]
        x.add_artist(x.legend(handles=h1, loc='upper right', bbox_to_anchor=(1.0, 1.0)))
        x.legend(handles=h2, loc='upper right', bbox_to_anchor=(0.72, 1.0))
        x.set(xlabel='Separation [λ/D]', xlim=(0.5, 15), ylim=(2e-6, 1e-1), title=flux_tex(p))
    ax[0].set_ylabel('Raw contrast (perfect coronagraph)')
    save(f, 's33_ctrl')
    # fusion vs cascade: 10x10 at 2 kHz, rMod 0, each WFS with the full flux
    g = MU.grid()
    a_, b_ = _multi_sel(g)
    sg = MU.split()
    f, ax = fig_mm(144, 48, 1, 2, sharey=True)
    for x, p in zip(ax, (PHI['hi'], PHI['mid'])):
        i = int(np.argmin(np.abs(g['phis'] / p - 1)))
        x.semilogy(r, g['J40'][i] @ P + pf, color=NAVY, lw=1.6, label='single')
        x.semilogy(r, sg['J2'][i] @ P + pf, '--', color=NAVY, lw=1.3, alpha=0.55, label='single, 2× flux')
        x.semilogy(r, g['Jc'][i, a_, b_] @ P + pf, color=PLUM, lw=1.6, label='cascade')
        x.semilogy(r, g['Jf'][i, a_, b_] @ P + pf, color=ORANGE, lw=1.6, label='fusion')
        print(f'{p / SUB:g}: single / single 2x / cascade / fusion', [round(float(np.sqrt(J.sum())), 1) for J in (g['J40'][i], sg['J2'][i], g['Jc'][i, a_, b_], g['Jf'][i, a_, b_])])
        _contrast_axes(x, r, flux_tex(p))
        x.set_ylim(1e-5, 1e-1)
    ax[0].set_ylabel('Raw contrast (perfect coronagraph)')
    f.legend(*ax[0].get_legend_handles_labels(), loc='outside right center')
    save(f, 's33_multi')
    # backup: the three coronagraphic images at 10 phot/ms/subap
    i = int(np.argmin(np.abs(g['phis'] / PHI['lo'] - 1)))
    f, ax = fig_mm(144, 54, 1, 3)
    c, w = H.shape[1] // 2, 16 * PAD
    for x, J, t in zip(ax, (g['J40'][i], g['Jc'][i, a_, b_], g['Jf'][i, a_, b_]), ('single', 'cascade', 'fusion')):
        I = coro_image(J)[c - w:c + w + 1, c - w:c + w + 1]
        im = x.imshow(np.log10(np.maximum(I, 1e-12)), cmap='turbo', vmin=-5, vmax=-2.3, extent=(-16.1, 16.1, -16.1, 16.1), origin='lower')
        x.set(title=f'{t}: {np.sqrt(J.sum()):.0f} nm', xlabel='λ/D', xticks=(-15, -10, -5, 0, 5, 10, 15), yticks=(-15, -10, -5, 0, 5, 10, 15))
        x.grid(False)
    ax[0].set_ylabel('λ/D')
    f.colorbar(im, ax=ax, label='log$_{10}$ raw contrast', shrink=0.85)
    save(f, 's33_coro')


def fig_s31():
    """40x40 (1 kHz) + 10x10 (2 kHz, rMod 0) fused: each WFS with the full flux, or the flux split optimally."""
    import saeb_multi as MU
    g, sg = MU.grid(), MU.split()
    a_, b_ = int(np.flatnonzero(g['ms'] == 2)[0]), int(np.flatnonzero(g['rms'] == 0)[0])
    x = g['phis'] / SUB
    r = lambda J: np.sqrt(J.sum(-1))
    t40, t2, tf = r(g['J40']), r(sg['J2']), r(g['Jf'][:, a_, b_])
    ts = r(sg['Js'])
    k = ts.argmin(1)
    f, ax = fig_mm(110, 41, 1, 2)
    ax[0].semilogx(x, t40, '-o', ms=4, color=NAVY, label='40×40 alone')
    ax[0].semilogx(x, t2, '--', color=NAVY, label='40×40 alone, 2× flux')
    ax[0].semilogx(x, tf, '-s', ms=4, color=ORANGE, label='fused, each WFS full flux')
    ax[0].semilogx(x, ts.min(1), '-D', ms=4, color=PLUM, label='fused, flux split')
    ax[0].set(xlabel='Flux [phot/ms/subap]', ylabel='$\\sigma_{loop}$ [nm rms]', ylim=(0, None))
    ax[0].legend(loc='upper right')
    for nm_, v in (('40 alone', t40), ('40 2x', t2), ('fused full', tf), ('fused split', ts.min(1))):
        print(f'{nm_:12s}', np.round(v, 1), 'gain vs 40 alone', np.round(1 - v / t40, 3))
    print('best 10x10 share', sg['U'][k])
    i = int(np.argmin(np.abs(g['phis'] / PHI['lo'] - 1)))
    j = np.arange(1, NM[40] + 1)
    ax[1].loglog(j, np.sqrt(g['J40'][i]), color=NAVY, lw=1, label='40×40 alone')
    ax[1].loglog(j, np.sqrt(sg['J2'][i]), '--', color=NAVY, lw=1, alpha=0.55, label='40×40 alone, 2× flux')
    ax[1].loglog(j, np.sqrt(g['Jf'][i, a_, b_]), color=ORANGE, lw=1, label='fused, full flux')
    ax[1].loglog(j, np.sqrt(sg['Js'][i, k[i]]), color=PLUM, lw=1, label=f'fused, split ({100 * sg["U"][k[i]]:.0f}% to 10×10)')
    ax[1].set(xlabel='KL mode', ylabel='$\\sigma_{loop}$ per mode [nm]', xlim=(1, NM[40]), title=flux_tex(PHI['lo']))
    ax[1].set_yticks([1, 2, 3, 5, 10, 20], ['1', '2', '3', '5', '10', '20'])
    ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_ylim(0.6, None)
    ax[1].legend(loc='lower left', fontsize=8, handlelength=1.4, labelspacing=0.25)
    save(f, 's31_fig')


def fig_s33_int():
    """backup of s33_multi with fixed controllers: 40x40 alone with an optimised pure integrator, cascade with
    integrators in both stages (10x10 at 2 kHz, rMod 0), 40x40 alone with IIR2."""
    import saeb_multi as MU
    H, fit, dl, prof, r = halos()
    P = np.array([prof(h) for h in H])
    pf = prof(fit)
    f, ax = fig_mm(144, 48, 1, 2, sharey=True)
    for x, p in zip(ax, (PHI['hi'], PHI['lo'])):
        J40, Jc = MU.cascade_ctrl(p, 'int')
        J2 = ctrl_terms(p, 'iir2').sum(0)
        x.semilogy(r, J40 @ P + pf, color=NAVY, lw=1.6, label='single, integrator')
        x.semilogy(r, Jc @ P + pf, color=PLUM, lw=1.6, label='cascade, integrators')
        x.semilogy(r, J2 @ P + pf, color=CTRL['iir2'], lw=1.6, label='single, IIR2')
        print(f'{p / SUB:g}: single int / cascade int / single iir2', [round(float(np.sqrt(J.sum())), 1) for J in (J40, Jc, J2)])
        _contrast_axes(x, r, flux_tex(p))
        x.set_ylim(1e-5, 1e-1)
    ax[0].set_ylabel('Raw contrast (perfect coronagraph)')
    f.legend(*ax[0].get_legend_handles_labels(), loc='outside right center')
    save(f, 's33_multi_int')


def fig_concl():
    """Conclusions: raw contrast of leaky vs IIR2 at 1.5", 100 phot/ms/subap, budget (exact PSF) and E2E (slope null)."""
    f, ax = fig_mm(68, 34)
    for case, k in (('leaky_sn', 'leaky'), ('iir2m_sn', 'iir2')):
        d = np.load(f'{OUT}/e2e/{case}/profiles.npz')
        ax.semilogy(d['rE'], d['cE'], color=CTRL[k], lw=1.6, label=f'{NAME[k]}, E2E')
        ax.semilogy(d['r'], d['exact'], '--', color=CTRL[k], lw=1.2, label=f'{NAME[k]}, budget')
        print(case, 'loop residual budget', round(float(np.sqrt(d['J'].sum())), 1), 'nm')
    ax.set(xlabel='Separation [λ/D]', ylabel='Raw contrast', xlim=(0.5, 20), ylim=(3e-5, 1e-1), title='1.5″, 100 phot/ms/subap')
    ax.legend(loc='upper right', ncol=2, fontsize=8, columnspacing=0.8, handlelength=1.6)
    save(f, 's_concl_ctrl')


def dm_plant(f0=2000.0, zeta=0.2, n=12, os_=2000):
    """Discrete plant taps p_m (m = 0..n-1): ZOH command -> 2nd-order DM (f0, zeta) -> frame-integrating WFS, total
    2-frame delay (p = delta_{m,2} without dynamics)."""
    from scipy.signal import lsim, lti
    T = 1 / FS
    t = np.arange(n * os_) * T / os_
    w = 2 * np.pi * f0
    u = (t < T).astype(float)
    y = lsim(lti([w * w], [1, 2 * zeta * w, w * w]), u, t)[1] if f0 else u
    y = np.concatenate([np.zeros(os_), y[:-os_]])                    # one frame of read-out delay
    return np.array([y[(m - 1) * os_:m * os_].mean() if m else 0.0 for m in range(n)])


def fig_persp():
    """Perspectives: continuous |RTF|^2 = |1 - G(f) F(e^{2 pi i f T})|^2 of the same integrator (gain 0.5, 1 kHz, 2-frame
    delay) with a pure delay and with a lightly damped DM (zeta 0.01); G = WFS frame average x read-out frame x ZOH x DM,
    F = C / (1 + C P) with P the sampled plant. 1 kHz resonance: averaged out by the WFS frame (sampled loop unchanged,
    the DM rings); 600-800 Hz make this loop unstable; 1.1 kHz aliases to 100 Hz."""
    T, g = 1 / FS, 0.5
    fr = np.linspace(0.5, 2 * FS, 8000)
    z1 = np.exp(-2j * np.pi * fr * T)
    Cz = g / (1 - z1)
    f, ax = fig_mm(60, 34)
    for (f0, lab, c, lw) in ((0, 'pure delay', MB, 1.8), (1100.0, 'DM: 1.1 kHz, ζ = 0.01', MO, 1.1)):
        p = dm_plant(f0, 0.01, n=400) if f0 else np.eye(400)[2]
        ch = g * p.astype(complex)                                    # (1 - z^-1) + g P(z): coefficients of z^-m
        ch[:2] += [1, -1]
        P = np.polynomial.polynomial.polyval(z1, p)
        w, x = 2 * np.pi * f0, 2j * np.pi * fr
        H = w * w / (x * x + 2 * 0.01 * w * x + w * w) if f0 else 1.0
        G = (np.sinc(fr * T) * np.exp(-1j * np.pi * fr * T)) ** 2 * np.exp(-2j * np.pi * fr * T) * H
        R = np.abs(1 - G * Cz / (1 + Cz * P)) ** 2
        print(lab, 'max closed-loop pole |z|', round(float(np.abs(np.roots(ch)).max()), 3), 'peak |RTF|^2', round(float(R.max()), 2),
              'at', round(float(fr[R.argmax()])), 'Hz')
        ax.plot(fr, R, color=c, lw=lw, label=lab)
    ax.axvline(FS / 2, color=GREY, lw=0.8, ls=(0, (4, 3)))
    ax.text(FS / 2 * 1.03, 11, 'Nyquist', color=GREY, fontsize=8, va='top')
    ax.set(xlabel='Frequency [Hz]', ylabel='|RTF|$^2$', xlim=(0, 2 * FS), ylim=(0, 12), title=f'Integrator, gain {g}')
    ax.legend(loc='upper right', fontsize=8.5)
    save(f, 's_persp_rtf')


if __name__ == '__main__':
    F = {k[4:]: v for k, v in globals().items() if k.startswith('fig_') and k != 'fig_ax'}
    for k in (sys.argv[1:] or F):
        F[k]()
