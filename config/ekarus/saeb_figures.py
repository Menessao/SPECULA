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
import _backend as bk
import ao_spectra as A
import ao_control as C

OUT = '/raid1/mmenessini/results/ekarus/saeb'
CAL = A.ROOT
FS, DELTA, RON, SEE, RMOD = 1000.0, 2.0, 0.4 ** 2, 1.5, 5.0
NM = {40: 350, 20: 220}
PHI = {'hi': 1e6, 'mid': 1e5, 'lo': 1e4}                  # detected photons per ms on the whole detector
LEVELS = ((0.995, 0.5), (0.99, 0.4), (0.9, 0.2), (0.8, 0.0))
VIB = [(0, 15.0, 0.01, 20.0 ** 2), (0, 45.0, 0.01, 10.0 ** 2)]   # illustrative: mode, f0, damping, variance [nm^2]
NAVY, TEAL, ORANGE, PLUM, LEAF, GREY, RED = '#1F3A5F', '#1497A3', '#E07A2F', '#8B6BB8', '#3E9B5A', '#6B7280', '#C8385A'
SEQ = (TEAL, ORANGE, PLUM, LEAF)
CTRL = dict(leaky=LEAF, iir2=PLUM, iir6=RED, wiener='k')
NAME = dict(leaky='leaky', iir2='IIR2', iir6='IIR6', wiener='Wiener')
plt.rcParams.update({
    'font.family': 'Nimbus Sans', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Nimbus Sans',
    'mathtext.it': 'Nimbus Sans:italic', 'mathtext.bf': 'Nimbus Sans:bold', 'font.size': 11, 'axes.titlesize': 11,
    'legend.fontsize': 9.5, 'legend.frameon': False, 'lines.linewidth': 1.2, 'axes.linewidth': 0.7, 'axes.edgecolor': GREY,
    'xtick.color': '#444444', 'ytick.color': '#444444', 'grid.color': '#E3E6EA', 'grid.linewidth': 0.6, 'axes.grid': True,
    'axes.axisbelow': True, 'savefig.dpi': 300, 'figure.constrained_layout.use': True})


def fig_ax(wpx, hpx, *a, **k):
    return plt.subplots(*a, figsize=(wpx / 300, hpx / 300), **k)


def save(f, name):
    f.savefig(f'{OUT}/img/{name}.png')
    plt.close(f)
    torch.cuda.empty_cache()
    print('saved', name, flush=True)


def flux_tex(x):
    e = int(np.floor(np.log10(x) + 1e-9))
    m = x / 10 ** e
    return (f'$10^{{{e}}}$' if abs(m - 1) < 1e-6 else f'${m:g}\\times10^{{{e}}}$') + ' phot/ms'


# ------------------------------------------------------------------------------------------------ data
cal = lambda *p: fits.getdata(os.path.join(CAL, *p)).astype(float)


@lru_cache(None)
def basis():
    return A.load_basis()


@lru_cache(None)
def spectra(n=40):
    f = f'{OUT}/spectra_{n}_{NM[n]}modes.fits'
    if os.path.exists(f):
        return A.ModalSpectra.load(f)
    sp = A.ekarus(n, RMOD, SEE, n_modes=NM[n], n_block=50 if n == 40 else 1)
    sp.save(f)
    return sp


def tag(n, s=SEE, rm=RMOD):
    return f'pyr{rm:.1f}_{n}x{n}_{NM[n]}modes_s{s:.1f}'


def inpupil(n, s=SEE, rm=RMOD):
    fr, ind = cal('aliasing', tag(n, s, rm) + '_frame_null.fits'), fits.getdata(f'{CAL}/pupils/pyr_pupdata_{n}x{n}.fits', 1)
    if n != 40:                     # the pixel grid of the 20x20 indices does not matter at rMod 5: same optics as 40x40
        return inpupil(40, s, rm)
    return fr.ravel()[ind[ind >= 0].astype(int)].sum() / fr.sum()


@lru_cache(None)
def npix(n):
    return int((fits.getdata(f'{CAL}/pupils/pyr_pupdata_{n}x{n}.fits', 1) >= 0).sum())


@lru_cache(None)
def noise0(n, phi, ron=RON):
    """Per-mode noise variance [nm^2 per frame] at unit optical gain; phi: detected phot/ms, all the detector."""
    R2 = fits.getdata(f'{CAL}/rec/pyr{RMOD:.1f}_{n}x{n}_{NM[n]}modes.fits', 1).astype(float) ** 2
    ph, fl = cal('aliasing', tag(n) + '_slopes_null.fits'), phi / FS * 1000 * inpupil(n) / npix(n)
    return R2 @ ph / fl + R2.sum(1) * ron / fl ** 2


@lru_cache(None)
def alias_var(n, s=SEE):
    return cal('aliasing', tag(n, s) + '_aliasing.fits') ** 2


def og_file(n, s, c, kind='og'):
    t = f'pyr{RMOD:.1f}_{n}x{n}_s{s:.1f}_{NM[n]}modes_c{c[0]:.3f}-{c[1]:.3f}_{kind}_pl.fits'
    for f in (f'{OUT}/og350/{t}', f"{CAL}/{'optgains' if kind == 'og' else 'pcim'}/{t}"):
        if os.path.exists(f):
            return f
    raise FileNotFoundError(t)


def corr_profile(c, N, Nm=443):
    from specula.mmlib.utils import radial_order
    mo = radial_order(Nm) + 1
    cc = 1 - np.linspace(1 - c[0], 1 - c[1], mo - 2)
    return np.hstack([np.repeat(cc[i - 2], i) for i in range(2, mo)])[:N]


@lru_cache(None)
def og_table(n, s=SEE):
    """in-band residual variance [nm^2] and OG of the calibrated profiles, sorted by residual."""
    lam = spectra(n).var('pp') * (s / SEE) ** (5 / 3)
    r2 = np.array([np.sum((1 - corr_profile(c, NM[n])) ** 2 * lam) for c in LEVELS])
    og = np.array([fits.getdata(og_file(n, s, c))[:NM[n]] for c in LEVELS], float)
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
    a = A.atmosphere(A.YML, SEE)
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
    a = A.atmosphere(A.YML, SEE)
    h = np.array(a['h']) / 1e3
    f, ax = fig_ax(1316, 817)
    ax.plot(a['frac'], h, '-o', color=NAVY, ms=4)
    ax.set(xlabel='$C_n^2$ fraction', ylabel='Altitude [km]', xlim=(0, 0.65), ylim=(-0.4, 17.5))
    ax.xaxis.label.set_color(NAVY)
    b = ax.twiny()
    b.plot(a['v'], h, '-o', color=ORANGE, ms=4)
    b.set(xlabel='Wind speed [m/s]', xlim=(0, 39))
    b.xaxis.label.set_color(ORANGE)
    b.grid(False)
    save(f, 's05_fig')


def fig_s11():
    sp, a = spectra(), A.atmosphere(A.YML, SEE)
    f, ax = fig_ax(2368, 892, 1, 2)
    Vm = np.sum(np.array(a['frac']) * np.array(a['v']))
    from specula.mmlib.utils import radial_order
    for j, c in zip((1, 5, 41, 301), SEQ):
        S = sp.S['pp'][j - 1]
        fc = 0.3 * (radial_order(j) + 1) * Vm / a['D']
        ax[0].plot(sp.nu, S, color=c, label=f'KL {j}' + (' (tip)' if j == 1 else ''))
        ax[0].plot(fc, np.interp(fc, sp.nu, S), 'o', mfc='w', color=c, ms=5)
    psd_axes(ax[0], 'PSD [nm$^2$/Hz]', yl=(1e-8, 1e6))
    ax[0].set_title('Turbulence;  ○: 0.3 (n+1) V/D')
    ax[0].legend(loc='lower left')
    nu = np.geomspace(0.1, 500, 400)
    Am = aliasing_map(40, 41)
    s = alias_var(40)[40] / sp.var('aa')[40]
    ax[1].plot(sp.nu, sp.S['aa'][40] * s, 'k', lw=1.6, label='KL 41, all layers')
    d = a['D'] / 40
    i = np.argsort([-c / v for c, v in zip(a['frac'], a['v'])])[:4]
    for l, c in zip(sorted(i), SEQ):
        S = diag(Am, layers([a['frac'][l]], [a['v'][l]], [a['theta'][l]]), nu)[0, 0, 0].real * s
        ax[1].plot(nu, S, '--', color=c, label=f"{a['h'][l] / 1e3:.1f} km, {a['v'][l]:.0f} m/s")
        fk = a['v'][l] / (2 * d)
        ax[1].plot(fk, np.interp(fk, nu, S), 'v', color=c, ms=5)
    psd_axes(ax[1], yl=(1e-11, 1e-2))
    ax[1].set_title('Aliasing (40×40), per layer;  triangles: $V_l/2d$')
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
    f, ax = fig_ax(2369, 892, 1, 2)
    s = np.sqrt(alias_var(40)[:50] / sp.var('aa')[:50])
    nu = sp.nub
    # the block step is 0.2 Hz: tilt auto-spectra and cross-spectra start there
    for k, c, lab in ((2, TEAL, 'tilt × tilt'), (1, ORANGE, 'tilt × tip'), (8, PLUM, 'tilt × KL 8'), (41, LEAF, 'tilt × KL 41')):
        lw = 1.8 if k == 2 else 1.0
        ax[0].plot(nu[1:], np.abs(sp.B['pp'][1:, 1, k - 1]), color=c, lw=lw, label=lab)
        ax[1].plot(nu[1:], np.abs(sp.B['aa'][1:, 1, k - 1]) * s[1] * s[k - 1], color=c, lw=lw, label=lab)
    ax[1].plot(nu[1:], np.abs(sp.B['pa'][1:, 1, 1]) * s[1], 'k--', lw=1, label='tilt turb. × tilt alias.')
    psd_axes(ax[0], '$|S_{jk}|$ [nm$^2$/Hz]', xl=(0.2, 500), yl=(1e-9, 1e6))
    psd_axes(ax[1], xl=(0.2, 500), yl=(1e-13, 1e0))
    for x, t in zip(ax, ('Turbulence', 'Aliasing (40×40)')):
        x.set_title(t)
        x.legend(loc='lower left')
    save(f, 's12_fig')


def fig_s13():
    sp, j = spectra(), 40
    k0 = (2.5 / 1.5) ** (5 / 3)
    nu, pp, aa = sp.nu, sp.S['pp'][j], sp.S['aa'][j] * alias_var(40)[j] / sp.var('aa')[j]
    fast = lambda S: np.interp(nu / 2, nu, S) / 2
    f, ax = fig_ax(2368, 917, 1, 2, sharey=True)
    for x, S, c in ((ax[0], pp, NAVY), (ax[1], aa, ORANGE)):
        x.plot(nu, S, color=c, lw=1.6, label='nominal: 1.5″, V')
        x.plot(nu, S * k0, '--', color=c, lw=1, label='seeing 2.5″')
        x.plot(nu, fast(S), ':', color=c, lw=1.2, label='wind 2V')
        psd_axes(x, yl=(1e-10, 1e3))
        x.legend(loc='lower left')
    ax[0].set(ylabel='PSD [nm$^2$/Hz]', title='Turbulence')
    ax[1].set_title('Aliasing and noise')
    N = [noise0(40, p)[j] / FS for p in (1e5, 1e4, 1e3)]
    for v, p in zip(N, (1e5, 1e4, 1e3)):
        ax[1].axhline(v, color=GREY, lw=1.1)
        ax[1].text(0.115, v * 1.25, flux_tex(p), color=GREY, fontsize=9, va='bottom')

    def arrow(x, xy, d, text, c='k', ha='left', off=(0.012, 0)):
        L = {'up': (0, 0.17), 'down': (0, -0.17), 'right': (0.17 * 917 / 2368 * 2 * 0.8, 0)}[d]
        x.annotate('', (xy[0] + L[0], xy[1] + L[1]), xy, xycoords='axes fraction', textcoords='axes fraction',
                   arrowprops=dict(arrowstyle='-|>,head_width=0.18,head_length=0.4', lw=0.9, color=c, shrinkA=0, shrinkB=0))
        x.text(xy[0] + L[0] / 2 + off[0], xy[1] + L[1] / 2 + off[1], text, transform=x.transAxes, color=c, ha=ha, va='center', fontsize=10)
    yf = lambda v: (np.log10(v) + 10) / 13
    xf = lambda v: np.log10(v / 0.1) / np.log10(5000)
    arrow(ax[0], (0.25, yf(pp[0]) - 0.03), 'up', 'seeing', off=(0.015, 0.06))
    arrow(ax[0], (xf(60), 0.52), 'right', 'wind', ha='center', off=(0, 0.04))
    arrow(ax[1], (0.25, yf(aa[0]) - 0.06), 'up', 'seeing')
    arrow(ax[1], (xf(60), yf(np.interp(60, nu, aa)) - 0.05), 'right', 'wind', ha='center', off=(0.02, 0.04))
    arrow(ax[1], (0.46, yf(N[2]) + 0.01), 'down', 'flux')
    arrow(ax[1], (0.62, yf(N[0]) + 0.02), 'up', 'RON')
    for y in (yf(aa[0]) - 0.06, yf(N[0]) + 0.02):
        arrow(ax[1], (0.8 if y > yf(aa[0]) else 0.44, y), 'up', '1/OG$^2$', c=PLUM)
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
    """Variance [nm^2] left after removing the first 1..443 KL modes (Monte Carlo, modes removed screen by screen)."""
    modes, mask = basis()
    M, v = bk.t(modes.astype(np.float32)), 0
    for ph in screens(A.atmosphere(A.YML, SEE), mask, n_pairs):
        c = (ph @ M.T / M.shape[1]).double()
        v = v + ((ph.double() ** 2).mean(1, keepdim=True) - torch.cumsum(c ** 2, 1)).mean(0)
    return bk.n(v) / n_pairs


def fig_s14():
    v = fitting_variance()
    a, (modes, mask) = A.atmosphere(A.YML, SEE), basis()
    o2 = 1 - mask.sum() * (a['D'] / mask.shape[0]) ** 2 / (np.pi * a['D'] ** 2 / 4)
    N = np.arange(10, len(v) + 1)
    kl = np.sqrt(v[N - 1])
    rad = 500 / (2 * np.pi)
    asm = rad * np.sqrt(0.27 * (a['D'] / np.sqrt(N / (np.pi / 4 * (1 - o2))) / a['r0']) ** (5 / 3))
    noll = rad * np.sqrt(0.2944 * N ** (-np.sqrt(3) / 2) * (a['D'] / a['r0']) ** (5 / 3))
    i = NM[40] - 10
    print(f'fitting at {NM[40]}: KL {kl[i]:.1f}, ASM {asm[i]:.1f}, Noll {noll[i]:.1f} nm; obstruction {np.sqrt(o2):.3f}')
    f, ax = fig_ax(1318, 842)
    ax.loglog(N, kl, 'k', lw=1.8, label='KL covariance')
    ax.loglog(N, asm, color=TEAL, label='ASM')
    ax.loglog(N, noll, '--', color=ORANGE, label='Noll, J = N')
    ax.axvline(NM[40], color=GREY, lw=0.8, ls=':')
    ax.text(340, kl[0] * 0.95, str(NM[40]), color=GREY, ha='right')
    ax.set(xlabel='Number of corrected modes N', ylabel='$\\sigma_{fit}$ [nm rms]', xlim=(10, 443))
    t = [50, 100, 200, 300]
    ax.set_yticks(t, [str(x) for x in t])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc='lower left')
    save(f, 's14_fig1')
    f, ax = fig_ax(1696, 1075, 3, 5)
    for x, j in zip(ax.ravel(), (1, 2, 3, 4, 5, 25, 50, 75, 100, 125, 150, 200, 250, 300, 350)):
        g = np.full(mask.shape, np.nan)
        g[mask] = modes[j - 1]
        v = np.nanpercentile(np.abs(g), 99.5)
        x.imshow(g, cmap='RdBu_r', vmin=-v, vmax=v, origin='lower')
        x.set_title(f'KL {j}', fontsize=10, pad=2)
        x.axis('off')
    save(f, 's14_fig2')


def fig_s15():
    f, ax = fig_ax(1418, 892)
    for p, c in zip((1e6, 1e5, 1e4, 1e3), SEQ):
        for n, ls in ((40, '-'), (20, ':')):
            s = noise0(n, p)
            ax.loglog(np.arange(1, len(s) + 1), s, ls, color=c, lw=1)
        ax.text(1.1, noise0(40, p)[0] * 1.25, flux_tex(p), color=c, fontsize=9.5)
    ax.plot([], [], 'k-', label='40×40, 350 modes')
    ax.plot([], [], 'k:', label='20×20, 220 modes')
    ax.set(xlabel='KL mode', ylabel='$\\sigma_n^2$ [nm$^2$/frame]', title='Noise per mode: RON 0.4 e$^-$', xlim=(1, NM[40]))
    ax.set_ylim(top=noise0(40, 1e3)[0] * 12)
    ax.legend(loc='upper right', ncol=2)
    save(f, 's15_fig')
    print('flux per valid pixel at 1e5 phot/ms:', [round(1e5 * inpupil(n) / npix(n), 1) for n in (40, 20)])


def fig_s16():
    sp = spectra()
    f, ax = fig_ax(2368, 767, 1, 2)
    for n, c in ((40, NAVY), (20, ORANGE)):
        ax[0].loglog(np.arange(1, NM[n] + 1), alias_var(n), color=c, lw=1, label=f'{n}×{n}, {NM[n]} modes')
        print(f'aliasing {n}x{n}: {np.sqrt(alias_var(n).sum()):.1f} nm')
    ax[0].set(xlabel='KL mode', ylabel='$\\sigma_a^2$ [nm$^2$]', title='Variance per mode', xlim=(1, NM[40]), ylim=(8e-3, 60))
    ax[0].legend(loc='upper right')
    d = design(40, PHI['mid'])
    ntf = bk.n((d['F'] * d['loop'].Pd).abs() ** 2)
    w = bk.n(d['loop'].w) * FS
    for n, K in ((40, ((1, TEAL), (41, ORANGE), (201, PLUM))), (20, ())):
        z = np.load(f'{os.path.dirname(OUT)}/ao_spectra/alias_nl_pyr{RMOD:.1f}_{n}x{n}_{NM[n]}modes_s{SEE:.1f}.npz')
        nu, E, m = z['nu'], z['Syy'].astype(float), spectra(n)
        an = np.array([np.interp(nu, m.nu, u) for u in m.S['aa']]) * (alias_var(n) / m.var('aa'))[:, None]
        print(f'{n}x{n}: rms E2E time series {np.sqrt((z["rms_y"] ** 2).sum()):.2f}, calibrated {np.sqrt(alias_var(n).sum()):.2f} nm')
        ib = (nu > 0) & (nu < 500)
        if n == 40:
            L = [np.sqrt(sum(np.trapezoid(np.interp(nu[ib], w, ntf[k]) * S[k, ib], nu[ib]) * 2 for k in range(NM[n]))) for S in (E, an)]
            print(f'after the Wiener loop (NTF): E2E {L[0]:.2f}, analytical {L[1]:.2f} nm')
        eb = np.geomspace(0.7, 600, 28)
        bins = [(nu >= lo) & (nu < hi) for lo, hi in zip(eb[:-1], eb[1:])]
        bins = [q for q in bins if q.any()]
        for j in (1, 41, 201):
            q = [E[j - 1, b].mean() / an[j - 1, b].mean() for b in bins]
            print(f'  KL {j}: E2E / analytical per band, range {min(q):.2f}-{max(q):.2f}, median {np.median(q):.2f}')
        for j, c in K:
            ax[1].plot(nu[1:], E[j - 1, 1:], color=c, lw=0.7, alpha=0.55)
            ax[1].plot(m.nu, m.S['aa'][j - 1] * alias_var(n)[j - 1] / m.var('aa')[j - 1], '--', color=c, lw=1.5, label=f'KL {j}')
    ax[1].plot([], [], color=GREY, lw=0.8, label='E2E')
    ax[1].plot([], [], '--', color=GREY, lw=1.5, label='analytical')
    psd_axes(ax[1], 'PSD [nm$^2$/Hz]', yl=(1e-7, 1e-1))
    ax[1].set_title('Temporal spectra, 40×40')
    ax[1].legend(loc='lower left', ncol=2, fontsize=9)
    save(f, 's16_fig')


def fig_s23():
    f, ax = fig_ax(850, 681)
    see = (1.0, 1.5, 2.0)
    for rm, c in zip(range(6), plt.cm.viridis(np.linspace(0, 0.9, 6))):
        v = [100 * inpupil(40, s, rm) for s in see]
        ax.plot(see, v, '-o', ms=3, color=c)
        ax.text(2.04, v[-1] + {5: 6, 4: 2, 3: -1.2, 2: -2.6}.get(rm, 0), f'{rm} λ/D', color=c, va='center', fontsize=9)
        print(f'in-pupil rMod {rm}:', np.round(v, 1))
    ax.set(xlabel='Seeing [arcsec]', ylabel='In-pupil flux [%]', ylim=(0, 105), xlim=(0.9, 2.45), xticks=see)
    save(f, 's23_Picture4')
    for rm, nm in ((0, 's23_Picture6'), (5, 's23_Picture8')):
        fr = cal('aliasing', tag(40, SEE, rm) + '_frame_null.fits')
        f, ax = fig_ax(850, 716)
        im = ax.imshow(fr / fr.sum() * npix(40), cmap='magma', origin='lower', vmin=0)
        ax.set_title(f'{100 * inpupil(40, SEE, rm):.0f}% in-pupil flux')
        ax.axis('off')
        f.colorbar(im, ax=ax, shrink=0.85)
        save(f, nm)


def _cond():
    a = A.atmosphere(A.YML, SEE)
    return np.geomspace(0.1, 1000, 400), np.array(a['frac']), np.array(a['v']), np.array(a['theta']), np.array(a['h'])


def _vary(ax, nu, base, curves, title, first):
    ax.plot(nu, base, 'k', lw=1.8, label='phase, frozen flow')
    for (S, lab), c in zip(curves, SEQ):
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
    f, ax = fig_ax(2440, 792, 1, 2, sharey=True)
    _vary(ax[0], nu, base, [(dome(w), f'+{100 * w:.0f}% at 0.5 m/s') for w in (0.1, 0.3, 0.6)], 'Dome seeing', True)
    L = ((500, '500 nm'), (750, '750 nm'), (1000, '1 μm'))
    _vary(ax[1], nu, base, [(sc(l, torch.cos), f'λ = {t}') for l, t in L], 'Scintillation: phase (solid), log-amplitude χ (dashed)', False)
    for (l, _), col in zip(L, SEQ):
        ax[1].plot(nu, sc(l, torch.sin), '--', color=col)
    save(f, 's39_fig')


# ------------------------------------------------------------------------------------------------ optical gains
def fig_og():
    see = (1.0, 1.5, 2.0)
    G = {(s, l): fits.getdata(og_file(40, s, l)) for s in see for l in LEVELS}
    M = fits.getdata(f'{CAL}/rec/pyr{RMOD:.1f}_40x40_{NM[40]}modes.fits', 1) @ fits.getdata(og_file(40, SEE, LEVELS[0], 'simpc'))
    j = np.arange(1, NM[40] + 1)
    f, ax = fig_ax(2225, 827, 1, 2, width_ratios=(1.6, 1))
    for s, c in zip(see, (TEAL, PLUM, ORANGE)):
        for i, l in enumerate(LEVELS):
            ax[0].plot(j, G[s, l], color=c, lw=1, alpha=0.4 + 0.2 * i, label=f'{s:g}″' if i == 3 else None)
    ax[0].set(xlabel='KL mode', ylabel='Optical gain', title='OG = diag(R · IM$_{PC}$)')
    ax[0].legend(title='seeing (darker: larger residual)', ncol=3, loc='lower right')
    im = ax[1].imshow(np.log10(np.abs(M) + 1e-12), cmap='magma', vmin=-3, vmax=0, extent=(1, NM[40], NM[40], 1))
    ax[1].set(xlabel='mode', ylabel='mode', title='log$_{10}$ |R · IM$_{PC}$|, 1.5″')
    ax[1].grid(False)
    f.colorbar(im, ax=ax[1], shrink=0.9)
    save(f, 's17_fig')
    # thumbnail: 5-pixel maxima keep the diagonal and the crosstalk visible at 6 mm
    T = np.log10(np.abs(M)[:350, :350].reshape(70, 5, 70, 5).max((1, 3)))
    plt.imsave(f'{OUT}/img/s09_Picture65.png', np.kron(T, np.ones((5, 5))), cmap='magma', vmin=-2.5, vmax=0)
    K = list(G)
    Y = np.array([G[k] for k in K])
    mu = Y.mean(0)
    U, s, Vt = np.linalg.svd(Y - mu, full_matrices=False)
    i = (79, 299)                   # KL 80 and 300; probe errors amplified by 2.2 at most

    def loo(k):
        Z = np.delete(Y, k, 0)
        m, B = Z.mean(0), np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][:2]
        return m + np.linalg.solve(B[:, i].T, (Y[k] - m)[list(i)]) @ B
    err = [np.abs(loo(k) - Y[k]).max() for k in range(len(Y))]
    f, ax = fig_ax(2388, 741, 1, 3)
    ax[0].bar(np.arange(1, 9), (s ** 2 / np.sum(s ** 2))[:8], color=NAVY, width=0.7)
    ax[0].set(yscale='log', xticks=(1, 2, 4, 6, 8), xlabel='component', ylabel='variance fraction', title='SVD of the OG stack')
    ax[1].plot(j, mu, 'k', label='mean OG')
    sg = -np.sign(Vt[:2].sum(1))
    for q, c, a in ((0, TEAL, 1), (1, ORANGE, 3)):
        ax[1].plot(j, mu + a * sg[q] * Vt[q] * s[q] / np.sqrt(len(Y)), color=c, label=f'mean + {"3 " if a > 1 else ""}$u_{q + 1}$')
    ax[1].set(xlabel='KL mode', title='Mean and first two components')
    ax[1].legend()
    for k, c in ((K.index((1.0, LEVELS[0])), NAVY), (K.index((2.0, LEVELS[3])), ORANGE)):
        ax[2].plot(j, Y[k], color=c, lw=3, alpha=0.35, label=f'true, {K[k][0]:g}″')
        ax[2].plot(j, loo(k), '--', color=c, lw=1, label='2-point rec.')
        ax[2].plot(j[list(i)], Y[k][list(i)], 'o', color=c, ms=5)
    ax[2].set(xlabel='KL mode', title=f'Leave-one-out: max error {max(err):.3f}')
    ax[2].legend(fontsize=8, loc='lower right', labelspacing=0.25)
    save(f, 's25_fig')
    x, og = og_table(40)
    print('OG table, in-band residual [nm]:', np.round(np.sqrt(x)), 'mean OG:', np.round(og.mean(1), 3))


# ------------------------------------------------------------------------------------------------ loop
def fig_fix():
    """Fixed point OG <-> residual: loop residual out vs residual assumed for the OG, and the iterations from OG = 1."""
    def loop_rms(og, s, phi):
        sp, k = spectra(), {}
        L = C.Loop(sp, FS, DELTA, alias_var=alias_var(40, s), og=og, noise=noise0(40, phi) / og ** 2, r0=sp.r0 * SEE / s)
        return float(np.sqrt(L.bound('siso')['J'].sum()))
    f, ax = fig_ax(2368, 842, 1, 3)
    x = np.array([20, 50, 100, 150, 200, 250])
    ax[0].plot([0, 160], [0, 160], color=GREY, lw=0.8)
    ax[0].text(62, 78, 'out = in', color=GREY, rotation=40, fontsize=9, ha='center')
    for s, c in ((1.0, TEAL), (1.5, PLUM), (2.0, ORANGE)):
        for phi, ls in ((PHI['mid'], '-'), (1e3, '--')):
            y = [loop_rms(og_of(40, v ** 2, s), s, phi) for v in x]
            ax[0].plot(x, y, ls, color=c, label=f'{s:g}″' if ls == '-' else None)
            og, h = np.ones(NM[40]), []
            for it in range(6):
                h.append(loop_rms(og, s, phi))
                if s == 2.0 and phi == 1e3 and it < 3:
                    ax[2].plot(np.arange(1, NM[40] + 1), og, lw=1.2, color=plt.cm.viridis(it / 2.6), label=f'iteration {it}')
                og = og_of(40, h[-1] ** 2, s)
            ax[0].plot(h[-1], h[-1], 'o', color=c, ms=5)
            ax[1].semilogy(range(1, 6), np.maximum(np.abs(np.diff(h)) / h[-1], 1e-9), ls, marker='o', ms=3.5, color=c)
            print(f'fixed point {s}", {phi:.0e}: residual per iteration', np.round(h, 2), 'mean OG', round(float(og.mean()), 3))
    ax[0].plot([], [], 'k-', label=flux_tex(PHI['mid']))
    ax[0].plot([], [], 'k--', label=flux_tex(1e3))
    ax[0].set(xlabel='Residual assumed for the OG [nm]', ylabel='Loop residual obtained [nm]', xlim=(0, 260), ylim=(0, 290), title='Where the two agree')
    ax[0].legend(fontsize=8, loc='upper left', labelspacing=0.2, borderaxespad=0.2)
    ax[1].set(xlabel='Iteration', ylabel='Relative change of the residual', title='Convergence', xticks=range(1, 6), ylim=(1e-8, 1))
    ax[2].set(xlabel='KL mode', ylabel='Optical gain', title='2″, ' + flux_tex(1e3))
    ax[2].legend(fontsize=8.5, loc='upper right', bbox_to_anchor=(1, 0.93))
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
    for g in (0.003, 0.01, 0.03):
        for sgn in (1, -1):
            x = np.concatenate([c2.b[0][:3], c2.a[0][1:3], np.tile([sgn * g, -sgn * g], len(D))])
            for _ in range(3):
                r = minimize(cost, x, method='Nelder-Mead', options=dict(maxiter=3000, maxfev=3000, xatol=1e-9, fatol=1e-8, adaptive=True))
                x = r.x
            if best is None or r.fun < best.fun:
                best = r
    c = make(best.x)
    c.J = loop.cost(c)
    return c


def _tip(vib, kinds, name, filt=None):
    d, phi = design(40, PHI['mid']), PHI['mid']
    og = d['og']
    L = C.Loop(spectra(), FS, DELTA, alias_var=alias_var(40), og=og, noise=noise0(40, phi) / og ** 2, modes=[0],
               vibrations=VIB if vib else None)
    if filt is None:
        b = L.bound('siso', return_filter=True)
        c2 = L.optimize('iir2')
        filt = dict(leaky=L.optimize('leaky'), iir2=c2, wiener=b)
        if vib:
            filt['iir6'] = iir6(L, c2)
        print(f"tip, vib {vib}:", {k: round(float(x['J'][0] if k == 'wiener' else x.J[0]), 2) for k, x in filt.items()}, 'nm^2')
    nu, f = spectra().nu, bk.n(L.w) * FS
    pp = spectra().S['pp'][0]
    fig, ax = fig_ax(2369, 842, 1, 2)
    fine = np.geomspace(0.1, 500, 6000)
    turb = np.interp(fine, nu, pp)
    ax[0].fill_between(fine, turb, 1e-30, color='#D5D9DF', lw=0)
    if vib:
        v = bk.n(L._vib(bk.t(fine / FS)))[0] / FS
        ax[0].fill_between(fine, turb + v, turb, color=RED, alpha=0.45, lw=0)
        for (_, f0, _, _), ha, dx in zip(VIB, ('right', 'left'), (0.9, 1.1)):
            ax[0].text(f0 * dx, 1.5e7, f'{f0:.0f} Hz', color=RED, ha=ha)
    al = spectra().S['aa'][0] * L.s[0]
    ax[1].fill_between(nu, al, 1e-30, color='#F6D9C5', lw=0)
    ax[1].axhline(L.noise[0] / FS, color=GREY, ls=':')
    ax[1].text(0.12, L.noise[0] / FS * 0.6, 'noise', color=GREY, va='top')
    ax[1].text(0.12, al[3] * 0.3, 'aliasing', color=ORANGE, va='top')
    psd_axes(ax[0], 'PSD [nm$^2$/Hz]', yl=(1e-6, 1e8))
    psd_axes(ax[1], yl=(1e-8, 1e1))
    for x, lab in zip(ax, ('|RTF|$^2$', '|NTF|$^2$')):
        y = x.twinx()
        for k in kinds:
            F = filt[k]['F'] if k == 'wiener' else transfer(L, filt[k])
            T = F * L.Pd if 'NTF' in lab else 1 - F * L.Pd
            y.loglog(f[1:], bk.n(T.abs() ** 2)[0, 1:], color=CTRL[k], ls='--' if k == 'wiener' else '-', label=NAME[k],
                     zorder=4 if k == 'wiener' else 3)
        y.set(ylabel=lab, ylim=(1e-8, 1e2))
        y.grid(False)
        if 'RTF' in lab:
            y.legend(loc='lower left', ncol=4, columnspacing=0.8, handlelength=1.2, handletextpad=0.4, fontsize=9)
    ax[0].set_title('Disturbance and rejection')
    ax[1].set_title('Aliasing, noise and NTF')
    save(fig, name)
    return filt


def fig_tip():
    _tip(False, ('leaky', 'iir2', 'wiener'), 's27_fig')
    fl = _tip(True, ('leaky', 'iir2', 'wiener'), 's28_fig_noiir6')
    _tip(True, ('leaky', 'iir2', 'iir6', 'wiener'), 's28_fig', fl)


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
    ax.loglog(n, J, 'k-o', ms=3, label='optimal causal F of order n')
    ax.axhline(d['J'][j], color='k', ls='--', label='Wiener bound (n → ∞)')
    for k in ('iir2', 'leaky'):
        ax.axhline(L.optimize(k).J[j], color=CTRL[k], label=f'{NAME[k]} (optimised)')
    ax.set(xlabel='order n of F(z)', ylabel='$\\sigma^2_{loop}$ [nm$^2$]')
    ax.legend()
    save(f, 's43_fig')
    print('fir(300)/bound', J[-1] / d['J'][j])


def fig_s42():
    d, j = design(40, PHI['mid']), 40
    L = d['loop']
    f, ax = fig_ax(1067, 1367, 2, 1)
    w = bk.n(L.w) * FS
    ax[0].plot(w[1:], bk.n(L.Sp[j])[1:] / FS, color=NAVY, label='$S_p$: what the WFS sees')
    ax[0].plot(w[1:], bk.n(L.Xi[j].abs())[1:] / FS, color=ORANGE, label='|Ξ|: what we want to predict')
    psd_axes(ax[0], '[nm$^2$/Hz]')
    ax[0].set_title('Folded spectra (KL 41)')
    ax[0].legend(loc='lower left')
    k = bk.n(torch.fft.irfft(L.Xi[j].conj() / C._cep_min_phase(L.Sp[j:j + 1], L.N)[0].conj(), n=L.N)) ** 2
    l = np.arange(-60, 61)
    ax[1].bar(l[l < 0], k[l[l < 0]], color='#BFC4CB', width=0.8, label='anti-causal: lost')
    ax[1].bar(l[l >= 0], k[l[l >= 0]], color=NAVY, width=0.8, label='causal: recovered')
    ax[1].set(yscale='log', xlabel='lag l [frames]', ylabel='$|k_l|^2$ [nm$^2$]')
    ax[1].set_ylim(1e-8, k[l].max() * 300)
    ax[1].legend(loc='upper left')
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
    phis, j = np.logspace(3, 6.5, 8), np.arange(1, NM[40] + 1)
    R = {k: [all_modes(p, k) for p in phis] for k in ('wiener', 'leaky', 'iir2')}
    f, ax = fig_ax(2416, 817, 1, 2)
    for p, c in zip((1e6, 1e5, 1e4), SEQ):
        i = int(np.argmin(np.abs(phis / p - 1)))
        for k, ls in (('leaky', '-'), ('iir2', '--')):
            q = R[k][i] / R['wiener'][i]
            ax[0].loglog(j, q, ls, color=c, lw=1)
            print(f'{p:.0e} {k}: ratio to the bound, min {q.min():.3f} median {np.median(q):.2f} max {q.max():.2f}')
        ax[0].plot([], [], color=c, label=flux_tex(p))
    ax[0].plot([], [], 'k-', label='leaky')
    ax[0].plot([], [], 'k--', label='IIR2')
    ax[0].axhline(1, color='k', lw=0.8)
    ax[0].set(xlabel='KL mode', ylabel='$\\sigma^2_{loop}$ / Wiener bound', xlim=(1, NM[40]))
    ax[0].legend(ncol=2)
    for k, m in (('wiener', 'o'), ('iir2', 's'), ('leaky', '^')):
        ax[1].semilogx(phis, [np.sqrt(J.sum()) for J in R[k]], '-' + m, ms=4, color=CTRL[k], label=NAME[k])
    ax[1].set(xlabel='Flux [detected phot/ms]', ylabel='$\\sigma_{loop}$ [nm rms]')
    ax[1].set_ylim(bottom=0)
    ax[1].legend()
    save(f, 's32_fig')


def fig_s29():
    d, j = design(40, PHI['lo']), 40
    L, og = d['loop'], d['og']
    r = np.array([0.5, 0.75, 1, 1.5, 2, 3, 5, 10])
    J = []
    for x in r:
        ns = L.noise.copy() / (1 + 1 / x ** 2)
        J.append(C.Loop(spectra(), FS, DELTA, alias_var=alias_var(40), og=og, noise=ns, modes=[j]).bound('siso')['J'][0])
    f, ax = fig_ax(1216, 817)
    ax.semilogx(r, J, '-o', ms=4, color=ORANGE, label='WFS 1 + WFS 2, fused')
    ax.axhline(d['J'][j], color=NAVY, label='WFS 1 alone')
    ax.set(xlabel='$\\sigma_2/\\sigma_1$', ylabel='$\\sigma^2_{loop}$ [nm$^2$] (Wiener)', title='KL 41, ' + flux_tex(PHI['lo']))
    ax.set_xticks([0.5, 1, 2, 5, 10], ['0.5', '1', '2', '5', '10'])
    ax.legend(loc='lower right')
    save(f, 's29_fig')


@lru_cache(None)
def _cross(j=201):
    """Aliasing spectra (40, 20, cross), Hz grid, unit-OG model rescaled to the simulated power (without 1/og^2)."""
    a, nu = A.atmosphere(A.YML, SEE), spectra().nu.astype(float)
    S = diag(np.stack([aliasing_map(40, j), aliasing_map(20, j)]), a, nu, nch=2)[:, :, 0]
    dn = nu[1] - nu[0]
    s = [alias_var(n)[j - 1] / ((2 * S[i, i].real.sum() - S[i, i, 0].real) * dn) for i, n in ((0, 40), (1, 20))]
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
    j, p = 201, PHI['lo']
    nu, a1, a2, a12 = _cross(j)
    o1, o2 = design(40, p)['og'][j - 1], design(20, p)['og'][j - 1]
    S1, S2 = a1 / o1 ** 2 + noise0(40, p)[j - 1] / o1 ** 2 / FS, a2 / o2 ** 2 + noise0(20, p)[j - 1] / o2 ** 2 / FS
    X = a12 / o1 / o2
    det = S1 * S2 - np.abs(X) ** 2
    den = (S1 + S2 - 2 * X.real)
    Sf, w1, w2 = det / den, ((S2 - X) / den).real, ((S1 - X) / den).real
    dn = nu[1] - nu[0]
    print('KL 201 aliasing correlation', round(float((X.real.sum() * 2 - X[0].real) * dn / np.sqrt(alias_var(40)[j - 1] * alias_var(20)[j - 1]) * o1 * o2), 3))
    f, ax = fig_ax(1218, 1117, 2, 1, sharex=True, height_ratios=(1.6, 1))
    ax[0].plot(nu, S1, color=NAVY, label='40×40: aliasing + noise')
    ax[0].plot(nu, S2, color=ORANGE, label='20×20: aliasing + noise')
    ax[0].plot(nu, np.abs(X), ':', color=GREY, label='$|S_{a,12}|$: common aliasing')
    ax[0].plot(nu, Sf, 'k', lw=1.8, label='fused $S_f$')
    psd_axes(ax[0], 'PSD [nm$^2$/Hz]', yl=(1e-8, 1e0))
    ax[0].set(xlabel='', title='KL 201, ' + flux_tex(p))
    ax[0].legend(loc='lower left')
    ax[1].plot(nu, w1, color=NAVY)
    ax[1].plot(nu, w2, color=ORANGE)
    ax[1].set(xlabel='Frequency [Hz]', ylabel='weight', ylim=(-0.05, 1.05))
    save(f, 's30_fig')


def fig_s31(n=400):
    j, phis = 201, np.array([1e3, 10 ** 3.5, 1e4, 10 ** 4.5, 1e5, 10 ** 5.5, 1e6, 10 ** 6.5])
    nu, a1, a2, a12 = _cross(j)
    L = C.Loop(spectra(), FS, DELTA, alias_scale=0.0, modes=[j - 1])
    P, Xi, v = L.Sp[0], L.Xi[0], L.var_phi[0]
    A1, A2, A12 = (_fold(nu, s, L) for s in (a1, a2, a12))
    J1 = lambda S: fir_bound([[P + S]], Xi, v, L.N, n)
    R = {k: [] for k in ('20 alone', '40+20 static', '40+20', '40+40', '40+20 split', '40+40 split', '40+40 no aliasing')}

    def sensors(p):
        """OG-compensated aliasing (40, 20, cross) and noise (40, 20) with p phot/ms on each sensor."""
        o1, o2 = design(40, p)['og'][j - 1], design(20, p)['og'][j - 1]
        return (A1.real / o1 ** 2, A2.real / o2 ** 2, A12 / o1 / o2, noise0(40, p)[j - 1] / o1 ** 2, noise0(20, p)[j - 1] / o2 ** 2)
    for p in phis:
        E1, E2, X, n1, n2 = sensors(p)
        ref = J1(E1 + n1)
        R['20 alone'].append(J1(E2 + n2) / ref)
        R['40+20 static'].append(min(J1(a * a * (E1 + n1) + (1 - a) ** 2 * (E2 + n2) + 2 * a * (1 - a) * X.real) for a in np.linspace(0.3, 1, 29)) / ref)
        R['40+40 no aliasing'].append(J1(0 * E1 + n1 / 2) / J1(0 * E1 + n1))
        for q, t in ((p, ''), (p / 2, ' split')):
            E1, E2, X, n1, n2 = sensors(q)
            R['40+20' + t].append(fir_bound([[P + E1 + n1, P + X], [P + X.conj(), P + E2 + n2]], Xi, v, L.N, n) / ref)
            R['40+40' + t].append(J1(E1 + n1 / 2) / ref)
    for k, y in R.items():
        print(f'{k:18s}', np.round(y, 3))
    f, ax = fig_ax(1267, 842)
    ax.axhline(1, color=GREY, lw=1)
    for k, c in (('40+40', LEAF), ('40+20', ORANGE)):
        ax.semilogx(phis, R[k], '-o', ms=3.5, color=c, label=k.replace('40', '40×40', 2).replace('+20', '+20×20') + ': 2× the photons')
        ax.semilogx(phis, R[k + ' split'], '--o', ms=3.5, mfc='w', color=c, label='same photons, split 50/50')
    ax.set(xlabel='Flux of the single 40×40 [detected phot/ms]', ylabel='$J^*/J^*_{40×40}$', ylim=(0.75, 1.45), title='KL 201')
    ax.legend(loc='upper right', fontsize=9)
    save(f, 's31_fig')


# ------------------------------------------------------------------------------------------------ image
PAD = 4


@lru_cache(None)
def halos(nmc=400):
    """|FT mode|^2 [contrast per nm^2], radial profiles, and the fitting halo [contrast] from Monte Carlo screens."""
    modes, mask = basis()
    n, a = mask.shape[0], A.atmosphere(A.YML, SEE)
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
    f, ax = fig_ax(1117, 766)
    j = np.arange(1, NM[40] + 1)
    ax.loglog(j, lam, color=GREY, label='open loop')
    ax.loglog(j, d['J'], color=NAVY, label='closed loop $\\sigma_j^2$ (Wiener)')
    ax.set(xlabel='KL mode j', ylabel='[nm$^2$]', xlim=(1, NM[40]))
    ax.legend()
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
        f, ax = fig_ax(957, 792)
        im = ax.imshow(cut(I), cmap='inferno', vmin=v[0], vmax=v[1], extent=(-20.1, 20.1, -20.1, 20.1), origin='lower')
        ax.set(xlabel='λ/D', ylabel='λ/D', title=t, xticks=(-20, -10, 0, 10, 20), yticks=(-20, -10, 0, 10, 20))
        ax.grid(False)
        f.colorbar(im, ax=ax, label=lab, shrink=0.85)
        save(f, nm)


def terms(d):
    """lag, aliasing, noise variances per mode of the Wiener design."""
    og, F = d['og'], d['F']
    L0 = C.Loop(spectra(), FS, DELTA, alias_scale=0.0)
    La = C.Loop(spectra(), FS, DELTA, alias_var=alias_var(40), og=og)
    lag, al = bk.n(L0.cost_F(F)), bk.n(La.cost_F(F))
    return lag, al - lag, d['J'] - al


def fig_s33():
    H, fit, dl, prof, r = halos()
    P = np.array([prof(h) for h in H])
    pf = prof(fit)
    f, ax = fig_ax(2418, 942, 1, 2, sharey=True)
    rc = np.sqrt(NM[40] * 4 / np.pi) / 2
    for x, p in zip(ax, (PHI['hi'], PHI['lo'])):
        d = design(40, p)
        t = terms(d)
        print(f'{p:.0e}: lag, aliasing, noise', [round(float(np.sqrt(v.sum())), 1) for v in t], 'nm')
        x.axvline(rc, color='#BBBBBB', lw=0.9)
        x.semilogy(r, d['J'] @ P + pf, 'k', lw=2, label='total, Wiener')
        x.semilogy(r, pf, '--', color=RED, lw=1.8, label='fitting', zorder=5)
        for v, c, lab in zip(t, (TEAL, ORANGE, GREY), ('lag', 'aliasing', 'noise')):
            x.semilogy(r, v @ P, color=c, label=lab)
        if p == PHI['hi']:
            for k in ('iir2', 'leaky'):
                x.semilogy(r, design(40, p, k)['J'] @ P + pf, color=CTRL[k], label=f'total, {NAME[k]}')
        else:
            x.semilogy(r, design(40, p, 'wiener', 0.5)['J'] @ P + pf, color=NAVY, lw=1.6, label='total, two 40×40 WFS')
        x.set(xlabel='Separation [λ/D]', xlim=(0.5, 24), ylim=(1e-7, 1e-1),
              title=flux_tex(p) + (': controllers' if p == PHI['hi'] else ': second WFS'))
        x.legend(ncol=2, loc='upper right')
    ax[0].set_ylabel('Raw contrast (perfect coronagraph)')
    save(f, 's33_fig')


if __name__ == '__main__':
    F = {k[4:]: v for k, v in globals().items() if k.startswith('fig_') and k != 'fig_ax'}
    for k in (sys.argv[1:] or F):
        F[k]()
