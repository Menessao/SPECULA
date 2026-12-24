"""
40x40 (1 kHz, 2-frame delay, all 350 modes) + a fast 10x10 (m kHz, 0.5 ms latency + 1 frame, modes 1-54):
optimal fusion (periodic bound) and cascade (40x40 optimised alone, 10x10 re-optimised on its residual).
Both sensors get the full flux phi [phot/ms]. Ideal DM, SISO per KL mode, no aliasing cross-correlation
between the two sensors, no aliasing x turbulence cross term.

10x10 aliasing in closed loop: the 40x40 corrects modes 55-350, so the 10x10 sees their RESIDUAL:
  a10_j = sum_{k>54} A_jk r_k + a_fit,j,   A = R10 . IM10 (unit OG), r_k: 40x40 loop residual (stationarised),
  a_fit: calibrated with the first 350 modes removed (*_dm350_*), shape of the 40x40 aliasing of mode j.
OG of the 10x10: calibrated with the 350-mode correction profiles (*_dm350_c*), interpolated (ln OG linear in the
in-band residual) at the residual of the 40x40 alone.

Fusion = periodic (period 1 ms) causal FIR bound in continuous time on a 1/12 ms grid: for each of the m phases,
the command held over the next 10x10 frame is the linear MMSE estimate of the phase averaged over that hold, from
the 10x10 frames that ended >= 0.5 ms before and the 40x40 frames that ended >= 1 ms before.
"""
import os
from functools import lru_cache
import numpy as np
import torch
from astropy.io import fits
import ekarus_setup as EK                    # first: puts config/saeb_core on the path, ekarus defaults
import _backend as bk
import ao_spectra as A
import ao_control as C
import saeb_figures as S
from specula.mmlib.save_correction_vector import correction_profile

OUT, CAL, N10 = S.OUT, S.CAL, 54
D12 = 1 / 12000.0                       # time step [s]
NFFT = 2 * int(round(1 / (D12 * S.spectra().dnu) / 2))
NUMAX = 6000                            # [Hz] residual spectra (DM steps) kept up to here


def nu_ext():
    sp = S.spectra()
    return np.arange(int(NUMAX / sp.dnu) + 1) * sp.dnu


def pad(Sx):
    """spectra on sp.nu -> nu_ext (zero above)."""
    out = np.zeros((Sx.shape[0], len(nu_ext())), np.float32)
    out[:, :Sx.shape[1]] = Sx
    return out
DEV = bk.DEV64


# ------------------------------------------------------------------------------------------------ 10x10 products
@lru_cache(None)
def rec10(rm):
    return fits.getdata(f'{CAL}/rec/pyr{rm:.1f}_10x10_{N10}modes.fits', 1).astype(float)


@lru_cache(None)
def crosstalk(rm):
    """A = R10 . IM10 (54 x 350): A_jk, k > 54, is the aliasing of the corrected modes into the 10x10."""
    im = fits.getdata(f'{CAL}/im/pyr{rm:.1f}_10x10_im.fits').astype(float)
    R = rec10(rm)
    return R @ (im if im.shape[0] == R.shape[1] else im.T)[:, :S.NM[40]]


@lru_cache(None)
def noise10(rm, phi_frame):
    """noise per 10x10 frame [nm^2], unit OG; phi_frame: detected photons per frame (whole detector)."""
    R2 = rec10(rm) ** 2
    ph = fits.getdata(f'{CAL}/aliasing/pyr{rm:.1f}_10x10_{N10}modes_dm350_s{S.SEE:.1f}_slopes_null.fits').astype(float)
    fl = phi_frame * S.inpupil(40, S.SEE, rm) / S.npix(10)
    return R2 @ ph / fl + R2.sum(1) * S.RON / fl ** 2


# levels of the 10x10 dm350 products (calibrated with the former ramp over the radial orders of all the 443 modes,
# corrections from 0 to 350 modes), sorted by increasing residual
LEVELS_DM350 = ((0.995, 0.5), (0.99, 0.4), (0.9, 0.2), (0.8, 0.0))


@lru_cache(None)
def og10_table(rm):
    lam = S.spectra(40).var('pp')[:S.NM[40]]
    x = np.array([np.sum((1 - correction_profile(c[0], c[1], 443, 443)[:S.NM[40]]) ** 2 * lam) for c in LEVELS_DM350])
    og = [fits.getdata(f'{CAL}/optgains/pyr{rm:.1f}_10x10_s{S.SEE:.1f}_{N10}modes_dm350_c{c[0]:.3f}-{c[1]:.3f}_og_pl.fits')
          for c in LEVELS_DM350]
    return x, np.array(og, float)


def og10(rm, r2):
    x, og = og10_table(rm)
    i = int(np.clip(np.searchsorted(x, r2) - 1, 0, len(x) - 2))
    t = (r2 - x[i]) / (x[i + 1] - x[i])
    return np.exp((1 - t) * np.log(og[i]) + t * np.log(og[i + 1]))


def afit_var(rm):
    return fits.getdata(f'{CAL}/aliasing/pyr{rm:.1f}_10x10_{N10}modes_dm350_s{S.SEE:.1f}_aliasing.fits').astype(float) ** 2


# ------------------------------------------------------------------------------------------------ 40x40 loop
def _sres(L, F, rows):
    """Stationarised continuous residual spectra (two-sided, nm^2/Hz on nu_ext) of the loop L (modes = rows of the
    spectra) with closed-loop filter F = C / (1 + C P) on L's half grid (any controller, or the Wiener F)."""
    sp = S.spectra()
    # exact on the loop grid f = n +- w (stable form), then interpolated on sp.nu:
    # S_res = S_phi |1 - H F sinc|^2 + |H F|^2 (S_p - sinc^2 S_phi),  H = sinc(f) exp(-2 i pi f Delta)
    St = bk.t(sp.S['pp'][rows].real.astype(float), bk.F64, DEV)
    fs, rs = [], []
    for n in range(NUMAX // int(S.FS) + 1):
        for sg in ((1,) if n == 0 else (1, -1)):
            f = n + sg * L.w
            Fw = F if sg > 0 else F.conj()
            Sphi = C._interp(St, sp.dnu, f.abs() * S.FS) * S.FS                 # per cycle/frame
            s2 = torch.sinc(f)
            HF = s2 * torch.exp(-2j * np.pi * f * L.Delta) * Fw
            fs.append(f)
            rs.append(Sphi * (1 - HF * s2).abs() ** 2 + HF.abs() ** 2 * (L.Sp - s2 ** 2 * Sphi).clamp_min(0))
    f = torch.cat(fs)
    o = torch.argsort(f)
    f, R = f[o], torch.cat(rs, 1)[:, o]
    x = bk.t(nu_ext(), bk.F64, DEV) / S.FS
    i = torch.clamp(torch.searchsorted(f, x) - 1, 0, len(f) - 2)
    t = ((x - f[i]) / (f[i + 1] - f[i])).clamp(0, 1)
    Sres = bk.n(((1 - t) * R[:, i] + t * R[:, i + 1]) / S.FS).astype(np.float32)
    return Sres


@lru_cache(12)
def stage1(phi):
    """40x40 Wiener design at 1 kHz: per-mode J, og, and the stationarised continuous residual spectra
    (two-sided, nm^2/Hz on sp.nu) of every mode; checks int S_res = J."""
    d, sp = S.design(40, phi), S.spectra()
    L, F = d['loop'], d['F']
    Sres = _sres(L, F, slice(None))
    v = 2 * Sres.sum(-1) * sp.dnu - Sres[:, 0] * sp.dnu
    err = np.abs(v / d['J'] - 1)
    print(f'  stage 1 {phi / S.SUB:.3g} phot/ms/subap: {d["rms"]:.1f} nm; int S_res / J - 1: median {np.median(err):.1e}, max {err.max():.1e}', flush=True)
    return dict(J=d['J'], og=d['og'], Sres=Sres, rms=d['rms'], noise=L.noise.copy())


def alias10(rm, phi):
    """Continuous spectrum of the 10x10 aliasing (closed loop, og-free) of modes 1-54 [nm^2/Hz], and its variance."""
    s1, sp = stage1(phi), S.spectra()
    A2 = crosstalk(rm)[:, N10:] ** 2
    Sm = A2 @ s1['Sres'][N10:]
    og = og10(rm, s1['rms'] ** 2)
    shape = pad(sp.S['aa'][:N10].real / sp.var('aa')[:N10, None])
    Sf = shape * (afit_var(rm) / og ** 2)[:, None]
    return Sm + Sf, og


# ------------------------------------------------------------------------------------------------ covariances
def _cov(Shz, L1, L2):
    """C(tau) = int S(nu) sinc(nu L1) sinc(nu L2) cos(2 pi nu tau) dnu at tau = n D12, n = 0..NFFT/2 (rows: modes)."""
    sp = S.spectra()
    nh = NFFT // 2 + 1
    X = torch.zeros((Shz.shape[0], nh), dtype=bk.F64, device=DEV)
    k = Shz.shape[1]
    nu = bk.t(np.arange(k) * sp.dnu, bk.F64, DEV)
    X[:, :k] = bk.t(np.asarray(Shz, float), bk.F64, DEV) * torch.sinc(nu * L1) * torch.sinc(nu * L2)
    return torch.fft.irfft(X, n=NFFT) * NFFT * sp.dnu


def _at(c, tau):
    """c (M, NFFT) at integer lags tau (any shape) [D12 units], even function."""
    t = torch.as_tensor(np.abs(np.asarray(tau)), device=DEV).long()
    return c[:, t]


def periodic_bound(m, Sphi, E10=None, n10=None, E40=None, n40=None, T1=0.1, T2=0.3):
    """Mean over the m phases of the residual variance [nm^2] per mode (rows of Sphi).
    E10 / E40: continuous error spectra (aliasing) of the 10x10 / 40x40, n10 / n40: white noise per frame [nm^2];
    None: sensor absent. T1, T2: memory [s] of the 10x10 and 40x40 regressors."""
    Lf = 12 // m                                     # 10x10 frame and hold [D12]
    Ls = 12
    use10, use40 = E10 is not None, E40 is not None
    sec = lambda L: L * D12
    cp = {}
    if use10:
        cp['ff'] = _cov(Sphi, sec(Lf), sec(Lf))
        ce10 = _cov(E10, sec(Lf), sec(Lf))
    if use40:
        cp['ss'] = _cov(Sphi, sec(Ls), sec(Ls))
        cp['ts'] = _cov(Sphi, sec(Lf), sec(Ls))
        ce40 = _cov(E40, sec(Ls), sec(Ls))
        if use10:
            cp['fs'] = cp['ts']
    cp['tf'] = cp['ff'] if use10 else _cov(Sphi, sec(Lf), sec(Lf))
    sp = S.spectra()
    var = bk.t(2 * Sphi.sum(-1) * sp.dnu - Sphi[:, 0] * sp.dnu, bk.F64, DEV)
    n1, n2 = int(round(T1 / sec(Lf))), int(round(T2 / sec(Ls)))
    J = 0
    for p in range(m):
        s = (p + 1) * Lf + 6                         # hold start; 10x10 frame p ends at (p + 1) Lf
        ct = s + Lf / 2
        cf = [(p - i + 0.5) * Lf for i in range(n1)] if use10 else []
        b0 = int(np.floor((s - 12 - 6) / Ls)) - 1    # last 40x40 frame: [b Ls + 6, (b + 1) Ls + 6], ends <= s - 12
        cs = [(b0 - i + 0.5) * Ls + 6 for i in range(n2)] if use40 else []
        cf, cs = np.array(cf), np.array(cs)
        blocks, x = [], []
        if use10:
            Gff = _at(cp['ff'], cf[:, None] - cf[None]) + _at(ce10, cf[:, None] - cf[None])
            Gff = Gff + torch.eye(len(cf), device=DEV, dtype=bk.F64) * bk.t(n10, bk.F64, DEV)[:, None, None]
            x.append(_at(cp['tf'], ct - cf))
        if use40:
            Gss = _at(cp['ss'], cs[:, None] - cs[None]) + _at(ce40, cs[:, None] - cs[None])
            Gss = Gss + torch.eye(len(cs), device=DEV, dtype=bk.F64) * bk.t(n40, bk.F64, DEV)[:, None, None]
            x.append(_at(cp['ts'], ct - cs))
        if use10 and use40:
            Gfs = _at(cp['fs'], cf[:, None] - cs[None])
            G = torch.cat([torch.cat([Gff, Gfs], 2), torch.cat([Gfs.transpose(1, 2), Gss], 2)], 1)
        else:
            G = Gff if use10 else Gss
        x = torch.cat(x, 1)
        J = J + var - (x * torch.linalg.solve(G, x[..., None])[..., 0]).sum(-1)
    return bk.n(J / m)


# ------------------------------------------------------------------------------------------------ the two systems
def fusion(phi, rm, m, phi10=None):
    """per-mode J (350) of the fused system; phi: 40x40 flux, phi10: 10x10 flux (default: phi, i.e. each the full flux)."""
    s1, sp = stage1(phi), S.spectra()
    E10, og = alias10(rm, phi)
    n10 = noise10(rm, (phi if phi10 is None else phi10) / m) / og ** 2
    a40 = sp.S['aa'][:N10].real * (S.alias_var(40)[:N10] / (s1['og'][:N10] ** 2 * sp.var('aa')[:N10]))[:, None]
    J = s1['J'].copy()
    J[:N10] = periodic_bound(m, pad(sp.S['pp'][:N10].real), E10, n10, pad(a40), s1['noise'][:N10])
    return J


def cascade(phi, rm, m):
    """per-mode J (350): 40x40 alone, then an LTI 10x10 loop (Wiener bound) on its residual of modes 1-54."""
    s1, sp = stage1(phi), S.spectra()
    E10, og = alias10(rm, phi)
    r = A.ModalSpectra(nu_ext(), dict(pp=s1['Sres'][:N10].astype(float), aa=E10.astype(float)), params=dict(atm=dict(r0=sp.r0)))
    L = C.Loop(r, 1000.0 * m, 1 + 0.5 * m, alias_scale=1.0, noise=noise10(rm, phi / m) / og ** 2)
    J = s1['J'].copy()
    sp_ = S.spectra()
    lost = s1['J'][:N10] - (2 * s1['Sres'][:N10].sum(-1) - s1['Sres'][:N10, 0]) * sp_.dnu    # DM steps above NUMAX
    J[:N10] = L.bound('siso')['J'] + np.maximum(lost, 0)
    return J


def check():
    """periodic_bound with the 40x40 alone (m = 1) must give the Loop bound."""
    phi = S.PHI['mid']
    s1, sp = stage1(phi), S.spectra()
    j = np.array([0, 1, 10, 40])
    a40 = sp.S['aa'][j].real * (S.alias_var(40)[j] / (s1['og'][j] ** 2 * sp.var('aa')[j]))[:, None]
    for T2 in (0.3, 0.6):
        Jp = periodic_bound(1, pad(sp.S['pp'][j].real), E40=pad(a40), n40=s1['noise'][j], T2=T2)
        print('check 40x40 alone, T2', T2, ': periodic / Loop bound', np.round(Jp / s1['J'][j], 4))


if __name__ == '__main__' and len(__import__('sys').argv) == 1:
    check()


GRID = f'{OUT}/multi_grid.npz'


def grid():
    """J per mode for 40x40 alone, fusion and cascade on (flux, rate m, 10x10 rMod); cached."""
    if os.path.exists(GRID):
        return dict(np.load(GRID))
    phis, ms, rms_ = S.PHIS, np.array([1, 2, 3]), np.arange(6)
    J40 = np.array([stage1(p)['J'] for p in phis])
    Jf = np.zeros((len(phis), len(ms), len(rms_), S.NM[40]))
    Jc = np.zeros_like(Jf)
    for i, p in enumerate(phis):
        for a, m in enumerate(ms):
            for b, rm in enumerate(rms_):
                Jf[i, a, b], Jc[i, a, b] = fusion(p, rm, m), cascade(p, rm, m)
            print(f'  {p / S.SUB:7.1f} phot/ms/subap, {m} kHz: fusion', np.round(np.sqrt(Jf[i, a].sum(-1)), 1),
                  'cascade', np.round(np.sqrt(Jc[i, a].sum(-1)), 1), '40 alone', round(float(np.sqrt(J40[i].sum())), 1), flush=True)
    np.savez(GRID, phis=phis, ms=ms, rms=rms_, J40=J40, Jf=Jf, Jc=Jc)
    return dict(np.load(GRID))


if __name__ == '__main__' and len(__import__('sys').argv) > 1 and __import__('sys').argv[1] == 'grid':
    grid()


SPLIT = f'{OUT}/split_grid.npz'
U = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])


def split(rm=0, m=2):
    """10x10 at rMod rm, m kHz: J per mode for fusion with the total flux split (10x10 gets u), and the 40x40 alone
    with 1x and 2x flux (the double-flux fusion is in grid()); cached."""
    if os.path.exists(SPLIT):
        return dict(np.load(SPLIT))
    phis = S.PHIS
    Js = np.zeros((len(phis), len(U), S.NM[40]))
    J2 = np.array([S.design(40, 2 * p)['J'] for p in phis])
    for i, p in enumerate(phis):
        for k, u in enumerate(U):
            Js[i, k] = fusion((1 - u) * p, rm, m, phi10=u * p)
            stage1.cache_clear()
        print(f'  split {p / S.SUB:7.1f} phot/ms/subap:', np.round(np.sqrt(Js[i].sum(-1)), 1), flush=True)
    np.savez(SPLIT, phis=phis, U=U, Js=Js, J2=J2, rm=rm, m=m)
    return dict(np.load(SPLIT))


if __name__ == '__main__' and len(__import__('sys').argv) > 1 and __import__('sys').argv[1] == 'split':
    split()


# ------------------------------------------------------------------------------------------------ fixed controllers
def stage1_ctrl(phi, kind, chunk=50):
    """40x40 with a fixed controller (kind of ao_control.optimize, e.g. 'int') on every mode, re-optimised at the
    converged OG of that controller (as saeb_figures.ctrl_terms): per-mode J, og, residual spectra; cached."""
    f = f'{OUT}/stage1_{kind}_40x40_{S.NM[40]}modes_{phi:.2e}.npz'
    if os.path.exists(f):
        return dict(np.load(f))
    og, sp = S.design(40, phi, kind)['og'], S.spectra()
    J, Sres = [], []
    for i in range(0, S.NM[40], chunk):
        m = np.arange(i, min(i + chunk, S.NM[40]))
        L = C.Loop(sp, S.FS, S.DELTA, alias_var=S.alias_var(40), og=og, noise=S.noise0(40, phi) / og ** 2, modes=m)
        c = L.optimize(kind)
        CC = L._poly(bk.t(c.b, bk.F64, DEV)) / L._poly(bk.t(c.a, bk.F64, DEV))
        J.append(L.cost(c))
        Sres.append(_sres(L, CC / (1 + CC * L.Pd), m))
        del L
        torch.cuda.empty_cache()
    J, Sres = np.concatenate(J), np.concatenate(Sres)
    v = 2 * Sres.sum(-1) * sp.dnu - Sres[:, 0] * sp.dnu
    print(f'  stage 1 {kind} {phi / S.SUB:.3g} phot/ms/subap: {np.sqrt(J.sum()):.1f} nm; int S_res / J - 1: median '
          f'{np.median(np.abs(v / J - 1)):.1e} (max {np.abs(v / J - 1).max():.1e}, DM steps above NUMAX)', flush=True)
    np.savez(f, J=J, og=og, Sres=Sres, rms=np.sqrt(J.sum()))
    return dict(np.load(f))


def cascade_ctrl(phi, kind, rm=0, m=2):
    """cascade() with the same fixed controller kind in both stages: 40x40 (stage1_ctrl), then a 10x10 at m kHz
    optimised on the residual of modes 1-54. Returns per-mode J (350) of the 40x40 alone and of the cascade."""
    s1, sp = stage1_ctrl(phi, kind), S.spectra()
    A2 = crosstalk(rm)[:, N10:] ** 2
    og = og10(rm, float(s1['rms']) ** 2)
    shape = pad(sp.S['aa'][:N10].real / sp.var('aa')[:N10, None])
    E10 = A2 @ s1['Sres'][N10:] + shape * (afit_var(rm) / og ** 2)[:, None]
    r = A.ModalSpectra(nu_ext(), dict(pp=s1['Sres'][:N10].astype(float), aa=E10.astype(float)), params=dict(atm=dict(r0=sp.r0)))
    L = C.Loop(r, 1000.0 * m, 1 + 0.5 * m, alias_scale=1.0, noise=noise10(rm, phi / m) / og ** 2)
    c = L.optimize(kind)
    lost = s1['J'][:N10] - (2 * s1['Sres'][:N10].sum(-1) - s1['Sres'][:N10, 0]) * sp.dnu    # DM steps above NUMAX
    J = s1['J'].copy()
    J[:N10] = L.cost(c) + np.maximum(lost, 0)
    print(f'  cascade {kind} {phi / S.SUB:.3g} phot/ms/subap: 40x40 {np.sqrt(s1["J"].sum()):.1f} -> {np.sqrt(J.sum()):.1f} nm, '
          f'10x10 gains {np.round(c.b[[0, 1, 10, 53], 0], 2).tolist()}', flush=True)
    return s1['J'], J
