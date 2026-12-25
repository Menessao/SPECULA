"""
LBT (SOUL dx / sx) semi-analytical error budget (SAEB): copy of config/ekarus/eb_ekarus.py with the LBT parameters.
Leaky, IIR2 and the Wiener bound vs incident flux and seeing, each controller at its own best modulation radius, frame
rate and EMCCD setting for every flux. Samplings = CCD binnings 1-4 of the SOUL 40x40 frame, with the SPECULA products
of main_error_budget_lbt.py in calibration/SOUL/eb_<side> (aliasing/, optgains/, rec/, pupils/): 40x40 / 600 or 500
modes, 20x20 / 250, 13x13 (13.3) / 100, 10x10 / 54. Signals: slopes (sx, sy), global flux normalisation.

usage (from config/lbt_eb, specula env; AO_DEVICE=cuda:N picks the GPU):
  python eb_lbt.py [options] run                  # everything below, sequentially, in one process
  python eb_lbt.py [options] search KIND SEEING   # best (rMod, fs, EMCCD) per flux: wiener full grid, others local search
  python eb_lbt.py [options] best KIND SEEING     # exact all-mode residuals + term split at the optima
  python eb_lbt.py [options] plot                 # figures + table of one configuration
  python eb_lbt.py compare 40x40_350modes 20x20_220modes ...   # totals of several configurations
  python eb_lbt.py [--throughput 0.32 --band-center 750 --bandwidth 300 --diameter 8.222 --obstruction 0.11
                    --sr-wavelength 1650] sr 40x40_600modes 20x20_250modes   # SR vs guide-star magnitude (Vega)
  bash run_eb_lbt.sh SIDE NSUB NMODES [GPU_A GPU_B]   # the same as 'run', parallel on two GPUs
options: --side dx --nsub 40 --nmodes 600 --seeings 0.7 1 1.3 --rmods 0 2 3 4
         --fs 50 100 200 300 500 750 1000 1200 1400 1700
         --flux-e ... (photoelectrons per ms per 40x40 subap; default 0.01 ... 1000 in half decades, m ~ 18.3 ... 5.8)
         --latency 1.1718e-3 --readout 2.4e-4 --phot-per-e 1 --kinds ...
Every stage is resumable and caches every design (search_*.json): extending a grid only computes the new points. The
physical parameters (latency, photons per e-, cameras) are stored in config.json and must match the existing results.

Model (= saeb_figures.py, the SAEB deck):
- ASSUMPTION: modal crosstalk is not in the budget (within 3 % of the SPECULA in-band residual without it, see
  "Physics and assumptions" in saeb_core/README.md).
- flux: INCIDENT photons per ms per subaperture of the 40x40 grid (D/40 x D/40, the same unit for every sampling, so the
  configurations compare at equal stellar flux), BEFORE the loss outside the four pupils; converted to photoelectrons with
  PHOT_PER_E (default 1: the camera's 24 is an ADU conversion factor, not a QE, user 2026-12-17; results computed
  with 24 were relabelled, the physics depends on photoelectrons only); the noise uses flux x in-pupil fraction (null
  frame of that rMod and seeing), so low modulation pays the loss. The grid is given in photoelectrons (--flux-e) and
  stored as incident photons. The default grid stops at the m = 0 flux (no brighter star is computed).
- delay: one frame of WFS integration + the CCD readout (240 us at 40x40, / binning) + a fixed latency (RTC, ASM):
  Delta = 1 + (latency + readout / binning) fs frames (exact fractional plant); 2 ms = 3.4 frames at 40x40, 1700 Hz.
- noise: EMCCD, shot + read noise per (binned) pixel per frame, through the reconstructor of that rMod; a slope sums the
  variances of its 4 pixels and sx, sy of a subaperture are correlated (full per-subaperture 2 x 2 covariance); two settings chosen per
  flux like rMod and fs: 'em600' (gain 600: RON 0.4 e-, excess noise F^2 = 2 on the photon-noise variance) or 'g1'
  (gain 1: RON 80 e-, no excess noise; not designed where its noise is larger on every mode: exact, the optimal residual
  cannot be smaller).
- aliasing: calibrated power per mode (SPECULA, that rMod and seeing) x spectral shape of the linear pyramid model,
  divided once by the OG of the perfect-correction level (the condition of that calibration), not by the loop OG.
- optical gains: fixed point residual <-> OG between the calibrated correction levels of levels.py (ln OG linear in the mode-weighted residual sum (j / N) sigma_j^2; first level = perfect correction, zero residual);
  og_extrap = 'below' / 'above' when the loop residual is outside the calibrated range ('above' is the doubtful one:
  OG extrapolated to a larger residual than any calibration; 'below' takes the OG of the first level).
- fitting: KL Monte Carlo (1000 screen pairs, basis of the side) after NMODES modes, + analytic variance finer
  than the 4.17 cm pupil grid (18 nm at 1.0"), x (seeing / 1)^(5/3); the same for
  every controller.
- terms of a controller: lag = turbulence alone, aliasing = aliasing alone, noise = noise alone (independent sources:
  they add up exactly to the loop residual); total = fitting + lag + aliasing + noise.
- search: Wiener: full (rMod, fs) grid with the OG fixed point. Leaky / IIR2: local search from the Wiener optimum
  (move to the best of the 4 neighbours in the (rMod, fs) grid while it improves), each point designed on 48 modes
  (interpolated in between, as the deck's design()) in ONE pass at the OG of the Wiener solution at that point, and
  only for the EMCCD settings within 1 % of the best one for Wiener. 'best' then runs the full OG fixed point with every
  mode optimised at the optimum (its log compares with the search value).
"""
import os
import json
import time
import argparse
from functools import lru_cache
import numpy as np
import torch
from astropy.io import fits
import lbt_setup as L                        # first: puts config/saeb_core on the path, LBT sides
import ao_spectra as A
import ao_control as C
from sampling import check_sampling
import lbt_common as S
import levels as LV
from levels import CALIB_LEVELS as GRID_LEVELS   # perfect correction + closed loops (saeb_core/loop_levels.py)
import loop_levels as LL
from specula.mmlib.utils import seeing_tag

ROOTS = '/raid1/mmenessini/results/lbt/eb_lbt'      # one folder per side; spectra/ and fitting shared within a side
ROOT, CAL, SIDE = None, None, None
SUB = S.SUB                    # subapertures of the 40x40 grid: flux unit, whatever the sampling
CAMS = dict(em600=(2.0, 0.4 ** 2), g1=(1.0, 80.0 ** 2))   # (photon-noise variance factor F^2, RON variance [e-^2])
KINDS = ('wiener', 'leaky', 'iir2')
cal = lambda *p: S.cal(SIDE, *p)

# configuration (set by configure())
N, NMODES, LAT, READOUT, PHOT_PER_E = 40, 600, 1.1718e-3, 2.4e-4, 1.0
SEEINGS = (0.7, 1.0, 1.3)
RMODS = (0.0, 2.0, 3.0, 4.0)
FSS = (50.0, 100.0, 200.0, 300.0, 500.0, 750.0, 1000.0, 1200.0, 1400.0, 1700.0)
FLUX = PHOT_PER_E * np.logspace(-2, 3, 11)
OUT, SUBM = None, None


def configure(side='dx', nsub=40, nmodes=600, seeings=SEEINGS, rmods=RMODS, fs=FSS, flux_e=tuple(np.logspace(-2, 3, 11)),
              latency=1.1718e-3, readout=2.4e-4, phot_per_e=1.0, check=True):
    global N, NMODES, LAT, READOUT, PHOT_PER_E, SEEINGS, RMODS, FSS, FLUX, OUT, SUBM, SIDE, ROOT, CAL
    SIDE, ROOT, CAL = side, f'{ROOTS}/{side}', L.ROOT[side]
    N, NMODES, LAT, READOUT, PHOT_PER_E = int(nsub), int(nmodes), float(latency), float(readout), float(phot_per_e)
    SEEINGS, RMODS, FSS = (tuple(sorted(float(x) for x in v)) for v in (seeings, rmods, fs))
    FLUX = PHOT_PER_E * np.array(sorted(float(x) for x in flux_e))
    check_sampling(L.YML[SIDE], SEEINGS)
    OUT = f'{ROOT}/{N}x{N}_{NMODES}modes'
    SUBM = np.unique(np.round(np.geomspace(1, NMODES, 48)).astype(int)) - 1
    for c in (spectra, inpupil, slope_weights, noise_terms, alias_var, og_table, fitting, _wiener_evals, _folded):
        c.cache_clear()
    os.makedirs(OUT, exist_ok=True)
    phys = dict(side=SIDE, nsub=N, nmodes=NMODES, latency=LAT, readout=READOUT, phot_per_e=PHOT_PER_E, cams=CAMS)
    f = f'{OUT}/config.json'
    if os.path.exists(f):
        old = json.load(open(f))
        if check and {k: old.get(k) for k in phys} != json.loads(json.dumps(phys)):
            raise SystemExit(f'{f}: physical parameters {old} differ from {phys}: use another --root or delete the results')
    json.dump(dict(phys, seeings=SEEINGS, rmods=RMODS, fs=FSS, flux_e=list(FLUX / PHOT_PER_E)), open(f, 'w'), indent=1)


def delay(fs):
    return 1.0 + (LAT + READOUT / L.BINNING[N]) * fs


def flux_label():
    return 'Incident flux [phot/ms/subap$_{40×40}$]'


# ------------------------------------------------------------------------------------------------ inputs
@lru_cache(None)
def spectra(rm):
    f = f'{ROOT}/spectra/spectra_{N}_{NMODES}modes_rmod{rm:.1f}.fits'
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        L.lbt(SIDE, N, rm, S.SEE, n_modes=NMODES, n_block=1).save(f)
    return A.ModalSpectra.load(f)


def tag(rm, s):
    return f'pyr{rm:.1f}_{N}x{N}_{NMODES}modes_s{seeing_tag(s)}'


@lru_cache(None)
def inpupil(rm, s):
    fr = cal('aliasing', tag(rm, s) + '_frame_null.fits')
    ind = fits.getdata(f'{CAL}/pupils/pyr_pupdata_{N}x{N}.fits', 1)
    assert ind.max() < fr.size, 'pupdata indices and null frame on different pixel grids'
    return fr.ravel()[ind[ind >= 0].astype(int)].sum() / fr.sum()


@lru_cache(None)
def slope_weights(rm, s):
    """per subaperture, null frame of that rMod and seeing: u = (A+B+C+D) / (4 m), w = (B+D-A-C) / (4 m), m = mean
    flux per valid pixel. Per frame, at fl photoelectrons per valid pixel: var(sx) = var(sy) = u / (4 fl) + ron / (4 fl^2),
    cov(sx, sy) = w / (4 fl) (sx = A+B-C-D, sy = B+C-A-D over the mean flux per subaperture, = 4 fl)."""
    fr = cal('aliasing', tag(rm, s) + '_frame_null.fits').ravel()
    ind = fits.getdata(f'{CAL}/pupils/pyr_pupdata_{N}x{N}.fits', 1).astype(int)
    a, b, c, d = (fr[ind[:, q]] for q in range(4))
    m = (a + b + c + d).mean() / 4
    return (a + b + c + d) / (4 * m), (b + d - a - c) / (4 * m)


@lru_cache(None)
def noise_terms(rm, s, flux, fs, cam):
    """per-mode (shot incl. excess noise, read) noise variances [nm^2 per frame], unit OG; flux: incident phot/ms/subap40.
    Slopes: per-subaperture 2 x 2 covariance (see slope_weights) through the reconstructor (sx block, then sy block)."""
    R = fits.getdata(f'{CAL}/rec/pyr{rm:.1f}_{N}x{N}_{NMODES}modes.fits', 1).astype(float)
    nv = R.shape[1] // 2
    Rx, Ry = R[:, :nv], R[:, nv:]
    u, w = slope_weights(rm, s)
    fl = flux / PHOT_PER_E * SUB * 1000.0 / fs * inpupil(rm, s) / S.npix(SIDE, N)   # photoelectrons per valid pixel per frame
    enf, ron = CAMS[cam]
    shot = ((Rx ** 2 + Ry ** 2) @ u + 2 * (Rx * Ry) @ w) / (4 * fl)
    return enf * shot, (Rx ** 2 + Ry ** 2).sum(1) * ron / (4 * fl ** 2)


def noise0(rm, s, flux, fs, cam):
    return sum(noise_terms(rm, s, flux, fs, cam))


def g1_useful(rm, s, flux, fs):
    return bool(np.any(noise0(rm, s, flux, fs, 'g1') < noise0(rm, s, flux, fs, 'em600')))


@lru_cache(None)
def alias_var(rm, s):
    return cal('aliasing', tag(rm, s) + '_aliasing.fits') ** 2


def og_file(rm, s, c):
    return f'{CAL}/optgains/pyr{rm:.1f}_{N}x{N}_s{seeing_tag(s)}_{NMODES}modes_{LV.tag(c)}_og_pl.fits'


def pcim_file(rm, s, c):
    return f'{CAL}/pcim/pyr{rm:.1f}_{N}x{N}_s{seeing_tag(s)}_{NMODES}modes_{LV.tag(c)}_simpc_pl.fits'


def og_calibrated(rm, s, c):
    """OG of one calibrated level: diag(R . IM_PC) saved by main_error_budget.py."""
    return fits.getdata(og_file(rm, s, c))[:NMODES].astype(float)


@lru_cache(None)
def og_table(rm, s):
    """(mode-weighted residual [nm^2] (LL.mode_weighted), OG per mode) of the levels, sorted; every r2 of og_of / og_range is mode-weighted"""
    lam = spectra(rm).var('pp')[:NMODES] * (s / S.SEE) ** (5 / 3)        # turbulence: the same for every rMod
    r2 = np.array([LL.residual(CAL, rm, N, s, NMODES, c) if LL.is_loop(c) else LL.mode_weighted((1 - LV.correction(c, SIDE, NMODES)[:NMODES]) ** 2 * lam)
                   for c in GRID_LEVELS[N]])
    og = np.array([og_calibrated(rm, s, c) for c in GRID_LEVELS[N]], float)
    i = np.argsort(r2)
    return r2[i], og[i]


def og_range(rm, s, r2):
    x = og_table(rm, s)[0]
    return 'below' if r2 < x[0] else 'above' if r2 > x[-1] else ''


_og_warned = set()


def og_of(rm, s, r2):
    x, og = og_table(rm, s)
    if r2 <= x[0]:                         # gentler than the first level: its OG (no extrapolation)
        return og[0].copy(), og_range(rm, s, r2)
    i = int(np.clip(np.searchsorted(x, r2) - 1, 0, len(x) - 2))
    t = (r2 - x[i]) / (x[i + 1] - x[i])
    out = np.exp((1 - t) * np.log(og[i]) + t * np.log(og[i + 1]))
    up = out > og[-1]
    if r2 > x[-1] and up.any() and (rm, s) not in _og_warned:
        # beyond the largest calibrated residual the OG should not grow: flag the (unphysical) extrapolation
        _og_warned.add((rm, s))
        print(f'  WARNING: pyr{rm:.1f} {N}x{N} {s}": mode-weighted residual {np.sqrt(r2):.0f} nm above the largest calibrated '
              f'{np.sqrt(x[-1]):.0f} nm, extrapolated OG above the last level on {int(up.sum())} modes '
              f'(max {out.max():.2f}); warned once per rMod and seeing', flush=True)
    return out, og_range(rm, s, r2)


@lru_cache(None)
def fitting(s):
    f = f'{ROOT}/fitting_kl_s{seeing_tag(S.SEE)}.npy'
    if not os.path.exists(f):
        os.makedirs(ROOT, exist_ok=True)
        np.save(f, S.fitting_variance(SIDE))
    atm = A.atmosphere(L.YML[SIDE], S.SEE)              # + the turbulence finer than the pupil grid of the screens
    return (float(np.load(f)[NMODES - 1]) + A.unsampled_variance(atm, L.load_basis(SIDE)[1].shape[0])) * (s / S.SEE) ** (5 / 3)


def og_perfect(rm, s):
    """OG with every controlled mode perfectly removed = the condition of the aliasing calibration: the calibrated
    aliasing / og_perfect^2 is the true (phase) aliasing, the same for every loop residual (check_alias_og.py, 2026-12-24)."""
    x, og = og_table(rm, s)
    assert x[0] == 0, 'the perfect-correction level is missing from levels.GRID_LEVELS'
    return og[0]


@lru_cache(4)
def _folded(rm, s, fs, modes):
    return C.Loop(spectra(rm), fs, delay(fs), alias_var=alias_var(rm, s), alias_og=og_perfect(rm, s), r0=A.r0_from_seeing(s),
                  modes=None if modes is None else np.array(modes))


def loop(rm, s, fs, noise, modes=None):
    """noise: per-mode variance in phase units (/ OG^2): all that depends on the OG and on the flux, the folded spectra are reused"""
    return _folded(rm, s, fs, None if modes is None else tuple(int(m) for m in modes)).with_noise(noise)


def design(rm, s, fs, flux, kind, cam, r2=None, max_it=25):
    """OG fixed point; fixed controllers on SUBM, per-mode J interpolated (= saeb_figures._design).
    r2 in: mode-weighted residual of the start; out: r2 = total in-band variance, w2 = the mode-weighted one.
    max_it = 1 with r2 = the Wiener residual: one design at the OG of the Wiener solution (the search)."""
    r2 = r2 or og_table(rm, s)[0][0]
    nz = noise0(rm, s, flux, fs, cam)
    c = None
    for it in range(max_it):
        og, ext = og_of(rm, s, r2)
        L = loop(rm, s, fs, nz / og ** 2)
        Jb = L.bound('siso')['J']
        if kind == 'wiener':
            J = Jb
        else:
            c = loop(rm, s, fs, nz / og ** 2, SUBM).optimize(kind, start=c)
            ratio = np.where(np.isfinite(c.J), c.J, 1e30) / Jb[SUBM]
            J = Jb * np.exp(np.interp(np.log(np.arange(NMODES) + 1), np.log(SUBM + 1), np.log(ratio)))
        new = LL.mode_weighted(J)
        del L
        if abs(new - r2) < 1e-3 * r2:                        # r2 = 0 at the start (perfect level)
            break
        r2 = new
    torch.cuda.empty_cache()
    return dict(r2=float(J.sum()), w2=new, og=og, og_extrap=og_range(rm, s, new), it=it + 1)


# ------------------------------------------------------------------------------------------------ search
def _key(rm, fs, x):
    return f'{rm:.1f}|{fs:.0f}|{x:.4g}'


def _file(kind, s):
    return f'{OUT}/search_{kind}_s{seeing_tag(s)}.json'


def _load(kind, s):
    f = _file(kind, s)
    return json.load(open(f)) if os.path.exists(f) else dict(evals={}, best={})


def _save(kind, s, store):
    f = _file(kind, s)
    json.dump(store, open(f + '.tmp', 'w'), indent=0)
    os.replace(f + '.tmp', f)


MODEL = 'alias / og_perfect^2, OG calibrated on closed loops, mode-weighted residual, fitting + unsampled turbulence (2026-12-24)'


def _check_model(kind, s, store):
    """the cached designs must come from the same model: never mix them with the results of an older one."""
    if store['evals'] and store.get('model') != MODEL:
        raise SystemExit(f'{_file(kind, s)}: computed with an older model ({store.get("model", "alias / og_loop^2")}); '
                         f'move or delete the results of {OUT} before running the search again')
    store['model'] = MODEL


def evaluate(kind, s, a, b, x, store):
    """total residual variance [nm^2] incl. fitting at (RMODS[a], FSS[b], flux x), best EMCCD setting; cached in store."""
    rm, fs = RMODS[a], FSS[b]
    k = _key(rm, fs, x)
    if k not in store['evals']:
        t0, res = time.time(), {}
        for cam in cams(kind, s, k, rm, x, fs):
            w = warm(s, k, cam) if kind != 'wiener' else None
            d = design(rm, s, fs, x, kind, cam, w, max_it=1 if w else 25)
            res[cam] = dict(total=d['r2'] + fitting(s), w2=d['w2'], og_min=float(d['og'].min()), og_max=float(d['og'].max()),
                            og_extrap=d['og_extrap'], it=d['it'])
        store['evals'][k] = res
        _save(kind, s, store)
        c = min(res, key=lambda c: res[c]['total'])
        print(f'  {kind} {s}" {x:.3g} phot/ms/subap rMod {rm:.0f} {fs:.0f} Hz: {np.sqrt(res[c]["total"]):.2f} nm ({c}, '
              f'{time.time() - t0:.0f} s)', flush=True)
    res = store['evals'][k]
    c = min(res, key=lambda c: res[c]['total'])
    return res[c]['total'], c


@lru_cache(None)
def _wiener_evals(s):
    return _load('wiener', s)['evals']


def cams(kind, s, k, rm, x, fs):
    """EMCCD settings to design: g1 only where its noise is smaller on some mode; for leaky / IIR2 only the settings
    within 1 % (variance) of the best one for the Wiener bound at the same point."""
    out = [c for c in CAMS if c != 'g1' or g1_useful(rm, s, x, fs)]
    w = _wiener_evals(s).get(k) if kind != 'wiener' else None
    if w:
        best = min(v['total'] for v in w.values())
        out = [c for c in out if c in w and w[c]['total'] <= 1.01 * best]
    return out


def warm(s, k, cam):
    """mode-weighted loop variance of the Wiener design at the same point: start of the OG fixed point of leaky / IIR2."""
    e = _wiener_evals(s).get(k, {}).get(cam)
    return e['w2'] if e else None


def _set_best(kind, s, x, a, b, store):
    tot, cam = evaluate(kind, s, a, b, x, store)
    store['best'][f'{x:.4g}'] = dict(rmod=RMODS[a], fs=FSS[b], cam=cam, total=tot)
    _save(kind, s, store)
    print(f'{kind} {s}" {x:.3g} phot/ms/subap: best rMod {RMODS[a]:.0f}, {FSS[b]:.0f} Hz, {cam}: {np.sqrt(tot):.2f} nm', flush=True)


def run_search(kind, s):
    """Best (rMod, fs, EMCCD setting) per flux. Wiener: full grid (cheap). Leaky / IIR2: local search from the Wiener
    optimum: the 4 neighbours (one step in rMod or fs) are evaluated, move to the best one while it improves."""
    store = _load(kind, s)
    _check_model(kind, s, store)
    if kind == 'wiener':
        for x in FLUX[::-1]:
            T = np.array([[evaluate(kind, s, a, b, x, store)[0] for b in range(len(FSS))] for a in range(len(RMODS))])
            _set_best(kind, s, x, *np.unravel_index(np.argmin(T), T.shape), store)
        return
    _wiener_evals.cache_clear()
    ref = _load('wiener', s)['best']
    for x in FLUX[::-1]:
        p = ref[f'{x:.4g}']
        a, b = RMODS.index(p['rmod']), FSS.index(p['fs'])
        while True:
            nb = [(a + da, b + db) for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1))
                  if 0 <= a + da < len(RMODS) and 0 <= b + db < len(FSS)]
            J0 = evaluate(kind, s, a, b, x, store)[0]
            Jn = [evaluate(kind, s, i, j, x, store)[0] for i, j in nb]
            if min(Jn) >= J0:
                break
            a, b = nb[int(np.argmin(Jn))]
        _set_best(kind, s, x, a, b, store)


# ------------------------------------------------------------------------------------------------ exact optima
def bk_n(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def exact(rm, s, fs, flux, kind, cam, chunk=50):
    """all modes optimised at the converged OG; per-mode lag, aliasing, noise [nm^2] (+ IIR coefficients)."""
    d = design(rm, s, fs, flux, kind, cam, warm(s, _key(rm, fs, flux), cam) if kind != 'wiener' else None)
    og, nz = d['og'], noise0(rm, s, flux, fs, cam)
    out, B, Aa = [], [], []
    for i in range(0, NMODES, chunk):
        m = np.arange(i, min(i + chunk, NMODES))
        full = loop(rm, s, fs, nz / og ** 2, m)
        turb = C.Loop(spectra(rm), fs, delay(fs), alias_scale=0.0, r0=A.r0_from_seeing(s), modes=m)
        tal = loop(rm, s, fs, 0.0, m)                                      # turbulence + aliasing, no noise
        if kind == 'wiener':
            F = full.bound('siso', return_filter=True)['F']
            Jf, Jt, Ja = (bk_n(x.cost_F(F)) for x in (full, turb, tal))
        else:
            c = full.optimize(kind)
            Jf, Jt, Ja = full.cost(c), turb.cost(c), tal.cost(c)
            B.append(c.b), Aa.append(c.a)
        out.append(np.stack([Jt, Ja - Jt, Jf - Ja]))
        del full, turb, tal
        torch.cuda.empty_cache()
    T = np.concatenate(out, 1)
    r = dict(terms=T, og=og, og_extrap=og_range(rm, s, LL.mode_weighted(T.sum(0))))
    if B:
        r['b'], r['a'] = np.concatenate(B), np.concatenate(Aa)
    return r


def _best_file(kind, s, x):
    return f'{OUT}/best_{kind}_s{seeing_tag(s)}_flux{x:.3g}.npz'


def run_best(kind, s):
    """exact run at each optimum of the search; redone if the optimum moved (e.g. after extending the grid)."""
    _wiener_evals.cache_clear()
    store = _load(kind, s)
    _check_model(kind, s, store)
    for x in FLUX[::-1]:
        p, f = store['best'][f'{x:.4g}'], _best_file(kind, s, x)
        rm, fs, cam = p['rmod'], p['fs'], p['cam']
        if os.path.exists(f):
            d = np.load(f)
            if (float(d['rmod']), float(d['fs']), str(d['cam'])) == (rm, fs, cam):
                continue
        t0 = time.time()
        r = exact(rm, s, fs, x, kind, cam)
        np.savez(f, rmod=rm, fs=fs, cam=cam, flux=x, fitting=fitting(s), **r)
        tt = np.sqrt(r['terms'].sum(1))
        print(f'{s}" {kind} {x:.3g} phot/ms/subap: rMod {rm:.0f}, {fs:.0f} Hz, {cam}, fit {np.sqrt(fitting(s)):.1f} '
              f'lag {tt[0]:.1f} alias {tt[1]:.1f} noise {tt[2]:.1f} total {np.sqrt(r["terms"].sum() + fitting(s)):.1f} nm '
              f'(search {np.sqrt(p["total"]):.1f}, {time.time() - t0:.0f} s)', flush=True)


# ------------------------------------------------------------------------------------------------ outputs
def table(out_dir=None):
    """best (rMod, fs, camera) and terms [nm rms] per seeing, controller and flux, from the 'best' files of one
    configuration folder (default: the current one). Writes eb_best.json / eb_best.csv there."""
    out_dir = out_dir or OUT
    cfg = json.load(open(f'{out_dir}/config.json'))
    res = {}
    for f in sorted(os.listdir(out_dir)):
        if not (f.startswith('best_') and f.endswith('.npz')):
            continue
        kind, s = f.split('_')[1], f.split('_')[2][1:]
        d = np.load(f'{out_dir}/{f}')
        if not np.isclose(float(d['flux']) / cfg['phot_per_e'], cfg['flux_e'], rtol=1e-3).any():
            continue                                    # cached point outside the configured grid
        t = d['terms'].sum(1)
        fs = float(d['fs'])
        rows = res.setdefault(s, {}).setdefault(kind, [])
        rows.append(dict(flux=float(d['flux']), flux_e=float(d['flux']) / cfg['phot_per_e'], rmod=float(d['rmod']), fs=fs,
                         camera=str(d['cam']), delay_frames=1 + (cfg['latency'] + cfg['readout'] / L.BINNING[cfg['nsub']]) * fs, fitting=np.sqrt(float(d['fitting'])),
                         lag=np.sqrt(t[0]), aliasing=np.sqrt(t[1]), noise=np.sqrt(t[2]),
                         total=np.sqrt(t.sum() + float(d['fitting'])), og_min=float(d['og'].min()),
                         og_max=float(d['og'].max()), og_extrap=_og_flag(d, cfg, float(d['rmod']), float(s), t.sum())))
    for s in res:
        for kind in res[s]:
            res[s][kind].sort(key=lambda r: r['flux'])
    json.dump(res, open(f'{out_dir}/eb_best.json', 'w'), indent=1)
    cols = ('flux', 'flux_e', 'rmod', 'fs', 'camera', 'delay_frames', 'fitting', 'lag', 'aliasing', 'noise', 'total',
            'og_min', 'og_max', 'og_extrap')
    with open(f'{out_dir}/eb_best.csv', 'w') as fh:
        fh.write('seeing,controller,flux_phot_ms_subap40,flux_e_ms_subap40,best_rmod,best_fs_hz,camera,delay_frames,'
                 'fitting_nm,lag_nm,aliasing_nm,noise_nm,total_nm,og_min,og_max,og_extrapolated\n')
        for s in sorted(res):
            for kind in KINDS:
                for r in res[s].get(kind, []):
                    fh.write(','.join([s, kind] + [f'{r[c]:.4g}' if isinstance(r[c], float) else str(r[c]) for c in cols]) + '\n')
    return res, cfg


def _og_flag(d, cfg, rm, s, r2):
    """'below' / 'above' / '' ('?': older result files, which stored a bool)."""
    v = d['og_extrap'] if 'og_extrap' in d else None
    if v is not None and v.dtype.kind == 'U':
        return str(v)
    return '?'


STYLE = dict(wiener=dict(ls='--', marker='o'), leaky=dict(ls='-', marker='^'), iir2=dict(ls='-', marker='s'))


def _log_axes(a):
    a.set_xscale('log')
    a.set_yscale('log')
    a.yaxis.set_major_formatter(S.matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    a.yaxis.set_minor_formatter(S.matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}' if f'{v:.0e}'[0] in '25' else ''))


def plot():
    import matplotlib.pyplot as plt
    tb, cfg = table()
    see = sorted(tb, key=float)
    terms = (('total', 'k'), ('fitting', S.MB), ('lag', S.MO), ('aliasing', S.MY), ('noise', S.MP))
    sub = (f'LBT {SIDE} {N}×{N}, {NMODES} modes, slopes; best rMod, frame rate and EMCCD setting per flux and controller; '
           f'delay 1 frame + {(LAT + READOUT / L.BINNING[N]) * 1e3:.3g} ms, {PHOT_PER_E:g} phot/e$^-$  (×: OG extrapolated above the calibrated residuals)')
    f, ax = S.fig_mm(200, 105, 2, len(see), sharex=True, sharey='row', squeeze=False)
    for c, s in enumerate(see):
        d = tb[s]
        for kind in ('leaky', 'iir2', 'wiener'):
            r = d.get(kind, [])
            x, y = np.array([q['flux'] for q in r]), np.array([q['total'] for q in r])
            ax[0, c].plot(x, y, color=S.CTRL[kind], ms=3.5, label=S.NAME[kind], **STYLE[kind])
            ex = np.array([q['og_extrap'] == 'above' for q in r], bool)
            if ex.any():
                ax[0, c].plot(x[ex], y[ex], 'x', color='k', ms=6, zorder=5)
        r = d.get('iir2', [])
        for key, col in terms:
            ax[1, c].plot([q['flux'] for q in r], [q[key] for q in r], color=col, lw=1.6 if key == 'total' else 1.1,
                          marker='.', ms=4, label=key)
        ax[0, c].set_title(f'seeing {float(s):g}″')
        ax[1, c].set_xlabel(flux_label())
        for a in ax[:, c]:
            _log_axes(a)
    ax[0, 0].set_ylabel('Total residual [nm rms]')
    ax[1, 0].set_ylabel('IIR2 terms [nm rms]')
    ax[0, 0].legend(loc='upper right')
    ax[1, 0].legend(loc='lower left', ncol=2)
    f.suptitle(sub, fontsize=8, color=S.GREY)
    f.savefig(f'{OUT}/eb_budget.png')
    f.savefig(f'{OUT}/eb_budget.pdf')
    plt.close(f)
    f, ax = S.fig_mm(200, 95, 3, len(see), sharex=True, sharey='row', squeeze=False)
    for c, s in enumerate(see):
        for kind in ('leaky', 'iir2', 'wiener'):
            r = tb[s].get(kind, [])
            x = [q['flux'] for q in r]
            kw = dict(color=S.CTRL[kind], ms=3.5, label=S.NAME[kind], alpha=1.0 if kind == 'iir2' else 0.5,
                      lw=1.6 if kind == 'iir2' else 0.9, **STYLE[kind])
            ax[0, c].plot(x, [q['rmod'] for q in r], **kw)
            ax[1, c].plot(x, [q['fs'] for q in r], **kw)
            ax[2, c].plot(x, [1 if q['camera'] == 'g1' else 600 for q in r], **kw)
        ax[0, c].set_title(f'seeing {float(s):g}″')
        ax[2, c].set(xscale='log', xlabel=flux_label())
    ax[0, 0].set(ylabel='best rMod [λ/D]', yticks=RMODS)
    ax[1, 0].set(ylabel='best frame rate [Hz]', yticks=[v for v in FSS if v >= 200])
    ax[2, 0].set(ylabel='EMCCD gain', yscale='log', yticks=[1, 600], yticklabels=['1', '600'], ylim=(0.5, 1500))
    ax[0, 0].legend(loc='upper right')
    f.suptitle(sub, fontsize=8, color=S.GREY)
    f.savefig(f'{OUT}/eb_best.png')
    plt.close(f)
    print('saved', OUT, flush=True)


def compare(names, kinds=('iir2', 'wiener')):
    """totals of several configuration folders (e.g. 40x40_350modes 20x20_220modes) at equal incident flux."""
    import matplotlib.pyplot as plt
    tabs = {n: table(f'{ROOT}/{n}')[0] for n in names}
    see = sorted({s for t in tabs.values() for s in t}, key=float)
    cols = (S.MB, S.MO, S.MY, S.MP, S.MG)
    f, ax = S.fig_mm(200, 60, 1, len(see), sharex=True, sharey=True, squeeze=False)
    for c, s in enumerate(see):
        for (n, t), col in zip(tabs.items(), cols):
            for kind in kinds:
                r = t.get(s, {}).get(kind, [])
                ax[0, c].plot([q['flux'] for q in r], [q['total'] for q in r], color=col, ms=3.5,
                              label=f'{n}, {S.NAME[kind]}', **STYLE[kind])
        ax[0, c].set(title=f'seeing {float(s):g}″', xlabel=flux_label())
        _log_axes(ax[0, c])
    ax[0, 0].set_ylabel('Total residual [nm rms]')
    ax[0, -1].legend(loc='upper right', fontsize=7.5)
    f.savefig(f'{ROOT}/compare_{"_vs_".join(names)}.png')
    plt.close(f)
    print('saved', f'{ROOT}/compare_{"_vs_".join(names)}.png', flush=True)


# ------------------------------------------------------------------------------------------------ magnitudes and SR
VEGA = '/raid1/mmenessini/results/ekarus/eb_ekarus/vega_k93_array.fits'   # Kurucz Vega model (arte package): wavelength [A], F_lambda [erg/s/cm2/A]
PHOT = dict(throughput=0.32, band_center=750.0, bandwidth=300.0, diameter=8.222, obstruction=0.11, sr_wavelength=1650.0)


def vega_photons(center_nm, width_nm):
    """photons / s / cm^2 of a magnitude-0 (Vega) star in the top-hat band [center - width/2, center + width/2]."""
    w, f = fits.getdata(VEGA).astype(float)
    x = np.linspace((center_nm - width_nm / 2) * 10, (center_nm + width_nm / 2) * 10, 4001)
    return float(np.trapezoid(np.interp(x, w, f) * x * 1e-8 / (6.62607e-27 * 2.99792e10), x))


def flux_m0(throughput, band_center, bandwidth, diameter, obstruction, **_):
    """incident photons per ms per 40x40 subaperture at the WFS for a magnitude-0 star (before the 1/PHOT_PER_E)."""
    area = np.pi / 4 * (diameter * 100) ** 2 * (1 - obstruction ** 2)
    return vega_photons(band_center, bandwidth) * area * throughput * 1e-3 / SUB


def default_flux_e(phot_per_e=1.0, **phot):
    """0.01 ... 1000 e-/ms/subap40 in half decades (m ~ 18.3 ... 5.8 with the default photometry; the m = 0 point of
    the ekarus version is not added: 2.16e5 e-/ms/subap40 here)."""
    f0 = flux_m0(**{**PHOT, **{k: v for k, v in phot.items() if v is not None}}) / phot_per_e
    return [float(f'{x:.4g}') for x in np.logspace(-2, 3, 11) if x < f0]


def magnitude(flux, **phot):
    return 2.5 * np.log10(flux_m0(**{**PHOT, **phot}) / np.asarray(flux))


def strehl(total_nm, lam_nm):
    return np.exp(-(2 * np.pi * np.asarray(total_nm) / lam_nm) ** 2)


def sr_vs_mag(names, kinds=KINDS, **phot):
    """SR (Marechal, total residual incl. fitting) at PHOT['sr_wavelength'] vs guide-star magnitude, several
    configuration folders; figure + csv in ROOT."""
    import matplotlib.pyplot as plt
    ph = {**PHOT, **{k: v for k, v in phot.items() if v is not None}}
    f0, lam = flux_m0(**ph), ph['sr_wavelength']
    tabs = {n: table(f'{ROOT}/{n}')[0] for n in names}
    see = sorted({s for t in tabs.values() for s in t}, key=float)
    cols = (S.MB, S.MO, S.MG, S.MP, S.MY)
    style = dict(iir2=dict(ls='-', marker='s'), wiener=dict(ls='--', marker='o'), leaky=dict(ls=':', marker='^'))
    tag = '_vs_'.join(names)
    rows = []
    f, ax = S.fig_mm(200, 70, 1, len(see), sharex=True, sharey=True, squeeze=False)
    for c, s in enumerate(see):
        for (n, t), col in zip(tabs.items(), cols):
            for kind in kinds:
                r = t.get(s, {}).get(kind, [])
                if not r:
                    continue
                r = [q for q in r if q['flux'] <= f0 * 1.001]          # nothing brighter than m = 0
                m = 2.5 * np.log10(f0 / np.array([q['flux'] for q in r]))
                sr = strehl([q['total'] for q in r], lam)
                ax[0, c].plot(m, sr, color=col, ms=3.5, lw=1.3 if kind == 'iir2' else 0.9,
                              label=f'{n.split("_")[0]}, {S.NAME[kind]}', **style[kind])
                ex = np.array([q['og_extrap'] == 'above' for q in r], bool)
                if ex.any():
                    ax[0, c].plot(m[ex], sr[ex], 'x', color='k', ms=6, zorder=5)
                rows += [(n, s, kind, q['flux'], q['flux_e'], mm, q['total'], v, q['rmod'], q['fs'], q['camera'])
                         for q, mm, v in zip(r, m, sr)]
        ax[0, c].set(title=f'seeing {float(s):g}″', xlabel=f'Guide-star magnitude (Vega, {ph["band_center"] - ph["bandwidth"] / 2:.0f}'
                     f'–{ph["band_center"] + ph["bandwidth"] / 2:.0f} nm)', ylim=(0, 1))
    ax[0, 0].set_ylabel(f'SR at {lam:g} nm')
    ax[0, -1].legend(loc='upper right', fontsize=7.5)
    f.suptitle(f'D = {ph["diameter"]} m, obstruction {ph["obstruction"]:g}, throughput {ph["throughput"]:g} to the WFS, '
               f'{PHOT_PER_E:g} phot/e$^-$; m = 0: {f0:.0f} phot/ms/subap$_{{40×40}}$; SR = exp(-(2πσ/λ)$^2$), σ incl. fitting; ×: OG extrapolated above the calibrated residuals',
               fontsize=8, color=S.GREY)
    f.savefig(f'{ROOT}/sr_vs_mag_{tag}.png')
    f.savefig(f'{ROOT}/sr_vs_mag_{tag}.pdf')
    plt.close(f)
    with open(f'{ROOT}/sr_vs_mag_{tag}.csv', 'w') as fh:
        fh.write(f'# {json.dumps(ph)}; m=0: {f0:.1f} incident phot/ms/subap40\n')
        fh.write('config,seeing,controller,flux_phot_ms_subap40,flux_e_ms_subap40,magnitude,total_nm,sr,best_rmod,best_fs_hz,camera\n')
        for x in rows:
            fh.write(','.join(str(v) if isinstance(v, str) else f'{v:.4g}' for v in x) + '\n')
    print('saved', f'{ROOT}/sr_vs_mag_{tag}.png', f'(m = 0: {f0:.0f} phot/ms/subap)', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--side', choices=L.SIDES, default='dx')
    p.add_argument('--nsub', type=int, default=40, choices=sorted(L.BINNING))
    p.add_argument('--nmodes', type=int, default=None, help='default: 600 for 40x40, 250 for 20x20, 100 for 13x13, 54 for 10x10')
    p.add_argument('--seeings', type=float, nargs='+', default=SEEINGS)
    p.add_argument('--rmods', type=float, nargs='+', default=RMODS)
    p.add_argument('--fs', type=float, nargs='+', default=FSS)
    p.add_argument('--flux-e', type=float, nargs='+', default=None,
                   help='photoelectrons per ms per 40x40 subaperture (incident photons / phot-per-e); default 0.01 ... 1000 '
                        'in half decades + the flux of a magnitude-0 star (photometry options)')
    p.add_argument('--latency', type=float, default=1.1718e-3, help='[s], fixed, after the frame of integration and the readout')
    p.add_argument('--readout', type=float, default=2.4e-4, help='[s], CCD readout at 40x40 (divided by the binning)')
    p.add_argument('--phot-per-e', type=float, default=1.0)
    p.add_argument('--kinds', nargs='+', default=KINDS)
    for k, v in PHOT.items():
        p.add_argument('--' + k.replace('_', '-'), type=float, default=None, help=f'sr stage (default {v})')
    p.add_argument('stage', choices=('run', 'spectra', 'search', 'best', 'plot', 'compare', 'sr'))
    p.add_argument('args', nargs='*')
    a = p.parse_args(argv)
    global ROOT
    ROOT = f'{ROOTS}/{a.side}'
    if a.stage == 'compare':
        return compare(a.args)
    if a.stage == 'sr':
        return sr_vs_mag(a.args, a.kinds, **{k: getattr(a, k) for k in PHOT})
    flux_e = a.flux_e or default_flux_e(a.phot_per_e, **{k: getattr(a, k) for k in PHOT})
    configure(a.side, a.nsub, a.nmodes or L.NMODES[a.nsub][0], a.seeings, a.rmods, a.fs, flux_e, a.latency, a.readout,
              a.phot_per_e)
    if a.stage == 'spectra':
        for rm in RMODS:
            spectra(rm)
            spectra.cache_clear()
        fitting(S.SEE)
    elif a.stage == 'search':
        run_search(a.args[0], float(a.args[1]))
    elif a.stage == 'best':
        run_best(a.args[0], float(a.args[1]))
    elif a.stage == 'plot':
        plot()
    elif a.stage == 'run':
        kinds = ['wiener'] + [k for k in a.kinds if k != 'wiener']
        for k in kinds:
            for s in SEEINGS:
                run_search(k, s)
        for k in kinds:
            for s in SEEINGS:
                run_best(k, s)
        plot()


if __name__ == '__main__':
    main()
