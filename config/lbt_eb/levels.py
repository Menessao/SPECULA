"""Partial-correction levels of the LBT optical-gain calibration (main_error_budget_lbt.py, simpc stage) and of the
error budget (eb_lbt.py): one place, so the calibrated files and the residual lookup cannot drift apart.

A level is (max_corr, min_corr, f) as in config/ekarus/levels.py: the correction goes linearly in radial order from
max_corr on tip-tilt to min_corr at the last of the round(f * N) corrected modes (N = controlled modes); the other modes
are not corrected (specula.mmlib.save_correction_vector.correction_profile).

Loop-shaped levels (LBT, 2026-12-23, user's choice): a level 'w<flux>' is the per-mode residual of the Wiener loop
(rMod 3, OG 1, calibrated e2e aliasing, em600 slope noise, best frame rate 50-1700 Hz) at <flux> e-/ms/subap40 and
1.0": correction c_j = 1 - sqrt(J_j / lambda_j), written per side and N by level_loops.py (eb_<side>/data). These follow
the real loop shapes (tip-tilt included), which the (max_corr, min_corr, f) profiles could not; profiles remain usable.
Four levels per sampling (user, 2026-12-23: fewer runs), spaced ~2-3x in in-band residual, from the brightest loop
(w1000 at 0.7" ~ the 0.7" bright loop) to >= 1.5 x the faintest loop at 1.3" (OG < 1 raises the faint residual): the OG
is close to exp(-k sigma^2) and eb_lbt.og_of interpolates ln OG linearly in sigma^2; below the first level the OG is
held constant.
In-band residual of the levels at 1.0" (dx) [nm], x0.74 at 0.7", x1.245 at 1.3":
  40x40 600: 21 68 200 660 (500 modes: 20 64 197 659)   20x20: 32 78 163 535   13x13: 52 102 211 483
  10x10: 39 80 174 415
Wiener loop range [nm], 0.7" at 1000 e- .. 1.3" at 0.01 e-: 40x40 16-502, 20x20 25-404, 13x13 47-354, 10x10 39-291.
"""
import os
from astropy.io import fits
from specula.mmlib.save_correction_vector import (correction_profile, level_ncorr, level_tag,
                                                  save_correction_vector)
from lbt_setup import ROOT, N_KL

GRID_LEVELS = {
    40: ('w1000', 'w3.16', 'w0.1', 'w0.00316'),
    20: ('w1000', 'w1', 'w0.1', 'w0.00316'),
    13: ('w1000', 'w0.316', 'w0.0316', 'w0.00316'),
    10: ('w1000', 'w0.316', 'w0.0316', 'w0.00316'),
}

# perfect correction (2026-12-24): every controlled mode fully removed, only the uncontrolled turbulence is left
# (in-band residual 0). Calibrated by main_error_budget_lbt.py; it also refers the calibrated aliasing to phase (og_perfect).
PERFECT = (1.0, 1.0, 1.0)
GRID_LEVELS = {n: (PERFECT,) + tuple(v) for n, v in GRID_LEVELS.items()}
# Production levels (user, 2026-12-24): residual phases of SPECULA closed loops at these fluxes [e-/ms/subap40], one loop per rMod and
# seeing (saeb_core/loop_levels.py), + the perfect correction. Used by the simpc stage and by the OG lookup of the budget (og_table).
# GRID_LEVELS (a priori) are kept only for the first design of those loops.
LOOP_LEVELS = {40: ('e1000', 'e3.16', 'e0.1', 'e0.01'), 20: ('e1000', 'e1', 'e0.1', 'e0.01'),
               13: ('e1000', 'e0.316', 'e0.0316', 'e0.01'), 10: ('e1000', 'e0.316', 'e0.0316', 'e0.01')}
CALIB_LEVELS = {n: (PERFECT,) + v for n, v in LOOP_LEVELS.items()}


def tag(level):
    """file-name tag of a level: 'w<flux>' as is, a profile (max_corr, min_corr, f) as specula's level_tag"""
    return level if isinstance(level, str) else level_tag(level)


def correction(level, side, N):
    """correction vector of a level on the N_KL modes of a side, for N controlled modes (what the simpc stage applies)"""
    if isinstance(level, str):
        return fits.getdata(os.path.join(ROOT[side], 'data', f'correction_vector_{N}modes_{level}.fits')).astype(float)
    return correction_profile(level[0], level[1], N_KL[side], level_ncorr(level, N))


def cvec_file(level, side, N):
    """BaseValue file of the level for scale_random.constant_mul_data (loop levels: written by level_loops.py)"""
    if isinstance(level, str):
        f = f'correction_vector_{N}modes_{level}.fits'
        assert os.path.exists(os.path.join(ROOT[side], 'data', f)), f'{f} missing: run python level_loops.py {side}'
        return f
    return save_correction_vector(dir_path=ROOT[side], max_corr=level[0], min_corr=level[1], Nmodes=N_KL[side],
                                  Ncorrmodes=level_ncorr(level, N))
