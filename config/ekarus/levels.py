"""Partial-correction levels of the ekarus optical-gain calibration (main_error_budget.py) and of the error budget
(eb_ekarus.py, saeb_figures.py): one place, so the calibrated files and the residual lookup cannot drift apart.

A level is (max_corr, min_corr, f): the correction goes linearly in radial order from max_corr on tip-tilt to
min_corr at the last of the round(f * N) corrected modes (N = controlled modes); the other modes are not corrected
(specula.mmlib.save_correction_vector.correction_profile). The leakage profiles follow those of the closed-loop
designs of eb_ekarus (2026-12-22). In-band residual at 1" (40x40, 350 modes): 21, 32, 43, 54, 84, 130, 203 nm.
"""

LEVELS = ((0.995, 0.6, 1.0),
          (0.99, 0.4, 1.0),
          (0.985, 0.2, 1.0),
          (0.98, 0.0, 1.0),
          (0.95, 0.0, 0.49),
          (0.9, 0.0, 0.22),
          (0.8, 0.0, 0.10))

# levels calibrated per grid (number of subapertures across): each spans ~20-350 nm in-band at 1"-2"
GRID_LEVELS = {40: LEVELS,
               20: tuple(LEVELS[i] for i in (0, 2, 3, 4, 5, 6)),
               10: tuple(LEVELS[i] for i in (0, 1, 3, 4, 5, 6))}

# perfect correction (2026-12-24): every controlled mode fully removed, only the uncontrolled turbulence is left
# (in-band residual 0). Calibrated by main_error_budget.py; it also refers the calibrated aliasing to phase (og_perfect).
PERFECT = (1.0, 1.0, 1.0)
GRID_LEVELS = {n: (PERFECT,) + tuple(v) for n, v in GRID_LEVELS.items()}
# Production levels (user, 2026-12-24): residual phases of SPECULA closed loops at these fluxes [e-/ms/subap40], one loop per rMod and
# seeing (saeb_core/loop_levels.py), + the perfect correction. Used by the simpc stage and by the OG lookup of the budget (og_table).
# GRID_LEVELS (a priori) are kept only for the first design of those loops and for saeb_figures.py.
LOOP_LEVELS = {40: ('e1000', 'e3.16', 'e0.1', 'e0.01'), 20: ('e1000', 'e1', 'e0.1', 'e0.01'),
               10: ('e1000', 'e0.316', 'e0.0316', 'e0.01')}
CALIB_LEVELS = {n: (PERFECT,) + v for n, v in LOOP_LEVELS.items()}
# PCA and probe study over more conditions (og_extend.py, og_pca.py wide): one more flux, not used by the budget (user, 2026-12-29)
WIDE_LEVELS = {n: v[:2] + ('e30',) + v[2:] if n > 10 else v for n, v in CALIB_LEVELS.items()}
