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
CALIB_LEVELS = GRID_LEVELS                       # calibrated = used by the OG lookup
