"""Warning when the pupil grid of a SPECULA yml samples r0 (500 nm, line of sight) below Nyquist: pixel > r0 / 2.
Up to 15 % beyond the limit the warning says it can be ignored: on the LBT grid (4.17 cm, 1.86 px per r0 at 1.3") doubling the
grid changed neither the optical gains nor the aliasing (< 0.1 %, 2026-12-24)."""
import warnings
import numpy as np
import yaml

NEAR = 1.15


def check_sampling(yml, seeings, stacklevel=2):
    """yml: path of the main yml; seeings ["] at zenith. Returns {seeing: pixels per r0}, one RuntimeWarning per bad seeing."""
    with open(yml) as f:
        m = yaml.safe_load(f)['main']
    pitch, airmass, out = float(m['pixel_pitch']), 1 / np.cos(np.radians(m.get('zenithAngleInDeg', 0.0))), {}
    for s in sorted({float(x) for x in np.atleast_1d(seeings)}):
        r0 = 0.98 * 500e-9 / np.radians(s / 3600) * airmass ** -0.6
        out[s] = r0 / pitch
        over = 2 * pitch / r0
        if over > 1:
            n = int(np.ceil(m['pixel_pupil'] * over))
            warnings.warn(f'SAMPLING below Nyquist at {s:g}": pixel {100 * pitch:.2f} cm > r0/2 = {50 * r0:.2f} cm ({r0 / pitch:.2f} px per r0, '
                          f'at least {n} px across the pupil needed). ' + ('Close to the limit: can be ignored (tested, no effect on OG and aliasing).'
                          if over <= NEAR else 'FAR from the limit: use a finer pupil grid (influence functions and calibrations to redo).'),
                          RuntimeWarning, stacklevel=stacklevel + 1)
    return out
