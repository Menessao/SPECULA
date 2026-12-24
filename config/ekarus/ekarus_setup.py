"""ekarus setup of the shared semi-analytical error-budget modules (config/saeb_core): calibration root,
main yml, KL basis, nominal spectra (ekarus()) and the calibrated products as Loop arguments (budget()).

Importing this module puts config/saeb_core on sys.path: import it before _backend, pyramid, ao_spectra, ao_control.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(os.path.dirname(HERE), 'saeb_core')
if CORE not in sys.path:
    sys.path.insert(1, CORE)

import numpy as np
from astropy.io import fits
import ao_spectra as A
from levels import LEVELS
from specula.mmlib.utils import seeing_tag
from specula.mmlib.save_correction_vector import level_tag

ROOT = '/raid1/mmenessini/calibration/ekarus'
YML = os.path.join(HERE, 'ekarus_main.yml')
BASIS = dict(root=ROOT, ifunc='dm468_160pix_ifunc', m2c='dm468_160pix_m2c')


def load_basis():
    """ekarus KL modes (dm468_160pix) [1 rms] and pupil mask."""
    return A.load_basis(BASIS)


def ekarus(n_sub=40, rmod=2.0, seeing=None, n_modes=None, n_block=100, root=ROOT, **kw):
    """ekarus defaults: ekarus_main.yml atmosphere (seeing overridable), pyramid geometry as in
    main_error_budget.py (pup_dist = max(14, 1.5 n_sub)), SPECULA pupdata, dm468_160pix KL basis."""
    n_modes = n_modes or {10: 54, 20: 220, 40: 350}[n_sub]
    pyr = dict(yml=YML, overrides=dict(pup_diam=float(n_sub), pup_dist=float(max(14, 60 / 40 * n_sub)),
                                       mod_amp=float(rmod)),
               pupdata=os.path.join(root, 'pupils', f'pyr_pupdata_{n_sub}x{n_sub}.fits'))
    return A.compute(atm=A.atmosphere(YML, seeing), pyramid=pyr,
                     basis=dict(root=root, ifunc='dm468_160pix_ifunc', m2c='dm468_160pix_m2c'),
                     n_modes=n_modes, n_block=n_block, **kw)


def budget(n_sub=40, rmod=2.0, seeing=1.5, n_modes=None, root=ROOT, corr=LEVELS[1]):
    """ekarus error-budget products as Loop keyword arguments: rec (modes x signals, nm per signal),
    alias_var (e2e og*a variance, nm^2), og, photon (mean normalised intensity per signal).
    corr: partial-correction level (max_corr, min_corr, f) of the optical gains, one of levels.GRID_LEVELS[n_sub]."""
    n_modes = n_modes or {10: 54, 20: 220, 40: 350}[n_sub]
    tag = f'pyr{rmod:.1f}_{n_sub}x{n_sub}'
    st = f'{tag}_{n_modes}modes_s{seeing_tag(seeing)}'
    og_tag = f'{tag}_s{seeing_tag(seeing)}_{n_modes}modes_{level_tag(corr)}'
    g = lambda *p: fits.getdata(os.path.join(root, *p)).astype(np.float64)
    return dict(rec=fits.getdata(os.path.join(root, 'rec', f'{tag}_{n_modes}modes.fits'), 1).astype(np.float64),
                alias_var=g('aliasing', st + '_aliasing.fits') ** 2, og=g('optgains', og_tag + '_og_pl.fits'),
                photon=g('aliasing', st + '_slopes_null.fits'))
