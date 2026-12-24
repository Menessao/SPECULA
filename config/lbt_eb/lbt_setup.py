"""LBT (SOUL, dx / sx) setup of the shared semi-analytical error-budget modules (config/saeb_core): calibration root,
main yml and KL basis of each side, samplings (CCD binnings of the 40x40 frame), nominal spectra (lbt()).

Importing this module puts config/saeb_core on sys.path: import it before _backend, pyramid, ao_spectra, ao_control.
The two sides differ only in the KL basis, influence functions and pupil (lbt_main_dx.yml / lbt_main_sx.yml).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(os.path.dirname(HERE), 'saeb_core')
if CORE not in sys.path:
    sys.path.insert(1, CORE)

import ao_spectra as A

SIDES = ('dx', 'sx')
ROOT = {s: f'/raid1/mmenessini/calibration/SOUL/eb_{s}' for s in SIDES}
YML = {s: os.path.join(HERE, f'lbt_main_{s}.yml') for s in SIDES}
N_KL = dict(dx=649, sx=600)                          # KL modes of the basis (kl_inv rows)
BINNING = {40: 1, 20: 2, 13: 3, 10: 4}               # sampling (subapertures across, 13 = 13.3) -> CCD binning
NMODES = {40: (600, 500), 20: (250,), 13: (100,), 10: (54,)}   # controlled modes calibrated per sampling


def basis(side):
    return dict(root=ROOT[side], ifunc='lbt_ifunc', m2c='lbt_m2c')


def load_basis(side):
    """KL modes of one side [1 rms] and its pupil mask (197 / 198 px)."""
    return A.load_basis(basis(side))


def pyramid(side, n_sub=40, rmod=3.0):
    """Pyramid of one sampling: real SOUL layout (pupils of 40 px, 48 px apart, 120 px frame), CCD binning."""
    return dict(yml=YML[side], overrides=dict(mod_amp=float(rmod)), binning=BINNING[n_sub],
                pupdata=os.path.join(ROOT[side], 'pupils', f'pyr_pupdata_{n_sub}x{n_sub}.fits'))


def lbt(side, n_sub=40, rmod=3.0, seeing=None, n_modes=None, n_block=100, **kw):
    """Nominal spectra: lbt_main_<side>.yml atmosphere (9 layers, seeing overridable), SPECULA pupdata of the
    sampling, KL basis of the side; n_modes default: the largest calibrated for the sampling."""
    n_modes = n_modes or NMODES[n_sub][0]
    return A.compute(atm=A.atmosphere(YML[side], seeing), pyramid=pyramid(side, n_sub, rmod), basis=basis(side),
                     n_modes=n_modes, n_block=n_block, **kw)
