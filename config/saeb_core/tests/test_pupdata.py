"""The model reconstructor equals the SPECULA one for every sampling (pupdata indices of binned frames)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from astropy.io import fits
import _backend as bk
import ao_spectra as A
import ekarus_setup as EK                    # ekarus reference products
from pyramid import Pyramid


@pytest.mark.parametrize('n_sub, N', [(10, 54), (20, 220), (40, 350)])
def test_reconstructor_matches_specula(n_sub, N, rmod=3.0):
    modes, mask = EK.load_basis()
    py = Pyramid.from_specula(EK.YML, dict(pup_diam=float(n_sub), pup_dist=float(max(14, 1.5 * n_sub)), mod_amp=rmod),
                              pupil=mask, pupdata=os.path.join(EK.ROOT, 'pupils', f'pyr_pupdata_{n_sub}x{n_sub}.fits'))
    rec = bk.n(A.wfs_maps(py, modes, mask, N, py.lam_nm)[2])
    ref = fits.getdata(os.path.join(EK.ROOT, 'rec', f'pyr{rmod:.1f}_{n_sub}x{n_sub}_{N}modes.fits'), 1)
    assert np.sum(rec * ref) / np.linalg.norm(rec) / np.linalg.norm(ref) > 0.999
