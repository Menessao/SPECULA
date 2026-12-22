import numpy as np
from astropy.io import fits
import os

from specula.mmlib.utils import radial_order

def save_perfect_correction_vector(dir_path:str,Nmodes:int=660,Ncorrmodes:int=500):
    residuals = np.ones(Nmodes)
    residuals[:Ncorrmodes] = 0
    dirpath = os.path.join(dir_path,'data')
    os.makedirs(dirpath,exist_ok=True)
    fname = f'correction_vector_perfect{Ncorrmodes}modes.fits'
    filepath = os.path.join(dirpath,fname)
    hdr = fits.Header()
    hdr['VERSION'] = 1
    hdr['OBJ_TYPE'] = 'BaseValue'
    hdr['NDARRAY'] = 1
    fits.writeto(filepath, residuals, hdr, overwrite=True)
    print(f'Saved correction vector as {fname}')
    return fname


def correction_profile(max_corr: float, min_corr: float, Nmodes: int = 720, Ncorrmodes: int = None):
    """
    Fraction of each mode removed by the partial correction (Nmodes values): the leakage (1 - correction)
    grows linearly with the radial order, from 1 - max_corr on tip-tilt to 1 - min_corr at the last radial
    order of the Ncorrmodes corrected modes; modes from Ncorrmodes on are not corrected.
    """
    if Ncorrmodes is None:
        Ncorrmodes = Nmodes
    if not 0.0 <= min_corr <= max_corr <= 1.0:
        raise ValueError(f'correction levels must satisfy 0 <= min_corr <= max_corr <= 1, got {max_corr}, {min_corr}')
    if not 2 <= Ncorrmodes <= Nmodes:
        raise ValueError(f'Ncorrmodes must be in [2, Nmodes={Nmodes}], got {Ncorrmodes}')
    max_rad_order = radial_order(Ncorrmodes)+1
    max_leak = 1.0 - min_corr
    min_leak = 1.0 - max_corr
    leakage_per_order = np.linspace(min_leak, max_leak, max_rad_order - 2)
    cc = 1.0 - leakage_per_order
    tt = np.hstack([np.repeat(cc[i-2], i) for i in range(2, max_rad_order)])
    residuals = np.zeros(Nmodes)
    length_to_fill = min(len(tt), Ncorrmodes)
    residuals[:length_to_fill] = tt[:length_to_fill]
    if Ncorrmodes > length_to_fill:
        residuals[length_to_fill:Ncorrmodes] = min_corr
    return residuals


def level_ncorr(level, N: int):
    """Number of corrected modes of a level (max_corr, min_corr, fraction of the N controlled modes)."""
    return max(2, int(round(level[2] * N)))


def level_tag(level):
    """File-name tag of a level (max_corr, min_corr, fraction of the controlled modes)."""
    return f'c{level[0]:.3f}-{level[1]:.3f}-f{level[2]:.2f}'


def save_correction_vector(dir_path:str, max_corr: float, min_corr: float,  Nmodes: int = 720, Ncorrmodes: int = None):
    """
    Saves the correction vector of correction_profile() (BaseValue file in dir_path/data)
    and returns its file name.
    """
    if Ncorrmodes is None:
        Ncorrmodes = Nmodes
    residuals = correction_profile(max_corr, min_corr, Nmodes, Ncorrmodes)

    os.makedirs(os.path.join(dir_path, 'data'), exist_ok=True)
    fname = f'correction_vector_{Ncorrmodes}modes_c{max_corr:1.3f}-{min_corr:1.3f}.fits'
    filepath = os.path.join(dir_path,'data', fname)
    hdr = fits.Header()
    hdr['VERSION'] = 1
    hdr['OBJ_TYPE'] = 'BaseValue'
    hdr['MAX_CORR'] = max_corr
    hdr['MIN_CORR'] = min_corr
    
    fits.writeto(filepath, residuals, hdr, overwrite=True)
    print(f'✅ Saved: {fname}')
    return fname
    
if __name__ == "__main__":
    # dir_path = '/raid1/mmenessini/calibration/SOUL'
    # Ncorrmodes = 600
    # save_correction_vector(dir_path=dir_path, max_corr=0.99, min_corr=0.2, Ncorrmodes=Ncorrmodes)
    # save_correction_vector(dir_path=dir_path, max_corr=0.9, min_corr=0.2, Ncorrmodes=Ncorrmodes)
    # save_correction_vector(dir_path=dir_path, max_corr=0.85, min_corr=0.2, Ncorrmodes=Ncorrmodes)
    # save_correction_vector(dir_path=dir_path, max_corr=0.8, min_corr=0.2, Ncorrmodes=Ncorrmodes)
    dir_path = '/raid1/mmenessini/calibration/SOUL/KLv30dx'
    dir_path = '/raid1/mmenessini/calibration/SOUL/KLv32sx'
    save_perfect_correction_vector(dir_path=dir_path, Ncorrmodes=500, Nmodes=600)