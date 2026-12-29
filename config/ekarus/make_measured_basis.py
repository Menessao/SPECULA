"""Mode basis 'oopao_meas' of the ekarus DM: OOPAO KL commands (central obstruction) on the measured influence functions (reordered to the
actuator order of the bench). usage: python make_measured_basis.py [sim]     (EKARUS_DM=oopao_meas in the environment then selects it everywhere)
sim: the same commands on the simulated IFs of calibration/ekarus (24x24 grid cut by a circle, thin plate splines): basis oopao_sim, a check.
Writes in calibration/ekarus_oopao_meas the files that the simulations read, with the same names as the simulated DM in calibration/ekarus:
- ifunc/dm468_160pix_ifunc: measured IFs [m per unit command] on the 160 px pupil (obstruction 0.32). The pupil covers DIA = 0.98 of the 366 px
  disk of the measurement, as in EKARUS/ifunc/repaired_iffs_centerobs; bilinear interpolation, 4 x 4 points per pixel; pupil mean removed;
- m2c/dm468_160pix_m2c: M2C_KL_OOPAO_central_obstruction (382 modes), every mode only rescaled to 1 rms on the pupil;
- ifunc/dm468_160pix_kl_inv and ..._kl_inv_<N>modes: least-squares projection on all / on the first N modes. The modes are NOT orthogonal
  (actuator 353 nearly dead, 331, 352, 374, 415, 432 weak): the coefficients of N controlled modes need the inverse of those N modes;
- pupil and pyramid pupils copied from calibration/ekarus (same telescope pupil)."""
import os
import shutil
import sys
import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates
import specula
specula.init(-1)
from specula.data_objects.ifunc import IFunc
from specula.data_objects.ifunc_inv import IFuncInv
from specula.data_objects.m2c import M2C

SRC, OLD, NEW = '/raid1/mmenessini/calibration/EKARUS', '/raid1/mmenessini/calibration/ekarus', '/raid1/mmenessini/calibration/ekarus_oopao_meas'
SIM = 'sim' in sys.argv
if SIM:
    NEW = '/raid1/mmenessini/calibration/ekarus_oopao_sim'
IFS, MASK, CMD = 'data/reordered_DM468_iffs.fits', 'data/IFmask.fits', 'm2c/M2C_KL_OOPAO_central_obstruction.npy'
DIA, OVER, CASES = 0.98, 4, (54, 150, 220, 300, 350)

def measured(pup):
    """measured IFs on the pupil: (actuators, pupil pixels)"""
    disk = fits.getdata(f'{SRC}/{MASK}') == 0
    raw = fits.getdata(f'{SRC}/{IFS}').astype(np.float32)
    assert disk.sum() == raw.shape[1]
    y, x = np.nonzero(disk)
    cy, cx, d = (y.min() + y.max()) / 2, (x.min() + x.max()) / 2, x.max() - x.min() + 1
    n = len(pup)
    o = (np.arange(n * OVER) + 0.5) / OVER - n / 2                                # position of the sub-pixels, pupil pixels from the centre
    Y, X = np.meshgrid(cy + o * d * DIA / n, cx + o * d * DIA / n, indexing='ij')
    bin_ = lambda a: a.reshape(n, OVER, n, OVER).mean((1, 3))
    assert bin_(map_coordinates(disk.astype(np.float32), [Y, X], order=1))[pup].min() > 0.999, 'pupil pixels outside the measured disk'
    IF, img = np.zeros((len(raw), pup.sum())), np.zeros(disk.shape, np.float32)
    for i, a in enumerate(raw):
        img[disk] = a
        IF[i] = bin_(map_coordinates(img, [Y, X], order=1))[pup]
    return IF


if __name__ == '__main__':
    for d in ('ifunc', 'm2c', 'pupilstop', 'pupils', 'data', 'im', 'rec', 'filter', 'loops', 'optgains', 'pcim', 'aliasing'):
        os.makedirs(f'{NEW}/{d}', exist_ok=True)
    shutil.copy(f'{OLD}/pupilstop/dm468_160pix_160pixels.fits', f'{NEW}/pupilstop/')
    for n in (10, 20, 40):
        shutil.copy(f'{OLD}/pupils/pyr_pupdata_{n}x{n}.fits', f'{NEW}/pupils/')
    if not os.path.exists(f'{NEW}/phasescreens'):
        os.symlink(f'{OLD}/phasescreens', f'{NEW}/phasescreens')                  # large, the same screens
    pup = fits.getdata(f'{OLD}/ifunc/dm468_160pix_ifunc.fits', 2).astype(bool)
    IF = fits.getdata(f'{OLD}/ifunc/dm468_160pix_ifunc.fits', 1).T.astype(float) if SIM else measured(pup)
    IF -= IF.mean(1, keepdims=True)
    cmd = np.load(f'{SRC}/{CMD}').astype(float)
    m2c = cmd / (cmd.T @ IF).std(1)
    Z = m2c.T @ IF
    mask = pup.astype(np.uint8)
    kw = dict(target_device_idx=-1, precision=0)
    IFunc(IF, mask=mask, **kw).save(f'{NEW}/ifunc/dm468_160pix_ifunc.fits', overwrite=True)
    M2C(m2c, **kw).save(f'{NEW}/m2c/dm468_160pix_m2c.fits', overwrite=True)
    for N in (len(Z), *CASES):
        IFuncInv(np.linalg.pinv(Z[:N]), mask=mask, **kw).save(f'{NEW}/ifunc/dm468_160pix_kl_inv{"" if N == len(Z) else f"_{N}modes"}.fits', overwrite=True)
    G = Z @ Z.T / Z.shape[1]
    for N in (*CASES, len(Z)):
        g = G[:N, :N]
        print(f'{N} modes: correlation rms {np.sqrt(((g - np.eye(N)) ** 2).sum() / N / (N - 1)):.3f}, max {abs(g - np.eye(N)).max():.2f}, condition number {np.linalg.cond(g) ** .5:.0f}')
