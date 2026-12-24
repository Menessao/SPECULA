"""Loop-shaped partial-correction levels of the LBT OG calibration (levels.py 'w<flux>' levels).

A level 'w<flux>' is the per-mode residual J_j of the Wiener loop (SISO bound, rMod 3, OG 1, calibrated e2e aliasing
power at 1.0", EMCCD em600 slope noise, best frame rate 50-1700 Hz, delay of eb_lbt.py) at <flux> e-/ms/subap40 and
1.0" (seeing of the spectra): correction c_j = 1 - sqrt(J_j / lambda_j) on the N controlled modes (clipped to [0, 1]),
0 on the other KL modes. Saved as a BaseValue file eb_<side>/data/correction_vector_<N>modes_w<flux>.fits, read by the
simpc stage (scale_random.constant_mul_data) and by eb_lbt.py (residual of the level).
usage (specula env, config/lbt_eb): python level_loops.py dx|sx [scan]   scan: in-band residual vs flux only
"""
import os
import sys
import numpy as np
from astropy.io import fits

import lbt_setup as L
import ao_spectra as A
import ao_control as C
import lbt_common as S
from specula.mmlib.utils import seeing_tag

FSS = (50., 100., 200., 300., 500., 750., 1000., 1200., 1400., 1700.)
LAT, READOUT = 1.1718e-3, 2.4e-4                     # as eb_lbt.py
RES = '/raid1/mmenessini/results/lbt/eb_lbt'


def loop_residual(side, n, N, fe, s=1.0, rm=3.0):
    """per-mode Wiener residual [nm^2] at fe e-/ms/subap40 and seeing s (best frame rate), and that frame rate."""
    sp = A.ModalSpectra.load(f'{RES}/{side}/spectra/spectra_{n}_{N}modes_rmod{rm:.1f}.fits')
    R = fits.getdata(f'{L.ROOT[side]}/rec/pyr{rm:.1f}_{n}x{n}_{N}modes.fits', 1).astype(float)
    g, nv = (R ** 2).sum(1), R.shape[1] // 2
    av = fits.getdata(f'{L.ROOT[side]}/aliasing/pyr{rm:.1f}_{n}x{n}_{N}modes_s{seeing_tag(s)}_aliasing.fits')[:N].astype(float) ** 2
    best, bfs = None, None
    for fs in FSS:
        fl = fe * S.SUB * 1000 / fs / (4 * nv)                 # e- per valid pixel per frame
        nz = 2 * g / (4 * fl) + g * 0.16 / (4 * fl ** 2)       # em600: F^2 = 2, RON 0.4
        d = 1 + (LAT + READOUT / L.BINNING[n]) * fs
        J = np.asarray(C.Loop(sp, fs, d, alias_var=av, og=np.ones(N), noise=nz,
                              r0=A.r0_from_seeing(s)).bound('siso')['J'], float)
        if best is None or J.sum() < best.sum():
            best, bfs = J, fs
    return best, bfs


def correction(side, n, N, fe):
    J, _ = loop_residual(side, n, N, fe)
    lam = A.ModalSpectra.load(f'{RES}/{side}/spectra/spectra_{n}_{N}modes_rmod3.0.fits').var('pp')[:N].astype(float)
    c = np.zeros(L.N_KL[side])
    c[:N] = np.clip(1 - np.sqrt(J / lam), 0, 1)
    return c


def fname(N, fe):
    return f'correction_vector_{N}modes_w{fe:g}.fits'


def save(side, n, N, fe):
    os.makedirs(os.path.join(L.ROOT[side], 'data'), exist_ok=True)
    hdr = fits.Header()
    hdr['VERSION'] = 1
    hdr['OBJ_TYPE'] = 'BaseValue'
    hdr['FLUX'] = (fe, 'e-/ms/subap40, Wiener loop at 1.0", rMod 3')
    fits.writeto(os.path.join(L.ROOT[side], 'data', fname(N, fe)), correction(side, n, N, fe), hdr, overwrite=True)
    return fname(N, fe)


if __name__ == '__main__':
    side = sys.argv[1]
    if 'scan' in sys.argv[2:]:
        for n, N in ((40, 600), (40, 500), (20, 250), (13, 100), (10, 54)):
            out = []
            for fe in 1000 * 10 ** (-np.arange(15) / 2):
                J, fs = loop_residual(side, n, N, fe)
                out.append(f'{fe:g}:{np.sqrt(J.sum()):.0f}@{fs:.0f}')
            print(f'{side} {n}x{n} {N}: ' + ' '.join(out), flush=True)
    else:
        from levels import GRID_LEVELS
        for n, N in ((40, 600), (40, 500), (20, 250), (13, 100), (10, 54)):
            for lv in GRID_LEVELS[n]:
                if isinstance(lv, str):
                    print(side, n, N, save(side, n, N, float(lv[1:])), flush=True)
