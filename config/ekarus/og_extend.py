"""Optical gains outside the production grid, for the PCA of og_pca.py: rMod 6, 1.25" and 1.75", flux 30 (WIDE_LEVELS), 40x40 controlling 220 modes,
20x20 controlling 150.
With EKARUS_DM=oopao_meas: all the optical gains of those modes, the ones of the budget included (run_oopao_meas.sh).
usage: python og_extend.py 40:350 20:220 40:220 [--rmods 2 3 4 5 6] [--seeings 1 1.25 1.5 1.75 2]     (cases: subapertures:controlled modes)
Same method as main_error_budget.py (closed loops of loop_levels.py + perfect correction); existing files are kept, so it can be restarted.
- needs the products of the new rMods first: python main_error_budget.py --rmods 6 --products (waits for them);
- first design of a new loop: production OG of the closest rMod (<= 5), mean of the two closest seeings, 350-mode loops for 40:220. Only a
  starting point (margin |S| <= 6 dB): the OG is then measured around the phases of the simulated loop;
- 40:220 pokes all the modes of the other 40x40 case (POKED: 350, 300 with the OOPAO modes), so that the curves have the same axis: files
  ..._220modes_<level>_poke350_og_pl.fits; the same for 20:150 with the 220 modes of the 20x20;
- perfect correction: 69 random screens (seed 1) without the controlled modes, poked with LoopLevels.calibrate instead of calib_simpc.yml."""
import argparse
import os
import shutil
import sys
import time
from functools import lru_cache

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.getcwd()), 'saeb_core'))
import numpy as np
import yaml
from astropy.io import fits
import ekarus_setup as EK
import eb_ekarus as E
import loop_levels as LL
from levels import CALIB_LEVELS, GRID_LEVELS, PERFECT, WIDE_LEVELS
from specula.mmlib.save_correction_vector import level_tag, save_correction_vector
from specula.mmlib.utils import seeing_tag

ROOT, SIM = EK.ROOT, '/raid1/mmenessini/calibration/ekarus'
POKED = {(40, 220): EK.NM[40], (20, 150): EK.NM[20]}
PROD_N, PROD_RM, PROD_S = {40: 350, 20: 220, 10: 54}, 5.0, np.array([1.0, 1.5, 2.0])


def out_tag(rm, n, s, N, level):
    m = POKED.get((n, N), N)
    return f'pyr{rm:.1f}_{n}x{n}_s{seeing_tag(s)}_{N}modes_{level if LL.is_loop(level) else level_tag(level)}' + (f'_poke{m}' if m != N else '')


@lru_cache(None)
def og_table(rm, s):
    """production levels next to (rm, s), first E.NMODES modes: replaces eb_ekarus.og_table in the design of the loops"""
    n, M, N = E.N, PROD_N[E.N], E.NMODES                       # always of the simulated DM: the modes have nearly the same order
    near = {PROD_S[PROD_S <= s].max(), PROD_S[PROD_S >= s].min()}
    r2, lg = [], []
    for q in near:
        t = lambda c: f'{SIM}/optgains/pyr{min(rm, PROD_RM):.1f}_{n}x{n}_s{seeing_tag(q)}_{M}modes_{c if LL.is_loop(c) else level_tag(c)}_og_pl.fits'
        r2.append([LL.mode_weighted(fits.getdata(LL.path(SIM, min(rm, PROD_RM), n, q, M, c), 'RV')[:N]) if LL.is_loop(c) else 0.0 for c in CALIB_LEVELS[n]])
        lg.append([np.log(fits.getdata(t(c))[:N].astype(float)) for c in CALIB_LEVELS[n]])
    r2, og = np.mean(r2, 0), np.exp(np.mean(lg, 0))
    i = np.argsort(r2)
    return r2[i], og[i]


def perfect_phases(loops, s, N):
    """69 residual screens with the first N modes perfectly removed, the same for every sampling and rMod"""
    f = f'{ROOT}/loops/perfect_s{seeing_tag(s)}_{N}modes.fits'
    if not os.path.exists(f):
        p, q = yaml.safe_load(open(loops.yml)), yaml.safe_load(open('calib_simpc.yml'))
        q = {k: q[k] for k in ('seeing_random', 'atmo_random', 'modal_analysis_random', 'scale_random', 'dm_random', 'atmo_pc')}
        q = {**{k: p[k] for k in ('main', 'source_ngs', 'pupilstop')}, **q}
        q['main'].update(time_step=1e-3, total_time=round(1e-3 * LL.N_FRAMES, 6))
        q['seeing_random']['constant'] = float(s)
        q['atmo_random'].update(seed=1, update_interval=1)
        q['scale_random']['constant_mul_data'] = save_correction_vector(ROOT, 1.0, 1.0, Nmodes=EK.n_projected(N), Ncorrmodes=N)
        q['dm_random']['nmodes'] = EK.n_projected(N)
        q['modal_analysis_random']['ifunc_inv_object'] = EK.kl_inverse(N)
        d, run = loops.run(f'perfect_{s:g}_{N}_{os.getpid()}', q, ['ef-atmo_pc.out_ef'])
        ef = fits.getdata(f'{run}/ef.fits', memmap=False)
        assert len(ef) == LL.N_FRAMES and np.isfinite(ef).all(), f'{f}: {ef.shape}'
        tmp = f'{f}.{os.getpid()}'                              # one per process: several jobs may need the same file
        fits.writeto(tmp, ef.astype(np.float32), overwrite=True)
        os.replace(tmp, f)
        shutil.rmtree(d, ignore_errors=True)
    return f


def sampling(p, n):
    p['pyr'].update(pup_diam=float(n), pup_dist=float(max(14, 60 / 40 * n)))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('cases', nargs='+')
    a.add_argument('--rmods', type=float, nargs='+', default=[2, 3, 4, 5, 6])
    a.add_argument('--seeings', type=float, nargs='+', default=[1, 1.25, 1.5, 1.75, 2])
    a.add_argument('--levels', nargs='+', help='only these levels (perfect, e1000, ...)')
    a = a.parse_args()
    E.og_table = og_table
    loops = LL.LoopLevels(E, EK.YML, ROOT, sampling, GRID_LEVELS, inverse=EK.kl_inverse)
    for n, N in (map(int, c.split(':')) for c in a.cases):
        for rm in a.rmods:
            for s in a.seeings:
                need = [f'im/pyr{rm:.1f}_{n}x{n}_im.fits', f'rec/pyr{rm:.1f}_{n}x{n}_{N}modes.fits', f'aliasing/pyr{rm:.1f}_{n}x{n}_{N}modes_s{seeing_tag(s)}_aliasing.fits']
                while not all(os.path.exists(f'{ROOT}/{f}') for f in need):
                    print('waiting for', need, flush=True)
                    time.sleep(300)
                for lv in WIDE_LEVELS[n]:
                    if a.levels and (lv if LL.is_loop(lv) else 'perfect') not in a.levels:
                        continue
                    out = out_tag(rm, n, s, N, lv)
                    if not os.path.exists(f'{ROOT}/optgains/{out}_og_pl.fits'):
                        loops.calibrate(out, loops.make(rm, n, s, N, lv) if LL.is_loop(lv) else perfect_phases(loops, s, N), rm, n, POKED.get((n, N), N))
