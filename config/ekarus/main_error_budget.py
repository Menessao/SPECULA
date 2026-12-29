"""Calibrations of the ekarus budget: pupils, interaction matrices, reconstructors, aliasing, optical gains (existing files are kept).
usage: python main_error_budget.py [--rmods 0 1 2 3 4 5] [--products] [--cases 40:350 20:220 ...]
--products: stop before the optical gains; --cases: only these samplings:modes (products). EKARUS_DM=oopao_meas: other modes and folder"""
import argparse
import os
import shutil
import subprocess
_a = argparse.ArgumentParser()
_a.add_argument('--rmods', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
_a.add_argument('--products', action='store_true')
_a.add_argument('--cases', nargs='+')
ARGS = _a.parse_args()
if ARGS.cases and not ARGS.products:
    raise SystemExit('--cases is for --products only')
import specula
specula.init(0)

import numpy as np
from astropy.io import fits

from specula.mmlib.yaml_overrides import write_yaml_overrides
from specula.mmlib.compute_rec import compute_and_save_rec

from specula.mmlib.save_correction_vector import save_correction_vector, level_ncorr, level_tag
from specula.mmlib.utils import seeing_tag

from levels import CALIB_LEVELS, GRID_LEVELS


rMods = np.array(ARGS.rmods)
n_subaps = np.array([10,20,40])
seeings = np.array([1.0,1.25,1.5,1.75,2.0])
# seeing in file names: one decimal when exact (s1.0, s1.5: existing products), else two (s1.25, s1.75);
# the simulation always gets the full value (':1.1f' used to run 1.25 and 1.75 as 1.2 and 1.8)
stag = seeing_tag
# optical gains: these seeings first (the only ones used by eb_ekarus / sensitivity_ekarus), 1.25 and 1.75 later
og_seeings = np.array([1.0,1.5,2.0])

max_pup_dist = 60
min_pup_dist = 14

npix = 120


# The yml files and temp_overrides.yml are relative paths: run from this directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import sys
import ekarus_setup as EK
main_config, root_dir = EK.YML, EK.ROOT
SCRATCH = f'{root_dir}/scratch_{os.getpid()}'                    # one per process: several can run together
TEMP = f'{SCRATCH}/temp_overrides'
os.makedirs(SCRATCH, exist_ok=True)
max_modes = np.array([EK.NM[n] for n in n_subaps])
n_modes = np.array(sorted({*max_modes, *(int(c.split(':')[1]) for c in ARGS.cases or ())}))   # + the numbers of modes of --cases
wanted = lambda n, N: not ARGS.cases or f'{n:.0f}:{N:.0f}' in ARGS.cases
sys.path.insert(1, os.path.join(os.path.dirname(os.getcwd()), 'saeb_core'))
from sampling import check_sampling
check_sampling(main_config, [*seeings, *og_seeings])

def run_specula(calib_config):
    """Run a specula simulation, raising CalledProcessError if it fails."""
    subprocess.run(['specula', main_config, calib_config, TEMP + '.yml'], check=True)

# 1. Calibrate pupdata vs n_subaps
for n_subap in n_subaps:
    pup_dist = np.max((min_pup_dist,max_pup_dist/max(n_subaps)*n_subap))
    if not os.path.exists(os.path.join(root_dir,'pupils',f'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}.fits')):
        overrides = ("{"
                    f"pyr.pup_diam: {n_subap:.1f}, "
                    f"pyr.pup_dist: {pup_dist:.1f}, "
                    f"pyr_pupdata.output_tag: 'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}', "
                    "}")
        write_yaml_overrides(input_string=overrides, temp_name=TEMP)
        run_specula('calib_pupdata.yml')

# 2. Calibrate IM vs n_subaps, rMods
for i,n_subap in enumerate(n_subaps):
    pup_dist = np.max((min_pup_dist,max_pup_dist/max(n_subaps)*n_subap))
    for rMod in rMods:
        tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}'
        im_tag = tag+'_im'
        if not os.path.exists(os.path.join(root_dir,'im',im_tag+'.fits')):
            overrides = ("{"
                        f"pyr.pup_diam: {n_subap:.1f}, "
                        f"pyr.pup_dist: {pup_dist:.1f}, "
                        f"pyr.mod_amp: {rMod:.1f}, "
                        f"pyr_slopes.pupdata_object: 'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}', "
                        f"pyr_im_calibrator.im_tag: 'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_im', "
                        f"data_store.store_dir: '{SCRATCH}', "
                        "}")
            write_yaml_overrides(input_string=overrides, temp_name=TEMP)
            run_specula('calib_im.yml')

for i,n_subap in enumerate(n_subaps):
    for rMod in rMods:
        tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}'
        im_tag = tag+'_im'
        for N in n_modes:
            if N > max_modes[i]:
                break
            if N not in max_modes and not wanted(n_subap, N):
                continue
            rec_tag = tag+f'_{N:1.0f}modes'        
            if not os.path.exists(os.path.join(root_dir,'rec',rec_tag+'.fits')):
                compute_and_save_rec(root_dir, im_tag=im_tag, rec_tag=rec_tag, Nmodes=N, overwrite=True)


# 3 Calibrate aliasing vs n_subap, rMods, seeing
aliaspath = os.path.join(root_dir,'aliasing')
os.makedirs(aliaspath,exist_ok=True)
for i,n_subap in enumerate(n_subaps):
    pup_dist = np.max((min_pup_dist,max_pup_dist/max(n_subaps)*n_subap))
    # N = n_modes[min(i,len(n_modes)-1)]
    for N in n_modes:
        if N > max_modes[i]:
            break
        for rMod in rMods:
            for seeing in seeings:
                if not wanted(n_subap, N):
                    continue
                tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_{N:1.0f}modes'
                # rec_tag = tag+f'_{N:1.0f}modes'
                if not os.path.exists(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_aliasing.fits')):
                    overrides = ("{"
                                f"pyr.pup_diam: {n_subap:.1f}, "
                                f"pyr.pup_dist: {pup_dist:.1f}, "
                                f"pyr.mod_amp: {rMod:.1f}, "
                                f"dm.nmodes: {N:1.0f}, "
                                f"modal_analysis_random.ifunc_inv_object: '{EK.kl_inverse(N)}', "
                                f"data_store.store_dir: '{SCRATCH}', "
                                f"pyr_slopes.pupdata_object: 'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}', "
                                f"seeing_random.constant: {float(seeing)}, "
                                "}")
                    write_yaml_overrides(input_string=overrides, temp_name=TEMP)
                    run_specula('calib_aliasing.yml')
                    rec = fits.getdata(os.path.join(root_dir,'rec',tag+'.fits'))
                    signals = fits.getdata(os.path.join(SCRATCH,'pyr_signals.fits'))
                    fits.writeto(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_raw_signals.fits'),signals,overwrite=True)
                    fits.writeto(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_slopes_null.fits'),np.mean(signals,axis=0),overwrite=True)

                    frame = np.mean(fits.getdata(os.path.join(SCRATCH,'frames.fits')),axis=0)
                    fits.writeto(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_frame_null.fits'),frame,overwrite=True)

                    modes = (rec @ signals.T).T
                    alias_rms = np.std(modes,axis=0)
                    fits.writeto(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_aliasing.fits'),alias_rms,overwrite=True)

if ARGS.products:
    shutil.rmtree(SCRATCH, ignore_errors=True)
    raise SystemExit

# 4 Calibrate SIMPC vs n_subap, rMods, seeing for the partial-correction levels of levels.py
# (largest grid first; each grid only at its own number of modes, push-pull of those modes only)
ogpath = os.path.join(root_dir,'optgains')
pcimpath = os.path.join(root_dir,'pcim')
os.makedirs(ogpath,exist_ok=True)
os.makedirs(pcimpath,exist_ok=True)
ncycles = 69
import loop_levels as LL
import eb_ekarus as E
def sampling(p, n):
    p['pyr'].update(pup_diam=float(n), pup_dist=float(np.max((min_pup_dist, max_pup_dist/max(n_subaps)*n))))
LOOPS = LL.LoopLevels(E, main_config, root_dir, sampling, GRID_LEVELS, inverse=EK.kl_inverse)
tag_of = lambda c: c if LL.is_loop(c) else level_tag(c)
for i in np.argsort(-n_subaps):
    n_subap, N = n_subaps[i], max_modes[i]
    pup_dist = np.max((min_pup_dist,max_pup_dist/max(n_subaps)*n_subap))
    for level in CALIB_LEVELS[int(n_subap)]:
        cvec_fname = None if LL.is_loop(level) else save_correction_vector(dir_path=root_dir,max_corr=level[0],min_corr=level[1],Nmodes=EK.n_projected(N),Ncorrmodes=level_ncorr(level,N))
        for rMod in rMods:
            if all(os.path.exists(os.path.join(ogpath,f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_s{stag(s)}_{N:1.0f}modes_{tag_of(level)}_og_pl.fits'))
                   for s in og_seeings):
                continue                                        # level already calibrated: no pinv
            im_tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_im'
            im = fits.getdata(os.path.join(root_dir,'im',im_tag+'.fits'))
            im = im[:,:N]
            rec = np.linalg.pinv(im)
            for seeing in og_seeings:
                tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_s{stag(seeing)}_{N:1.0f}modes_{tag_of(level)}'
                if LL.is_loop(level):                           # phases of the closed loop instead of random screens
                    LOOPS.calibrate(tag, LOOPS.make(float(rMod), int(n_subap), float(seeing), int(N), level), float(rMod), int(n_subap), int(N))
                elif not os.path.exists(os.path.join(ogpath,tag+'_og_pl.fits')):
                    simpc_tag = tag+'_simpc_pl'
                    temp_im_tag = tag+'_pcim_temp'
                    # One run: the full push-pull sequence of the N modes is repeated ncycles times,
                    # with a new (frozen) phase screen for each repetition (2N steps)
                    overrides = ("{"
                                f"atmo_random.seed: 1, "
                                f"atmo_random.update_interval: {2*N:1.0f}, "
                                f"pyr.pup_diam: {n_subap:.1f}, "
                                f"pyr.pup_dist: {pup_dist:.1f}, "
                                f"pyr.mod_amp: {rMod:.1f}, "
                                f"pushpull.nmodes: {N:1.0f}, "
                                f"pushpull.ncycles: {ncycles:1.0f}, "
                                f"pushpull.repeat_full_sequence: true, "
                                f"pyr_im_calibrator.nmodes: {N:1.0f}, "
                                f"dm.nmodes: {N:1.0f}, "
                                f"main.total_time: {round(N*0.001*2*ncycles, 6)}, "
                                f"scale_random.constant_mul_data: '{cvec_fname}', "
                                f"modal_analysis_random.ifunc_inv_object: '{EK.kl_inverse(N)}', "
                                f"dm_random.nmodes: {EK.n_projected(N)}, "
                                f"pyr_slopes.pupdata_object: 'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}', "
                                f"seeing_random.constant: {float(seeing)}, "
                                f"pyr_im_calibrator.im_tag: '{temp_im_tag}', "
                                "}")
                    write_yaml_overrides(input_string=overrides, temp_name=TEMP)
                    run_specula('calib_simpc.yml')
                    # ImCalibrator already averages over the ncycles repetitions
                    simpc = fits.getdata(os.path.join(root_dir,'im',temp_im_tag+'.fits'))
                    fits.writeto(os.path.join(pcimpath,simpc_tag+'.fits'),simpc,overwrite=True)
                    og = np.diag(rec @ simpc)
                    fits.writeto(os.path.join(ogpath,tag+'_og_pl.fits'),og,overwrite=True)
                    print('Saved optical gains as: '+tag+'_og_pl')
