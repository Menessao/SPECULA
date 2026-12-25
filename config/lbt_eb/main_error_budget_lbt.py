"""
LBT (SOUL) SPECULA calibrations of the semi-analytical error budget: copy of config/ekarus/main_error_budget.py with
the LBT parameters. usage (from config/lbt_eb, specula env): python main_error_budget_lbt.py dx|sx [stage ...]
stages: pupdata im aliasing simpc (default: all, in this order). Real SOUL layout: 120 px frame, pupils of 40 px,
48 px apart; the samplings are the CCD binnings 1, 2, 3, 4 (40x40, 20x20, 13.3x13.3 named 13x13, 10x10).
"""
import os
import sys
import subprocess
import specula
specula.init(0)

import numpy as np
from astropy.io import fits

from specula.mmlib.yaml_overrides import write_yaml_overrides
from specula.mmlib.compute_rec import compute_and_save_rec

from specula.mmlib.utils import seeing_tag

import levels as LV
from levels import CALIB_LEVELS

SIDE = sys.argv[1] if len(sys.argv) > 1 else 'dx'
assert SIDE in ('dx', 'sx'), 'usage: main_error_budget_lbt.py dx|sx [stage ...]'
STAGES = sys.argv[2:] or ['pupdata', 'im', 'aliasing', 'simpc']


rMods = np.array([0,2,3,4])
n_subaps = np.array([10,13,20,40])
binnings = {40: 1, 20: 2, 13: 3, 10: 4}                 # CCD binning of the 40x40 frame
max_modes = np.array([54,100,250,600])
modes_of = {10: [54], 13: [100], 20: [250], 40: [500, 600]}   # controlled modes calibrated per sampling
seeings = np.array([0.7,1.0,1.3])
# seeing in file names: one decimal when exact (s1.0, s1.5: existing products), else two (s1.25, s1.75);
# the simulation always gets the full value (':1.1f' used to run 1.25 and 1.75 as 1.2 and 1.8)
stag = seeing_tag
# optical gains: these seeings first (the only ones used by eb_ekarus / sensitivity_ekarus), 1.25 and 1.75 later
og_seeings = np.array([0.7,1.0,1.3])

pup_diam, pup_dist = 40.0, 48.0                         # SOUL layout on the unbinned 120 px frame, for every sampling

main_config = f'lbt_main_{SIDE}.yml'
root_dir = f'/raid1/mmenessini/calibration/SOUL/eb_{SIDE}'
TEMP = f'temp_overrides_{SIDE}'                       # per side: dx and sx can run in parallel

# The yml files and temp_overrides.yml are relative paths: run from this directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from sampling import check_sampling                      # config/saeb_core (path set by levels -> lbt_setup)
check_sampling(main_config, [*seeings, *og_seeings])

def run_specula(calib_config):
    """Run a specula simulation, raising CalledProcessError if it fails."""
    subprocess.run(['specula', main_config, calib_config, TEMP + '.yml'], check=True)

# 1. Calibrate pupdata vs n_subaps
for n_subap in (n_subaps if 'pupdata' in STAGES else []):
    if not os.path.exists(os.path.join(root_dir,'pupils',f'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}.fits')):
        overrides = ("{"
                    f"ocam.binning: {binnings[int(n_subap)]}, "
                    f"pyr_pupdata.output_tag: 'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}', "
                    "}")
        write_yaml_overrides(input_string=overrides, temp_name=TEMP)
        run_specula('calib_pupdata.yml')

# 2. Calibrate IM vs n_subaps, rMods
for i,n_subap in enumerate(n_subaps if 'im' in STAGES else []):
    for rMod in rMods:
        tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}'
        im_tag = tag+'_im'
        if not os.path.exists(os.path.join(root_dir,'im',im_tag+'.fits')):
            overrides = ("{"
                        f"ocam.binning: {binnings[int(n_subap)]}, "
                        f"pyr.mod_amp: {rMod:.1f}, "
                        f"pyr_slopes.pupdata_object: 'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}', "
                        f"pyr_im_calibrator.im_tag: 'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_im', "
                        "}")
            write_yaml_overrides(input_string=overrides, temp_name=TEMP)
            run_specula('calib_im.yml')

for i,n_subap in enumerate(n_subaps if 'im' in STAGES else []):
    for rMod in rMods:
        tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}'
        im_tag = tag+'_im'
        for N in modes_of[int(n_subap)]:
            rec_tag = tag+f'_{N:1.0f}modes'        
            if not os.path.exists(os.path.join(root_dir,'rec',rec_tag+'.fits')):
                compute_and_save_rec(root_dir, im_tag=im_tag, rec_tag=rec_tag, Nmodes=N, overwrite=True)


# 3 Calibrate aliasing vs n_subap, rMods, seeing
aliaspath = os.path.join(root_dir,'aliasing')
os.makedirs(aliaspath,exist_ok=True)
for i,n_subap in enumerate(n_subaps if 'aliasing' in STAGES else []):
    for N in modes_of[int(n_subap)]:
        for rMod in rMods:
            for seeing in seeings:
                tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_{N:1.0f}modes'
                # rec_tag = tag+f'_{N:1.0f}modes'
                if not os.path.exists(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_aliasing.fits')):
                    overrides = ("{"
                                f"ocam.binning: {binnings[int(n_subap)]}, "
                                f"pyr.mod_amp: {rMod:.1f}, "
                                f"dm.nmodes: {N:1.0f}, "
                                f"pyr_slopes.pupdata_object: 'pyr_pupdata_{n_subap:.0f}x{n_subap:.0f}', "
                                f"seeing_random.constant: {float(seeing)}, "
                                f"data_store.store_dir: '{os.path.join(root_dir,'scratch_aliasing')}', "
                                "}")
                    write_yaml_overrides(input_string=overrides, temp_name=TEMP)
                    run_specula('calib_aliasing.yml')
                    rec = fits.getdata(os.path.join(root_dir,'rec',tag+'.fits'))
                    signals = fits.getdata(os.path.join(root_dir,'scratch_aliasing','pyr_signals.fits'))
                    fits.writeto(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_raw_signals.fits'),signals,overwrite=True)
                    fits.writeto(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_slopes_null.fits'),np.mean(signals,axis=0),overwrite=True)

                    frame = np.mean(fits.getdata(os.path.join(root_dir,'scratch_aliasing','frames.fits')),axis=0)
                    fits.writeto(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_frame_null.fits'),frame,overwrite=True)

                    modes = (rec @ signals.T).T
                    alias_rms = np.std(modes,axis=0)
                    fits.writeto(os.path.join(aliaspath,tag+f'_s{stag(seeing)}_aliasing.fits'),alias_rms,overwrite=True)

# 4 Calibrate SIMPC vs n_subap, rMods, seeing for the partial-correction levels of levels.py
# (largest grid first; each grid only at its own number of modes, push-pull of those modes only)
ogpath = os.path.join(root_dir,'optgains')
pcimpath = os.path.join(root_dir,'pcim')
os.makedirs(ogpath,exist_ok=True)
os.makedirs(pcimpath,exist_ok=True)
ncycles = 69
import loop_levels as LL
import eb_lbt as E
LOOPS = LL.LoopLevels(E, main_config, root_dir, lambda p, n: p['ocam'].update(binning=binnings[n]), LV.GRID_LEVELS, side=SIDE)
for i in (np.argsort(-n_subaps) if 'simpc' in STAGES else []):
  n_subap = n_subaps[i]
  for N in modes_of[int(n_subap)][::-1]:
    for level in CALIB_LEVELS[int(n_subap)]:
        cvec_fname = None if LL.is_loop(level) else LV.cvec_file(level, SIDE, N)           # loop-shaped levels: written by level_loops.py
        for rMod in rMods:
            if all(os.path.exists(os.path.join(ogpath,f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_s{stag(s)}_{N:1.0f}modes_{LV.tag(level)}_og_pl.fits'))
                   for s in og_seeings):
                continue                                        # level already calibrated: no pinv
            im_tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_im'
            im = fits.getdata(os.path.join(root_dir,'im',im_tag+'.fits'))
            im = im[:,:N]
            rec = np.linalg.pinv(im)
            for seeing in og_seeings:
                tag = f'pyr{rMod:1.1f}_{n_subap:.0f}x{n_subap:.0f}_s{stag(seeing)}_{N:1.0f}modes_{LV.tag(level)}'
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
                                f"ocam.binning: {binnings[int(n_subap)]}, "
                                f"pyr.mod_amp: {rMod:.1f}, "
                                f"pushpull.nmodes: {N:1.0f}, "
                                f"pushpull.ncycles: {ncycles:1.0f}, "
                                f"pushpull.repeat_full_sequence: true, "
                                f"pyr_im_calibrator.nmodes: {N:1.0f}, "
                                f"dm.nmodes: {N:1.0f}, "
                                f"main.total_time: {round(N*0.001*2*ncycles, 6)}, "
                                f"scale_random.constant_mul_data: '{cvec_fname}', "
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
