"""Optical-gain levels from SPECULA closed loops (user's decision, 2026-12-24), shared by the ekarus and LBT calibrations.

A level 'e<flux>' is the residual phase of a short closed loop at that flux [e-/ms/subap40], for every sampling, rMod and seeing:
leaky integrator of the budget (eb module, OG of the a-priori levels: starting point only), at the best frame rate of the Wiener bound
(rMod 3), exact fractional delay, EMCCD em600, screens on a grid 2x finer than the pupil and limited to its band (fine_atmo.py).
LoopLevels.calibrate measures the interaction matrix around these phases, eb.og_table takes the mode-weighted in-band residual
from the same loop. File <calibration root>/loops/pyr<rm>_<n>x<n>_s<seeing>_<N>modes_e<flux>.fits: N_FRAMES x (amplitude, phase [nm]);
extension RV: variance in time of every controlled mode [nm^2]. Existing files are kept: delete them to run the loop again.
"""
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
import numpy as np
from astropy.io import fits
from specula.mmlib.utils import seeing_tag

CORE = os.path.dirname(os.path.abspath(__file__))
SPECULA = os.path.join(os.path.dirname(sys.executable), 'specula')
N_FRAMES, START, TOTAL = 69, 1.5, 7.0                 # phases kept, evenly spaced in START ... TOTAL [s]
MAX_STEP = 2e-3                                       # [s] longer WFS frames: several steps, the turbulence moves during the exposure
CAM, GAIN = 'em600', 600
SINGLE, SIGNS, POKE_NM = 24, 64, 10.0                # OG calibration: first modes poked one at a time, patterns of the others together, rms of a poke [nm]
SENS_DB = 6.0                                        # stability margin of the loops: largest |S| [dB] (a bright 10x10 loop without it rings)
RM_FS = 3.0                                           # rMod of the choice of the frame rate


def is_loop(level):
    return isinstance(level, str) and level.startswith('e')


def path(root, rm, n, s, N, level):
    return f'{root}/loops/pyr{rm:.1f}_{n}x{n}_s{seeing_tag(s)}_{N}modes_{level}.fits'


def mode_weighted(var):
    """residual of the OG lookup [nm^2]: sum (j / N) var_j of the N controlled modes, ~ variance of the wavefront gradient. At the same total
    residual the OG depends on the controller, at the same weighted one it does not (lbt_eb/og_controllers.py; user, 2026-12-25)"""
    return float((np.arange(1, len(var) + 1) / len(var) * np.asarray(var, float)).sum())


def residual(root, rm, n, s, N, level):
    """mode-weighted in-band residual [nm^2] of a loop level"""
    return mode_weighted(fits.getdata(path(root, rm, n, s, N, level), 'RV')[:N])


class LoopLevels:
    """E: budget module (eb_ekarus / eb_lbt); side: its extra configure() arguments; levels: a-priori levels of the first design;
    sampling(p, n): sets the pyramid / detector of the sampling in the parameters p of the main yml; inverse(N): projection on N controlled modes
    (needed by modes that are not orthogonal), default: the one of the yml"""
    def __init__(self, E, yml, root, sampling, levels, inverse=None, **side):
        self.inverse = inverse
        self.E, self.yml, self.root, self.sampling, self.levels, self.side, self.case = E, os.path.abspath(yml), root, sampling, levels, side, None
        os.makedirs(f'{root}/loops', exist_ok=True)

    def configure(self, n, N):
        if self.case == (n, N):
            return
        f = f'{self.E.ROOT or self.E.ROOTS + "/" + self.side["side"]}/{n}x{n}_{N}modes/config.json'
        old = open(f).read() if os.path.exists(f) else None
        self.E.configure(nsub=n, nmodes=N, check=False, **self.side)
        self.E.GRID_LEVELS = self.levels
        self.E.og_table.cache_clear()
        if old:                                       # the grid of the stored results is not ours
            open(f'{self.E.OUT}/config.json', 'w').write(old)
        self.case = (n, N)

    @contextmanager
    def margin(self):
        """controllers optimised inside have |S| <= SENS_DB"""
        C = self.E.C
        old, C.SENS_MAX_DB = C.SENS_MAX_DB, SENS_DB
        try:
            yield
        finally:
            C.SENS_MAX_DB = old

    def frame_rate(self, n, N, s, flux):
        f = f'{self.root}/loops/frame_rates.json'
        store = json.load(open(f)) if os.path.exists(f) else {}
        k = f'{n}x{n}_{N}modes_s{s:g}_e{flux:g}'
        if k not in store:
            store[k] = min(self.E.FSS, key=lambda fs: self.E.design(RM_FS, s, fs, flux, 'wiener', CAM)['r2'])
            tmp = f'{f}.{os.getpid()}'
            json.dump(store, open(tmp, 'w'), indent=1)
            os.replace(tmp, f)                         # atomic: parallel jobs read this file
        return store[k]

    def simulate(self, name, n, N, rm, s, fs, total, mag, filt, delay, store, every=1):
        import yaml
        p = yaml.safe_load(open(self.yml))
        m = int(np.ceil(1 / fs / MAX_STEP))
        step = int(round(1e9 / fs / m))                # whole ns: the exposure must be a multiple of the step
        ticks = lambda v: int(round(v, 9) * 1e9)       # as seconds_to_t
        while ticks(step * 1e-9) != step or ticks(m * step * 1e-9) != m * step:
            step -= 1
        dt, dt_ccd = round(step * 1e-9, 9), round(m * step * 1e-9, 9)
        p['main'].update(total_time=float(total), time_step=dt)
        p['seeing']['constant'], p['source_ngs']['magnitude'] = float(s), float(mag)
        p['atmo'].pop('fov', None)
        p['atmo'].update({'class': 'fine_atmo.FineAtmoEvolution', 'oversampling': 2, 'seed': 1, 'screens_dir': f'{self.root}/phasescreens/',
                          'band_angles': p['wind_direction']['constant']})
        p['pyr']['mod_amp'] = float(rm)
        p['ocam'].update(dt=dt_ccd, excess_noise=True, emccd_gain=GAIN)
        self.sampling(p, n)
        p['pyr_slopes']['pupdata_object'] = f'pyr_pupdata_{n}x{n}'
        p['pyr_modalrec']['recmat_object'] = f'pyr{rm:.1f}_{n}x{n}_{N}modes'
        p['filter'] = {'class': 'IirFilter', 'iir_filter_data_object': filt, 'delay': float(delay), 'inputs': {'delta_comm': 'pyr_modalrec.out_modes'}}
        p['dm']['nmodes'] = int(N)
        if self.inverse:
            p['true_res']['ifunc_inv_object'] = self.inverse(N)
        for k in ('psf', 'dm_modes', 'atmo_modes'):
            p.pop(k, None)
        return *self.run(name, p, store, {'ef': every}), dt

    def run(self, name, p, store, downsample=None):
        """run SPECULA on the parameters p and save the outputs 'store': (scratch folder, results folder)"""
        import yaml
        d = f'{self.root}/loops/tmp_{name}'
        shutil.rmtree(d, ignore_errors=True)           # scratch folder of this function only
        os.makedirs(d)
        p['data_store'] = {'class': 'DataStore', 'store_dir': d, 'inputs': {'input_list': store}}
        if downsample:
            p['data_store']['downsample_factor_by_input'] = downsample
        yaml.safe_dump(p, open(f'{d}/run.yml', 'w'), sort_keys=False)
        subprocess.run([SPECULA, '--target', '0', '--no-speed-report', f'{d}/run.yml'], check=True, cwd=d,
                       env=dict(os.environ, PYTHONPATH=CORE), stdout=open(f'{d}/log.txt', 'w'), stderr=subprocess.STDOUT)
        return d, f'{d}/{sorted(x for x in os.listdir(d) if os.path.isdir(f"{d}/{x}"))[-1]}'

    def calibrate(self, out, phases, rm, n, N):
        """optical gains diag(R . IM) of the first N modes around the saved phases (file 'phases'), with the pokes of loop_phase.poke_patterns:
        up to 7x fewer steps than one mode at a time. Saves optgains/<out>_og_pl.fits and the mean interaction matrix
        pcim/<out>_simpc_pl.fits (columns of the modes poked together: noisier single elements)"""
        import yaml
        from loop_phase import poke_patterns
        dst = f'{self.root}/optgains/{out}_og_pl.fits'
        if os.path.exists(dst):
            return
        p = yaml.safe_load(open(self.yml))
        q = {k: p[k] for k in ('main', 'source_ngs', 'pyr', 'ocam', 'pyr_slopes', 'dm')}
        W = poke_patterns(N, N_FRAMES, SINGLE, SIGNS).reshape(-1, N)
        n_pat = len(W)
        q['main'].update(time_step=1e-3, total_time=round(2e-3 * n_pat, 6))
        q['pyr'].update(mod_amp=float(rm), inputs={'in_ef': 'ef_mode.out_ef'})
        q['ocam'].update(dt=1e-3, photon_noise=False, readout_noise=False, excess_noise=False)
        self.sampling(q, n)
        q['pyr_slopes']['pupdata_object'] = f'pyr_pupdata_{n}x{n}'
        q['dm'].update(sign=1, nmodes=int(N), inputs={'in_command': 'pokes.output'})
        q['pokes'] = {'class': 'loop_phase.Pokes', 'nmodes': int(N), 'n_phases': N_FRAMES, 'single': SINGLE, 'signs': SIGNS, 'amp': POKE_NM, 'outputs': ['output']}
        q['loop_phase'] = {'class': 'loop_phase.LoopPhase', 'simul_params_ref': 'main', 'source_dict_ref': ['source_ngs'], 'filename': phases,
                           'update_interval': 2 * n_pat // N_FRAMES, 'outputs': ['out_ef']}
        q['ef_mode'] = {'class': 'ElectricFieldCombinator', 'inputs': {'in_ef1': 'loop_phase.out_ef', 'in_ef2': 'dm.out_layer'}, 'outputs': ['out_ef']}
        d, run = self.run(f'og_{out}', q, ['slopes-pyr_slopes.out_slopes'])
        s = fits.getdata(f'{run}/slopes.fits', memmap=False).astype(float)
        assert len(s) == 2 * n_pat and np.isfinite(s).all(), f'{out}: {len(s)} slope vectors saved, expected {2 * n_pat}'
        im = (s[::2] - s[1::2]).T @ W / (2 * POKE_NM * (W ** 2).sum(0))
        rec = np.linalg.pinv(fits.getdata(f'{self.root}/im/pyr{rm:.1f}_{n}x{n}_im.fits')[:, :N].astype(float))
        os.makedirs(f'{self.root}/pcim', exist_ok=True)
        fits.writeto(f'{self.root}/pcim/{out}_simpc_pl.fits', im.astype(np.float32), overwrite=True)
        og = np.einsum('ij,ji->i', rec, im)
        fits.writeto(dst, og, overwrite=True)
        shutil.rmtree(d, ignore_errors=True)
        print(f'OG {out}: {og.min():.3f} - {og.max():.3f}, mean {og.mean():.3f}', flush=True)

    def magnitude(self, n, N, rm, s, flux, fs, filt, delay):
        """magnitude giving 'flux' on the detector: total photoelectrons per frame measured once per sampling at magnitude 9"""
        f = f'{self.root}/loops/zero_point_{n}x{n}.json'
        if not os.path.exists(f):
            d, run, _ = self.simulate(f'zero_{n}', n, N, rm, s, 1000.0, 0.03, 9.0, filt, delay, ['ccd-ocam.out_pixels'])
            got = fits.getdata(f'{run}/ccd.fits', memmap=False).astype(float)[5:].sum((1, 2)).mean()
            json.dump(dict(electrons_per_s=float(got * 1000), magnitude=9.0), open(f, 'w'))
            shutil.rmtree(d, ignore_errors=True)
        return 9.0 - 2.5 * np.log10(flux * self.E.SUB * 1000 / json.load(open(f))['electrons_per_s'])

    def make(self, rm, n, s, N, level):
        """run the loop of the level (if missing) and return its file"""
        out = path(self.root, rm, n, s, N, level)
        if not os.path.exists(out):
            flux = float(level[1:])
            self.configure(n, N)
            fs = self.frame_rate(n, N, s, flux)
            with self.margin():
                r = self.E.exact(rm, s, fs, flux, 'leaky', CAM)
            self.loop(out, rm, n, s, N, flux, fs, r['b'] / r['og'][:N, None], r['a'], float(r['terms'].sum()))
        return out

    def loop(self, out, rm, n, s, N, flux, fs, b, a, want, n_res=None):
        """closed loop with one filter b / a (powers of z^-1) per mode, on the measured modes (no OG correction added here); saves out.
        want: predicted in-band variance [nm^2] (check); n_res: modes of the RV extension (default: the N controlled)"""
        from specula.data_objects.iir_filter_data import IirFilterData
        name = os.path.basename(out)[:-5]
        q = max(b.shape[1], a.shape[1])
        num, den = np.zeros((N, q)), np.zeros((N, q))
        num[:, :b.shape[1]], den[:, :a.shape[1]] = b, a                                 # saved oldest first
        filt = f'loop_{name}'
        os.makedirs(f'{self.root}/filter', exist_ok=True)
        if os.path.exists(f'{self.root}/filter/{filt}.fits'):
            os.remove(f'{self.root}/filter/{filt}.fits')
        IirFilterData(ordnum=np.full(N, q), ordden=np.full(N, q), num=num[:, ::-1].copy(), den=den[:, ::-1].copy()).save(f'{self.root}/filter/{filt}.fits')
        delay = self.E.delay(fs) - 1                   # the DM of a step comes from the previous one: 1 frame
        mag = self.magnitude(n, N, rm, s, flux, fs, filt, delay)
        dt = 1 / fs / int(np.ceil(1 / fs / MAX_STEP))
        every = int((TOTAL - START) / dt / N_FRAMES)
        d, run, dt = self.simulate(name, n, N, rm, s, fs, TOTAL, mag, filt, delay, ['r-true_res.out_modes', 'ef-prop.out_source_ngs_ef'], every)
        rv = fits.getdata(f'{run}/r.fits', memmap=False).astype(float)[int(START / dt):, :n_res or N].var(0)
        ef = fits.getdata(f'{run}/ef.fits', memmap=False)[-N_FRAMES:]
        got = float(rv[:N].sum())
        assert len(ef) == N_FRAMES and np.isfinite(ef).all(), f'{name}: {len(ef)} phases saved'
        h = fits.Header()
        for k, v, c in (('FLUX', flux, 'e-/ms/subap40'), ('FS', fs, '[Hz]'), ('DELAY', delay + 1, '[frames]'), ('RMOD', rm, 'lambda/D'), ('SEEING', s, 'arcsec'),
                        ('INBAND', got ** 0.5, '[nm rms] simulated, controlled modes'), ('BUDGET', want ** 0.5, '[nm rms] predicted (a-priori OG)')):
            h[k] = (float(v), c)
        fits.HDUList([fits.PrimaryHDU(ef.astype(np.float32), h), fits.ImageHDU(rv, name='RV')]).writeto(out + '.tmp', overwrite=True)
        os.replace(out + '.tmp', out)
        shutil.rmtree(d, ignore_errors=True)
        print(f'LOOP {name}: {fs:.0f} Hz, in-band {got ** 0.5:.1f} nm (budget {want ** 0.5:.1f})' + ('  WARNING: far from the budget, loop unstable?' if got > 2 * want else ''), flush=True)
