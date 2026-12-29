"""Optical gains of the DAYTIME calibration of the bench (user, 2026-12-29); the on-sky ones are those of run_oopao_meas.sh.
Pyramid at 635 nm, 38 pixels per pupil image, pupil without obstruction, modes M2C_KL_OOPAO_synthetic on the measured influence functions, turbulence
only within the DM space (saeb_core/dm_atmo.py): the residual is the loop error + the DM modes that are not controlled, no fitting tail.
usage: python bench_og.py products                      pupil, modes, interaction matrices, reconstructors, flux zero point (once, first)
       python bench_og.py pca                           figure results/ekarus_bench/og_pca/og_pca_per_rmod_bench.png: one PCA for each rMod
       python bench_og.py loops [--part i n]            closed loops with the controller of the bench and their optical gains; part i of n
Same method as loop_levels.py: 69 phases of a 7 s loop, interaction matrix around them. Existing files are kept.
Files in calibration/ekarus_bench, optgains/<tag(...)>_og_pl.fits."""
import argparse
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), 'saeb_core'))
import numpy as np
import yaml
from astropy.io import fits

OLD, SRC, ROOT = '/raid1/mmenessini/calibration/ekarus', '/raid1/mmenessini/calibration/EKARUS', '/raid1/mmenessini/calibration/ekarus_bench'
CMD, YML = f'{SRC}/m2c/M2C_KL_OOPAO_synthetic.npy', f'{ROOT}/bench_main.yml'
WAVE, NSUB, NMODES, FS, DELAY, FLUX = 635, 38, 300, 1400.0, 1.6e-3, 1000.0        # [nm], pixels, modes, [Hz], total delay [s], [e-/ms/subap40]
RMODS, SEEINGS = (3.0, 4.0, 5.0), (0.5, 0.75, 1.0, 1.5, 2.0)
SUB = np.pi / 4 * 40 ** 2 * (1 - 0.32 ** 2)                                       # subapertures of the 40x40 grid on sky: unit of the flux
V0 = 11.95                                                                        # Cn2-weighted wind of ekarus_main.yml [m/s]
CASES = ((4, 0.5, 0.99), (12, 0.5, 0.99), (20, 0.5, 0.99), (12, 0.3, 0.99), (12, 0.5, 0.9), (20, 0.3, 0.9))      # wind [m/s], gain, leak


def tag(rm, s, wind, gain, leak):
    from specula.mmlib.utils import seeing_tag
    return f'pyr{rm:.1f}_{NSUB}x{NSUB}_s{seeing_tag(s)}_{NMODES}modes_w{wind:g}_g{gain:g}_l{leak:g}'


def sampling(p, n):
    p['pyr'].update(pup_diam=float(n), pup_dist=60.0)


def loops():
    import loop_levels as LL

    class Bench(LL.LoopLevels):
        wind = V0

        def run(self, name, p, store, downsample=None):
            if 'atmo' in p:
                p['atmo'].update({'class': 'dm_atmo.DMAtmoEvolution', 'ifunc_file': f'{ROOT}/ifunc/dm468_160pix_ifunc.fits'})
                p['wind_speed']['constant'] = [float(v * self.wind / V0) for v in p['wind_speed']['constant']]
            return super().run(name, p, store, downsample)
    return Bench(SimpleNamespace(delay=lambda fs: DELAY * fs, SUB=SUB), YML, ROOT, sampling, None, inverse=lambda N: f'dm468_160pix_kl_inv_{N}modes')


def products():
    import specula
    specula.init(-1)
    from specula.data_objects.ifunc import IFunc
    from specula.data_objects.ifunc_inv import IFuncInv
    from specula.data_objects.m2c import M2C
    from specula.mmlib.compute_rec import compute_and_save_rec
    from specula.mmlib.yaml_overrides import write_yaml_overrides
    from make_measured_basis import measured
    for d in ('ifunc', 'm2c', 'pupilstop', 'pupils', 'im', 'rec', 'filter', 'loops', 'optgains', 'pcim'):
        os.makedirs(f'{ROOT}/{d}', exist_ok=True)
    if not os.path.exists(f'{ROOT}/phasescreens'):
        os.symlink(f'{OLD}/phasescreens', f'{ROOT}/phasescreens')
    y, x = np.indices((160, 160)) - 79.5
    pup = np.hypot(x, y) <= 80
    with fits.open(f'{OLD}/pupilstop/dm468_160pix_160pixels.fits') as h:
        h[1].data = pup.astype(h[1].data.dtype)
        h.writeto(f'{ROOT}/pupilstop/dm468_160pix_160pixels.fits', overwrite=True)
    if not os.path.exists(f'{ROOT}/ifunc/dm468_160pix_kl_inv_{NMODES}modes.fits'):
        IF = measured(pup)
        IF -= IF.mean(1, keepdims=True)
        cmd = np.load(CMD).astype(float)
        m2c = cmd / (cmd.T @ IF).std(1)                                            # every mode 1 rms on the pupil
        kw, mask = dict(target_device_idx=-1, precision=0), pup.astype(np.uint8)
        IFunc(IF, mask=mask, **kw).save(f'{ROOT}/ifunc/dm468_160pix_ifunc.fits', overwrite=True)
        M2C(m2c, **kw).save(f'{ROOT}/m2c/dm468_160pix_m2c.fits', overwrite=True)
        IFuncInv(np.linalg.pinv((m2c.T @ IF)[:NMODES]), mask=mask, **kw).save(f'{ROOT}/ifunc/dm468_160pix_kl_inv_{NMODES}modes.fits', overwrite=True)
    p = yaml.safe_load(open('ekarus_main.yml'))
    p['main']['root_dir'] = ROOT + '/'
    p['source_ngs']['wavelengthInNm'] = p['pyr']['wavelengthInNm'] = WAVE
    sampling(p, NSUB)
    p['pyr_slopes']['pupdata_object'] = f'pyr_pupdata_{NSUB}x{NSUB}'
    yaml.safe_dump(p, open(YML, 'w'), sort_keys=False)
    tmp = f'{ROOT}/scratch'
    os.makedirs(tmp, exist_ok=True)

    def specula_run(calib, over):
        write_yaml_overrides(input_string='{' + over + '}', temp_name=f'{tmp}/over')
        subprocess.run([os.path.join(os.path.dirname(sys.executable), 'specula'), YML, calib, f'{tmp}/over.yml'], check=True)
    if not os.path.exists(f'{ROOT}/pupils/pyr_pupdata_{NSUB}x{NSUB}.fits'):
        specula_run('calib_pupdata.yml', f"pyr_pupdata.output_tag: 'pyr_pupdata_{NSUB}x{NSUB}'")
    for rm in RMODS:
        t = f'pyr{rm:.1f}_{NSUB}x{NSUB}'
        if not os.path.exists(f'{ROOT}/im/{t}_im.fits'):
            specula_run('calib_im.yml', f"pyr.mod_amp: {rm:.1f}, pyr_im_calibrator.im_tag: '{t}_im', data_store.store_dir: '{tmp}'")
        if not os.path.exists(f'{ROOT}/rec/{t}_{NMODES}modes.fits'):
            compute_and_save_rec(ROOT, im_tag=f'{t}_im', rec_tag=f'{t}_{NMODES}modes', Nmodes=NMODES, overwrite=True)
    shutil.rmtree(tmp)
    fil(0.5, 0.99, f'{ROOT}/filter/zero.fits')
    L = loops()
    print('magnitude of the loops', L.magnitude(NSUB, NMODES, 4.0, 1.0, FLUX, FS, 'zero', L.E.delay(1000.0) - 1))


def pca():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m, mk = np.arange(NMODES), dict(zip(SEEINGS, 'ov^Ds'))
    col = dict(zip(CASES, ('#56B4E9', '#0072B2', '#1B2A6B', '#009E73', '#E69F00', '#D55E00')))
    f, ax = plt.subplots(len(RMODS), 4, figsize=(19, 3.9 * len(RMODS)))
    for a, r in zip(ax, RMODS):
        K = [(c, s) for c in CASES for s in SEEINGS]
        X = np.array([fits.getdata(f'{ROOT}/optgains/{tag(r, s, *c)}_og_pl.fits') for c, s in K]).astype(float)
        mu = X.mean(0)
        _, sv, V = np.linalg.svd(X - mu, full_matrices=False)
        V = V * np.sign(V.sum(1, keepdims=True))
        sc, fr = (X - mu) @ V.T, 100 * sv ** 2 / (sv ** 2).sum()
        e = [np.sqrt(((mu + sc[:, :j] @ V[:j] - X) ** 2).mean(1)).max() for j in (1, 2, 3)]
        print(f'rMod {r:g}: PC1-3', np.round(fr[:3], 2), '%; worst rms error with 1, 2, 3 components', np.round(e, 4))
        for x, (c, s) in zip(X, K):
            a[0].semilogx(m + 1, x, color=col[c], lw=1, alpha=.85)
        a[0].semilogx(m + 1, mu, 'k', lw=2.2)
        a[0].set_title(f'rMod {r:g}: {len(X)} curves and their mean')
        for j in (0, 1):
            lo, hi = np.percentile(sc[:, j], [5, 95])
            a[j + 1].fill_between(m + 1, mu + lo * V[j], mu + hi * V[j], color='#0072B2', alpha=.13, lw=0)
            for y, c, t in ((hi * V[j], '#0072B2', 'high score (95th percentile)'), (0, 'k', 'mean'), (lo * V[j], '#D55E00', 'low score (5th percentile)')):
                a[j + 1].semilogx(m + 1, mu + y, color=c, lw=1.8, label=t)
            a[j + 1].set_title(f'rMod {r:g}: PC{j + 1}, {fr[j]:.1f} % of the variance')
        for z, (c, s) in zip(sc, K):
            a[3].plot(z[0], z[1], mk[s], ms=7, color=col[c])
        a[3].set(title=f'rMod {r:g}: worst rms error with 2 PCs {e[1]:.3f}', xlabel='PC1 score', ylabel='PC2 score')
        for b in a[:3]:
            b.set(xlabel='KL mode (from 1)', ylabel='optical gain', ylim=(.5, 1.03))
    ax[0, 0].legend(handles=[plt.Line2D([], [], color=col[c], lw=2, label=f'{c[0]} m/s, gain {c[1]}, leak {c[2]}') for c in CASES], fontsize=8, loc='lower right')
    ax[0, 1].legend(fontsize=8, loc='lower right')
    ax[0, 3].legend(handles=[plt.Line2D([], [], marker=mk[s], ls='', color='grey', label=f'{s:g}"') for s in SEEINGS], fontsize=8)
    for b in ax.flat:
        b.grid(alpha=.25); b.spines[['top', 'right']].set_visible(False)
    f.suptitle('ekarus bench, daytime (635 nm, no obstruction, DM-only turbulence): one PCA for each rMod', fontsize=14); f.tight_layout()
    out = '/raid1/mmenessini/results/ekarus_bench/og_pca'
    os.makedirs(out, exist_ok=True)
    f.savefig(f'{out}/og_pca_per_rmod_bench.png', dpi=80)
    print(f'{out}/og_pca_per_rmod_bench.png')


def fil(gain, leak, f):
    from specula.data_objects.iir_filter_data import IirFilterData
    if os.path.exists(f):
        return
    n = np.full(NMODES, 2)
    IirFilterData(ordnum=n, ordden=n, num=np.tile([0.0, gain], (NMODES, 1)), den=np.tile([-leak, 1.0], (NMODES, 1))).save(f)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('what', choices=('products', 'loops', 'pca'))
    a.add_argument('--part', type=int, nargs=2, default=(0, 1))
    a = a.parse_args()
    if a.what == 'products':
        products()
        sys.exit()
    if a.what == 'pca':
        pca()
        sys.exit()
    L, todo = loops(), [(c, s, rm) for c in CASES for s in SEEINGS for rm in RMODS]
    for (wind, gain, leak), s, rm in todo[a.part[0]::a.part[1]]:
        t = tag(rm, s, wind, gain, leak)
        f, L.wind = f'{ROOT}/loops/{t}.fits', float(wind)
        if not os.path.exists(f):                                                  # 'want' = 1000 nm: no prediction to compare with
            L.loop(f, rm, NSUB, s, NMODES, FLUX, FS, np.full((NMODES, 1), gain), np.tile([1.0, -leak], (NMODES, 1)), 1e6)
        L.calibrate(t, f, rm, NSUB, NMODES)
