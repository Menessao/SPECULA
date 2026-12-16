"""
E2E check of the SAEB budget (deck results/ekarus/saeb): the same per-mode leaky integrator in the budget and in SPECULA.
40x40 rMod 5 at 750 nm, 350 KL modes, 1 kHz, total delay 2 frames (IirFilter delay 1), 100 phot/ms/subap (mag MAG),
1.5", fov 2", perfect coronagraph at 750 nm (PsfCoronagraph, Cavarroc), statistics after START.
The budget designs the leaky gains on the OG-compensated measurement y / OG: the E2E filter is (G / OG) / (1 - leak z^-1).
Cases (CASES): leaky at 1.5", 100 phot/ms/subap; IIR2 at 1.0", 1000 phot/ms/subap; IIR2 at 1.5", 100 (iir2m). The budget at another seeing scales
turbulence (r0), aliasing, OG table and fitting halo as fig_fix does; controllers re-optimised at the converged OG.
usage: python saeb_e2e.py design | check | run | analyse  [case];  figure [cases]       (AO_DEVICE / --target: GPU 1)
"""
import os
import sys
import json
import subprocess
import numpy as np
from astropy.io import fits

OUT = '/raid1/mmenessini/results/ekarus/saeb/e2e'
CALIB = '/raid1/mmenessini/calibration/ekarus'
N, START, GPU = 350, 0.5, 1
TOTAL = float(os.environ.get('E2E_TOTAL', 5.0))
CASES = {'leaky': dict(kind='leaky', see=1.5, flux=100.0), 'iir2': dict(kind='iir2', see=1.0, flux=1000.0),
         'iir2r': dict(kind='iir2', see=1.0, flux=1000.0, sens=10.0),      # iir2r: diagnostic, |S| <= 10 dB
         'iir2m': dict(kind='iir2', see=1.5, flux=100.0)}                  # iir2m: IIR2 at the leaky operating point
# *_sn: the same controllers (coefficients and budget of the base case) with the pyramid slope null subtracted in PyrSlopec:
# the turbulence-averaged null of the aliasing calibration (mean slopes on 350-mode-corrected screens at the case seeing)
CASES.update({k + '_sn': dict(CASES[k], base=k, sn=True) for k in ('leaky', 'iir2', 'iir2m')})
CASE = sys.argv[2] if len(sys.argv) > 2 else 'leaky'
BASE = CASES[CASE].get('base', CASE)
KIND, SEEING, FLUX = CASES[CASE]['kind'], CASES[CASE]['see'], CASES[CASE]['flux']
TAG = f'saeb_e2e_{BASE}_350modes' if BASE == 'leaky' else f'saeb_e2e_{BASE}_s{SEEING:.1f}_f{FLUX:g}_350modes'
SN_TAG = f'saeb_pyr5.0_40x40_350modes_s{SEEING:.1f}_sn' if CASES[CASE].get('sn') else None
MAG = 4.04 - 2.5 * np.log10(FLUX / 100.0)          # 4.04: 99.1 phot/ms/subap measured (check)
ODIR = OUT if CASE == 'leaky' else f'{OUT}/{CASE}'
BDIR = OUT if BASE == 'leaky' else f'{OUT}/{BASE}'   # budget.npz of the base case
HERE = os.path.dirname(os.path.abspath(__file__))
SPECULA = '/home/mmenessini/.conda/envs/specula/bin/specula'


def budget():
    """Fixed point OG <-> residual at SEEING, FLUX with the KIND controller optimised on every mode; cached."""
    import saeb_figures as S
    import ao_control as C
    import torch
    f = f'{BDIR}/budget.npz'
    if os.path.exists(f):
        return dict(np.load(f))
    assert BASE == CASE, f'run design {BASE} first'
    phi, sp = FLUX * S.SUB, S.spectra()
    r2 = S.og_table(40, SEEING)[0][0]
    for it in range(8):
        og = S.og_of(40, r2, SEEING)
        b, a, J = [], [], []
        for i in range(0, N, 50):
            L = C.Loop(sp, S.FS, S.DELTA, alias_var=S.alias_var(40, SEEING), og=og, noise=S.noise0(40, phi) / og ** 2,
                       r0=sp.r0 * S.SEE / SEEING, modes=np.arange(i, min(i + 50, N)))
            c = L.optimize(KIND, sens_max_db=CASES[CASE].get('sens', 20.0))
            b.append(c.b), a.append(c.a), J.append(c.J)
            del L
            torch.cuda.empty_cache()
        b, a, J = np.concatenate(b), np.concatenate(a), np.concatenate(J)
        print(f'  iteration {it}: {np.sqrt(J.sum()):.1f} nm, OG {og.min():.2f}-{og.max():.2f}', flush=True)
        if abs(J.sum() / r2 - 1) < 5e-3:
            break
        r2 = float(J.sum())
    os.makedirs(BDIR, exist_ok=True)
    np.savez(f, b=b, a=a, og=og, J=J)
    return dict(b=b, a=a, og=og, J=J)


def make_sn():
    """Slope null (Slopes, not interleaved like PyrSlopec) in calibration/ekarus/slopenulls from the aliasing-calibration null."""
    import specula
    specula.init(-1)                          # CPU: data object only
    from specula.data_objects.slopes import Slopes
    f = f'{CALIB}/slopenulls/{SN_TAG}.fits'
    if not os.path.exists(f):
        sn = fits.getdata(f'{CALIB}/aliasing/pyr5.0_40x40_350modes_s{SEEING:.1f}_slopes_null.fits').astype(np.float32)
        os.makedirs(f'{CALIB}/slopenulls', exist_ok=True)
        Slopes(slopes=sn, interleave=False).save(f, overwrite=False)
        print('saved', f, f'(rms {sn.std():.4f})')


def design():
    if BASE != CASE:
        assert os.path.exists(f'{CALIB}/filter/{TAG}.fits'), f'run design {BASE} first'
        print(f'{CASE}: reuses {TAG}')
        return make_sn()
    import saeb_figures as S
    import ao_control as C
    if CASE == 'leaky':                       # the original run: gains from the leaky design OG at 1.5", 100 phot/ms/subap
        phi = S.PHI['mid']
        og = S.design(40, phi, 'leaky')['og']
        b, a, J = [], [], []
        for i in range(0, N, 50):
            L = C.Loop(S.spectra(), S.FS, S.DELTA, alias_var=S.alias_var(40), og=og, noise=S.noise0(40, phi) / og ** 2,
                       modes=np.arange(i, min(i + 50, N)))
            c = L.optimize('leaky')
            b.append(c.b), a.append(c.a), J.append(c.J)
        b, a, J = np.concatenate(b), np.concatenate(a), np.concatenate(J)
    else:
        d = budget()
        b, a, og, J = d['b'], d['a'], d['og'], d['J']
    print(f'{KIND} design, {SEEING}", {FLUX:g} phot/ms/subap: {np.sqrt(J.sum()):.1f} nm, b {np.round(b[[0, 99, 349]], 3).tolist()}, '
          f'a {np.round(a[[0, 99, 349]], 4).tolist()}, OG {og.min():.2f}-{og.max():.2f}')
    os.makedirs(ODIR, exist_ok=True)
    np.savez(f'{ODIR}/coeffs.npz', b=b, a=a, og=og, J=J)
    from specula.data_objects.iir_filter_data import IirFilterData
    n = max(b.shape[1], a.shape[1])
    num, den = np.zeros((N, n)), np.zeros((N, n))
    num[:, :b.shape[1]], den[:, :a.shape[1]] = b / og[:N, None], a      # powers of z^-1, then SPECULA order (oldest first)
    iir = IirFilterData(ordnum=np.full(N, n), ordden=np.full(N, n), num=num[:, ::-1].copy(), den=den[:, ::-1].copy())
    os.makedirs(f'{CALIB}/filter', exist_ok=True)
    iir.save(f'{CALIB}/filter/{TAG}.fits')
    print('saved', f'{CALIB}/filter/{TAG}.fits')


def yml(total, store, check=False):
    src = open(f'{HERE}/ekarus_main.yml').read()
    import yaml
    p = yaml.safe_load(src)
    p['main']['total_time'] = total
    p['source_ngs']['magnitude'] = float(MAG)
    p['seeing']['constant'] = SEEING
    p['atmo']['fov'] = 2.0
    p['pyr_modalrec']['recmat_object'] = 'pyr5.0_40x40_350modes'
    if SN_TAG:
        make_sn()
        p['pyr_slopes']['sn_object'] = SN_TAG
    del p['filter']
    p['filter'] = dict(**{'class': 'IirFilter'}, iir_filter_data_object=TAG, delay=1.0,
                       inputs=dict(delta_comm='pyr_modalrec.out_modes'))
    p['dm']['nmodes'] = N
    del p['psf']
    p['coro'] = dict(**{'class': 'PsfCoronagraph'}, simul_params_ref='main', wavelengthInNm=750, nd=4, start_time=START,
                     inputs=dict(in_ef='prop.out_source_ngs_ef'))
    if not os.environ.get('E2E_MEAS'):
        for k in ('dm_modes', 'atmo_modes'):
            p.pop(k, None)
    lst = ['ao_res-true_res.out_modes']
    if check:
        lst += ['ccd-ocam.out_pixels']
    else:
        lst += ['psf-coro.out_int_psf', 'coro-coro.out_int_coronagraph_psf', 'sr-coro.out_sr']
        if os.environ.get('E2E_MEAS'):
            lst += ['meas-pyr_modalrec.out_modes', 'dm_modes-dm_modes.out_modes', 'atmo_modes-atmo_modes.out_value', 'dm_cmd-filter.out_comm']
    p['data_store'] = dict(**{'class': 'DataStore'}, store_dir=store, inputs=dict(input_list=lst))
    f = f'{ODIR}/{"check" if check else "run"}.yml'
    with open(f, 'w') as fh:
        yaml.safe_dump(p, fh, sort_keys=False)
    return f


def simulate(total, name, check=False):
    store = f'{ODIR}/{name}'
    os.makedirs(store, exist_ok=True)
    f = yml(total, store, check)
    r = subprocess.run([SPECULA, '--target', str(GPU), '--no-speed-report', f], cwd=HERE)
    if r.returncode:
        sys.exit(r.returncode)
    return os.path.join(store, sorted(os.listdir(store))[-1])


def check():
    path = simulate(0.3, 'check', check=True)
    ccd = fits.getdata(f'{path}/ccd.fits').astype(float)
    res = fits.getdata(f'{path}/ao_res.fits').astype(float)
    sub = np.pi / 4 * 40 ** 2 * (1 - 0.32 ** 2)
    print(f'flux: {ccd[50:].sum((1, 2)).mean() / sub:.1f} phot/ms/subap (target {FLUX:g}); residual rms first 350 modes after 0.1 s: '
          f'{np.sqrt((res[100:, :N] ** 2).mean(0).sum()):.1f} nm')


def run():
    path = simulate(TOTAL, 'run')
    json.dump(dict(path=path), open(f'{ODIR}/last_run.json', 'w'))
    print('run done', path)




def analyse():
    import saeb_figures as S
    import matplotlib.pyplot as plt
    path = json.load(open(f'{ODIR}/last_run.json'))['path']
    psf, coro = fits.getdata(f'{path}/psf.fits')[-1].astype(float), fits.getdata(f'{path}/coro.fits')[-1].astype(float)
    res = fits.getdata(f'{path}/ao_res.fits').astype(float)[int(START * 1000):]
    amp = [x.data for x in fits.open(f'{CALIB}/pupilstop/dm468_160pix_160pixels.fits') if x.data is not None][0].astype(float)
    n = psf.shape[0]
    dlpeak = amp.sum() ** 2 / (n * n * (amp ** 2).sum())               # unit-sum PSF, same padding
    cy, cx = np.unravel_index(np.argmax(psf), psf.shape)
    print(f'E2E: SR {psf.max() / dlpeak:.3f} (mean instantaneous {fits.getdata(f"{path}/sr.fits")[int(START * 1000):].mean():.3f}), centre {cy},{cx}')
    y, x = np.indices(psf.shape)
    ir = np.round(np.hypot(x - cx, y - cy)).astype(int)
    prof = lambda I: np.bincount(ir.ravel(), I.ravel()) / np.bincount(ir.ravel())
    pd = n // 160                                                     # pixels per lambda/D
    rE = np.arange(ir.max() + 1) / pd
    cE = prof(coro) / dlpeak
    J = S.all_modes(S.PHI['mid'], 'leaky') if BASE == 'leaky' else budget()['J']
    H, fit, dl, prf, r = S.halos()
    fit = fit * (SEEING / S.SEE) ** (5 / 3)
    P = np.array([prf(h) for h in H])
    first = J @ P + prf(fit)
    exact_img = coro_image(J, fit)
    exact = prf(exact_img)
    jE = (res[:, :N] ** 2).mean(0)
    print(f'per-mode residual: E2E {np.sqrt(jE.sum()):.1f} nm, budget {np.sqrt(J.sum()):.1f} nm; E2E modes 351-443 {np.sqrt((res[:, N:] ** 2).mean(0).sum()):.1f} nm')
    for q in (2, 3, 5, 8, 12, 16):
        print(f'  r = {q:2d}: E2E {np.interp(q, rE, cE):.2e}  budget exact {np.interp(q, r, exact):.2e}  first order {np.interp(q, r, first):.2e}'
              f'  ratio E2E/exact {np.interp(q, rE, cE) / np.interp(q, r, exact):.2f}')
    np.savez(f'{ODIR}/profiles.npz', rE=rE, cE=cE, r=r, exact=exact, first=first, jE=jE, J=J, sr=psf.max() / dlpeak,
             img_e2e=coro[cy - 16 * pd:cy + 16 * pd + 1, cx - 16 * pd:cx + 16 * pd + 1] / dlpeak,
             img_eb=exact_img[exact_img.shape[0] // 2 - 16 * pd:exact_img.shape[0] // 2 + 16 * pd + 1,
                              exact_img.shape[0] // 2 - 16 * pd:exact_img.shape[0] // 2 + 16 * pd + 1])


def coro_image(J, fit):
    """S.coro_image with the fitting halo of SEEING."""
    import saeb_figures as S
    H, _, dl, prof, r = S.halos()
    halo = np.tensordot(J, H, 1) + fit
    ift = lambda I: np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(I))).real * I.size
    otf, B = ift(dl), ift(halo)
    B = np.where(otf > 1e-3 * otf.max(), B / np.maximum(otf, 1e-3 * otf.max()), 0)
    s2 = B.max()
    psf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(otf * np.exp(-(s2 - B))))).real / otf.size
    return psf - np.exp(-s2) * dl


def figure():
    """One figure per case: E2E and budget images, radial profiles (E2E, budget, budget first order)."""
    import saeb_figures as S
    for k in sys.argv[2:] or ('leaky', 'iir2'):
        d = dict(np.load(f'{OUT if k == "leaky" else OUT + "/" + k}/profiles.npz'))
        f, ax = S.fig_mm(144, 44, 1, 3, width_ratios=(1, 1, 1.35))
        for a_, I, t in ((ax[0], d['img_e2e'], 'E2E'), (ax[1], d['img_eb'], 'budget')):
            im = a_.imshow(np.log10(np.maximum(I, 1e-12)), cmap='turbo', vmin=-5.5, vmax=-2, extent=(-16.1, 16.1, -16.1, 16.1), origin='lower')
            a_.set(title=t, xlabel='λ/D', xticks=(-15, 0, 15), yticks=(-15, 0, 15))
            a_.grid(False)
        ax[0].set_ylabel('λ/D')
        f.colorbar(im, ax=ax[:2], shrink=0.85, label='log$_{10}$ raw contrast')
        x = ax[2]
        x.semilogy(d['rE'], d['cE'], color=S.MB, lw=1.8, label='E2E')
        x.semilogy(d['r'], d['exact'], '--', color=S.MO, lw=1.6, label='budget')
        x.semilogy(d['r'], d['first'], ':', color=S.MO, lw=1.2, alpha=0.7, label='budget, first order (PSD)')
        x.set(xlabel='Separation [λ/D]', ylabel='Raw contrast', xlim=(0.5, 20), ylim=(1e-6, 1e-1), title='Radial profiles')
        x.legend(loc='upper right')
        S.save(f, f's_e2e_{k}')


def nullfig():
    """Backup: IIR2 E2E coronagraphic profiles with and without the slope null; modes of the null |R s0| (and |R s0| / OG,
    the static residual it leaves without subtraction) with the measured static E2E residual of both runs."""
    import saeb_figures as S
    d0, d1 = (dict(np.load(f'{OUT}/{k}/profiles.npz')) for k in ('iir2', 'iir2_sn'))
    R = fits.getdata(f'{CALIB}/rec/pyr5.0_40x40_350modes.fits', 'REC').astype(float)
    sn = fits.getdata(f'{CALIB}/aliasing/pyr5.0_40x40_350modes_s1.0_slopes_null.fits').astype(float)
    og = np.load(f'{OUT}/iir2/budget.npz')['og'][:N]
    m = R @ sn
    mean = {k: fits.getdata(json.load(open(f'{OUT}/{k}/last_run.json'))['path'] + '/ao_res.fits').astype(float)[int(START * 1000):, :N].mean(0)
            for k in ('iir2', 'iir2_sn')}
    f, ax = S.fig_mm(144, 54, 1, 2)
    x = ax[0]
    x.semilogy(d0['rE'], d0['cE'], color=S.MO, lw=1.6, label='E2E, no slope null')
    x.semilogy(d1['rE'], d1['cE'], color=S.MB, lw=1.6, label='E2E, slope null')
    x.semilogy(d1['r'], d1['exact'], '--', color='k', lw=1.2, label='budget')
    x.set(xlabel='Separation [λ/D]', ylabel='Raw contrast', xlim=(0.5, 20), ylim=(2e-5, 2e-3), title='IIR2 coronagraphic profiles')
    x.legend(loc='upper right')
    x = ax[1]
    j = np.arange(1, N + 1)
    x.loglog(j, np.abs(m), color=S.MP, lw=1.2, label='slope null $|R\\,s_0|$')
    x.loglog(j, np.abs(mean['iir2']), '.', color=S.MO, ms=3, label='E2E static residual, no slope null')
    x.loglog(j, np.abs(mean['iir2_sn']), '.', color=S.MB, ms=3, label='E2E static residual, slope null')
    x.set(xlabel='KL mode', ylabel='Amplitude [nm]', xlim=(0.9, N * 1.05), ylim=(1e-2, 300),
          title=f'Slope null modes: {np.sqrt((m ** 2).sum()):.1f} nm rms ({np.sqrt(((m / og) ** 2).sum()):.1f} nm / OG)')
    x.legend(loc='upper right', fontsize='small', ncol=1)
    for k, dx, dy in ((4, 3, 3), (9, 8, -6), (17, 6, 2), (71, 5, 0)):
        x.annotate(f'{k + 1}', (k + 1, abs(m[k])), xytext=(dx, dy), textcoords='offset points', fontsize='small', color=S.MP)
    f.tight_layout()
    S.save(f, 's_e2e_iir2_null')


if __name__ == '__main__':
    dict(design=design, check=check, run=run, analyse=analyse, figure=figure, budget=budget, nullfig=nullfig)[sys.argv[1]]()
