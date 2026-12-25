"""How much of the per-screen modal crosstalk gets through the closed loop? SPECULA run at one budget point.
Leaky integrator designed by eb_lbt (budget without crosstalk), same delay, flux and EMCCD noise in SPECULA. Three measurements
of every step with the same reconstructor: m (noisy, drives the loop), m0 (same pyramid frame, no noise), mp (second pyramid on
the residual with the controlled modes removed: aliasing of that step). With r = in-band residual (projection of the phase):
  m = OG r + a + (m - m0) + x,   a = mp OG / OG_perfect,   OG_j = <(m0 - a)_j r_j> / <r_j^2>,   x = crosstalk (+ gain fluctuation, higher orders)
The loop is linear in modal space (per-mode filter), so replaying it with one input at a time (turbulence, aliasing, noise, x)
splits r exactly: the sum must give back the simulated r (closure).
The replay of this script (not SPECULA: 'delay' of its filters can be fractional) needs a whole number of frames of delay:
fs = (n - 1) / (latency + readout / binning), n = 2 or 3, the better in the budget.
usage: python e2e_crosstalk.py design|check|run|analyse|poke|budgetct|all SIDE NSUB SEEING [FLUX=1 RMOD=3]   |   figure|pokefig SIDE   (E2E_GPU, AO_DEVICE, E2E_SEED)"""
import os, sys, json, subprocess
import numpy as np
from astropy.io import fits
OUT = '/raid1/mmenessini/results/lbt/eb_lbt_paper'
SPECULA = '/home/mmenessini/.conda/envs/specula/bin/specula'
HERE = os.path.dirname(os.path.abspath(__file__))
TOTAL, START = float(os.environ.get('E2E_TOTAL', 7.0)), float(os.environ.get('E2E_START', 1.0))
GPU = os.environ.get('E2E_GPU', '0')
FINE = int(os.environ.get('E2E_FINE', 2))                         # moving layers on a grid FINE x finer than the pupil (saeb_core/fine_atmo.py); 1: AtmoEvolution
SEED = int(os.environ.get('E2E_SEED', 1))                         # turbulence seed (same design, other screens)
BAND = int(os.environ.get('E2E_BAND', 1))                         # 1: layers limited to the band of the pupil grid (no folded power, "b")
VAR = (f'_fine{FINE}' + 'b' * BAND if FINE > 1 else '') + (f'_seed{SEED}' if SEED != 1 else '')
EF_STEP = 47                                                       # phase of the loop stored every EF_STEP frames (poke)
CMD = sys.argv[1]
SIDE = sys.argv[2]
if CMD not in ('figure', 'pokefig'):
    n, s = int(sys.argv[3]), float(sys.argv[4])
    flux, rm = [float(x) for x in sys.argv[5:7]] + [1.0, 3.0][len(sys.argv[5:7]):]
    TAG = f'e2e_ct_{n}x{n}_s{s:g}_f{flux:g}_rmod{rm:g}'
    DIR = f'{OUT}/{SIDE}/e2e_crosstalk/{TAG}{VAR}'
    os.makedirs(DIR, exist_ok=True)


def budget_setup():
    import eb_lbt as E, lbt_setup as L
    E.ROOTS = OUT
    E.configure(side=SIDE, nsub=n, nmodes=L.NMODES[n][0], seeings=(s,), check=False)
    if not all(os.path.exists(E.og_file(rm, s, c)) for c in E.GRID_LEVELS[n]):
        E.GRID_LEVELS = E.LV.GRID_LEVELS                           # loops not calibrated yet: a-priori levels
    return E, L


def design():
    from specula.data_objects.iir_filter_data import IirFilterData
    E, L = budget_setup()
    lat, best = E.delay(1.0) - 1, None
    for nd in (2, 3):
        fs = (nd - 1) / lat
        r = E.exact(rm, s, fs, flux, 'leaky', 'em600')
        t = np.sqrt(r['terms'].sum(1))
        print(f'{TAG}: {fs:.0f} Hz, {nd} frames: lag {t[0]:.1f} aliasing {t[1]:.1f} noise {t[2]:.1f} in-band {np.sqrt((t ** 2).sum()):.1f} nm', flush=True)
        if best is None or r['terms'].sum() < best['terms'].sum():
            best = dict(r, fs=fs, frames=nd)
    N, b, a = L.NMODES[n][0], best['b'], best['a']
    q = max(b.shape[1], a.shape[1])
    num, den = np.zeros((N, q)), np.zeros((N, q))
    num[:, :b.shape[1]], den[:, :a.shape[1]] = b / best['og'][:N, None], a        # powers of z^-1, saved oldest first
    os.makedirs(f'{E.CAL}/filter', exist_ok=True)
    f = f'{E.CAL}/filter/{TAG}.fits'
    if os.path.exists(f):
        os.remove(f)                                                              # written only by this script (TAG)
    IirFilterData(ordnum=np.full(N, q), ordden=np.full(N, q), num=num[:, ::-1].copy(), den=den[:, ::-1].copy()).save(f)
    np.savez(f'{DIR}/budget.npz', N=N, num=num, den=den, og_perfect=E.og_perfect(rm, s), alias_cal=E.alias_var(rm, s),
             noise_cal=E.noise0(rm, s, flux, best['fs'], 'em600'), fitting=E.fitting(s), sub=E.SUB, cal=E.CAL,
             binning=L.BINNING[n], **{k: v for k, v in best.items() if k not in ('b', 'a')})


def simulate(total, mag, name):
    import yaml
    d = np.load(f'{DIR}/budget.npz'); N, fs = int(d['N']), float(d['fs'])
    dt = 1.0 / fs
    p = yaml.safe_load(open(f'{HERE}/lbt_main_{SIDE}.yml'))
    p['main'].update(total_time=float(total), time_step=dt)
    p['seeing']['constant'], p['atmo']['fov'], p['source_ngs']['magnitude'] = s, 2.0, float(mag)
    import lbt_setup, warnings                                     # lbt_setup: config/saeb_core on the path
    from sampling import check_sampling
    check_sampling(f'{HERE}/lbt_main_{SIDE}.yml', s)
    if FINE == 1:
        warnings.warn('AtmoEvolution on the pupil grid: the interpolation of the moving layers smooths the turbulence (E2E_FINE=2)', RuntimeWarning)
    if FINE > 1:
        del p['atmo']['fov']
        p['atmo'].update({'class': 'fine_atmo.FineAtmoEvolution', 'oversampling': FINE, 'screens_dir': p['main']['root_dir'] + 'phasescreens/'})
        if BAND:
            p['atmo']['band_angles'] = p['wind_direction']['constant']
    p['atmo']['seed'] = SEED
    p['pyr']['mod_amp'] = rm
    p['ocam'].update(binning=int(d['binning']), dt=dt, excess_noise=True, emccd_gain=600)
    p['pyr_slopes']['pupdata_object'] = f'pyr_pupdata_{n}x{n}'
    p['pyr_modalrec']['recmat_object'] = f'pyr{rm:.1f}_{n}x{n}_{N}modes'
    p['filter'] = {'class': 'IirFilter', 'iir_filter_data_object': TAG, 'delay': float(d['frames'] - 1),
                   'inputs': {'delta_comm': 'pyr_modalrec.out_modes'}}
    p['dm']['nmodes'] = N
    # noiseless twin of the detector on the same pyramid, and second pyramid on the residual without the controlled modes
    copy = lambda k, **inp: dict(json.loads(json.dumps(p[k])), inputs=inp)
    quiet = dict(photon_noise=False, readout_noise=False, excess_noise=False)
    p['dm_perp'] = copy('dm', in_command='true_res.out_modes')
    p['ef_perp'] = {'class': 'ElectricFieldCombinator', 'inputs': dict(in_ef1='prop.out_source_ngs_ef', in_ef2='dm_perp.out_layer'), 'outputs': ['out_ef']}
    p['pyr_perp'] = copy('pyr', in_ef='ef_perp.out_ef')
    for k, src in (('clean', 'pyr'), ('perp', 'pyr_perp')):
        p[f'ocam_{k}'] = dict(copy('ocam', in_i=f'{src}.out_i'), **quiet); p[f'ocam_{k}'].pop('emccd_gain')
        p[f'slopes_{k}'] = copy('pyr_slopes', in_pixels=f'ocam_{k}.out_pixels')
        p[f'rec_{k}'] = copy('pyr_modalrec', in_slopes=f'slopes_{k}.out_slopes')
    del p['atmo_modes']
    p['psf']['start_time'] = min(START, total / 2)
    lst = ['r-true_res.out_modes', 'm-pyr_modalrec.out_modes', 'm0-rec_clean.out_modes', 'mp-rec_perp.out_modes',
           'dm-dm_modes.out_modes', 'sr-psf.out_sr', 'ef-prop.out_source_ngs_ef']
    if name == 'check':
        lst.append('ccd-ocam.out_pixels')
    p['data_store'] = {'class': 'DataStore', 'store_dir': f'{DIR}/{name}', 'inputs': {'input_list': lst},
                       'downsample_factor_by_input': {'ef': EF_STEP}}
    os.makedirs(f'{DIR}/{name}', exist_ok=True)
    f = f'{DIR}/{name}.yml'
    yaml.safe_dump(p, open(f, 'w'), sort_keys=False)
    r = subprocess.run([SPECULA, '--target', GPU, '--no-speed-report', f], cwd=HERE, env=dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(HERE), 'saeb_core')))
    if r.returncode:
        sys.exit(r.returncode)
    return f'{DIR}/{name}/{sorted(os.listdir(f"{DIR}/{name}"))[-1]}'


def mag_of():
    """magnitude giving 'flux' photoelectrons / ms / subap40 on the detector, from the measured mean frame (check)"""
    return json.load(open(f'{DIR}/check.json'))['mag']


def check():
    d = np.load(f'{DIR}/budget.npz'); fs = float(d['fs'])
    want = flux * float(d['sub']) * 1000 / fs                      # photoelectrons per frame
    got, mag = None, 9.0
    p = simulate(40 / fs, mag, 'check')
    got = fits.getdata(f'{p}/ccd.fits').astype(float)[5:].sum((1, 2)).mean()
    new = mag + 2.5 * np.log10(got / want)
    json.dump(dict(mag=float(new), measured=float(got), wanted=float(want), at_mag=mag), open(f'{DIR}/check.json', 'w'))
    print(f'{TAG}: {got:.0f} e-/frame at mag {mag:g}, {want:.0f} wanted: mag {new:.2f}', flush=True)


def run():
    p = simulate(TOTAL, mag_of(), 'run')
    json.dump(dict(path=p), open(f'{DIR}/run.json', 'w'))


def replay(num, den, og, D, phi, meas):
    """residual of the linear modal loop: r_k = phi_k - u_(k-D), u = filter(og r + meas); (T, N) arrays"""
    T, N = phi.shape
    r, u, m = np.zeros((T, N)), np.zeros((T, N)), np.zeros((T, N))
    for k in range(T):
        r[k] = phi[k] - (u[k - D] if k >= D else 0)
        m[k] = og * r[k] + meas[k]
        y = sum(num[:, i] * m[k - i] for i in range(num.shape[1]) if k >= i) - sum(den[:, i] * u[k - i] for i in range(1, den.shape[1]) if k >= i)
        u[k] = y / den[:, 0]
    return r


def analyse():
    d = np.load(f'{DIR}/budget.npz'); N, fs = int(d['N']), float(d['fs'])
    p = json.load(open(f'{DIR}/run.json'))['path']
    g = lambda k: fits.getdata(f'{p}/{k}.fits').astype(float)
    r, m, m0, mp, dm = (g(k)[:, :N] for k in ('r', 'm', 'm0', 'mp', 'dm'))
    T, k0 = len(r), int(START * fs)
    phi = r.copy(); phi[1:] -= dm[:-1]                             # the DM shape seen at step k is the one of step k - 1 (dm = -command)
    # slope null: the mean of every measurement is removed (variances, never mean squares). The frames of a closed loop are
    # correlated in time, so var(difference of 2 frames) / 2 would lose the slow part: subtract the time mean instead.
    var = lambda v: v[k0:].var(0)
    c = lambda v: v[k0:] - v[k0:].mean(0)
    og = (c(m0 - mp) * c(r)).sum(0) / (c(r) ** 2).sum(0)
    # mp is measured with the controlled modes perfectly removed, so it carries OG_perfect: in the loop it is seen with the loop OG
    # (og and al depend on each other: iterate, one pass leaves the 10x10 gains 1-2 % too high)
    for _ in range(100):
        al = mp * og / d['og_perfect'][:N]
        old, og = og, (c(m0 - al) * c(r)).sum(0) / (c(r) ** 2).sum(0)
        if np.abs(og / old - 1).max() < 1e-6:
            break
    else:
        print(f'{TAG}: WARNING optical gain / aliasing iteration not converged', flush=True)
    al = mp * og / d['og_perfect'][:N]
    # scatter of the OG estimate: the same regression on 6 consecutive parts of the run
    parts = np.array([(u * v).sum(0) / (v * v).sum(0) for u, v in zip(np.array_split(c(m0 - al), 6), np.array_split(c(r), 6))])
    sd = parts.std(0, ddof=1) / np.sqrt(len(parts))
    nz, x = m - m0, m0 - al - og * r
    D, z = int(d['frames']), np.zeros_like(r)
    num, den = d['num'], d['den']
    full = replay(num, den, og, D, phi, al + nz + x)
    err = np.sqrt(((full - r)[k0:] ** 2).mean(0).sum())
    P = dict(turbulence=replay(num, den, og, D, phi, z), aliasing=replay(num, den, og, D, z, al), noise=replay(num, den, og, D, z, nz),
             crosstalk=replay(num, den, og, D, z, x))
    V = {k: var(v) for k, v in P.items()}
    rv = var(r)
    rms = lambda v: float(np.sqrt(np.sum(v)))
    tot = rms(rv)
    inp = {k: rms(var(v) / og ** 2) for k, v in dict(aliasing=al, noise=nz, crosstalk=x).items()}
    cross = 2 * (c(P['crosstalk']) * c(P['turbulence'] + P['aliasing'] + P['noise'])).mean(0).sum()
    t = d['terms']
    lines = [f'{TAG}: {fs:.0f} Hz, {D} frames, {(T - k0) / fs:.1f} s; replay closure error {err:.2f} nm of {tot:.1f}',
             f'  in-band residual: E2E {tot:.1f} nm, budget {rms(t):.1f} nm; SR(H) {g("sr")[k0:].mean():.3f}',
             f'  turbulence (lag) {rms(V["turbulence"]):.1f} | budget {rms(t[0]):.1f}',
             f'  aliasing         {rms(V["aliasing"]):.1f} | budget {rms(t[1]):.1f}   (input {inp["aliasing"]:.1f}, budget {rms(d["alias_cal"] / d["og_perfect"][:N] ** 2):.1f}; '
             f'slope null, removed: {rms(al[k0:].mean(0) ** 2 / og ** 2):.1f})',
             f'  noise            {rms(V["noise"]):.1f} | budget {rms(t[2]):.1f}   (input {inp["noise"]:.1f}, budget {rms(d["noise_cal"] / d["og"][:N] ** 2):.1f})',
             f'  crosstalk        {rms(V["crosstalk"]):.1f} | not in the budget   (input {inp["crosstalk"]:.1f}; mean, removed: {rms(x[k0:].mean(0) ** 2 / og ** 2):.1f}; 2<crosstalk x others> {cross:+.0f} nm^2)',
             f'  budget + crosstalk in quadrature {np.hypot(rms(t), rms(V["crosstalk"])):.1f} nm; OG E2E / budget: median {np.median(og / d["og"][:N]):.3f} '
             f'(5-95 % {np.percentile(og / d["og"][:N], 5):.3f}-{np.percentile(og / d["og"][:N], 95):.3f})']
    print('\n'.join(lines), flush=True)
    open(f'{DIR}/summary.txt', 'w').write('\n'.join(lines) + '\n')
    np.savez(f'{DIR}/analysis.npz', og=og, og_lo=og - sd, og_hi=og + sd, og_budget=d['og'][:N], rv=rv, terms=t, closure=err, fs=fs, cross=cross, total=tot,
             x_in=var(x) / og ** 2, **{f'v_{k}': v for k, v in V.items()})


def poke(n_pair=90, n_rand=30, n_modes=40):
    """OG as in the calibration (R_jj of the interaction matrix around the residual phase), on phase frames of the loop itself:
    derivative of the noiseless measurement of mode j for a poke of mode j alone, frame by frame (saeb_core pyramid model).
    paired: phase of the loop; random: in-band residual of one frame + uncontrolled turbulence of another."""
    import torch
    E, L = budget_setup()
    import _backend as bk, ao_spectra as A
    from pyramid import Pyramid
    d = np.load(f'{DIR}/budget.npz'); N, fs = int(d['N']), float(d['fs'])
    p = json.load(open(f'{DIR}/run.json'))['path']
    modes, mask = L.load_basis(SIDE)
    M = bk.t(A.remove_piston(modes)[:N], bk.F64); idx = bk.t(np.flatnonzero(mask))
    q = L.pyramid(SIDE, n, rm)
    py = Pyramid.from_specula(q['yml'], overrides=q['overrides'], pupil=mask, pupdata=q['pupdata'], binning=q['binning'])
    k = 2 * np.pi / py.lam_nm
    R = bk.t(fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_{n}x{n}_{N}modes.fits', 1).astype(float), bk.F64)
    ef = fits.getdata(f'{p}/ef.fits')
    ef = ef[:, 1] if ef.ndim == 4 else ef
    step = np.arange(len(ef)) * EF_STEP
    ok = np.flatnonzero(step >= START * fs); ok = ok[np.unique(np.linspace(0, len(ok) - 1, n_pair).round().astype(int))]
    ph = bk.t(ef[ok].reshape(len(ok), -1)[:, np.flatnonzero(mask)].astype(float), bk.F64); ph = ph - ph.mean(1, keepdim=True)
    r = fits.getdata(f'{p}/r.fits').astype(float)[step[ok], :N]; m0 = fits.getdata(f'{p}/m0.fits').astype(float)[step[ok], :N]
    img = lambda v: torch.zeros((v.shape[0], py.n * py.n), dtype=bk.F64, device=bk.DEV).index_copy_(1, idx, v).reshape(-1, py.n, py.n)
    a = ph @ M.T / M.shape[1]
    mod = torch.stack([(py.signal(img(v[None] * k)[0]) + py.s_ref) @ R.T for v in ph[:5]])
    rel = lambda u, v: float(np.sqrt(((u - v) ** 2).sum() / (v ** 2).sum()))
    print(f'{TAG}: {len(ok)} frames; relative difference model - SPECULA: residual modes {rel(bk.n(a), r):.1e}, noiseless measurement {rel(bk.n(mod), m0[:5]):.1e}', flush=True)
    J = np.unique(np.geomspace(1, N, n_modes).round().astype(int)) - 1
    Mi, Rj = img(M[J] * k), R[J]

    def gains(v):
        E1 = py.E * torch.exp(1j * img(v[None] * k)[0])
        A0 = py._F(py._embed(E1)); b = py._bin((A0.abs() ** 2).mean(0)); f = b.sum() / py.cnt; s0 = py._comb(b) / f
        o = []
        for i in range(0, len(J), 6):
            db = py._bin(2 * (A0.conj()[None] * py._F(py._embed(1j * E1[None] * Mi[i:i + 6, None]))).real.mean(1))
            o.append(((py._comb(db) / f - s0 * db.sum(-1, keepdim=True) / b.sum()) * Rj[i:i + 6]).sum(1))
        return bk.n(torch.cat(o))
    pair = np.array([gains(v) for v in ph])
    inb = a @ M; out = ph - inb; w = np.linspace(0, len(ok) - 1, n_rand).round().astype(int); h = len(ok) // 2
    rand = np.array([gains(inb[i] + out[(i + h) % len(ok)]) for i in w])
    unc = float((out ** 2).mean().sqrt())
    print(f'  uncontrolled turbulence {unc:.1f} nm rms, von Karman (fitting) {np.sqrt(E.fitting(s)):.1f}', flush=True)
    rv = np.load(f'{DIR}/analysis.npz')['rv'][:N]; sim = np.sqrt(rv.sum())
    bud = E.og_of(rm, s, E.LL.mode_weighted(rv))[0]
    reg = np.load(f'{DIR}/analysis.npz')['og']
    np.savez(f'{DIR}/og_poke.npz', J=J, pair=pair, rand=rand, r=np.sqrt((r ** 2).sum(1)), sim=sim, unc=unc, budget_sim=bud, budget=d['og'][:N], reg=reg)
    x = np.arange(1, N + 1); full = lambda v: np.interp(np.log(x), np.log(J + 1), v).mean()
    print(f'  mean OG over modes: poke, loop phase {full(pair.mean(0)):.3f} (frames {min(full(v) for v in pair):.3f}-{max(full(v) for v in pair):.3f}) | poke, random pairing {full(rand.mean(0)):.3f} '
          f'(same frames paired {full(pair[w].mean(0)):.3f}) | regression {reg.mean():.3f} | budget at the simulated residual {bud.mean():.3f}, at its own {d["og"][:N].mean():.3f}', flush=True)


def budgetct(ns=4):
    """Crosstalk predicted by the budget alone (nothing from the closed loop). Modes i of the budget residual leak into the measurement
    of mode j: input spectrum sum_(i != j) G_ji^2 PSD_i(f) / OG_j^2, then through the budget loop of mode j like a measurement error.
    G^2: (a) calibrated mean matrix R IM_PC of the level closest to the residual, (b) mean square of the matrices of ns single
    screens (budget residual shape + uncontrolled turbulence; Jacobian at half the in-band residual)."""
    import torch
    E, L = budget_setup()
    import _backend as bk, ao_spectra as A, ao_control as C, lbt_common as S, levels as LV
    from pyramid import Pyramid
    d = np.load(f'{DIR}/budget.npz'); N, fs, og = int(d['N']), float(d['fs']), d['og']
    J = d['terms'].sum(0)
    modes, mask = L.load_basis(SIDE)
    M = bk.t(A.remove_piston(modes)[:N], bk.F64); idx = bk.t(np.flatnonzero(mask))
    q = L.pyramid(SIDE, n, rm)
    py = Pyramid.from_specula(q['yml'], overrides=q['overrides'], pupil=mask, pupdata=q['pupdata'], binning=q['binning'])
    k = 2 * np.pi / py.lam_nm
    R = bk.t(fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_{n}x{n}_{N}modes.fits', 1).astype(float), bk.F64)
    img = lambda v: torch.zeros((v.shape[0], py.n * py.n), dtype=bk.F64, device=bk.DEV).index_copy_(1, idx, v).reshape(-1, py.n, py.n)
    gen = torch.Generator(bk.DEV).manual_seed(8); sJ = bk.t(np.sqrt(J), bk.F64); G2 = 0; done = 0
    for pair in S.screens(A.atmosphere(L.YML[SIDE], s), mask, (ns + 1) // 2, seed=55):
        for ph in pair.double():
            if done == ns:
                break
            v = ph - (ph @ M.T / M.shape[1]) @ M + 0.5 * (torch.randn(N, generator=gen, device=bk.DEV, dtype=bk.F64) * sJ) @ M
            E1 = py.E * torch.exp(1j * img(v[None] * k)[0]); A0 = py._F(py._embed(E1)); b = py._bin((A0.abs() ** 2).mean(0)); fl = b.sum() / py.cnt; s0 = py._comb(b) / fl; o = []
            for i in range(0, N, 6):
                db = py._bin(2 * (A0.conj()[None] * py._F(py._embed(1j * E1[None] * img(M[i:i + 6] * k)[:, None]))).real.mean(1))
                o.append((py._comb(db) / fl - s0 * db.sum(-1, keepdim=True) / b.sum()) @ R.T)
            G2 = G2 + torch.cat(o).T ** 2 / ns; done += 1
    r2 = E.og_table(rm, s)[0]; lv = E.GRID_LEVELS[n][int(np.argmin(np.abs(np.sqrt(r2) - np.sqrt(E.LL.mode_weighted(J)))))]
    Gm = R @ bk.t(fits.getdata(E.pcim_file(rm, s, lv)).astype(float)[:, :N], bk.F64)
    # per-mode residual spectra of the budget loop: turbulence |S|^2, aliasing and noise |1 - S|^2 (frame grid)
    nz = E.noise0(rm, s, flux, fs, 'em600'); num, den = d['num'] * og[:N, None], d['den']; P, F2 = [], []
    for i in range(0, N, 50):
        m = np.arange(i, min(i + 50, N))
        full = E.loop(rm, s, fs, nz / og ** 2, m)
        turb = C.Loop(E.spectra(rm), fs, E.delay(fs), alias_scale=0.0, r0=A.r0_from_seeing(s), modes=m)
        c = full._poly(bk.t(num[m], bk.F64, bk.DEV64)) / full._poly(bk.t(den[m], bk.F64, bk.DEV64)); sen = 1 / (1 + c * full.Pd)
        P.append(sen.abs() ** 2 * turb.Sp + (1 - sen).abs() ** 2 * (full.Sp - turb.Sp)); F2.append((c * sen).abs() ** 2 * full.wts); w = full.wts
    P, F2 = torch.cat(P).to(bk.DEV), torch.cat(F2).to(bk.DEV); w = w.to(bk.DEV)
    out = {}
    for key, g2 in (('mean', Gm ** 2), ('screens', G2)):
        g2 = (g2 - torch.diag(torch.diagonal(g2))) / bk.t(og[:N], bk.F64)[:, None] ** 2
        X = g2 @ P
        out[f'in_{key}'], out[f'loop_{key}'] = bk.n((X * w).sum(1)), bk.n((X * F2).sum(1))
    np.savez(f'{DIR}/budget_ct.npz', level=lv, **out)
    e = lambda v: float(np.sqrt(np.sum(v)))
    a = np.load(f'{DIR}/analysis.npz') if os.path.exists(f'{DIR}/analysis.npz') else None
    print(f'BUDGETCT {TAG}: residual from the spectra {e(bk.n((P * w).sum(1))):.1f} (budget {e(J):.1f}) nm | crosstalk input -> in the loop: mean matrix (level {lv}) '
          f'{e(out["in_mean"]):.1f} -> {e(out["loop_mean"]):.1f}, {ns} single screens {e(out["in_screens"]):.1f} -> {e(out["loop_screens"]):.1f}'
          + (f', SPECULA {e(a["x_in"]):.1f} -> {e(a["v_crosstalk"]):.1f}' if a else ''), flush=True)


def pokefig():
    import glob
    import lbt_setup, lbt_common as S
    F = {}
    for p in glob.glob(f'{OUT}/{SIDE}/e2e_crosstalk/*rmod[0-9]{VAR}/og_poke.npz'):
        q = p.split('e2e_ct_')[1].split('_'); F[(int(q[0].split('x')[0]), float(q[1][1:]))] = np.load(p)
    rows, sees = sorted({k[0] for k in F}, reverse=True), sorted({k[1] for k in F})
    k = S.PPI / 300
    f, ax = S.plt.subplots(len(rows), len(sees), figsize=((60 * len(sees) + 45) / 25.4 * k, (55 * len(rows) + 8) / 25.4 * k), squeeze=False, sharey=True, sharex='row')
    for i, n_ in enumerate(rows):
        for c, s_ in enumerate(sees):
            a = ax[i, c]
            if (n_, s_) not in F:
                a.set_axis_off(); continue
            d = F[(n_, s_)]; J = d['J']; P = d['pair']
            a.fill_between(J + 1, P.min(0), P.max(0), color=S.MB, alpha=0.2, lw=0, label='simulation, min to max of the frames')
            a.semilogx(J + 1, P.mean(0), color=S.MB, lw=1.8, label='simulation, average (poke)')
            a.semilogx(J + 1, d['budget_sim'][J], '--', color=S.MO, lw=1.8, label='budget at the simulation residual')
            a.set(title=f'{n_}x{n_}, {s_:g}", residual {float(d["sim"]):.0f} nm', xlim=(0.9, len(d['budget_sim']) * 1.1)); a.title.set_fontsize(9)
        ax[i, 0].set_ylabel('optical gain')
    for a in ax[-1]:
        a.set_xlabel('mode')
    f.legend(*next(a for a in ax.ravel() if a.lines).get_legend_handles_labels(), loc='outside right center', ncol=1, fontsize=8)
    p = f'{OUT}/{SIDE}/e2e_crosstalk/e2e_og_poke{VAR}.png'; f.savefig(p); print(p)


def figure():
    import glob
    import eb_lbt as E, lbt_common as S
    E.ROOTS = OUT
    F = sorted(glob.glob(f'{OUT}/{SIDE}/e2e_crosstalk/*rmod[0-9]{VAR}/analysis.npz'), key=lambda f: (-int(f.split('e2e_ct_')[1].split('x')[0]), f))
    plt = S.plt
    col = dict(turbulence=('lag', S.MB), aliasing=('aliasing', S.MG), noise=('noise', S.MY), crosstalk=('crosstalk', S.MO))
    rows = sorted({int(p.split('e2e_ct_')[1].split('x')[0]) for p in F}, reverse=True)
    sees = sorted({float(p.split('_s')[-1].split('_')[0]) for p in F})
    k = S.PPI / 300                                                # lbt_common: figure sizes scaled to the screen resolution
    new = lambda sharey: plt.subplots(len(rows), len(sees), figsize=((60 * len(sees) + 45) / 25.4 * k, (55 * len(rows) + 8) / 25.4 * k),
                                      squeeze=False, sharey=sharey, sharex='row')
    (f, ax), (f2, ax2) = new(True), new(True)
    done = set()
    for p in F:
        q = p.split('e2e_ct_')[1].split('_'); i, c = rows.index(int(q[0].split('x')[0])), sees.index(float(q[1][1:]))
        a, d = ax[i, c], np.load(p); done.add((i, c)); N = len(d['rv']); j = np.arange(1, N + 1)
        # mean variance in logarithmic mode bins (single modes up to 10): readable curves, the variance is kept
        e = np.unique(np.round(np.r_[np.arange(1, 11), np.geomspace(11, N + 1, 22)]).astype(int))
        xb = np.array([np.sqrt(l * (h - 1)) for l, h in zip(e[:-1], e[1:])])
        bn = lambda v: np.sqrt([v[l - 1:h - 1].mean() for l, h in zip(e[:-1], e[1:])])
        a.loglog(xb, bn(d['rv']), color='k', lw=1.8, label='total, SPECULA')
        a.loglog(xb, bn(d['terms'].sum(0)), '--', color=S.GREY, lw=1.6, label='total, budget (no crosstalk)')
        term = dict(turbulence=0, aliasing=1, noise=2)              # rows of the budget terms
        for key, (l, cc) in col.items():
            a.loglog(xb, bn(d[f'v_{key}']), color=cc, lw=1.4, label=f'{l}, SPECULA')
            if key in term:
                a.loglog(xb, bn(d['terms'][term[key]]), '--', color=cc, lw=1.2, label=f'{l}, budget')
        g = os.path.dirname(p) + '/budget_ct.npz'
        if os.path.exists(g):
            for key, ls, l in (('screens', '--', 'crosstalk, budget (single-screen matrices)'), ('mean', ':', 'crosstalk, budget (mean matrix R·IM$_{PC}$)')):
                a.loglog(xb, bn(np.load(g)[f'loop_{key}']), ls, color=S.MO, lw=1.2, label=l)
        a.set(title=f'{q[0]}, {q[1][1:]}": crosstalk {np.sqrt(d["v_crosstalk"].sum()):.0f} of {float(d["total"]):.0f} nm', xlim=(0.9, N * 1.1))
        a.title.set_fontsize(9)
        # optical gains: simulation, budget (interpolated), calibrated levels around the residual of the loop
        o = ax2[i, c]; av = lambda v: np.array([v[l - 1:h - 1].mean() for l, h in zip(e[:-1], e[1:])])
        E.configure(side=SIDE, nsub=int(q[0].split('x')[0]), nmodes=N, check=False)
        r2, og = E.og_table(float(q[3].split('/')[0][4:]), float(q[1][1:])); w = int(np.clip(np.searchsorted(r2, E.LL.mode_weighted(d['rv'])), 1, len(r2) - 1))
        o.semilogx(xb, av(og[0]), ':', color=S.GREY, lw=1.4, label='calibrated, perfect correction')
        for lv, ls in ((w - 1, '-'), (w, '-.')):
            if lv:
                o.semilogx(xb, av(og[lv]), ls, color=S.GREY, lw=1, label='calibrated level, ' + ('below' if lv == w - 1 else 'above') + ' the loop residual (mode-weighted)')
                o.annotate(f'{np.sqrt(r2[lv]):.0f} nm', (1, av(og[lv])[0]), xytext=(2, 3 if lv == w - 1 else -9), textcoords='offset points', ha='left', fontsize=7, color=S.GREY)
        o.fill_between(xb, *(av(d[z]) for z in ('og_lo', 'og_hi')), color=S.MB, alpha=0.25, lw=0)
        o.semilogx(xb, av(d['og']), color=S.MB, lw=1.8, label='simulation')
        o.semilogx(xb, av(d['og_budget']), '--', color=S.MO, lw=1.8, label='budget (interpolated)')
        o.set(title=f'{q[0]}, {q[1][1:]}": simulation / budget {np.median(d["og"] / d["og_budget"]):.2f}', xlim=(0.9, N * 1.1))
        o.title.set_fontsize(9)
    for g, x, lab, name in ((f, ax, 'residual per mode [nm rms]', 'e2e_crosstalk'), (f2, ax2, 'optical gain', 'e2e_og')):
        for i in range(len(rows)):
            for c in range(len(sees)):
                if (i, c) not in done:
                    x[i, c].set_axis_off()
            x[i, 0].set_ylabel(lab)
        for a in x[-1]:
            a.set_xlabel('mode')
        a = x[min(done)]
        g.legend(*a.get_legend_handles_labels(), loc='outside right center', ncol=1, fontsize=8)
        p = f'{OUT}/{SIDE}/e2e_crosstalk/{name}{VAR}.png'; g.savefig(p); print(p)


if __name__ == '__main__':
    for c in (('design', 'check', 'run', 'analyse', 'poke', 'budgetct') if CMD == 'all' else (CMD,)):
        globals()[c]()
