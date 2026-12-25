"""Full optimisation of the pure integrator with the LBT budget, for every row of the paper tables.
usage: python check_paper_optim.py --side sx [--tau 1.05] [--procs 24] [--ownflux]
-> results/lbt/eb_lbt_paper/<side>/optim_tau*.json. --ownflux: flux of each magnitude from the photometry of eb_lbt.PHOT
(zero point, throughput, band) instead of the flux column of the paper; suffix _ownflux"""
import os, sys, json, itertools
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['AO_DEVICE'] = 'cpu'
import numpy as np
import multiprocessing as mp
import check_paper_cmp as Q
from check_paper_cmp import P, budget, look, tab
from paper_tables import T2, T3, T4

arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
TAU, NP = arg('--tau', 1.05), arg('--procs', 24)
OWN = '--ownflux' in sys.argv
if OWN:                                            # same magnitudes, our photometry (photons per frame at the row's rate)
    m0 = P.E.flux_m0(**P.E.PHOT) * P.E.S.SUB * 1000
    for T in (T2, T3, T4):
        for r in T:
            r['flux'] = m0 * 10 ** (-0.4 * r['mag']) / r['fs']
NMS = {40: (200, 250, 300, 350, 400, 450, 500, 550, 600), 20: (100, 150, 200, 250), 13: (54, 75, 100), 10: (30, 54)}


def fit_vib(tau):
    """one tip-tilt peak (frequency, variance per axis) from the time errors of T3 minus those of T2 (same turbulence);
    our turbulence term is rescaled by the median paper / ours ratio of T2, so that only the vibration is fitted"""
    f = lambda r, **k: budget(tau, int(r['nsub']), 3.0, int(r['fs']), .8, r['flux'], r['modes'], r['g'], r['gtt'], **k)
    q = np.nanmedian([r['time'] ** 2 / b['time'] for r in T2 for b in [f(r)] if b])
    best = None
    for i, f0 in enumerate(P.VIB):
        v = np.array([(r['time'] ** 2 - q * b['time']) / look(np.broadcast_to(tab(tau)[f"V_{int(r['fs'])}"][i], (2, len(Q.LG))),
                      r['gtt'] * b['og'][:2]).sum() for r in T3 for b in [f(r)] if b])
        s = np.std(np.log(np.maximum(v, 1)))
        print(f'vibration {f0} Hz: rms per axis per row', np.sqrt(np.maximum(v, 0)).round(0), f'scatter {s / 2:.2f}', flush=True)
        if best is None or s < best[0]:
            best = (s, i, float(np.median(v)))
    print(f'-> {P.VIB[best[1]]} Hz, {np.sqrt(best[2]):.0f} nm rms per axis (turbulence ratio^2 {q:.2f})', flush=True)
    return best[1], best[2]


def work(a):
    t, i, r, n, vib = a
    best = None
    for rm in ((3.0,) if vib else P.RM):
        for fs, nm, g in itertools.product(P.FS, NMS[n], np.arange(0.1, 2.01, 0.1)):
            for k in ((1, 1.5, 2, 2.5, 3) if vib else (1,)):
                if g * k > 2.5:
                    continue
                b = budget(TAU, n, rm, fs, r['see'], r['flux'] * r['fs'] / fs, nm, g, g * k, vib)
                if b and (best is None or b['tot'] < best['tot']):
                    best = dict({x: float(b[x]) for x in ('fit', 'time', 'noise', 'alias', 'tot')}, nsub=n, fs=fs, modes=nm,
                                g=round(float(g), 2), gtt=round(float(g * k), 2), rmod=rm, og=[float(b['og'].min()), float(b['og'].max())], above=bool(b['above']))
    return t, i, n, best


if __name__ == '__main__':
    if OWN:
        print(f'own photometry {P.E.PHOT}: m0 = {m0:.3e} ph/s', flush=True)
        vib = json.load(open(f'{P.OUTP}/{Q.SIDE}/optim_tau{TAU:.2f}.json'))['vib']      # same vibration as the paper-flux run
        vib = (P.VIB.index(vib[0]), vib[1])
    else:
        vib = fit_vib(TAU)
    for n in P.SETS:
        for rm in P.RM:
            Q.inputs(n, rm)
    jobs = [(t, i, r, n, vib if t == 'T3' else None) for t, T in (('T3', T3), ('T2', T2), ('T4', T4)) for i, r in enumerate(T) for n in P.SETS]
    jobs.sort(key=lambda j: (-j[3], j[0] != 'T3'))
    with mp.get_context('fork').Pool(NP) as p:
        res = p.map(work, jobs, chunksize=1)
    out = {}
    for t, i, n, b in res:
        k = f'{t}|{i}'
        if b and (k not in out or b['tot'] < out[k]['tot']):
            out[k] = b
    json.dump(dict(tau=TAU, vib=[P.VIB[vib[0]], vib[1]], best=out), open(f'{P.OUTP}/{Q.SIDE}/optim_tau{TAU:.2f}{"_ownflux" if OWN else ""}.json', 'w'), indent=1)
    for t, T in (('T2', T2), ('T3', T3), ('T4', T4)):
        print(t, 'ours/paper')
        for i, r in enumerate(T):
            b = out[f'{t}|{i}']
            print(r['see'], r['mag'], ' '.join(f"{k} {np.sqrt(b[k]):.0f}/{r[k]:.0f}" for k in ('fit', 'time', 'noise', 'alias', 'tot')),
                  f"SR {Q.sr(b['tot']):.1f}/{r['sr']}", ' '.join(f"{k} {b[k]:g}/{r[k]:g}" for k in ('nsub', 'fs', 'modes', 'g', 'gtt')),
                  f"rMod {b['rmod']:.0f} OG {b['og'][0]:.2f}-{b['og'][1]:.2f}", 'OG above' if b['above'] else '')
