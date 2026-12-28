"""
SPECULA closed loops of the cases of sensitivity_ekarus.py / model_errors_ekarus.py that matter most for the IIR2 (leaky as reference):
40x40, 350 modes, rMod 3, 1.5", 1400 Hz, the same coefficients as the budget (frozen = designed at the nominal condition of that flux).

usage (config/ekarus/controllers, specula env, simulated DM basis):
  AO_DEVICE=cuda:N python e2e_sensitivity.py design          # coefficients and residual predicted by the budget, one npz per loop
  CUDA_VISIBLE_DEVICES=N python e2e_sensitivity.py run [I/N]  # loops not done yet (I/N: share of parallel jobs)
  python e2e_sensitivity.py plot                              # e2e.png, e2e.csv
Loop: LoopLevels.loop of saeb_core (7 s, the first 1.5 s left out, same seeds in every case: differences are paired). The controller divides
by a fixed OG vector: the one of the budget for the TRUE condition ('tracked'), divided by g in the OG cases (true OG / estimate = g), or the
nominal one ('untracked').
In band: time variance of the 350 modes. Total: spatial rms of the residual phase (piston removed) on the 69 saved frames, fitting included.
Not possible here: roll-off of the turbulence (fixed by the frozen flow).
"""
import csv
import os
import sys
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from astropy.io import fits
import sensitivity_ekarus as Q
import model_errors_ekarus as M
from sensitivity_ekarus import E, LL
import ekarus_setup as EK

OUT = f'{Q.OUT}/e2e'
SEE = Q.NOM_S
# name: (flux of the design, true flux, wind x, Cn2 of the fast layers x, OG: g or None = untracked, label)
CASES = {'nominal': (100., 100., 1., 1., 1., 'Nominal'), 'wind1.5': (100., 100., 1.5, 1., 1., 'Wind ×1.5'), 'wind2': (100., 100., 2., 1., 1., 'Wind ×2'),
         'wind2_ogfix': (100., 100., 2., 1., None, 'Wind ×2, OG not tracked'), 'nofast': (100., 100., 1., 0., 1., 'No fast layers'),
         'og1.19': (100., 100., 1., 1., 1.19, 'OG underestimated ×1.19'), 'og1.41': (100., 100., 1., 1., 1.41, 'OG underestimated ×1.41'),
         'og2': (100., 100., 1., 1., 2., 'OG underestimated ×2'), 'wind0.5_og1.19': (100., 100., .5, 1., 1.19, 'Wind ×0.5 and OG underest. ×1.19'),
         'flux0.1': (100., 10., 1., 1., 1., 'Flux ×0.1'),
         'nominal_10': (10., 10., 1., 1., 1., 'Nominal, 10 e$^-$'), 'wind2_10': (10., 10., 2., 1., 1., 'Wind ×2, 10 e$^-$')}
# loop with the controller re-optimised for the true condition ('name|re': run here)
BEST = {'nominal': 'nominal', 'wind1.5': 'wind1.5|re', 'wind2': 'wind2|re', 'wind2_ogfix': 'wind2|re', 'nofast': 'nofast|re', 'og1.19': 'nominal',
        'og1.41': 'nominal', 'og2': 'nominal', 'wind0.5_og1.19': 'wind0.5_og1.19|re', 'flux0.1': 'nominal_10', 'nominal_10': 'nominal_10', 'wind2_10': 'wind2_10|re'}
RUNS = [(c, k) for c in (*CASES, *(b for b in dict.fromkeys(BEST.values()) if b.endswith('|re'))) for k in Q.KINDS]
tag = lambda c, k: f'{c.replace("|", "_")}_{k}'


def atmosphere(wind, jet):
    """(Cn2, wind speeds) of the true condition; jet: the nominal effective wind speed is kept, as in model_errors_ekarus.layers"""
    c, v, _ = M.nominal_atm()
    v0 = np.sum(c * v ** (5 / 3))
    c = np.where(v > 15, c * jet, c) / np.where(v > 15, c * jet, c).sum()
    return c, v * wind * (v0 / np.sum(c * v ** (5 / 3))) ** 0.6


def fixed_og(cell, ct, x, og_c):
    """per-mode variances with the controller dividing by og_c while the true OG follows the residual (smallest solution, from below)"""
    def J(w2):
        og = Q.og_at(cell.rm, SEE, w2)
        return cell.loop(SEE, x, og).cost(ct, gain=(og / og_c)[:, None])

    def W(w2):
        v = LL.mode_weighted(J(w2))
        return v if np.isfinite(v) else np.inf

    w0, lo = Q.frozen(cell, ct, SEE, x, full=True)[1], None
    for hi in np.geomspace(0.3, 3e3, 100) * w0:
        if W(hi) < hi:
            break
        lo = hi
    else:
        return np.full(E.NMODES, np.inf)
    for _ in range(25):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if W(mid) < mid else (mid, hi)
    return J(hi)


def design():
    lib, cells = M.Library(), {}
    for c, k in RUNS:
        f, name = f'{OUT}/{tag(c, k)}.npz', c.split('|')[0]
        if os.path.exists(f):
            continue
        x0, x, wind, jet, g, _ = CASES[name]
        rm, fs = Q.nominal(x0)
        assert (rm, fs) == Q.nominal(x), 'frame rate of the true condition'
        if (wind, jet) not in cells:
            cells[wind, jet] = Q.Cell(rm, fs, wind) if jet == 1 else M.Cell(rm, fs, M.spectra(lib, 'jet', jet))
        cell = cells[wind, jet]
        if c.endswith('|re'):
            og = Q.og_at(rm, SEE, LL.mode_weighted(Q.reopt(cell, SEE, x, k)))
            r = [cell.loop(SEE, x, og, modes=np.arange(i, min(i + 50, E.NMODES))).optimize(k) for i in range(0, E.NMODES, 50)]
            ct = Q.C.Controller(k, np.concatenate([q.b for q in r]), np.concatenate([q.a for q in r]), np.arange(E.NMODES))
            g = 1.0
        else:
            ct = Q.controller(x0, k)[0]
        if g is None:
            og_c = Q.og_at(rm, SEE, Q.frozen(Q.Cell(rm, fs), ct, SEE, x0, full=True)[1])
        else:
            og_c = Q.og_at(rm, SEE, Q.frozen(cell, ct, SEE, x, full=True)[1]) / g
        J = fixed_og(cell, ct, x, og_c)
        W = Q.wiener(cell, SEE, x, full=True)[0]
        cn2, v = atmosphere(wind, jet)
        np.savez(f, b=ct.b / og_c[:, None], a=ct.a, J=J, W=W, fs=fs, rmod=rm, flux=x, cn2=cn2, v=v)
        print(f'{c} {k}: budget {np.sqrt(J.sum()):.1f} nm, Wiener {np.sqrt(W.sum()):.1f} nm', flush=True)


class Loops(LL.LoopLevels):
    """layers with a margin around the pupil: without it false phases on the pupil edge (fine_atmo.py)"""
    def run(self, name, p, store, downsample=None):
        p['atmo']['margin'] = 4
        return super().run(name, p, store, downsample)


def run(i=0, n=1):
    import yaml
    for c, k in RUNS[i::n]:
        out, d = f'{OUT}/e2esens_{tag(c, k)}.fits', np.load(f'{OUT}/{tag(c, k)}.npz')
        if os.path.exists(out):
            continue
        p = yaml.safe_load(open(EK.YML))
        p['atmo']['Cn2'], p['wind_speed']['constant'] = [float(z) for z in d['cn2']], [float(z) for z in d['v']]
        yml = f'{OUT}/{tag(c, k)}.yml'
        yaml.safe_dump(p, open(yml, 'w'), sort_keys=False)

        def sampling(q, m):
            q['pyr'].update(pup_diam=float(m), pup_dist=60.0)

        L = Loops(E, yml, EK.ROOT, sampling, None)
        want = float(d['J'].sum())
        try:
            L.loop(out, float(d['rmod']), E.N, SEE, E.NMODES, float(d['flux']), float(d['fs']), d['b'], d['a'], want if np.isfinite(want) else 1e12)
        except AssertionError as err:                                       # not finite: loop lost
            print(f'DIVERGED {c} {k}: {err}', flush=True)


def result(c, k):
    """(in-band, total) [nm rms] simulated, (in-band, Wiener) of the budget"""
    d, f = np.load(f'{OUT}/{tag(c, k)}.npz'), f'{OUT}/e2esens_{tag(c, k)}.fits'
    bud = np.sqrt(d['J'].sum()), np.sqrt(d['W'].sum())
    if not os.path.exists(f):
        return (np.nan, np.nan), bud
    ef = fits.getdata(f)
    m = ef[0, 0] > 0.5
    ph = ef[:, 1][:, m].astype(float)
    return (np.sqrt(fits.getdata(f, 'RV').sum()), np.sqrt((ph - ph.mean(1, keepdims=True)).var(1).mean())), bud


def plot():
    import saeb_figures as S
    R, fit = {(c, k): result(c, k) for c, k in RUNS}, E.fitting(SEE)
    with open(f'{OUT}/e2e.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow('case controller e2e_inband_nm budget_inband_nm wiener_nm e2e_total_nm budget_total_nm e2e_reopt_inband_nm e2e_loss_inband_pct '
                   'budget_loss_inband_pct e2e_loss_total_pct budget_loss_total_pct'.split())
        L = {}
        for c in CASES:
            for k in Q.KINDS:
                (e, t), (b, W) = R[c, k]
                (e0, t0), (b0, _) = R[BEST[c], k]
                tb, tb0 = np.hypot(b, np.sqrt(fit)), np.hypot(b0, np.sqrt(fit))
                L[c, k] = [100 * (z - 1) for z in (e / e0, b / b0, t / t0, tb / tb0)]
                w.writerow([c, k, *(f'{z:.1f}' for z in (e, b, W, t, tb, e0, *L[c, k]))])
    fig, ax = S.fig_mm(190, 110, 1, 2, sharey=True)
    y = np.arange(len(CASES))
    for a, i, title in zip(ax, (0, 1), ('In band (350 modes)', 'Total (with fitting)')):
        for k, dy in zip(Q.KINDS, (-0.18, 0.18)):
            sim = np.array([R[c, k][0][i] for c in CASES])
            bud = np.array([np.hypot(R[c, k][1][0], i * np.sqrt(fit)) for c in CASES])
            a.barh(y + dy, sim, 0.32, color=S.CTRL[k], alpha=0.75, label=f'{S.NAME[k]}, frozen: SPECULA')
            a.plot(bud, y + dy, 'D', ms=3.5, mfc='white', color='k', label='budget' if k == 'iir2' else None)
            a.plot([R[BEST[c], k][0][i] for c in CASES], y + dy, '|', ms=9, mew=1.8, color='k', label='re-optimised: SPECULA' if k == 'iir2' else None)
        a.set(title=title, xlabel='Residual [nm rms]')
    ax[0].set_yticks(y, [v[-1] for v in CASES.values()], fontsize=7)
    ax[0].invert_yaxis()
    fig.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncol=4)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/e2e.{e}')
    print(open(f'{OUT}/e2e.csv').read())


if __name__ == '__main__':
    assert EK.DM == 'sim', 'the sensitivity study uses the simulated DM basis'
    Q.init()
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'run':
        run(*(int(z) for z in (sys.argv[2] if len(sys.argv) > 2 else '0/1').split('/')))
    else:
        dict(design=design, plot=plot)[sys.argv[1]]()
