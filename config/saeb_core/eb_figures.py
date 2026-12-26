"""
Error-term and best-setting figures of the budgets (ekarus/eb_ekarus.py, lbt_eb/eb_lbt.py), for one sampling or with the
best sampling (binning and number of modes) at every flux, seeing and controller.
tb: {seeing: {controller: [rows sorted by flux]}}, the first output of `table`. S: style module (saeb_figures / lbt_common).
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

STYLE = dict(wiener=dict(ls='--', marker='o'), leaky=dict(ls='-', marker='^'), iir2=dict(ls='-', marker='s'))
FLUX = 'Incident flux [phot/ms/subap$_{40×40}$]'


def log_axes(a):
    a.set_xscale('log')
    a.set_yscale('log')
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f'{v:g}' if f'{v:.0e}'[0] in '25' else ''))


def short(name):
    """40x40_600modes -> 40x40/600."""
    return name.replace('_', '/').replace('modes', '')


def best_binning(tabs):
    """{configuration: tb} -> one tb with, per seeing, controller and flux, the row of the configuration with the smallest
    total (key 'config'). Only the fluxes that every configuration has, so that the choice is always among all of them."""
    out = {}
    for s in sorted(set.intersection(*(set(t) for t in tabs.values())), key=float):
        for kind in set.intersection(*(set(t[s]) for t in tabs.values())):
            by = [{f'{q["flux"]:.4g}': dict(q, config=n) for q in t[s][kind]} for n, t in tabs.items()]
            common = [x for x in by[0] if all(x in b for b in by)]
            if len(common) < max(map(len, by)):
                print(f'WARNING {s}" {kind}: {max(map(len, by)) - len(common)} fluxes missing in some configurations', flush=True)
            out.setdefault(s, {})[kind] = sorted((min((b[x] for b in by), key=lambda q: q['total']) for x in common),
                                                 key=lambda q: q['flux'])
    return out


def write(tb, path, kinds):
    """json + csv (path without extension) of a best_binning table."""
    json.dump(tb, open(path + '.json', 'w'), indent=1)
    cols = ('config', 'flux', 'rmod', 'fs', 'camera', 'delay_frames', 'fitting', 'lag', 'aliasing', 'noise', 'total', 'og_extrap')
    with open(path + '.csv', 'w') as fh:
        fh.write('seeing,controller,best_config,flux_phot_ms_subap40,best_rmod,best_fs_hz,camera,delay_frames,fitting_nm,lag_nm,'
                 'aliasing_nm,noise_nm,total_nm,og_extrapolated\n')
        for s in tb:
            for kind in kinds:
                for r in tb[s].get(kind, []):
                    fh.write(','.join([s, kind] + [f'{r[c]:.4g}' if isinstance(r[c], float) else str(r[c]) for c in cols]) + '\n')


def _switches(ax, r):
    """vertical lines where the best sampling changes, its name in between."""
    x = np.log10([q['flux'] for q in r])
    e = [0] + [i for i in range(1, len(r)) if r[i]['config'] != r[i - 1]['config']] + [len(r)]
    for i, j in zip(e[:-1], e[1:]):
        a, b = (x[0] if i == 0 else (x[i - 1] + x[i]) / 2), (x[-1] if j == len(r) else (x[j - 1] + x[j]) / 2)
        if i:
            ax.axvline(10 ** a, color='0.6', lw=0.8, ls=':', zorder=0)
        ax.text(10 ** ((a + b) / 2), 0.985, short(r[i]['config']), transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=6, color='0.35', rotation=90 if b - a < 1.2 else 0)


def budget_figures(tb, S, sub, out, rmods, fss, configs=None, see=None):
    """<out>budget.png/pdf: totals per controller, IIR2 terms; <out>best.png: best rMod, frame rate and, with
    configs (names, fine to coarse; rows with 'config'), best sampling."""
    see = see or sorted(tb, key=float)
    terms = (('total', 'k'), ('fitting', S.MB), ('lag', S.MO), ('aliasing', S.MY), ('noise', S.MP))
    f, ax = S.fig_mm(200, 105, 2, len(see), sharex=True, sharey='row', squeeze=False)
    for c, s in enumerate(see):
        for kind in ('leaky', 'iir2', 'wiener'):
            r = tb[s].get(kind, [])
            x, y = np.array([q['flux'] for q in r]), np.array([q['total'] for q in r])
            ax[0, c].plot(x, y, color=S.CTRL[kind], ms=3.5, label=S.NAME[kind], **STYLE[kind])
            ex = np.array([q['og_extrap'] == 'above' for q in r], bool)
            if ex.any():
                ax[0, c].plot(x[ex], y[ex], 'x', color='k', ms=6, zorder=5)
        r = tb[s].get('iir2', [])
        for key, col in terms:
            ax[1, c].plot([q['flux'] for q in r], [q[key] for q in r], color=col, lw=1.6 if key == 'total' else 1.1,
                          marker='.', ms=4, label=key)
        ax[0, c].set_title(f'seeing {float(s):g}″')
        ax[1, c].set_xlabel(FLUX)
        for a in ax[:, c]:
            log_axes(a)
    if configs:
        lo, hi = ax[1, 0].get_ylim()
        ax[1, 0].set_ylim(lo / 6, hi * 4)                               # room for the legend and the names
        for c, s in enumerate(see):
            if tb[s].get('iir2'):
                _switches(ax[1, c], tb[s]['iir2'])
    ax[0, 0].set_ylabel('Total residual [nm rms]')
    ax[1, 0].set_ylabel('IIR2 terms [nm rms]')
    ax[0, 0].legend(loc='upper right')
    ax[1, 0].legend(loc='lower left', ncol=2)
    f.suptitle(sub, fontsize=8, color=S.GREY)
    f.savefig(f'{out}budget.png')
    f.savefig(f'{out}budget.pdf')
    plt.close(f)

    n = 3 if configs else 2
    f, ax = S.fig_mm(200, 95 * n / 3, n, len(see), sharex=True, sharey='row', squeeze=False)
    for c, s in enumerate(see):
        for kind in ('leaky', 'iir2', 'wiener'):
            r = tb[s].get(kind, [])
            x = [q['flux'] for q in r]
            kw = dict(color=S.CTRL[kind], ms=3.5, label=S.NAME[kind], alpha=1.0 if kind == 'iir2' else 0.5,
                      lw=1.6 if kind == 'iir2' else 0.9, **STYLE[kind])
            ax[-2, c].plot(x, [q['rmod'] for q in r], **kw)
            ax[-1, c].plot(x, [q['fs'] for q in r], **kw)
            if configs:
                ax[0, c].plot(x, [len(configs) - 1 - configs.index(q['config']) for q in r], **kw)
        ax[0, c].set_title(f'seeing {float(s):g}″')
        ax[-1, c].set(xscale='log', xlabel=FLUX)
    if configs:
        ax[0, 0].set(ylabel='best sampling / modes', yticks=range(len(configs)), yticklabels=[short(q) for q in configs[::-1]],
                     ylim=(-0.4, len(configs) - 0.6))
    ax[-2, 0].set(ylabel='best rMod [λ/D]', yticks=rmods)
    ax[-1, 0].set(ylabel='best frame rate [Hz]', yticks=[v for v in fss if v >= 200])
    ax[0, 0].legend(loc='lower right' if configs else 'upper right')
    f.suptitle(sub, fontsize=8, color=S.GREY)
    f.savefig(f'{out}best.png')
    plt.close(f)
