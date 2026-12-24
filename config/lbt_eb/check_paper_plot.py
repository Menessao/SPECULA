"""Figures 4 and 5 of the paper with the LBT budget (pure integrator). usage: python check_paper_plot.py SIDE [TAU] [ownflux]"""
import sys, json
import numpy as np
import lbt_common as S
from paper_tables import T2, T3
side, tau = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.05
sfx = '_ownflux' if 'ownflux' in sys.argv else ''
O = f'/raid1/mmenessini/results/lbt/eb_lbt_paper/{side}'
d = json.load(open(f'{O}/optim_tau{tau:.2f}{sfx}.json'))
E2E = dict(T2=(90, 88, 81, 61, 23, 4), T3=(83, 81, 70.5, 39, 9.5, 1.5))          # fig. 5, read by eye
sr = lambda v: 100 * np.exp(-(2 * np.pi / 1650) ** 2 * v)
plt = S.plt
f = plt.figure(figsize=(200 / 25.4 * S.PPI / 300, 95 / 25.4 * S.PPI / 300))
gs = f.add_gridspec(2, 3, width_ratios=(1, 1, 1.2))
ax = np.array([[f.add_subplot(gs[i, j]) for j in range(2)] for i in range(2)])
a5 = f.add_subplot(gs[:, 2])
terms = (('fit', 'fitting', S.MB), ('time', 'time', S.MO), ('noise', 'noise', S.MG), ('alias', 'aliasing', S.MP))
for i, (t, T, nm) in enumerate((('T2', T2, 'no vibrations'), ('T3', T3, 'with vibrations'))):
    b = [d['best'][f'{t}|{k}'] for k in range(len(T))]
    x = np.array([r['mag'] for r in T])
    for j, (who, V) in enumerate((('paper', [[r[k] ** 2 for k, _, _ in terms] for r in T]), (f'this budget, {side}', [[q[k] for k, _, _ in terms] for q in b]))):
        V = np.array(V); V = 100 * V / V.sum(1, keepdims=True); c = np.zeros(len(x))
        for m, (_, l, col) in enumerate(terms):
            ax[i, j].bar(x, V[:, m], 0.7, bottom=c, color=col, label=l); c += V[:, m]
        ax[i, j].set(title=f'{who}, {nm}', ylim=(0, 100), xticks=x[::2])
        ax[1, j].set_xlabel('R magnitude')
    ax[i, 0].set_ylabel('variance share [%]')
    c = (S.MB, S.MO)[i]
    a5.plot(x, [r['sr'] for r in T], '--', color=c, label=f'paper budget, {nm}')
    a5.plot(x, [sr(q['tot']) for q in b], '-o', ms=3.5, color=c, label=f'this budget, {nm}')
    a5.plot(x[::2], E2E[t], '^', ms=6, mfc='none', color=c, label='paper end-to-end')
ax[0, 0].legend(fontsize=7, loc='lower left', frameon=True)
a5.set(xlabel='R magnitude', ylabel='SR at 1650 nm [%]', ylim=(0, 100), title='seeing 0.8″'); a5.legend(fontsize=7, loc='lower left')
f.savefig(f'{O}/paper_fig4_fig5{sfx}.png'); print(f'{O}/paper_fig4_fig5{sfx}.png')
