"""Per-mode residuals [nm rms]: bounds (example_ekarus.py, MIMO block 200) and AR / VAR filters on all 375 modes
(var_selection_ekarus.py). One controller family per order: AR(p) (the IIRs of the same order are within a few %,
see README). Usage: python plot_ekarus.py [bounds.npz] [var.npz]"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = '/raid1/mmenessini/results/ekarus/ao_spectra/'
fb = sys.argv[1] if len(sys.argv) > 1 else D + 'results_pyr2.0_40x40_s1.5_K200.npz'
fv = sys.argv[2] if len(sys.argv) > 2 else D + 'results_var_pyr2.0_40x40_s1.5_K375_db0.8.npz'
b, v = np.load(fb), np.load(fv)
d = {k: b[k] for k in ('siso', 'mixed', 'leaky')} | {k: v[k] for k in v.files}
r = lambda x: np.sqrt(np.maximum(d[x], 0))
tot = lambda x: np.sqrt(np.nansum(d[x]))
j = np.arange(1, d['siso'].size + 1)
sm = lambda y, w=5: np.convolve(np.pad(y, w // 2, mode='edge'), np.ones(w) / w, 'valid')   # light smoothing
red = f'VAR(2) reduced (own + <= {int(v["n_other"])}, stop {float(v["min_gain"]):.0%} of mean)'
CURVES = (('siso', 'SISO bound', dict(color='k', lw=2)),
          ('mixed', f'mixed bound (MIMO {int(b["K"])} + SISO)', dict(color='k', lw=2, ls='--')),
          ('leaky', 'leaky', dict(color='C7')),
          ('ar2', 'AR(2)', dict(color='C2', ls='--')), ('ar3', 'AR(3)', dict(color='C2')),
          ('var2red', red, dict(color='C1')),
          ('var2', f'VAR(2) full ({int(v["K"])} modes)', dict(color='C3', ls='--')),
          ('var3', f'VAR(3) full ({int(v["K"])} modes)', dict(color='C3')))

fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.8))
for key, lab, st in CURVES:
    ax[0].plot(j, sm(r(key)), label=f'{lab}: {tot(key):.1f} nm', **st)
    if key != 'leaky':
        ax[1].plot(j, sm(r(key) / r('siso')), label=lab, **st)
for a in ax:
    a.axvline(int(b['K']), color='0.6', lw=0.8, ls=':')
ax[0].set(xscale='log', yscale='log', xlabel='KL mode', ylabel='residual [nm rms]',
          title='nominal (1.5", 1 kHz, Delta 2); total rms in legend')
ax[1].set(xscale='log', xlabel='KL mode', ylabel='residual / SISO bound (rms)', ylim=(0.4, 1.3),
          title='relative to the per-mode SISO bound (dotted: end of the MIMO block)')
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
plt.tight_layout()
out = fv.replace('.npz', '_permode.png'); plt.savefig(out, dpi=130)

fig, a = plt.subplots(figsize=(8, 5.8))
for key, lab, st in (('wind15_bound', 'SISO bound', dict(color='k', lw=2)),
                     ('wind15_ar2', 'AR(2) nominal design', dict(color='C2', ls='--')),
                     ('wind15_ar2_reopt', 'AR(2) re-optimised', dict(color='C2')),
                     ('wind15_var2red', 'VAR(2) reduced, nominal design', dict(color='C1', ls='--')),
                     ('wind15_var2red_reopt', 'VAR(2) reduced, re-optimised', dict(color='C1')),
                     ('wind15_var2', 'VAR(2) full, nominal design', dict(color='C3', ls='--')),
                     ('wind15_var2_reopt', 'VAR(2) full, re-optimised', dict(color='C3'))):
    a.plot(j, sm(r(key)), label=f'{lab}: {tot(key):.1f} nm', **st)
a.set(xscale='log', yscale='log', xlabel='KL mode', ylabel='residual [nm rms]',
      title='robustness: true wind x 1.5 (optical gain exact)')
a.legend(fontsize=8); plt.tight_layout()
out2 = fv.replace('.npz', '_robust.png'); plt.savefig(out2, dpi=130)
print(out, out2)
