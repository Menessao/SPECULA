"""
VAR with a reduced set of inputs (greedy forward selection on J) vs full VAR and AR, ekarus nominal case
(rMod 2, 1 kHz, delay 2 frames, 100 e-/pixel/frame), on all the modes of the block (default: the 350 x 350 block at 0.8 Hz,
enough for short FIR filters: see README). Each mode uses its own measurements + up to N_OTHER other modes,
adding inputs while the next one reduces the mode's variance by at least MIN_GAIN x the mean AR variance of the
modes (one absolute threshold for all the modes).
  table 1: total residual [nm rms]: AR, reduced VAR (with and without the stop), full VAR
  table 2: per mode range: inputs used, residuals, fraction of the full-VAR gain (over AR) captured,
           where the picks come from (lower / higher modes)
  table 3: sanity check of the selection for a few modes: chosen inputs (mode number, azimuthal order m of
           the KL map, variance gain in % of the mode's AR variance). Under frozen flow a shifted mode with
           azimuthal order m mostly couples to modes with m +- 1 (spatial derivative).
Usage: python var_selection_ekarus.py [spectra.fits]   (the default spectra are computed and saved if missing)
"""
import os
import sys
import time
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # modules of config/ekarus
import numpy as np
import ekarus_setup as EK                    # first: puts config/saeb_core on the path, ekarus defaults
import ao_spectra as A
import ao_control as C

FN = sys.argv[1] if len(sys.argv) > 1 else \
    '/raid1/mmenessini/results/ekarus/ao_spectra/spectra_pyr2.0_40x40_s1.5_K350_db0.8.fits'
FLUX, RON, FS, DELAY = 100.0, 0.4 ** 2, 1000.0, 2.0
P, N_OTHER, MIN_GAIN = 2, 20, 0.02
RANGES = [(1, 10), (11, 50), (51, 100), (101, 200), (201, 300), (301, 350)]
SHOW = [0, 1, 2, 4, 9, 19, 49, 99, 199, 249, 299, 349]


def azimuthal_order(modes, mask, m_max=40, n_rings=12):
    """Dominant azimuthal order of each map: angular Fourier power summed over radial rings (per ring, so
    that radially symmetric modes, which have zero pupil mean, get m = 0)."""
    n = mask.shape[0]
    y, x = np.indices(mask.shape) - (n - 1) / 2
    r, th = np.hypot(x, y)[mask], np.arctan2(y, x)[mask]
    ring = np.minimum(((r - r.min()) / (r.max() - r.min()) * n_rings).astype(int), n_rings - 1)
    E = np.exp(-1j * np.arange(m_max + 1)[:, None] * th[None])          # (m, pix)
    pw = sum(np.abs(modes[:, ring == q] @ E[:, ring == q].T) ** 2 for q in range(n_rings))
    return np.argmax(pw, 1)


t0 = time.time()
if not os.path.exists(FN):            # 350 modes = the C.budget products (rec, aliasing, OG)
    EK.ekarus(40, 2.0, 1.5, n_block=350, dnu_block=0.8).save(FN)
sp = A.ModalSpectra.load(FN)
K = sp.K
loop = C.Loop(sp, FS, DELAY, flux=FLUX, ron=RON, **EK.budget(40, 2.0, 1.5))
maps, mask = EK.load_basis()
m_az = azimuthal_order(maps[:sp.M], mask)
print(f'load {time.time() - t0:.0f}s; M = {sp.M}, block K = {K}; VAR({P}) ({P + 1} lags)')

T = {}
ar = loop.optimize_fir('ar', P)
t = time.time(); full = loop.optimize_fir('var', P); T['full VAR (incl. block moments)'] = time.time() - t
t = time.time(); red = loop.optimize_fir('var', P, n_inputs=N_OTHER + 1, min_gain=MIN_GAIN)
T[f'own + {N_OTHER} @ {MIN_GAIN:.0%}'] = time.time() - t
g = loop.var_gains.copy()
red_ns = loop.optimize_fir('var', P, n_inputs=N_OTHER + 1)
n_used = (red.inputs[:, 1:] >= 0).sum(1)
thr = MIN_GAIN * ar.J.mean()

lab = f'own + <= {N_OTHER}, stop {MIN_GAIN:.0%} of mean'
print(f'\ntotal residual [nm rms]; captured = (J_AR - J) / (J_AR - J_fullVAR), all {K} modes')
cap = lambda J, s=slice(None): (ar.J[s].sum() - J[s].sum()) / (ar.J[s].sum() - full.J[s].sum())
for name, c, n in (('AR (own only)', ar, 0 * n_used),
                   (lab + f' (~{thr:.3f} nm^2)', red, n_used),
                   (f'own + {N_OTHER}, no stop', red_ns, N_OTHER + 0 * n_used), (f'full VAR (all {K})', full, (K - 1) + 0 * n_used)):
    print(f'  {name:46s} {c.total:7.2f}   captured {cap(c.J):6.1%}   inputs (others) {n.sum():6d}')
print(f'  inputs used per mode (others): mean {n_used.mean():.1f}, median {np.median(n_used):.0f}, '
      f'{np.mean(n_used == N_OTHER):.0%} of the modes reach the limit of {N_OTHER}, '
      f'{np.mean(n_used == 0):.0%} use none (AR)')

print(f'\nper mode range ({lab}); residual: rms over the range [nm]; picks from lower / higher modes')
print(f'{"modes":>9s} {"n mean":>6s} {"n max":>5s} {"at limit":>8s} {"AR":>6s} {"reduced":>7s} {"full":>6s} '
      f'{"captured":>8s} {"lower":>6s} {"higher":>6s} {"pick>200":>8s}')
for a, b in RANGES:
    s = slice(a - 1, b)
    picks = red.inputs[s, 1:]
    jj = np.broadcast_to(np.arange(a - 1, b)[:, None], picks.shape)
    ok = picks >= 0
    print(f'{a:4d}-{b:<4d} {n_used[s].mean():6.1f} {n_used[s].max():5d} {np.mean(n_used[s] == N_OTHER):8.0%} '
          f'{C.rms(ar.J[s]):6.2f} {C.rms(red.J[s]):7.2f} {C.rms(full.J[s]):6.2f} {cap(red.J, s):8.0%} '
          f'{np.mean(picks[ok] < jj[ok]):6.0%} {np.mean(picks[ok] > jj[ok]):6.0%} {np.mean(picks[ok] >= 200):8.0%}')

print('\nselection sanity check: mode(m) gain in % of the AR variance, greedy order (first 8 shown)')
print(f'{"mode":>5s} {"m":>3s} {"n":>3s} {"AR":>6s} {"red.":>6s} {"full":>6s}  picks')
for j in SHOW:
    picks = '  '.join(f'{i + 1}(m={m_az[i]}) {100 * gi / ar.J[j]:.1f}%'
                      for i, gi in list(zip(red.inputs[j, 1:], g[j, 1:]))[:8] if i >= 0)
    print(f'{j + 1:5d} {m_az[j]:3d} {n_used[j]:3d} {ar.rms[j]:6.3f} {red.rms[j]:6.3f} {full.rms[j]:6.3f}  {picks}')
ok = red.inputs[:, 1:] >= 0
dm = np.abs(m_az[red.inputs[:, 1:].clip(0)] - m_az[:K, None])[ok]
first = red.inputs[:, 1]
f_ok = first >= 0
print(f'\nall picks: |dm| = 1 for {np.mean(dm == 1):.0%} ({np.mean(np.abs(m_az[first[f_ok]] - m_az[:K][f_ok]) == 1):.0%} '
      f'of the first picks), |dm| = 0: {np.mean(dm == 0):.0%}, |dm| >= 2: {np.mean(dm >= 2):.0%}; '
      f'median |mode distance| {np.median(np.abs(red.inputs[:, 1:] - np.arange(K)[:, None])[ok]):.0f}')
print('\nrun times [s]:', ', '.join(f'{k} {v:.1f}' for k, v in T.items()))

# ---- per-mode results for plot_ekarus.py: AR / full VAR (orders 2, 3), reduced VAR(2); wind x 1.5 (gain 1)
t = time.time()
ar3, full3 = loop.optimize_fir('ar', 3), loop.optimize_fir('var', 3)
loop15 = C.Loop(sp, FS, DELAY, flux=FLUX, ron=RON, wind_scale=1.5, **EK.budget(40, 2.0, 1.5))
w15 = dict(wind15_bound=loop15.bound('siso')['J'])
for name, c in (('ar2', ar), ('var2', full), ('var2red', red)):
    w15[f'wind15_{name}'] = loop15.cost(c)                                     # nominal design, true wind x 1.5
w15['wind15_ar2_reopt'] = loop15.optimize_fir('ar', P).J
w15['wind15_var2_reopt'] = loop15.optimize_fir('var', P).J
w15['wind15_var2red_reopt'] = loop15.optimize_fir('var', P, n_inputs=N_OTHER + 1, min_gain=MIN_GAIN).J
out = FN.replace('spectra_', 'results_var_').replace('.fits', '.npz')
np.savez(out, ar2=ar.J, ar3=ar3.J, var2=full.J, var3=full3.J, var2red=red.J, n_inputs=n_used, K=K,
         n_other=N_OTHER, min_gain=MIN_GAIN, **w15)
print(f'\nper-mode results saved to {out} ({time.time() - t:.0f}s); wind x1.5 totals [nm]: '
      + ', '.join(f'{k[7:]} {C.rms(v):.2f}' for k, v in w15.items()))
