"""
ekarus example: 40x40 pyramid, rMod 2, 375 KL modes, seeing 1.5" (ekarus_main.yml 10-layer profile),
fs = 1 kHz, Delta = 2 frames (SPECULA Integrator delay 1 + 1), error-budget products of seeing 1.5".
  1. nominal spectra (per mode: 375; block: K = 200), saved to FITS
  2. SISO, mixed (MIMO on the first 200 + SISO) and MIMO (first 200) bounds
  3. leaky, IIR2 and IIR3 optimised per mode (one controller per mode, each on its own cost)
  4. AR(p) / VAR(p) FIR filters on the pseudo-open-loop measurements, p = 2, 3 (p + 1 lags): AR per mode,
     VAR on the first 200 modes using the measurements of all 200 (AR on the rest)
  5. robustness: IIR2 designed here, scored with wind x 1.5 and loop gain 0.8; VAR(2) with wind x 1.5
Prints per-mode residuals [nm rms], totals [nm rms], run times and peak GPU memory.
"""
import os
import time
import numpy as np
import _backend as bk
import ao_spectra as A
import ao_control as C

OUT = '/raid1/mmenessini/results/ekarus/ao_spectra'
FLUX = 100.0          # detected photons per valid pixel per frame (placeholder: set from the magnitude)
RON = 0.4 ** 2        # read-out noise variance [e-^2 per pixel per frame] (ocam readout_level 0.4 e- rms)
N_SUB, RMOD, SEEING, FS, DELAY, K = 40, 2.0, 1.5, 1000.0, 2.0, 200

T = {}
bk.peak_mem_gb(reset=True)
os.makedirs(OUT, exist_ok=True)
fn = os.path.join(OUT, f'spectra_pyr{RMOD:.1f}_{N_SUB}x{N_SUB}_s{SEEING:.1f}_K{K}.fits')
t = time.time()
if os.path.exists(fn):                          # delete the file to recompute
    sp = A.ModalSpectra.load(fn); T['load spectra'] = time.time() - t
else:
    sp = A.ekarus(n_sub=N_SUB, rmod=RMOD, seeing=SEEING, n_block=K); T['spectra'] = time.time() - t
    t = time.time(); sp.save(fn); T['save'] = time.time() - t

bud = C.budget(N_SUB, RMOD, SEEING)
loop = C.Loop(sp, FS, DELAY, flux=FLUX, ron=RON, **bud)
print(f'aliasing scale s_j = e2e / (og^2 model): median {np.median(loop.s):.3f}, '
      f'range {loop.s.min():.2f}-{loop.s.max():.2f}')
t = time.time(); siso = loop.bound('siso'); T['bound siso'] = time.time() - t
t = time.time(); mixed = loop.bound('mixed', sp.K); T[f'bound mixed (k={sp.K})'] = time.time() - t
mimo = dict(J=mixed['J'][:sp.K])                                          # MIMO on the first K
ctrl = {}
for kind in ('leaky', 'iir2', 'iir3'):
    t = time.time(); ctrl[kind] = loop.optimize(kind); T[f'optimise {kind}'] = time.time() - t
for p in (2, 3):
    t = time.time(); ctrl[f'ar{p}'] = loop.optimize_fir('ar', p); T[f'AR({p})'] = time.time() - t
    t = time.time(); ctrl[f'var{p}'] = loop.optimize_fir('var', p); T[f'VAR({p})'] = time.time() - t

# robustness: same IIR2, true condition with wind x 1.5 and an optical-gain error (gain 0.8)
loop_true = C.Loop(sp, FS, DELAY, flux=FLUX, ron=RON, wind_scale=1.5, **bud)
J_rob = loop_true.cost(ctrl['iir2'], gain=0.8)
Jb_true = loop_true.bound('siso')['J']                                     # variances [nm^2]
J_reopt = loop_true.optimize('iir2').J
J_var_rob = loop_true.cost(ctrl['var2'])                                   # gain 1 (POL filter)
J_var_reopt = loop_true.optimize_fir('var', 2).J

r = lambda J: np.sqrt(np.maximum(J, 0))
sel = [0, 1, 2, 4, 9, 19, 49, 99, 199, 299, 374]
cols = ['leaky', 'iir2', 'iir3', 'ar2', 'var2', 'ar3', 'var3']
print('\nper-mode residual [nm rms]. leaky/IIR: one feedback controller per mode, each optimised on its own cost;'
      '\nAR(p): FIR on its own POL measurements; VAR(p): FIR on the POL measurements of the first '
      f'{sp.K} modes (AR beyond)')
print('mode  SISO bnd  mixed bnd ' + ''.join(f'{c:>7s}' for c in cols)
      + ' | wind x1.5: bound  iir2 g0.8  re-opt  var2 fix  re-opt')
for j in sel:
    print(f'{j + 1:4d}  {siso["rms"][j]:8.3f}  {mixed["rms"][j]:9.3f} ' + ''.join(f'{ctrl[c].rms[j]:7.3f}' for c in cols)
          + f' | {r(Jb_true[j]):16.3f}  {r(J_rob[j]):9.3f}  {r(J_reopt[j]):6.3f}  {r(J_var_rob[j]):8.3f}  {r(J_var_reopt[j]):6.3f}')
print(f'\ntotal residual [nm rms]: SISO bound {siso["total"]:.2f}, mixed (MIMO {sp.K} + SISO) {mixed["total"]:.2f}; '
      f'first {sp.K} modes only: MIMO {C.rms(mimo["J"]):.2f} vs SISO {C.rms(siso["J"][:sp.K]):.2f}')
for k, c in ctrl.items():
    print(f'  {k:5s}: {c.total:.2f} nm' + (f', unstable modes {int(np.isnan(c.J).sum())}' if k in ('leaky', 'iir2', 'iir3') else ''))
print(f'  robustness, wind x1.5: bound {C.rms(Jb_true):.2f}; IIR2 fixed with gain 0.8 {C.rms(J_rob):.2f}, re-optimised '
      f'{C.rms(J_reopt):.2f}; VAR(2) fixed {C.rms(J_var_rob):.2f}, re-optimised {C.rms(J_var_reopt):.2f} nm')
print('\nrun times [s]:', ', '.join(f'{k} {v:.1f}' for k, v in T.items()))
print(f'spectra: maps {sp.info["t_maps"]:.1f}s, per-mode {sp.info["t_permode"]:.1f}s, block {sp.info["t_block"]:.1f}s; '
      f'MIMO {loop.mimo_dev}, Wilson iterations {loop.wilson_it}; peak GPU memory {bk.peak_mem_gb():.1f} GB')

# per-mode variances [nm^2] for plotting (plot_ekarus.py)
np.savez(os.path.join(OUT, f'results_pyr{RMOD:.1f}_{N_SUB}x{N_SUB}_s{SEEING:.1f}_K{K}.npz'),
         siso=siso['J'], mixed=mixed['J'], K=sp.K, **{c: ctrl[c].J for c in ctrl},
         wind15_bound=Jb_true, wind15_iir2_g08=J_rob, wind15_iir2_reopt=J_reopt,
         wind15_var2=J_var_rob, wind15_var2_reopt=J_var_reopt)
