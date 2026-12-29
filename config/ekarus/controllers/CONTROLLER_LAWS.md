# EKARUS controller optimisation (`config/ekarus/controllers`)

Scripts of this folder (the error-budget modules they use, `ao_control.py`, `eb_ekarus.py`, `saeb_figures.py`, ..., stay in `config/ekarus`):
- `controller_laws.py`: per-mode optimum of leaky / IIR2 at every condition, law parametrisation, polynomial law, figures.
- `family_pca.py`: one family of solutions per mode, compressed with a PCA over the conditions.
- `sensitivity_ekarus.py`: frozen leaky / IIR2 vs Wiener when seeing, flux, wind, OG change; its loop model (`Cell`, `frozen`) is used by the laws.
- `model_errors_ekarus.py`: frozen controllers vs errors of the spectra: speed spread, boiling, fast layers, dome, outer scale, Fresnel filtering, aliasing cutoff, roll-off slopes.
- `var_selection_ekarus.py`: VAR with a reduced set of inputs (rMod 2, 1 kHz case).

## Coefficient laws
Smooth laws for the leaky-integrator and IIR2 coefficients of the modes of the measured influence functions (`EKARUS_DM=oopao_meas`; rMod 3), for
V_eff 5-20 m/s, seeing 1-2", flux 2-100 e-/ms per subaperture OF THE SAMPLING (20x20 at flux f = 40x40 at f/4 for the same star). 15 cases (2026-12-29):
40x40 with 300 and with 220 modes (delay 1 frame + 1 ms), 20x20 with 220 modes (1 frame + 720 us), each at 1400, 1250, 1000, 750 and 500 Hz.
The coefficients assume that the optical gains are compensated. Modal basis of this branch: `M2C_KL_OOPAO_central_obstruction`; the bench
calibration uses `M2C_KL_OOPAO_synthetic`: the laws hold only for the basis they were fitted on.
Results (not in git): `/raid1/mmenessini/results/ekarus_oopao_meas/eb_ekarus/<NSUB>x<NSUB>_<NMODES>modes/controller_laws[_<FS>Hz[_<LAT>us]]/`.

- Leaky: C(z) = g / (1 - leak z^-1).
- IIR2: C(z) = b0 (1 - 2x z^-1 + (x^2 + y^2) z^-2) / ((1 - p1 z^-1)(1 - p2 z^-1)): two real poles, a pair of complex zeros x +- iy.
- Each coefficient y(m) = top / (1 + exp(-z(m))), z = sum c_i T_i(u), Chebyshev in u = 2 ln(m)/ln(NMODES) - 1.
- Reference: the per-mode optimum (closed-loop stability only) of each condition at its own OG fixed point, `opt_V*_s*_f*.npz`.
  Laws are fitted at the OG of the optimum and scored with the OG tracked.
- With margin (default): |RTF| <= GM/(GM - 1), GM = 1.25 (leaky), 1.5 (IIR2): gain margin >= GM, phase margin >= 11.5 / 19 deg.
  `NSUB`, `NMODES`, `FS=1000` (Hz), `LAT=720` (us, delay = 1 frame + LAT; default 1000) in the environment: results in `controller_laws_<FS>Hz[_<LAT>us]/`.
  `MARGIN=none` in the environment: closed-loop stability only, files `global_stab_*`, `family_stab_*`.

### 1. Polynomial law (`controller_laws.py`, simplest)
Each Chebyshev coefficient c_i is a polynomial of the conditions. Default (`CHOICE`): leaky 3, IIR2 4 Chebyshev terms, features `one_f`:
1, x_V, x_f, x_f^2, x_V x_f for the leaky (30 coefficients in all), `one_fv` (adds x_V^2) for IIR2 (120), with x_V = ln(V/14.142)/0.34657 and x_f = ln(z/14.142)/1.95601, z = flux (seeing/1.4142)^0.65.
Seeing and flux act through ONE variable: in the model, noise/turbulence ~ seeing^(-0.5..-0.95), so a worse seeing acts like MORE flux
(seeing x 2 = flux x 1.57); aliasing/turbulence grows with seeing, which one variable ignores, at no measurable cost (checked 2026-12-22).
The law written out: `global_formulas.md`, `global_stab_formulas.md` (`formulas`). MARGIN=none starts from the law with the margin: fit that first.
The IIR2 fit also starts from the leaky law written as an IIR2 (`safe`: pole 2 = 0, small zeros) and keeps the better start: without it 11 of the 15 cases ended in a
bad minimum (losses of 90-600 %, some unstable). The leaky law of the same margin must exist first.

### 2. One family per mode + PCA (`family_pca.py`, lowest residual)
1. `trend KIND`: smooth trend over modes and conditions that never turns back (leak, poles, Re zero only fall with the mode).
   Without it the curves bridge two near-equal solutions near mode 100 at 15-20 m/s, 50-100 e-, with visible jumps.
2. `spikes KIND`: each mode at its own optimum, held to the trend (anchor 1 above mode 40, 0.01 below mode 20: modes 1-20 are free).
3. `pca KIND`: PCA over the 48 conditions (metric of the residual); leaky 2, IIR2 3 components (`COMPS`; 2 drawn too, `pca KIND K` for any other); scores = polynomials of (V, seeing, flux)
   (`PICK`; leaky: refined with the margin), then mean and components refined mode by mode at fixed scores;
   a mode much worse than its neighbours restarts from the best of them (`refine`).
The component curves are tables of one value per mode (`family_pcaK_KIND.npz`), not formulas.
Known feature: IIR2 pole 2 jumps at modes 16-22 at 20 m/s, 50-100 e- (the per-mode optimum does the same there).

### High modes: no reversal, no spikes (2026-12-29)
Both laws follow `SIGN` / `HIGH` of `controller_laws.py`: leak, poles and Re(zeros) only fall with the mode; above mode 100 gain, b0 and |Im(zeros)| too; pole 1 >= pole 2
in the polynomial law. PCA law: modes above 40 are held to the smooth trend, and the rule is applied to the recombined curves (`smooth`); modes 1-20 stay free.
The coefficient figures show the one-family curves, no longer the free optimum of each mode (it jumps between two near-equal solutions).

### Results (2026-12-29, extra in-band residual in %, mean / worst of 48 conditions: V 5, 10, 15, 20 m/s, seeing 1, 1.5, 2", flux 2, 10, 50, 100; OG tracked)
With the margin, vs the optimum of each mode (which has NO margin):

| pyramid, modes | Hz | leaky law | leaky PCA 2 | IIR2 law | IIR2 PCA 2 | IIR2 PCA 3 |
|---|---|---|---|---|---|---|
| 40x40, 300 | 1400 | 1.5 / 3.7 | 1.1 / 3.4 | 2.1 / 5.1 | 2.0 / 4.9 | 1.7 / 5.2 |
| 40x40, 300 | 1250 | 1.5 / 3.8 | 1.1 / 3.3 | 2.4 / 7.2 | 2.1 / 5.5 | 1.9 / 5.5 |
| 40x40, 300 | 1000 | 1.6 / 4.2 | 1.2 / 3.5 | 3.2 / 9.8 | 3.3 / 7.4 | 2.4 / 7.1 |
| 40x40, 300 | 750 | 1.6 / 3.8 | 1.2 / 3.4 | 2.8 / 7.4 | 3.4 / 6.6 | 2.3 / 5.9 |
| 40x40, 300 | 500 | 1.7 / 3.4 | 1.3 / 3.8 | 2.9 / 6.2 | 2.9 / 5.2 | 2.1 / 4.4 |
| 40x40, 220 | 1400 | 1.4 / 3.3 | 1.2 / 3.6 | 2.2 / 6.2 | 2.0 / 6.1 | 1.8 / 6.1 |
| 40x40, 220 | 1250 | 1.5 / 3.7 | 1.3 / 3.7 | 2.7 / 9.1 | 2.2 / 7.0 | 2.0 / 6.5 |
| 40x40, 220 | 1000 | 1.8 / 4.8 | 1.4 / 4.3 | 3.7 / 12.4 | 3.7 / 9.0 | 2.7 / 9.1 |
| 40x40, 220 | 750 | 1.9 / 4.9 | 1.5 / 4.6 | 3.0 / 9.1 | 3.6 / 7.9 | 2.4 / 7.4 |
| 40x40, 220 | 500 | 1.9 / 4.0 | 1.5 / 4.4 | 2.8 / 6.7 | 3.1 / 5.9 | 2.1 / 5.2 |
| 20x20, 220 | 1400 | 1.2 / 1.5 | 0.2 / 0.7 | 1.6 / 2.4 | 1.4 / 3.0 | 1.1 / 2.0 |
| 20x20, 220 | 1250 | 1.2 / 1.6 | 0.3 / 0.8 | 1.5 / 2.3 | 1.3 / 2.8 | 1.1 / 1.8 |
| 20x20, 220 | 1000 | 1.2 / 1.5 | 0.3 / 1.1 | 1.5 / 2.1 | 1.3 / 2.4 | 1.1 / 1.7 |
| 20x20, 220 | 750 | 1.2 / 1.6 | 0.4 / 1.5 | 1.6 / 2.3 | 1.2 / 2.0 | 1.1 / 1.8 |
| 20x20, 220 | 500 | 1.3 / 3.7 | 1.2 / 3.9 | 1.9 / 3.2 | 1.4 / 2.3 | 1.1 / 2.2 |

Closed-loop stability only, vs the same optimum:

| pyramid, modes | Hz | leaky law | leaky PCA 2 | IIR2 law | IIR2 PCA 2 | IIR2 PCA 3 |
|---|---|---|---|---|---|---|
| 40x40, 300 | 1400 | 1.3 / 2.9 | 0.7 / 3.2 | 1.9 / 2.9 | 1.7 / 3.5 | 1.5 / 3.0 |
| 40x40, 300 | 1250 | 1.3 / 2.8 | 0.7 / 3.1 | 1.9 / 3.3 | 1.8 / 3.8 | 1.6 / 2.7 |
| 40x40, 300 | 1000 | 1.3 / 2.3 | 0.7 / 2.7 | 1.9 / 3.4 | 2.2 / 3.9 | 1.6 / 2.9 |
| 40x40, 300 | 750 | 1.3 / 2.6 | 0.9 / 2.6 | 2.1 / 4.2 | 2.5 / 5.0 | 1.8 / 3.4 |
| 40x40, 300 | 500 | 1.7 / 3.4 | 1.4 / 3.5 | 2.6 / 4.8 | 2.7 / 4.5 | 1.9 / 3.6 |
| 40x40, 220 | 1400 | 1.2 / 2.3 | 0.7 / 3.2 | 1.8 / 2.5 | 1.7 / 4.7 | 1.3 / 2.8 |
| 40x40, 220 | 1250 | 1.2 / 2.8 | 0.7 / 3.3 | 1.8 / 2.9 | 1.7 / 3.8 | 1.4 / 2.5 |
| 40x40, 220 | 1000 | 1.4 / 2.7 | 0.8 / 3.0 | 1.8 / 3.3 | 2.3 / 3.7 | 1.4 / 2.9 |
| 40x40, 220 | 750 | 1.5 / 3.0 | 1.0 / 3.0 | 2.0 / 4.2 | 2.7 / 4.6 | 1.6 / 3.7 |
| 40x40, 220 | 500 | 1.9 / 4.0 | 1.7 / 4.1 | 2.4 / 4.9 | 2.6 / 4.7 | 1.8 / 3.7 |
| 20x20, 220 | 1400 | 1.2 / 1.5 | 0.2 / 0.8 | 1.6 / 2.4 | 1.4 / 2.8 | 1.1 / 2.0 |
| 20x20, 220 | 1250 | 1.2 / 1.6 | 0.3 / 0.9 | 1.5 / 2.3 | 1.3 / 2.6 | 1.1 / 1.8 |
| 20x20, 220 | 1000 | 1.2 / 1.5 | 0.3 / 1.1 | 1.5 / 2.1 | 1.3 / 2.4 | 1.1 / 1.6 |
| 20x20, 220 | 750 | 1.2 / 1.6 | 0.4 / 1.5 | 1.6 / 2.3 | 1.3 / 2.0 | 1.1 / 1.8 |
| 20x20, 220 | 500 | 1.3 / 3.7 | 1.2 / 3.9 | 1.9 / 3.3 | 1.4 / 2.2 | 1.1 / 2.2 |

With the margin, vs the Wiener bound:

| pyramid, modes | Hz | leaky optimum | leaky law | leaky PCA 2 | IIR2 optimum | IIR2 law | IIR2 PCA 2 | IIR2 PCA 3 |
|---|---|---|---|---|---|---|---|---|
| 40x40, 300 | 1400 | 18.9 / 34.7 | 20.7 / 39.6 | 20.3 / 39.3 | 3.0 / 5.3 | 5.2 / 10.7 | 5.0 / 10.5 | 4.7 / 10.7 |
| 40x40, 300 | 1250 | 19.1 / 34.8 | 20.9 / 39.6 | 20.5 / 39.2 | 3.1 / 5.7 | 5.6 / 13.1 | 5.3 / 11.3 | 5.0 / 11.3 |
| 40x40, 300 | 1000 | 20.6 / 37.4 | 22.6 / 42.1 | 22.2 / 41.5 | 3.8 / 8.3 | 7.1 / 18.9 | 7.3 / 16.3 | 6.3 / 16.0 |
| 40x40, 300 | 750 | 19.2 / 32.8 | 21.2 / 37.8 | 20.8 / 37.2 | 3.3 / 5.9 | 6.2 / 13.6 | 6.8 / 12.9 | 5.7 / 12.0 |
| 40x40, 300 | 500 | 15.9 / 24.9 | 17.9 / 29.1 | 17.5 / 29.6 | 2.7 / 4.6 | 5.7 / 9.8 | 5.7 / 8.7 | 4.9 / 7.9 |
| 40x40, 220 | 1400 | 21.5 / 39.0 | 23.2 / 43.6 | 23.1 / 44.0 | 3.1 / 5.6 | 5.4 / 12.2 | 5.2 / 12.0 | 4.9 / 12.0 |
| 40x40, 220 | 1250 | 21.7 / 38.9 | 23.5 / 44.1 | 23.3 / 44.0 | 3.2 / 5.9 | 6.0 / 15.5 | 5.5 / 13.3 | 5.3 / 12.8 |
| 40x40, 220 | 1000 | 23.5 / 41.8 | 25.8 / 48.2 | 25.3 / 47.1 | 4.0 / 9.2 | 7.9 / 22.8 | 7.8 / 19.1 | 6.8 / 19.2 |
| 40x40, 220 | 750 | 21.7 / 37.1 | 24.2 / 43.7 | 23.7 / 42.7 | 3.5 / 6.5 | 6.7 / 16.1 | 7.3 / 14.9 | 6.0 / 14.4 |
| 40x40, 220 | 500 | 18.0 / 27.9 | 20.2 / 32.8 | 19.8 / 33.5 | 2.8 / 4.5 | 5.7 / 10.3 | 6.0 / 9.6 | 5.0 / 8.8 |
| 20x20, 220 | 1400 | 12.9 / 20.8 | 14.2 / 22.5 | 13.2 / 21.7 | 2.1 / 3.6 | 3.7 / 5.2 | 3.5 / 5.5 | 3.2 / 4.9 |
| 20x20, 220 | 1250 | 12.8 / 20.6 | 14.1 / 22.3 | 13.1 / 21.6 | 2.1 / 3.5 | 3.6 / 5.2 | 3.4 / 5.3 | 3.2 / 4.8 |
| 20x20, 220 | 1000 | 12.4 / 19.6 | 13.7 / 21.4 | 12.7 / 20.9 | 2.0 / 3.3 | 3.6 / 5.1 | 3.3 / 5.1 | 3.1 / 4.7 |
| 20x20, 220 | 750 | 11.7 / 17.5 | 13.0 / 19.3 | 12.1 / 19.2 | 1.9 / 3.0 | 3.6 / 5.1 | 3.2 / 4.9 | 3.0 / 4.8 |
| 20x20, 220 | 500 | 10.4 / 16.4 | 11.9 / 17.6 | 11.8 / 17.1 | 1.8 / 2.5 | 3.7 / 5.7 | 3.2 / 4.6 | 3.0 / 4.6 |

All laws are stable on 1183 conditions between the grid points (`check`). With the margin the largest |RTF| peak is 5.10 for the leaky (limit 5.00; polynomial law,
500 Hz, 40x40, 20 m/s, 2", 100 e-) and 3.05 for IIR2 (limit 3.00). Without the margin the peaks reach 12.6 (leaky) and 11.8 (IIR2).

### Rebuilding (do it again after a new OG calibration, with the old `opt_*.npz` moved away: existing ones are reused)
```
EKARUS_DM=oopao_meas bash run_laws.sh GPU NSUB:NMODES:LATENCY_US:FS ...      # e.g. 0 40:300:1000:1400 20:220:720:500
```
`run_laws.sh` does every step for both margins (optimum of each mode, laws, PCA, figures, formulas, checks) and prints DONE, UNSTABLE, FAILED or STOPPED; logs in
`logs/` of each case. 10-17 min per case with the optimum already there and one queue per GPU. The fits use exact derivatives (`gh`, `chain`, `jac_*`).

## Practical notes
- Python: `/home/mmenessini/.conda/envs/specula/bin/python`; GPU only (`AO_DEVICE=cuda:0` or `cuda:1`).
- One coupled IIR2 job (`trend`, `pca`) needs up to ~13 GB: one per GPU.
- The scripts put `config/ekarus` on `sys.path` (family_pca.py through controller_laws.py), so they run from this folder.
