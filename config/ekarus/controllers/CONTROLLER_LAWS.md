# EKARUS controller optimisation (`config/ekarus/controllers`)

Scripts of this folder (the error-budget modules they use, `ao_control.py`, `eb_ekarus.py`, `saeb_figures.py`, ..., stay in `config/ekarus`):
- `controller_laws.py`: per-mode optimum of leaky / IIR2 at every condition, law parametrisation, polynomial law, figures.
- `family_pca.py`: one family of solutions per mode, compressed with a PCA over the conditions.
- `sensitivity_ekarus.py`: frozen leaky / IIR2 vs Wiener when seeing, flux, wind, OG change; its loop model (`Cell`, `frozen`) is used by the laws (`controller_laws.py` still has to be adapted to the mode-weighted OG lookup, `og_at`).
- `model_errors_ekarus.py`: frozen controllers vs errors of the spectra: speed spread, boiling, fast layers, dome, outer scale, Fresnel filtering, aliasing cutoff, roll-off slopes.
- `var_selection_ekarus.py`: VAR with a reduced set of inputs (rMod 2, 1 kHz case).

## Coefficient laws
Smooth laws for the leaky-integrator and IIR2 coefficients of the 350 KL modes (40x40 pyramid, rMod 0, 1400 Hz, delay 1 frame + 1 ms = 2.4 frames),
valid for V_eff 10-20 m/s, seeing 1-2", flux 2-100 e-/ms/subap. Results (not in git): `/raid1/mmenessini/results/ekarus/eb_ekarus/40x40_350modes/controller_laws/`.

- Leaky: C(z) = g / (1 - leak z^-1).
- IIR2: C(z) = b0 (1 - 2x z^-1 + (x^2 + y^2) z^-2) / ((1 - p1 z^-1)(1 - p2 z^-1)): two real poles, a pair of complex zeros x +- iy.
- Each coefficient y(m) = top / (1 + exp(-z(m))), z = sum c_i T_i(u), Chebyshev in u = 2 ln(m)/ln(350) - 1.
- Reference: the per-mode optimum (closed-loop stability only) of each condition at its own OG fixed point, `opt_V*_s*_f*.npz`.
  Laws are fitted at the OG of the optimum and scored with the OG tracked.
- With margin (default): |RTF| <= GM/(GM - 1), GM = 1.3 (leaky), 1.5 (IIR2): gain margin >= GM, phase margin >= 13 / 19 deg.
  `MARGIN=none` in the environment: closed-loop stability only, files `global_stab_*`, `family_stab_*`.

### 1. Polynomial law (`controller_laws.py`, simplest)
Each Chebyshev coefficient c_i is a polynomial of the conditions. Default (`CHOICE`): leaky 3, IIR2 4 Chebyshev terms, features `one_f`:
1, x_V, x_f, x_f^2, x_V x_f, with x_V = ln(V/14.142)/0.34657 and x_f = ln(z/14.142)/1.95601, z = flux (seeing/1.4142)^0.65.
Seeing and flux act through ONE variable: in the model, noise/turbulence ~ seeing^(-0.5..-0.95), so a worse seeing acts like MORE flux
(seeing x 2 = flux x 1.57); aliasing/turbulence grows with seeing, which one variable ignores, at no measurable cost (checked 2026-12-22).
The law written out: `global_formulas.md`, `global_stab_formulas.md` (`formulas`). MARGIN=none starts from the law with the margin: fit that first.

### 2. One family per mode + PCA (`family_pca.py`, lowest residual)
1. `trend KIND`: smooth trend over modes and conditions that never turns back (leak, poles, Re zero only fall with the mode).
   Without it the curves bridge two near-equal solutions near mode 100 at 15-20 m/s, 50-100 e-, with visible jumps.
2. `spikes KIND`: each mode at its own optimum, held to the trend (anchor 1 above mode 40, 0.01 below mode 20: modes 1-20 are free).
3. `pca KIND`: PCA over the 36 conditions (metric of the residual); leaky 2, IIR2 5 components; scores = polynomials of (V, seeing, flux)
   (`PICK`; leaky: refined with the margin), then mean and components refined mode by mode at fixed scores.
The component curves are tables of 350 values (`family_pca_KIND.npz`), not formulas.
Known feature: IIR2 pole 2 jumps at modes 16-22 at 20 m/s, 50-100 e- (the per-mode optimum does the same there).

### Results (extra residual vs per-mode optimum, mean / worst of 36 conditions, OG tracked; 2026-12-23, OG of levels.py)
| | leaky, margin | IIR2, margin | leaky, stability only | IIR2, stability only |
|---|---|---|---|---|
| polynomial law (`one_f`) | 3.94 / 9.3 % | 4.07 / 10.6 % | 1.55 / 5.2 % | 2.40 / 6.8 % |
| family + PCA | 2.99 / 7.7 % | 2.75 / 6.6 % | 0.86 / 2.2 % | 1.50 / 2.8 % |
| one family, each mode | 2.15 / 6.7 % | 2.07 / 5.5 % | 0.49 / 1.8 % | 1.33 / 2.2 % |
Stability only: gain margin down to 1.08 (leaky) / 1.15 (IIR2), |RTF| peak up to 17.7 / 7.8. All laws checked stable on 819 conditions
between the grid points (`check`); with the margin, the IIR2 PCA reaches |RTF| 3.08 (limit 3.00) at 12.5 m/s, 1.5", 52 e-, mode 32.

### IIR3 check (`controller_laws.py iir3`, optimum of each mode only, closed-loop stability only; 2026-12-23)
Third pole and zero, poles anywhere inside the unit circle (reflection coefficients), started from the IIR2 optimum: never worse than IIR2 on any mode.
Distance to Wiener over the 36 conditions: IIR2 4.5 % mean / 7.6 % worst, IIR3 3.2 % / 5.1 %: IIR3 closes 31 % of the gap (14-49 %), most at low flux
and on the low modes (mode 5 at 20 m/s, 1.5", 50 e-: 1.24 -> 1.09 x Wiener). Drawn in `family*_residual` (orange).
IIR3 laws, MARGIN=none only (KIND includes iir3 only then): one real pole + a pole pair (mean m in (-1, 1), product q with 2|m| - 1 < q < 1:
real or complex, always stable), a complex zero pair + one real zero; the fit starts from the IIR2 law (p3 = z3 = 0). The optimum has two
families (isolated pole negative and pair near 1, or the real pole near 0.92 and a complex pair of negative mean): the laws lose more against it.
Gap to Wiener, mean (worst) of 36: IIR2 optimum 4.5 (7.6), law 7.0 (11.3), PCA 6.1 (9.4) %; IIR3 optimum 3.2 (5.1), law 5.9 (10.7), PCA 5.4 (7.2) %.
`family_stab_loss_per_mode`: cumulative extra residual over the modes; ~2/3 of the loss of the family / PCA laws is above mode 100.

### Rebuilding (from `config/ekarus/controllers`; do it again after a new OG calibration)
```
python controller_laws.py run 10 & python controller_laws.py run 15 & python controller_laws.py run 20    # ~6 min per wind (one per GPU)
python controller_laws.py fit leaky; python controller_laws.py fit iir2                                    # then the same with MARGIN=none
python family_pca.py trend KIND; python family_pca.py spikes KIND; python family_pca.py pca KIND            # KIND = leaky, iir2; both margins
python controller_laws.py iir3 10 15 20   # optional check, ~15 s per condition
python controller_laws.py plot / formulas / check;  python family_pca.py plot / check / spectra             # both margins
```

## Practical notes
- Python: `/home/mmenessini/.conda/envs/specula/bin/python`; GPU only (`AO_DEVICE=cuda:0` or `cuda:1`).
- One coupled IIR2 job (`trend`, `pca`) needs up to ~13 GB: one per GPU.
- The scripts put `config/ekarus` on `sys.path` (family_pca.py through controller_laws.py), so they run from this folder.
