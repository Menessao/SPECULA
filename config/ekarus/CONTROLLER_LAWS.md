# EKARUS leaky / IIR2 coefficient laws

Smooth laws for the leaky-integrator and IIR2 coefficients of the 350 KL modes (40x40 pyramid, rMod 0, 1400 Hz, delay 1 frame + 1 ms = 2.4 frames),
valid for V_eff 10-20 m/s, seeing 1-2", flux 2-100 e-/ms/subap. Loop model: `sensitivity_ekarus.py` / `eb_ekarus.py`.
Results (not in git): `/raid1/mmenessini/results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/`.

## Controllers
- Leaky: C(z) = g / (1 - leak z^-1).
- IIR2: C(z) = b0 (1 - 2x z^-1 + (x^2 + y^2) z^-2) / ((1 - p1 z^-1)(1 - p2 z^-1)): two real poles, a pair of complex zeros x +- iy.
- Each coefficient y(m) = top / (1 + exp(-z(m))), z = sum c_i T_i(u), Chebyshev in u = 2 ln(m)/ln(350) - 1 (`smooth_law.py`).
- Every result is scored at its own OG fixed point (OG tracked), against the per-mode optimum without margin (`trend_curves.py` files).

## Two versions of every law
- With margin (default): |RTF| <= GM/(GM - 1), GM = 1.3 (leaky), 1.5 (IIR2): gain margin >= GM, phase margin >= 13 / 19 deg.
- `MARGIN=none` in the environment: closed-loop stability only. Files `global_stab_*`, `family_stab_*`.

## 1. Polynomial law: `global_law.py` (default, simplest)
Each Chebyshev coefficient c_i is a polynomial of the conditions. Default (`CHOICE`): leaky 3, IIR2 4 Chebyshev terms, features `one_f`:
1, x_V, x_f, x_f^2, x_V x_f, with x_V = ln(V/14.142)/0.34657 and x_f = ln(z/14.142)/1.95601, z = flux (seeing/1.4142)^0.65.
Seeing and flux act through ONE variable: in the model, noise/turbulence ~ seeing^(-0.5..-0.95), so a worse seeing acts like MORE flux
(seeing x 2 = flux x 1.57); aliasing/turbulence grows with seeing, which one variable ignores, at no measurable cost (checked 2026-12-22).
The law written out, with all its numbers: `global_formulas.md`, `global_stab_formulas.md` (`python global_law.py formulas`).

## 2. One family per mode + PCA: `family_pca.py` (lowest residual)
1. `conditions KIND`: smooth trend over modes and conditions that never turns back (leak, poles, Re zero only fall with the mode).
   Without it the curves bridge two near-equal solutions near mode 100 at 15-20 m/s, 50-100 e-, with visible jumps.
2. `spikes KIND`: each mode at its own optimum, held to the trend (anchor 1 above mode 40, 0.01 below mode 20: modes 1-20 are free).
   Weaker anchors let high modes flip to the other solution.
3. `pca KIND short`: PCA over the 36 conditions (metric of the residual); leaky 2, IIR2 5 components; scores = polynomials of
   (V, seeing, flux) (`PICK`), fitted on the residual with the margin.
4. `refit KIND`: mean and components refined mode by mode at fixed scores, so that one mode at its margin does not hold back the others.
Then `FAMILY=smooth ... pca KIND short` (smooth version, for the component figure), `plot`, `check`, `spectra V S F [MODES]`.
`FAMILY=spikes`: the previous version (modes 1-20 held to the trend too). The component curves are tables of 350 values (npz), not formulas.
Known feature: IIR2 pole 2 jumps at modes 16-22 at 20 m/s, 50-100 e- (the per-mode optimum does the same there).

## Current results (extra residual vs per-mode optimum without margin, mean / worst of 36 conditions, OG tracked)
| | leaky, margin | IIR2, margin | leaky, stability only | IIR2, stability only |
|---|---|---|---|---|
| polynomial law (`one_f`) | 3.88 / 9.7 % | 3.69 / 11.4 % | 1.26 / 3.2 % | 2.05 / 3.3 % |
| family + PCA | 3.18 / 8.3 % | 2.47 / 7.3 % | 0.81 / 2.4 % | 1.35 / 2.0 % |
| one family, each mode | 2.39 / 7.4 % | 2.04 / 6.1 % | 0.52 / 1.9 % | 1.25 / 1.9 % |
Stability only: gain margin down to 1.07 (leaky) / 1.15 (IIR2), |RTF| peak up to 22 / 8. All laws checked stable on 819 conditions
between the grid points (`check`).

## Rebuilding from scratch (order)
`leaky_smooth.py run`, `iir2_families.py`, `iir2_free.py unjump` / `leaky`, `trend_branch.py full`, `trend_curves.py run V` (per-condition
optimum and OG: the reference of everything below), `smooth_law.py run V` (starts of the global fit), `global_law.py fit leaky 3 one_f` and
`fit iir2 4 one_f` (and with `MARGIN=none`), `global_law.py plot / formulas / check`, then the `family_pca.py` chain above.

## Practical notes
- Python: `/home/mmenessini/.conda/envs/specula/bin/python`, from `config/ekarus`; GPU only (`AO_DEVICE=cuda:0` or `cuda:1`).
- One coupled IIR2 job (`conditions`, `pca`) needs up to ~13 GB: one per GPU.
- Older studies superseded by the two laws above: `trend_branch.py`, `trend_curves.py` (curves part), `smooth_law.py` (per-condition laws),
  `iir2_hybrid.py`, `iir_smooth.py`.
