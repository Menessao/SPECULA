# Semi-analytical error budget of a pyramid loop (shared): `ao_spectra.py`, `ao_control.py`

Instrument-free modules shared by the instrument folders: `config/ekarus` (`ekarus_setup.py`: paths, basis, `ekarus()`,
`budget()`) and `config/lbt_eb` (`lbt_setup.py`). An instrument script imports its setup module first, which puts this
folder on `sys.path`. Examples and validation numbers below are on the ekarus case.

## A study in a few lines
```python
import ekarus_setup as EK                 # from config/ekarus: puts config/saeb_core on the path
import ao_spectra as A, ao_control as C
sp = EK.ekarus(n_sub=40, rmod=2.0, seeing=1.5, n_block=200)   # nominal spectra, 350 KL modes, 200 x 200 block
sp.save('spectra.fits')                                      # A.ModalSpectra.load(...) later
loop = C.Loop(sp, fs=1000, delay=2, flux=100, ron=0.16, **EK.budget(40, 2.0, 1.5))
b = loop.bound('siso')                     # b['rms']: per-mode residual [nm], b['total']: total [nm rms]
m = loop.bound('mixed', 200)               # MIMO on the first 200 modes + SISO on the rest
iir2 = loop.optimize('iir2')               # one feedback IIR2 per mode, each on its own cost (batched)
var2 = loop.optimize_fir('var', 2)         # VAR(2) on the POL measurements of the first 200 modes
print(b['total'], m['total'], iir2.total, var2.total)                          # nm rms
J = C.Loop(sp, 1000, 2, wind_scale=1.5, flux=100, ron=0.16, **EK.budget(40, 2.0, 1.5)).cost(iir2, gain=0.8)
print(C.rms(J))                            # cost() returns per-mode variances [nm^2]; C.rms -> total nm
sp2 = sp.regenerate(beta=3.5)              # spatial changes need new spectra
res = C.sweep(sp, kinds=('leaky', 'iir2'), loop_kw=dict(fs=1000, **EK.budget(40, 2.0, 1.5)),
              flux=[10, 100], wind_scale=[0.7, 1, 1.5])
```
Residuals are reported in nm rms: `rms` per mode and `total` (square root of the sum of the per-mode
variances). The per-mode variances `J` [nm^2] are kept because they add up over modes.
`config/ekarus/turbulence_spectra.ipynb` is the validation and plotting front-end.

## Files
| File | Content |
|---|---|
| `_backend.py` | the only place where the device is chosen (torch; GPU if present, else CPU). `AO_DEVICE`, `AO_DEV64` |
| `pyramid.py` | linear pyramid (modulation, field stop, SPECULA geometry and pupdata), phase and log-amplitude responses and their adjoints |
| `ao_spectra.py` | atmosphere, KL basis, line-integral engine, `ModalSpectra` (FITS), `compute` (atm, pyramid and basis always given) |
| `ao_control.py` | `Loop`, bounds, plant, `optimize` (leaky / IIR), `optimize_fir` (AR / VAR), `cost`, `sweep`, `rms` |
| `loop_levels.py`, `loop_phase.py`, `fine_atmo.py` | optical gains around the residual of SPECULA closed loops (see below) |
| `og_pca.py` | check (`check`) and PCA figures of the calibrated optical gains |
| `eb_figures.py` | error-term and best-setting figures of the budgets, for one sampling or with the best sampling at every flux |
| `run_all.sh` | all the budgets, detached: LBT dx then ekarus on GPU 0, LBT sx on GPU 1 |
| `sampling.py` | warning when the pupil grid samples r0 below Nyquist |
| `wiener_bound.py`, `sd_model.py` | references (unchanged) |
| `tests/` | validation on the ekarus products: `pytest tests` (tests 1-6, about 3 min on one GPU); `tests/wiener_bound_verify.py` (test 7, brute-force script, ~10 min) |

In `config/ekarus` (instrument-specific): `ekarus_setup.py` (`ekarus()`, `budget()`, `load_basis()`, `ROOT`, `YML`),
`alias_nonlinear.py` and `aliasing_spectra.ipynb` (E2E reference of the aliasing spectra), `controllers/`,
`eb_ekarus.py`, the SAEB deck scripts.

## Optical gains of the budgets (since 2026-12-25)
- Levels (`levels.CALIB_LEVELS`): perfect correction + four fluxes. A level `e<flux>` is a 7 s SPECULA loop with the leaky integrator of the
  budget (|S| <= 6 dB) for every sampling, rMod and seeing; the interaction matrix is measured around 69 of its residual phases. The
  a-priori levels (`GRID_LEVELS`) only give the first design of those loops.
- Lookup: ln OG is linear in the mode-weighted residual sum (j / N) sigma_j^2 between two levels. At the same total residual the OG depends on
  the controller (0.31-0.56 at ~385 nm, LBT 40x40, rMod 3, 1.0"); with the weighted one the error of the lookup is 0.6 % rms
  (total residual: 15 %), tested on that case only (`lbt_eb/og_controllers.py`). Extrapolation is not reliable (up to 24 %).
- Pokes (`loop_phase.poke_patterns`): the first 24 modes one at a time, the others together with orthogonal signs, 64 patterns per phase:
  7x fewer steps at 600 modes. Against one mode at a time on the same phases: 0.5-0.6 % rms (2 % max) at rMod 2-3, 2.5 % rms (17 % max,
  0.01 absolute) at rMod 0, 1.3", 0.01 e-, where the OG is 0.15. The calibration of 2026-12-25 used one mode at a time.
- rMod 0 is not in the grid of the budgets (user, 2026-12-25): its closed loops leave far more than the budget (LBT dx 40x40, 1.0", 10
  phot/ms/subap, leaky with the production OG: 136 nm in band instead of 80; at rMod 2 87 instead of 82). Cause open, probably the
  saturation of the unmodulated pyramid. Its optical gains stay calibrated. The ekarus grid starts at rMod 3 (user, 2026-12-26), the LBT one at 2.

## Conventions
- OPD in nm; KL modes 1 nm rms each (coefficient = pupil mean of map x phase); r0 at 500 nm along the line of
  sight; spectra two-sided densities in nm^2/Hz stored on nu >= 0 (S(-nu) = conj S(nu)); noise in nm^2 per frame.
- Cross spectra: E[x(t+tau) y(t)] = int S_xy(nu) exp(+2 i pi nu tau) dnu (= `wiener_bound.py`; the old notebook used the
  conjugate). `S['pa']` = S_phi,a. Proven by `tests/test_sign.py` (frozen-flow simulation, odd-part correlation +0.995).
- Geometry: arrays [row, col] = [y, x]; wind direction theta from +x towards +y; the layer moves towards theta.
- Loop: frame-averaging WFS, ZOH, total delay Delta = 1 + tau_c frames (SPECULA `Integrator.delay` + 1), DM ideal or
  2nd order `(f_res, zeta)` in both the bound and the exact rational plant P_d(z); cost = variance of the continuous residual.
- FITS: real HDUs; complex arrays as `_RE`/`_IM` HDUs; all generating parameters as JSON in the primary header (`PARAMS`).

## Physics and assumptions
- Frozen flow per layer with the real speeds and directions; layers sharing (direction, L0, beta) and without
  scintillation share one projection G(q) (ekarus: 10 layers -> 9 projections).
- Optional per-layer beta and L0: W ~ (f^2 + L0^-2)^(-beta/2), normalised to the von Karman piston-removed variance of
  the layer, so beta changes the shape only (L0 is physical and changes the power).
- Spatial frequencies are limited to the pupil grid (|fx|, |fy| < 1/(2 dx), as in the e2e), so all spectra are exactly
  zero above sqrt(2) fmax v_max: wind scaling and speed spread never need extrapolation (no x2 margin is stored).
- Pyramid: linear model with SPECULA's geometry (FFT size, field stop 8.8", pupil separation, modulation steps, tip on a
  pixel corner) and its pupdata valid pixels; signals normalised by the frame flux (as PyrSlopec with
  `slopes_from_intensity`). Model IM vs SPECULA IM: correlation 1.000, amplitude 0.99-1.00 for rMod 0, 1, 2 (all modes).
- Aliasing: a_j = (measurement map - KL map) . phi with R = pinv(model IM over the M controlled modes); unit optical gain.
- Scintillation (optional, Rytov): per layer cos / sin(pi lambda h f^2) at lambda_wfs; chi-error through the amplitude
  adjoint; warning above a scintillation index of 0.3. The K x K block stores a + e (total measurement error).
- Optical gain (`Loop(og=...)`): m = og (c + a) + R n. The loop works in phase units: aliasing is og-free, the noise is
  divided by og^2; an e2e aliasing variance (`alias_var`, which measures og a) is divided by og^2. `cost(gain=)` is the
  OG error (true / design). At ekarus 40x40, rMod 2, 1.5": s_j = e2e / (og^2 model) ~ 1.1-1.2 for low and ~1.0 for high
  modes, i.e. the model aliasing agrees with the e2e within 10-20 % under this assumption.
- r0 scales turbulence and aliasing by r0^(-5/3): r0 never changes the aliasing shape or the aliasing/turbulence ratio.
- Noise per signal: photon / flux + ron / flux^2 (photon = mean normalised intensity per signal, `*_slopes_null.fits`;
  flux = detected photons per valid pixel per frame; ron = read-noise VARIANCE), propagated with the e2e reconstructor.
- Speed spread: one log-normal factor shared by all layers (Gauss-Hermite mixture of stretched copies).
- ASSUMPTION: modal crosstalk (off-diagonal terms of R IM around the residual phase) is left out of the budget. Checked with
  SPECULA closed loops (`lbt_eb/e2e_crosstalk.py`; LBT dx, rMod 3, leaky, 1 e-/ms/subap, 40x40 / 20x20 / 10x10 at 0.7, 1.0,
  1.3"): alone it is 20-35 % of the in-band residual, and the budget without
  it is within 3 % of the simulated in-band residual (-1.7 to +2.7 %). Added in quadrature: +0.6 to +7.1 %. Not checked at
  other fluxes, modulations or controllers.
- Known differences of the single terms in the same runs (they partly compensate in the total):
  - aliasing 1-7 % too high at 20x20 and 10x10 (-3 to +9 % at 40x40, where it is small): the calibrated rms is right
    (within 4 %), but all of it gets the spectrum of the linear model, while the simulated aliasing has a tail at higher
    frequencies that the loop does not follow. Not an optical gain effect;
  - with the a-priori OG levels used until 2026-12-24 the optical gain was 3-18 % too low (in-loop probe and poke agree within 2 %) and hid
    the missing crosstalk: with the measured OG the in-band budget falls 2-8 % below the simulation at 20x20 and 40x40. The levels now
    come from closed loops, so the crosstalk assumption has to be checked again (open);
  - the regression of the measurement on the residual (`analyse` in e2e_crosstalk.py) is biased LOW in closed loop, because the residual
    reacts to the past measurement errors: do not use it as the OG. Its split into lag / crosstalk inherits the bias.
- Not modelled: chromatism, boiling, the noise of the flux normalisation, EMCCD excess noise.

## MIMO resolution (convergence test, ekarus 40x40 rMod 2, 50 modes, fs = 1 kHz)
| block step | MIMO grid | MIMO total [nm rms] |
|---|---|---|
| 3.4 Hz | 2^15 | 12.31 |
| 0.40 Hz | 2^15 | 11.99 |
| 0.12 Hz | 2^15 | 12.03 |
| 0.045 Hz (= per-mode grid) | 2^13 / 2^14 / 2^15 / 2^16 | 18.33 / 12.27 / 11.89 / 11.87 |
SISO on the same modes: 15.80 nm. Two findings:
1. The MIMO bound needs the Wilson grid to span about 32 s (2^15 at 1 kHz). With a coarser grid the long tip/tilt
   memory (L0 / v_min ~ 5 s) wraps on the circle, no exact causal factor exists, and the bound is wrong by up to
   2x in variance even though the scalar cepstral SISO bound is still within 2 %. The SISO fine-minus-coarse
   correction therefore does NOT repair a coarse MIMO grid; it is kept only for the block-diagonal interpolation (< 1 %).
2. The cross spectra need a block step of about 0.4 Hz or finer (1 % in rms). The default block step is 0.2 Hz;
   block memory is 24 K^2 nu_max / dnu_block bytes: K = 100: 2.6 GB, K = 200: 10 GB (16 GB GPU peak while computing,
   ~2 min to save/load the FITS). The Wilson arrays (4 x K^2 x 2^14 complex64: 10 GB at K = 200) stay on the GPU
   when they fit, else in host RAM with the work streamed through the GPU in frequency chunks.
Each channel is whitened by its scalar minimum-phase factor before the Wilson iteration (exact; needed because S_p
spans 8 decades between tip/tilt and the noise floor).

## Precision
- MIMO (Wilson, K x K): complex64 by default (`bound(..., single=False)` for complex128), lags and J accumulated in
  float64. Versus double, ekarus 50 modes: total 1e-3, per mode < 2e-3; K = 100 at 2^15: 5 s and 11 GB on one GPU
  (double does not fit in 24 GB and is ~30x slower on Turing fp64 / on the CPU).
- SISO bound, folded spectra, controller cost and optimiser: float64. J = var_phi + <|F|^2 S_p> - 2 Re<F Xi> cancels
  by var_phi / J up to 1e4 (tip/tilt), and float32 errs by up to 3e-3 there; these arrays are small anyway.
- Line integrals (engine), pyramid maps: float32 / complex64 in the engine (exact modal variances to < 0.1 %),
  complex128 in the pyramid model.

## AR / VAR filters on the pseudo-open-loop measurements (`optimize_fir`)
u_o(t) = sum_{l=0..p} sum_i F_l[o, i] p_i(t - l): order p, p + 1 lags, on the POL measurements p (residual
measurement + P_d u). The cost is the same J(F) as the bounds, quadratic in the taps, so the optimum is the solution
of the normal equations built from the lag moments <Gamma S_p e^{2 i pi w d}> and <Xi e^{-2 i pi w l}> of the model
spectra (no iteration, no local minima). `'ar'`: each mode uses only its own measurements (all modes, fine per-mode
spectra). `'var'`: each of the first K block modes uses the measurements of all K modes (`n_inputs=None`, default) or
of itself and n - 1 other modes (`n_inputs=n`) chosen by greedy forward selection on J itself (`select_inputs`):
starting from AR, each step adds the input with the largest exact variance reduction given the inputs already chosen
(Schur complement of the normal equations; for Gaussian signals the conditional Granger gain). Unlike a threshold on
the cross-spectra this accounts for the mode's own past, for redundancy between inputs and for the loop weighting
(noise, delay, DM); `min_gain` stops adding inputs to a mode below a relative gain, so n varies per mode;
AR on the remaining modes; the VAR diagonal gets the same AR(fine) - AR(block) correction as the MIMO bound.
For long orders AR -> SISO bound and VAR -> MIMO bound (tested). In feedback the filter is C = (I - P_d F)^-1 F,
a matrix IIR (P_d is the same scalar for every mode); an RTC can also run F directly on the POL measurements.
`min_gain` is relative to the MEAN AR variance of the modes: one absolute threshold for all the modes, so an input
is kept wherever it reduces the total variance by more than min_gain x the mean mode variance (a threshold relative
to each mode's own AR variance stops tip/tilt early, where 2 % is a much larger absolute loss than on mode 100).
FIR moments use an 8 s folding grid (2^13 at 1 kHz: = 2^15 to 1e-5) and tolerate a coarse block (0.8 Hz: 1.5e-3
per mode, same picks), so a 375 x 375 block at 0.8 Hz (`n_block=375, dnu_block=0.8`, 9 GB, 43 s, 21 GB GPU peak)
gives VAR on all the modes.
ekarus nominal case, VAR(2) on all 375 modes (`controllers/var_selection_ekarus.py`, with the 375-mode budget used until
2026-12-22; the script now runs on the 350-mode products): AR 33.12, full VAR 24.24 nm (full VAR on
the 200 block only: 27.55); own + <= 20 with the 2 % stop (0.059 nm^2): 28.95 nm with 4.4 inputs per mode on
average (per-mode relative 2 % stop: 29.14 nm with about the same number of inputs); own + 20 without stop:
26.55 nm. The inputs go to the low orders (modes 1-10: 11.9 on average, tip/tilt at the limit of 20; 301-375: 0.4).
82 % of the first picks have |delta m| = 1, the derivative coupling expected for frozen flow.
No sensitivity constraint is applied, and `cost()` of an AR / VAR filter is implemented for gain = 1 only (a gain
error changes the POL reconstruction).

## Optimiser
All modes and 20 starts (sd_model's defaults, resonant and random) in one batch, damped Newton with exact per-element
Hessians (autograd; converged elements are dropped) on a stable-pole parametrisation (complex pair: radius / angle; real pair: tanh), closed-loop
stability by an exact Schur-Cohn test (infeasible steps rejected), |S| <= `sens_max_db` (default 20 dB) as a stiff
penalty. Coarse grid 2^12, warm start from the neighbouring modes, polish on the loop grid. On the cases of
`README_sensitivity.md` it equals the Nelder-Mead reference (IIR2 1.0783 / 1.0101 / 1.0065, leaky 1.322 / 5.385 /
1.144, IIR3 1.017) in 1-8 s per case. The Nelder-Mead path stays in `sd_model.py`.

## Tests (`tests/`)
1. `test_engine.py`: Conan 1995 slopes (-2/3, -17/3, +2, -17/3), Plantet 2022 zeros, Noll tip variance (0.2 %);
   r0, wind and speed spread applied in `Loop` = recomputed spectra (3e-7).
2. `test_sign.py`: cross-spectrum sign by a frozen-flow time-domain simulation.
3-4. `test_bounds.py`: SISO bound = `sd_model` (1e-15) and `wiener_bound.py` (3e-5), J(F_opt) = bound, exact plant with
   DM and fractional delay; MIMO decoupled = SISO, coupled <= SISO, delayed copy = direct Wilson (2e-5);
   AR / VAR: AR(60) = SISO bound, VAR(60) = MIMO bound, VAR <= AR, cost() = design value; greedy selection with
   all the modes allowed = full VAR, with one input = AR, its gains add up to the fitted J.
5. `test_optim.py`: batched optimiser <= 1.001 x Nelder-Mead.
7. `tests/wiener_bound_verify.py` (reference brute-force FIR, `wiener_bound.py` unchanged): ratios 0.99-1.01 as before.
