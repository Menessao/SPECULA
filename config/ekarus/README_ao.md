# Predictive-control studies of the ekarus pyramid loop: `ao_spectra.py`, `ao_control.py`

## A study in a few lines
```python
import ao_spectra as A, ao_control as C
sp = A.ekarus(n_sub=40, rmod=2.0, seeing=1.5)      # nominal spectra, 375 KL modes, K = 100 block
sp.save('spectra.fits')                             # A.ModalSpectra.load(...) later
loop = C.Loop(sp, fs=1000, delay=2, flux=100, ron=0.16, **C.budget(40, 2.0, 1.5))
Jb = loop.bound('siso')['J']                        # per-mode causal Wiener bound [nm^2]
Jm = loop.bound('mixed', 100)['J']                  # MIMO on the first 100 modes + SISO on the rest
ctrl = loop.optimize('iir2')                        # one IIR2 per mode, all modes in one batch
J = C.Loop(sp, 1000, 2, wind_scale=1.5, flux=100, ron=0.16, **C.budget(40, 2.0, 1.5)).cost(ctrl, gain=0.8)
sp2 = sp.regenerate(beta=3.5)                       # spatial changes need new spectra
res = C.sweep(sp, kinds=('leaky', 'iir2'), loop_kw=dict(fs=1000, **C.budget(40, 2.0, 1.5)),
              flux=[10, 100], wind_scale=[0.7, 1, 1.5])
```
`example_ekarus.py` runs the full example (spectra, three bounds, three controllers on all modes, robustness case,
J/J_bound table, run times, memory). `turbulence_spectra.ipynb` is the validation and plotting front-end.

## Files
| File | Content |
|---|---|
| `_backend.py` | the only place where the device is chosen (torch; GPU if present, else CPU). `AO_DEVICE`, `AO_DEV64` |
| `pyramid.py` | linear pyramid (modulation, field stop, SPECULA geometry and pupdata), phase and log-amplitude responses and their adjoints |
| `ao_spectra.py` | atmosphere, KL basis, line-integral engine, `ModalSpectra` (FITS), `compute`, `ekarus` |
| `ao_control.py` | `Loop`, bounds, plant, `optimize`, `cost`, `sweep`, `budget` (error-budget products) |
| `wiener_bound.py`, `sd_model.py`, `README_sensitivity.md` | references (unchanged) |
| `tests/` | validation: `pytest tests` (tests 1-6, about 3 min on one GPU); `tests/wiener_bound_verify.py` (test 7, brute-force script, ~10 min) |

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
- Not modelled: chromatism, boiling, the noise of the flux normalisation, EMCCD excess noise.

## MIMO resolution (convergence test, ekarus 40x40 rMod 2, 50 modes, fs = 1 kHz)
| block step | MIMO grid | MIMO total [nm^2] |
|---|---|---|
| 3.4 Hz | 2^15 | 151.6 |
| 0.40 Hz | 2^15 | 143.8 |
| 0.12 Hz | 2^15 | 144.7 |
| 0.045 Hz (= per-mode grid) | 2^13 / 2^14 / 2^15 / 2^16 | 336 / 150.6 / 141.4 / 140.9 |
SISO on the same modes: 249.7. Two findings:
1. The MIMO bound needs the Wilson grid to span about 32 s (2^15 at 1 kHz). With a coarser grid the long tip/tilt
   memory (L0 / v_min ~ 5 s) wraps on the circle, no exact causal factor exists, and the bound is wrong by up to
   2x even though the scalar cepstral SISO bound is still within 2 %. The SISO fine-minus-coarse correction therefore
   does NOT repair a coarse MIMO grid; it is kept only for the block-diagonal interpolation (< 1 %).
2. The cross spectra need a block step of about 0.4 Hz or finer (2 % level). A 375 x 375 block at 0.2 Hz would take
   ~25 GB, so the default block is K = 100 at 0.2 Hz (2.6 GB); larger K is possible (`n_block`, memory 24 K^2
   nu_max / dnu_block bytes) and runs the Wilson factorisation on the CPU when it does not fit the GPU.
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

## Optimiser
All modes and 20 starts (sd_model's defaults, resonant and random) in one batch, damped Newton with exact per-element
Hessians (autograd) on a stable-pole parametrisation (complex pair: radius / angle; real pair: tanh), closed-loop
stability by an exact Schur-Cohn test (infeasible steps rejected), |S| <= `sens_max_db` (default 20 dB) as a stiff
penalty. Coarse grid 2^12, warm start from the neighbouring modes, polish on the loop grid. On the cases of
`README_sensitivity.md` it equals the Nelder-Mead reference (IIR2 1.0783 / 1.0101 / 1.0065, leaky 1.322 / 5.385 /
1.144, IIR3 1.017) in 1-8 s per case. The Nelder-Mead path stays in `sd_model.py`.

## Tests (`tests/`)
1. `test_engine.py`: Conan 1995 slopes (-2/3, -17/3, +2, -17/3), Plantet 2022 zeros, Noll tip variance (0.2 %);
   r0, wind and speed spread applied in `Loop` = recomputed spectra (3e-7).
2. `test_sign.py`: cross-spectrum sign by a frozen-flow time-domain simulation.
3-4. `test_bounds.py`: SISO bound = `sd_model` (1e-15) and `wiener_bound.py` (3e-5), J(F_opt) = bound, exact plant with
   DM and fractional delay; MIMO decoupled = SISO, coupled <= SISO, delayed copy = direct Wilson (2e-5).
5. `test_optim.py`: batched optimiser <= 1.001 x Nelder-Mead.
7. `tests/wiener_bound_verify.py` (reference brute-force FIR, `wiener_bound.py` unchanged): ratios 0.99-1.01 as before.
