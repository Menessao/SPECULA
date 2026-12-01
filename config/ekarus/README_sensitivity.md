# Controller sensitivity study: ExAO, single mode, sampled-data model

## Model (`sd_model.py`)
- Sampled-data loop, consistent with `wiener_bound.py`: the WFS averages over the frame (sinc² folding), the command is held (ZOH), latency is 1 frame (2-frame delay, the WFS sees z⁻²), the DM is ideal, and the cost is the variance of the continuous residual.
- Turbulence: frozen-flow von Kármán line integral for Zernike radial order n (azimuthally averaged), following Conan et al. (1995). Options: layers, boiling (isotropic velocity dispersion σ_V/V), knee broadening (log-normal speed spread σ_lnV), L0, and a Fresnel filter.
- Aliasing: flat up to f_a = V/(2d), then f^β with β = −17/3 by default. It can be blended with a "shoulder" shape that vanishes at DC.
- Causal Wiener bound: cepstral spectral factorisation.
- Controllers: any controller C(z) is scored with the same cost, through F = C/(1 + C·P_d). Stability is checked from the exact roots of the characteristic polynomial, with a guard requiring a sensitivity peak below 23 dB.
- Optimiser: IIR2 (full 2nd order) and leaky integrator, multi-start Nelder–Mead. IIR2 also gets resonant starts and a second pass seeded with the optima found elsewhere in the study.
- Final values are evaluated on a 2¹⁶-point grid. The bound needs this when the PSD is very peaked.

## Checks
- The bound agrees with `wiener_bound.py` to 1e-4 relative, and J(F_opt) equals the bound.
- An oversampled time-domain simulation (leaky integrator, n = 45) agrees with the model cost within 0.7%.
- Every controller is ≥ 1.0009× the bound across all studies.
- The modal knees fall within 15% of 0.3(n+1)V/D.

## System
D = 8 m, V = 20 m/s, L0 = 25 m, fs = 2 kHz, 40×40 sub-apertures (aliasing knee ≈ 50 Hz).

| Case | n | σ²_T : σ²_A : σ²_N |
|---|---|---|
| Low order | 2 | 1 : 0.01 : 0.01 |
| Low order, bright star (end-to-end KL mode 10 ratios) | 2 | 1 : 5.2e-6 : 1.7e-6 |
| High order | 45 | 1 : 0.35 : 0.25 |

## Results: J / J_Wiener at nominal and worst case of each test

| | Low, 1:0.01:0.01 | Low, bright star | High order |
|---|---|---|---|
| IIR2 at nominal | 1.078 | 1.010 | 1.007 |
| Leaky integrator at nominal | 1.32 | 5.4 | 1.14 |
| IIR2 re-optimized, worst over all tests | 1.10 | 1.07 | 1.05 |
| IIR2 fixed, wind ±50% | 1.41 / 1.45 | 1.05 / 1.06 | 1.17 / 1.19 |
| IIR2 fixed, OG −50% (compensated / uncompensated) | 1.21 / 1.33 | 1.04 / 1.09 | 1.45 / 1.05 |
| IIR2 fixed, second layer V₂/V₁ = 4 (50% power) | 5.9 | 2.2 | 1.60 |
| IIR2 fixed, boiling 0.5 / knee broadening 0.5 | 1.22 / 1.21 | 1.04 / 1.06 | 1.08 / 1.06 |
| IIR2 fixed, aliasing knee / slope / shape mismatch | ≤ 1.12 / 1.08 / 1.19 | ≤ 1.13 / 1.12 / 1.05 | ≤ 1.05 / 1.04 / 1.06 |

## Findings
- A full feedback IIR2 is within about 1% of the bound at high SNR and within about 8% at low SNR. For n = 2 at low SNR, its optimum has a complex pole pair near z = 1 (a resonance at about 1.7 Hz), which shows up as a notch in the RTF. One extra pole (IIR3) brings it to 1.017×. A 2nd-order filter on POL measurements reaches 1.07×.
- The leaky integrator is 5.4× the bound for a bright-star low-order mode, matching the end-to-end result (5.9×). Its optimal gain sits at the stability edge, so with uncompensated OG it goes unstable at +20%.
- Fixed tuning is the weak point, not the IIR2 structure: the re-optimized IIR2 always stays within 1.10×. The fixed IIR2 is most sensitive to changes in the temporal spectrum (wind speed, a faster second layer, boiling). The low-SNR low-order case, where the resonance is narrow, is the worst.
- Seeing, noise level, L0 and the aliasing model barely matter for the fixed IIR2.
- Compensated OG loss hurts the high-order mode (1.45× at −50%), because aliasing and noise grow 4×.
