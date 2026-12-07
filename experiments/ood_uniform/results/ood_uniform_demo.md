# OOD-Uniform prototype results

Implements the unified diagnostic objects and decision bus from
`docs/manuscripts/OOD_Uniform_Notes.pdf` (Ruan, Dec 2026).

## A. PO audit identity

| kind | R_PO(0) | R_PO(τ̂) | ΔR_PO | R0−Rτ | overlap min ê |
|---|---|---|---|---|---|
| null | 0.476 | 0.473 | 0.003 | 0.003 | 0.386 |
| covariate | 11.387 | 11.412 | -0.026 | -0.026 | 0.010 |
| concept | 1.073 | 0.569 | 0.504 | 0.504 | 0.255 |
| mixed | 1.164 | 0.778 | 0.387 | 0.387 | 0.010 |

Identity check: ΔR_PO should match R_PO(0)−R_PO(τ̂) (notes §2, factor of two).

## B. PAI / explore traffic (MAE of Hájek μ̂ on shifted pool)

| policy | MAE | SE |
|---|---|---|
| uniform | 0.0725 | 0.0134 |
| pai_plain | 0.0859 | 0.0286 |
| pai_floor | 0.0379 | 0.0088 |
| pai_po_floor | 0.0760 | 0.0036 |

Uniform floor (notes §7.1) stabilizes IPW; PO features are optional covariates
for the residual-second-moment model — not a replacement for the estimand.

## C. Sampler tilt exposure (mechanical, not learning proof)

| λ | E_q[s] | max tilt e^{|λ|} | ESS |
|---|---|---|---|
| 0.00 | 0.849 | 1.00 | 1200.0 |
| 0.25 | 0.833 | 1.28 | 1194.9 |
| 0.50 | 0.815 | 1.65 | 1177.3 |
| 1.00 | 0.772 | 2.72 | 1093.7 |
| 2.00 | 0.663 | 7.39 | 746.9 |

Finite-diff dE_q[s]/dλ @0.5 = **-0.0763**;
 −Var_q(s) = **-0.0763** (notes §3 identity).

## D. Controller path (Detect → intensity → action)

| t | alarm | λ_t | action |
|---|---|---|---|
| 0 | False | 0.000 | exploit_model |
| 1 | False | 0.000 | exploit_model |
| 2 | False | 0.000 | exploit_model |
| 3 | False | 0.000 | exploit_model |
| 4 | True | 0.500 | exploit_model |
| 5 | True | 0.500 | exploit_model |
| 6 | True | 0.500 | exploit_model |
| 7 | True | 0.500 | exploit_model |
| 8 | False | 0.440 | exploit_model |
| 9 | False | 0.389 | exploit_model |
| 10 | True | 0.406 | exploit_model |
| 11 | False | 0.360 | exploit_model |

## Takeaway

1. Keep **diagnostic validity** (PO audit, overlap) separate from **decision value**.
2. Explore traffic needs a **uniform floor** for identifiable IPW audits.
3. Exponential tilt reduces high-s exposure mechanically; learning gain needs pilots.
4. ACE / HERO-2* sits on this bus: FSDS→Ω shares, explore π, HERO μ̂ on exploit lane.
