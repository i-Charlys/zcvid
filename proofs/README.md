# Machine-checked properties of the GPU encoder

Proofs for `shaders/zcvid_encode.hlsl`. Each one covers code that the
tests in `tests/` only sample.

| File | Tool | What is proved |
| :--- | :--- | :--- |
| `tq_budget_scan.dfy` | Dafny 4.11 | The transform budget computed with prefix sums (`CSIntraTCount`, `CSTqMid`, `CSIntraT`, `CSTqFinal`) takes exactly the decisions, offsets and total of the sequential rule, for every sequence of blocks. |
| `encode_checks_z3.py` | Z3 4.x (Python) | The groupshared scans compute prefix sums. The 4-px refresh test the odd pair recomputes matches the old loop's `skip_pair`. The filters and the 4x4 transform never overflow 32 bits. |

```
Dafny verify proofs/tq_budget_scan.dfy
python proofs/encode_checks_z3.py   # needs the z3-solver package
```

## What the proofs found

- **Budget scan.** Dafny needed two preconditions, and the encoder meets both:
  - `H + M <= L`: a block wants at most M = 96 words, H is cap / 2 and L is cap − 96, so the cap must be ≥ 384.
  - `L > 0`.
  
  Without the first, a block accepted under the first rule can carry the sum past L without being recorded as the crossing. Without the second, the sum starts at the limit. In both cases the total would count refused words. The hard cap is never below 1024 words.
- **Partner decision.** The equivalence holds only for pair indices below `num_px + 20`. Beyond that, `il + 2` wraps to 0 in 32 bits. The shader never gets there, because the block index stays below `eff_blocks`.
- **Overflow.** The largest intermediates are far from the 32-bit limit:
  - filter accumulator: 1,340,288;
  - quantiser product: 123,118,462 (5.7 % of `INT_MAX`);
  - inverse transform: 23,190,752.

## Abstractions in the Z3 checks

- **Partner decision.** Pixel coordinates use an uninterpreted quotient and remainder, constrained only by `remainder < width`. The frame size is a free value. Since this over-approximates real division, "no counterexample" holds for the real code.
- **Scans.** They are executed symbolically: each value is its vector of coefficients over the inputs. This is exact, because the scans only add.

## Greedy fixed-point research

`matroid_greedy_fixed_points.tex` states the real fixed-point results and
their scope. `lean4/` contains the formal proofs. Rebuild the 38 research
modules with Lean 4.36.0 and pinned Mathlib, then run the fifteen exact rational
experiments with:

```
python proofs/verify_greedy_research.py
```

The latest graph theorem characterizes universal uniqueness near zero
for any prescribed real positive-semidefinite matrix direction: its rows
must coincide at the ends of every edge. Matrix entries may be negative.
`ZcvidGraphMatrixUniqueness.lean` proves the equivalence and sufficiency
at every scale with absolute row sums below one, for every signed input.
`ZcvidGraphPsdMultiplicity.lean` proves that an unequal-row edge yields
two solutions for some positive input at every sufficiently small scale.
The finite rational Gram-matrix checks are in `check_psd_uniqueness.py`.

For the three-vertex path, `ZcvidPathMatrixUniqueness.lean` also gives a
single-scale classification for every real symmetric row-contractive
matrix by four rational coefficient identities. Under positive
semidefiniteness these reduce to a constant matrix. A symmetric indefinite
contractive counterexample shows why the PSD assumption matters. Its
branches and threshold arguments are in `ZcvidPathMatrixBranches.lean`
and `ZcvidPathMatrixThresholds.lean`; exact finite checks are in
`check_path_matrix_uniqueness.py`.

`ZcvidSpectralUniqueness.lean` strengthens support-constant uniqueness
from the row bound to positive definiteness of `I-M` and gives the
general PSD direction classification over all such spectral scales.
`ZcvidPathSpectralUniqueness.lean` extends the fixed-scale PSD path
classification to `0 <= M < I`. Exact rational spectral tests, including
matrices beyond the row bound, are in `check_spectral_uniqueness.py`.

At a single fixed spectral scale `0 <= M < I`, `ZcvidUniversalPairMultiplicity.lean`
proves that any unequal-row pair of universal vertices forces two positive-input
fixed points, yielding the complete signed/positive classification on every
complete graph `K_n`. `ZcvidStarSpectralUniqueness.lean` extends the single-scale
PSD classification from `P_3` to every star graph `K_{1,m}` under arbitrary
tie-breaking orders (`M = k * 1 * 1^T`, `0 <= k < 1/|V|`). Exact rational tests
on `K_n`, non-complete graphs with unequal universal pairs, and arbitrary stars
are in `check_fixed_scale_families.py`.

In the positive rank-one case, the condition reduces to equal direction
weights at the ends of every edge. This condition also guarantees
uniqueness for all signed inputs at every scale with spectral norm below
one. An unequal edge gives two fixed points for some positive input at
arbitrarily small scales. The three companion modules are
`ZcvidGraphUniqueness.lean`, `ZcvidRankOneMultiplicity.lean`, and
`ZcvidGraphBistability.lean`; `check_universal_uniqueness.py` independently
checks small rational instances by exhaustive support enumeration.

`ZcvidPathMultiplicityPhase.lean` also proves that stronger feedback on
a three-vertex path can enforce at most one solution for every positive
input while leaving some positive inputs without any solution. This
prevents extrapolating small-scale multiplicity to every spectral scale.

The mathematical reduction proving hardness of universal existence is
formalized, while the binary runtime and classical NP-completeness
arguments are written in the manuscript. Bibliographic novelty and a
revolutionary advance have not been established.
