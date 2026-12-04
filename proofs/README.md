# Machine-checked properties of the GPU encoder & core codec

Proofs for [`shaders/zcvid_encode.hlsl`](../shaders/zcvid_encode.hlsl) and core codec algebra.
Research mathematics, greedy fixed-point formalizations, Sections IX–XIII Lean 4 modules (`48` modules total), and combinatorial optimization tools have moved to the standalone [`zcmath`](../../zcmath) repository (split at `82cc51d`, verified at `9e21d6d`).

| File | Tool | What is proved |
| :--- | :--- | :--- |
| `lean4/ZcvidCore.lean` | Lean 4.36.0 | Bitstream / inverse codec core arithmetic & clamping invariants |
| `lean4/ZcvidCLADM.lean` | Lean 4.36.0 | Causal linear ADM predictor bounds |
| `lean4/ZcvidDCT8Circuit.lean` | Lean 4.36.0 | Factored 12-mul 8x8 HEVC DCT8 circuit equivalence |
| `lean4/ZcvidGalois2D.lean` | Lean 4.36.0 | 2D causal Galois transform orthogonality & invertibility |
| `lean4/ZcvidTropicalSimplicial.lean` | Lean 4.36.0 | Tropical `(min, +)` semiring associativity for Blelloch RDO |
| `lean4/ZcvidHahnWeil.lean` | Lean 4.36.0 | Causal surgery associativity (`Surg w=1`) & budget/join-semilattice lemmas |
| `tq_budget_scan.dfy` | Dafny 4.11 | Legacy 2-tier budget scan sequential equivalence (`A(k) < H`, `H + M <= L`, `L > 0`) |
| `dafny/cl_adm_pdq.dfy` | Dafny 4.11 | Closed-loop ADM & predictive dequantizer invariants |
| `dafny/rans_emitter_headroom.dfy` | Dafny 4.11 | 4-way interleaved rANS emitter headroom invariants |
| `encode_checks_z3.py` | Z3 4.x (Python) | Symbolic prefix sums (`GroupExclusive64`, `ScanGroups`), `EncodePair` bounds, 4-tap QPel & 4x4 core 32-bit overflow limits (`14/14 PASS`) |
| `z3/cl_adm_pdq_z3.py` | Z3 4.x (Python) | Closed-loop ADM / PDQ arithmetic SMT checks |
| `z3/rans_tables_and_headroom_z3.py` | Z3 4.x (Python) | rANS CDF table & headroom SMT checks |

```bash
make test-lean                 # verifies all 6 codec Lean 4.36.0 modules (0 Mathlib deps, 0 sorryAx)
python proofs/encode_checks_z3.py
```
