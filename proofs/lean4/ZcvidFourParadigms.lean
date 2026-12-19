/-
  ZcvidFourParadigms.lean
  Pure Lean 4 Core formal verification (0 Mathlib, 0 sorry, 0 axioms) for the
  core algebraic invariants of the 4 zero-float zcvid compression paradigms:
    1. zcvid_causal_vm.h   — Exact modular byte-delta invertibility & clamp bounds
    2. zcvid_ot_warp.h     — Monotonicity of integer piecewise-linear knot interp
    3. zcvid_rateless_iv.h — Exact integer S-transform invertibility & strict
                             dyadic interval contraction (lo < hi => strictly smaller)
    4. zcvid_st_grammar.h  — Exact digram rule expansion round-trip & length bound
-/

namespace ZcvidFourParadigms

/-! ## 1. Causal Operator Bytecode VM (`zcvid_causal_vm.h`) -/

/-- Exact modular byte delta invertibility: decoding `curr - state` over `UInt8`
    always recovers `curr` bit-for-bit. -/
theorem cvm_delta_roundtrip (s c : UInt8) : s + (c - s) = c := by
  rw [UInt8.add_comm, UInt8.sub_add_cancel]

/-- Clamp matches `[0, 255]` bounds unconditionally. -/
def clampU8 (x : Int) : Int :=
  if x < 0 then 0 else if x > 255 then 255 else x

theorem cvm_clamp_bounds (x : Int) : 0 ≤ clampU8 x ∧ clampU8 x ≤ 255 := by
  unfold clampU8
  split
  · omega
  · split <;> omega

/-- Scroll coordinate bijection: `(x - dx) + dx = x` over `Int`. -/
theorem cvm_scroll_coord_inv (x dx : Int) : (x - dx) + dx = x := by
  omega

/-! ## 2. 1D Integer Optimal Transport Warp (`zcvid_ot_warp.h`) -/

/-- Integer linear interpolation between monotone knots `y0 ≤ y1` stays within
    `[y0, y1]` for every `t` in `[0, span]` (`span > 0`). -/
theorem ot_interp_in_range (y0 y1 t span : Int)
    (hmono : y0 ≤ y1) (ht0 : 0 ≤ t) (ht1 : t ≤ span) (hspan : 0 < span) :
    y0 ≤ y0 + ((y1 - y0) * t) / span ∧ y0 + ((y1 - y0) * t) / span ≤ y1 := by
  have hdiff : 0 ≤ y1 - y0 := by omega
  have hnum0 : 0 ≤ (y1 - y0) * t := Int.mul_nonneg hdiff ht0
  have hnum1 : (y1 - y0) * t ≤ (y1 - y0) * span :=
    Int.mul_le_mul_of_nonneg_left ht1 hdiff
  have hq0 : 0 ≤ ((y1 - y0) * t) / span := Int.ediv_nonneg hnum0 (by omega)
  have hq1 : ((y1 - y0) * t) / span ≤ y1 - y0 := by
    have := Int.ediv_le_ediv hspan hnum1
    rw [Int.mul_ediv_cancel (y1 - y0) (by omega)] at this
    exact this
  omega

/-- Monotonicity of integer linear interpolation along a single segment:
    `t1 ≤ t2` and `y0 ≤ y1` implies `interp(t1) ≤ interp(t2)`. -/
theorem ot_interp_monotone (y0 y1 t1 t2 span : Int)
    (hmono : y0 ≤ y1) (ht : t1 ≤ t2) (hspan : 0 < span) :
    y0 + ((y1 - y0) * t1) / span ≤ y0 + ((y1 - y0) * t2) / span := by
  have hdiff : 0 ≤ y1 - y0 := by omega
  have hnum : (y1 - y0) * t1 ≤ (y1 - y0) * t2 :=
    Int.mul_le_mul_of_nonneg_left ht hdiff
  have hq := Int.ediv_le_ediv hspan hnum
  omega

/-! ## 3. Rateless Interval-Shrinking Coding (`zcvid_rateless_iv.h`) -/

/-- Exact integer S-transform forward step (identical to `zcvid_riv_lift_1d_fwd`). -/
def sTransformFwd (a b : Int) : Int × Int :=
  let d := b - a
  let l := a + d.fdiv 2
  (l, d)

/-- Exact integer S-transform inverse step (identical to `zcvid_riv_lift_1d_inv`). -/
def sTransformInv (l d : Int) : Int × Int :=
  let a := l - d.fdiv 2
  let b := d + a
  (a, b)

/-- Theorem: The 1D integer S-transform is strictly bijective on ALL pairs in `ℤ × ℤ`
    (zero rounding drift, zero floating point). -/
theorem riv_stransform_exact (a b : Int) :
    sTransformInv (sTransformFwd a b).1 (sTransformFwd a b).2 = (a, b) := by
  simp only [sTransformFwd, sTransformInv]
  have h1 : a + (b - a).fdiv 2 - (b - a).fdiv 2 = a := by omega
  have h2 : (b - a) + a = b := by omega
  simp [h1, h2]

/-- Dyadic bisection update for `[lo, hi]`. -/
def bisectLo (lo hi : Int) (bit : Bool) : Int :=
  let mid := lo + (hi - lo) / 2
  if bit then mid + 1 else lo

def bisectHi (lo hi : Int) (bit : Bool) : Int :=
  let mid := lo + (hi - lo) / 2
  if bit then hi else mid

/-- Theorem: Every refinement bit preserves nestedness `[lo', hi'] ⊆ [lo, hi]`
    and STRICTLY contracts the interval width whenever `lo < hi`. -/
theorem riv_bisect_strict_contract (lo hi : Int) (bit : Bool) (h : lo < hi) :
    lo ≤ bisectLo lo hi bit ∧
    bisectHi lo hi bit ≤ hi ∧
    bisectLo lo hi bit ≤ bisectHi lo hi bit ∧
    bisectHi lo hi bit - bisectLo lo hi bit < hi - lo := by
  unfold bisectLo bisectHi
  cases bit <;> dsimp <;> omega

/-- Theorem: Any integer `c ∈ [lo, hi]` remains inside the updated interval
    for the true bisection bit `c > mid`. -/
theorem riv_bisect_sound (lo hi c : Int) (hlo : lo ≤ c) (hhi : c ≤ hi) :
    let mid := lo + (hi - lo) / 2
    let bit := decide (c > mid)
    bisectLo lo hi bit ≤ c ∧ c ≤ bisectHi lo hi bit := by
  unfold bisectLo bisectHi
  dsimp
  by_cases hc : c > lo + (hi - lo) / 2
  · simp [hc]; omega
  · simp [hc]; omega

/-! ## 4. Streaming 2D+t Hierarchical Grammar (`zcvid_st_grammar.h`) -/

/-- Exactness of replacing a matching digram `(a, b)` with rule symbol `r`
    and expanding `r ↦ [a, b]`. -/
def expandRule (r a b s : Nat) : List Nat :=
  if s = r then [a, b] else [s]

theorem stg_digram_roundtrip (r a b : Nat) :
    expandRule r a b r = [a, b] := by
  simp [expandRule]

theorem stg_nonrule_identity (r a b s : Nat) (h : s ≠ r) :
    expandRule r a b s = [s] := by
  simp [expandRule, h]

/-- Profitability theorem for Re-Pair rule creation:
    a rule definition costs 2 symbols (4 B) and each replacement saves 1 symbol (2 B);
    strict net compression occurs iff occurrences `k ≥ 3`. -/
theorem stg_repair_profitable (k : Nat) :
    2 + (k * 1) < k * 2 ↔ k ≥ 3 := by
  omega

end ZcvidFourParadigms
