import ZcvidDirectionalFixedPoint
import Mathlib.Tactic.FieldSimp

namespace ZcvidScaleRestoration
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction ZcvidRankOneSearch
open ZcvidMatroidGreedy ZcvidGreedyScoreWall
noncomputable section

/-- Two independent pairs with all four cross-pair conflicts (K2,2). -/
def feasible (s : Finset (Fin 4)) : Prop := s ⊆ {0,2} ∨ s ⊆ {1,3}
instance (s : Finset (Fin 4)) : Decidable (feasible s) := by
  unfold feasible
  infer_instance

def select (y : Fin 4 → ℝ) : Finset (Fin 4) :=
  if max (y 1) (y 3) ≤ max (y 0) (y 2) then {0,2} else {1,3}

def direction (h : ℝ) : Fin 4 → ℝ := ![3*h,2*h,3*h,2*h]
def highTime (h : ℝ) (b : Fin 4 → ℝ) : ℝ :=
  3*h*(b 0+b 2)/(1-18*h^2)
def lowTime (h : ℝ) (b : Fin 4 → ℝ) : ℝ :=
  2*h*(b 1+b 3)/(1-8*h^2)
def chooseHigh (h : ℝ) (b : Fin 4 → ℝ) (t : ℝ) : Prop :=
  max (b 1) (b 3) ≤ max (b 0) (b 2)+h*t

theorem sorted_scan_is_select (y : Fin 4 → ℝ) :
    sortedScan feasible [0,2,1,3] y = select y := by
  by_cases h01 : y 1 ≤ y 0 <;> by_cases h02 : y 2 ≤ y 0 <;>
    by_cases h03 : y 3 ≤ y 0 <;> by_cases h12 : y 1 ≤ y 2 <;>
    by_cases h13 : y 3 ≤ y 1 <;> by_cases h23 : y 3 ≤ y 2
  all_goals
    simp [sortedScan,scoreOrder,List.mergeSort,List.MergeSort.Internal.splitInTwo,
      scan,feasible,select,max_le_iff,le_max_iff,h01,h02,h03,h12,h13,h23,
      Finset.pair_comm,Finset.insert_subset_iff] <;> linarith

theorem branch_criterion (h : ℝ) (b : Fin 4 → ℝ) (small : 26*h^2 < 1) :
    (∃ x, retain (select (vecMulVec (direction h) (direction h) *ᵥ x+b))
      (vecMulVec (direction h) (direction h) *ᵥ x+b) = x) ↔
      chooseHigh h b (highTime h b) ∨ ¬ chooseHigh h b (lowTime h b) := by
  classical
  have total : (∑ i, (direction h i)^2) < 1 := by
    simp [direction,Fin.sum_univ_succ]
    nlinarith
  have high : branchCandidate ({0,2} : Finset (Fin 4)) (direction h) b = highTime h b := by
    simp [branchCandidate,branchOffset,branchSlope,direction,highTime,Fin.sum_univ_succ]
    ring
  have low : branchCandidate ({1,3} : Finset (Fin 4)) (direction h) b = lowTime h b := by
    simp [branchCandidate,branchOffset,branchSlope,direction,lowTime,Fin.sum_univ_succ]
    ring
  have chosen (t : ℝ) : select (lineScore (direction h) b t) =
      if chooseHigh h b t then {0,2} else {1,3} := by
    have equivalent : max (lineScore (direction h) b t 1) (lineScore (direction h) b t 3) ≤
        max (lineScore (direction h) b t 0) (lineScore (direction h) b t 2) ↔ chooseHigh h b t := by
      simp only [lineScore,direction,Matrix.cons_val_zero,Matrix.cons_val_one,
        Matrix.cons_val,mul_assoc,max_add_add_right,chooseHigh]
      constructor <;> intro ht <;> linarith
    unfold select
    simp only [equivalent]
  rw [rankOne_fixed_point_iff_scalar]
  constructor
  · rintro ⟨t,fixed⟩
    unfold response at fixed
    rw [chosen] at fixed
    split_ifs at fixed with side
    · have value := (branch_fixed_iff_candidate _ _ _ total t).mp fixed
      rw [high] at value
      exact Or.inl (value ▸ side)
    · have value := (branch_fixed_iff_candidate _ _ _ total t).mp fixed
      rw [low] at value
      exact Or.inr (value ▸ side)
  · rintro (side | side)
    · refine ⟨highTime h b,?_⟩
      unfold response
      rw [chosen,ite_eq_left side]
      exact (branch_fixed_iff_candidate _ _ _ total _).mpr high.symm
    · refine ⟨lowTime h b,?_⟩
      unfold response
      rw [chosen,ite_eq_right side]
      exact (branch_fixed_iff_candidate _ _ _ total _).mpr low.symm

/-- Above the exact threshold h=1/6, every strictly positive bias is
    solvable, throughout the remaining spectral contraction range. -/
theorem restored_existence (h : ℝ) (hpos : 0 < h) (small : 26*h^2 < 1)
    (strong : 1 ≤ 36*h^2) (b : Fin 4 → ℝ) (hb : ∀ i, 0 < b i) :
    ∃ x, retain (select (vecMulVec (direction h) (direction h) *ᵥ x+b))
      (vecMulVec (direction h) (direction h) *ᵥ x+b) = x := by
  have dH : 0 < 1-18*h^2 := by nlinarith [sq_nonneg h]
  have dL : 0 < 1-8*h^2 := by nlinarith [sq_nonneg h]
  have dQ : 0 < 1-12*h^2 := by nlinarith [sq_nonneg h]
  let P := max (b 0) (b 2)
  let Q := max (b 1) (b 3)
  let L := (1-15*h^2)/(1-18*h^2)
  let U := (1-8*h^2)/(1-12*h^2)
  have ppos : 0 < P := (hb 0).trans_le (le_max_left _ _)
  have highSum : P < b 0+b 2 := max_lt_iff.mpr ⟨by linarith [hb 2],by linarith [hb 0]⟩
  have lowSum : b 1+b 3 ≤ 2*Q := by dsimp [Q]; linarith [le_max_left (b 1) (b 3),le_max_right (b 1) (b 3)]
  have ratioDiff : U-L = h^2*(1-36*h^2)/((1-12*h^2)*(1-18*h^2)) := by
    dsimp [U,L]
    rw [div_sub_div _ _ (ne_of_gt dQ) (ne_of_gt dH)]
    congr 1
    ring
  have ratioOrder : U ≤ L := by
    have nonpositive := div_nonpos_of_nonpos_of_nonneg
      (mul_nonpos_of_nonneg_of_nonpos (sq_nonneg h) (by linarith : 1-36*h^2 ≤ 0))
      (le_of_lt (mul_pos dQ dH))
    rw [← ratioDiff] at nonpositive
    linarith
  apply (branch_criterion h b small).mpr
  by_cases highChosen : chooseHigh h b (highTime h b)
  · exact Or.inl highChosen
  · right
    intro lowChosen
    have highInvalid : P+h*(highTime h b) < Q := lt_of_not_ge highChosen
    have lowInvalid : Q ≤ P+h*(lowTime h b) := lowChosen
    have highBound : 3*h*P/(1-18*h^2) < highTime h b :=
      (div_lt_div_iff_of_pos_right dH).mpr (mul_lt_mul_of_pos_left highSum (by positivity))
    have ratioIdentity : P+h*(3*h*P/(1-18*h^2)) = L*P := by
      dsimp [L]
      rw [div_mul_eq_mul_div]
      apply (eq_div_iff (ne_of_gt dH)).mpr
      rw [add_mul,mul_assoc h,div_mul_cancel₀ _ (ne_of_gt dH)]
      ring
    have lowerQ : L*P < Q := by
      have prod := mul_lt_mul_of_pos_left highBound hpos
      rw [← ratioIdentity]
      linarith
    have lowEq : lowTime h b*(1-8*h^2) = 2*h*(b 1+b 3) :=
      div_mul_cancel₀ _ (ne_of_gt dL)
    have multiplied := mul_le_mul_of_nonneg_right lowInvalid (le_of_lt dL)
    have multipliedEq := congrArg (fun x => h*x) lowEq
    have sumBound := mul_le_mul_of_nonneg_left lowSum (show 0 ≤ 2*h^2 by positivity)
    have upperRaw : Q*(1-12*h^2) ≤ (1-8*h^2)*P := by nlinarith
    have upperQ : Q ≤ U*P := by
      have quotient := (le_div_iff₀ dQ).mpr upperRaw
      simpa only [U,div_mul_eq_mul_div] using quotient
    have ratios := mul_le_mul_of_nonneg_right ratioOrder (le_of_lt ppos)
    linarith

/-- Below h=1/6, an explicit positive input rules out both branches. -/
theorem weak_scale_no_fixed (h : ℝ) (hpos : 0 < h) (weak : 36*h^2 < 1) :
    ∃ b : Fin 4 → ℝ, (∀ i, 0 < b i) ∧
      ¬ ∃ x, retain (select (vecMulVec (direction h) (direction h) *ᵥ x+b))
        (vecMulVec (direction h) (direction h) *ᵥ x+b) = x := by
  have small : 26*h^2 < 1 := by nlinarith [sq_nonneg h]
  have dH : 0 < 1-18*h^2 := by nlinarith [sq_nonneg h]
  have dL : 0 < 1-8*h^2 := by nlinarith [sq_nonneg h]
  have dQ : 0 < 1-12*h^2 := by nlinarith [sq_nonneg h]
  let L := (1-15*h^2)/(1-18*h^2)
  let U := (1-8*h^2)/(1-12*h^2)
  let Q := (L+U)/2
  let epsilon := (1-36*h^2)/(12*(1-12*h^2))
  let b : Fin 4 → ℝ := ![1,Q,epsilon,Q]
  have ratioDiff : U-L = h^2*(1-36*h^2)/((1-12*h^2)*(1-18*h^2)) := by
    dsimp [U,L]
    rw [div_sub_div _ _ (ne_of_gt dQ) (ne_of_gt dH)]
    congr 1
    ring
  have gap : L < U := by
    have positive := div_pos (mul_pos (sq_pos_of_pos hpos) (by linarith : 0 < 1-36*h^2))
      (mul_pos dQ dH)
    rw [← ratioDiff] at positive
    linarith
  have lp : 0 < L := div_pos (by nlinarith [sq_nonneg h]) dH
  have qp : 0 < Q := by dsimp [Q]; linarith
  have ep : 0 < epsilon := div_pos (by linarith) (by positivity)
  have eSmall : epsilon < 1 := by
    apply (div_lt_iff₀ (show 0 < 12*(1-12*h^2) by positivity)).mpr
    nlinarith [sq_nonneg h]
  have highThreshold : 1+h*(highTime h b) = L+(U-L)/4 := by
    dsimp [highTime,b,epsilon,L,U]
    field_simp (disch := nlinarith [mul_pos dQ dH])
    ring
  have highInvalid : ¬ chooseHigh h b (highTime h b) := by
    have maxHigh : max (b 0) (b 2) = 1 := by simpa only [b,Matrix.cons_val_zero,
      Matrix.cons_val,Fin.reduceFinMk] using (max_eq_left (le_of_lt eSmall))
    have maxLow : max (b 1) (b 3) = Q := by simp [b]
    simp only [chooseHigh,maxHigh,maxLow,highThreshold]
    dsimp [Q]
    linarith
  have lowEq : lowTime h b*(1-8*h^2) = 4*h*Q := by
    dsimp [lowTime,b]
    rw [div_mul_cancel₀ _ (ne_of_gt dL)]
    ring
  have qUpper : Q < U := by dsimp [Q]; linarith
  have product : Q*(1-12*h^2) < 1-8*h^2 := (lt_div_iff₀ dQ).mp qUpper
  have lowGap : 0 < 1+h*(lowTime h b)-Q := by
    have multipliedEq := congrArg (fun x => h*x) lowEq
    have positiveProduct : 0 < (1+h*(lowTime h b)-Q)*(1-8*h^2) := by nlinarith
    by_contra nonpositive
    have bad := mul_nonpos_of_nonpos_of_nonneg (le_of_not_gt nonpositive) (le_of_lt dL)
    linarith
  have lowInvalid : chooseHigh h b (lowTime h b) := by
    have maxHigh : max (b 0) (b 2) = 1 := by simpa only [b,Matrix.cons_val_zero,
      Matrix.cons_val,Fin.reduceFinMk] using (max_eq_left (le_of_lt eSmall))
    have maxLow : max (b 1) (b 3) = Q := by simp [b]
    simp only [chooseHigh,maxHigh,maxLow]
    linarith
  refine ⟨b,?_,?_⟩
  · intro i
    fin_cases i <;> simp [b,qp,ep]
  · rw [branch_criterion h b small]
    exact not_or.mpr ⟨highInvalid,not_not.mpr lowInvalid⟩

/-- Exact one-parameter universal-solvability phase diagram for K2,2.
    Universal existence is restored at h=1/6 while spectral contraction
    persists up to h=1/sqrt(26). -/
theorem universal_existence_iff_threshold (h : ℝ) (hpos : 0 < h) (small : 26*h^2 < 1) :
    (∀ b : Fin 4 → ℝ, (∀ i, 0 < b i) →
      ∃ x, retain (sortedScan feasible [0,2,1,3]
        (vecMulVec (direction h) (direction h) *ᵥ x+b))
        (vecMulVec (direction h) (direction h) *ᵥ x+b) = x) ↔ 1 ≤ 36*h^2 := by
  simp only [sorted_scan_is_select]
  constructor
  · intro universal
    by_contra weak
    obtain ⟨b,positive,noFixed⟩ := weak_scale_no_fixed h hpos (lt_of_not_ge weak)
    exact noFixed (universal b positive)
  · intro strong b hb
    exact restored_existence h hpos small strong b hb

#print axioms branch_criterion
#print axioms restored_existence
#print axioms weak_scale_no_fixed
#print axioms universal_existence_iff_threshold
end
end ZcvidScaleRestoration
