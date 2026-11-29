import ZcvidRankOneSearch
import Mathlib.Tactic.FieldSimp

namespace ZcvidPathPhase
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction ZcvidRankOneSearch
open ZcvidMatroidGreedy ZcvidGreedyScoreWall
noncomputable section

def pathSelect (y : Fin 3 → ℝ) : Finset (Fin 3) :=
  if y 1 ≤ y 0 ∨ y 1 < y 2 then {0,2} else {1}

def pathFeasible (s : Finset (Fin 3)) : Prop :=
  (1 ∉ s) ∨ (0 ∉ s ∧ 2 ∉ s)

instance (s : Finset (Fin 3)) : Decidable (pathFeasible s) := by
  unfold pathFeasible
  infer_instance

theorem sorted_path_scan (y : Fin 3 → ℝ) :
    sortedScan pathFeasible [0,1,2] y = pathSelect y := by
  by_cases h01 : y 1 ≤ y 0 <;> by_cases h02 : y 2 ≤ y 0 <;>
    by_cases h12 : y 2 ≤ y 1
  all_goals
    simp [sortedScan,scoreOrder,List.mergeSort,List.MergeSort.Internal.splitInTwo,
      scan,pathFeasible,pathSelect,h01,h02,h12] <;> exact Finset.pair_comm _ _

def weights (a c b : ℝ) : Fin 3 → ℝ := ![a,c,b]
def bias (l m r : ℝ) : Fin 3 → ℝ := ![l,m,r]
def leafTime (a b l r : ℝ) : ℝ := (a*l+b*r)/(1-a^2-b^2)
def centerTime (c m : ℝ) : ℝ := c*m/(1-c^2)
def leaves (a c b l m r t : ℝ) : Prop :=
  m+c*t ≤ l+a*t ∨ m+c*t < r+b*t

theorem pathSelect_is_pathProject (y : Fin 3 → ℝ) :
    retain (pathSelect y) y = pathProject y := by
  unfold pathSelect pathProject
  split_ifs <;> ext i <;> fin_cases i <;> simp [retain]

theorem path_branch_criterion (a c b l m r : ℝ)
    (small : a^2+c^2+b^2 < 1) :
    (∃ x, pathProject (vecMulVec (weights a c b) (weights a c b) *ᵥ x+bias l m r) = x) ↔
    leaves a c b l m r (leafTime a b l r) ∨
      ¬ leaves a c b l m r (centerTime c m) := by
  classical
  have total : (∑ i, (weights a c b i)^2) < 1 := by
    simpa [weights,Fin.sum_univ_succ,add_assoc] using small
  have lc : branchCandidate ({0,2} : Finset (Fin 3)) (weights a c b) (bias l m r) =
      leafTime a b l r := by
    simp [branchCandidate,branchOffset,branchSlope,weights,bias,leafTime,Fin.sum_univ_succ,
      sub_sub]
  have cc : branchCandidate ({1} : Finset (Fin 3)) (weights a c b) (bias l m r) =
      centerTime c m := by
    simp [branchCandidate,branchOffset,branchSlope,weights,bias,centerTime]
  have chosen (t : ℝ) : pathSelect (lineScore (weights a c b) (bias l m r) t) =
      if leaves a c b l m r t then {0,2} else {1} := by
    dsimp [pathSelect,lineScore,weights,bias,leaves]
    exact congrArg (fun d : Decidable (m+c*t ≤ l+a*t ∨ m+c*t < r+b*t) =>
      @ite (Finset (Fin 3)) _ d {0,2} {1}) (Subsingleton.elim _ _)
  have equivalence := rankOne_fixed_point_iff_scalar pathSelect (weights a c b) (bias l m r)
  simp only [pathSelect_is_pathProject] at equivalence
  rw [equivalence]
  constructor
  · rintro ⟨t,fixed⟩
    unfold response at fixed
    rw [chosen] at fixed
    split_ifs at fixed with side
    · have value := (branch_fixed_iff_candidate _ _ _ total t).mp fixed
      rw [lc] at value
      exact Or.inl (value ▸ side)
    · have value := (branch_fixed_iff_candidate _ _ _ total t).mp fixed
      rw [cc] at value
      exact Or.inr (value ▸ side)
  · rintro (side | side)
    · refine ⟨leafTime a b l r,?_⟩
      unfold response
      rw [chosen,ite_eq_left side]
      exact (branch_fixed_iff_candidate _ _ _ total _).mpr lc.symm
    · refine ⟨centerTime c m,?_⟩
      unfold response
      rw [chosen,ite_eq_right side]
      exact (branch_fixed_iff_candidate _ _ _ total _).mpr cc.symm

theorem small_parameters (a c b : ℝ) (ha : 0 < a) (hc : 0 < c) (hb : 0 < b)
    (small : a+c+b < 1) :
    a^2+c^2+b^2 < 1 ∧ 0 < 1-c^2 ∧ 0 < 1-a^2-b^2 ∧
      0 < 1-c*(a+b) ∧ 0 < 1-a*(a+b) ∧ 0 < 1-b*(a+b) := by
  have hsum : 0 < a+c+b := by linarith
  have square : (a+c+b)^2 < 1 := by nlinarith
  have ac := mul_pos ha hc
  have ab := mul_pos ha hb
  have cb := mul_pos hc hb
  constructor
  · nlinarith
  constructor
  · nlinarith [sq_nonneg a,sq_nonneg b]
  constructor
  · nlinarith [sq_nonneg c]
  constructor
  · nlinarith [sq_nonneg a,sq_nonneg c,sq_nonneg b]
  constructor
  · nlinarith [sq_nonneg c,sq_nonneg b]
  · nlinarith [sq_nonneg c,sq_nonneg a]

/-- A fixed rank-one coupling on P3 is universally solvable in each
    of two explicit parameter regions. -/
theorem path_exists_in_outer_regions (a c b l m r : ℝ)
    (ha : 0 < a) (hc : 0 < c) (hb : 0 < b) (small : a+c+b < 1)
    (hl : 0 < l) (hm : 0 < m) (hr : 0 < r)
    (region : (c ≤ a ∧ c ≤ b) ∨ a+b ≤ c) :
    ∃ x, pathProject (vecMulVec (weights a c b) (weights a c b) *ᵥ x+bias l m r) = x := by
  obtain ⟨total,dC,dL,_,_,_⟩ := small_parameters a c b ha hc hb small
  apply (path_branch_criterion a c b l m r total).mpr
  let tL := leafTime a b l r
  let tC := centerTime c m
  have eqL : a*(l+a*tL)+b*(r+b*tL) = tL := by
    have := (div_mul_cancel₀ (a*l+b*r) (ne_of_gt dL))
    change tL*(1-a^2-b^2) = a*l+b*r at this
    nlinarith
  have eqC : c*(m+c*tC) = tC := by
    have := (div_mul_cancel₀ (c*m) (ne_of_gt dC))
    change tC*(1-c^2) = c*m at this
    nlinarith
  have nonnegL : 0 ≤ tL := le_of_lt (div_pos (add_pos (mul_pos ha hl) (mul_pos hb hr)) dL)
  have nonnegC : 0 ≤ tC := le_of_lt (div_pos (mul_pos hc hm) dC)
  rcases region with ⟨ca,cb⟩ | cs
  · by_cases chosen : leaves a c b l m r tC
    · apply Or.inl
      have signalGreater : tC < a*(l+a*tC)+b*(r+b*tC) := by
        rcases chosen with left | right
        · have cmp := mul_le_mul_of_nonneg_left left (le_of_lt ha)
          have cmp2 := mul_le_mul_of_nonneg_right ca
            (show 0 ≤ m+c*tC by positivity)
          have extra : 0 < b*(r+b*tC) := by positivity
          linarith
        · have cmp := mul_lt_mul_of_pos_left right hb
          have cmp2 := mul_le_mul_of_nonneg_right cb
            (show 0 ≤ m+c*tC by positivity)
          have extra : 0 < a*(l+a*tC) := by positivity
          linarith
      have later : tC < tL := by
        by_contra h
        have prod := mul_nonneg (le_of_lt dL) (sub_nonneg.mpr (le_of_not_gt h))
        nlinarith
      rcases chosen with left | right
      · left
        change m+c*tL ≤ l+a*tL
        nlinarith [mul_nonneg (sub_nonneg.mpr ca) (le_of_lt (sub_pos.mpr later))]
      · right
        change m+c*tL < r+b*tL
        nlinarith [mul_nonneg (sub_nonneg.mpr cb) (le_of_lt (sub_pos.mpr later))]
    · exact Or.inr chosen
  · by_cases chosen : leaves a c b l m r tL
    · exact Or.inl chosen
    · apply Or.inr
      simp only [leaves,not_or,not_le,not_lt] at chosen ⊢
      have signalGreater : tL < c*(m+c*tL) := by
        have cmp := mul_lt_mul_of_pos_left chosen.1 ha
        have cmp2 := mul_le_mul_of_nonneg_left chosen.2 (le_of_lt hb)
        have cmp3 := mul_le_mul_of_nonneg_right cs
          (show 0 ≤ m+c*tL by positivity)
        linarith
      have later : tL < tC := by
        by_contra h
        have prod := mul_nonneg (le_of_lt dC) (sub_nonneg.mpr (le_of_not_gt h))
        nlinarith
      have ca : a ≤ c := by linarith
      have cb : b ≤ c := by linarith
      constructor
      · nlinarith [mul_nonneg (sub_nonneg.mpr ca) (le_of_lt (sub_pos.mpr later))]
      · nlinarith [mul_nonneg (sub_nonneg.mpr cb) (le_of_lt (sub_pos.mpr later))]

/-- Strict intermediate center weight produces a positive input with
    no fixed point. The construction gives strict score violations. -/
theorem path_bad_bias_in_middle (a c b : ℝ)
    (ha : 0 < a) (hc : 0 < c) (hb : 0 < b) (small : a+c+b < 1)
    (middle : (a < c ∨ b < c) ∧ c < a+b) :
    ∃ l m r : ℝ, 0 < l ∧ 0 < m ∧ 0 < r ∧
      ¬ ∃ x, pathProject (vecMulVec (weights a c b) (weights a c b) *ᵥ x+bias l m r) = x := by
  obtain ⟨total,dC,dL,denPos,caPos,cbPos⟩ := small_parameters a c b ha hc hb small
  let den := 1-c*(a+b)
  let A := (1-a*c)/(1-c^2)
  let B := (1-b*c)/(1-c^2)
  let Ca := (1-a*(a+b))/den
  let Cb := (1-b*(a+b))/den
  have dp : 0 < den := denPos
  have d0 : den ≠ 0 := ne_of_gt dp
  have dc0 : 1-c^2 ≠ 0 := ne_of_gt dC
  have dl0 : 1-a^2-b^2 ≠ 0 := ne_of_gt dL
  have positiveCa : 0 < Ca := div_pos caPos dp
  have positiveCb : 0 < Cb := div_pos cbPos dp
  have ac : 0 < 1-a*c := by
    have prod := mul_pos ha hb
    nlinarith [sq_nonneg a,sq_nonneg b,sq_nonneg c]
  have bc : 0 < 1-b*c := by
    have prod := mul_pos ha hb
    nlinarith [sq_nonneg a,sq_nonneg b,sq_nonneg c]
  have positiveA : 0 < A := div_pos ac dC
  have positiveB : 0 < B := div_pos bc dC
  have diffA : Ca-A = (c-a)*(a+b-c)/(den*(1-c^2)) := by
    dsimp only [Ca,A]
    field_simp
    dsimp [den]
    ring
  have diffB : Cb-B = (c-b)*(a+b-c)/(den*(1-c^2)) := by
    dsimp only [Cb,B]
    field_simp
    dsimp [den]
    ring
  have gap : A < Ca ∨ B < Cb := by
    rcases middle.1 with left | right
    · left
      have p := div_pos (mul_pos (sub_pos.mpr left) (sub_pos.mpr middle.2))
        (mul_pos dp dC)
      rw [← diffA] at p
      linarith
    · right
      have p := div_pos (mul_pos (sub_pos.mpr right) (sub_pos.mpr middle.2))
        (mul_pos dp dC)
      rw [← diffB] at p
      linarith
  have chooseScale (X Y : ℝ) (hy : 0 < Y) (hgap : Y < X) :
      ∃ q : ℝ, 0 < q ∧ q < 1 ∧ Y < q*X := by
    have hx : 0 < X := hy.trans hgap
    refine ⟨(X+Y)/(2*X),div_pos (by linarith) (by positivity),?_,?_⟩
    · apply (div_lt_iff₀ (by positivity : 0 < 2*X)).mpr
      linarith
    · have eqn := div_mul_cancel₀ (X+Y) (by positivity : 2*X ≠ 0)
      nlinarith
  obtain ⟨q,hq,qlt,chosen⟩ : ∃ q : ℝ, 0 < q ∧ q < 1 ∧ (A < q*Ca ∨ B < q*Cb) := by
    rcases gap with left | right
    · obtain ⟨q,hq,qlt,greater⟩ := chooseScale Ca A positiveA left
      exact ⟨q,hq,qlt,Or.inl greater⟩
    · obtain ⟨q,hq,qlt,greater⟩ := chooseScale Cb B positiveB right
      exact ⟨q,hq,qlt,Or.inr greater⟩
  have timeL : leafTime a b (q*Ca) (q*Cb) = q*(a+b)/den := by
    dsimp [leafTime,Ca,Cb]
    field_simp
    ring
  have scoreA : q*Ca+a*(q*(a+b)/den) = q/den := by
    dsimp [Ca]
    field_simp
    ring
  have scoreB : q*Cb+b*(q*(a+b)/den) = q/den := by
    dsimp [Cb]
    field_simp
    ring
  have scoreC : 1+c*(q*(a+b)/den)-q/den = 1-q := by
    field_simp
    dsimp [den]
    ring
  have notLeaves : ¬ leaves a c b (q*Ca) 1 (q*Cb) (leafTime a b (q*Ca) (q*Cb)) := by
    rw [timeL]
    simp only [leaves,scoreA,scoreB,not_or,not_le,not_lt]
    constructor <;> linarith
  have leftGap : q*Ca+a*(centerTime c 1)-(1+c*(centerTime c 1)) = q*Ca-A := by
    dsimp [centerTime,A]
    field_simp
    ring
  have rightGap : q*Cb+b*(centerTime c 1)-(1+c*(centerTime c 1)) = q*Cb-B := by
    dsimp [centerTime,B]
    field_simp
    ring
  have centerLeaves : leaves a c b (q*Ca) 1 (q*Cb) (centerTime c 1) := by
    rcases chosen with left | right
    · left
      linarith
    · right
      linarith
  refine ⟨q*Ca,1,q*Cb,mul_pos hq positiveCa,by norm_num,mul_pos hq positiveCb,?_⟩
  rw [path_branch_criterion a c b (q*Ca) 1 (q*Cb) total]
  exact not_or.mpr ⟨notLeaves,not_not.mpr centerLeaves⟩

/-- Exact universal positive-input solvability classification on P3
    for positive rank-one parameters whose total is below one. -/
theorem path_universal_existence_iff (a c b : ℝ)
    (ha : 0 < a) (hc : 0 < c) (hb : 0 < b) (small : a+c+b < 1) :
    (∀ l m r : ℝ, 0 < l → 0 < m → 0 < r →
      ∃ x, pathProject (vecMulVec (weights a c b) (weights a c b) *ᵥ x+bias l m r) = x) ↔
      (c ≤ a ∧ c ≤ b) ∨ a+b ≤ c := by
  constructor
  · intro universal
    by_contra outside
    have middle : (a < c ∨ b < c) ∧ c < a+b := by
      simpa only [not_or,not_and_or,not_le] using outside
    obtain ⟨l,m,r,hl,hm,hr,noFixed⟩ := path_bad_bias_in_middle a c b ha hc hb small middle
    exact noFixed (universal l m r hl hm hr)
  · intro region l m r hl hm hr
    exact path_exists_in_outer_regions a c b l m r ha hc hb small hl hm hr region

/-- The same classification stated directly for score sorting and the
    feasibility scan on the path independence system. -/
theorem sorted_path_universal_existence_iff (a c b : ℝ)
    (ha : 0 < a) (hc : 0 < c) (hb : 0 < b) (small : a+c+b < 1) :
    (∀ l m r : ℝ, 0 < l → 0 < m → 0 < r →
      ∃ x, retain (sortedScan pathFeasible [0,1,2]
        (vecMulVec (weights a c b) (weights a c b) *ᵥ x+bias l m r))
        (vecMulVec (weights a c b) (weights a c b) *ᵥ x+bias l m r) = x) ↔
      (c ≤ a ∧ c ≤ b) ∨ a+b ≤ c := by
  simp only [sorted_path_scan,pathSelect_is_pathProject]
  exact path_universal_existence_iff a c b ha hc hb small

#print axioms path_branch_criterion
#print axioms sorted_path_scan
#print axioms path_exists_in_outer_regions
#print axioms path_bad_bias_in_middle
#print axioms path_universal_existence_iff
#print axioms sorted_path_universal_existence_iff
end
end ZcvidPathPhase
