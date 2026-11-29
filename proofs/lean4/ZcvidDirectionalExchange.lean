import ZcvidGreedyScoreWall

namespace ZcvidDirectionalExchange
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidMatroidGreedy ZcvidGreedyScoreWall
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def prefixIndicator (F : Finset α) (i : α) : ℝ := if i ∈ F then 1 else 0

theorem offset_boost (s F : Finset α) (v w : α → ℝ) (K : ℝ) :
    branchOffset s v (fun i => w i+K*prefixIndicator F i) =
      branchOffset s v w+K*branchOffset s v (prefixIndicator F) := by
  unfold branchOffset
  rw [Finset.mul_sum,← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases mem : i ∈ s <;> simp [mem] <;> ring

/-- A negative weighted prefix becomes a strict single-wall signal
    obstruction by adding a common positive offset to that prefix. -/
theorem prefix_failure_scores (pre post : List α) (p q : α)
    (s t F : Finset α) (v : α → ℝ)
    (nodup : (pre ++ p :: q :: post).Nodup)
    (prefixClosed : (pre ++ p :: q :: post).Pairwise
      (fun i j => j ∈ F → i ∈ F))
    (together : p ∈ F ↔ q ∈ F)
    (failure : branchOffset t v (prefixIndicator F) < branchOffset s v (prefixIndicator F)) :
    ∃ (w : α → ℝ) (W : ℝ),
      (∀ i, 1 ≤ w i) ∧ (∀ i, w i ≤ W) ∧ w p = w q ∧
      (pre ++ p :: q :: post).Pairwise
        (fun i j => (i = p ∧ j = q) ∨ w j+1 ≤ w i) ∧
      branchOffset t v w < branchOffset s v w := by
  obtain ⟨w,W,lower,upper,tie,chamber⟩ := exists_score_wall_weights pre post p q nodup
  let D := branchOffset s v (prefixIndicator F)-branchOffset t v (prefixIndicator F)
  let G := branchOffset t v w-branchOffset s v w
  let K := (|G|+1)/D
  have dp : 0 < D := sub_pos.mpr failure
  have kp : 0 < K := div_pos (by positivity) dp
  have eqn : K*D = |G|+1 := div_mul_cancel₀ _ (ne_of_gt dp)
  let boosted := fun i => w i+K*prefixIndicator F i
  have indLower (i : α) : 0 ≤ prefixIndicator F i := by simp [prefixIndicator]; positivity
  have indUpper (i : α) : prefixIndicator F i ≤ 1 := by simp [prefixIndicator]; split_ifs <;> norm_num
  have indSame : prefixIndicator F p = prefixIndicator F q := by
    simp only [prefixIndicator,together]
  have indOrder : (pre ++ p :: q :: post).Pairwise
      (fun i j => prefixIndicator F j ≤ prefixIndicator F i) := by
    apply prefixClosed.imp
    intro i j h
    by_cases hi : i ∈ F <;> by_cases hj : j ∈ F <;>
      simp [prefixIndicator,hi,hj] at *
  refine ⟨boosted,W+K,?_,?_,?_,?_,?_⟩
  · intro i
    dsimp [boosted]
    have := mul_nonneg (le_of_lt kp) (indLower i)
    linarith [lower i]
  · intro i
    dsimp [boosted]
    have := mul_le_mul_of_nonneg_left (indUpper i) (le_of_lt kp)
    linarith [upper i]
  · simp only [boosted,tie,indSame]
  · have both := List.pairwise_and_iff.mpr ⟨chamber,indOrder⟩
    apply both.imp
    intro i j h
    rcases h.1 with swapped | gap
    · exact Or.inl swapped
    · right
      dsimp [boosted]
      have := mul_le_mul_of_nonneg_left h.2 (le_of_lt kp)
      linarith
  · dsimp only [boosted]
    rw [offset_boost,offset_boost]
    have absBound : G ≤ |G| := le_abs_self G
    dsimp [G,D] at eqn absBound
    nlinarith

/-- The obstruction remains in the prescribed rank-one direction v,
    and its scalar scale h can be made arbitrarily small. -/
theorem directional_wall_obstruction
    (select : (α → ℝ) → Finset α) (s t : Finset α) (p q : α)
    (v w : α → ℝ) (W : ℝ)
    (hv : ∀ i, 0 < v i) (lower : ∀ i, 1 ≤ w i) (upper : ∀ i, w i ≤ W)
    (tie : w p = w q) (slopes : v p < v q)
    (gap : branchOffset t v w < branchOffset s v w)
    (locality : ∀ y, (∀ i, |y i-w i| < (1/4 : ℝ)) →
      (y q ≤ y p ∧ select y = s) ∨ (y p ≤ y q ∧ select y = t))
    (epsilon rho : ℝ) (hepsilon : 0 < epsilon) (hrho : 0 < rho) :
    ∃ (h : ℝ) (b : α → ℝ), 0 < h ∧ h < epsilon ∧
      (∀ i, 0 < b i) ∧
      (∀ i, (∑ j, |vecMulVec (fun i => h*v i) (fun i => h*v i) i j|) < min rho (1/2)) ∧
      ¬ ∃ x, retain (select (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
        (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x := by
  let V := ∑ i, v i
  have Vpos : 0 < V := Finset.sum_pos' (fun i _ => le_of_lt (hv i))
    ⟨p,Finset.mem_univ p,hv p⟩
  have hW : 0 ≤ W := (by norm_num : (0 : ℝ) ≤ 1).trans ((lower p).trans (upper p))
  obtain ⟨h,hpos,curvature,small,normBound⟩ := exists_small_scaling V W (1/4)
    (min rho ((epsilon*V)^2)) hW (by norm_num)
    (lt_min hrho (sq_pos_of_pos (mul_pos hepsilon Vpos)))
  have epsBound : (h*V)^2 < (epsilon*V)^2 :=
    normBound.trans_le (min_le_right _ _)
  have hUpper : h < epsilon := by
    by_contra hge
    have product := mul_le_mul_of_nonneg_right (le_of_not_gt hge) (le_of_lt Vpos)
    have hp := mul_pos hpos Vpos
    have ep := mul_pos hepsilon Vpos
    nlinarith
  let u := fun i => h*v i
  have hu (i : α) : 0 < u i := mul_pos hpos (hv i)
  have total : (∑ i, u i) = h*V := by simp only [u,V,Finset.mul_sum]
  have localGap : branchOffset t u w < branchOffset s u w := by
    simp only [u,offset_scale]
    exact mul_lt_mul_of_pos_left gap hpos
  have certificate := no_fixed_near_tied_scores select s t p q u w W (1/4)
    (fun i => le_of_lt (hu i)) lower upper tie
    (mul_lt_mul_of_pos_left slopes hpos) localGap
    (by simpa only [total] using curvature) (by norm_num)
    (by simpa only [total] using small) locality
  dsimp only at certificate
  refine ⟨h,_,hpos,hUpper,certificate.1,?_,certificate.2⟩
  intro i
  have row := rankOne_row_bound u (fun j => le_of_lt (hu j)) i
  rw [total] at row
  exact lt_min (lt_of_le_of_lt row (normBound.trans_le (min_le_left _ _)))
    (lt_of_le_of_lt row curvature)

/-- A finite weighted-prefix failure yields nonexistence in that exact
    positive direction, for any tie priority and every scale target. -/
theorem prefix_failure_directional_obstruction
    (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority pre post : List α) (p q : α) (v : α → ℝ) (F : Finset α)
    (hv : ∀ i, 0 < v i) (slopes : v p < v q)
    (nodup : (pre ++ p :: q :: post).Nodup)
    (priorityPerm : priority.Perm (pre ++ p :: q :: post))
    (prefixClosed : (pre ++ p :: q :: post).Pairwise (fun i j => j ∈ F → i ∈ F))
    (together : p ∈ F ↔ q ∈ F)
    (failure : branchOffset (scan feasible (pre ++ q :: p :: post) ∅) v (prefixIndicator F) <
      branchOffset (scan feasible (pre ++ p :: q :: post) ∅) v (prefixIndicator F))
    (epsilon rho : ℝ) (hepsilon : 0 < epsilon) (hrho : 0 < rho) :
    ∃ (h : ℝ) (b : α → ℝ), 0 < h ∧ h < epsilon ∧ (∀ i, 0 < b i) ∧
      (∀ i, (∑ j, |vecMulVec (fun i => h*v i) (fun i => h*v i) i j|) < min rho (1/2)) ∧
      ¬ ∃ x, retain (sortedScan feasible priority
        (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
        (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x := by
  obtain ⟨w,W,lower,upper,tie,chamber,gap⟩ := prefix_failure_scores pre post p q
    (scan feasible (pre ++ p :: q :: post) ∅) (scan feasible (pre ++ q :: p :: post) ∅)
    F v nodup prefixClosed together failure
  exact directional_wall_obstruction (sortedScan feasible priority) _ _ p q v w W
    hv lower upper tie slopes gap
    (score_wall_locality feasible priority pre post p q w nodup priorityPerm chamber)
    epsilon rho hepsilon hrho

def PrefixExchangeCondition (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (v : α → ℝ) : Prop :=
  ∀ pre post p q F, (pre ++ p :: q :: post).Nodup →
    priority.Perm (pre ++ p :: q :: post) → v p < v q →
    (pre ++ p :: q :: post).Pairwise (fun i j => j ∈ F → i ∈ F) →
    (p ∈ F ↔ q ∈ F) →
    branchOffset (scan feasible (pre ++ p :: q :: post) ∅) v (prefixIndicator F) ≤
      branchOffset (scan feasible (pre ++ q :: p :: post) ∅) v (prefixIndicator F)

/-- Universal solvability throughout some neighborhood of zero coupling
    forces the finite weighted prefix-exchange condition. -/
theorem weak_universal_existence_implies_prefix_condition
    (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (v : α → ℝ) (hv : ∀ i, 0 < v i)
    (universal : ∃ epsilon : ℝ, 0 < epsilon ∧
      ∀ h : ℝ, 0 < h → h < epsilon → ∀ b : α → ℝ, (∀ i, 0 < b i) →
        ∃ x, retain (sortedScan feasible priority
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x) :
    PrefixExchangeCondition feasible priority v := by
  obtain ⟨epsilon,hepsilon,solvable⟩ := universal
  intro pre post p q F nodup perm slopes prefixClosed together
  by_contra negative
  obtain ⟨h,b,hpos,hUpper,bpos,_,noFixed⟩ := prefix_failure_directional_obstruction
    feasible priority pre post p q v F hv slopes nodup perm prefixClosed together
    (lt_of_not_ge negative) epsilon 1 hepsilon (by norm_num)
  exact noFixed (solvable h hpos hUpper b bpos)

#print axioms prefix_failure_scores
#print axioms prefix_failure_directional_obstruction
#print axioms weak_universal_existence_implies_prefix_condition
end
end ZcvidDirectionalExchange
