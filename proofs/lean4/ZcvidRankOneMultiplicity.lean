import ZcvidDirectionalExchange
import ZcvidRankOneSearch

namespace ZcvidRankOneMultiplicity
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction ZcvidRankOneSearch
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

theorem scalar_to_fixed_with_signal (select : (α → ℝ) → Finset α) (u b : α → ℝ)
    (t : ℝ) (fixed : response select u b t = t) :
    ∃ x, retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x ∧ u ⬝ᵥ x = t := by
  let x := retain (select (lineScore u b t)) (lineScore u b t)
  have signal : u ⬝ᵥ x = t := by simpa only [x,signal_retain,response] using fixed
  refine ⟨x,?_,signal⟩
  rw [rankOne_scores,signal]

theorem branch_candidate_bounds (s : Finset α) (u b : α → ℝ)
    (hu : 0 ≤ u) (hb : 0 ≤ b) (small : (∑ i, (u i)^2) < 1) :
    0 ≤ branchCandidate s u b ∧
      branchCandidate s u b ≤ (∑ i, u i*b i)/(1-∑ i, (u i)^2) := by
  apply scalar_fixed_bounds (fun _ => s) u b hu hb small
  exact (branch_fixed_iff_candidate s u b small _).mpr rfl

/-- An upward response jump straddled by the identity produces two
    distinct real vector fixed points on its two sides. -/
theorem two_fixed_from_crossing (select : (α → ℝ) → Finset α)
    (u b : α → ℝ) (hu : 0 ≤ u) (hb : 0 ≤ b)
    (small : (∑ i, (u i)^2) < 1) (s t : Finset α) (cut : ℝ)
    (locality : ∀ z, 0 ≤ z → z ≤ (∑ i, u i*b i)/(1-∑ i, (u i)^2) →
      (z ≤ cut ∧ select (lineScore u b z) = s) ∨
      (cut ≤ z ∧ select (lineScore u b z) = t))
    (left : branchSignal s u b cut < cut)
    (right : cut < branchSignal t u b cut) :
    ∃ x y, x ≠ y ∧
      retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x ∧
      retain (select (vecMulVec u u *ᵥ y+b)) (vecMulVec u u *ᵥ y+b) = y := by
  let a := branchCandidate s u b
  let c := branchCandidate t u b
  have eqA : branchSignal s u b a = a := (branch_fixed_iff_candidate s u b small _).mpr rfl
  have eqC : branchSignal t u b c = c := (branch_fixed_iff_candidate t u b small _).mpr rfl
  have slopeS := branch_slope_bound s u
  have slopeT := branch_slope_bound t u
  have aBefore : a < cut := by
    rw [branch_expand] at eqA left
    by_contra outside
    have product := mul_nonneg (show 0 ≤ 1-branchSlope s u by linarith)
      (sub_nonneg.mpr (le_of_not_gt outside))
    nlinarith
  have cAfter : cut < c := by
    rw [branch_expand] at eqC right
    by_contra outside
    have product := mul_nonneg (show 0 ≤ 1-branchSlope t u by linarith)
      (sub_nonneg.mpr (le_of_not_gt outside))
    nlinarith
  have boundsA := branch_candidate_bounds s u b hu hb small
  have boundsC := branch_candidate_bounds t u b hu hb small
  have chosenA : select (lineScore u b a) = s := by
    rcases locality a boundsA.1 boundsA.2 with ha | hc
    · exact ha.2
    · exact (not_le_of_gt aBefore hc.1).elim
  have chosenC : select (lineScore u b c) = t := by
    rcases locality c boundsC.1 boundsC.2 with ha | hc
    · exact (not_le_of_gt cAfter ha.1).elim
    · exact hc.2
  have fixedA : response select u b a = a := by simpa only [response,chosenA] using eqA
  have fixedC : response select u b c = c := by simpa only [response,chosenC] using eqC
  obtain ⟨x,hx,signalX⟩ := scalar_to_fixed_with_signal select u b a fixedA
  obtain ⟨y,hy,signalY⟩ := scalar_to_fixed_with_signal select u b c fixedC
  refine ⟨x,y,?_,hx,hy⟩
  intro same
  have equalSignals := congrArg (fun v => u ⬝ᵥ v) same
  rw [signalX,signalY] at equalSignals
  linarith

/-- The positive-jump companion of the existing negative-jump
    obstruction, with the same uniform candidate-score control. -/
theorem two_fixed_near_tied_scores (select : (α → ℝ) → Finset α)
    (s t : Finset α) (p q : α) (u w : α → ℝ) (W radius : ℝ)
    (hu : 0 ≤ u) (wLower : ∀ i, 1 ≤ w i) (wUpper : ∀ i, w i ≤ W)
    (tie : w p = w q) (slopes : u p < u q)
    (gap : branchOffset s u w < branchOffset t u w)
    (curvature : (∑ i, u i)^2 < 1/2) (radiusUpper : radius ≤ 1)
    (small : 4*(∑ i, u i)^2*W < radius)
    (locality : ∀ y, (∀ i, |y i-w i| < radius) →
      (y q ≤ y p ∧ select y = s) ∨ (y p ≤ y q ∧ select y = t)) :
    let cut := (branchOffset s u w+branchOffset t u w)/2
    let b := fun i => w i-u i*cut
    (∀ i, 0 < b i) ∧
    ∃ x y, x ≠ y ∧
      retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x ∧
      retain (select (vecMulVec u u *ᵥ y+b)) (vecMulVec u u *ᵥ y+b) = y := by
  let U : ℝ := ∑ i, u i
  let cut : ℝ := (branchOffset s u w+branchOffset t u w)/2
  let b := fun i => w i-u i*cut
  have hU : 0 ≤ U := Finset.sum_nonneg fun i _ => hu i
  have hW : 0 ≤ W := (show (0 : ℝ) ≤ 1 by norm_num).trans ((wLower p).trans (wUpper p))
  have hw : 0 ≤ w := fun i => (show (0 : ℝ) ≤ 1 by norm_num).trans (wLower i)
  have weighted : (∑ i, u i*w i) ≤ U*W := by
    calc
      (∑ i, u i*w i) ≤ ∑ i, u i*W :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (wUpper i) (hu i)
      _ = U*W := by rw [← Finset.sum_mul]
  have leftBounds := branch_offset_bounds s u w hu hw
  have rightBounds := branch_offset_bounds t u w hu hw
  have cutLower : 0 ≤ cut := by dsimp [cut]; linarith
  have cutUpper : cut ≤ U*W := by dsimp [cut]; linarith
  have tiny : U^2*W < 1 := by change 4*U^2*W < radius at small; linarith
  have biasLower (i : α) : 0 < b i := by
    have entry := coordinate_le_total u hu i
    have bound1 := mul_le_mul_of_nonneg_right entry cutLower
    have bound2 := mul_le_mul_of_nonneg_left cutUpper hU
    dsimp [b]
    nlinarith [wLower i]
  have biasUpper (i : α) : b i ≤ W := by
    have product := mul_nonneg (hu i) cutLower
    dsimp [b]
    linarith [wUpper i]
  have slopeBound := sum_squares_bound u hu
  have hsmall : (∑ i, (u i)^2) < 1/2 := lt_of_le_of_lt slopeBound curvature
  have dotBound : (∑ i, u i*b i) ≤ U*W := by
    calc
      (∑ i, u i*b i) ≤ ∑ i, u i*W :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (biasUpper i) (hu i)
      _ = U*W := by rw [← Finset.sum_mul]
  refine ⟨biasLower,?_⟩
  apply two_fixed_from_crossing select u b hu (fun i => le_of_lt (biasLower i))
    (by linarith) s t cut
  · intro z hz upper
    have denom : 0 < 1-∑ i, (u i)^2 := by linarith
    have product := (le_div_iff₀ denom).mp upper
    have zUpper : z ≤ 2*U*W := by nlinarith
    have near (i : α) : |lineScore u b z i-w i| < radius := by
      have bound := line_perturbation_bound u w hu W cut z cutLower hz cutUpper zUpper i
      change 4*U^2*W < radius at small
      have hUW : 0 ≤ U^2*W := mul_nonneg (sq_nonneg U) hW
      exact lt_of_le_of_lt bound (by nlinarith)
    have order := locality (lineScore u b z) near
    have factor : lineScore u b z q-lineScore u b z p = (u q-u p)*(z-cut) := by
      dsimp [lineScore,b]
      rw [tie]
      ring
    rcases order with ⟨side,selected⟩ | ⟨side,selected⟩
    · refine Or.inl ⟨?_,selected⟩
      by_contra h
      have prod := mul_pos (sub_pos.mpr slopes) (show 0 < z-cut by linarith)
      nlinarith
    · refine Or.inr ⟨?_,selected⟩
      by_contra h
      have prod := mul_pos (sub_pos.mpr slopes) (show 0 < cut-z by linarith)
      nlinarith
  · rw [signal_at_cutoff]
    dsimp [cut]
    linarith
  · rw [signal_at_cutoff]
    dsimp [cut]
    linarith

/-- Two real fixed points can be realized at an arbitrarily small
    scale in an exactly prescribed positive rank-one direction. -/
theorem directional_wall_multiplicity
    (select : (α → ℝ) → Finset α) (s t : Finset α) (p q : α)
    (v w : α → ℝ) (W : ℝ)
    (hv : ∀ i, 0 < v i) (lower : ∀ i, 1 ≤ w i) (upper : ∀ i, w i ≤ W)
    (tie : w p = w q) (slopes : v p < v q)
    (gap : branchOffset s v w < branchOffset t v w)
    (locality : ∀ y, (∀ i, |y i-w i| < (1/4 : ℝ)) →
      (y q ≤ y p ∧ select y = s) ∨ (y p ≤ y q ∧ select y = t))
    (epsilon rho : ℝ) (hepsilon : 0 < epsilon) (hrho : 0 < rho) :
    ∃ (h : ℝ) (b : α → ℝ), 0 < h ∧ h < epsilon ∧ (∀ i, 0 < b i) ∧
      (∀ i, (∑ j, |vecMulVec (fun i => h*v i) (fun i => h*v i) i j|) < min rho (1/2)) ∧
      ∃ x y, x ≠ y ∧
        retain (select (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x ∧
        retain (select (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ y+b))
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ y+b) = y := by
  let V := ∑ i, v i
  have Vpos : 0 < V := Finset.sum_pos' (fun i _ => le_of_lt (hv i)) ⟨p,Finset.mem_univ p,hv p⟩
  have hW : 0 ≤ W := (by norm_num : (0 : ℝ) ≤ 1).trans ((lower p).trans (upper p))
  obtain ⟨h,hpos,curvature,small,normBound⟩ := exists_small_scaling V W (1/4)
    (min rho ((epsilon*V)^2)) hW (by norm_num)
    (lt_min hrho (sq_pos_of_pos (mul_pos hepsilon Vpos)))
  have epsBound : (h*V)^2 < (epsilon*V)^2 := normBound.trans_le (min_le_right _ _)
  have hUpper : h < epsilon := by
    by_contra hge
    have product := mul_le_mul_of_nonneg_right (le_of_not_gt hge) (le_of_lt Vpos)
    have hp := mul_pos hpos Vpos
    have ep := mul_pos hepsilon Vpos
    nlinarith
  let u := fun i => h*v i
  have hu (i : α) : 0 < u i := mul_pos hpos (hv i)
  have total : (∑ i, u i) = h*V := by simp only [u,V,Finset.mul_sum]
  have localGap : branchOffset s u w < branchOffset t u w := by
    simp only [u,offset_scale]
    exact mul_lt_mul_of_pos_left gap hpos
  have certificate := two_fixed_near_tied_scores select s t p q u w W (1/4)
    (fun i => le_of_lt (hu i)) lower upper tie (mul_lt_mul_of_pos_left slopes hpos) localGap
    (by simpa only [total] using curvature) (by norm_num)
    (by simpa only [total] using small) locality
  dsimp only at certificate
  refine ⟨h,_,hpos,hUpper,certificate.1,?_,certificate.2⟩
  intro i
  have row := rankOne_row_bound u (fun j => le_of_lt (hu j)) i
  rw [total] at row
  exact lt_min (lt_of_le_of_lt row (normBound.trans_le (min_le_left _ _)))
    (lt_of_le_of_lt row curvature)

#print axioms two_fixed_from_crossing
#print axioms directional_wall_multiplicity
end
end ZcvidRankOneMultiplicity
