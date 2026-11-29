import ZcvidRealFixedPoint

namespace ZcvidRealRankOneObstruction
open Matrix ZcvidRealFixedPoint
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def lineScore (u b : α → ℝ) (t : ℝ) : α → ℝ :=
  fun i => b i + u i*t

def branchSignal (s : Finset α) (u b : α → ℝ) (t : ℝ) : ℝ :=
  ∑ i, if i ∈ s then u i * (b i + u i*t) else 0

def branchOffset (s : Finset α) (u b : α → ℝ) : ℝ :=
  ∑ i, if i ∈ s then u i*b i else 0

def branchSlope (s : Finset α) (u : α → ℝ) : ℝ :=
  ∑ i, if i ∈ s then (u i)^2 else 0

def response (select : (α → ℝ) → Finset α) (u b : α → ℝ) (t : ℝ) : ℝ :=
  branchSignal (select (lineScore u b t)) u b t

omit [DecidableEq α] in
theorem rankOne_scores (u b x : α → ℝ) :
    vecMulVec u u *ᵥ x+b = lineScore u b (u ⬝ᵥ x) := by
  ext i
  simp [lineScore,mulVec,vecMulVec,dotProduct,Finset.mul_sum,mul_assoc,add_comm]

theorem signal_retain (s : Finset α) (u b : α → ℝ) (t : ℝ) :
    u ⬝ᵥ retain s (lineScore u b t) = branchSignal s u b t := by
  simp [dotProduct,retain,lineScore,branchSignal,mul_ite]

theorem branch_expand (s : Finset α) (u b : α → ℝ) (t : ℝ) :
    branchSignal s u b t = branchOffset s u b + branchSlope s u*t := by
  unfold branchSignal branchOffset branchSlope
  rw [Finset.sum_mul,← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : i ∈ s <;> simp [h,mul_add,pow_two,mul_assoc]

/-- Exact equivalence with the full vector fixed-point problem.
    The support selector may be any deterministic algorithm. -/
theorem rankOne_fixed_point_iff_scalar (select : (α → ℝ) → Finset α) (u b : α → ℝ) :
    (∃ x, retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x) ↔
      ∃ t, response select u b t = t := by
  constructor
  · rintro ⟨x,hx⟩
    refine ⟨u ⬝ᵥ x,?_⟩
    rw [rankOne_scores] at hx
    have h := congrArg (fun z => u ⬝ᵥ z) hx
    simpa only [signal_retain,response] using h
  · rintro ⟨t,ht⟩
    let x := retain (select (lineScore u b t)) (lineScore u b t)
    have signal : u ⬝ᵥ x = t := by
      simpa only [x,signal_retain,response] using ht
    refine ⟨x,?_⟩
    rw [rankOne_scores,signal]

theorem branch_slope_bound (s : Finset α) (u : α → ℝ) :
    branchSlope s u ≤ ∑ i, (u i)^2 := by
  apply Finset.sum_le_sum
  intro i _
  by_cases h : i ∈ s <;> simp [h,sq_nonneg]

theorem branch_offset_bounds (s : Finset α) (u b : α → ℝ)
    (hu : 0 ≤ u) (hb : 0 ≤ b) :
    0 ≤ branchOffset s u b ∧ branchOffset s u b ≤ ∑ i, u i*b i := by
  constructor
  · apply Finset.sum_nonneg
    intro i _
    split_ifs
    · exact mul_nonneg (hu i) (hb i)
    · exact le_rfl
  · apply Finset.sum_le_sum
    intro i _
    by_cases h : i ∈ s <;> simp [h,mul_nonneg (hu i) (hb i)]

/-- Every possible fixed point lies in this explicit scalar interval,
    uniformly over all output supports. No matrix inverse is assumed. -/
theorem scalar_fixed_bounds (select : (α → ℝ) → Finset α) (u b : α → ℝ)
    (hu : 0 ≤ u) (hb : 0 ≤ b) (small : (∑ i, (u i)^2) < 1)
    {t : ℝ} (fixed : response select u b t = t) :
    0 ≤ t ∧ t ≤ (∑ i, u i*b i)/(1-∑ i, (u i)^2) := by
  let s := select (lineScore u b t)
  have slope := branch_slope_bound s u
  have offset := branch_offset_bounds s u b hu hb
  have eqn : branchOffset s u b + branchSlope s u*t = t := by
    simpa only [response,branch_expand,s] using fixed
  have denom : 0 < 1-branchSlope s u := by linarith
  have value : t = branchOffset s u b/(1-branchSlope s u) :=
    (eq_div_iff (ne_of_gt denom)).mpr (by nlinarith)
  have ht : 0 ≤ t := by rw [value]; exact div_nonneg offset.1 (le_of_lt denom)
  refine ⟨ht,(le_div_iff₀ (by linarith : 0 < 1-∑ i, (u i)^2)).mpr ?_⟩
  have product := mul_le_mul_of_nonneg_right slope ht
  nlinarith

/-- A finite two-support certificate proves nonexistence of a real
    vector fixed point for the actual rank-one matrix. -/
theorem rankOne_no_fixed_from_crossing (select : (α → ℝ) → Finset α)
    (u b : α → ℝ) (hu : 0 ≤ u) (hb : 0 ≤ b)
    (small : (∑ i, (u i)^2) < 1) (s t : Finset α) (cut : ℝ)
    (locality : ∀ z, 0 ≤ z → z ≤ (∑ i, u i*b i)/(1-∑ i, (u i)^2) →
      (z ≤ cut ∧ select (lineScore u b z) = s) ∨
      (cut ≤ z ∧ select (lineScore u b z) = t))
    (left : cut < branchSignal s u b cut)
    (right : branchSignal t u b cut < cut) :
    ¬ ∃ x, retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x := by
  intro existsX
  obtain ⟨z,fixed⟩ := (rankOne_fixed_point_iff_scalar select u b).mp existsX
  obtain ⟨lower,upper⟩ := scalar_fixed_bounds select u b hu hb small fixed
  rw [branch_expand] at left right
  rcases locality z lower upper with ⟨side,hs⟩ | ⟨side,ht⟩
  · have eqn : branchOffset s u b + branchSlope s u*z = z := by
      simpa only [response,hs,branch_expand] using fixed
    have slope := branch_slope_bound s u
    have product := mul_nonneg (show 0 ≤ 1-branchSlope s u by linarith)
      (show 0 ≤ cut-z by linarith)
    nlinarith
  · have eqn : branchOffset t u b + branchSlope t u*z = z := by
      simpa only [response,ht,branch_expand] using fixed
    have slope := branch_slope_bound t u
    have product := mul_nonneg (show 0 ≤ 1-branchSlope t u by linarith)
      (show 0 ≤ z-cut by linarith)
    nlinarith

omit [DecidableEq α] in
theorem coordinate_le_total (u : α → ℝ) (hu : 0 ≤ u) (i : α) :
    u i ≤ ∑ j, u j :=
  Finset.single_le_sum (fun j _ => hu j) (Finset.mem_univ i)

omit [DecidableEq α] in
theorem sum_squares_bound (u : α → ℝ) (hu : 0 ≤ u) :
    (∑ i, (u i)^2) ≤ (∑ i, u i)^2 := by
  calc
    (∑ i, (u i)^2) ≤ ∑ i, u i*(∑ j, u j) := by
      apply Finset.sum_le_sum
      intro i _
      have h := mul_le_mul_of_nonneg_left (coordinate_le_total u hu i) (hu i)
      simpa only [pow_two] using h
    _ = (∑ i, u i)^2 := by rw [← Finset.sum_mul,pow_two]

omit [DecidableEq α] in
theorem rankOne_row_bound (u : α → ℝ) (hu : 0 ≤ u) (i : α) :
    (∑ j, |vecMulVec u u i j|) ≤ (∑ j, u j)^2 := by
  have nonnegative : 0 ≤ ∑ j, u j := Finset.sum_nonneg fun j _ => hu j
  simp only [vecMulVec_apply,abs_of_nonneg (mul_nonneg (hu i) (hu _))]
  rw [← Finset.mul_sum]
  simpa only [pow_two] using
    mul_le_mul_of_nonneg_right (coordinate_le_total u hu i) nonnegative

omit [Fintype α] [DecidableEq α] in
theorem rankOne_psd (u : α → ℝ) : (vecMulVec u u).PosSemidef := by
  simpa using Matrix.posSemidef_vecMulVec_self_star u

omit [DecidableEq α] in
/-- Explicit control of every score displacement inside the entire
    candidate fixed-point interval. -/
theorem line_perturbation_bound (u w : α → ℝ) (hu : 0 ≤ u)
    (W cut z : ℝ) (hcut : 0 ≤ cut) (hz : 0 ≤ z)
    (cutUpper : cut ≤ (∑ i, u i)*W)
    (zUpper : z ≤ 2*(∑ i, u i)*W) (i : α) :
    |lineScore u (fun j => w j-u j*cut) z i-w i| ≤
      3*(∑ j, u j)^2*W := by
  have hU : 0 ≤ ∑ j, u j := Finset.sum_nonneg fun j _ => hu j
  have ab : |z-cut| ≤ z+cut := abs_le.mpr ⟨by linarith,by linarith⟩
  have algebra : lineScore u (fun j => w j-u j*cut) z i-w i = u i*(z-cut) := by
    simp only [lineScore]
    ring
  rw [algebra,abs_mul,abs_of_nonneg (hu i)]
  calc
    u i*|z-cut| ≤ (∑ j, u j)*|z-cut| :=
      mul_le_mul_of_nonneg_right (coordinate_le_total u hu i) (abs_nonneg _)
    _ ≤ (∑ j, u j)*(z+cut) := mul_le_mul_of_nonneg_left ab hU
    _ ≤ 3*(∑ j, u j)^2*W := by
      have h := mul_nonneg hU (show 0 ≤ 3*(∑ j, u j)*W-(z+cut) by linarith)
      nlinarith

theorem signal_at_cutoff (s : Finset α) (u w : α → ℝ) (cut : ℝ) :
    branchSignal s u (fun i => w i-u i*cut) cut = branchOffset s u w := by
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : i ∈ s <;> simp [h]

/-- A selector that changes between two supports across one local score
    tie admits this explicit, small, positive rank-one obstruction.
    The locality hypothesis describes only the selector near its tie. -/
theorem no_fixed_near_tied_scores (select : (α → ℝ) → Finset α)
    (s t : Finset α) (p q : α) (u w : α → ℝ) (W radius : ℝ)
    (hu : 0 ≤ u) (wLower : ∀ i, 1 ≤ w i) (wUpper : ∀ i, w i ≤ W)
    (tie : w p = w q) (slopes : u p < u q)
    (gap : branchOffset t u w < branchOffset s u w)
    (curvature : (∑ i, u i)^2 < 1/2) (radiusUpper : radius ≤ 1)
    (small : 4*(∑ i, u i)^2*W < radius)
    (locality : ∀ y, (∀ i, |y i-w i| < radius) →
      (y q ≤ y p ∧ select y = s) ∨ (y p ≤ y q ∧ select y = t)) :
    let cut := (branchOffset s u w+branchOffset t u w)/2
    let b := fun i => w i-u i*cut
    (∀ i, 0 < b i) ∧
    ¬ ∃ x, retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x := by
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
  apply rankOne_no_fixed_from_crossing select u b hu (fun i => le_of_lt (biasLower i))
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

omit [Fintype α] [DecidableEq α] in
/-- Quantitative scaling works for every prescribed positive norm bound. -/
theorem exists_small_scaling (V W radius rho : ℝ)
    (hW : 0 ≤ W) (hradius : 0 < radius) (hrho : 0 < rho) :
    ∃ h : ℝ, 0 < h ∧ (h*V)^2 < 1/2 ∧
      4*(h*V)^2*W < radius ∧ (h*V)^2 < rho := by
  let q := min (1/4 : ℝ) (min rho (radius/(8*(W+1))))
  have den : 0 < 8*(W+1) := by linarith
  have hq : 0 < q := lt_min (by norm_num) (lt_min hrho (div_pos hradius den))
  have qQuarter : q ≤ 1/4 := min_le_left _ _
  have qRho : q ≤ rho := (min_le_right _ _).trans (min_le_left _ _)
  have qRadius : q ≤ radius/(8*(W+1)) := (min_le_right _ _).trans (min_le_right _ _)
  let h := q/(V^2+1)
  have denom : 0 < V^2+1 := by nlinarith [sq_nonneg V]
  have hp : 0 < h := div_pos hq denom
  have eqn : h*(V^2+1) = q := div_mul_cancel₀ _ (ne_of_gt denom)
  have product := mul_nonneg (le_of_lt hp) (sq_nonneg V)
  have hle : h ≤ 1 := by nlinarith
  have square := mul_nonneg (sq_nonneg V) (show 0 ≤ h-h^2 by nlinarith)
  have smallSquare : (h*V)^2 < q := by nlinarith
  have radiusBound := (le_div_iff₀ den).mp qRadius
  have nonnegative := mul_nonneg (le_of_lt hq) hW
  have scaleW := mul_le_mul_of_nonneg_right (le_of_lt smallSquare) hW
  refine ⟨h,hp,?_,?_,lt_of_lt_of_le smallSquare qRho⟩
  · linarith
  · nlinarith

theorem offset_scale (s : Finset α) (v w : α → ℝ) (h : ℝ) :
    branchOffset s (fun i => h*v i) w = h*branchOffset s v w := by
  unfold branchOffset
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  by_cases member : i ∈ s <;> simp [member,mul_assoc]

/-- A local adjacent-score obstruction yields positive rank-one matrices
    of arbitrarily small row norm, with no real vector fixed point. -/
theorem arbitrarily_small_rankOne_obstruction
    (select : (α → ℝ) → Finset α) (s t : Finset α) (p q : α)
    (v w : α → ℝ) (W radius : ℝ)
    (hv : ∀ i, 0 < v i) (wLower : ∀ i, 1 ≤ w i) (wUpper : ∀ i, w i ≤ W)
    (tie : w p = w q) (slopes : v p < v q)
    (gap : branchOffset t v w < branchOffset s v w)
    (radiusPositive : 0 < radius) (radiusUpper : radius ≤ 1)
    (locality : ∀ y, (∀ i, |y i-w i| < radius) →
      (y q ≤ y p ∧ select y = s) ∨ (y p ≤ y q ∧ select y = t))
    (rho : ℝ) (hrho : 0 < rho) :
    ∃ (u b : α → ℝ),
      (∀ i, 0 < u i) ∧ (vecMulVec u u).PosSemidef ∧
      (∀ i, (∑ j, |vecMulVec u u i j|) < min rho (1/2)) ∧ (∀ i, 0 < b i) ∧
      ¬ ∃ x, retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x := by
  have hW : 0 ≤ W := (show (0 : ℝ) ≤ 1 by norm_num).trans ((wLower p).trans (wUpper p))
  obtain ⟨h,hpos,curvature,small,normBound⟩ :=
    exists_small_scaling (∑ i, v i) W radius rho hW radiusPositive hrho
  let u := fun i => h*v i
  have hu (i : α) : 0 < u i := mul_pos hpos (hv i)
  have total : (∑ i, u i) = h*(∑ i, v i) := by simp only [u,Finset.mul_sum]
  have localGap : branchOffset t u w < branchOffset s u w := by
    simp only [u,offset_scale]
    exact mul_lt_mul_of_pos_left gap hpos
  have localSlopes : u p < u q := mul_lt_mul_of_pos_left slopes hpos
  have cert := no_fixed_near_tied_scores select s t p q u w W radius
    (fun i => le_of_lt (hu i)) wLower wUpper tie localSlopes localGap
    (by simpa only [total] using curvature) radiusUpper
    (by simpa only [total] using small) locality
  dsimp only at cert
  refine ⟨u,(fun i => w i-u i*((branchOffset s u w+branchOffset t u w)/2)),
    hu,rankOne_psd u,?_,cert.1,cert.2⟩
  intro i
  have row := rankOne_row_bound u (fun i => le_of_lt (hu i)) i
  exact lt_min
    (lt_of_le_of_lt row (by simpa only [total] using normBound))
    (lt_of_le_of_lt row (by simpa only [total] using curvature))

#print axioms rankOne_fixed_point_iff_scalar
#print axioms scalar_fixed_bounds
#print axioms rankOne_no_fixed_from_crossing
#print axioms line_perturbation_bound
#print axioms no_fixed_near_tied_scores
#print axioms arbitrarily_small_rankOne_obstruction
end
end ZcvidRealRankOneObstruction
