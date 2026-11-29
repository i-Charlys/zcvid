import ZcvidScoreComparisons
import Mathlib.Order.CompleteLatticeIntervals

namespace ZcvidDirectionalFixedPoint
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction ZcvidRankOneSearch
open ZcvidMatroidGreedy ZcvidGreedyScoreWall ZcvidDirectionalExchange
open ZcvidDirectionalMonotone ZcvidScoreComparisons ZcvidPermutationMonotone
noncomputable section

theorem affine_positive_no_roots (A B L U c s : ℝ)
    (center : L ≤ c ∧ c ≤ U) (inside : L < s ∧ s < U)
    (positive : 0 < A+B*c)
    (noRoot : B ≠ 0 → ¬ (L < -A/B ∧ -A/B < U)) : 0 < A+B*s := by
  by_cases bz : B = 0
  · simpa [bz] using positive
  let r := -A/B
  have root : A+B*r = 0 := by dsimp [r]; field_simp; ring
  by_contra nonpositive
  have sign : A+B*s ≤ 0 := le_of_not_gt nonpositive
  rcases lt_or_gt_of_ne bz with bn | bp
  · have cr : c < r := by
      by_contra h
      have p := mul_nonpos_of_nonpos_of_nonneg (le_of_lt bn) (sub_nonneg.mpr (le_of_not_gt h))
      nlinarith
    have rs : r ≤ s := by
      by_contra h
      have p := mul_pos_of_neg_of_neg bn (sub_neg.mpr (lt_of_not_ge h))
      nlinarith
    exact noRoot bz ⟨center.1.trans_lt cr,rs.trans_lt inside.2⟩
  · have rc : r < c := by
      by_contra h
      have p := mul_nonpos_of_nonneg_of_nonpos (le_of_lt bp) (sub_nonpos.mpr (le_of_not_gt h))
      nlinarith
    have sr : s ≤ r := by
      by_contra h
      have p := mul_pos bp (sub_pos.mpr (lt_of_not_ge h))
      nlinarith
    exact noRoot bz ⟨inside.1.trans_le sr,rc.trans_le center.2⟩

variable {α : Type*} [Fintype α] [DecidableEq α]

omit [DecidableEq α] in
theorem scores_preserve_no_crossings (v b : α → ℝ) (L U c s : ℝ)
    (center : L ≤ c ∧ c ≤ U) (inside : L < s ∧ s < U)
    (noCrossings : ∀ r ∈ scoreCrossings v b, ¬ (L < r ∧ r < U)) :
    ∀ i j, lineScore v b c i < lineScore v b c j →
      lineScore v b s i < lineScore v b s j := by
  intro i j earlier
  have noRoot (nz : v j-v i ≠ 0) :
      ¬ (L < -(b j-b i)/(v j-v i) ∧ -(b j-b i)/(v j-v i) < U) := by
    apply noCrossings
    apply Finset.mem_image.mpr
    refine ⟨(j,i),Finset.mem_filter.mpr ⟨Finset.mem_univ _,sub_ne_zero.mp nz⟩,?_⟩
    congr 1
    ring
  have positive : 0 < (b j-b i)+(v j-v i)*c := by dsimp [lineScore] at earlier; nlinarith
  have h := affine_positive_no_roots (b j-b i) (v j-v i) L U c s center inside positive noRoot
  dsimp [lineScore]
  nlinarith

theorem offset_growth (s : Finset α) (v b : α → ℝ) (x y : ℝ) (hxy : x ≤ y) :
    branchOffset s v (lineScore v b x) ≤ branchOffset s v (lineScore v b y) := by
  apply Finset.sum_le_sum
  intro i _
  by_cases mem : i ∈ s
  · simp only [mem,ite_eq_left,lineScore]
    have := mul_nonneg (sq_nonneg (v i)) (sub_nonneg.mpr hxy)
    nlinarith
  · simp [mem]

theorem response_as_offset (select : (α → ℝ) → Finset α) (v b : α → ℝ) (t : ℝ) :
    response select v b t = branchOffset (select (lineScore v b t)) v (lineScore v b t) := rfl

/-- The actual response is ordered across any interval containing no
    score crossing in its interior. Both endpoints may have many ties. -/
theorem response_no_crossings (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (v b : α → ℝ) (hv : 0 ≤ v) (hb : 0 ≤ b)
    (condition : PrefixExchangeCondition feasible priority v)
    (L U : ℝ) (lower : 0 ≤ L) (times : L ≤ U)
    (noCrossings : ∀ r ∈ scoreCrossings v b, ¬ (L < r ∧ r < U)) :
    response (sortedScan feasible priority) v b L ≤
      response (sortedScan feasible priority) v b U := by
  rcases eq_or_lt_of_le times with rfl | strict
  · rfl
  let mid := (L+U)/2
  have lmid : L < mid := by dsimp [mid]; linarith
  have midu : mid < U := by dsimp [mid]; linarith
  have nonnegL : 0 ≤ lineScore v b L := fun i => add_nonneg (hb i) (mul_nonneg (hv i) lower)
  have nonnegU : 0 ≤ lineScore v b U :=
    fun i => add_nonneg (hb i) (mul_nonneg (hv i) (lower.trans times))
  have preserveL := scores_preserve_no_crossings v b L U L mid ⟨le_rfl,times⟩
    ⟨lmid,midu⟩ noCrossings
  have preserveU := scores_preserve_no_crossings v b L U U mid ⟨times,le_rfl⟩
    ⟨lmid,midu⟩ noCrossings
  have first := signal_comparison_at_common_scores feasible priority nodup full v b
    (lineScore v b L) L mid lmid condition nonnegL (score_order_sorted _ _)
    (sorted_at_base_of_preserved_strict priority _ _ preserveL)
  have second := signal_comparison_at_common_scores feasible priority nodup full v b
    (lineScore v b U) mid U midu condition nonnegU
    (sorted_at_base_of_preserved_strict priority _ _ preserveU) (score_order_sorted _ _)
  have grow := offset_growth (sortedScan feasible priority (lineScore v b mid)) v b L U times
  rw [response_as_offset,response_as_offset]
  exact first.trans (grow.trans second)

/-- Gluing finitely many ordered score intervals needs no continuity
    hypothesis on the response at their endpoints. -/
theorem finite_partition_nondecreasing (walls : Finset ℝ) (F : ℝ → ℝ)
    (step : ∀ L U : ℝ, 0 ≤ L → L ≤ U →
      (∀ r ∈ walls, ¬ (L < r ∧ r < U)) → F L ≤ F U) :
    MonotoneOn F (Set.Ici 0) := by
  classical
  have aux (n : ℕ) : ∀ a b : ℝ, 0 ≤ a → a ≤ b →
      (walls.filter (fun r => a < r ∧ r < b)).card = n → F a ≤ F b := by
    induction n using Nat.strong_induction_on with
    | ind n ih =>
      intro a b ha hab count
      by_cases empty : (walls.filter (fun r => a < r ∧ r < b)) = ∅
      · apply step a b ha hab
        intro r hr between
        have mem : r ∈ walls.filter (fun r => a < r ∧ r < b) :=
          Finset.mem_filter.mpr ⟨hr,between⟩
        rw [empty] at mem
        exact Finset.notMem_empty r mem
      obtain ⟨c,hc⟩ := Finset.nonempty_iff_ne_empty.mpr empty
      obtain ⟨cw,ac,cb⟩ := Finset.mem_filter.mp hc
      have leftSub : walls.filter (fun r => a < r ∧ r < c) ⊆
          walls.filter (fun r => a < r ∧ r < b) := by
        intro r hr
        obtain ⟨hw,ar,rc⟩ := Finset.mem_filter.mp hr
        exact Finset.mem_filter.mpr ⟨hw,ar,rc.trans cb⟩
      have rightSub : walls.filter (fun r => c < r ∧ r < b) ⊆
          walls.filter (fun r => a < r ∧ r < b) := by
        intro r hr
        obtain ⟨hw,cr,rb⟩ := Finset.mem_filter.mp hr
        exact Finset.mem_filter.mpr ⟨hw,ac.trans cr,rb⟩
      have leftStrict : walls.filter (fun r => a < r ∧ r < c) ⊂
          walls.filter (fun r => a < r ∧ r < b) := by
        apply Finset.ssubset_iff_subset_ne.mpr
        refine ⟨leftSub,?_⟩
        intro same
        have cmem : c ∈ walls.filter (fun r => a < r ∧ r < c) := by simpa only [same] using hc
        exact (lt_irrefl c) (Finset.mem_filter.mp cmem).2.2
      have rightStrict : walls.filter (fun r => c < r ∧ r < b) ⊂
          walls.filter (fun r => a < r ∧ r < b) := by
        apply Finset.ssubset_iff_subset_ne.mpr
        refine ⟨rightSub,?_⟩
        intro same
        have cmem : c ∈ walls.filter (fun r => c < r ∧ r < b) := by simpa only [same] using hc
        exact (lt_irrefl c) (Finset.mem_filter.mp cmem).2.1
      have leftCount := (Finset.card_lt_card leftStrict).trans_eq count
      have rightCount := (Finset.card_lt_card rightStrict).trans_eq count
      exact (ih _ leftCount a c ha ac.le rfl).trans
        (ih _ rightCount c b (ha.trans ac.le) cb.le rfl)
  intro a ha b _ hab
  exact aux _ a b ha hab rfl

/-- The finite prefix criterion implies monotonicity of the entire real
    response along each nonnegative affine score line. -/
theorem prefix_condition_response_monotone
    (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (v b : α → ℝ) (hv : 0 ≤ v) (hb : 0 ≤ b)
    (condition : PrefixExchangeCondition feasible priority v) :
    MonotoneOn (response (sortedScan feasible priority) v b) (Set.Ici 0) := by
  apply finite_partition_nondecreasing (scoreCrossings v b)
  exact response_no_crossings feasible priority nodup full v b hv hb condition

theorem prefix_condition_scaling (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (v : α → ℝ) (h : ℝ) (hpos : 0 < h) :
    PrefixExchangeCondition feasible priority (fun i => h*v i) ↔
      PrefixExchangeCondition feasible priority v := by
  constructor
  · intro condition pre post p q F nodup perm slopes prefixClosed together
    have bound := condition pre post p q F nodup perm
      (mul_lt_mul_of_pos_left slopes hpos) prefixClosed together
    simp only [offset_scale] at bound
    by_contra contrary
    have prod := mul_pos hpos (sub_pos.mpr (lt_of_not_ge contrary))
    nlinarith
  · intro condition pre post p q F nodup perm slopes prefixClosed together
    have rawSlope : v p < v q := by
      by_contra contrary
      have prod := mul_le_mul_of_nonneg_left (le_of_not_gt contrary) (le_of_lt hpos)
      linarith
    have bound := condition pre post p q F nodup perm
      rawSlope prefixClosed together
    simp only [offset_scale]
    exact mul_le_mul_of_nonneg_left bound (le_of_lt hpos)

/-- A monotone response maps the explicit scalar interval to itself.
    Tarski's least fixed point gives a real vector fixed point, even
    when the greedy map is discontinuous and the family is arbitrary. -/
theorem fixed_point_of_monotone_response (select : (α → ℝ) → Finset α)
    (u b : α → ℝ) (hu : 0 ≤ u) (hb : 0 ≤ b)
    (small : (∑ i, (u i)^2) < 1)
    (monotonic : MonotoneOn (response select u b) (Set.Ici 0)) :
    ∃ x, retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x := by
  let C := ∑ i, (u i)^2
  let B := ∑ i, u i*b i
  let T := B/(1-C)
  have cpos : 0 ≤ C := Finset.sum_nonneg fun i _ => sq_nonneg (u i)
  have bpos : 0 ≤ B := Finset.sum_nonneg fun i _ => mul_nonneg (hu i) (hb i)
  have denom : 0 < 1-C := sub_pos.mpr small
  have tpos : 0 ≤ T := div_nonneg bpos (le_of_lt denom)
  have boundEq : B+C*T = T := by
    have eqn : T*(1-C) = B := div_mul_cancel₀ _ (ne_of_gt denom)
    nlinarith
  have maps (t : ℝ) (ht : 0 ≤ t ∧ t ≤ T) :
      0 ≤ response select u b t ∧ response select u b t ≤ T := by
    let s := select (lineScore u b t)
    have offsets := branch_offset_bounds s u b hu hb
    have slopes := branch_slope_bound s u
    have slopePos : 0 ≤ branchSlope s u := by
      apply Finset.sum_nonneg
      intro i _
      split_ifs <;> positivity
    change 0 ≤ branchSignal s u b t ∧ branchSignal s u b t ≤ T
    rw [branch_expand]
    constructor
    · exact add_nonneg offsets.1 (mul_nonneg slopePos ht.1)
    · have prod := mul_le_mul_of_nonneg_right slopes ht.1
      have prod2 := mul_le_mul_of_nonneg_left ht.2 cpos
      nlinarith
  let : Fact (0 ≤ T) := ⟨tpos⟩
  let f : Set.Icc (0 : ℝ) T →o Set.Icc (0 : ℝ) T :=
    { toFun := fun t => ⟨response select u b t,maps t t.property⟩
      monotone' := fun x y hxy => monotonic x.property.1 y.property.1 hxy }
  have fixed := congrArg Subtype.val f.map_lfp
  apply (rankOne_fixed_point_iff_scalar select u b).mpr
  exact ⟨(f.lfp : ℝ),fixed⟩

/-- Sufficiency holds up to the sharp scalar spectral contraction bound,
    not merely for infinitesimal couplings. -/
theorem prefix_condition_fixed_point (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (u b : α → ℝ) (hu : 0 ≤ u) (hb : 0 ≤ b)
    (condition : PrefixExchangeCondition feasible priority u)
    (small : (∑ i, (u i)^2) < 1) :
    ∃ x, retain (sortedScan feasible priority (vecMulVec u u *ᵥ x+b))
      (vecMulVec u u *ᵥ x+b) = x := by
  apply fixed_point_of_monotone_response _ u b hu hb small
  exact prefix_condition_response_monotone feasible priority nodup full u b hu hb condition

omit [DecidableEq α] in
theorem small_direction_interval (v : α → ℝ) (hv : 0 ≤ v) :
    ∃ epsilon : ℝ, 0 < epsilon ∧ ∀ h : ℝ, 0 < h → h < epsilon →
      (∑ i, (h*v i)^2) < 1 := by
  let V := ∑ i, v i
  have vp : 0 ≤ V := Finset.sum_nonneg fun i _ => hv i
  have den : 0 < V+1 := by linarith
  refine ⟨1/(V+1),div_pos (by norm_num) den,?_⟩
  intro h hpos hsmall
  have scaled : h*(V+1) < 1 := (lt_div_iff₀ den).mp hsmall
  have hVpos : 0 ≤ h*V := mul_nonneg (le_of_lt hpos) vp
  have hVsmall : h*V < 1 := by nlinarith
  have squares := sum_squares_bound (fun i => h*v i)
    (fun i => mul_nonneg (le_of_lt hpos) (hv i))
  have total : (∑ i, h*v i) = h*V := by simp only [V,Finset.mul_sum]
  rw [total] at squares
  nlinarith

/-- Exact classification for a prescribed positive rank-one direction.
    Universal solvability near zero is equivalent to a finite family of
    linear weighted-prefix exchange inequalities. -/
theorem prefix_condition_iff_weak_universal_existence
    (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (v : α → ℝ) (hv : ∀ i, 0 < v i) :
    PrefixExchangeCondition feasible priority v ↔
      ∃ epsilon : ℝ, 0 < epsilon ∧
        ∀ h : ℝ, 0 < h → h < epsilon → ∀ b : α → ℝ, (∀ i, 0 < b i) →
          ∃ x, retain (sortedScan feasible priority
            (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
            (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x := by
  constructor
  · intro condition
    obtain ⟨epsilon,positive,bound⟩ := small_direction_interval v (fun i => le_of_lt (hv i))
    refine ⟨epsilon,positive,?_⟩
    intro h hpos hsmall b hb
    apply prefix_condition_fixed_point feasible priority nodup full _ b
      (fun i => le_of_lt (mul_pos hpos (hv i))) (fun i => le_of_lt (hb i))
    · exact (prefix_condition_scaling feasible priority v h hpos).mpr condition
    · exact bound h hpos hsmall
  · exact weak_universal_existence_implies_prefix_condition feasible priority v hv

/-- The same condition characterizes universal solvability at every
    scale satisfying h² sum(v_i²) < 1. -/
theorem prefix_condition_iff_universal_spectral_existence
    (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (v : α → ℝ) (hv : ∀ i, 0 < v i) :
    PrefixExchangeCondition feasible priority v ↔
      ∀ h : ℝ, 0 < h → (∑ i, (h*v i)^2) < 1 →
        ∀ b : α → ℝ, (∀ i, 0 < b i) →
          ∃ x, retain (sortedScan feasible priority
            (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
            (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x := by
  constructor
  · intro condition h hpos small b hb
    exact prefix_condition_fixed_point feasible priority nodup full _ b
      (fun i => le_of_lt (mul_pos hpos (hv i))) (fun i => le_of_lt (hb i))
      ((prefix_condition_scaling feasible priority v h hpos).mpr condition) small
  · intro universal
    apply (prefix_condition_iff_weak_universal_existence feasible priority nodup full v hv).mpr
    obtain ⟨epsilon,hpos,bound⟩ := small_direction_interval v (fun i => le_of_lt (hv i))
    exact ⟨epsilon,hpos,fun h hh hs b hb => universal h hh (bound h hh hs) b hb⟩

#print axioms prefix_condition_response_monotone
#print axioms prefix_condition_fixed_point
#print axioms prefix_condition_iff_weak_universal_existence
#print axioms prefix_condition_iff_universal_spectral_existence
end
end ZcvidDirectionalFixedPoint
