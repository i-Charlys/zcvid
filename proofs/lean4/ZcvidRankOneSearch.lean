import ZcvidGreedyScoreWall
import Mathlib.Data.Finset.Max

namespace ZcvidRankOneSearch
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidMatroidGreedy ZcvidGreedyScoreWall
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def branchCandidate (s : Finset α) (u b : α → ℝ) : ℝ :=
  branchOffset s u b / (1 - branchSlope s u)

theorem branch_fixed_iff_candidate (s : Finset α) (u b : α → ℝ)
    (small : (∑ i, (u i)^2) < 1) (t : ℝ) :
    branchSignal s u b t = t ↔ t = branchCandidate s u b := by
  have slope := branch_slope_bound s u
  have positive : 0 < 1 - branchSlope s u := by linarith
  rw [branch_expand]
  unfold branchCandidate
  rw [eq_div_iff (ne_of_gt positive)]
  constructor <;> intro h <;> nlinarith

def nextWall (walls : Finset ℝ) (a : ℝ) : ℝ :=
  if h : (walls.filter (a < ·)).Nonempty then (walls.filter (a < ·)).min' h else a

def samples (walls : Finset ℝ) : Finset ℝ :=
  walls ∪ walls.image (fun a => (a + nextWall walls a) / 2)

theorem samples_card (walls : Finset ℝ) : (samples walls).card ≤ 2 * walls.card := by
  exact (Finset.card_union_le _ _).trans (by
    have := Finset.card_image_le (s := walls) (f := fun a => (a + nextWall walls a)/2)
    omega)

/-- Every point in the bounded interval is either sampled directly or
    shares an open wall-free interval with a sampled midpoint. -/
theorem samples_cover (walls : Finset ℝ) (T t : ℝ)
    (zero : 0 ∈ walls) (last : T ∈ walls) (ht : 0 ≤ t) (upper : t ≤ T) :
    ∃ s ∈ samples walls, s = t ∨
      ∃ a ∈ walls, ∃ c ∈ walls,
        a < t ∧ t < c ∧ a < s ∧ s < c ∧
        ∀ w ∈ walls, ¬ (a < w ∧ w < c) := by
  classical
  by_cases member : t ∈ walls
  · exact ⟨t,Finset.mem_union_left _ member,Or.inl rfl⟩
  have lowNonempty : (walls.filter (· ≤ t)).Nonempty :=
    ⟨0,Finset.mem_filter.mpr ⟨zero,ht⟩⟩
  let a := (walls.filter (· ≤ t)).max' lowNonempty
  have amem := Finset.mem_filter.mp ((walls.filter (· ≤ t)).max'_mem lowNonempty)
  have leftT : a < t := lt_of_le_of_ne amem.2 (fun h => member (h ▸ amem.1))
  have nextNonempty : (walls.filter (a < ·)).Nonempty :=
    ⟨T,Finset.mem_filter.mpr ⟨last,leftT.trans_le upper⟩⟩
  let c := (walls.filter (a < ·)).min' nextNonempty
  have cmem := Finset.mem_filter.mp ((walls.filter (a < ·)).min'_mem nextNonempty)
  have tc : t < c := by
    by_contra h
    have ct : c ≤ t := le_of_not_gt h
    have ca : c ≤ a := (walls.filter (· ≤ t)).le_max' c
      (Finset.mem_filter.mpr ⟨cmem.1,ct⟩)
    exact (not_lt_of_ge ca) cmem.2
  have gap : ∀ w ∈ walls, ¬ (a < w ∧ w < c) := by
    intro w hw h
    have cw : c ≤ w := (walls.filter (a < ·)).min'_le w
      (Finset.mem_filter.mpr ⟨hw,h.1⟩)
    exact (not_lt_of_ge cw) h.2
  have next : nextWall walls a = c := by simp only [nextWall,dite_eq_left nextNonempty,c]
  refine ⟨(a+c)/2,?_,Or.inr ⟨a,amem.1,c,cmem.1,leftT,tc,?_,?_,gap⟩⟩
  · apply Finset.mem_union_right
    exact Finset.mem_image.mpr ⟨a,amem.1,by rw [next]⟩
  · linarith
  · linarith

def scoreCrossings (u b : α → ℝ) : Finset ℝ :=
  (Finset.univ.filter (fun ij : α × α => u ij.1 ≠ u ij.2)).image
    (fun ij => (b ij.2 - b ij.1) / (u ij.1 - u ij.2))

def searchWalls (u b : α → ℝ) : Finset ℝ :=
  insert 0 (insert ((∑ i, u i*b i)/(1-∑ i, (u i)^2)) (scoreCrossings u b))

theorem affine_comparison_same (A B a c t s : ℝ)
    (leftT : a < t) (tc : t < c) (leftS : a < s) (sc : s < c)
    (noRoot : B ≠ 0 → ¬ (a < -A/B ∧ -A/B < c)) :
    (0 ≤ A+B*t ↔ 0 ≤ A+B*s) := by
  by_cases bz : B = 0
  · simp [bz]
  have root : A+B*(-A/B) = 0 := by field_simp; ring
  rcases le_or_gt (-A/B) a with ra | ar
  · rcases lt_or_gt_of_ne bz with bn | bp
    · have p1 := mul_neg_of_neg_of_pos bn (show 0 < t-(-A/B) by linarith)
      have p2 := mul_neg_of_neg_of_pos bn (show 0 < s-(-A/B) by linarith)
      constructor <;> intro h <;> nlinarith
    · have p1 := mul_pos bp (show 0 < t-(-A/B) by linarith)
      have p2 := mul_pos bp (show 0 < s-(-A/B) by linarith)
      constructor <;> intro h <;> nlinarith
  · have cr : c ≤ -A/B := le_of_not_gt (fun rc => noRoot bz ⟨ar,rc⟩)
    rcases lt_or_gt_of_ne bz with bn | bp
    · have p1 := mul_pos_of_neg_of_neg bn (show t-(-A/B) < 0 by linarith)
      have p2 := mul_pos_of_neg_of_neg bn (show s-(-A/B) < 0 by linarith)
      constructor <;> intro h <;> nlinarith
    · have p1 := mul_neg_of_pos_of_neg bp (show t-(-A/B) < 0 by linarith)
      have p2 := mul_neg_of_pos_of_neg bp (show s-(-A/B) < 0 by linarith)
      constructor <;> intro h <;> nlinarith

omit [Fintype α] [DecidableEq α] in
theorem scoreOrder_same_comparisons (priority : List α) (y z : α → ℝ)
    (same : ∀ i j, y i ≤ y j ↔ z i ≤ z j) :
    scoreOrder priority y = scoreOrder priority z := by
  unfold scoreOrder
  have comparators : (fun a b => decide (y b ≤ y a)) =
      (fun a b => decide (z b ≤ z a)) := by
    funext a b
    simp only [same b a]
  rw [comparators]

theorem sortedScan_sample_cover (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (u b : α → ℝ) (t : ℝ) (ht : 0 ≤ t)
    (upper : t ≤ (∑ i, u i*b i)/(1-∑ i, (u i)^2)) :
    ∃ s ∈ samples (searchWalls u b),
      sortedScan feasible priority (lineScore u b s) =
        sortedScan feasible priority (lineScore u b t) := by
  classical
  obtain ⟨s,hs,eqn | ⟨a,ha,c,hc,leftT,tc,leftS,sc,gap⟩⟩ := samples_cover
    (searchWalls u b) _ t (by simp [searchWalls]) (by simp [searchWalls]) ht upper
  · exact ⟨s,hs,by rw [eqn]⟩
  refine ⟨s,hs,?_⟩
  have comparisons (i j : α) : lineScore u b t i ≤ lineScore u b t j ↔
      lineScore u b s i ≤ lineScore u b s j := by
    have noRoot (different : u j-u i ≠ 0) :
        ¬ (a < -(b j-b i)/(u j-u i) ∧ -(b j-b i)/(u j-u i) < c) := by
      have rootmem : -(b j-b i)/(u j-u i) ∈ searchWalls u b := by
        apply Finset.mem_insert_of_mem
        apply Finset.mem_insert_of_mem
        apply Finset.mem_image.mpr
        refine ⟨(j,i),Finset.mem_filter.mpr ⟨Finset.mem_univ _,sub_ne_zero.mp different⟩,?_⟩
        congr 1
        ring
      exact gap _ rootmem
    have h := affine_comparison_same (b j-b i) (u j-u i) a c t s leftT tc leftS sc noRoot
    dsimp [lineScore]
    constructor <;> intro hle
    · have pos : 0 ≤ (b j-b i)+(u j-u i)*t := by nlinarith
      have := h.mp pos
      nlinarith
    · have pos : 0 ≤ (b j-b i)+(u j-u i)*s := by nlinarith
      have := h.mpr pos
      nlinarith
  unfold sortedScan
  rw [scoreOrder_same_comparisons priority _ _ comparisons]

/-- Exhaustive finite search on the actual greedy map. No matroid or
    heredity assumption is needed. All score ties are sampled explicitly. -/
theorem rankOne_finite_search (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (u b : α → ℝ) (hu : 0 ≤ u) (hb : 0 ≤ b)
    (small : (∑ i, (u i)^2) < 1) :
    (∃ x, retain (sortedScan feasible priority (vecMulVec u u *ᵥ x+b))
      (vecMulVec u u *ᵥ x+b) = x) ↔
    ∃ s ∈ samples (searchWalls u b),
      let D := sortedScan feasible priority (lineScore u b s)
      let t := branchCandidate D u b
      response (sortedScan feasible priority) u b t = t := by
  rw [rankOne_fixed_point_iff_scalar]
  constructor
  · rintro ⟨t,fixed⟩
    obtain ⟨lower,upper⟩ := scalar_fixed_bounds _ u b hu hb small fixed
    obtain ⟨s,hs,agree⟩ := sortedScan_sample_cover feasible priority u b t lower upper
    refine ⟨s,hs,?_⟩
    have candidate : t = branchCandidate (sortedScan feasible priority (lineScore u b s)) u b := by
      apply (branch_fixed_iff_candidate _ u b small t).mp
      rw [agree]
      exact fixed
    dsimp only
    rw [← candidate]
    exact fixed
  · rintro ⟨s,hs,fixed⟩
    exact ⟨_,fixed⟩

omit [DecidableEq α] in
theorem polynomial_sample_bound (u b : α → ℝ) :
    (samples (searchWalls u b)).card ≤ 2*((Fintype.card α)^2+2) := by
  have crossing : (scoreCrossings u b).card ≤ (Fintype.card α)^2 := by
    exact (Finset.card_image_le).trans ((Finset.card_filter_le _ _).trans (by
      simp [Fintype.card_prod,pow_two]))
  have walls : (searchWalls u b).card ≤ (scoreCrossings u b).card+2 := by
    unfold searchWalls
    have h1 := Finset.card_insert_le 0 (insert ((∑ i, u i*b i)/(1-∑ i, (u i)^2))
      (scoreCrossings u b))
    have h2 := Finset.card_insert_le ((∑ i, u i*b i)/(1-∑ i, (u i)^2)) (scoreCrossings u b)
    omega
  have h := samples_card (searchWalls u b)
  omega

/-- A polynomial-size explicitly specified list contains every real
    vector fixed point, including fixed points on score ties. -/
theorem polynomial_fixed_point_cover (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (u b : α → ℝ) (hu : 0 ≤ u) (hb : 0 ≤ b)
    (small : (∑ i, (u i)^2) < 1) :
    ∃ candidates : Finset (α → ℝ),
      candidates.card ≤ 2*((Fintype.card α)^2+2) ∧
      ∀ x, retain (sortedScan feasible priority (vecMulVec u u *ᵥ x+b))
        (vecMulVec u u *ᵥ x+b) = x → x ∈ candidates := by
  classical
  let candidateAt := fun s =>
    let D := sortedScan feasible priority (lineScore u b s)
    let t := branchCandidate D u b
    retain (sortedScan feasible priority (lineScore u b t)) (lineScore u b t)
  refine ⟨(samples (searchWalls u b)).image candidateAt,
    Finset.card_image_le.trans (polynomial_sample_bound u b),?_⟩
  intro x fixed
  let t := u ⬝ᵥ x
  have vector : retain (sortedScan feasible priority (lineScore u b t)) (lineScore u b t) = x := by
    simpa only [rankOne_scores,t] using fixed
  have scalar : response (sortedScan feasible priority) u b t = t := by
    have h := congrArg (fun z => u ⬝ᵥ z) vector
    simpa only [signal_retain,response,t] using h
  obtain ⟨lower,upper⟩ := scalar_fixed_bounds _ u b hu hb small scalar
  obtain ⟨s,hs,agree⟩ := sortedScan_sample_cover feasible priority u b t lower upper
  have candidate : t = branchCandidate (sortedScan feasible priority (lineScore u b s)) u b := by
    apply (branch_fixed_iff_candidate _ u b small t).mp
    rw [agree]
    exact scalar
  apply Finset.mem_image.mpr
  refine ⟨s,hs,?_⟩
  dsimp only [candidateAt]
  rw [← candidate]
  exact vector

#print axioms rankOne_finite_search
#print axioms polynomial_sample_bound
#print axioms polynomial_fixed_point_cover
end
end ZcvidRankOneSearch
