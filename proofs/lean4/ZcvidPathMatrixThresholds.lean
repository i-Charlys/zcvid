import ZcvidPathMatrixBranches

namespace ZcvidPathMatrixThresholds
open Matrix Filter Topology ZcvidRealFixedPoint ZcvidPathPhase ZcvidPathMatrixBranches
noncomputable section

/-- Equality of two upper envelopes near the positive axis determines
    the active affine form, including its transverse coefficient. -/
theorem affine_max_axis (A B C D U V : ℝ) (gap : C < A) (up : 0 < U)
    (same : ∀ r : ℝ, 0 < r → max (A+B*r) (C+D*r) = max U (V*r)) :
    A = U ∧ B = 0 := by
  have evLeft : ∀ᶠ r in 𝓝 (0 : ℝ), C+D*r < A+B*r := by
    apply (show ContinuousAt (fun r : ℝ => C+D*r) 0 by fun_prop).eventually_lt
      (show ContinuousAt (fun r : ℝ => A+B*r) 0 by fun_prop)
    simpa using gap
  have evRight : ∀ᶠ r in 𝓝 (0 : ℝ), V*r < U := by
    apply (show ContinuousAt (fun r : ℝ => V*r) 0 by fun_prop).eventually_lt continuousAt_const
    simpa using up
  obtain ⟨delta,positive,inside⟩ := Metric.eventually_nhds_iff.mp (evLeft.and evRight)
  have insideHalf := inside (show dist (delta/2) (0 : ℝ) < delta by
    rw [Real.dist_eq,sub_zero,abs_of_pos (by positivity)]; linarith)
  have insideQuarter := inside (show dist (delta/4) (0 : ℝ) < delta by
    rw [Real.dist_eq,sub_zero,abs_of_pos (by positivity)]; linarith)
  have one := same (delta/2) (by positivity)
  have two := same (delta/4) (by positivity)
  rw [max_eq_left (le_of_lt insideHalf.1),max_eq_left (le_of_lt insideHalf.2)] at one
  rw [max_eq_left (le_of_lt insideQuarter.1),max_eq_left (le_of_lt insideQuarter.2)] at two
  have zero : B = 0 := by nlinarith
  exact ⟨by simpa [zero] using one,zero⟩

theorem universal_unique_implies_max_thresholds (a c d g e f l r : ℝ)
    (den : leafDen a d f ≠ 0) (dc : 0 < 1-c) (de : 0 < 1-e) (dg : 0 < 1-g)
    (hl : 0 < l) (_hr : 0 < r)
    (unique : ∀ m : ℝ, 0 < m → ∃! x,
      pathProject (matrix a c d g e f *ᵥ x+bias l m r) = x) :
    max (L0 a c d e f l r) (L2 a c d e f l r) =
      max ((1-g)/(1-c)*l) ((1-g)/(1-e)*r) := by
  let L := max (L0 a c d e f l r) (L2 a c d e f l r)
  let C := max ((1-g)/(1-c)*l) ((1-g)/(1-e)*r)
  have cp : 0 < C := (mul_pos (div_pos dg dc) hl).trans_le (le_max_left _ _)
  have noBoth (m : ℝ) (mp : 0 < m) (leaves : leafValid a c d e f l m r)
      (center : centerValid c g e l m r) : False := by
    obtain ⟨z,_,only⟩ := unique m mp
    have left := only _ (leaf_valid_fixed a c d g e f l m r den leaves)
    have right := only _ (center_valid_fixed a c d g e f l m r dc de dg center)
    have same := congrFun (left.trans right.symm) 1
    change (0 : ℝ) = m/(1-g) at same
    have pos := div_pos mp dg
    linarith
  by_contra different
  rcases lt_or_gt_of_ne different with less | greater
  · change L < C at less
    let m := (max L 0+C)/2
    have lm : L < m := by dsimp [m]; linarith [le_max_left L 0,max_lt_iff.mpr ⟨less,cp⟩]
    have mc : m < C := by dsimp [m]; linarith [max_lt_iff.mpr ⟨less,cp⟩]
    have mp : 0 < m := by dsimp [m]; linarith [le_max_right L 0]
    obtain ⟨x,hx,_⟩ := unique m mp
    rcases (fixed_iff_branches a c d g e f l m r den dc de dg x).mp hx with left | right
    · rcases left.1 with le | lt
      · have bound := le_max_left (L0 a c d e f l r) (L2 a c d e f l r)
        change _ ≤ L at bound
        linarith
      · have bound := le_max_right (L0 a c d e f l r) (L2 a c d e f l r)
        change _ ≤ L at bound
        linarith
    · have bound : C ≤ m := max_le_iff.mpr ⟨le_of_lt right.1.1,right.1.2⟩
      linarith
  · change C < L at greater
    let m := (C+L)/2
    have mp : 0 < m := by dsimp [m]; linarith
    have cm : C < m := by dsimp [m]; linarith
    have ml : m < L := by dsimp [m]; linarith
    apply noBoth m mp
    · rcases lt_max_iff.mp ml with left | right
      · exact Or.inl (le_of_lt left)
      · exact Or.inr right
    · exact ⟨lt_of_le_of_lt (le_max_left _ _) cm,le_of_lt (lt_of_le_of_lt (le_max_right _ _) cm)⟩

def A0 (a c d e f : ℝ) : ℝ := ((1-c)*(1-f)-e*d)/leafDen a d f
def B0 (a c d e f : ℝ) : ℝ := ((1-c)*d-e*(1-a))/leafDen a d f
def A2 (a c d e f : ℝ) : ℝ := (-c*(1-f)+(1-e)*d)/leafDen a d f
def B2 (a c d e f : ℝ) : ℝ := (-c*d+(1-e)*(1-a))/leafDen a d f

theorem L0_expand (a c d e f l r : ℝ) :
    L0 a c d e f l r = A0 a c d e f*l+B0 a c d e f*r := by
  unfold L0 leaf0 leaf2 A0 B0
  ring
theorem L2_expand (a c d e f l r : ℝ) :
    L2 a c d e f l r = A2 a c d e f*l+B2 a c d e f*r := by
  unfold L2 leaf0 leaf2 A2 B2
  ring

theorem unique_implies_coefficient_identities (a c d g e f : ℝ)
    (den : 0 < leafDen a d f) (dc : 0 < 1-c) (de : 0 < 1-e) (dg : 0 < 1-g)
    (leftMargin : 0 < 1-f-d) (rightMargin : 0 < 1-a-d)
    (unique : ∀ l m r : ℝ, 0 < l → 0 < m → 0 < r → ∃! x,
      pathProject (matrix a c d g e f *ᵥ x+bias l m r) = x) :
    A0 a c d e f = (1-g)/(1-c) ∧ B0 a c d e f = 0 ∧
      A2 a c d e f = 0 ∧ B2 a c d e f = (1-g)/(1-e) := by
  have gapLeft : A2 a c d e f < A0 a c d e f := by
    apply (div_lt_div_iff_of_pos_right den).mpr
    nlinarith
  have gapRight : B0 a c d e f < B2 a c d e f := by
    apply (div_lt_div_iff_of_pos_right den).mpr
    nlinarith
  have left := affine_max_axis (A0 a c d e f) (B0 a c d e f)
    (A2 a c d e f) (B2 a c d e f) ((1-g)/(1-c)) ((1-g)/(1-e))
    gapLeft (div_pos dg dc) (by
      intro r rp
      have same := universal_unique_implies_max_thresholds a c d g e f 1 r
        (ne_of_gt den) dc de dg (by norm_num) rp (fun m mp => unique 1 m r (by norm_num) mp rp)
      simpa only [L0_expand,L2_expand,mul_one] using same)
  have right := affine_max_axis (B2 a c d e f) (A2 a c d e f)
    (B0 a c d e f) (A0 a c d e f) ((1-g)/(1-e)) ((1-g)/(1-c))
    gapRight (div_pos dg de) (by
      intro l lp
      have same := universal_unique_implies_max_thresholds a c d g e f l 1
        (ne_of_gt den) dc de dg lp (by norm_num) (fun m mp => unique l m 1 lp mp (by norm_num))
      simpa only [L0_expand,L2_expand,mul_one,max_comm,add_comm] using same)
  exact ⟨left.1,left.2,right.2,right.1⟩

theorem coefficient_identities_unique (a c d g e f : ℝ)
    (den : leafDen a d f ≠ 0) (dc : 0 < 1-c) (de : 0 < 1-e) (dg : 0 < 1-g)
    (identities : A0 a c d e f = (1-g)/(1-c) ∧ B0 a c d e f = 0 ∧
      A2 a c d e f = 0 ∧ B2 a c d e f = (1-g)/(1-e))
    (l m r : ℝ) : ∃! x, pathProject (matrix a c d g e f *ᵥ x+bias l m r) = x := by
  have left : L0 a c d e f l r = (1-g)/(1-c)*l := by
    rw [L0_expand,identities.1,identities.2.1]
    ring
  have right : L2 a c d e f l r = (1-g)/(1-e)*r := by
    rw [L2_expand,identities.2.2.1,identities.2.2.2]
    ring
  have complementary : leafValid a c d e f l m r ↔ ¬ centerValid c g e l m r := by
    simp only [leafValid,centerValid,left,right,not_and_or,not_lt,not_le]
  by_cases leaves : leafValid a c d e f l m r
  · refine ⟨leafPoint a d f l r,leaf_valid_fixed a c d g e f l m r den leaves,?_⟩
    intro x hx
    rcases (fixed_iff_branches a c d g e f l m r den dc de dg x).mp hx with hl | hc
    · exact hl.2
    · exact ((complementary.mp leaves) hc.1).elim
  · have center : centerValid c g e l m r := by
      by_contra outside
      exact leaves (complementary.mpr outside)
    refine ⟨centerPoint g m,center_valid_fixed a c d g e f l m r dc de dg center,?_⟩
    intro x hx
    rcases (fixed_iff_branches a c d g e f l m r den dc de dg x).mp hx with hl | hc
    · exact (leaves hl.1).elim
    · exact hc.2

#print axioms affine_max_axis
#print axioms unique_implies_coefficient_identities
#print axioms coefficient_identities_unique
end
end ZcvidPathMatrixThresholds
