import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Ring
import Mathlib.Topology.Order.Compact
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Topology.Instances.Matrix
import Mathlib.Algebra.Order.Star.Real

/- Uses Mathlib v4.36.0. From proofs/.mathlib4 run
   lake env lean ../lean4/ZcvidRealFixedPoint.lean -/
namespace ZcvidRealFixedPoint
open Matrix

noncomputable section

def pathVector : Fin 3 → ℝ := ![1/5,3/10,1/5]
def pathBias : Fin 3 → ℝ := ![1,24/25,1]
def pathMatrix : Matrix (Fin 3) (Fin 3) ℝ := vecMulVec pathVector pathVector

theorem pathMatrix_psd : pathMatrix.PosSemidef := by
  apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
  · rw [Matrix.isHermitian_iff_isSymm]
    ext i j
    simp [pathMatrix,vecMulVec,Matrix.transpose_apply,mul_comm]
  · intro x
    simp [pathMatrix,pathVector,vecMulVec,mulVec,dotProduct,Fin.sum_univ_succ]
    nlinarith [sq_nonneg (x 0/5+3*x 1/10+x 2/5)]

theorem pathMatrix_nonnegative (i j : Fin 3) : 0 ≤ pathMatrix i j := by
  fin_cases i <;> fin_cases j <;> norm_num [pathMatrix,pathVector,vecMulVec]

theorem pathMatrix_row_bound (i : Fin 3) :
    ∑ j, |pathMatrix i j| ≤ (21/100 : ℝ) := by
  fin_cases i <;> norm_num [pathMatrix,pathVector,vecMulVec,Fin.sum_univ_succ]

def pathProject (y : Fin 3 → ℝ) : Fin 3 → ℝ :=
  if y 1 ≤ y 0 ∨ y 1 < y 2 then ![y 0,0,y 2] else ![0,y 1,0]

def pathMap (x : Fin 3 → ℝ) : Fin 3 → ℝ :=
  pathProject (pathMatrix *ᵥ x + pathBias)

/-- Full fixed-point equation over the reals, using the actual matrix. -/
theorem pathMap_no_fixed (x : Fin 3 → ℝ) : pathMap x ≠ x := by
  intro h
  unfold pathMap pathProject at h
  split at h
  all_goals
    have h0 := congrFun h 0
    have h1 := congrFun h 1
    have h2 := congrFun h 2
    simp [pathMatrix,pathVector,pathBias,vecMulVec,mulVec,dotProduct,
      Fin.sum_univ_succ] at *
    norm_num at *
  case isTrue cond =>
    rcases cond with hcase | hcase <;> linarith
  case isFalse cond =>
    linarith [cond.1]

/-- All hypotheses and the full real nonexistence conclusion in one statement. -/
theorem real_psd_counterexample :
    ∃ (M : Matrix (Fin 3) (Fin 3) ℝ) (b : Fin 3 → ℝ),
      M.PosSemidef ∧ (∀ i j, 0 ≤ M i j) ∧
      (∀ i, ∑ j, |M i j| < 1) ∧ (∀ i, 0 < b i) ∧
      ¬ ∃ x, pathProject (M *ᵥ x+b) = x := by
  refine ⟨pathMatrix,pathBias,pathMatrix_psd,pathMatrix_nonnegative,?_,?_,?_⟩
  · intro i
    have h := pathMatrix_row_bound i
    linarith
  · intro i
    fin_cases i <;> norm_num [pathBias]
  · rintro ⟨x,h⟩
    exact pathMap_no_fixed x h

variable {n : Type*} [Fintype n]

def energy (M : Matrix n n ℝ) (b x : n → ℝ) : ℝ :=
  (x ⬝ᵥ x - x ⬝ᵥ (M *ᵥ x))/2 - b ⬝ᵥ x

def distanceSquared (x y : n → ℝ) : ℝ := (x-y) ⬝ᵥ (x-y)

theorem energy_projection_identity (M : Matrix n n ℝ) (b x z : n → ℝ)
    (hM : M.IsHermitian) :
    energy M b z - energy M b x =
      (distanceSquared z (M *ᵥ x+b) - distanceSquared x (M *ᵥ x+b))/2 -
      (z-x) ⬝ᵥ (M *ᵥ (z-x))/2 := by
  have cross : z ⬝ᵥ (M *ᵥ x) = x ⬝ᵥ (M *ᵥ z) :=
    hM.isSymm.dotProduct_mulVec_comm
  simp only [energy,distanceSquared,sub_dotProduct,dotProduct_sub,
    dotProduct_add,add_dotProduct,mulVec_sub]
  rw [dotProduct_comm (M *ᵥ x) z, dotProduct_comm (M *ᵥ x) x,
    dotProduct_comm z b, dotProduct_comm x b, cross]
  ring

/-- Any global constrained minimum is an exact Euclidean projection
    of Mx+b when M is PSD. This does not assume convex constraints. -/
theorem minimum_is_projection (M : Matrix n n ℝ) (b x : n → ℝ)
    (K : Set (n → ℝ)) (hM : M.PosSemidef)
    (minimal : ∀ z ∈ K, energy M b x ≤ energy M b z) :
    ∀ z ∈ K, distanceSquared x (M *ᵥ x+b) ≤ distanceSquared z (M *ᵥ x+b) := by
  intro z hz
  have hE := minimal z hz
  have hQ := hM.dotProduct_mulVec_nonneg (z-x)
  simp only [star_trivial] at hQ
  have identity := energy_projection_identity M b x z hM.isHermitian
  linarith

theorem continuous_energy (M : Matrix n n ℝ) (b : n → ℝ) :
    Continuous (energy M b) := by
  have hMx : Continuous (fun x : n → ℝ => M *ᵥ x) :=
    continuous_pi fun _ => continuous_const.dotProduct continuous_id
  exact ((continuous_id.dotProduct continuous_id).sub
    (continuous_id.dotProduct hMx)).div_const 2 |>.sub
      (continuous_const.dotProduct continuous_id)

/-- Strictly positive definite M makes the nearest point at a global
    energy minimum unique, even for a nonconvex constraint set. -/
theorem minimum_unique_projection (M : Matrix n n ℝ) (b x : n → ℝ)
    (K : Set (n → ℝ)) (hM : M.PosDef)
    (minimal : ∀ z ∈ K, energy M b x ≤ energy M b z)
    {z : n → ℝ} (hz : z ∈ K) (hne : z ≠ x) :
    distanceSquared x (M *ᵥ x+b) < distanceSquared z (M *ᵥ x+b) := by
  have hE := minimal z hz
  have hQ := hM.dotProduct_mulVec_pos (sub_ne_zero.mpr hne)
  simp only [star_trivial] at hQ
  have identity := energy_projection_identity M b x z hM.isHermitian
  linarith

/-- Complete existence theorem on an arbitrary nonempty compact set,
    for an exact nearest-point selector that preserves that set.
    No convexity and no continuity of H are assumed. -/
theorem compact_projection_fixed_point (M : Matrix n n ℝ) (b : n → ℝ)
    (K : Set (n → ℝ)) (hK : IsCompact K) (hne : K.Nonempty)
    (hM : M.PosSemidef) (H : (n → ℝ) → (n → ℝ))
    (maps : ∀ x ∈ K, H (M *ᵥ x+b) ∈ K)
    (nearest : ∀ x ∈ K, ∀ z ∈ K,
      distanceSquared (H (M *ᵥ x+b)) (M *ᵥ x+b) ≤
        distanceSquared z (M *ᵥ x+b)) :
    ∃ x ∈ K, H (M *ᵥ x+b) = x := by
  obtain ⟨x,hx,hmin⟩ := hK.exists_isMinOn hne (continuous_energy M b).continuousOn
  let z := H (M *ᵥ x+b)
  have hz : z ∈ K := maps x hx
  have lower := (isMinOn_iff.mp hmin) z hz
  have upper := nearest x hx x hx
  have positive := hM.dotProduct_mulVec_nonneg (z-x)
  simp only [star_trivial] at positive
  have identity := energy_projection_identity M b x z hM.isHermitian
  have zero : (z-x) ⬝ᵥ (M *ᵥ (z-x)) = 0 := by
    change distanceSquared z (M *ᵥ x+b) ≤ distanceSquared x (M *ᵥ x+b) at upper
    linarith
  have kernel : M *ᵥ (z-x) = 0 :=
    hM.dotProduct_mulVec_zero_iff.mp (by simpa only [star_trivial] using zero)
  have same : M *ᵥ z+b = M *ᵥ x+b := by
    rw [mulVec_sub] at kernel
    rw [sub_eq_zero.mp kernel]
  refine ⟨z,hz,?_⟩
  rw [same]

#print axioms pathMatrix_psd
#print axioms pathMap_no_fixed
#print axioms real_psd_counterexample
#print axioms energy_projection_identity
#print axioms minimum_is_projection
#print axioms compact_projection_fixed_point

variable [DecidableEq n]

def retain (s : Finset n) (y : n → ℝ) : n → ℝ :=
  fun i => if i ∈ s then y i else 0

def supportScore (s : Finset n) (y : n → ℝ) : ℝ :=
  ∑ i, if i ∈ s then (y i)^2 else 0

def supportBox (s : Finset n) (R : ℝ) : Set (n → ℝ) :=
  Set.univ.pi fun i => if i ∈ s then Set.Icc 0 R else {0}

def familyBox (family : Finset (Finset n)) (R : ℝ) : Set (n → ℝ) :=
  ⋃ s ∈ family, supportBox s R

omit [Fintype n] in
theorem compact_familyBox (family : Finset (Finset n)) (R : ℝ) :
    IsCompact (familyBox family R) := by
  apply family.isCompact_biUnion
  intro s _
  apply isCompact_univ_pi
  intro i
  split_ifs
  · exact isCompact_Icc
  · exact isCompact_singleton

omit [Fintype n] in
theorem supportBox_bounds {s : Finset n} {R : ℝ} {x : n → ℝ}
    (hx : x ∈ supportBox s R) (hR : 0 ≤ R) :
    (∀ i, 0 ≤ x i ∧ x i ≤ R) ∧ (∀ i ∉ s, x i = 0) := by
  have hi (i : n) := hx i (Set.mem_univ i)
  constructor
  · intro i
    by_cases h : i ∈ s
    · simpa [supportBox,h] using hi i
    · have hz : x i = 0 := by simpa [supportBox,h] using hi i
      simp [hz,hR]
  · intro i h
    simpa [supportBox,h] using hi i

omit [Fintype n] in
theorem retain_mem_supportBox (s : Finset n) (y : n → ℝ) (R : ℝ)
    (hy : ∀ i, 0 ≤ y i ∧ y i ≤ R) :
    retain s y ∈ supportBox s R := by
  intro i _
  by_cases h : i ∈ s <;> simp [retain,h,hy i]

theorem retain_distance_identity (s : Finset n) (y : n → ℝ) :
    distanceSquared (retain s y) y + supportScore s y = ∑ i, (y i)^2 := by
  unfold distanceSquared supportScore dotProduct
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : i ∈ s <;> simp [retain,h,pow_two]

theorem retain_distance_le {s : Finset n} {z y : n → ℝ}
    (hz : ∀ i ∉ s, z i = 0) :
    distanceSquared (retain s y) y ≤ distanceSquared z y := by
  apply Finset.sum_le_sum
  intro i _
  by_cases h : i ∈ s
  · simp [retain,h]
    exact mul_self_nonneg _
  · simp [retain,h,hz i h]

/-- Exact support optimization is sufficient for nearest-point projection. -/
theorem best_support_is_projection (family : Finset (Finset n))
    (s : Finset n) (y : n → ℝ) (R : ℝ) (hR : 0 ≤ R)
    (best : ∀ t ∈ family, supportScore t y ≤ supportScore s y) :
    ∀ z ∈ familyBox family R,
      distanceSquared (retain s y) y ≤ distanceSquared z y := by
  intro z hz
  obtain ⟨t,ht,hzt⟩ := Set.mem_iUnion₂.mp hz
  have score := best t ht
  have idS := retain_distance_identity s y
  have idT := retain_distance_identity t y
  have pointwise := retain_distance_le (y := y) ((supportBox_bounds hzt hR).2)
  linarith

omit [DecidableEq n] in
/-- A coordinate box is invariant under the affine map under row budgets. -/
theorem affine_box_bounds (M : Matrix n n ℝ) (b x : n → ℝ) (R : ℝ)
    (hM : ∀ i j, 0 ≤ M i j) (hb : ∀ i, 0 ≤ b i)
    (budget : ∀ i, b i + R * ∑ j, M i j ≤ R)
    (hx : ∀ i, 0 ≤ x i ∧ x i ≤ R) :
    ∀ i, 0 ≤ (M *ᵥ x+b) i ∧ (M *ᵥ x+b) i ≤ R := by
  intro i
  change 0 ≤ (∑ j, M i j*x j) + b i ∧ (∑ j, M i j*x j) + b i ≤ R
  constructor
  · exact add_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (hM i j) (hx j).1) (hb i)
  · have upper : (∑ j, M i j*x j) ≤ ∑ j, M i j*R :=
      Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hx j).2 (hM i j)
    rw [← Finset.sum_mul] at upper
    nlinarith [budget i]

/-- Full analytic existence theorem for finite support families. The
    combinatorial input is exact optimization of retained squared scores. -/
theorem finite_support_fixed_point (family : Finset (Finset n))
    (M : Matrix n n ℝ) (b : n → ℝ) (R : ℝ)
    (hR : 0 ≤ R) (hM : M.PosSemidef) (hnonneg : ∀ i j, 0 ≤ M i j)
    (hb : ∀ i, 0 ≤ b i) (budget : ∀ i, b i + R * ∑ j, M i j ≤ R)
    (select : (n → ℝ) → Finset n)
    (valid : ∀ y, select y ∈ family)
    (optimal : ∀ y, (∀ i, 0 ≤ y i ∧ y i ≤ R) →
      ∀ t ∈ family, supportScore t y ≤ supportScore (select y) y) :
    ∃ x ∈ familyBox family R,
      retain (select (M *ᵥ x+b)) (M *ᵥ x+b) = x := by
  let H := fun y => retain (select y) y
  have bounds {x : n → ℝ} (hx : x ∈ familyBox family R) :
      ∀ i, 0 ≤ x i ∧ x i ≤ R := by
    obtain ⟨s,_,hs⟩ := Set.mem_iUnion₂.mp hx
    exact (supportBox_bounds hs hR).1
  have image_bounds {x : n → ℝ} (hx : x ∈ familyBox family R) :=
    affine_box_bounds M b x R hnonneg hb budget (bounds hx)
  have zero : (fun _ : n => (0 : ℝ)) ∈ familyBox family R := by
    apply Set.mem_iUnion₂.mpr
    refine ⟨select (fun _ => 0),valid _,?_⟩
    have h := retain_mem_supportBox (select (fun _ => 0))
      (fun _ => 0) R (fun _ => ⟨le_rfl,hR⟩)
    have eqzero : retain (select (fun _ => 0)) (fun _ => 0) = (fun _ => 0) := by
      funext i
      simp [retain]
    rw [eqzero] at h
    exact h
  apply compact_projection_fixed_point M b _ (compact_familyBox family R) ⟨_,zero⟩ hM H
  · intro x hx
    exact Set.mem_iUnion₂.mpr ⟨select _,valid _,
      retain_mem_supportBox _ _ _ (image_bounds hx)⟩
  · intro x hx
    exact best_support_is_projection family _ _ R hR (optimal _ (image_bounds hx))

#print axioms finite_support_fixed_point
end
end ZcvidRealFixedPoint
