import ZcvidGraphPsdMultiplicity
import Mathlib.LinearAlgebra.Matrix.Gershgorin

namespace ZcvidGraphMatrixUniqueness
open List Matrix Filter Topology ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidGraphRecognition ZcvidGreedyScoreWall ZcvidGraphUniqueness
open ZcvidMatrixBranch ZcvidGraphPsdMultiplicity
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

/-- Equality of matrix rows on graph edges freezes the greedy support
    on the entire affine image, for arbitrary signed inputs. -/
theorem edge_row_equal_affine_support_constant
    (G : SimpleGraph α) [DecidableRel G.Adj] (priority : List α) (nodup : priority.Nodup)
    (M : Matrix α α ℝ) (b : α → ℝ)
    (rowsEqual : ∀ i j, G.Adj i j → M i = M j) (x : α → ℝ) :
    sortedScan (graphOracle G) priority (M *ᵥ x+b) = sortedScan (graphOracle G) priority b := by
  let u := M *ᵥ x
  have slopesEqual (i j : α) (adjacent : G.Adj i j) : u i = u j := by
    change (M i) ⬝ᵥ x = (M j) ⬝ᵥ x
    rw [rowsEqual i j adjacent]
  have result := edge_equal_support_constant G priority nodup u b slopesEqual 1 0
  have atOne : lineScore u b 1 = M *ᵥ x+b := by ext i; simp [lineScore,u,add_comm]
  have atZero : lineScore u b 0 = b := by ext i; simp [lineScore]
  rw [atOne,atZero] at result
  exact result

theorem unique_fixed_of_constant_affine_support
    (select : (α → ℝ) → Finset α) (K : Matrix α α ℝ) (e : ℝ) (b : α → ℝ) (S : Finset α)
    (invertible : IsUnit (branchMatrix K S e).det)
    (constant : ∀ x, select ((e • K) *ᵥ x+b) = S) :
    ∃! x, retain (select ((e • K) *ᵥ x+b)) ((e • K) *ᵥ x+b) = x := by
  let Y := branchScores K S b 0 e
  let x := retain S Y
  have scoreEquation : Y = (e • K) *ᵥ x+b := by
    simpa [Y,x,perturbedBias,smul_mulVec] using branchScores_equation K S b 0 e invertible
  have selected : select Y = S := by rw [scoreEquation]; exact constant x
  have fixed : retain (select ((e • K) *ᵥ x+b)) ((e • K) *ᵥ x+b) = x := by
    rw [← scoreEquation,selected]
  refine ⟨x,fixed,?_⟩
  intro z hz
  let y := (e • K) *ᵥ z+b
  have represented : retain S y = z := by simpa only [constant] using hz
  have equation : branchMatrix K S e *ᵥ y = b := by
    rw [branchMatrix,sub_mulVec,one_mulVec,smul_mulVec,mask_mulVec,represented]
    dsimp only [y]
    rw [smul_mulVec]
    abel
  have equalScores : y = Y := by
    have multiplied := congrArg (fun v => (branchMatrix K S e)⁻¹ *ᵥ v) equation
    rw [mulVec_mulVec,nonsing_inv_mul _ invertible,one_mulVec] at multiplied
    simpa [Y,branchScores,perturbedBias] using multiplied
  rw [equalScores] at represented
  exact represented.symm

theorem edge_row_equal_unique_fixed
    (G : SimpleGraph α) [DecidableRel G.Adj] (priority : List α) (nodup : priority.Nodup)
    (K : Matrix α α ℝ) (e : ℝ) (b : α → ℝ)
    (rowsEqual : ∀ i j, G.Adj i j → K i = K j)
    (invertible : ∀ S : Finset α, IsUnit (branchMatrix K S e).det) :
    ∃! x, retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ x+b))
      ((e • K) *ᵥ x+b) = x := by
  have scaledRows (i j : α) (adjacent : G.Adj i j) : (e • K) i = (e • K) j := by
    ext k
    have entry := congrFun (rowsEqual i j adjacent) k
    change e*K i k = e*K j k
    rw [entry]
  exact unique_fixed_of_constant_affine_support _ K e b
    (sortedScan (graphOracle G) priority b) (invertible _)
    (edge_row_equal_affine_support_constant G priority nodup (e • K) b scaledRows)

theorem row_budget_branch_invertible (K : Matrix α α ℝ) (e : ℝ)
    (budget : ∀ i, (∑ j, |(e • K) i j|) < 1) (S : Finset α) :
    IsUnit (branchMatrix K S e).det := by
  apply isUnit_iff_ne_zero.mpr
  apply det_ne_zero_of_sum_row_lt_diag
  intro i
  let A := e • maskColumns K S
  have total : (∑ j, |A i j|) < 1 := by
    apply lt_of_le_of_lt (Finset.sum_le_sum fun j _ => ?_) (budget i)
    dsimp [A,maskColumns]
    by_cases present : j ∈ S <;> simp [present]
    positivity
  have off : (∑ j ∈ Finset.univ.erase i, ‖branchMatrix K S e i j‖) =
      ∑ j ∈ Finset.univ.erase i, |A i j| := by
    apply Finset.sum_congr rfl
    intro j hj
    have different : i ≠ j := Ne.symm (Finset.mem_erase.mp hj).1
    simp [branchMatrix,different,A,Real.norm_eq_abs]
  have diagonal : ‖branchMatrix K S e i i‖ = |1-A i i| := by
    simp [branchMatrix,A,Real.norm_eq_abs]
  have eraseSum := Finset.sum_erase_add Finset.univ (fun j => |A i j|) (Finset.mem_univ i)
  have triangle := abs_add_le (1-A i i) (A i i)
  rw [sub_add_cancel] at triangle
  rw [off,diagonal]
  norm_num at triangle
  linarith

theorem edge_row_equal_contractive_unique_fixed
    (G : SimpleGraph α) [DecidableRel G.Adj] (priority : List α) (nodup : priority.Nodup)
    (K : Matrix α α ℝ) (e : ℝ) (b : α → ℝ)
    (rowsEqual : ∀ i j, G.Adj i j → K i = K j)
    (budget : ∀ i, (∑ j, |(e • K) i j|) < 1) :
    ∃! x, retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ x+b))
      ((e • K) *ᵥ x+b) = x :=
  edge_row_equal_unique_fixed G priority nodup K e b rowsEqual
    (row_budget_branch_invertible K e budget)

/-- This sufficiency statement needs neither symmetry nor positivity
    of the matrix, and the small scale is uniform over every signed input. -/
theorem edge_row_equal_weak_signed_uniqueness
    (G : SimpleGraph α) [DecidableRel G.Adj] (priority : List α) (nodup : priority.Nodup)
    (K : Matrix α α ℝ) (rowsEqual : ∀ i j, G.Adj i j → K i = K j) :
    ∃ epsilon : ℝ, 0 < epsilon ∧ ∀ e : ℝ, 0 < e → e < epsilon → ∀ b : α → ℝ,
      ∃! x, retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ x+b))
        ((e • K) *ᵥ x+b) = x := by
  have invertible : ∀ᶠ e in 𝓝 (0 : ℝ), ∀ S : Finset α, IsUnit (branchMatrix K S e).det := by
    rw [Filter.eventually_all]
    exact eventually_branch_invertible K
  obtain ⟨epsilon,positive,inside⟩ := Metric.eventually_nhds_iff.mp invertible
  refine ⟨epsilon,positive,?_⟩
  intro e epos esmall b
  apply edge_row_equal_unique_fixed G priority nodup K e b rowsEqual
  exact inside (by simpa [Real.dist_eq,abs_of_pos epos] using esmall)

/-- Full weak-scale universal uniqueness classification for arbitrary
    finite positive-semidefinite matrices, including signed entries. -/
theorem edge_row_equal_iff_psd_weak_universal_uniqueness
    (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (K : Matrix α α ℝ) (psd : K.PosSemidef) :
    (∀ i j, G.Adj i j → K i = K j) ↔
      ∃ epsilon : ℝ, 0 < epsilon ∧ ∀ e : ℝ, 0 < e → e < epsilon →
        ∀ b : α → ℝ, (∀ i, 0 < b i) →
          ∃! x, retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ x+b))
            ((e • K) *ᵥ x+b) = x := by
  constructor
  · intro equal
    obtain ⟨epsilon,positive,unique⟩ := edge_row_equal_weak_signed_uniqueness G priority nodup K equal
    exact ⟨epsilon,positive,fun e ep es b _ => unique e ep es b⟩
  · rintro ⟨epsilon,positive,unique⟩ i j adjacent
    by_contra different
    obtain ⟨delta,deltaPos,multiple⟩ := unequal_edge_two_fixed_small_scales
      G priority nodup full K psd i j adjacent different
    let e := min epsilon delta/2
    have ep : 0 < e := by dsimp [e]; positivity
    have es : e < epsilon := by dsimp [e]; linarith [min_le_left epsilon delta]
    have ed : e < delta := by dsimp [e]; linarith [min_le_right epsilon delta]
    obtain ⟨b,hb,x,y,differentXY,hx,hy⟩ := multiple e ep ed
    obtain ⟨z,_,only⟩ := unique e ep es b hb
    exact differentXY ((only x hx).trans (only y hy).symm)

omit [DecidableEq α] in
theorem small_row_interval (K : Matrix α α ℝ) :
    ∃ delta : ℝ, 0 < delta ∧ ∀ e : ℝ, 0 < e → e < delta →
      ∀ i, (∑ j, |(e • K) i j|) < 1 := by
  have eventual : ∀ᶠ e in 𝓝 (0 : ℝ), ∀ i, (∑ j, |(e • K) i j|) < 1 := by
    rw [Filter.eventually_all]
    intro i
    have cont : Continuous (fun e : ℝ => ∑ j, |(e • K) i j|) := by fun_prop
    exact cont.continuousAt.eventually_lt continuousAt_const (by simp)
  obtain ⟨delta,positive,inside⟩ := Metric.eventually_nhds_iff.mp eventual
  exact ⟨delta,positive,fun e ep es => inside (by simpa [Real.dist_eq,abs_of_pos ep] using es)⟩

theorem edge_row_equal_iff_psd_signed_contractive_uniqueness
    (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (K : Matrix α α ℝ) (psd : K.PosSemidef) :
    (∀ i j, G.Adj i j → K i = K j) ↔
      ∀ e : ℝ, 0 < e → (∀ i, (∑ j, |(e • K) i j|) < 1) → ∀ b : α → ℝ,
        ∃! x, retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ x+b))
          ((e • K) *ᵥ x+b) = x := by
  constructor
  · intro equal e _ budget b
    exact edge_row_equal_contractive_unique_fixed G priority nodup K e b equal budget
  · intro unique
    apply (edge_row_equal_iff_psd_weak_universal_uniqueness G priority nodup full K psd).mpr
    obtain ⟨delta,positive,bound⟩ := small_row_interval K
    exact ⟨delta,positive,fun e ep es b _ => unique e ep (bound e ep es) b⟩

#print axioms edge_row_equal_contractive_unique_fixed
#print axioms edge_row_equal_weak_signed_uniqueness
#print axioms edge_row_equal_iff_psd_weak_universal_uniqueness
#print axioms edge_row_equal_iff_psd_signed_contractive_uniqueness
end
end ZcvidGraphMatrixUniqueness
