import ZcvidGraphUniqueness

namespace ZcvidMatrixBranch
open Matrix Filter Topology ZcvidRealFixedPoint
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def maskColumns (K : Matrix α α ℝ) (s : Finset α) : Matrix α α ℝ :=
  fun i j => if j ∈ s then K i j else 0

def branchMatrix (K : Matrix α α ℝ) (s : Finset α) (e : ℝ) : Matrix α α ℝ :=
  1-e • maskColumns K s

def perturbedBias (w d : α → ℝ) (e : ℝ) : α → ℝ := w-e • d

def branchScores (K : Matrix α α ℝ) (s : Finset α) (w d : α → ℝ) (e : ℝ) : α → ℝ :=
  (branchMatrix K s e)⁻¹ *ᵥ perturbedBias w d e

theorem mask_mulVec (K : Matrix α α ℝ) (s : Finset α) (y : α → ℝ) :
    maskColumns K s *ᵥ y = K *ᵥ retain s y := by
  ext i
  apply Finset.sum_congr rfl
  intro j _
  by_cases present : j ∈ s <;> simp [maskColumns,retain,present]

omit [Fintype α] in
@[simp] theorem branchMatrix_zero (K : Matrix α α ℝ) (s : Finset α) :
    branchMatrix K s 0 = 1 := by simp [branchMatrix]

@[simp] theorem branchScores_zero (K : Matrix α α ℝ) (s : Finset α) (w d : α → ℝ) :
    branchScores K s w d 0 = w := by simp [branchScores,perturbedBias]

omit [Fintype α] in
theorem continuous_branchMatrix (K : Matrix α α ℝ) (s : Finset α) :
    Continuous (branchMatrix K s) := by unfold branchMatrix; fun_prop

theorem continuousAt_branchScores_zero (K : Matrix α α ℝ) (s : Finset α) (w d : α → ℝ) :
    ContinuousAt (branchScores K s w d) 0 := by
  have inverseContinuous : ContinuousAt Inv.inv (1 : Matrix α α ℝ) := by
    apply continuousAt_matrix_inv
    simpa only [det_one,Ring.inverse_eq_inv'] using
      (continuousAt_inv₀ (by norm_num : (1 : ℝ) ≠ 0))
  have contInverse : ContinuousAt (fun e => (branchMatrix K s e)⁻¹) 0 := by
    have atZero : ContinuousAt Inv.inv (branchMatrix K s 0) := by simpa using inverseContinuous
    exact atZero.comp (continuous_branchMatrix K s).continuousAt
  unfold branchScores perturbedBias
  fun_prop

theorem eventually_branch_invertible (K : Matrix α α ℝ) (s : Finset α) :
    ∀ᶠ e in 𝓝 (0 : ℝ), IsUnit (branchMatrix K s e).det := by
  have cont : ContinuousAt (fun e => (branchMatrix K s e).det) 0 :=
    (continuous_branchMatrix K s).matrix_det.continuousAt
  have positive : (0 : ℝ) < (branchMatrix K s 0).det := by simp
  have ev := continuousAt_const.eventually_lt cont positive
  exact ev.mono fun e he => isUnit_iff_ne_zero.mpr (ne_of_gt he)

theorem branchScores_equation (K : Matrix α α ℝ) (s : Finset α) (w d : α → ℝ) (e : ℝ)
    (invertible : IsUnit (branchMatrix K s e).det) :
    branchScores K s w d e =
      e • (K *ᵥ retain s (branchScores K s w d e))+perturbedBias w d e := by
  have eqn : branchMatrix K s e *ᵥ branchScores K s w d e = perturbedBias w d e := by
    rw [branchScores,mulVec_mulVec,mul_nonsing_inv _ invertible,one_mulVec]
  rw [branchMatrix,sub_mulVec,one_mulVec,smul_mulVec,mask_mulVec] at eqn
  exact (sub_eq_iff_eq_add.mp eqn).trans (add_comm _ _)

theorem selected_branch_fixed (select : (α → ℝ) → Finset α)
    (K : Matrix α α ℝ) (s : Finset α) (w d : α → ℝ) (e : ℝ)
    (invertible : IsUnit (branchMatrix K s e).det)
    (selected : select (branchScores K s w d e) = s) :
    let x := retain s (branchScores K s w d e)
    retain (select ((e • K) *ᵥ x+perturbedBias w d e))
      ((e • K) *ᵥ x+perturbedBias w d e) = x := by
  dsimp only
  rw [smul_mulVec,← branchScores_equation K s w d e invertible,selected]

#print axioms continuousAt_branchScores_zero
#print axioms selected_branch_fixed
end
end ZcvidMatrixBranch
