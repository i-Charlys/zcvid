import ZcvidMatrixBranch
import ZcvidGreedyScoreWall

namespace ZcvidMatrixWallMultiplicity
open Matrix Filter Topology ZcvidRealFixedPoint ZcvidMatrixBranch
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def contrast (K : Matrix α α ℝ) (s : Finset α) (w : α → ℝ) (p q : α) : ℝ :=
  (K *ᵥ retain s w) p-(K *ᵥ retain s w) q

/-- A strict positive feedback jump across a score wall forces two
    actual vector fixed points at every sufficiently small scale.
    The matrix need not be symmetric or positive semidefinite here. -/
theorem wall_two_fixed_small_scales
    (select : (α → ℝ) → Finset α) (K : Matrix α α ℝ)
    (s t : Finset α) (p q : α) (w : α → ℝ)
    (positive : ∀ i, 0 < w i) (tie : w p = w q)
    (gap : contrast K t w p q < contrast K s w p q)
    (locality : ∀ y, (∀ i, |y i-w i| < (1/4 : ℝ)) →
      (y q ≤ y p ∧ select y = s) ∨ (y p ≤ y q ∧ select y = t)) :
    ∃ epsilon : ℝ, 0 < epsilon ∧ ∀ e : ℝ, 0 < e → e < epsilon →
      ∃ b : α → ℝ, (∀ i, 0 < b i) ∧ ∃ x y, x ≠ y ∧
        retain (select ((e • K) *ᵥ x+b)) ((e • K) *ᵥ x+b) = x ∧
        retain (select ((e • K) *ᵥ y+b)) ((e • K) *ᵥ y+b) = y := by
  classical
  have different : p ≠ q := by
    intro same
    subst q
    simp [contrast] at gap
  let c := (contrast K s w p q+contrast K t w p q)/2
  let d := fun i => if i = p then c else 0
  let F := fun S e => contrast K S (branchScores K S w d e) p q-c
  have coordinate (S : Finset α) (i : α) :
      ContinuousAt (fun e => branchScores K S w d e i) 0 :=
    (continuous_apply i).continuousAt.comp (continuousAt_branchScores_zero K S w d)
  have continuousF (S : Finset α) : ContinuousAt (F S) 0 := by
    have retained : ContinuousAt (fun e => retain S (branchScores K S w d e)) 0 := by
      apply continuousAt_pi.mpr
      intro i
      by_cases present : i ∈ S
      · simpa [retain,present] using coordinate S i
      · simpa [retain,present] using (continuousAt_const : ContinuousAt (fun _ : ℝ => (0 : ℝ)) 0)
    have contK : Continuous (fun y : α → ℝ => K *ᵥ y) :=
      continuous_const.matrix_mulVec continuous_id
    have flow := contK.continuousAt.comp retained
    exact (((continuous_apply p).continuousAt.comp flow).sub
      ((continuous_apply q).continuousAt.comp flow)).sub continuousAt_const
  have sPositive : 0 < F s 0 := by simp only [F,branchScores_zero]; dsimp [c]; linarith
  have tNegative : F t 0 < 0 := by simp only [F,branchScores_zero]; dsimp [c]; linarith
  have evS := continuousAt_const.eventually_lt (continuousF s) sPositive
  have evT := (continuousF t).eventually_lt continuousAt_const tNegative
  have near (S : Finset α) : ∀ᶠ e in 𝓝 (0 : ℝ),
      ∀ i, |branchScores K S w d e i-w i| < (1/4 : ℝ) := by
    rw [Filter.eventually_all]
    intro i
    have cont : ContinuousAt (fun e => |branchScores K S w d e i-w i|) 0 := by
      exact ((coordinate S i).sub continuousAt_const).abs
    exact cont.eventually_lt continuousAt_const (by simp)
  have biasPositive : ∀ᶠ e in 𝓝 (0 : ℝ), ∀ i, 0 < perturbedBias w d e i := by
    rw [Filter.eventually_all]
    intro i
    have cont : ContinuousAt (fun e => perturbedBias w d e i) 0 := by
      unfold perturbedBias
      fun_prop
    apply continuousAt_const.eventually_lt cont
    simpa [perturbedBias] using positive i
  have biasDifference (e : ℝ) : perturbedBias w d e p-perturbedBias w d e q = -e*c := by
    simp [perturbedBias,d,Ne.symm different,tie]
  have scoreDifference (S : Finset α) (e : ℝ) (inv : IsUnit (branchMatrix K S e).det) :
      branchScores K S w d e p-branchScores K S w d e q = e*F S e := by
    have ep := congrFun (branchScores_equation K S w d e inv) p
    have eqn := congrFun (branchScores_equation K S w d e inv) q
    change branchScores K S w d e p =
      e*(K *ᵥ retain S (branchScores K S w d e)) p+perturbedBias w d e p at ep
    change branchScores K S w d e q =
      e*(K *ᵥ retain S (branchScores K S w d e)) q+perturbedBias w d e q at eqn
    dsimp [F,contrast]
    nlinarith [biasDifference e]
  have eventual : ∀ᶠ e in 𝓝 (0 : ℝ), 0 < e →
      ∃ b : α → ℝ, (∀ i, 0 < b i) ∧ ∃ x y, x ≠ y ∧
        retain (select ((e • K) *ᵥ x+b)) ((e • K) *ᵥ x+b) = x ∧
        retain (select ((e • K) *ᵥ y+b)) ((e • K) *ᵥ y+b) = y := by
    filter_upwards [eventually_branch_invertible K s,eventually_branch_invertible K t,
      near s,near t,biasPositive,evS,evT] with e invS invT nearS nearT biasPos fs ft
    intro epos
    have orientS : branchScores K s w d e q < branchScores K s w d e p := by
      have prod := mul_pos epos fs
      rw [← scoreDifference s e invS] at prod
      linarith
    have orientT : branchScores K t w d e p < branchScores K t w d e q := by
      have prod := mul_neg_of_pos_of_neg epos ft
      rw [← scoreDifference t e invT] at prod
      linarith
    have chosenS : select (branchScores K s w d e) = s := by
      rcases locality _ nearS with left | right
      · exact left.2
      · exact (not_le_of_gt orientS right.1).elim
    have chosenT : select (branchScores K t w d e) = t := by
      rcases locality _ nearT with left | right
      · exact (not_le_of_gt orientT left.1).elim
      · exact right.2
    refine ⟨perturbedBias w d e,biasPos,retain s (branchScores K s w d e),
      retain t (branchScores K t w d e),?_,
      selected_branch_fixed select K s w d e invS chosenS,
      selected_branch_fixed select K t w d e invT chosenT⟩
    intro same
    have scoresEqual : branchScores K s w d e = branchScores K t w d e := by
      rw [branchScores_equation K s w d e invS,branchScores_equation K t w d e invT,same]
    rw [scoresEqual] at orientS
    linarith
  obtain ⟨epsilon,epsilonPos,inside⟩ := Metric.eventually_nhds_iff.mp eventual
  refine ⟨epsilon,epsilonPos,?_⟩
  intro e epos esmall
  apply inside (by simpa [Real.dist_eq,abs_of_pos epos] using esmall)
  exact epos

#print axioms wall_two_fixed_small_scales
end
end ZcvidMatrixWallMultiplicity
