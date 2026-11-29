import ZcvidPathPhase
import ZcvidRankOneMultiplicity

namespace ZcvidPathMultiplicityPhase
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction ZcvidRankOneSearch
open ZcvidPathPhase ZcvidRankOneMultiplicity
noncomputable section

/-- Strong feedback eliminates coexistence of the two path branches,
    without asserting existence of either branch. -/
theorem strong_branches_exclusive (h l m r : ℝ) (hpos : 0 < h)
    (hl : 0 < l) (hm : 0 < m) (small : 22*h^2 < 1) (strong : 1 ≤ 27*h^2) :
    ¬ (leaves (3*h) (3*h) (2*h) l m r (leafTime (3*h) (2*h) l r) ∧
      ¬ leaves (3*h) (3*h) (2*h) l m r (centerTime (3*h) m)) := by
  have dC : 0 < 1-9*h^2 := by nlinarith [sq_nonneg h]
  have dL : 0 < 1-13*h^2 := by nlinarith [sq_nonneg h]
  have dR : 0 < 1-15*h^2 := by nlinarith [sq_nonneg h]
  intro both
  have centerSides := not_or.mp both.2
  have lm : l < m := by linarith [centerSides.1]
  have leafSide : m+h*(leafTime (3*h) (2*h) l r) < r := by
    rcases both.1 with first | second
    · linarith
    · linarith
  have centerSide : r ≤ m+h*(centerTime (3*h) m) := by
    have := le_of_not_gt centerSides.2
    linarith
  have eqL : (leafTime (3*h) (2*h) l r)*(1-13*h^2) = 3*h*l+2*h*r := by
    dsimp [leafTime]
    convert div_mul_cancel₀ (3*h*l+2*h*r) (ne_of_gt dL) using 1; ring
  have eqC : (centerTime (3*h) m)*(1-9*h^2) = 3*h*m := by
    dsimp [centerTime]
    convert div_mul_cancel₀ (3*h*m) (ne_of_gt dC) using 1; ring
  have prodL := mul_lt_mul_of_pos_right leafSide dL
  have prodC := mul_le_mul_of_nonneg_right centerSide (le_of_lt dC)
  have scaledL := congrArg (fun a : ℝ => h*a) eqL
  have scaledC := congrArg (fun a : ℝ => h*a) eqC
  have lower : (1-13*h^2)*m+3*h^2*l < (1-15*h^2)*r := by nlinarith
  have upper : (1-9*h^2)*r ≤ (1-6*h^2)*m := by nlinarith
  have lowerCross := mul_lt_mul_of_pos_right lower dC
  have upperCross := mul_le_mul_of_nonneg_right upper (le_of_lt dR)
  have impossible : 0 < h^2*(1-27*h^2)*m-3*h^2*(1-9*h^2)*l := by nlinarith
  have firstNonpos : h^2*(1-27*h^2)*m ≤ 0 :=
    mul_nonpos_of_nonpos_of_nonneg
      (mul_nonpos_of_nonneg_of_nonpos (sq_nonneg h) (by linarith)) (le_of_lt hm)
  have secondPos : 0 < 3*h^2*(1-9*h^2)*l := by positivity
  linarith

theorem strong_at_most_one_fixed (h l m r : ℝ) (hpos : 0 < h)
    (hl : 0 < l) (hm : 0 < m) (small : 22*h^2 < 1) (strong : 1 ≤ 27*h^2)
    (x y : Fin 3 → ℝ)
    (hx : retain (pathSelect (vecMulVec (weights (3*h) (3*h) (2*h))
      (weights (3*h) (3*h) (2*h)) *ᵥ x+bias l m r))
      (vecMulVec (weights (3*h) (3*h) (2*h))
      (weights (3*h) (3*h) (2*h)) *ᵥ x+bias l m r) = x)
    (hy : retain (pathSelect (vecMulVec (weights (3*h) (3*h) (2*h))
      (weights (3*h) (3*h) (2*h)) *ᵥ y+bias l m r))
      (vecMulVec (weights (3*h) (3*h) (2*h))
      (weights (3*h) (3*h) (2*h)) *ᵥ y+bias l m r) = y) : x = y := by
  classical
  let u := weights (3*h) (3*h) (2*h)
  let b := bias l m r
  have total : (∑ i, (u i)^2) < 1 := by
    dsimp [u,weights]
    simp [Fin.sum_univ_succ]
    nlinarith
  have leafCandidate : branchCandidate ({0,2} : Finset (Fin 3)) u b =
      leafTime (3*h) (2*h) l r := by
    simp [u,b,branchCandidate,branchOffset,branchSlope,weights,bias,leafTime,
      Fin.sum_univ_succ,sub_sub]
  have centerCandidate : branchCandidate ({1} : Finset (Fin 3)) u b =
      centerTime (3*h) m := by
    simp [u,b,branchCandidate,branchOffset,branchSlope,weights,bias,centerTime]
  have casesFor (t : ℝ) (fixed : response pathSelect u b t = t) :
      (leaves (3*h) (3*h) (2*h) l m r (leafTime (3*h) (2*h) l r) ∧
        t = leafTime (3*h) (2*h) l r) ∨
      (¬ leaves (3*h) (3*h) (2*h) l m r (centerTime (3*h) m) ∧
        t = centerTime (3*h) m) := by
    have chosen : pathSelect (lineScore u b t) =
        if leaves (3*h) (3*h) (2*h) l m r t then {0,2} else {1} := by
      dsimp [pathSelect,lineScore,u,b,weights,bias,leaves]
      exact congrArg (fun d : Decidable (m+3*h*t ≤ l+3*h*t ∨ m+3*h*t < r+2*h*t) =>
        @ite (Finset (Fin 3)) _ d {0,2} {1}) (Subsingleton.elim _ _)
    unfold response at fixed
    rw [chosen] at fixed
    split_ifs at fixed with side
    · have value := (branch_fixed_iff_candidate _ _ _ total t).mp fixed
      rw [leafCandidate] at value
      exact Or.inl ⟨value ▸ side,value⟩
    · have value := (branch_fixed_iff_candidate _ _ _ total t).mp fixed
      rw [centerCandidate] at value
      exact Or.inr ⟨value ▸ side,value⟩
  have sx : response pathSelect u b (u ⬝ᵥ x) = u ⬝ᵥ x := by
    have signal := congrArg (fun z => u ⬝ᵥ z) hx
    simpa only [rankOne_scores,signal_retain,response,u,b] using signal
  have sy : response pathSelect u b (u ⬝ᵥ y) = u ⬝ᵥ y := by
    have signal := congrArg (fun z => u ⬝ᵥ z) hy
    simpa only [rankOne_scores,signal_retain,response,u,b] using signal
  have exclusive := strong_branches_exclusive h l m r hpos hl hm small strong
  have equalSignals : u ⬝ᵥ x = u ⬝ᵥ y := by
    rcases casesFor _ sx with a | a <;> rcases casesFor _ sy with c | c
    · exact a.2.trans c.2.symm
    · exact (exclusive ⟨a.1,c.1⟩).elim
    · exact (exclusive ⟨c.1,a.1⟩).elim
    · exact a.2.trans c.2.symm
  change retain (pathSelect (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x at hx
  change retain (pathSelect (vecMulVec u u *ᵥ y+b)) (vecMulVec u u *ᵥ y+b) = y at hy
  rw [rankOne_scores,equalSignals,← rankOne_scores] at hx
  exact hx.symm.trans hy

theorem concrete_no_fixed :
    ¬ ∃ x, pathProject
      (vecMulVec (weights (3/5) (3/5) (2/5)) (weights (3/5) (3/5) (2/5)) *ᵥ x+
        bias (1/2) 1 (203/160)) = x := by
  rw [path_branch_criterion (3/5) (3/5) (2/5) (1/2) 1 (203/160) (by norm_num)]
  norm_num [leaves,leafTime,centerTime]

/-- The actual sorted greedy operator has at most one fixed point for
    every positive input at h=1/5, but some positive inputs have none. -/
theorem concrete_sorted_no_fixed :
    ¬ ∃ x, retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2]
      (vecMulVec (weights (3/5) (3/5) (2/5)) (weights (3/5) (3/5) (2/5)) *ᵥ x+
        bias (1/2) 1 (203/160)))
      (vecMulVec (weights (3/5) (3/5) (2/5)) (weights (3/5) (3/5) (2/5)) *ᵥ x+
        bias (1/2) 1 (203/160)) = x := by
  simpa only [sorted_path_scan,pathSelect_is_pathProject] using concrete_no_fixed

theorem strong_sorted_at_most_one (h : ℝ) (b : Fin 3 → ℝ) (hpos : 0 < h)
    (hb : ∀ i, 0 < b i) (small : 22*h^2 < 1) (strong : 1 ≤ 27*h^2)
    (x y : Fin 3 → ℝ)
    (hx : retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2]
      (vecMulVec (weights (3*h) (3*h) (2*h)) (weights (3*h) (3*h) (2*h)) *ᵥ x+b))
      (vecMulVec (weights (3*h) (3*h) (2*h)) (weights (3*h) (3*h) (2*h)) *ᵥ x+b) = x)
    (hy : retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2]
      (vecMulVec (weights (3*h) (3*h) (2*h)) (weights (3*h) (3*h) (2*h)) *ᵥ y+b))
      (vecMulVec (weights (3*h) (3*h) (2*h)) (weights (3*h) (3*h) (2*h)) *ᵥ y+b) = y) : x = y := by
  have bias_eq : bias (b 0) (b 1) (b 2) = b := by ext i; fin_cases i <;> rfl
  apply strong_at_most_one_fixed h (b 0) (b 1) (b 2) hpos (hb 0) (hb 1) small strong x y
  · simpa only [sorted_path_scan,bias_eq] using hx
  · simpa only [sorted_path_scan,bias_eq] using hy

#print axioms strong_branches_exclusive
#print axioms strong_at_most_one_fixed
#print axioms concrete_sorted_no_fixed
#print axioms strong_sorted_at_most_one
end
end ZcvidPathMultiplicityPhase
