import ZcvidPathPhase

namespace ZcvidPathFourObstruction
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidMatroidGreedy ZcvidGreedyScoreWall ZcvidPathPhase
noncomputable section

/-- The path is 2--1--0--3. -/
def feasible (s : Finset (Fin 4)) : Prop :=
  ¬ (0 ∈ s ∧ 1 ∈ s) ∧ ¬ (1 ∈ s ∧ 2 ∈ s) ∧ ¬ (0 ∈ s ∧ 3 ∈ s)

instance (s : Finset (Fin 4)) : Decidable (feasible s) := by
  unfold feasible
  infer_instance

def u : Fin 4 → ℝ := ![1/1000,1/1000,2/1000,3/1000]
def w : Fin 4 → ℝ := ![5,6,6,4]
def input : Fin 4 → ℝ := fun i => w i-u i*(35/2000)

theorem path_four_no_fixed :
    (vecMulVec u u).PosSemidef ∧
    (∀ i, (∑ j, |vecMulVec u u i j|) ≤ (21/1000000 : ℝ)) ∧
    (∀ i, 0 < input i) ∧
    ¬ ∃ x, retain (sortedScan feasible [2,1,0,3] (vecMulVec u u *ᵥ x+input))
      (vecMulVec u u *ᵥ x+input) = x := by
  have nodup : ([1,2,0,3] : List (Fin 4)).Nodup := by decide
  have perm : ([2,1,0,3] : List (Fin 4)).Perm [1,2,0,3] := by decide
  have chamber : ([1,2,0,3] : List (Fin 4)).Pairwise
      (fun a b => (a = 1 ∧ b = 2) ∨ w b+1 ≤ w a) := by
    norm_num [List.pairwise_cons,w]
  have locality := score_wall_locality feasible [2,1,0,3] [] [0,3] 1 2 w nodup perm chamber
  have first : scan feasible [1,2,0,3] ∅ = {1,3} := by decide
  have second : scan feasible [2,1,0,3] ∅ = {0,2} := by decide
  simp only [List.nil_append,first,second] at locality
  have certificate := no_fixed_near_tied_scores (sortedScan feasible [2,1,0,3])
    {1,3} {0,2} 1 2 u w 6 (1/4)
    (by intro i; fin_cases i <;> norm_num [u])
    (by intro i; fin_cases i <;> norm_num [w])
    (by intro i; fin_cases i <;> norm_num [w])
    (by norm_num [w]) (by norm_num [u])
    (by norm_num [branchOffset,u,w,Fin.sum_univ_succ])
    (by norm_num [u,Fin.sum_univ_succ]) (by norm_num)
    (by norm_num [u,Fin.sum_univ_succ]) locality
  have cut : (branchOffset {1,3} u w+branchOffset {0,2} u w)/2 = (35/2000 : ℝ) := by
    norm_num [branchOffset,u,w,Fin.sum_univ_succ]
  dsimp only at certificate
  rw [cut] at certificate
  refine ⟨rankOne_psd u,?_,certificate.1,certificate.2⟩
  intro i
  fin_cases i <;> norm_num [vecMulVec,u,Fin.sum_univ_succ]

/-- The first induced three-vertex path nevertheless passes the exact
    universal positive-input test for its restricted coupling. -/
theorem first_subpath_universally_solvable (l m r : ℝ)
    (hl : 0 < l) (hm : 0 < m) (hr : 0 < r) :
    ∃ x, pathProject
      (vecMulVec (weights (2/1000) (1/1000) (1/1000))
        (weights (2/1000) (1/1000) (1/1000)) *ᵥ x+bias l m r) = x := by
  apply path_exists_in_outer_regions _ _ _ l m r (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) hl hm hr
  exact Or.inl ⟨by norm_num,le_rfl⟩

/-- The other induced three-vertex path passes the same universal test. -/
theorem second_subpath_universally_solvable (l m r : ℝ)
    (hl : 0 < l) (hm : 0 < m) (hr : 0 < r) :
    ∃ x, pathProject
      (vecMulVec (weights (1/1000) (1/1000) (3/1000))
        (weights (1/1000) (1/1000) (3/1000)) *ᵥ x+bias l m r) = x := by
  apply path_exists_in_outer_regions _ _ _ l m r (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) hl hm hr
  exact Or.inl ⟨le_rfl,by norm_num⟩

#print axioms path_four_no_fixed
#print axioms first_subpath_universally_solvable
#print axioms second_subpath_universally_solvable
end
end ZcvidPathFourObstruction
