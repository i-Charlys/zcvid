import ZcvidGraphRecognition
import ZcvidScoreComparisons

namespace ZcvidGraphUniqueness
open List Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction ZcvidRankOneSearch
open ZcvidMatroidGreedy ZcvidGreedyScoreWall ZcvidGraphRecognition
open ZcvidPermutationMonotone ZcvidScoreComparisons
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

omit [Fintype α] [DecidableEq α] in
theorem graph_down (G : SimpleGraph α) (s t : Finset α) (valid : graphOracle G t)
    (sub : s ⊆ t) : graphOracle G s := valid.mono sub

omit [Fintype α] in
theorem graph_insert_iff (G : SimpleGraph α) (s : Finset α) (p : α) :
    graphOracle G (insert p s) ↔ graphOracle G s ∧ ∀ z ∈ s, ¬ G.Adj p z := by
  constructor
  · intro valid
    refine ⟨graph_down G s _ valid (Finset.subset_insert _ _),?_⟩
    intro z hz
    by_cases same : p = z
    · subst z
      exact G.loopless.irrefl p
    · exact valid (Finset.mem_insert_self _ _) (Finset.mem_insert_of_mem hz) same
  · rintro ⟨valid,compatible⟩ i hi j hj different
    simp only [Finset.mem_coe,Finset.mem_insert] at hi hj
    rcases hi with rfl | hi
    · rcases hj with rfl | hj
      · exact (different rfl).elim
      · exact compatible j hj
    · rcases hj with rfl | hj
      · exact fun adjacent => compatible i hi (G.adj_symm adjacent)
      · exact valid hi hj different

def graphStep (G : SimpleGraph α) [DecidableRel G.Adj] (p : α) (s : Finset α) : Finset α :=
  if graphOracle G (insert p s) then insert p s else s

omit [Fintype α] in
theorem nonedge_steps_commute (G : SimpleGraph α) [DecidableRel G.Adj]
    (p q : α) (nonedge : ¬ G.Adj p q) (s : Finset α) :
    graphStep G q (graphStep G p s) = graphStep G p (graphStep G q s) := by
  by_cases hp : graphOracle G (insert p s) <;> by_cases hq : graphOracle G (insert q s)
  · have pq : graphOracle G (insert q (insert p s)) := by
      apply (graph_insert_iff G _ q).mpr
      refine ⟨hp,?_⟩
      intro z hz
      rcases Finset.mem_insert.mp hz with rfl | hz
      · exact fun h => nonedge (G.adj_symm h)
      · exact (graph_insert_iff G s q).mp hq |>.2 z hz
    have qp : graphOracle G (insert p (insert q s)) := by
      simpa only [Finset.insert_comm] using pq
    simp [graphStep,hp,hq,qp,Finset.insert_comm]
  · have pq : ¬ graphOracle G (insert q (insert p s)) := fun possible => hq
      (graph_down G _ _ possible (Finset.insert_subset_insert q (Finset.subset_insert p s)))
    simp [graphStep,hp,hq,pq]
  · have qp : ¬ graphOracle G (insert p (insert q s)) := fun possible => hp
      (graph_down G _ _ possible (Finset.insert_subset_insert p (Finset.subset_insert q s)))
    simp [graphStep,hp,hq,qp]
  · simp [graphStep,hp,hq]

/-- Consecutive nonconflicting vertices commute in the actual greedy
    scan, for every prefix, suffix and initial selected set. -/
theorem nonedge_scan_swap (G : SimpleGraph α) [DecidableRel G.Adj]
    (pre post : List α) (p q : α) (nonedge : ¬ G.Adj p q) (s : Finset α) :
    scan (graphOracle G) (pre ++ p :: q :: post) s =
      scan (graphOracle G) (pre ++ q :: p :: post) s := by
  rw [scan_append,scan_append]
  change scan (graphOracle G) post (graphStep G q (graphStep G p _)) =
    scan (graphOracle G) post (graphStep G p (graphStep G q _))
  rw [nonedge_steps_commute G p q nonedge]

/-- Equality on graph edges makes the selected support constant along
    every real affine score line, including for signed inputs. -/
theorem edge_equal_support_constant (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (u b : α → ℝ)
    (edgeEqual : ∀ i j, G.Adj i j → u i = u j) (s t : ℝ) :
    sortedScan (graphOracle G) priority (lineScore u b s) =
      sortedScan (graphOracle G) priority (lineScore u b t) := by
  have forward (s t : ℝ) (times : s < t) :
      sortedScan (graphOracle G) priority (lineScore u b s) =
        sortedScan (graphOracle G) priority (lineScore u b t) := by
    let start := sortedScan (graphOracle G) priority (lineScore u b s)
    let F := fun order => if scan (graphOracle G) order ∅ = start then (1 : ℝ) else 0
    have swapMono (pre : List α) (p q : α) (post : List α)
        (_ : (pre ++ p :: q :: post).Perm priority)
        (_ : SortedAt (fun _ : α => (0 : ℝ)) (pre ++ p :: q :: post))
        (_ : (0 : ℝ) = 0) (slope : u p < u q) :
        F (pre ++ p :: q :: post) ≤ F (pre ++ q :: p :: post) := by
      have nonedge : ¬ G.Adj p q := fun adjacent => (ne_of_lt slope) (edgeEqual p q adjacent)
      dsimp only [F]
      rw [nonedge_scan_swap G pre post p q nonedge]
    have permS : (scoreOrder priority (lineScore u b s)).Perm priority := List.mergeSort_perm _ _
    have permT : (scoreOrder priority (lineScore u b t)).Perm priority := List.mergeSort_perm _ _
    have inversions (i j : α)
        (ij : [i,j] <+ scoreOrder priority (lineScore u b s))
        (ji : [j,i] <+ scoreOrder priority (lineScore u b t)) :
        (0 : ℝ) = 0 ∧ u i < u j :=
      ⟨rfl,affine_inversion priority nodup u b s t times i j ij ji⟩
    have sorted : SortedAt (fun _ : α => (0 : ℝ)) (scoreOrder priority (lineScore u b s)) := by
      apply List.pairwise_of_forall_sublist
      intro i j _
      exact le_rfl
    have result := permutation_monotone_of_inversions (fun _ : α => (0 : ℝ))
      (fun i j => u i < u j) F priority swapMono _ _ (permS.trans permT.symm)
      (permS.nodup_iff.mpr nodup) inversions [] (by simpa using permS) (by simpa using sorted)
    have bound : (1 : ℝ) ≤ if sortedScan (graphOracle G) priority (lineScore u b t) = start then 1 else 0 := by
      simpa [F,start,sortedScan] using result.1
    by_cases same : sortedScan (graphOracle G) priority (lineScore u b t) = start
    · exact same.symm
    · norm_num [same] at bound
  rcases lt_trichotomy s t with earlier | same | later
  · exact forward s t earlier
  · rw [same]
  · exact (forward t s later).symm

/-- A constant support along the scalar line gives exactly one real
    vector fixed point. No sign restriction on the input is needed. -/
theorem unique_fixed_of_constant_support (select : (α → ℝ) → Finset α) (u b : α → ℝ)
    (small : (∑ i, (u i)^2) < 1)
    (constant : ∀ s t, select (lineScore u b s) = select (lineScore u b t)) :
    ∃! x, retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x := by
  let S := select (lineScore u b 0)
  let t := branchCandidate S u b
  have eqn : branchSignal S u b t = t := (branch_fixed_iff_candidate S u b small t).mpr rfl
  have chosen : select (lineScore u b t) = S := constant t 0
  have scalar : response select u b t = t := by simpa only [response,chosen] using eqn
  let x := retain (select (lineScore u b t)) (lineScore u b t)
  have signal : u ⬝ᵥ x = t := by simpa only [x,signal_retain,response] using scalar
  have fixed : retain (select (vecMulVec u u *ᵥ x+b)) (vecMulVec u u *ᵥ x+b) = x := by
    rw [rankOne_scores,signal]
  refine ⟨x,fixed,?_⟩
  intro y hy
  let z := u ⬝ᵥ y
  have vector : retain (select (lineScore u b z)) (lineScore u b z) = y := by
    simpa only [z,rankOne_scores] using hy
  have selected : select (lineScore u b z) = S := constant z 0
  have branch : branchSignal S u b z = z := by
    have h := congrArg (fun a => u ⬝ᵥ a) vector
    simpa only [signal_retain,selected,z] using h
  have value : z = t := (branch_fixed_iff_candidate S u b small z).mp branch
  rw [value] at vector
  exact vector.symm

theorem edge_equal_unique_fixed_point (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (u b : α → ℝ)
    (edgeEqual : ∀ i j, G.Adj i j → u i = u j)
    (small : (∑ i, (u i)^2) < 1) :
    ∃! x, retain (sortedScan (graphOracle G) priority (vecMulVec u u *ᵥ x+b))
      (vecMulVec u u *ᵥ x+b) = x := by
  exact unique_fixed_of_constant_support _ u b small
    (edge_equal_support_constant G priority nodup u b edgeEqual)

#print axioms edge_equal_support_constant
#print axioms edge_equal_unique_fixed_point
end
end ZcvidGraphUniqueness
