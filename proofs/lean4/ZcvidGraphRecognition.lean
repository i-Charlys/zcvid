import ZcvidConeRecognition
import ZcvidNonmatroidFixedPoint
import Mathlib.Combinatorics.SimpleGraph.Clique

namespace ZcvidGraphRecognition
open Matrix ZcvidRealFixedPoint ZcvidGreedyScoreWall
open ZcvidDirectionalExchange ZcvidConeOracle ZcvidConeRecognition
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def graphOracle (G : SimpleGraph α) (s : Finset α) : Prop := G.IsIndepSet (s : Set α)

instance (G : SimpleGraph α) [DecidableRel G.Adj] (s : Finset α) : Decidable (graphOracle G s) := by
  unfold graphOracle
  infer_instance

/-- Adjoin one vertex adjacent to every original vertex. -/
def coneGraph (G : SimpleGraph α) : SimpleGraph (Option α) where
  Adj i j := match i,j with
    | none,none => False
    | none,some _ => True
    | some _,none => True
    | some a,some b => G.Adj a b
  symm.symm i j h := by
    cases i <;> cases j <;> first | trivial | exact G.adj_symm h
  loopless.irrefl i := by
    cases i with
    | none => exact not_false
    | some a => exact G.loopless.irrefl a

instance (G : SimpleGraph α) [DecidableRel G.Adj] (i j : Option α) :
    Decidable ((coneGraph G).Adj i j) := by
  cases i <;> cases j <;> simp only [coneGraph] <;> infer_instance

theorem cone_graph_independence (G : SimpleGraph α) (s : Finset (Option α)) :
    graphOracle (coneGraph G) s ↔ coneFeasible (graphOracle G) s := by
  constructor
  · intro independent
    by_cases center : none ∈ s
    · simp only [coneFeasible,center,↓reduceIte]
      intro i hi
      cases i with
      | none => simp
      | some a =>
        have forbidden := independent center hi (by simp : (none : Option α) ≠ some a)
        exact (forbidden trivial).elim
    · simp only [coneFeasible,center,↓reduceIte,graphOracle,SimpleGraph.IsIndepSet]
      intro i hi j hj different
      have mi : some i ∈ s := (Finset.mem_filter.mp hi).2
      have mj : some j ∈ s := (Finset.mem_filter.mp hj).2
      exact independent mi mj (fun eqn => different (Option.some.inj eqn))
  · intro feasible
    by_cases center : none ∈ s
    · have sub : s ⊆ {none} := by simpa [coneFeasible,center] using feasible
      intro i hi j hj different
      have ieq := Finset.mem_singleton.mp (sub hi)
      have jeq := Finset.mem_singleton.mp (sub hj)
      exact (different (ieq.trans jeq.symm)).elim
    · have independent : graphOracle G (leaves s) := by simpa [coneFeasible,center] using feasible
      intro i hi j hj different
      cases i with
      | none => exact (center hi).elim
      | some a =>
        cases j with
        | none => exact (center hj).elim
        | some b =>
          have ma : a ∈ leaves s := Finset.mem_filter.mpr ⟨Finset.mem_univ a,hi⟩
          have mb : b ∈ leaves s := Finset.mem_filter.mpr ⟨Finset.mem_univ b,hj⟩
          exact independent ma mb (fun eqn => different (congrArg some eqn))

/-- End-to-end graph reduction. The left-hand side uses ordinary
    Mathlib graph independence and the actual real greedy fixed-point
    equation on the enlarged graph. -/
theorem cone_graph_weak_universal_iff_independent_bound
    (G : SimpleGraph α) [DecidableRel G.Adj] (K : ℝ) (hK : 1 < K)
    (priority : List (Option α)) (nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ) :
    (∃ epsilon : ℝ, 0 < epsilon ∧
      ∀ h : ℝ, 0 < h → h < epsilon → ∀ b : Option α → ℝ, (∀ i, 0 < b i) →
        ∃ x, retain (sortedScan (graphOracle (coneGraph G)) priority
          (vecMulVec (fun i => h*coneDirection K i) (fun i => h*coneDirection K i) *ᵥ x+b))
          (vecMulVec (fun i => h*coneDirection K i) (fun i => h*coneDirection K i) *ᵥ x+b) = x) ↔
      ∀ I : Finset α, G.IsIndepSet (I : Set α) → (I.card : ℝ) ≤ K := by
  have empty : graphOracle G ∅ := by simp [graphOracle,SimpleGraph.IsIndepSet]
  have down (s t : Finset α) (ht : graphOracle G t) (sub : s ⊆ t) : graphOracle G s :=
    ht.mono sub
  have singletons (a : α) : graphOracle G {a} := by simp [graphOracle,SimpleGraph.IsIndepSet]
  have scans (y : Option α → ℝ) : sortedScan (graphOracle (coneGraph G)) priority y =
      sortedScan (coneFeasible (graphOracle G)) priority y := by
    exact ZcvidNonmatroidFixedPoint.scan_congr_oracle _ _
      (cone_graph_independence G) (ZcvidMatroidGreedy.scoreOrder priority y) ∅
  simp only [scans]
  exact cone_weak_universal_iff_cardinality_bound (graphOracle G) empty down singletons K hK
    priority nodup full

/-- A failed universal direction has a finite exchange certificate.
    The order uses exactly the original number of vertices and the
    prefix set uses at most that many ground elements. -/
theorem prefix_failure_certificate (P : Finset α → Prop) [DecidablePred P]
    (priority : List α) (v : α → ℝ) :
    ¬ PrefixExchangeCondition P priority v ↔
      ∃ pre post p q F, (pre ++ p :: q :: post).Nodup ∧
        priority.Perm (pre ++ p :: q :: post) ∧ v p < v q ∧
        (pre ++ p :: q :: post).Pairwise (fun i j => j ∈ F → i ∈ F) ∧
        (p ∈ F ↔ q ∈ F) ∧
        ZcvidRealRankOneObstruction.branchOffset (ZcvidMatroidGreedy.scan P (pre ++ q :: p :: post) ∅)
          v (prefixIndicator F) <
        ZcvidRealRankOneObstruction.branchOffset (ZcvidMatroidGreedy.scan P (pre ++ p :: q :: post) ∅)
          v (prefixIndicator F) ∧
        pre.length+post.length+2 = priority.length ∧ F.card ≤ Fintype.card α := by
  classical
  constructor
  · intro negative
    simp only [PrefixExchangeCondition,not_forall,not_le] at negative
    obtain ⟨pre,post,p,q,F,nodup,perm,slopes,closed,together,gap⟩ := negative
    have length := perm.length_eq
    simp only [List.length_append,List.length_cons] at length
    exact ⟨pre,post,p,q,F,nodup,perm,slopes,closed,together,gap,by omega,Finset.card_le_univ F⟩
  · rintro ⟨pre,post,p,q,F,nodup,perm,slopes,closed,together,gap,_,_⟩ condition
    exact (not_lt_of_ge (condition pre post p q F nodup perm slopes closed together)) gap

#print axioms cone_graph_independence
#print axioms cone_graph_weak_universal_iff_independent_bound
#print axioms prefix_failure_certificate
end
end ZcvidGraphRecognition
