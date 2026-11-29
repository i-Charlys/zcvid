import ZcvidPermutationMonotone

namespace ZcvidScoreComparisons
open List Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidMatroidGreedy ZcvidGreedyScoreWall ZcvidDirectionalExchange
open ZcvidDirectionalMonotone ZcvidPermutationMonotone
noncomputable section
variable {α : Type*}

theorem score_order_sorted (priority : List α) (y : α → ℝ) :
    SortedAt y (scoreOrder priority y) := by
  have h := List.pairwise_mergeSort (le := fun a b => decide (y b ≤ y a))
    (by intro a b c hab hbc; simp only [decide_eq_true_eq] at *; exact le_trans hbc hab)
    (by intro a b; simp only [Bool.or_eq_true,decide_eq_true_eq]; exact le_total _ _) priority
  simpa only [scoreOrder,SortedAt,decide_eq_true_eq] using h

theorem score_order_stable_pair (priority : List α) (y : α → ℝ) (a b : α)
    (pair : [a,b] <+ priority) (ordered : y b ≤ y a) :
    [a,b] <+ scoreOrder priority y := by
  exact List.pair_sublist_mergeSort
    (le := fun a b => decide (y b ≤ y a))
    (by intro a b c hab hbc; simp only [decide_eq_true_eq] at *; exact le_trans hbc hab)
    (by intro a b; simp only [Bool.or_eq_true,decide_eq_true_eq]; exact le_total _ _)
    (by simpa using ordered) pair

theorem pair_orientation (order : List α) (a b : α) (ha : a ∈ order) (hb : b ∈ order)
    (different : a ≠ b) : [a,b] <+ order ∨ [b,a] <+ order := by
  induction order with
  | nil => simp at ha
  | cons c rest ih =>
    by_cases ac : a = c
    · subst c
      have br : b ∈ rest := (List.mem_cons.mp hb).resolve_left (Ne.symm different)
      exact Or.inl ((List.singleton_sublist.mpr br).cons_cons a)
    by_cases bc : b = c
    · subst c
      have ar : a ∈ rest := (List.mem_cons.mp ha).resolve_left different
      exact Or.inr ((List.singleton_sublist.mpr ar).cons_cons b)
    have ar := (List.mem_cons.mp ha).resolve_left ac
    have br := (List.mem_cons.mp hb).resolve_left bc
    exact (ih ar br).imp (fun h => h.cons c) (fun h => h.cons c)

variable [DecidableEq α]

theorem pair_asymmetric (order : List α) (nodup : order.Nodup) (a b : α)
    (ab : [a,b] <+ order) (ba : [b,a] <+ order) : False := by
  have indices : order.Pairwise (fun a b => order.idxOf a < order.idxOf b) := by
    apply List.pairwise_iff_getElem.mpr
    intro i j hi hj hij
    simpa only [nodup.idxOf_getElem] using hij
  exact (lt_asymm (indices.forall_sublist ab) (indices.forall_sublist ba))

theorem no_reverse_double_tie (priority : List α) (nodup : priority.Nodup)
    (y z : α → ℝ) (a b : α)
    (ab : [a,b] <+ scoreOrder priority y) (ba : [b,a] <+ scoreOrder priority z)
    (ytie : y a = y b) (ztie : z a = z b) : False := by
  have permY : (scoreOrder priority y).Perm priority := List.mergeSort_perm _ _
  have permZ : (scoreOrder priority z).Perm priority := List.mergeSort_perm _ _
  have ha : a ∈ priority := permY.mem_iff.mp (ab.subset (by simp))
  have hb : b ∈ priority := permY.mem_iff.mp (ab.subset (by simp))
  have neq : a ≠ b := by
    have pairNodup := (permY.nodup_iff.mpr nodup).sublist ab
    simpa using pairNodup
  rcases pair_orientation priority a b ha hb neq with earlier | later
  · have ordered := score_order_stable_pair priority z a b earlier (le_of_eq ztie.symm)
    exact pair_asymmetric _ (permZ.nodup_iff.mpr nodup) a b ordered ba
  · have ordered := score_order_stable_pair priority y b a later (le_of_eq ytie)
    exact pair_asymmetric _ (permY.nodup_iff.mpr nodup) a b ab ordered

/-- A reversal along an affine score line necessarily promotes a strictly
    larger slope. Permanent ties cannot reverse because sorting is stable. -/
theorem affine_inversion (priority : List α) (nodup : priority.Nodup)
    (v b : α → ℝ) (s t : ℝ) (times : s < t) (i j : α)
    (ij : [i,j] <+ scoreOrder priority (lineScore v b s))
    (ji : [j,i] <+ scoreOrder priority (lineScore v b t)) : v i < v j := by
  have before := (score_order_sorted priority (lineScore v b s)).forall_sublist ij
  have after := (score_order_sorted priority (lineScore v b t)).forall_sublist ji
  by_contra h
  have slopes : 0 ≤ v i-v j := sub_nonneg.mpr (le_of_not_gt h)
  have product := mul_nonneg slopes (le_of_lt (sub_pos.mpr times))
  have tieS : lineScore v b s i = lineScore v b s j := by dsimp [lineScore] at *; nlinarith
  have tieT : lineScore v b t i = lineScore v b t j := by dsimp [lineScore] at *; nlinarith
  exact no_reverse_double_tie priority nodup _ _ i j ij ji tieS tieT

omit [DecidableEq α] in
theorem sorted_at_base_of_preserved_strict (priority : List α) (y w : α → ℝ)
    (preserve : ∀ i j, w i < w j → y i < y j) : SortedAt w (scoreOrder priority y) := by
  apply List.pairwise_of_forall_sublist
  intro i j pair
  have sorted := (score_order_sorted priority y).forall_sublist pair
  exact le_of_not_gt (fun contrary => (not_lt_of_ge sorted) (preserve i j contrary))

variable [Fintype α]

/-- Compare retained weighted scores at a common tie vector, for the
    actual stable sorted orders at any two times on the same affine line. -/
theorem signal_comparison_at_common_scores
    (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (v b w : α → ℝ) (s t : ℝ) (times : s < t)
    (condition : PrefixExchangeCondition feasible priority v) (nonneg : 0 ≤ w)
    (sortedS : SortedAt w (scoreOrder priority (lineScore v b s)))
    (sortedT : SortedAt w (scoreOrder priority (lineScore v b t))) :
    branchOffset (sortedScan feasible priority (lineScore v b s)) v w ≤
      branchOffset (sortedScan feasible priority (lineScore v b t)) v w := by
  let F := fun order => branchOffset (scan feasible order ∅) v w
  have swapMono (fixed : List α) (p q : α) (rest : List α)
      (perm : (fixed ++ p :: q :: rest).Perm priority)
      (sorted : SortedAt w (fixed ++ p :: q :: rest)) (tie : w p = w q) (slope : v p < v q) :
      F (fixed ++ p :: q :: rest) ≤ F (fixed ++ q :: p :: rest) := by
    exact wall_swap_signal feasible priority fixed rest p q v w condition
      (perm.nodup_iff.mpr nodup) perm.symm full slope nonneg sorted tie
  have permS : (scoreOrder priority (lineScore v b s)).Perm priority := List.mergeSort_perm _ _
  have permT : (scoreOrder priority (lineScore v b t)).Perm priority := List.mergeSort_perm _ _
  have inversions (i j : α)
      (ij : [i,j] <+ scoreOrder priority (lineScore v b s))
      (ji : [j,i] <+ scoreOrder priority (lineScore v b t)) : w i = w j ∧ v i < v j := by
    exact ⟨le_antisymm (sortedT.forall_sublist ji) (sortedS.forall_sublist ij),
      affine_inversion priority nodup v b s t times i j ij ji⟩
  have result := permutation_monotone_of_inversions w (fun i j => v i < v j) F priority
    swapMono _ _ (permS.trans permT.symm) (permS.nodup_iff.mpr nodup) inversions []
    (by simpa using permS) (by simpa using sortedS)
  exact result.1

#print axioms affine_inversion
#print axioms signal_comparison_at_common_scores
end
end ZcvidScoreComparisons
