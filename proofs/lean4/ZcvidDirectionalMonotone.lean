import ZcvidDirectionalExchange
import ZcvidRankOneSearch
import Mathlib.Order.FixedPoints

namespace ZcvidDirectionalMonotone
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidMatroidGreedy ZcvidGreedyScoreWall ZcvidDirectionalExchange
noncomputable section

/-- Abel comparison permits one missing prefix inequality when the
    corresponding adjacent score weights are equal. -/
theorem abel_with_tie (N k : ℕ) (f c g : ℕ → ℝ) (hk : k+1 < N)
    (prefixBounds : ∀ j ≤ N, j ≠ k+1 →
      (∑ i ∈ Finset.range j, f i) ≤ ∑ i ∈ Finset.range j, c i)
    (nonneg : 0 ≤ g) (sorted : AntitoneOn g (Set.Iio N))
    (tie : g k = g (k+1)) :
    (∑ i ∈ Finset.range N, f i*g i) ≤ ∑ i ∈ Finset.range N, c i*g i := by
  rw [← sub_nonneg,← Finset.sum_sub_distrib]
  have positive (j : ℕ) (hj : j ≤ N) (different : j ≠ k+1) :
      0 ≤ ∑ i ∈ Finset.range j, (c i-f i) := by
    simpa [sub_nonneg] using prefixBounds j hj different
  simp_rw [← sub_mul,← smul_eq_mul,Finset.sum_range_by_parts' (fun i => c i-f i) g N,
    smul_eq_mul]
  rw [sub_nonneg]
  refine (Finset.sum_nonpos fun i hi => ?_).trans
    (mul_nonneg (positive N le_rfl (by omega)) (nonneg (N-1)))
  by_cases same : i = k
  · subst i
    simp [tie]
  · have hi' := Finset.mem_range.mp hi
    exact mul_nonpos_of_nonneg_of_nonpos (positive (i+1) (by omega) (by omega))
      (sub_nonpos.mpr (sorted (by simp; omega) (by simp; omega) (Nat.le_succ i)))

variable {α : Type*} [Fintype α] [DecidableEq α]

theorem indicator_offset (s F : Finset α) (v : α → ℝ) :
    branchOffset s v (prefixIndicator F) = ∑ i ∈ F, if i ∈ s then v i else 0 := by
  unfold branchOffset
  calc
    (∑ i, if i ∈ s then v i*prefixIndicator F i else 0) =
        ∑ i, if i ∈ F then (if i ∈ s then v i else 0) else 0 := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases hs : i ∈ s <;> by_cases hF : i ∈ F <;> simp [prefixIndicator,hs,hF]
    _ = _ := by simp

omit [Fintype α] in
theorem prefix_set_closed (order : List α) (nodup : order.Nodup) (j : ℕ) :
    order.Pairwise (fun a b => b ∈ (order.take j).toFinset → a ∈ (order.take j).toFinset) := by
  apply List.pairwise_iff_getElem.mpr
  intro i k hi hk hik mem
  have bm : order[k] ∈ order := List.getElem_mem hk
  have am : order[i] ∈ order := List.getElem_mem hi
  simp only [List.mem_toFinset,List.mem_take_iff_idxOf_lt bm,nodup.idxOf_getElem] at mem
  simp only [List.mem_toFinset,List.mem_take_iff_idxOf_lt am,nodup.idxOf_getElem]
  omega

/-- The finite prefix condition forbids a downward scalar-response
    jump at every adjacent score wall with increasing slope. -/
theorem wall_swap_signal (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority pre post : List α) (p q : α) (v w : α → ℝ)
    (condition : PrefixExchangeCondition feasible priority v)
    (nodup : (pre ++ p :: q :: post).Nodup)
    (perm : priority.Perm (pre ++ p :: q :: post))
    (full : priority.toFinset = Finset.univ) (slopes : v p < v q)
    (nonneg : 0 ≤ w) (sorted : (pre ++ p :: q :: post).Pairwise (fun a b => w b ≤ w a))
    (tie : w p = w q) :
    branchOffset (scan feasible (pre ++ p :: q :: post) ∅) v w ≤
      branchOffset (scan feasible (pre ++ q :: p :: post) ∅) v w := by
  let order := pre ++ p :: q :: post
  let s := scan feasible (pre ++ p :: q :: post) ∅
  let t := scan feasible (pre ++ q :: p :: post) ∅
  have parts := List.nodup_append.mp nodup
  have pPre : p ∉ pre := fun h => parts.2.2 p h p (by simp) rfl
  have qPre : q ∉ pre := fun h => parts.2.2 q h q (by simp) rfl
  have pq : p ≠ q := fun eqn => (ne_of_lt slopes) (congrArg v eqn)
  have pIndex : order.idxOf p = pre.length := by
    simp [order,List.idxOf_append_of_notMem pPre]
  have qIndex : order.idxOf q = pre.length+1 := by
    simp [order,List.idxOf_append_of_notMem qPre,List.idxOf_cons_ne (q :: post) pq]
  have together (j : ℕ) (different : j ≠ pre.length+1) :
      p ∈ (order.take j).toFinset ↔ q ∈ (order.take j).toFinset := by
    simp only [List.mem_toFinset,List.mem_take_iff_idxOf_lt (show p ∈ order by simp [order]),
      List.mem_take_iff_idxOf_lt (show q ∈ order by simp [order]),pIndex,qIndex]
    omega
  have bounds (j : ℕ) (hj : j ≤ order.length) (different : j ≠ pre.length+1) :
      (∑ i ∈ Finset.range j, if order.getD i p ∈ s then v (order.getD i p) else 0) ≤
        ∑ i ∈ Finset.range j, if order.getD i p ∈ t then v (order.getD i p) else 0 := by
    have bound := condition pre post p q (order.take j).toFinset nodup perm slopes
      (prefix_set_closed order nodup j) (together j different)
    rw [indicator_offset,indicator_offset] at bound
    rw [sum_order_prefix order nodup p j hj (fun e => if e ∈ s then v e else 0),
      sum_order_prefix order nodup p j hj (fun e => if e ∈ t then v e else 0)]
    exact bound
  have monotoneWeights : AntitoneOn (fun i => w (order.getD i p)) (Set.Iio order.length) := by
    intro i hi j hj hij
    rcases eq_or_lt_of_le hij with rfl | strict
    · rfl
    · have h := (List.pairwise_iff_getElem.mp sorted) i j hi hj strict
      simpa [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,
        List.getElem?_eq_getElem hj] using h
  have scoreTie : w (order.getD pre.length p) = w (order.getD (pre.length+1) p) := by
    simpa [order,List.getD_eq_getElem?_getD,List.getElem?_append] using tie
  have bound := abel_with_tie order.length pre.length
    (fun i => if order.getD i p ∈ s then v (order.getD i p) else 0)
    (fun i => if order.getD i p ∈ t then v (order.getD i p) else 0)
    (fun i => w (order.getD i p)) (by simp [order]) bounds
    (fun i => nonneg _) monotoneWeights scoreTie
  simp only [ite_mul,zero_mul] at bound
  rw [sum_order_prefix order nodup p order.length le_rfl (fun e => if e ∈ s then v e*w e else 0),
    sum_order_prefix order nodup p order.length le_rfl (fun e => if e ∈ t then v e*w e else 0),
    List.take_length] at bound
  have complete : order.toFinset = Finset.univ := by
    ext i
    simp only [List.mem_toFinset,Finset.mem_univ,iff_true]
    apply perm.mem_iff.mp
    have h : i ∈ priority.toFinset := by rw [full]; exact Finset.mem_univ i
    exact List.mem_toFinset.mp h
  rw [complete] at bound
  exact bound

#print axioms wall_swap_signal
end
end ZcvidDirectionalMonotone
