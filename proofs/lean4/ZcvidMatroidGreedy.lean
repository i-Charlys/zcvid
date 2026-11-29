import Mathlib.Combinatorics.Matroid.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Combinatorics.Matroid.Minor.Restrict
import Mathlib.LinearAlgebra.Matrix.PosDef

namespace ZcvidMatroidGreedy

variable {α : Type*} [DecidableEq α]

/-- The ordinary sequential feasibility scan, parameterized by its oracle. -/
def scan (feasible : Finset α → Prop) [DecidablePred feasible] :
    List α → Finset α → Finset α
  | [], chosen => chosen
  | e :: rest, chosen =>
      scan feasible rest (if feasible (insert e chosen) then insert e chosen else chosen)

/-- Every rejected element remains impossible to add at the end of a
    hereditary scan. The other conclusions record feasibility and history. -/
theorem scan_invariant (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (order : List α) (chosen : Finset α) (start : feasible chosen) :
    feasible (scan feasible order chosen) ∧
    chosen ⊆ scan feasible order chosen ∧
    scan feasible order chosen ⊆ chosen ∪ order.toFinset ∧
    ∀ e ∈ order, e ∉ scan feasible order chosen →
      ¬ feasible (insert e (scan feasible order chosen)) := by
  induction order generalizing chosen with
  | nil => simp [scan,start]
  | cons e rest ih =>
    by_cases accept : feasible (insert e chosen)
    · simp only [scan,accept,↓reduceIte]
      obtain ⟨valid,kept,bound,reject⟩ := ih (insert e chosen) accept
      refine ⟨valid,?_,?_,?_⟩
      · exact (Finset.subset_insert e chosen).trans kept
      · intro v hv
        have h := bound hv
        simp only [Finset.mem_union,Finset.mem_insert] at h
        simp only [List.toFinset_cons,Finset.mem_union,Finset.mem_insert]
        aesop
      · intro v hv absent
        rcases List.mem_cons.mp hv with rfl | later
        · exact (absent (kept (Finset.mem_insert_self v chosen))).elim
        · exact reject v later absent
    · simp only [scan,accept,↓reduceIte]
      obtain ⟨valid,kept,bound,reject⟩ := ih chosen start
      refine ⟨valid,kept,?_,?_⟩
      · intro v hv
        have h := bound hv
        simp only [Finset.mem_union] at h
        simp only [List.toFinset_cons,Finset.mem_union,Finset.mem_insert]
        aesop
      · intro v hv absent
        rcases List.mem_cons.mp hv with rfl | later
        · intro possible
          apply accept
          apply down _ _ possible
          exact Finset.insert_subset_insert v kept
        · exact reject v later absent

theorem scan_append (feasible : Finset α → Prop) [DecidablePred feasible]
    (first rest : List α) (chosen : Finset α) :
    scan feasible (first ++ rest) chosen =
      scan feasible rest (scan feasible first chosen) := by
  induction first generalizing chosen with
  | nil => rfl
  | cons e tail ih => simpa only [List.cons_append,scan] using ih _

/-- Cardinality maximality follows from the matroid augmentation axiom.
    This formulation also accepts a direct finite independence oracle. -/
theorem rejected_implies_card_bound (feasible : Finset α → Prop)
    (augment : ∀ s t, feasible s → feasible t → s.card < t.card →
      ∃ e ∈ t, e ∉ s ∧ feasible (insert e s))
    (s t ground : Finset α) (hs : feasible s) (ht : feasible t)
    (htground : t ⊆ ground)
    (rejected : ∀ e ∈ ground, e ∉ s → ¬ feasible (insert e s)) :
    t.card ≤ s.card := by
  by_contra h
  have less : s.card < t.card := by omega
  obtain ⟨e,het,hes,possible⟩ := augment s t hs ht less
  exact rejected e (htground het) hes possible

/-- Later, fresh elements leave all earlier scan decisions unchanged. -/
theorem scan_prefix_intersection (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (empty : feasible ∅) (first rest : List α)
    (fresh : Disjoint first.toFinset rest.toFinset) :
    scan feasible (first ++ rest) ∅ ∩ first.toFinset = scan feasible first ∅ := by
  obtain ⟨hp,_,prefix_bound,_⟩ := scan_invariant feasible down first ∅ empty
  obtain ⟨_,kept,total_bound,_⟩ := scan_invariant feasible down rest _ hp
  simp only [Finset.empty_union] at prefix_bound
  rw [scan_append]
  ext v
  constructor
  · intro hv
    obtain ⟨present,earlier⟩ := Finset.mem_inter.mp hv
    rcases Finset.mem_union.mp (total_bound present) with initial | later
    · exact initial
    · exact (Finset.disjoint_left.mp fresh earlier later).elim
  · intro hv
    exact Finset.mem_inter.mpr ⟨kept hv,prefix_bound hv⟩

/-- The glouton dominates every feasible competitor at every prefix.
    This is the combinatorial invariant behind its weighted optimality. -/
theorem prefix_card_bound (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (empty : feasible ∅)
    (augment : ∀ s t, feasible s → feasible t → s.card < t.card →
      ∃ e ∈ t, e ∉ s ∧ feasible (insert e s))
    (first rest : List α) (fresh : Disjoint first.toFinset rest.toFinset)
    (t : Finset α) (ht : feasible t) (htprefix : t ⊆ first.toFinset) :
    t.card ≤ (scan feasible (first ++ rest) ∅ ∩ first.toFinset).card := by
  rw [scan_prefix_intersection feasible down empty first rest fresh]
  obtain ⟨valid,_,_,rejected⟩ := scan_invariant feasible down first ∅ empty
  apply rejected_implies_card_bound feasible augment _ t first.toFinset valid ht htprefix
  intro e he
  exact rejected e (List.mem_toFinset.mp he)

theorem scan_range_prefix_card (feasible : Finset ℕ → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (empty : feasible ∅)
    (augment : ∀ s t, feasible s → feasible t → s.card < t.card →
      ∃ e ∈ t, e ∉ s ∧ feasible (insert e s))
    (N k : ℕ) (hk : k ≤ N) (t : Finset ℕ) (ht : feasible t) :
    (t ∩ Finset.range k).card ≤
      (scan feasible (List.range N) ∅ ∩ Finset.range k).card := by
  let rest := (List.range (N-k)).map (k+·)
  have split : List.range k ++ rest = List.range N := by
    simpa [rest,Nat.add_sub_of_le hk] using (List.range_add (n := k) (m := N-k)).symm
  have fresh : Disjoint (List.range k).toFinset rest.toFinset := by
    apply Finset.disjoint_left.mpr
    intro v hv hr
    have earlier : v < k := List.mem_range.mp (List.mem_toFinset.mp hv)
    obtain ⟨j,_,hj⟩ := List.mem_map.mp (List.mem_toFinset.mp hr)
    omega
  have feasiblePrefix : feasible (t ∩ Finset.range k) :=
    down _ t ht Finset.inter_subset_left
  have bound := prefix_card_bound feasible down empty augment (List.range k)
    rest fresh (t ∩ Finset.range k) feasiblePrefix
      (by simpa only [List.toFinset_range] using
        (Finset.inter_subset_right : t ∩ Finset.range k ⊆ Finset.range k))
  simpa only [split,List.toFinset_range] using bound

/-- Weighted Rado--Edmonds optimality of the actual scan. Priorities are
    indexed 0,...,N-1 and weights are nonnegative and decreasing. -/
theorem scan_weight_optimal (feasible : Finset ℕ → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (empty : feasible ∅)
    (augment : ∀ s t, feasible s → feasible t → s.card < t.card →
      ∃ e ∈ t, e ∉ s ∧ feasible (insert e s))
    (N : ℕ) (w : ℕ → ℝ) (nonneg : 0 ≤ w)
    (sorted : AntitoneOn w (Set.Iio N)) (t : Finset ℕ) (ht : feasible t) :
    (∑ i ∈ Finset.range N, if i ∈ t then w i else 0) ≤
      ∑ i ∈ Finset.range N,
        if i ∈ scan feasible (List.range N) ∅ then w i else 0 := by
  have counts (k : ℕ) (hk : k ≤ N) :
      (∑ i ∈ Finset.range k, if i ∈ t then (1 : ℝ) else 0) ≤
      ∑ i ∈ Finset.range k,
        if i ∈ scan feasible (List.range N) ∅ then (1 : ℝ) else 0 := by
    have h := scan_range_prefix_card feasible down empty augment N k hk t ht
    simp only [Finset.sum_boole]
    exact_mod_cast (show (Finset.range k ∩ t).card ≤
      (Finset.range k ∩ scan feasible (List.range N) ∅).card by
        simpa only [Finset.inter_comm] using h)
  have h := Finset.sum_mul_le_sum_mul_of_sum_range_le counts nonneg sorted
  simpa only [ite_mul,one_mul,zero_mul] using h

theorem matroid_augmentation (M : Matroid α) (s t : Finset α)
    (hs : M.Indep (s : Set α)) (ht : M.Indep (t : Set α))
    (hcard : s.card < t.card) :
    ∃ e ∈ t, e ∉ s ∧ M.Indep ((insert e s : Finset α) : Set α) := by
  have hlt : (s : Set α).encard < (t : Set α).encard := by
    simpa only [Set.encard_coe_eq_coe_finsetCard] using (show (s.card : ℕ∞) < (t.card : ℕ∞) by
      exact_mod_cast hcard)
  obtain ⟨e,he,indep⟩ := hs.augment ht hlt
  exact ⟨e,he.1,he.2,by simpa using indep⟩

noncomputable def matroidScan (M : Matroid ℕ) (N : ℕ) : Finset ℕ := by
  classical
  exact scan (fun s : Finset ℕ => M.Indep (s : Set ℕ)) (List.range N) ∅

/-- The weighted guarantee is instantiated with Mathlib's actual Matroid,
    deriving augmentation from its existing axioms. -/
theorem matroid_scan_weight_optimal (M : Matroid ℕ)
    (N : ℕ) (w : ℕ → ℝ) (nonneg : 0 ≤ w)
    (sorted : AntitoneOn w (Set.Iio N)) (t : Finset ℕ) (ht : M.Indep (t : Set ℕ)) :
    (∑ i ∈ Finset.range N, if i ∈ t then w i else 0) ≤
      ∑ i ∈ Finset.range N, if i ∈ matroidScan M N then w i else 0 := by
  classical
  apply scan_weight_optimal (fun s : Finset ℕ => M.Indep (s : Set ℕ))
    (fun s t h sub => h.subset (by simpa using sub))
    (by simp) (matroid_augmentation M) N w nonneg sorted t ht

/-- Squaring nonnegative scores preserves the scan order, including ties.
    This gives precisely the score criterion used by Euclidean projection. -/
theorem matroid_scan_square_optimal (M : Matroid ℕ)
    (N : ℕ) (y : ℕ → ℝ) (nonneg : 0 ≤ y)
    (sorted : AntitoneOn y (Set.Iio N)) (t : Finset ℕ) (ht : M.Indep (t : Set ℕ)) :
    (∑ i ∈ Finset.range N, if i ∈ t then (y i)^2 else 0) ≤
      ∑ i ∈ Finset.range N, if i ∈ matroidScan M N then (y i)^2 else 0 := by
  apply matroid_scan_weight_optimal M N (fun i => (y i)^2)
    (fun i => sq_nonneg _) ?_ t ht
  intro i hi j hj hij
  have horder := sorted hi hj hij
  have product := mul_nonneg (sub_nonneg.mpr horder) (add_nonneg (nonneg i) (nonneg j))
  nlinarith

theorem sum_order_prefix (order : List α) (nodup : order.Nodup)
    (fallback : α) (k : ℕ) (hk : k ≤ order.length) (f : α → ℝ) :
    (∑ i ∈ Finset.range k, f (order.getD i fallback)) =
      ∑ e ∈ (order.take k).toFinset, f e := by
  apply Finset.sum_bij (fun i _ => order.getD i fallback)
  · intro i hi
    apply List.mem_toFinset.mpr
    apply List.mem_take_iff_getElem.mpr
    refine ⟨i,by simpa [Nat.min_eq_left hk] using Finset.mem_range.mp hi,?_⟩
    simp [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem (show i < order.length by
      have := Finset.mem_range.mp hi
      omega)]
  · intro i hi j hj h
    exact (List.Nodup.getD_inj (by have := Finset.mem_range.mp hi; omega)
      (by have := Finset.mem_range.mp hj; omega) nodup).mp h
  · intro e he
    obtain ⟨i,hi,eqn⟩ := List.mem_take_iff_getElem.mp (List.mem_toFinset.mp he)
    refine ⟨i,Finset.mem_range.mpr (by omega),?_⟩
    simpa [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem (show i < order.length by omega)]
      using eqn
  · intro i hi
    rfl

/-- Weighted optimality for an arbitrary supplied score order. -/
theorem ordered_scan_weight_optimal (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (empty : feasible ∅)
    (augment : ∀ s t, feasible s → feasible t → s.card < t.card →
      ∃ e ∈ t, e ∉ s ∧ feasible (insert e s))
    (order : List α) (nodup : order.Nodup) (fallback : α)
    (w : α → ℝ) (nonneg : 0 ≤ w)
    (sorted : AntitoneOn (fun i => w (order.getD i fallback)) (Set.Iio order.length))
    (t : Finset α) (ht : feasible t) :
    (∑ e ∈ order.toFinset, if e ∈ t then w e else 0) ≤
      ∑ e ∈ order.toFinset, if e ∈ scan feasible order ∅ then w e else 0 := by
  have counts (k : ℕ) (hk : k ≤ order.length) :
      (∑ i ∈ Finset.range k, if order.getD i fallback ∈ t then (1 : ℝ) else 0) ≤
      ∑ i ∈ Finset.range k,
        if order.getD i fallback ∈ scan feasible order ∅ then (1 : ℝ) else 0 := by
    have fresh : Disjoint (order.take k).toFinset (order.drop k).toFinset := by
      have hd : (order.take k ++ order.drop k).Nodup := by simpa using nodup
      have hdisj := (List.nodup_append.mp hd).2.2
      apply Finset.disjoint_left.mpr
      intro e he hr
      exact hdisj e (List.mem_toFinset.mp he) e (List.mem_toFinset.mp hr) rfl
    have bound := prefix_card_bound feasible down empty augment (order.take k) (order.drop k)
      fresh (t ∩ (order.take k).toFinset) (down _ t ht Finset.inter_subset_left)
      Finset.inter_subset_right
    simp only [List.take_append_drop] at bound
    rw [sum_order_prefix order nodup fallback k hk (fun e => if e ∈ t then (1 : ℝ) else 0),
      sum_order_prefix order nodup fallback k hk
        (fun e => if e ∈ scan feasible order ∅ then (1 : ℝ) else 0)]
    simp only [Finset.sum_boole]
    exact_mod_cast (show ((order.take k).toFinset ∩ t).card ≤
      ((order.take k).toFinset ∩ scan feasible order ∅).card by
        simpa only [Finset.inter_comm] using bound)
  have h := Finset.sum_mul_le_sum_mul_of_sum_range_le counts
    (fun i => nonneg (order.getD i fallback)) sorted
  simp only [ite_mul,one_mul,zero_mul] at h
  rw [sum_order_prefix order nodup fallback order.length le_rfl
      (fun e => if e ∈ t then w e else 0),
    sum_order_prefix order nodup fallback order.length le_rfl
      (fun e => if e ∈ scan feasible order ∅ then w e else 0)] at h
  simpa only [List.take_length] using h

noncomputable def scoreOrder (priority : List α) (y : α → ℝ) : List α := by
  classical
  exact priority.mergeSort (fun a b => decide (y b ≤ y a))

omit [DecidableEq α] in
theorem scoreOrder_sorted (priority : List α) (y : α → ℝ) (fallback : α) :
    AntitoneOn (fun i => y ((scoreOrder priority y).getD i fallback))
      (Set.Iio (scoreOrder priority y).length) := by
  classical
  have pairwise : (scoreOrder priority y).Pairwise (fun a b => y b ≤ y a) := by
    have h := List.pairwise_mergeSort (le := fun a b => decide (y b ≤ y a))
      (by intro a b c hab hbc; simp only [decide_eq_true_eq] at *; exact le_trans hbc hab)
      (by intro a b; simp only [Bool.or_eq_true,decide_eq_true_eq]; exact le_total _ _)
      priority
    simpa only [scoreOrder,decide_eq_true_eq] using h
  intro i hi j hj hij
  by_cases eqn : i = j
  · subst j
    exact le_rfl
  · have strict : i < j := by omega
    have h := pairwise.rel_getElem_of_lt hi hj strict
    simpa [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,
      List.getElem?_eq_getElem hj] using h

noncomputable def sortedMatroidScan (M : Matroid α) (priority : List α) (y : α → ℝ) :
    Finset α := by
  classical
  exact scan (fun s : Finset α => M.Indep (s : Set α)) (scoreOrder priority y) ∅

theorem sortedMatroidScan_indep (M : Matroid α) (priority : List α) (y : α → ℝ) :
    M.Indep (sortedMatroidScan M priority y : Set α) := by
  classical
  exact (scan_invariant (fun s : Finset α => M.Indep (s : Set α))
    (fun s t h sub => h.subset (by simpa using sub)) (scoreOrder priority y) ∅
    (by simp)).1

theorem sorted_matroid_square_optimal [Fintype α] (M : Matroid α)
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (fallback : α) (y : α → ℝ) (nonneg : 0 ≤ y)
    (t : Finset α) (ht : M.Indep (t : Set α)) :
    (∑ i, if i ∈ t then (y i)^2 else 0) ≤
      ∑ i, if i ∈ sortedMatroidScan M priority y then (y i)^2 else 0 := by
  classical
  have orderPerm : (scoreOrder priority y).Perm priority := List.mergeSort_perm _ _
  have complete : (scoreOrder priority y).toFinset = Finset.univ := by
    rw [← full]
    ext i
    simp only [List.mem_toFinset]
    exact orderPerm.mem_iff
  have decreasing := scoreOrder_sorted priority y fallback
  have squares : AntitoneOn
      (fun i => (y ((scoreOrder priority y).getD i fallback))^2)
      (Set.Iio (scoreOrder priority y).length) := by
    intro i hi j hj hij
    have horder := decreasing hi hj hij
    have prod := mul_nonneg (sub_nonneg.mpr horder)
      (add_nonneg (nonneg ((scoreOrder priority y).getD i fallback))
        (nonneg ((scoreOrder priority y).getD j fallback)))
    nlinarith
  have h := ordered_scan_weight_optimal (fun s : Finset α => M.Indep (s : Set α))
    (fun s t h sub => h.subset (by simpa using sub)) (by simp)
    (matroid_augmentation M) (scoreOrder priority y) (orderPerm.nodup_iff.mpr nodup)
    fallback (fun i => (y i)^2) (fun i => sq_nonneg _) squares t ht
  have selected : scan (fun s : Finset α => M.Indep (s : Set α))
      (scoreOrder priority y) ∅ = sortedMatroidScan M priority y := rfl
  rw [selected] at h
  simpa only [complete] using h

#print axioms scan_invariant
#print axioms rejected_implies_card_bound
#print axioms prefix_card_bound
#print axioms scan_weight_optimal
#print axioms matroid_scan_weight_optimal
#print axioms matroid_scan_square_optimal
#print axioms ordered_scan_weight_optimal
#print axioms sorted_matroid_square_optimal
end ZcvidMatroidGreedy

