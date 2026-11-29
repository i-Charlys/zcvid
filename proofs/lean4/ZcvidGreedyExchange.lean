import ZcvidMatroidGreedy
import ZcvidRealRankOneObstruction

namespace ZcvidGreedyExchange
open ZcvidMatroidGreedy
open ZcvidRealRankOneObstruction
variable {α β : Type*} [DecidableEq α]

omit [DecidableEq α] in
/-- Adjacent transpositions generate every permutation within the
    original permutation class, including under an arbitrary prefix. -/
theorem perm_invariant_of_swaps (F : List α → β) (anchor : List α)
    (swaps : ∀ pre p q post, (pre ++ p :: q :: post).Perm anchor →
      F (pre ++ p :: q :: post) = F (pre ++ q :: p :: post))
    {xs ys : List α} (perm : xs.Perm ys) (start : xs.Perm anchor) : F xs = F ys := by
  have aux {l r : List α} (h : l.Perm r) :
      ∀ pre, (pre ++ l).Perm anchor → F (pre ++ l) = F (pre ++ r) := by
    induction h with
    | nil => intro pre _; rfl
    | cons a h ih =>
      intro pre valid
      simpa only [List.append_assoc,List.singleton_append] using
        ih (pre ++ [a]) (by simpa only [List.append_assoc,List.singleton_append] using valid)
    | swap p q post =>
      intro pre valid
      exact swaps pre q p post valid
    | trans h1 h2 ih1 ih2 =>
      intro pre valid
      exact (ih1 pre valid).trans (ih2 pre ((h1.append_left pre).symm.trans valid))
  simpa using aux perm [] (by simpa using start)

omit [DecidableEq α] in
/-- Unequal outputs force a witnessed adjacent transposition in the
    same permutation class. -/
theorem exists_changing_swap (F : List α → β) {xs ys : List α}
    (perm : xs.Perm ys) (different : F xs ≠ F ys) :
    ∃ pre p q post, (pre ++ p :: q :: post).Perm xs ∧
      F (pre ++ p :: q :: post) ≠ F (pre ++ q :: p :: post) := by
  by_contra absent
  apply different
  apply perm_invariant_of_swaps F xs ?_ perm (List.Perm.refl xs)
  intro pre p q post valid
  by_contra unequal
  exact absent ⟨pre,p,q,post,valid,unequal⟩

theorem scan_all_if_feasible (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (order : List α) (chosen : Finset α) (possible : feasible (chosen ∪ order.toFinset)) :
    scan feasible order chosen = chosen ∪ order.toFinset := by
  obtain ⟨_,kept,bound,rejected⟩ := scan_invariant feasible down order chosen
    (down _ _ possible Finset.subset_union_left)
  apply Finset.Subset.antisymm bound
  intro e he
  by_contra absent
  have later : e ∈ order := by
    rcases Finset.mem_union.mp he with initial | later
    · exact (absent (kept initial)).elim
    · exact List.mem_toFinset.mp later
  apply rejected e later absent
  apply down _ _ possible
  exact Finset.insert_subset he bound

theorem scan_reject_all (feasible : Finset α → Prop) [DecidablePred feasible]
    (order : List α) (chosen : Finset α)
    (reject : ∀ e ∈ order, ¬ feasible (insert e chosen)) :
    scan feasible order chosen = chosen := by
  induction order with
  | nil => rfl
  | cons e rest ih =>
    simp only [scan,reject e (by simp),↓reduceIte]
    exact ih (fun a ha => reject a (List.mem_cons_of_mem e ha))

/-- Failure of augmentation forces an adjacent exchange that changes
    the cardinality of the genuine greedy scan on the restricted ground. -/
theorem augmentation_failure_changes_card (feasible : Finset α → Prop)
    [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (x y : Finset α) (hx : feasible x) (hy : feasible y) (larger : x.card < y.card)
    (failure : ∀ e ∈ y, e ∉ x → ¬ feasible (insert e x)) :
    ∃ pre p q post,
      (pre ++ p :: q :: post).Nodup ∧
      (pre ++ p :: q :: post).toFinset = x ∪ y ∧
      (scan feasible (pre ++ p :: q :: post) ∅).card ≠
        (scan feasible (pre ++ q :: p :: post) ∅).card := by
  let first := x.toList ++ (y \ x).toList
  let second := y.toList ++ (x \ y).toList
  have firstNodup : first.Nodup := by
    simp only [first,List.nodup_append,Finset.nodup_toList,true_and]
    intro a ha b hb eqn
    subst b
    simp only [Finset.mem_toList,Finset.mem_sdiff] at ha hb
    exact hb.2 ha
  have secondNodup : second.Nodup := by
    simp only [second,List.nodup_append,Finset.nodup_toList,true_and]
    intro a ha b hb eqn
    subst b
    simp only [Finset.mem_toList,Finset.mem_sdiff] at ha hb
    exact hb.2 ha
  have firstGround : first.toFinset = x ∪ y := by
    ext a
    by_cases h : a ∈ x <;> simp [first,h]
  have perm : first.Perm second := by
    apply List.perm_of_nodup_nodup_toFinset_eq firstNodup secondNodup
    ext a
    by_cases hX : a ∈ x <;> by_cases hY : a ∈ y <;> simp [first,second,hX,hY]
  have scanX : scan feasible x.toList ∅ = x := by
    simpa using scan_all_if_feasible feasible down x.toList ∅ (by simpa using hx)
  have scanY : scan feasible y.toList ∅ = y := by
    simpa using scan_all_if_feasible feasible down y.toList ∅ (by simpa using hy)
  have firstResult : scan feasible first ∅ = x := by
    dsimp only [first]
    rw [scan_append,scanX]
    apply scan_reject_all
    intro e he
    have h : e ∈ y ∧ e ∉ x := by simpa using he
    exact failure e h.1 h.2
  have secondContains : y ⊆ scan feasible second ∅ := by
    dsimp only [second]
    rw [scan_append,scanY]
    exact (scan_invariant feasible down (x \ y).toList y hy).2.1
  have different : (scan feasible first ∅).card ≠ (scan feasible second ∅).card := by
    rw [firstResult]
    have bound := Finset.card_le_card secondContains
    omega
  obtain ⟨pre,p,q,post,valid,changed⟩ :=
    exists_changing_swap (fun order => (scan feasible order ∅).card) perm different
  refine ⟨pre,p,q,post,valid.nodup_iff.mpr firstNodup,?_,changed⟩
  calc
    (pre ++ p :: q :: post).toFinset = first.toFinset := by
      ext a
      simp only [List.mem_toFinset]
      exact valid.mem_iff
    _ = x ∪ y := firstGround

theorem scan_absent (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (post : List α) (chosen : Finset α) (valid : feasible chosen)
    (e : α) (initial : e ∉ chosen) (later : e ∉ post) :
    e ∉ scan feasible post chosen := by
  intro present
  have bound := (scan_invariant feasible down post chosen valid).2.2.1 present
  rcases Finset.mem_union.mp bound with h | h
  · exact initial h
  · exact later (List.mem_toFinset.mp h)

/-- Swapping adjacent inputs either leaves the final output identical,
    or the two swapped inputs replace each other in the output.
    Later decisions may change in the latter case. -/
theorem scan_swap_dichotomy (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (post : List α) (chosen : Finset α)
    (p q : α) (different : p ≠ q) (pAbsent : p ∉ chosen) (qAbsent : q ∉ chosen)
    (pLater : p ∉ post) (qLater : q ∉ post) :
    scan feasible (p :: q :: post) chosen = scan feasible (q :: p :: post) chosen ∨
      (p ∈ scan feasible (p :: q :: post) chosen ∧
       q ∉ scan feasible (p :: q :: post) chosen ∧
       q ∈ scan feasible (q :: p :: post) chosen ∧
       p ∉ scan feasible (q :: p :: post) chosen) := by
  by_cases hp : feasible (insert p chosen)
  · by_cases hq : feasible (insert q chosen)
    · by_cases both : feasible (insert q (insert p chosen))
      · have reverse : feasible (insert p (insert q chosen)) := by
          simpa only [Finset.insert_comm] using both
        left
        simp only [scan,hp,hq,both,reverse,↓reduceIte]
        rw [Finset.insert_comm]
      · have reverse : ¬ feasible (insert p (insert q chosen)) := by
          simpa only [Finset.insert_comm] using both
        right
        simp only [scan,hp,hq,both,reverse,↓reduceIte]
        refine ⟨(scan_invariant feasible down post (insert p chosen) hp).2.1
            (Finset.mem_insert_self _ _),?_,
          (scan_invariant feasible down post (insert q chosen) hq).2.1
            (Finset.mem_insert_self _ _),?_⟩
        · exact scan_absent feasible down post _ hp q (by simp [different.symm,qAbsent]) qLater
        · exact scan_absent feasible down post _ hq p (by simp [different,pAbsent]) pLater
    · have noQ : ¬ feasible (insert q (insert p chosen)) :=
        fun h => hq (down _ _ h (Finset.insert_subset_insert q (Finset.subset_insert p chosen)))
      left
      simp only [scan,hp,hq,noQ,↓reduceIte]
  · by_cases hq : feasible (insert q chosen)
    · have noP : ¬ feasible (insert p (insert q chosen)) :=
        fun h => hp (down _ _ h (Finset.insert_subset_insert p (Finset.subset_insert q chosen)))
      left
      simp only [scan,hp,hq,noP,↓reduceIte]
    · left
      simp only [scan,hp,hq,↓reduceIte]

theorem full_scan_swap_dichotomy (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s) (empty : feasible ∅)
    (pre post : List α) (p q : α) (nodup : (pre ++ p :: q :: post).Nodup) :
    scan feasible (pre ++ p :: q :: post) ∅ = scan feasible (pre ++ q :: p :: post) ∅ ∨
      (p ∈ scan feasible (pre ++ p :: q :: post) ∅ ∧
       q ∉ scan feasible (pre ++ p :: q :: post) ∅ ∧
       q ∈ scan feasible (pre ++ q :: p :: post) ∅ ∧
       p ∉ scan feasible (pre ++ q :: p :: post) ∅) := by
  have parts := List.nodup_append.mp nodup
  have pTail := (List.nodup_cons.mp parts.2.1).1
  have qTail := (List.nodup_cons.mp (List.nodup_cons.mp parts.2.1).2).1
  have pPre : p ∉ pre := fun h => parts.2.2 p h p (by simp) rfl
  have qPre : q ∉ pre := fun h => parts.2.2 q h q (by simp) rfl
  have pq : p ≠ q := by
    intro eqn
    subst q
    exact pTail (by simp)
  obtain ⟨_,_,bound,_⟩ := scan_invariant feasible down pre ∅ empty
  simp only [Finset.empty_union] at bound
  have pChosen : p ∉ scan feasible pre ∅ :=
    fun h => pPre (List.mem_toFinset.mp (bound h))
  have qChosen : q ∉ scan feasible pre ∅ :=
    fun h => qPre (List.mem_toFinset.mp (bound h))
  rw [scan_append,scan_append]
  apply scan_swap_dichotomy feasible down post _ p q pq pChosen qChosen
  · intro h
    exact pTail (List.mem_cons_of_mem q h)
  · exact qTail

theorem card_change_has_extra (s t : Finset α) (p q : α)
    (hp : p ∈ s) (hqNot : q ∉ s) (hq : q ∈ t) (hpNot : p ∉ t)
    (different : s.card ≠ t.card) :
    ∃ k, k ≠ p ∧ k ≠ q ∧ ((k ∈ s ∧ k ∉ t) ∨ (k ∈ t ∧ k ∉ s)) := by
  by_contra absent
  have agree (k : α) (kp : k ≠ p) (kq : k ≠ q) : k ∈ s ↔ k ∈ t := by
    constructor
    · intro hs
      by_contra ht
      exact absent ⟨k,kp,kq,Or.inl ⟨hs,ht⟩⟩
    · intro ht
      by_contra hs
      exact absent ⟨k,kp,kq,Or.inr ⟨ht,hs⟩⟩
  have erase : s.erase p = t.erase q := by
    ext k
    by_cases kp : k = p
    · subst k
      simp [hpNot]
    · by_cases kq : k = q
      · subst k
        simp [hqNot]
      · simp only [Finset.mem_erase]
        constructor
        · intro h
          exact ⟨kq,(agree k kp kq).mp h.2⟩
        · intro h
          exact ⟨kp,(agree k kp kq).mpr h.2⟩
  have cards := congrArg Finset.card erase
  have hs := Finset.card_erase_add_one hp
  have ht := Finset.card_erase_add_one hq
  exact different (by omega)

/-- Every augmentation failure yields an adjacent priority exchange
    changing a decision outside the exchanged pair, in every dimension. -/
theorem augmentation_failure_changes_later_decision (feasible : Finset α → Prop)
    [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (x y : Finset α) (hx : feasible x) (hy : feasible y) (larger : x.card < y.card)
    (failure : ∀ e ∈ y, e ∉ x → ¬ feasible (insert e x)) :
    ∃ pre p q post k,
      (pre ++ p :: q :: post).Nodup ∧
      (pre ++ p :: q :: post).toFinset = x ∪ y ∧ k ≠ p ∧ k ≠ q ∧
      ((k ∈ scan feasible (pre ++ p :: q :: post) ∅ ∧
        k ∉ scan feasible (pre ++ q :: p :: post) ∅) ∨
       (k ∈ scan feasible (pre ++ q :: p :: post) ∅ ∧
        k ∉ scan feasible (pre ++ p :: q :: post) ∅)) := by
  obtain ⟨pre,p,q,post,nodup,ground,changed⟩ :=
    augmentation_failure_changes_card feasible down x y hx hy larger failure
  have empty := down ∅ x hx (Finset.empty_subset x)
  rcases full_scan_swap_dichotomy feasible down empty pre post p q nodup with eqn | pair
  · exact (changed (congrArg Finset.card eqn)).elim
  · obtain ⟨k,kp,kq,extra⟩ := card_change_has_extra _ _ p q pair.1 pair.2.1
      pair.2.2.1 pair.2.2.2 changed
    exact ⟨pre,p,q,post,k,nodup,ground,kp,kq,extra⟩

/-- A lost decision outside the pivot pair can be amplified to give
    exactly the weighted signal gap required by the rank-one obstruction. -/
theorem extra_decision_signal_gap [Fintype α] (s t : Finset α) (p q k : α)
    (pq : p ≠ q) (kp : k ≠ p) (kq : k ≠ q) (selected : k ∈ s) (rejected : k ∉ t)
    (w : α → ℝ) (positive : ∀ i, 1 ≤ w i) :
    ∃ v : α → ℝ, (∀ i, 0 < v i) ∧ v p < v q ∧
      branchOffset t v w < branchOffset s v w := by
  let B : ℝ := ∑ i, w i
  have hw (i : α) : 0 ≤ w i := (show (0 : ℝ) ≤ 1 by norm_num).trans (positive i)
  have hB : 0 ≤ B := Finset.sum_nonneg fun i _ => hw i
  let L := 2*B+1
  have hL : 0 < L := by dsimp [L]; linarith
  let v := fun i => if i = k then L else if i = q then (2 : ℝ) else 1
  have hv (i : α) : 0 < v i := by
    dsimp [v]
    split_ifs <;> first | exact hL | norm_num
  have pivot : v p < v q := by
    simp only [v,Ne.symm kp,Ne.symm kq,pq,↓reduceIte]
    norm_num
  have upper (i : α) (hi : i ∈ t) : v i ≤ 2 := by
    have hik : i ≠ k := fun h => rejected (h ▸ hi)
    dsimp [v]
    simp only [hik,↓reduceIte]
    split_ifs <;> norm_num
  have boundT : branchOffset t v w ≤ 2*B := by
    calc
      branchOffset t v w ≤ ∑ i, 2*w i := by
        apply Finset.sum_le_sum
        intro i _
        by_cases hi : i ∈ t
        · simpa only [hi,↓reduceIte] using
            mul_le_mul_of_nonneg_right (upper i hi) (hw i)
        · simp only [hi,↓reduceIte]
          exact mul_nonneg (by norm_num) (hw i)
      _ = 2*B := by rw [Finset.mul_sum]
  have boundS : L*w k ≤ branchOffset s v w := by
    have h := Finset.single_le_sum (s := Finset.univ)
      (f := fun i => if i ∈ s then v i*w i else 0)
      (fun i _ => by split_ifs; exact mul_nonneg (le_of_lt (hv i)) (hw i); exact le_rfl)
      (Finset.mem_univ k)
    simpa [branchOffset,selected,v] using h
  have atLeast : L ≤ L*w k := by
    simpa only [mul_one] using mul_le_mul_of_nonneg_left (positive k) (le_of_lt hL)
  refine ⟨v,hv,pivot,?_⟩
  dsimp [L] at atLeast boundS
  linarith

/-- Orient the exchange so that the extra decision is present before
    the swap and absent after it. -/
theorem augmentation_failure_oriented (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (x y : Finset α) (hx : feasible x) (hy : feasible y) (larger : x.card < y.card)
    (failure : ∀ e ∈ y, e ∉ x → ¬ feasible (insert e x)) :
    ∃ pre p q post k,
      (pre ++ p :: q :: post).Nodup ∧
      (pre ++ p :: q :: post).toFinset = x ∪ y ∧ k ≠ p ∧ k ≠ q ∧
      k ∈ scan feasible (pre ++ p :: q :: post) ∅ ∧
      k ∉ scan feasible (pre ++ q :: p :: post) ∅ := by
  obtain ⟨pre,p,q,post,k,nodup,ground,kp,kq,extra⟩ :=
    augmentation_failure_changes_later_decision feasible down x y hx hy larger failure
  rcases extra with left | right
  · exact ⟨pre,p,q,post,k,nodup,ground,kp,kq,left⟩
  · have swapped : (pre ++ p :: q :: post).Perm (pre ++ q :: p :: post) :=
      (List.Perm.swap q p post).append_left pre
    refine ⟨pre,q,p,post,k,swapped.nodup_iff.mp nodup,?_,kq,kp,right⟩
    rw [← ground]
    ext a
    simp only [List.mem_toFinset]
    exact swapped.symm.mem_iff

theorem scan_fresh_suffix_preserves (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s) (empty : feasible ∅)
    (order suffix : List α) (fresh : Disjoint order.toFinset suffix.toFinset)
    (k : α) (hk : k ∈ order.toFinset) :
    k ∈ scan feasible (order ++ suffix) ∅ ↔ k ∈ scan feasible order ∅ := by
  have h := scan_prefix_intersection feasible down empty order suffix fresh
  have same := Finset.ext_iff.mp h k
  simp only [Finset.mem_inter] at same
  exact ⟨fun h => same.mp ⟨h,hk⟩,fun h => (same.mpr h).1⟩

/-- The witnessed change survives extension to a complete enumeration
    of the finite ground type. -/
theorem augmentation_failure_full_order [Fintype α]
    (feasible : Finset α → Prop) [DecidablePred feasible]
    (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (x y : Finset α) (hx : feasible x) (hy : feasible y) (larger : x.card < y.card)
    (failure : ∀ e ∈ y, e ∉ x → ¬ feasible (insert e x)) :
    ∃ pre p q post k,
      (pre ++ p :: q :: post).Nodup ∧
      (pre ++ p :: q :: post).toFinset = Finset.univ ∧ k ≠ p ∧ k ≠ q ∧
      k ∈ scan feasible (pre ++ p :: q :: post) ∅ ∧
      k ∉ scan feasible (pre ++ q :: p :: post) ∅ := by
  obtain ⟨pre,p,q,post,k,nodup,ground,kp,kq,selected,rejected⟩ :=
    augmentation_failure_oriented feasible down x y hx hy larger failure
  let suffix := (Finset.univ \ (x ∪ y)).toList
  have swappedGround : (pre ++ q :: p :: post).toFinset = x ∪ y := by
    rw [← ground]
    simp only [List.toFinset_append,List.toFinset_cons]
    rw [Finset.insert_comm]
  have fresh : Disjoint (pre ++ p :: q :: post).toFinset suffix.toFinset := by
    simp only [ground,suffix,Finset.toList_toFinset]
    apply Finset.disjoint_left.mpr
    intro a ha hb
    exact (Finset.mem_sdiff.mp hb).2 ha
  have freshSwap : Disjoint (pre ++ q :: p :: post).toFinset suffix.toFinset := by
    simpa only [swappedGround,ground] using fresh
  have fullNodup : ((pre ++ p :: q :: post) ++ suffix).Nodup := by
    apply List.nodup_append.mpr
    refine ⟨nodup,Finset.nodup_toList _,?_⟩
    intro a ha b hb eqn
    subst b
    exact Finset.disjoint_left.mp fresh (List.mem_toFinset.mpr ha) (List.mem_toFinset.mpr hb)
  have kGround : k ∈ x ∪ y := by
    have empty := down ∅ x hx (Finset.empty_subset x)
    have bound := (scan_invariant feasible down (pre ++ p :: q :: post) ∅ empty).2.2.1 selected
    simpa only [Finset.empty_union,ground] using bound
  have empty := down ∅ x hx (Finset.empty_subset x)
  have preserve := scan_fresh_suffix_preserves feasible down empty
    (pre ++ p :: q :: post) suffix fresh k (by simpa only [ground] using kGround)
  have preserveSwap := scan_fresh_suffix_preserves feasible down empty
    (pre ++ q :: p :: post) suffix freshSwap k (by simpa only [swappedGround] using kGround)
  refine ⟨pre,p,q,post ++ suffix,k,?_,?_,kp,kq,?_,?_⟩
  · simpa only [List.append_assoc,List.cons_append] using fullNodup
  · simp only [List.toFinset_append,List.toFinset_cons,suffix,Finset.toList_toFinset]
    have fullUnion : (x ∪ y) ∪ (Finset.univ \ (x ∪ y)) = Finset.univ := by
      simp
    simpa only [← ground,List.toFinset_append,List.toFinset_cons,
      Finset.insert_union,Finset.union_assoc] using fullUnion
  · simpa only [List.append_assoc,List.cons_append] using preserve.mpr selected
  · intro present
    apply rejected
    apply preserveSwap.mp
    simpa only [List.append_assoc,List.cons_append] using present

#print axioms augmentation_failure_changes_card
#print axioms augmentation_failure_changes_later_decision
#print axioms extra_decision_signal_gap
#print axioms augmentation_failure_full_order
end ZcvidGreedyExchange
