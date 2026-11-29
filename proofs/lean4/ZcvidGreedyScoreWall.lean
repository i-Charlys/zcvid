import ZcvidGreedyExchange

namespace ZcvidGreedyScoreWall
variable {α : Type*}

theorem sorted_forced_head (y : α → ℝ) (a : α) (tail out : List α)
    (top : ∀ b ∈ tail, y b < y a) (perm : out.Perm (a :: tail))
    (sorted : out.Pairwise (fun i j => y j ≤ y i)) :
    ∃ rest, out = a :: rest ∧ rest.Perm tail := by
  cases out with
  | nil => have h := perm.length_eq; simp at h
  | cons b rest =>
    by_cases same : b = a
    · subst b
      exact ⟨rest,rfl,perm.cons_inv⟩
    · have bin : b ∈ tail := by
        have h := perm.mem_iff.mp (by simp : b ∈ b :: rest)
        rcases List.mem_cons.mp h with eqn | later
        · exact (same eqn).elim
        · exact later
      have ain : a ∈ rest := by
        have h := perm.mem_iff.mpr (by simp : a ∈ a :: tail)
        rcases List.mem_cons.mp h with eqn | later
        · exact (same eqn.symm).elim
        · exact later
      have weak := (List.pairwise_cons.mp sorted).1 a ain
      have strict := top b bin
      linarith

theorem strict_sorted_unique (y : α → ℝ) (order out : List α)
    (strict : order.Pairwise (fun i j => y j < y i))
    (perm : out.Perm order) (sorted : out.Pairwise (fun i j => y j ≤ y i)) :
    out = order := by
  induction order generalizing out with
  | nil => exact List.Perm.eq_nil perm
  | cons a tail ih =>
    have parts := List.pairwise_cons.mp strict
    obtain ⟨rest,rfl,tailPerm⟩ := sorted_forced_head y a tail out parts.1 perm sorted
    have eqn := ih rest parts.2 tailPerm (List.pairwise_cons.mp sorted).2
    rw [eqn]

/-- If exactly two top-priority elements may exchange order, every
    sorted permutation is one of the two adjacent orders. -/
theorem two_top_orders (y : α → ℝ) (p q : α) (post out : List α)
    (nodup : (p :: q :: post).Nodup)
    (topP : ∀ b ∈ post, y b < y p) (topQ : ∀ b ∈ post, y b < y q)
    (tailStrict : post.Pairwise (fun i j => y j < y i))
    (perm : out.Perm (p :: q :: post))
    (sorted : out.Pairwise (fun i j => y j ≤ y i)) :
    (y q ≤ y p ∧ out = p :: q :: post) ∨
      (y p ≤ y q ∧ out = q :: p :: post) := by
  classical
  cases out with
  | nil => have h := perm.length_eq; simp at h
  | cons a rest =>
    have head := perm.mem_iff.mp (by simp : a ∈ a :: rest)
    rcases List.mem_cons.mp head with eqP | later
    · subst a
      obtain ⟨remaining,rfl,tailPerm⟩ := sorted_forced_head y q post rest topQ
        perm.cons_inv (List.pairwise_cons.mp sorted).2
      have eqn := strict_sorted_unique y post remaining tailStrict tailPerm
        (List.pairwise_cons.mp (List.pairwise_cons.mp sorted).2).2
      refine Or.inl ⟨(List.pairwise_cons.mp sorted).1 q (by simp),?_⟩
      rw [eqn]
    · rcases List.mem_cons.mp later with eqQ | inPost
      · subst a
        have perm' : (q :: rest).Perm (q :: p :: post) :=
          perm.trans (List.Perm.swap q p post)
        obtain ⟨remaining,rfl,tailPerm⟩ := sorted_forced_head y p post rest topP
          perm'.cons_inv (List.pairwise_cons.mp sorted).2
        have eqn := strict_sorted_unique y post remaining tailStrict tailPerm
          (List.pairwise_cons.mp (List.pairwise_cons.mp sorted).2).2
        refine Or.inr ⟨(List.pairwise_cons.mp sorted).1 p (by simp),?_⟩
        rw [eqn]
      · have notP : a ≠ p := by
          intro eqn
          subst a
          exact (List.nodup_cons.mp nodup).1 (List.mem_cons_of_mem q inPost)
        have pin : p ∈ rest := by
          have h := perm.mem_iff.mpr (by simp : p ∈ p :: q :: post)
          rcases List.mem_cons.mp h with eqn | h
          · exact (notP eqn.symm).elim
          · exact h
        have weak := (List.pairwise_cons.mp sorted).1 p pin
        have strict := topP a inPost
        linarith

/-- All strict comparisons except one adjacent pair force the entire
    sorted permutation to be one of the two adjacent orders. -/
theorem adjacent_orders_only (y : α → ℝ) (pre post : List α) (p q : α)
    (out : List α) (nodup : (pre ++ p :: q :: post).Nodup)
    (chamber : (pre ++ p :: q :: post).Pairwise
      (fun a b => (a = p ∧ b = q) ∨ y b < y a))
    (perm : out.Perm (pre ++ p :: q :: post))
    (sorted : out.Pairwise (fun i j => y j ≤ y i)) :
    (y q ≤ y p ∧ out = pre ++ p :: q :: post) ∨
      (y p ≤ y q ∧ out = pre ++ q :: p :: post) := by
  classical
  induction pre generalizing out with
  | nil =>
    have pParts := List.pairwise_cons.mp chamber
    have qParts := List.pairwise_cons.mp pParts.2
    have pAbsent := (List.nodup_cons.mp nodup).1
    have qAbsent := (List.nodup_cons.mp (List.nodup_cons.mp nodup).2).1
    have pq : p ≠ q := by intro h; subst q; exact pAbsent (by simp)
    have topP (b : α) (hb : b ∈ post) : y b < y p := by
      rcases pParts.1 b (List.mem_cons_of_mem q hb) with ⟨_,eqn⟩ | strict
      · subst b
        exact (qAbsent hb).elim
      · exact strict
    have topQ (b : α) (hb : b ∈ post) : y b < y q := by
      rcases qParts.1 b hb with ⟨eqn,_⟩ | strict
      · exact (pq eqn.symm).elim
      · exact strict
    have tailStrict : post.Pairwise (fun a b => y b < y a) := by
      apply List.Pairwise.imp_of_mem ?_ qParts.2
      intro a b ha hb relation
      rcases relation with ⟨eqn,_⟩ | strict
      · subst a
        exact (pAbsent (List.mem_cons_of_mem q ha)).elim
      · exact strict
    exact two_top_orders y p q post out nodup topP topQ tailStrict perm sorted
  | cons a pre ih =>
    have parts := List.pairwise_cons.mp chamber
    have unique := List.nodup_cons.mp nodup
    have ap : a ≠ p := by
      intro eqn
      subst a
      exact unique.1 (by simp)
    have top (b : α) (hb : b ∈ pre ++ p :: q :: post) : y b < y a := by
      rcases parts.1 b hb with ⟨eqn,_⟩ | strict
      · exact (ap eqn).elim
      · exact strict
    obtain ⟨remaining,rfl,tailPerm⟩ :=
      sorted_forced_head y a (pre ++ p :: q :: post) out top perm sorted
    rcases ih remaining unique.2 parts.2 tailPerm (List.pairwise_cons.mp sorted).2 with
      ⟨side,eqn⟩ | ⟨side,eqn⟩
    · exact Or.inl ⟨side,by simp only [List.cons_append]; rw [eqn]⟩
    · exact Or.inr ⟨side,by simp only [List.cons_append]; rw [eqn]⟩

variable [DecidableEq α]
open ZcvidMatroidGreedy

noncomputable def sortedScan (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority : List α) (y : α → ℝ) : Finset α :=
  scan feasible (scoreOrder priority y) ∅

/-- A quarter-unit score neighborhood preserves every unit-separated
    comparison outside the adjacent pivot pair. -/
theorem score_wall_locality (feasible : Finset α → Prop) [DecidablePred feasible]
    (priority pre post : List α) (p q : α) (w : α → ℝ)
    (nodup : (pre ++ p :: q :: post).Nodup)
    (priorityPerm : priority.Perm (pre ++ p :: q :: post))
    (chamber : (pre ++ p :: q :: post).Pairwise
      (fun a b => (a = p ∧ b = q) ∨ w b+1 ≤ w a)) :
    ∀ y, (∀ i, |y i-w i| < (1/4 : ℝ)) →
      (y q ≤ y p ∧ sortedScan feasible priority y = scan feasible (pre ++ p :: q :: post) ∅) ∨
      (y p ≤ y q ∧ sortedScan feasible priority y = scan feasible (pre ++ q :: p :: post) ∅) := by
  intro y near
  have preserved : (pre ++ p :: q :: post).Pairwise
      (fun a b => (a = p ∧ b = q) ∨ y b < y a) := by
    apply chamber.imp
    intro a b relation
    rcases relation with same | gap
    · exact Or.inl same
    · obtain ⟨aLow,aHigh⟩ := abs_lt.mp (near a)
      obtain ⟨bLow,bHigh⟩ := abs_lt.mp (near b)
      exact Or.inr (by linarith)
  have perm : (scoreOrder priority y).Perm (pre ++ p :: q :: post) :=
    (List.mergeSort_perm _ _).trans priorityPerm
  have sorted : (scoreOrder priority y).Pairwise (fun a b => y b ≤ y a) := by
    apply List.pairwise_iff_getElem.mpr
    intro i j hi hj hij
    have h := scoreOrder_sorted priority y p hi hj (le_of_lt hij)
    simpa [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,
      List.getElem?_eq_getElem hj] using h
  rcases adjacent_orders_only y pre post p q (scoreOrder priority y) nodup preserved perm sorted with
    ⟨side,eqn⟩ | ⟨side,eqn⟩
  · exact Or.inl ⟨side,by simp only [sortedScan,eqn]⟩
  · exact Or.inr ⟨side,by simp only [sortedScan,eqn]⟩

/-- Explicit integer-valued scores realize any adjacent score wall,
    with unit gaps at all other ordered pairs. -/
theorem exists_score_wall_weights (pre post : List α) (p q : α)
    (nodup : (pre ++ p :: q :: post).Nodup) :
    ∃ (w : α → ℝ) (W : ℝ),
      (∀ i, 1 ≤ w i) ∧ (∀ i, w i ≤ W) ∧ w p = w q ∧
      (pre ++ p :: q :: post).Pairwise
        (fun a b => (a = p ∧ b = q) ∨ w b+1 ≤ w a) := by
  classical
  let order := pre ++ p :: q :: post
  have parts := List.nodup_append.mp nodup
  have pPre : p ∉ pre := fun h => parts.2.2 p h p (by simp) rfl
  have qPre : q ∉ pre := fun h => parts.2.2 q h q (by simp) rfl
  have pq : p ≠ q := by
    intro eqn
    subst q
    exact (List.nodup_cons.mp parts.2.1).1 (by simp)
  have pIndex : order.idxOf p = pre.length := by
    simp [order,List.idxOf_append_of_notMem pPre]
  have qIndex : order.idxOf q = pre.length+1 := by
    simp [order,List.idxOf_append_of_notMem qPre,List.idxOf_cons_ne (q :: post) pq]
  let w := fun i => (order.length+1 : ℝ) - (order.idxOf i : ℝ) + if i = q then 1 else 0
  refine ⟨w,(order.length+2 : ℝ),?_,?_,?_,?_⟩
  · intro i
    have bound : (order.idxOf i : ℝ) ≤ order.length := by
      exact_mod_cast (List.idxOf_le_length (a := i) (l := order))
    dsimp only [w]
    split_ifs <;> linarith
  · intro i
    have positive : (0 : ℝ) ≤ order.idxOf i := Nat.cast_nonneg _
    dsimp only [w]
    split_ifs <;> linarith
  · simp only [w,pIndex,qIndex,pq,↓reduceIte,Nat.cast_add,Nat.cast_one]
    ring
  · change order.Pairwise (fun a b => (a = p ∧ b = q) ∨ w b+1 ≤ w a)
    apply List.pairwise_iff_getElem.mpr
    intro i j hi hj hij
    have idxI : order.idxOf order[i] = i := nodup.idxOf_getElem i hi
    have idxJ : order.idxOf order[j] = j := nodup.idxOf_getElem j hj
    by_cases rightQ : order[j] = q
    · have jEq : j = pre.length+1 := by
        have h := congrArg (fun a => order.idxOf a) rightQ
        simpa only [idxJ,qIndex] using h
      by_cases leftP : order[i] = p
      · exact Or.inl ⟨leftP,rightQ⟩
      · have iNe : i ≠ pre.length := by
          intro eqn
          apply leftP
          have indexeq : order.idxOf order[i] = order.idxOf p := by
            simpa only [idxI,pIndex] using eqn
          have get := List.getElem_idxOf (show order.idxOf p < order.length by
            rw [pIndex]
            simp [order])
          have sameIndex : order.idxOf p = i := indexeq.symm.trans idxI
          simpa only [sameIndex] using get
        have margin : i+2 ≤ j := by omega
        have castMargin : (i : ℝ)+2 ≤ j := by exact_mod_cast margin
        have leftQ : order[i] ≠ q := by
          intro eqn
          have indexeq := congrArg (fun a => order.idxOf a) (eqn.trans rightQ.symm)
          have : i = j := by simpa only [idxI,idxJ] using indexeq
          omega
        have qAtJ : order.idxOf q = j := by rw [← rightQ,idxJ]
        right
        simp only [w,idxI,leftQ,rightQ,qAtJ,↓reduceIte]
        linarith
    · have castMargin : (i : ℝ)+1 ≤ j := by exact_mod_cast (Nat.succ_le_iff.mpr hij)
      right
      by_cases leftQ : order[i] = q
      · have qAtI : order.idxOf q = i := by rw [← leftQ,idxI]
        simp only [w,idxJ,leftQ,rightQ,qAtI,↓reduceIte]
        linarith
      · simp only [w,idxI,idxJ,leftQ,rightQ,↓reduceIte]
        linarith

#print axioms two_top_orders
#print axioms adjacent_orders_only
#print axioms score_wall_locality
#print axioms exists_score_wall_weights
end ZcvidGreedyScoreWall
