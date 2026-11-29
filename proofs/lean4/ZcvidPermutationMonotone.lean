import ZcvidDirectionalMonotone

namespace ZcvidPermutationMonotone
open List
noncomputable section
variable {α : Type*}

def SortedAt (w : α → ℝ) (order : List α) : Prop :=
  order.Pairwise (fun a b => w b ≤ w a)

theorem swap_preserves_sorted (w : α → ℝ) (fixed rest : List α) (p q : α)
    (sorted : SortedAt w (fixed ++ p :: q :: rest)) (tie : w p = w q) :
    SortedAt w (fixed ++ q :: p :: rest) := by
  simpa [SortedAt,List.pairwise_append,List.pairwise_cons,tie,and_comm,and_left_comm,and_assoc]
    using sorted

/-- Move one element left through a block by a sequence of permitted
    adjacent exchanges, keeping the real score order sorted throughout. -/
theorem move_left_monotone (w : α → ℝ) (R : α → α → Prop)
    (F : List α → ℝ) (anchor : List α)
    (swapMono : ∀ fixed p q rest, (fixed ++ p :: q :: rest).Perm anchor →
      SortedAt w (fixed ++ p :: q :: rest) → w p = w q → R p q →
      F (fixed ++ p :: q :: rest) ≤ F (fixed ++ q :: p :: rest))
    (block : List α) (a : α) (rest fixed : List α)
    (perm : (fixed ++ block ++ a :: rest).Perm anchor)
    (sorted : SortedAt w (fixed ++ block ++ a :: rest))
    (beneficial : ∀ b ∈ block, w b = w a ∧ R b a) :
    F (fixed ++ block ++ a :: rest) ≤ F (fixed ++ a :: (block ++ rest)) ∧
      SortedAt w (fixed ++ a :: (block ++ rest)) := by
  induction block generalizing fixed with
  | nil => simpa using And.intro (le_refl (F (fixed ++ a :: rest))) sorted
  | cons b block ih =>
    have tailGood : ∀ c ∈ block, w c = w a ∧ R c a :=
      fun c hc => beneficial c (List.mem_cons_of_mem b hc)
    have tailPerm : ((fixed ++ [b]) ++ block ++ a :: rest).Perm anchor := by
      simpa only [List.append_assoc,List.singleton_append,List.cons_append,List.nil_append] using perm
    have tailSorted : SortedAt w ((fixed ++ [b]) ++ block ++ a :: rest) := by
      simpa only [List.append_assoc,List.singleton_append,List.cons_append,List.nil_append] using sorted
    obtain ⟨first,intermediateSorted⟩ := ih (fixed ++ [b]) tailPerm tailSorted tailGood
    have first' : F (fixed ++ (b :: block) ++ a :: rest) ≤
        F (fixed ++ b :: a :: (block ++ rest)) := by
      simpa only [List.append_assoc,List.singleton_append,List.cons_append,List.nil_append] using first
    have intermediateSorted' : SortedAt w (fixed ++ b :: a :: (block ++ rest)) := by
      simpa only [List.append_assoc,List.singleton_append,List.cons_append,List.nil_append] using intermediateSorted
    have intermediatePerm : (fixed ++ b :: a :: (block ++ rest)).Perm anchor := by
      have movement : (b :: block ++ a :: rest).Perm (b :: a :: (block ++ rest)) :=
        List.Perm.cons b List.perm_middle
      exact ((movement.append_left fixed).symm).trans (by
        simpa only [List.append_assoc,List.cons_append] using perm)
    have headGood := beneficial b (by simp)
    have second := swapMono fixed b a (block ++ rest) intermediatePerm
      intermediateSorted' headGood.1 headGood.2
    refine ⟨?_,?_⟩
    · simpa only [List.cons_append] using first'.trans second
    · simpa only [List.cons_append] using
        swap_preserves_sorted w fixed (block ++ rest) b a intermediateSorted' headGood.1

/-- If every inversion between two permutations can be repaired by a
    permitted tied-score exchange, their scalar values are ordered.
    This also covers simultaneous ties of arbitrarily many scores. -/
theorem permutation_monotone_of_inversions (w : α → ℝ) (R : α → α → Prop)
    (F : List α → ℝ) (anchor : List α)
    (swapMono : ∀ fixed p q rest, (fixed ++ p :: q :: rest).Perm anchor →
      SortedAt w (fixed ++ p :: q :: rest) → w p = w q → R p q →
      F (fixed ++ p :: q :: rest) ≤ F (fixed ++ q :: p :: rest))
    (xs ys : List α) (perm : xs.Perm ys) (nodup : xs.Nodup)
    (inversions : ∀ a b, [a,b] <+ xs → [b,a] <+ ys → w a = w b ∧ R a b)
    (fixed : List α) (anchorPerm : (fixed ++ xs).Perm anchor)
    (sorted : SortedAt w (fixed ++ xs)) :
    F (fixed ++ xs) ≤ F (fixed ++ ys) ∧ SortedAt w (fixed ++ ys) := by
  induction ys generalizing xs fixed with
  | nil =>
    have empty := List.Perm.eq_nil perm
    subst xs
    exact ⟨le_rfl,sorted⟩
  | cons a ys ih =>
    have member : a ∈ xs := perm.mem_iff.mpr (by simp)
    obtain ⟨block,rest,rfl⟩ := List.append_of_mem member
    have tailPerm : (block ++ rest).Perm ys :=
      (List.perm_middle.symm.trans perm).cons_inv
    have tailNodup : (block ++ rest).Nodup :=
      nodup.sublist ((List.Sublist.refl block).append (List.sublist_cons_self a rest))
    have good (b : α) (hb : b ∈ block) : w b = w a ∧ R b a := by
      have ba : [b,a] <+ block ++ a :: rest := by
        exact (List.singleton_sublist.mpr hb).append (List.singleton_sublist.mpr (by simp))
      have notA : b ≠ a := by
        have parts := List.nodup_append.mp nodup
        exact parts.2.2 b hb a (by simp)
      have bIn : b ∈ ys := by
        have whole := perm.mem_iff.mp (List.mem_append_left _ hb)
        exact (List.mem_cons.mp whole).resolve_left notA
      have ab : [a,b] <+ a :: ys := (List.singleton_sublist.mpr bIn).cons_cons a
      exact inversions b a ba ab
    obtain ⟨first,movedSorted⟩ := move_left_monotone w R F anchor swapMono
      block a rest fixed (by simpa only [List.append_assoc] using anchorPerm)
      (by simpa only [List.append_assoc] using sorted) good
    have movedPerm : ((fixed ++ [a]) ++ (block ++ rest)).Perm anchor := by
      have movement := (List.perm_middle (a := a) (l₁ := block) (l₂ := rest)).append_left fixed
      simpa only [List.append_assoc,List.singleton_append] using movement.symm.trans anchorPerm
    have tailInversions (b c : α) (bc : [b,c] <+ block ++ rest) (cb : [c,b] <+ ys) :
        w b = w c ∧ R b c := by
      exact inversions b c (bc.middle a) (cb.cons a)
    obtain ⟨second,finalSorted⟩ := ih (block ++ rest) tailPerm tailNodup tailInversions
      (fixed ++ [a]) movedPerm
      (by simpa only [List.append_assoc,List.singleton_append] using movedSorted)
    have second' : F (fixed ++ a :: (block ++ rest)) ≤ F (fixed ++ a :: ys) := by
      simpa only [List.append_assoc,List.singleton_append] using second
    refine ⟨?_,?_⟩
    · simpa only [List.append_assoc,List.singleton_append] using first.trans second'
    · simpa only [List.append_assoc,List.singleton_append] using finalSorted

#print axioms permutation_monotone_of_inversions
end
end ZcvidPermutationMonotone
