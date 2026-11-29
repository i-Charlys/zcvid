import ZcvidRealFixedPoint
import ZcvidMatroidGreedy

namespace ZcvidMatroidFixedPoint
open Matrix ZcvidRealFixedPoint ZcvidMatroidGreedy

noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def greedyMap (M : Matroid α) (priority : List α) (y : α → ℝ) : α → ℝ :=
  retain (sortedMatroidScan M priority y) y

/-- Complete existence result for the actual sorted greedy algorithm
    on a finite Mathlib matroid, with explicit invariant-box budgets. -/
theorem matroid_fixed_point_box (M : Matroid α)
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (A : Matrix α α ℝ) (b : α → ℝ) (R : ℝ)
    (hR : 0 ≤ R) (hA : A.PosSemidef) (hnonneg : ∀ i j, 0 ≤ A i j)
    (hb : ∀ i, 0 ≤ b i) (budget : ∀ i, b i + R * ∑ j, A i j ≤ R) :
    ∃ x : α → ℝ, greedyMap M priority (A *ᵥ x+b) = x := by
  classical
  by_cases inhabited : Nonempty α
  · let fallback := Classical.choice inhabited
    let family : Finset (Finset α) :=
      Finset.univ.filter (fun s => M.Indep (s : Set α))
    have valid (y : α → ℝ) : sortedMatroidScan M priority y ∈ family := by
      simp only [family,Finset.mem_filter,Finset.mem_univ,true_and]
      exact sortedMatroidScan_indep M priority y
    have optimal (y : α → ℝ) (bounds : ∀ i, 0 ≤ y i ∧ y i ≤ R)
        (t : Finset α) (ht : t ∈ family) :
        supportScore t y ≤ supportScore (sortedMatroidScan M priority y) y := by
      have indep : M.Indep (t : Set α) := (Finset.mem_filter.mp ht).2
      exact sorted_matroid_square_optimal M priority nodup full fallback y
        (fun i => (bounds i).1) t indep
    obtain ⟨x,_,fixed⟩ := finite_support_fixed_point family A b R hR hA hnonneg hb budget
      (sortedMatroidScan M priority) valid optimal
    exact ⟨x,fixed⟩
  · have : IsEmpty α := not_nonempty_iff.mp inhabited
    refine ⟨0,?_⟩
    funext i
    exact isEmptyElim i

/-- Main existence theorem. The numerical hypotheses refer to the
    coupling matrix and input only. Sorting and optimality are proved
    for the implemented greedy scan rather than assumed. -/
theorem matroid_greedy_fixed_point (M : Matroid α)
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (A : Matrix α α ℝ) (b : α → ℝ) (r : ℝ)
    (hA : A.PosSemidef) (hnonneg : ∀ i j, 0 ≤ A i j)
    (hb : ∀ i, 0 ≤ b i) (hr : r < 1) (row_bound : ∀ i, ∑ j, A i j ≤ r) :
    ∃ x : α → ℝ, greedyMap M priority (A *ᵥ x+b) = x := by
  let B : ℝ := ∑ i, |b i|
  let R : ℝ := (B+1)/(1-r)
  have hB : 0 ≤ B := Finset.sum_nonneg fun i _ => abs_nonneg _
  have denom : 0 < 1-r := sub_pos.mpr hr
  have hR : 0 ≤ R := le_of_lt (div_pos (by linarith) denom)
  have radius_eq : R*(1-r) = B+1 := div_mul_cancel₀ _ (ne_of_gt denom)
  have budget (i : α) : b i + R * ∑ j, A i j ≤ R := by
    have individual : b i ≤ B :=
      (le_abs_self _).trans (Finset.single_le_sum (fun j _ => abs_nonneg (b j))
        (Finset.mem_univ i))
    have rows := mul_le_mul_of_nonneg_left (row_bound i) hR
    nlinarith
  exact matroid_fixed_point_box M priority nodup full A b R hR hA hnonneg hb budget

#print axioms matroid_fixed_point_box
#print axioms matroid_greedy_fixed_point
end
end ZcvidMatroidFixedPoint
