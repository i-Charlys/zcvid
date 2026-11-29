import ZcvidGreedyScoreWall
import ZcvidMatroidFixedPoint
import Mathlib.Combinatorics.Matroid.IndepAxioms

namespace ZcvidNonmatroidFixedPoint
open Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidGreedyExchange ZcvidGreedyScoreWall
open ZcvidMatroidGreedy ZcvidMatroidFixedPoint

noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

/-- Full constructive converse from an explicit augmentation failure.
    It uses the actual score sort and hereditary feasibility scan, for
    every fixed initial priority enumeration and every norm target. -/
theorem augmentation_failure_no_fixed (feasible : Finset α → Prop)
    [DecidablePred feasible] (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (priority : List α) (priorityNodup : priority.Nodup)
    (priorityFull : priority.toFinset = Finset.univ)
    (x y : Finset α) (hx : feasible x) (hy : feasible y) (larger : x.card < y.card)
    (failure : ∀ e ∈ y, e ∉ x → ¬ feasible (insert e x))
    (rho : ℝ) (hrho : 0 < rho) :
    ∃ (u b : α → ℝ),
      (∀ i, 0 < u i) ∧ (vecMulVec u u).PosSemidef ∧
      (∀ i, (∑ j, |vecMulVec u u i j|) < min rho (1/2)) ∧ (∀ i, 0 < b i) ∧
      ¬ ∃ z, retain (sortedScan feasible priority (vecMulVec u u *ᵥ z+b))
        (vecMulVec u u *ᵥ z+b) = z := by
  obtain ⟨pre,p,q,post,k,nodup,full,kp,kq,selected,rejected⟩ :=
    augmentation_failure_full_order feasible down x y hx hy larger failure
  have pq : p ≠ q := by
    intro eqn
    subst q
    exact (List.nodup_cons.mp (List.nodup_append.mp nodup).2.1).1 (by simp)
  have priorityPerm : priority.Perm (pre ++ p :: q :: post) :=
    List.perm_of_nodup_nodup_toFinset_eq priorityNodup nodup (priorityFull.trans full.symm)
  obtain ⟨w,W,lower,upper,tie,chamber⟩ := exists_score_wall_weights pre post p q nodup
  let s := ZcvidMatroidGreedy.scan feasible (pre ++ p :: q :: post) ∅
  let t := ZcvidMatroidGreedy.scan feasible (pre ++ q :: p :: post) ∅
  obtain ⟨v,hv,slopes,gap⟩ :=
    extra_decision_signal_gap s t p q k pq kp kq selected rejected w lower
  have locality := score_wall_locality feasible priority pre post p q w nodup priorityPerm chamber
  exact arbitrarily_small_rankOne_obstruction (sortedScan feasible priority) s t p q v w W
    (1/4) hv lower upper tie slopes gap (by norm_num) (by norm_num) locality rho hrho

/-- Universal solvability even just for positive rank-one couplings
    forces the ordinary finite matroid augmentation axiom. -/
theorem universal_rankOne_existence_implies_augmentation (feasible : Finset α → Prop)
    [DecidablePred feasible] (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (priority : List α) (priorityNodup : priority.Nodup)
    (priorityFull : priority.toFinset = Finset.univ)
    (universal : ∀ (u b : α → ℝ), (∀ i, 0 < u i) →
      (∀ i, (∑ j, |vecMulVec u u i j|) < (1/2 : ℝ)) → (∀ i, 0 < b i) →
      ∃ z, retain (sortedScan feasible priority (vecMulVec u u *ᵥ z+b))
        (vecMulVec u u *ᵥ z+b) = z) :
    ∀ x y, feasible x → feasible y → x.card < y.card →
      ∃ e ∈ y, e ∉ x ∧ feasible (insert e x) := by
  intro x y hx hy larger
  by_contra absent
  have failure (e : α) (hey : e ∈ y) (hex : e ∉ x) : ¬ feasible (insert e x) :=
    fun possible => absent ⟨e,hey,hex,possible⟩
  obtain ⟨u,b,hu,_,normBound,hb,noFixed⟩ := augmentation_failure_no_fixed
    feasible down priority priorityNodup priorityFull x y hx hy larger failure 1 (by norm_num)
  apply noFixed
  apply universal u b hu ?_ hb
  intro i
  exact lt_of_lt_of_le (normBound i) (min_le_right _ _)

omit [Fintype α] in
theorem scan_congr_oracle (P Q : Finset α → Prop) [DecidablePred P] [DecidablePred Q]
    (agree : ∀ s, P s ↔ Q s) (order : List α) (chosen : Finset α) :
    scan P order chosen = scan Q order chosen := by
  induction order generalizing chosen with
  | nil => rfl
  | cons e rest ih =>
    by_cases hp : P (insert e chosen)
    · have hq := (agree _).mp hp
      simp only [scan,hp,hq,↓reduceIte]
      exact ih _
    · have hq : ¬ Q (insert e chosen) := fun h => hp ((agree _).mpr h)
      simp only [scan,hp,hq,↓reduceIte]
      exact ih _

theorem augmentation_implies_universal_rankOne_existence (feasible : Finset α → Prop)
    [DecidablePred feasible] (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (empty : feasible ∅)
    (augment : ∀ x y, feasible x → feasible y → x.card < y.card →
      ∃ e ∈ y, e ∉ x ∧ feasible (insert e x))
    (priority : List α) (priorityNodup : priority.Nodup)
    (priorityFull : priority.toFinset = Finset.univ) :
    ∀ (u b : α → ℝ), (∀ i, 0 < u i) →
      (∀ i, (∑ j, |vecMulVec u u i j|) < (1/2 : ℝ)) → (∀ i, 0 < b i) →
      ∃ z, retain (sortedScan feasible priority (vecMulVec u u *ᵥ z+b))
        (vecMulVec u u *ᵥ z+b) = z := by
  classical
  let subProof : ∀ {I J : Finset α}, feasible J → I ⊆ J → feasible I :=
    fun {_ _} h sub => down _ _ h sub
  let augProof : ∀ {I J : Finset α}, feasible I → feasible J → I.card < J.card →
      ∃ e ∈ J, e ∉ I ∧ feasible (insert e I) :=
    fun {_ _} hI hJ smaller => augment _ _ hI hJ smaller
  let groundProof : ∀ {I : Finset α}, feasible I → (I : Set α) ⊆ Set.univ :=
    fun {_} _ => Set.subset_univ _
  let model := IndepMatroid.ofFinset Set.univ feasible empty @subProof @augProof @groundProof
  let M := model.matroid
  have agree (s : Finset α) : M.Indep (s : Set α) ↔ feasible s :=
    IndepMatroid.ofFinset_indep Set.univ feasible empty @subProof @augProof @groundProof
  intro u b hu normBound hb
  have nonnegative (i j : α) : 0 ≤ vecMulVec u u i j :=
    mul_nonneg (le_of_lt (hu i)) (le_of_lt (hu j))
  have rows (i : α) : (∑ j, vecMulVec u u i j) ≤ (1/2 : ℝ) := by
    have h := normBound i
    simp only [abs_of_nonneg (nonnegative i _)] at h
    exact le_of_lt h
  obtain ⟨z,fixed⟩ := matroid_greedy_fixed_point M priority priorityNodup priorityFull
    (vecMulVec u u) b (1/2) (rankOne_psd u) nonnegative
    (fun i => le_of_lt (hb i)) (by norm_num) rows
  have scans (y : α → ℝ) :
      sortedMatroidScan M priority y = sortedScan feasible priority y := by
    exact scan_congr_oracle (fun s : Finset α => M.Indep (s : Set α)) feasible
      agree (scoreOrder priority y) ∅
  change retain (sortedMatroidScan M priority (vecMulVec u u *ᵥ z+b))
    (vecMulVec u u *ᵥ z+b) = z at fixed
  rw [scans] at fixed
  exact ⟨z,fixed⟩

/-- A hereditary nonempty finite independence system satisfies the
    matroid augmentation axiom iff its actual score-sorted greedy map
    always has a real fixed point for positive rank-one couplings
    with row norm less than one half and positive input. -/
theorem augmentation_iff_universal_rankOne_fixed_point (feasible : Finset α → Prop)
    [DecidablePred feasible] (down : ∀ s t, feasible t → s ⊆ t → feasible s)
    (empty : feasible ∅)
    (priority : List α) (priorityNodup : priority.Nodup)
    (priorityFull : priority.toFinset = Finset.univ) :
    (∀ x y, feasible x → feasible y → x.card < y.card →
      ∃ e ∈ y, e ∉ x ∧ feasible (insert e x)) ↔
    (∀ (u b : α → ℝ), (∀ i, 0 < u i) →
      (∀ i, (∑ j, |vecMulVec u u i j|) < (1/2 : ℝ)) → (∀ i, 0 < b i) →
      ∃ z, retain (sortedScan feasible priority (vecMulVec u u *ᵥ z+b))
        (vecMulVec u u *ᵥ z+b) = z) := by
  constructor
  · intro augment
    exact augmentation_implies_universal_rankOne_existence feasible down empty augment
      priority priorityNodup priorityFull
  · exact universal_rankOne_existence_implies_augmentation feasible down
      priority priorityNodup priorityFull

#print axioms augmentation_failure_no_fixed
#print axioms universal_rankOne_existence_implies_augmentation
#print axioms augmentation_iff_universal_rankOne_fixed_point
end
end ZcvidNonmatroidFixedPoint
