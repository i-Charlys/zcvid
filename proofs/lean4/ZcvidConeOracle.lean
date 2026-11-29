import ZcvidDirectionalFixedPoint

namespace ZcvidConeOracle
open ZcvidMatroidGreedy ZcvidGreedyExchange ZcvidRealRankOneObstruction
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def leaves (s : Finset (Option α)) : Finset α :=
  Finset.univ.filter (fun a => some a ∈ s)

@[simp] theorem leaves_empty : leaves (∅ : Finset (Option α)) = ∅ := by ext a; simp [leaves]
@[simp] theorem leaves_insert_some (s : Finset (Option α)) (a : α) :
    leaves (insert (some a) s) = insert a (leaves s) := by ext b; simp [leaves]
@[simp] theorem leaves_insert_none (s : Finset (Option α)) :
    leaves (insert none s) = leaves s := by ext b; simp [leaves]
@[simp] theorem leaves_image (s : Finset α) : leaves (s.image some) = s := by
  ext a
  simp [leaves]
@[simp] theorem leaves_singleton_some (a : α) : leaves ({some a} : Finset (Option α)) = {a} := by
  ext b
  simp [leaves]

def coneFeasible (P : Finset α → Prop) (s : Finset (Option α)) : Prop :=
  if none ∈ s then s ⊆ {none} else P (leaves s)

instance (P : Finset α → Prop) [DecidablePred P] (s : Finset (Option α)) :
    Decidable (coneFeasible P s) := by
  unfold coneFeasible
  infer_instance

@[simp] theorem cone_empty (P : Finset α → Prop) : coneFeasible P ∅ ↔ P ∅ := by
  simp [coneFeasible]

@[simp] theorem cone_image (P : Finset α → Prop) (s : Finset α) :
    coneFeasible P (s.image some) ↔ P s := by simp [coneFeasible]

@[simp] theorem cone_singleton_some (P : Finset α → Prop) (a : α) :
    coneFeasible P {some a} ↔ P {a} := by simp [coneFeasible]

@[simp] theorem cone_center (P : Finset α → Prop) : coneFeasible P {none} := by
  simp [coneFeasible]

theorem center_blocked_by_leaf (P : Finset α → Prop) (s : Finset (Option α)) (a : α)
    (ha : some a ∈ s) : ¬ coneFeasible P (insert none s) := by
  simp only [coneFeasible,Finset.mem_insert_self,ite_eq_left]
  intro subset
  have member := subset (Finset.mem_insert_of_mem ha)
  simp at member

theorem cone_down (P : Finset α → Prop) (empty : P ∅)
    (down : ∀ s t, P t → s ⊆ t → P s) :
    ∀ s t, coneFeasible P t → s ⊆ t → coneFeasible P s := by
  intro s t ht sub
  by_cases ns : none ∈ s
  · have nt := sub ns
    simp only [coneFeasible,ns,nt,ite_eq_left] at ht ⊢
    exact sub.trans ht
  · simp only [coneFeasible,ns,↓reduceIte]
    by_cases nt : none ∈ t
    · have tsub : t ⊆ {none} := by simpa [coneFeasible,nt] using ht
      have sempty : s = ∅ := by
        apply Finset.eq_empty_iff_forall_notMem.mpr
        intro a ha
        have anone : a = none := Finset.mem_singleton.mp (tsub (sub ha))
        exact ns (anone ▸ ha)
      simpa [sempty] using empty
    · have pt : P (leaves t) := by simpa [coneFeasible,nt] using ht
      apply down _ _ pt
      intro a ha
      simp only [leaves,Finset.mem_filter,Finset.mem_univ,true_and] at ha ⊢
      exact sub ha

theorem scan_center_stays (P : Finset α → Prop) [DecidablePred P]
    (order : List (Option α)) : scan (coneFeasible P) order {none} = {none} := by
  induction order with
  | nil => rfl
  | cons e rest ih =>
    cases e with
    | none => simpa [scan,coneFeasible] using ih
    | some a =>
      simp [scan,coneFeasible,ih]

theorem scan_some_order (P : Finset α → Prop) [DecidablePred P]
    (order : List α) (chosen : Finset α) :
    scan (coneFeasible P) (order.map some) (chosen.image some) =
      (scan P order chosen).image some := by
  induction order generalizing chosen with
  | nil => rfl
  | cons a rest ih =>
    have mapped : insert (some a) (chosen.image some) = (insert a chosen).image some := by simp
    by_cases accept : P (insert a chosen)
    · have acceptCone : coneFeasible P (insert (some a) (chosen.image some)) := by
        rw [mapped]
        exact (cone_image P _).mpr accept
      simp only [List.map_cons,scan,accept,acceptCone,↓reduceIte]
      rw [mapped]
      exact ih _
    · have rejectCone : ¬ coneFeasible P (insert (some a) (chosen.image some)) := by
        rw [mapped,cone_image]
        exact accept
      simp only [List.map_cons,scan,accept,rejectCone,↓reduceIte]
      exact ih _

theorem nonempty_leaf_prefix_picks_leaf (P : Finset α → Prop) [DecidablePred P]
    (empty : P ∅) (down : ∀ s t, P t → s ⊆ t → P s)
    (singletons : ∀ a, P {a})
    (pre : List (Option α)) (hne : pre ≠ []) (noCenter : none ∉ pre) :
    ∃ a, some a ∈ scan (coneFeasible P) pre ∅ := by
  cases pre with
  | nil => exact (hne rfl).elim
  | cons e rest =>
    cases e with
    | none => exact (noCenter (by simp)).elim
    | some a =>
      have start : coneFeasible P {some a} := (cone_singleton_some P a).mpr (singletons a)
      have kept := (scan_invariant (coneFeasible P) (cone_down P empty down) rest {some a} start).2.1
      refine ⟨a,?_⟩
      simp only [scan,Finset.insert_empty, start,ite_eq_left]
      exact kept (Finset.mem_singleton_self _)

theorem skip_center_after_leaf_prefix (P : Finset α → Prop) [DecidablePred P]
    (empty : P ∅) (down : ∀ s t, P t → s ⊆ t → P s)
    (singletons : ∀ a, P {a})
    (pre post : List (Option α)) (hne : pre ≠ []) (noCenter : none ∉ pre) :
    scan (coneFeasible P) (pre ++ none :: post) ∅ = scan (coneFeasible P) (pre ++ post) ∅ := by
  obtain ⟨a,ha⟩ := nonempty_leaf_prefix_picks_leaf P empty down singletons pre hne noCenter
  have blocked := center_blocked_by_leaf P _ a ha
  simp only [scan_append,scan,blocked,↓reduceIte]

#print axioms skip_center_after_leaf_prefix
end
end ZcvidConeOracle
