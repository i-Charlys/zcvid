import ZcvidConeOracle

namespace ZcvidConeRecognition
open Matrix ZcvidMatroidGreedy ZcvidGreedyExchange ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidDirectionalExchange ZcvidDirectionalFixedPoint ZcvidConeOracle
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def coneDirection (K : ℝ) : Option α → ℝ
  | none => K
  | some _ => 1

theorem offset_center (K : ℝ) (F : Finset (Option α)) :
    branchOffset {none} (coneDirection K) (prefixIndicator F) =
      if none ∈ F then K else 0 := by
  simp [branchOffset,coneDirection,prefixIndicator]

theorem offset_leaves (K : ℝ) (s F : Finset (Option α)) (noCenter : none ∉ s) :
    branchOffset s (coneDirection K) (prefixIndicator F) =
      ((leaves s ∩ leaves F).card : ℝ) := by
  simp only [branchOffset,Fintype.sum_option,noCenter,coneDirection,
    prefixIndicator,one_mul,↓reduceIte,zero_add]
  calc
    (∑ x, if some x ∈ s then (if some x ∈ F then (1 : ℝ) else 0) else 0) =
        ∑ x, if some x ∈ s ∧ some x ∈ F then (1 : ℝ) else 0 := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases hs : some i ∈ s <;> by_cases hF : some i ∈ F <;> simp [hs,hF]
    _ = _ := by
      have sets : Finset.univ.filter (fun x : α => some x ∈ s ∧ some x ∈ F) =
          leaves s ∩ leaves F := by ext x; simp [leaves]
      simp only [Finset.sum_boole,sets]

theorem scan_without_center_valid (P : Finset α → Prop) [DecidablePred P]
    (empty : P ∅) (down : ∀ s t, P t → s ⊆ t → P s)
    (order : List (Option α)) (noCenter : none ∉ order) :
    none ∉ scan (coneFeasible P) order ∅ ∧ P (leaves (scan (coneFeasible P) order ∅)) := by
  have inv := scan_invariant (coneFeasible P) (cone_down P empty down) order ∅
    ((cone_empty P).mpr empty)
  have bound : scan (coneFeasible P) order ∅ ⊆ order.toFinset := by simpa using inv.2.2.1
  have absent : none ∉ scan (coneFeasible P) order ∅ := fun hn =>
    noCenter (List.mem_toFinset.mp (bound hn))
  exact ⟨absent,by simpa [coneFeasible,absent] using inv.1⟩

theorem bound_implies_cone_condition (P : Finset α → Prop) [DecidablePred P]
    (empty : P ∅) (down : ∀ s t, P t → s ⊆ t → P s)
    (singletons : ∀ a, P {a}) (K : ℝ) (hK : 1 < K)
    (bound : ∀ I, P I → (I.card : ℝ) ≤ K)
    (priority : List (Option α)) (full : priority.toFinset = Finset.univ) :
    PrefixExchangeCondition (coneFeasible P) priority (coneDirection K) := by
  intro pre post p q F nodup perm slopes prefixClosed together
  cases p with
  | none =>
    cases q <;> simp [coneDirection] at slopes
    linarith
  | some a =>
    cases q with
    | some b => simp [coneDirection] at slopes
    | none =>
      have parts := List.nodup_append.mp nodup
      have noCenterPre : none ∉ pre := by
        intro hn
        exact parts.2.2 none hn none (by simp) rfl
      have noCenterPost : none ∉ post :=
        (List.nodup_cons.mp (List.nodup_cons.mp parts.2.1).2).1
      by_cases isEmpty : pre = []
      · subst pre
        have before : scan (coneFeasible P) (some a :: none :: post) ∅ =
            scan (coneFeasible P) (some a :: post) ∅ := by
          simpa using skip_center_after_leaf_prefix P empty down singletons [some a] post
            (by simp) (by simp)
        have after : scan (coneFeasible P) (none :: some a :: post) ∅ = {none} := by
          simpa only [scan,Finset.insert_empty,cone_center,ite_eq_left] using
            scan_center_stays P (some a :: post)
        simp only [List.nil_append,before,after]
        obtain ⟨absent,valid⟩ := scan_without_center_valid P empty down (some a :: post)
          (by simpa using noCenterPost)
        by_cases nf : none ∈ F
        · rw [offset_center,ite_eq_left nf,offset_leaves _ _ _ absent]
          have cardBound := Finset.card_le_card
            (Finset.inter_subset_left : leaves (scan (coneFeasible P) (some a :: post) ∅) ∩
              leaves F ⊆ leaves (scan (coneFeasible P) (some a :: post) ∅))
          calc
            _ ≤ ((leaves (scan (coneFeasible P) (some a :: post) ∅)).card : ℝ) := by exact_mod_cast cardBound
            _ ≤ K := bound _ valid
        · have notA : some a ∉ F := fun ha => nf (together.mp ha)
          have emptyF : F = ∅ := by
            apply Finset.eq_empty_iff_forall_notMem.mpr
            intro i hi
            have complete : i ∈ (some a :: none :: post : List (Option α)) := by
              apply perm.mem_iff.mp
              apply List.mem_toFinset.mp
              rw [full]
              exact Finset.mem_univ i
            rcases List.mem_cons.mp complete with same | later
            · exact notA (same ▸ hi)
            · exact notA ((List.pairwise_cons.mp prefixClosed).1 i later hi)
          simp [emptyF,branchOffset,prefixIndicator]
      · have skipBefore := skip_center_after_leaf_prefix P empty down singletons
          (pre ++ [some a]) post (by simp) (by simpa using noCenterPre)
        have skipAfter := skip_center_after_leaf_prefix P empty down singletons
          pre (some a :: post) isEmpty noCenterPre
        have agree : scan (coneFeasible P) (pre ++ some a :: none :: post) ∅ =
            scan (coneFeasible P) (pre ++ none :: some a :: post) ∅ := by
          have first : scan (coneFeasible P) (pre ++ some a :: none :: post) ∅ =
              scan (coneFeasible P) (pre ++ some a :: post) ∅ := by
            simpa only [List.append_assoc,List.singleton_append] using skipBefore
          exact first.trans skipAfter.symm
        rw [agree]

/-- Every feasible leaf set can be placed first in an order. A center
    of weight K then certifies the corresponding cardinality bound. -/
theorem cone_condition_implies_bound (P : Finset α → Prop) [DecidablePred P]
    (empty : P ∅) (down : ∀ s t, P t → s ⊆ t → P s)
    (singletons : ∀ a, P {a}) (K : ℝ) (hK : 1 < K)
    (priority : List (Option α)) (priorityNodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ)
    (condition : PrefixExchangeCondition (coneFeasible P) priority (coneDirection K)) :
    ∀ I, P I → (I.card : ℝ) ≤ K := by
  intro I valid
  by_contra negative
  have nonempty : I ≠ ∅ := by
    intro eqn
    subst I
    simp only [Finset.card_empty,Nat.cast_zero,not_le] at negative
    linarith
  have listNe : I.toList ≠ [] := by simpa using nonempty
  obtain ⟨a,tail,head⟩ := List.exists_cons_of_ne_nil listNe
  let rest := (Finset.univ \ I).toList
  let leafOrder := I.toList ++ rest
  let post := (tail ++ rest).map some
  let outOrder := some a :: none :: post
  have leafNodup : leafOrder.Nodup := by
    simp only [leafOrder,rest,List.nodup_append,Finset.nodup_toList,true_and]
    intro i hi j hj same
    subst j
    exact (Finset.mem_sdiff.mp (Finset.mem_toList.mp hj)).2 (Finset.mem_toList.mp hi)
  have leafFull : leafOrder.toFinset = Finset.univ := by
    ext i
    simp [leafOrder,rest]
  have canonicalNodup : (none :: leafOrder.map some).Nodup := by
    apply List.nodup_cons.mpr
    constructor
    · simp
    · exact leafNodup.map (Option.some_injective α)
  have canonicalFull : (none :: leafOrder.map some).toFinset = Finset.univ := by
    ext i
    cases i with
    | none => simp
    | some i =>
      have member : i ∈ leafOrder := List.mem_toFinset.mp (by rw [leafFull]; simp)
      simp [member]
  have canonicalShape : none :: leafOrder.map some = none :: some a :: post := by
    simp [leafOrder,head,post]
  have movement : outOrder.Perm (none :: leafOrder.map some) := by
    rw [canonicalShape]
    exact List.Perm.swap none (some a) post
  have outNodup : outOrder.Nodup := movement.nodup_iff.mpr canonicalNodup
  have outFull : outOrder.toFinset = Finset.univ := by
    ext i
    simp only [List.mem_toFinset,Finset.mem_univ,iff_true]
    apply movement.mem_iff.mpr
    apply List.mem_toFinset.mp
    rw [canonicalFull]
    exact Finset.mem_univ i
  have perm : priority.Perm outOrder := List.perm_of_nodup_nodup_toFinset_eq
    priorityNodup outNodup (full.trans outFull.symm)
  have forget : scan (coneFeasible P) outOrder ∅ =
      scan (coneFeasible P) (leafOrder.map some) ∅ := by
    have skip := skip_center_after_leaf_prefix P empty down singletons [some a] post
      (by simp) (by simp)
    simpa [outOrder,leafOrder,head,post] using skip
  have before : scan (coneFeasible P) outOrder ∅ = (scan P leafOrder ∅).image some := by
    rw [forget]
    simpa using scan_some_order P leafOrder ∅
  have after : scan (coneFeasible P) (none :: some a :: post) ∅ = {none} := by
    simpa only [scan,Finset.insert_empty,cone_center,↓reduceIte] using scan_center_stays P (some a :: post)
  have bound := condition [] post (some a) none Finset.univ outNodup perm
    (by simpa [coneDirection] using hK) (by simp [List.pairwise_iff_getElem]) (by simp)
  change branchOffset (scan (coneFeasible P) outOrder ∅) (coneDirection K) (prefixIndicator Finset.univ) ≤
    branchOffset (scan (coneFeasible P) (none :: some a :: post) ∅)
      (coneDirection K) (prefixIndicator Finset.univ) at bound
  rw [before,after,offset_center,offset_leaves _ _ _ (by simp),leaves_image] at bound
  have allLeaves : leaves (Finset.univ : Finset (Option α)) = (Finset.univ : Finset α) := by
    ext i
    simp [leaves]
  simp only [allLeaves,Finset.inter_univ,Finset.mem_univ,ite_eq_left] at bound
  have first : scan P I.toList ∅ = I := by
    simpa using scan_all_if_feasible P down I.toList ∅ (by simpa using valid)
  have kept := (scan_invariant P down rest I valid).2.1
  have totalScan : scan P leafOrder ∅ = scan P rest I := by
    dsimp only [leafOrder]
    rw [scan_append,first]
  have subset : I ⊆ scan P leafOrder ∅ := by rw [totalScan]; exact kept
  have cardBound : (I.card : ℝ) ≤ (scan P leafOrder ∅).card := by
    exact_mod_cast Finset.card_le_card subset
  exact negative (cardBound.trans bound)

/-- Exact reduction of cardinality-bounded hereditary feasibility to
    recognition of universally solvable rank-one directions. -/
theorem cone_condition_iff_cardinality_bound (P : Finset α → Prop) [DecidablePred P]
    (empty : P ∅) (down : ∀ s t, P t → s ⊆ t → P s)
    (singletons : ∀ a, P {a}) (K : ℝ) (hK : 1 < K)
    (priority : List (Option α)) (priorityNodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ) :
    PrefixExchangeCondition (coneFeasible P) priority (coneDirection K) ↔
      ∀ I, P I → (I.card : ℝ) ≤ K := by
  constructor
  · exact cone_condition_implies_bound P empty down singletons K hK priority priorityNodup full
  · intro bound
    exact bound_implies_cone_condition P empty down singletons K hK bound priority full

/-- End-to-end reduction to actual real fixed-point equations in the
    cone oracle, rather than just to the intermediate prefix predicate. -/
theorem cone_weak_universal_iff_cardinality_bound (P : Finset α → Prop) [DecidablePred P]
    (empty : P ∅) (down : ∀ s t, P t → s ⊆ t → P s)
    (singletons : ∀ a, P {a}) (K : ℝ) (hK : 1 < K)
    (priority : List (Option α)) (priorityNodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ) :
    (∃ epsilon : ℝ, 0 < epsilon ∧
      ∀ h : ℝ, 0 < h → h < epsilon → ∀ b : Option α → ℝ, (∀ i, 0 < b i) →
        ∃ x, retain (ZcvidGreedyScoreWall.sortedScan (coneFeasible P) priority
          (vecMulVec (fun i => h*coneDirection K i) (fun i => h*coneDirection K i) *ᵥ x+b))
          (vecMulVec (fun i => h*coneDirection K i) (fun i => h*coneDirection K i) *ᵥ x+b) = x) ↔
      ∀ I, P I → (I.card : ℝ) ≤ K := by
  have positive (i : Option α) : 0 < coneDirection K i := by cases i <;> simp [coneDirection]; linarith
  exact (prefix_condition_iff_weak_universal_existence (coneFeasible P) priority priorityNodup
    full (coneDirection K) positive).symm.trans
      (cone_condition_iff_cardinality_bound P empty down singletons K hK priority priorityNodup full)

#print axioms bound_implies_cone_condition
#print axioms cone_condition_iff_cardinality_bound
#print axioms cone_weak_universal_iff_cardinality_bound
end
end ZcvidConeRecognition
