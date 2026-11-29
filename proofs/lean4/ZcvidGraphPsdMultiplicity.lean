import ZcvidGraphBistability
import ZcvidMatrixWallMultiplicity

namespace ZcvidGraphPsdMultiplicity
open List Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidMatroidGreedy ZcvidGreedyScoreWall ZcvidGraphRecognition
open ZcvidDirectionalExchange ZcvidDirectionalMonotone ZcvidGraphBistability
open ZcvidMatrixWallMultiplicity
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

theorem psd_unequal_rows_positive_gap (K : Matrix α α ℝ) (psd : K.PosSemidef)
    (p q : α) (different : K p ≠ K q) : 0 < K p p+K q q-2*K p q := by
  let z : α → ℝ := Pi.single p 1-Pi.single q 1
  have symmetry (i j : α) : K j i = K i j := by simpa using psd.isHermitian.apply i j
  have product : K *ᵥ z = fun i => K i p-K i q := by
    ext i
    simp [z,mulVec_sub,col_apply]
  have form : star z ⬝ᵥ (K *ᵥ z) = K p p+K q q-2*K p q := by
    rw [product]
    simp only [star_trivial,z,sub_dotProduct,single_dotProduct,one_mul]
    rw [symmetry p q]
    ring
  have nonnegative := psd.dotProduct_mulVec_nonneg z
  rw [form] at nonnegative
  by_contra notPositive
  have zeroForm : star z ⬝ᵥ (K *ᵥ z) = 0 := by rw [form]; linarith
  have kernel := psd.dotProduct_mulVec_zero_iff.mp zeroForm
  apply different
  ext i
  have entry := congrFun kernel i
  rw [product] at entry
  simp only [Pi.zero_apply] at entry
  rw [symmetry p i,symmetry q i] at entry
  exact sub_eq_zero.mp entry

theorem contrast_eq_offset (K : Matrix α α ℝ) (s : Finset α) (w : α → ℝ) (p q : α) :
    contrast K s w p q = branchOffset s (fun i => K p i-K q i) w := by
  unfold contrast mulVec dotProduct branchOffset
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases present : i ∈ s
  · simp [retain,present]
    ring
  · simp [retain,present]

/-- No sign restriction on matrix entries: any unequal-row edge of a
    positive semidefinite direction forces weak-scale multistability. -/
theorem unequal_edge_two_fixed_small_scales
    (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (priorityNodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ)
    (K : Matrix α α ℝ) (psd : K.PosSemidef)
    (p q : α) (adjacent : G.Adj p q) (differentRows : K p ≠ K q) :
    ∃ epsilon : ℝ, 0 < epsilon ∧ ∀ e : ℝ, 0 < e → e < epsilon →
      ∃ b : α → ℝ, (∀ i, 0 < b i) ∧ ∃ x y, x ≠ y ∧
        retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ x+b))
          ((e • K) *ᵥ x+b) = x ∧
        retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ y+b))
          ((e • K) *ᵥ y+b) = y := by
  have different : p ≠ q := G.ne_of_adj adjacent
  let post := (Finset.univ \ {p,q}).toList
  have nodup : (p::q::post).Nodup := by
    simp [post,List.nodup_cons,different,Ne.symm different]
    exact Finset.nodup_toList _
  have complete : (p::q::post).toFinset = Finset.univ := by
    ext i
    simp [post]
    tauto
  have priorityPerm : priority.Perm (p::q::post) :=
    List.perm_of_nodup_nodup_toFinset_eq priorityNodup nodup (full.trans complete.symm)
  let S := scan (graphOracle G) (p::q::post) ∅
  let T := scan (graphOracle G) (q::p::post) ∅
  let v := fun i => K p i-K q i
  have sMembers := first_blocks_neighbor G p q post adjacent
  have tMembers := first_blocks_neighbor G q p post (G.adj_symm adjacent)
  have sOffset : branchOffset S v (prefixIndicator {p,q}) = v p := by
    rw [indicator_offset]
    simp [S,sMembers.1,sMembers.2]
  have tOffset : branchOffset T v (prefixIndicator {p,q}) = v q := by
    rw [indicator_offset]
    simp [T,tMembers.1,tMembers.2]
  have closed : (p::q::post).Pairwise
      (fun i j => j ∈ ({p,q} : Finset α) → i ∈ ({p,q} : Finset α)) := by
    simpa using prefix_set_closed (p::q::post) nodup 2
  have gap := psd_unequal_rows_positive_gap K psd p q differentRows
  have symmetry : K q p = K p q := by simpa using psd.isHermitian.apply p q
  have weightedGap : branchOffset T v (prefixIndicator {p,q}) <
      branchOffset S v (prefixIndicator {p,q}) := by
    rw [sOffset,tOffset]
    dsimp [v]
    linarith
  obtain ⟨w,_,lower,_,tie,chamber,boostedGap⟩ := prefix_failure_scores [] post p q
    S T {p,q} v (by simpa using nodup) (by simpa using closed) (by simp) weightedGap
  apply wall_two_fixed_small_scales (sortedScan (graphOracle G) priority) K S T p q w
    (fun i => lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1) (lower i)) tie
  · simpa only [contrast_eq_offset,v] using boostedGap
  · exact score_wall_locality (graphOracle G) priority [] post p q w
      (by simpa using nodup) (by simpa using priorityPerm) chamber

#print axioms psd_unequal_rows_positive_gap
#print axioms unequal_edge_two_fixed_small_scales
end
end ZcvidGraphPsdMultiplicity
