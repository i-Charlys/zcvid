import ZcvidGraphUniqueness
import ZcvidRankOneMultiplicity
import ZcvidDirectionalFixedPoint

namespace ZcvidGraphBistability
open List Matrix ZcvidRealFixedPoint ZcvidRealRankOneObstruction
open ZcvidMatroidGreedy ZcvidGreedyScoreWall ZcvidGraphRecognition
open ZcvidGraphUniqueness ZcvidDirectionalExchange ZcvidDirectionalMonotone
open ZcvidRankOneMultiplicity ZcvidDirectionalFixedPoint
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

omit [Fintype α] in
theorem first_blocks_neighbor (G : SimpleGraph α) [DecidableRel G.Adj]
    (p q : α) (post : List α) (adjacent : G.Adj p q) :
    p ∈ scan (graphOracle G) (p::q::post) ∅ ∧
      q ∉ scan (graphOracle G) (p::q::post) ∅ := by
  have singleton : graphOracle G ({p} : Finset α) := by
    intro i hi j hj different
    simp only [Finset.mem_coe,Finset.mem_singleton] at hi hj
    exact (different (hi.trans hj.symm)).elim
  have start : graphOracle G (insert p ∅) := by simpa using singleton
  simp only [scan,start,↓reduceIte]
  have inv := scan_invariant (graphOracle G) (graph_down G) (q::post) (insert p ∅) start
  have kept := inv.2.1 (Finset.mem_insert_self p ∅)
  refine ⟨kept,?_⟩
  intro present
  exact inv.1 kept present (G.ne_of_adj adjacent) adjacent

/-- A single edge with unequal positive slopes forces two fixed points
    for some positive input at arbitrarily small coupling. -/
theorem increasing_edge_arbitrarily_small_two_fixed
    (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (priorityNodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ) (v : α → ℝ)
    (hv : ∀ i, 0 < v i) (p q : α) (adjacent : G.Adj p q) (slopes : v p < v q)
    (epsilon rho : ℝ) (hepsilon : 0 < epsilon) (hrho : 0 < rho) :
    ∃ (h : ℝ) (b : α → ℝ), 0 < h ∧ h < epsilon ∧ (∀ i, 0 < b i) ∧
      (∀ i, (∑ j, |vecMulVec (fun i => h*v i) (fun i => h*v i) i j|) < min rho (1/2)) ∧
      ∃ x y, x ≠ y ∧
        retain (sortedScan (graphOracle G) priority
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x ∧
        retain (sortedScan (graphOracle G) priority
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ y+b))
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ y+b) = y := by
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
  have sMembers := first_blocks_neighbor G p q post adjacent
  have tMembers := first_blocks_neighbor G q p post (G.adj_symm adjacent)
  have sOffset : branchOffset S v (prefixIndicator {p,q}) = v p := by
    rw [indicator_offset]
    simp [S,sMembers.1,sMembers.2]
  have tOffset : branchOffset T v (prefixIndicator {p,q}) = v q := by
    rw [indicator_offset]
    simp [T,tMembers.1,tMembers.2]
  have closed : (p::q::post).Pairwise (fun i j => j ∈ ({p,q} : Finset α) → i ∈ ({p,q} : Finset α)) := by
    simpa using prefix_set_closed (p::q::post) nodup 2
  obtain ⟨w,W,lower,upper,tie,chamber,gap⟩ := prefix_failure_scores [] post p q
    T S {p,q} v (by simpa using nodup) (by simpa using closed) (by simp)
    (by rw [sOffset,tOffset]; exact slopes)
  exact directional_wall_multiplicity (sortedScan (graphOracle G) priority) S T p q v w W
    hv lower upper tie slopes gap
    (score_wall_locality (graphOracle G) priority [] post p q w
      (by simpa using nodup) (by simpa using priorityPerm) chamber)
    epsilon rho hepsilon hrho

theorem edge_equal_iff_weak_universal_uniqueness
    (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (v : α → ℝ) (hv : ∀ i, 0 < v i) :
    (∀ i j, G.Adj i j → v i = v j) ↔
      ∃ epsilon : ℝ, 0 < epsilon ∧
        ∀ h : ℝ, 0 < h → h < epsilon → ∀ b : α → ℝ, (∀ i, 0 < b i) →
          ∃! x, retain (sortedScan (graphOracle G) priority
            (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
            (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x := by
  constructor
  · intro equal
    obtain ⟨epsilon,positive,bound⟩ := small_direction_interval v (fun i => le_of_lt (hv i))
    refine ⟨epsilon,positive,?_⟩
    intro h hpos hsmall b _
    exact edge_equal_unique_fixed_point G priority nodup _ b
      (fun i j adjacent => congrArg (fun a => h*a) (equal i j adjacent)) (bound h hpos hsmall)
  · rintro ⟨epsilon,positive,unique⟩ i j adjacent
    by_contra different
    have contradictionFor (p q : α) (edge : G.Adj p q) (slopes : v p < v q) : False := by
      obtain ⟨h,b,hpos,hsmall,hb,_,x,y,differentXY,hx,hy⟩ :=
        increasing_edge_arbitrarily_small_two_fixed G priority nodup full v hv p q edge slopes
          epsilon 1 positive (by norm_num)
      obtain ⟨z,_,only⟩ := unique h hpos hsmall b hb
      exact differentXY ((only x hx).trans (only y hy).symm)
    rcases lt_or_gt_of_ne different with smaller | greater
    · exact contradictionFor i j adjacent smaller
    · exact contradictionFor j i (G.adj_symm adjacent) greater

/-- The weak positive-input criterion already characterizes uniqueness
    for every signed input at every admissible spectral scale. -/
theorem edge_equal_iff_signed_spectral_uniqueness
    (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (v : α → ℝ) (hv : ∀ i, 0 < v i) :
    (∀ i j, G.Adj i j → v i = v j) ↔
      ∀ h : ℝ, 0 < h → (∑ i, (h*v i)^2) < 1 → ∀ b : α → ℝ,
        ∃! x, retain (sortedScan (graphOracle G) priority
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b))
          (vecMulVec (fun i => h*v i) (fun i => h*v i) *ᵥ x+b) = x := by
  constructor
  · intro equal h _ small b
    exact edge_equal_unique_fixed_point G priority nodup _ b
      (fun i j adjacent => congrArg (fun a => h*a) (equal i j adjacent)) small
  · intro unique
    apply (edge_equal_iff_weak_universal_uniqueness G priority nodup full v hv).mpr
    obtain ⟨epsilon,positive,bound⟩ := small_direction_interval v (fun i => le_of_lt (hv i))
    exact ⟨epsilon,positive,fun h hpos hsmall b _ => unique h hpos (bound h hpos hsmall) b⟩

#print axioms increasing_edge_arbitrarily_small_two_fixed
#print axioms edge_equal_iff_weak_universal_uniqueness
#print axioms edge_equal_iff_signed_spectral_uniqueness
end
end ZcvidGraphBistability
