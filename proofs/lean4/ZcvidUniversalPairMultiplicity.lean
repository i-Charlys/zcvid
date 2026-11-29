import ZcvidPathSpectralUniqueness

namespace ZcvidUniversalPairMultiplicity
open List Matrix ZcvidRealFixedPoint ZcvidMatroidGreedy ZcvidGreedyScoreWall
open ZcvidGraphRecognition ZcvidGraphUniqueness ZcvidGraphPsdMultiplicity
open ZcvidSpectralUniqueness ZcvidPathSpectralUniqueness
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

omit [Fintype α] in
theorem scan_after_universal (G : SimpleGraph α) [DecidableRel G.Adj] (p : α)
    (universal : ∀ j, j ≠ p → G.Adj p j) (order : List α) :
    scan (graphOracle G) order {p} = {p} := by
  have singleton : graphOracle G ({p} : Finset α) := by simp [graphOracle,SimpleGraph.IsIndepSet]
  induction order with
  | nil => rfl
  | cons j rest ih =>
    by_cases same : j = p
    · subst j
      simpa [scan,singleton] using ih
    · have rejected : ¬ graphOracle G (insert j {p}) := by
        intro valid
        exact valid (Finset.mem_insert_of_mem (Finset.mem_singleton_self p))
          (Finset.mem_insert_self j {p}) (Ne.symm same) (universal j same)
      simpa [scan,rejected] using ih

theorem universal_unique_max_selected (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (p : α) (universal : ∀ j, j ≠ p → G.Adj p j) (y : α → ℝ)
    (highest : ∀ j, j ≠ p → y j < y p) : sortedScan (graphOracle G) priority y = {p} := by
  let tail := (Finset.univ.erase p).toList
  have orderNodup : (p::tail).Nodup := by simp [tail,List.nodup_cons,Finset.nodup_toList]
  have complete : (p::tail).toFinset = Finset.univ := by ext j; simp [tail]
  have perm : (scoreOrder priority y).Perm (p::tail) := (List.mergeSort_perm _ _).trans
    (List.perm_of_nodup_nodup_toFinset_eq nodup orderNodup (full.trans complete.symm))
  have sorted : (scoreOrder priority y).Pairwise (fun i j => y j ≤ y i) := by
    have pair := List.pairwise_mergeSort (le := fun a b => decide (y b ≤ y a))
      (by intro a b c hab hbc; simp only [decide_eq_true_eq] at *; exact le_trans hbc hab)
      (by intro a b; simp only [Bool.or_eq_true,decide_eq_true_eq]; exact le_total _ _) priority
    simpa only [scoreOrder,decide_eq_true_eq] using pair
  obtain ⟨rest,head,_⟩ := sorted_forced_head y p tail (scoreOrder priority y)
    (by intro j hj; exact highest j (by simpa [tail] using hj)) perm sorted
  have singleton : graphOracle G ({p} : Finset α) := by simp [graphOracle,SimpleGraph.IsIndepSet]
  simpa [sortedScan,head,scan,singleton] using scan_after_universal G p universal rest

theorem psd_pair_overlap (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (positive : (1-M).PosDef) (p q : α) (different : M p ≠ M q) :
    (1-M p p)*(1-M q q) < (1-M p q)^2 := by
  have entry := spectral_entry_bounds M psd positive
  have gap := psd_unequal_rows_positive_gap M psd p q different
  have product := mul_pos gap
    (show 0 < 4-M p p-M q q-2*M p q by linarith [entry p p,entry q q,entry p q])
  nlinarith [sq_nonneg (M p p-M q q)]

/-- Two conflicting universal vertices with unequal matrix rows force
    two fixed points at this fixed spectral scale, with a positive input. -/
theorem unequal_universal_vertices_two_fixed (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1-M).PosDef)
    (p q : α) (up : ∀ j, j ≠ p → G.Adj p j) (uq : ∀ j, j ≠ q → G.Adj q j)
    (differentRows : M p ≠ M q) :
    ∃ b : α → ℝ, (∀ i, 0 < b i) ∧ ∃ x y, x ≠ y ∧
      retain (sortedScan (graphOracle G) priority (M *ᵥ x+b)) (M *ᵥ x+b) = x ∧
      retain (sortedScan (graphOracle G) priority (M *ᵥ y+b)) (M *ᵥ y+b) = y := by
  classical
  have different : p ≠ q := by intro same; exact differentRows (congrArg M same)
  have entry := spectral_entry_bounds M psd positive
  have symmetry : M q p = M p q := by simpa using psd.isHermitian.apply p q
  let A := 1-M p p
  let B := 1-M q q
  let C := 1-M p q
  have ap : 0 < A := by dsimp [A]; linarith [entry p p]
  have bp : 0 < B := by dsimp [B]; linarith [entry q q]
  have cp : 0 < C := by dsimp [C]; linarith [entry p q]
  have interval : B/C < C/A := by
    apply (div_lt_div_iff₀ cp ap).mpr
    have overlap := psd_pair_overlap M psd positive p q differentRows
    dsimp [A,B,C]
    nlinarith
  let t := (B/C+C/A)/2
  have tp : 0 < t := by dsimp [t]; positivity
  have lower : B/C < t := by dsimp [t]; linarith
  have upper : t < C/A := by dsimp [t]; linarith
  let xp := 1/A
  let xq := t/B
  have xpp : 0 < xp := div_pos (by norm_num) ap
  have xqp : 0 < xq := div_pos tp bp
  have xpEquation : A*xp = 1 := by dsimp [xp]; field_simp
  have xqEquation : B*xq = t := by dsimp [xq]; field_simp
  have pairP : M q p*xp+t < xp := by
    have bound : t < C*xp := by simpa [xp,div_eq_mul_inv] using upper
    rw [symmetry]
    dsimp [C] at bound
    nlinarith
  have pairQ : M p q*xq+1 < xq := by
    have bound := (div_lt_iff₀ cp).mp lower
    have rearranged : 1 < C*xq := by
      dsimp [xq]
      rw [← mul_div_assoc]
      apply (lt_div_iff₀ bp).mpr
      nlinarith
    dsimp [C] at rearranged
    nlinarith
  let b := fun i => if i = p then 1 else if i = q then t else
    min ((1-M i p)*xp) ((1-M i q)*xq)/2
  have positiveBias (i : α) : 0 < b i := by
    dsimp [b]
    split_ifs
    · norm_num
    · exact tp
    · exact div_pos (lt_min (mul_pos (by linarith [entry i p]) xpp)
        (mul_pos (by linarith [entry i q]) xqp)) (by norm_num)
  have bpValue : b p = 1 := by simp [b]
  have bqValue : b q = t := by simp [b,Ne.symm different]
  have otherP (i : α) (ip : i ≠ p) (iq : i ≠ q) : M i p*xp+b i < xp := by
    have cap : 0 < (1-M i p)*xp := mul_pos (by linarith [entry i p]) xpp
    have bound := min_le_left ((1-M i p)*xp) ((1-M i q)*xq)
    dsimp [b]
    simp only [ip,iq,↓reduceIte]
    linarith
  have otherQ (i : α) (ip : i ≠ p) (iq : i ≠ q) : M i q*xq+b i < xq := by
    have cap : 0 < (1-M i q)*xq := mul_pos (by linarith [entry i q]) xqp
    have bound := min_le_right ((1-M i p)*xp) ((1-M i q)*xq)
    dsimp [b]
    simp only [ip,iq,↓reduceIte]
    linarith
  let x : α → ℝ := Pi.single p xp
  let y : α → ℝ := Pi.single q xq
  have scoreX (i : α) : (M *ᵥ x+b) i = M i p*xp+b i := by
    simp [x,mul_comm]
  have scoreY (i : α) : (M *ᵥ y+b) i = M i q*xq+b i := by
    simp [y,mul_comm]
  have atP : (M *ᵥ x+b) p = xp := by rw [scoreX,bpValue]; dsimp [A] at xpEquation; nlinarith
  have atQ : (M *ᵥ y+b) q = xq := by rw [scoreY,bqValue]; dsimp [B] at xqEquation; nlinarith
  have highestP (i : α) (ip : i ≠ p) : (M *ᵥ x+b) i < (M *ᵥ x+b) p := by
    rw [scoreX,atP]
    by_cases iq : i = q
    · subst i; rw [bqValue]; exact pairP
    · exact otherP i ip iq
  have highestQ (i : α) (iq : i ≠ q) : (M *ᵥ y+b) i < (M *ᵥ y+b) q := by
    rw [scoreY,atQ]
    by_cases ip : i = p
    · subst i; rw [bpValue]; exact pairQ
    · exact otherQ i ip iq
  refine ⟨b,positiveBias,x,y,?_,?_,?_⟩
  · intro same
    have value := congrFun same p
    simp [x,y,Ne.symm different] at value
    linarith
  · rw [universal_unique_max_selected G priority nodup full p up _ highestP]
    ext i
    by_cases ip : i = p
    · subst i; simpa [retain,x] using atP
    · simp [retain,x,ip]
  · rw [universal_unique_max_selected G priority nodup full q uq _ highestQ]
    ext i
    by_cases iq : i = q
    · subst i; simpa [retain,y] using atQ
    · simp [retain,y,iq]

#print axioms unequal_universal_vertices_two_fixed

theorem universal_pair_unique_forces_equal_rows
    (G : SimpleGraph α) [DecidableRel G.Adj]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1-M).PosDef)
    (p q : α) (up : ∀ j, j ≠ p → G.Adj p j) (uq : ∀ j, j ≠ q → G.Adj q j)
    (unique : ∀ b : α → ℝ, (∀ i, 0 < b i) →
      ∃! x, retain (sortedScan (graphOracle G) priority (M *ᵥ x+b)) (M *ᵥ x+b) = x) :
    M p = M q := by
  by_contra differentRows
  obtain ⟨b,hb,x,y,differentXY,hx,hy⟩ :=
    unequal_universal_vertices_two_fixed G priority nodup full M psd positive p q up uq differentRows
  obtain ⟨z,_,only⟩ := unique b hb
  exact differentXY ((only x hx).trans (only y hy).symm)

theorem complete_graph_spectral_unique_iff_rows
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1-M).PosDef) :
    (∀ i j, M i = M j) ↔
      ∀ b : α → ℝ, (∀ i, 0 < b i) →
        ∃! x, retain (sortedScan (graphOracle (⊤ : SimpleGraph α)) priority (M *ᵥ x+b))
          (M *ᵥ x+b) = x := by
  constructor
  · intro rows b _
    have fixed := edge_row_equal_spectral_unique_fixed (⊤ : SimpleGraph α) priority nodup M 1 b
      (fun i j _ => rows i j) (by simpa using positive)
    simpa only [one_smul] using fixed
  · intro unique i j
    exact universal_pair_unique_forces_equal_rows (⊤ : SimpleGraph α) priority nodup full
      M psd positive i j (fun _ hij => hij.symm) (fun _ hij => hij.symm) unique

theorem complete_graph_spectral_signed_unique_iff_rows
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1-M).PosDef) :
    (∀ i j, M i = M j) ↔
      ∀ b : α → ℝ,
        ∃! x, retain (sortedScan (graphOracle (⊤ : SimpleGraph α)) priority (M *ᵥ x+b))
          (M *ᵥ x+b) = x := by
  constructor
  · intro rows b
    have fixed := edge_row_equal_spectral_unique_fixed (⊤ : SimpleGraph α) priority nodup M 1 b
      (fun i j _ => rows i j) (by simpa using positive)
    simpa only [one_smul] using fixed
  · intro unique
    exact (complete_graph_spectral_unique_iff_rows priority nodup full M psd positive).mpr
      (fun b _ => unique b)

theorem complete_graph_spectral_unique_iff_constant [Nonempty α]
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1-M).PosDef) :
    (∃ k : ℝ, 0 ≤ k ∧ (Fintype.card α : ℝ) * k < 1 ∧ ∀ i j, M i j = k) ↔
      ∀ b : α → ℝ, (∀ i, 0 < b i) →
        ∃! x, retain (sortedScan (graphOracle (⊤ : SimpleGraph α)) priority (M *ᵥ x+b))
          (M *ᵥ x+b) = x := by
  constructor
  · rintro ⟨k,_,_,constant⟩
    apply (complete_graph_spectral_unique_iff_rows priority nodup full M psd positive).mp
    intro i j
    ext r
    simp only [constant]
  · intro unique
    have rows := (complete_graph_spectral_unique_iff_rows priority nodup full M psd positive).mpr unique
    obtain ⟨c0⟩ := ‹Nonempty α›
    have symmetry (i j : α) : M j i = M i j := by simpa using psd.isHermitian.apply i j
    have constant (i j : α) : M i j = M c0 c0 := by
      calc
        M i j = M c0 j := congrFun (rows i c0) j
        _ = M j c0 := symmetry j c0
        _ = M c0 c0 := congrFun (rows j c0) c0
    have diag : 0 ≤ M c0 c0 := psd.diag_nonneg
    refine ⟨M c0 c0,diag,?_,constant⟩
    have nonzero : (fun _ : α => (1 : ℝ)) ≠ 0 := by
      intro same
      have entry := congrFun same c0
      norm_num at entry
    have form := positive.dotProduct_mulVec_pos nonzero
    have eval : star (fun _ : α => (1 : ℝ)) ⬝ᵥ ((1-M) *ᵥ (fun _ : α => (1 : ℝ))) =
        (Fintype.card α : ℝ) - (Fintype.card α : ℝ)^2 * M c0 c0 := by
      rw [star_trivial,sub_mulVec,one_mulVec,dotProduct_sub]
      have oneNorm : (fun _ : α => (1 : ℝ)) ⬝ᵥ (fun _ : α => (1 : ℝ)) = (Fintype.card α : ℝ) := by
        simp [dotProduct]
      have mNorm : (fun _ : α => (1 : ℝ)) ⬝ᵥ (M *ᵥ (fun _ : α => (1 : ℝ))) =
          (Fintype.card α : ℝ)^2 * M c0 c0 := by
        simp [dotProduct,mulVec,constant]
        ring
      rw [oneNorm,mNorm]
    rw [eval] at form
    have cardPos : (0 : ℝ) < (Fintype.card α : ℝ) := by exact_mod_cast Fintype.card_pos
    nlinarith

#print axioms universal_pair_unique_forces_equal_rows
#print axioms complete_graph_spectral_unique_iff_rows
#print axioms complete_graph_spectral_signed_unique_iff_rows
#print axioms complete_graph_spectral_unique_iff_constant
end
end ZcvidUniversalPairMultiplicity
