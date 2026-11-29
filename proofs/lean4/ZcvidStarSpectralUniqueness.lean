import ZcvidUniversalPairMultiplicity

namespace ZcvidStarSpectralUniqueness
open List Matrix Filter Topology ZcvidRealFixedPoint ZcvidMatroidGreedy ZcvidGreedyScoreWall
open ZcvidGraphRecognition ZcvidSpectralUniqueness ZcvidPathSpectralUniqueness ZcvidUniversalPairMultiplicity
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

def starGraph (c : α) : SimpleGraph α where
  Adj u v := (u = c ∧ v ≠ c) ∨ (v = c ∧ u ≠ c)
  symm.symm _ _ h := by rcases h with ⟨rfl,hv⟩ | ⟨rfl,hu⟩ <;> tauto
  loopless.irrefl _ h := by rcases h with ⟨rfl,hn⟩ | ⟨rfl,hn⟩ <;> exact hn rfl

instance (c : α) : DecidableRel (starGraph c).Adj :=
  fun u v => inferInstanceAs (Decidable ((u = c ∧ v ≠ c) ∨ (v = c ∧ u ≠ c)))

omit [Fintype α] in
theorem star_leaf_set_indep (c : α) {S : Finset α} (hc : c ∉ S) :
    graphOracle (starGraph c) S := by
  intro u hu v hv _ hadj
  rcases hadj with ⟨rfl,_⟩ | ⟨rfl,_⟩
  · exact hc hu
  · exact hc hv

omit [Fintype α] in
theorem scan_star_after_leaf (c : α) (order : List α) (S : Finset α)
    (hc : c ∉ S) (hne : S.Nonempty) :
    scan (graphOracle (starGraph c)) order S = S ∪ order.toFinset.erase c := by
  induction order generalizing S with
  | nil => simp [scan]
  | cons j rest ih =>
    by_cases hj : j = c
    · subst j
      obtain ⟨s,hs⟩ := id hne
      have sc : s ≠ c := fun eqn => hc (eqn ▸ hs)
      have rejected : ¬ graphOracle (starGraph c) (insert c S) := by
        intro valid
        exact valid (Finset.mem_insert_self c S) (Finset.mem_insert_of_mem hs)
          sc.symm (Or.inl ⟨rfl,sc⟩)
      simp only [scan,rejected,↓reduceIte,List.toFinset_cons]
      rw [ih S hc hne]
      ext x
      by_cases hxc : x = c <;> simp [hxc,hc]
    · have hc' : c ∉ insert j S := by simp [hc,Ne.symm hj]
      have indep : graphOracle (starGraph c) (insert j S) := star_leaf_set_indep c hc'
      simp only [scan,indep,↓reduceIte,List.toFinset_cons]
      rw [ih (insert j S) hc' (Finset.insert_nonempty j S)]
      ext x
      by_cases hxc : x = c
      · simp [hxc,hc,Ne.symm hj]
      · simp [hxc]; tauto

theorem star_sorted_scan_cases (c : α) (priority : List α) (_nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ) (y : α → ℝ) :
    sortedScan (graphOracle (starGraph c)) priority y = {c} ∨
      sortedScan (graphOracle (starGraph c)) priority y = Finset.univ.erase c := by
  have perm : (scoreOrder priority y).Perm priority := List.mergeSort_perm _ _
  have toFin : (scoreOrder priority y).toFinset = Finset.univ := by
    ext x
    rw [List.mem_toFinset,perm.mem_iff,← List.mem_toFinset,full]
  cases hord : scoreOrder priority y with
  | nil =>
    have hmem : c ∈ (scoreOrder priority y).toFinset := by rw [toFin]; simp
    rw [hord] at hmem
    simp at hmem
  | cons a rest =>
    by_cases hac : a = c
    · subst a
      left
      have singleton : graphOracle (starGraph c) ({c} : Finset α) := by
        simp [graphOracle,SimpleGraph.IsIndepSet]
      have hsc : sortedScan (graphOracle (starGraph c)) priority y =
          scan (graphOracle (starGraph c)) rest {c} := by
        simp [sortedScan,hord,scan,singleton]
      rw [hsc]
      exact scan_after_universal (starGraph c) c (fun j hj => Or.inl ⟨rfl,hj⟩) rest
    · right
      have singleton : graphOracle (starGraph c) ({a} : Finset α) := by
        simp [graphOracle,SimpleGraph.IsIndepSet]
      have hsc : sortedScan (graphOracle (starGraph c)) priority y =
          scan (graphOracle (starGraph c)) rest {a} := by
        simp [sortedScan,hord,scan,singleton]
      rw [hsc,scan_star_after_leaf c rest {a} (by simp [Ne.symm hac]) (Finset.singleton_nonempty a)]
      ext x
      have hx : x ∈ (scoreOrder priority y).toFinset := by rw [toFin]; simp
      rw [hord,List.toFinset_cons,Finset.mem_insert] at hx
      simp only [Finset.mem_union,Finset.mem_singleton,Finset.mem_erase,Finset.mem_univ,
        and_true]
      by_cases hxc : x = c
      · subst x; simp [Ne.symm hac]
      · rcases hx with rfl | hrest
        · simp [hxc]
        · simp [hxc,hrest]

theorem star_sorted_scan_center (c : α) (priority : List α) (nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ) (y : α → ℝ)
    (highest : ∀ j, j ≠ c → y j < y c) :
    sortedScan (graphOracle (starGraph c)) priority y = {c} :=
  universal_unique_max_selected (starGraph c) priority nodup full c
    (fun j hj => Or.inl ⟨rfl,hj⟩) y highest

theorem star_sorted_scan_leaves (c : α) (priority : List α) (_nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ) (y : α → ℝ)
    (beat : ∃ j, j ≠ c ∧ y c < y j) :
    sortedScan (graphOracle (starGraph c)) priority y = Finset.univ.erase c := by
  rcases beat with ⟨_j,hjc,_⟩
  have perm : (scoreOrder priority y).Perm priority := List.mergeSort_perm _ _
  have sorted : (scoreOrder priority y).Pairwise (fun u v => y v ≤ y u) := by
    have pair := List.pairwise_mergeSort (le := fun a b => decide (y b ≤ y a))
      (by intro a b d hab hbd; simp only [decide_eq_true_eq] at *; exact le_trans hbd hab)
      (by intro a b; simp only [Bool.or_eq_true,decide_eq_true_eq]; exact le_total _ _) priority
    simpa only [scoreOrder,decide_eq_true_eq] using pair
  have hmem : _j ∈ scoreOrder priority y := by
    rw [perm.mem_iff,← List.mem_toFinset,full]
    simp
  cases hord : scoreOrder priority y with
  | nil => rw [hord] at hmem; simp at hmem
  | cons a rest =>
    rw [hord] at hmem sorted
    have ha : a ≠ c := by
      intro hac
      subst a
      rcases List.mem_cons.mp hmem with rfl | hjrest
      · exact hjc rfl
      · have hle := (List.pairwise_cons.mp sorted).1 _j hjrest
        linarith
    have toFin : (a :: rest).toFinset = Finset.univ := by
      rw [← hord]
      ext x
      rw [List.mem_toFinset,perm.mem_iff,← List.mem_toFinset,full]
    have singleton : graphOracle (starGraph c) ({a} : Finset α) := by
      simp [graphOracle,SimpleGraph.IsIndepSet]
    have hsc : sortedScan (graphOracle (starGraph c)) priority y =
        scan (graphOracle (starGraph c)) rest {a} := by
      simp [sortedScan,hord,scan,singleton]
    rw [hsc,scan_star_after_leaf c rest {a} (by simp [Ne.symm ha]) (Finset.singleton_nonempty a)]
    ext x
    have hx := Finset.mem_univ x
    rw [← toFin,List.toFinset_cons,Finset.mem_insert] at hx
    simp only [Finset.mem_union,Finset.mem_singleton,Finset.mem_erase,Finset.mem_univ,and_true]
    by_cases hxc : x = c
    · subst x; simp [Ne.symm ha]
    · rcases hx with rfl | hrest
      · simp [hxc]
      · simp [hxc,hrest]

section StarLeaves
variable (c : α)

private def leafSubmatrix (M : Matrix α α ℝ) :
    Matrix {j : α // j ≠ c} {j : α // j ≠ c} ℝ :=
  M.submatrix Subtype.val Subtype.val

omit [Fintype α] in
private lemma submatrix_posDef {M : Matrix α α ℝ} (positive : (1 - M).PosDef) :
    (1 - leafSubmatrix c M).PosDef := by
  have sub : ((1 - M).submatrix (Subtype.val : {j : α // j ≠ c} → α) Subtype.val).PosDef :=
    positive.submatrix Subtype.val_injective
  have eqm : (1 - M).submatrix (Subtype.val : {j : α // j ≠ c} → α) Subtype.val =
      1 - leafSubmatrix c M := by
    ext i j
    simp [leafSubmatrix,Matrix.submatrix,Matrix.one_apply,Subtype.val_inj]
  simpa only [eqm] using sub

private lemma leaf_inv_props {M : Matrix α α ℝ} (positive : (1 - M).PosDef) :
    let B := 1 - leafSubmatrix c M
    IsUnit B.det ∧ B * B⁻¹ = 1 ∧ B⁻¹ * B = 1 ∧ B⁻¹ᵀ = B⁻¹ := by
  intro B
  have posB : B.PosDef := submatrix_posDef c positive
  have hunit : IsUnit B.det := isUnit_iff_ne_zero.mpr (ne_of_gt posB.det_pos)
  have hsym : Bᵀ = B := by
    ext i j
    exact (posB.isHermitian.apply j i).symm
  have hinvT : B⁻¹ᵀ = B⁻¹ := by
    rw [Matrix.transpose_nonsing_inv,hsym]
  exact ⟨hunit,Matrix.mul_nonsing_inv B hunit,Matrix.nonsing_inv_mul B hunit,hinvT⟩

private def starCenterU (M : Matrix α α ℝ) (j : {j : α // j ≠ c}) : ℝ :=
  (1 - M c c) / (1 - M j.1 c)

private def starLeafVec (M : Matrix α α ℝ) (j : {j : α // j ≠ c}) : {j : α // j ≠ c} → ℝ :=
  (1 - leafSubmatrix c M)⁻¹ *ᵥ (Pi.single j 1 - fun r : {j : α // j ≠ c} => M r.1 c)

private lemma star_bias_center_iff (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (positive : (1 - M).PosDef) (priority : List α) (nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ)
    (bL : {j : α // j ≠ c} → ℝ) (m : ℝ) (hm : 0 < m) :
    let b : α → ℝ := fun i => if h : i = c then m else bL ⟨i,h⟩
    let xC : α → ℝ := Pi.single c (m / (1 - M c c))
    ((∀ j : {j : α // j ≠ c}, starCenterU c M j * bL j < m) →
      retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ xC + b)) (M *ᵥ xC + b) = xC) ∧
    ((∃ j : {j : α // j ≠ c}, m < starCenterU c M j * bL j) →
      retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ xC + b)) (M *ᵥ xC + b) ≠ xC) := by
  intro b xC
  have entry := spectral_entry_bounds M psd positive
  have hc : 0 < 1 - M c c := by linarith [entry c c]
  have hc0 : 1 - M c c ≠ 0 := ne_of_gt hc
  have hscoreC : (M *ᵥ xC + b) c = m / (1 - M c c) := by
    have hmulC : (M *ᵥ xC) c = M c c * (m / (1 - M c c)) := by
      rw [mulVec,dotProduct,Finset.sum_eq_single c]
      · simp [xC]
      · intro r _ hrc; simp [xC,hrc]
      · simp
    have hbc : b c = m := dif_pos rfl
    have harith : M c c * (m / (1 - M c c)) + m = m / (1 - M c c) := by
      field_simp; ring
    change (M *ᵥ xC) c + b c = m / (1 - M c c)
    rw [hmulC,hbc,harith]
  have hscoreJ (j : α) (hj : j ≠ c) :
      (M *ᵥ xC + b) j = M j c * (m / (1 - M c c)) + bL ⟨j,hj⟩ := by
    have hmulJ : (M *ᵥ xC) j = M j c * (m / (1 - M c c)) := by
      rw [mulVec,dotProduct,Finset.sum_eq_single c]
      · simp [xC]
      · intro r _ hrc; simp [xC,hrc]
      · simp
    have hbj : b j = bL ⟨j,hj⟩ := dif_neg hj
    change (M *ᵥ xC) j + b j = _
    rw [hmulJ,hbj]
  have hcmp (j : {j : α // j ≠ c}) :
      (M *ᵥ xC + b) j.1 - (M *ᵥ xC + b) c =
        ((1 - M j.1 c) / (1 - M c c)) * (starCenterU c M j * bL j - m) := by
    have hjc : 0 < 1 - M j.1 c := by linarith [entry j.1 c]
    rw [hscoreJ j.1 j.2,hscoreC]
    dsimp [starCenterU]
    field_simp
    ring
  constructor
  · intro hlt
    have highest : ∀ j, j ≠ c → (M *ᵥ xC + b) j < (M *ᵥ xC + b) c := by
      intro j hj
      have hjc : 0 < 1 - M j c := by linarith [entry j c]
      have gap := hlt ⟨j,hj⟩
      have diff := hcmp ⟨j,hj⟩
      have posFac : 0 < (1 - M j c) / (1 - M c c) := div_pos hjc hc
      nlinarith
    rw [star_sorted_scan_center c priority nodup full _ highest]
    ext i
    by_cases hi : i = c
    · subst i
      simp only [retain,Finset.mem_singleton,↓reduceIte]
      dsimp [xC]
      rw [Pi.single_eq_same]
      exact hscoreC
    · simp [retain,xC,hi]
  · rintro ⟨j,hgt⟩ hfixed
    have hjc : 0 < 1 - M j.1 c := by linarith [entry j.1 c]
    have beat : ∃ u, u ≠ c ∧ (M *ᵥ xC + b) c < (M *ᵥ xC + b) u := by
      refine ⟨j.1,j.2,?_⟩
      have diff := hcmp j
      have posFac : 0 < (1 - M j.1 c) / (1 - M c c) := div_pos hjc hc
      nlinarith
    rw [star_sorted_scan_leaves c priority nodup full _ beat] at hfixed
    have atC := congrFun hfixed c
    simp only [retain,Finset.mem_erase,ne_eq,not_true_eq_false,false_and,↓reduceIte,
      xC,Pi.single_apply] at atC
    have xCpos : 0 < m / (1 - M c c) := div_pos hm hc
    linarith

private lemma leaf_diff_formula (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (positive : (1 - M).PosDef) (bL : {j : α // j ≠ c} → ℝ) (m : ℝ)
    (j : {j : α // j ≠ c}) :
    let b : α → ℝ := fun i => if h : i = c then m else bL ⟨i,h⟩
    let B := 1 - leafSubmatrix c M
    let xL : α → ℝ := fun i => if h : i = c then 0 else (B⁻¹ *ᵥ bL) ⟨i,h⟩
    (M *ᵥ xL + b) j.1 - (M *ᵥ xL + b) c = (starLeafVec c M j ⬝ᵥ bL) - m := by
  intro b B xL
  obtain ⟨_,hBBinv,_,hinvT⟩ := leaf_inv_props c positive
  have hsym (u v : α) : M v u = M u v := by simpa using psd.isHermitian.apply u v
  have sumSplit (f : α → ℝ) :
      (∑ i : α, f i) = f c + ∑ r : {j : α // j ≠ c}, f r.1 := by
    have hc := Finset.add_sum_erase Finset.univ f (Finset.mem_univ c)
    rw [← hc]
    congr 1
    refine (Finset.sum_bij (fun r _ => r.1) ?_ ?_ ?_ ?_).symm
    · intro r _; exact Finset.mem_erase.mpr ⟨r.2,Finset.mem_univ _⟩
    · intro _ _ _ _ h; exact Subtype.ext h
    · intro x hx; exact ⟨⟨x,(Finset.mem_erase.mp hx).1⟩,Finset.mem_univ _,rfl⟩
    · intro _ _; rfl
  have atLeaf : (M *ᵥ xL + b) j.1 = (B⁻¹ *ᵥ bL) j := by
    have hxC : xL c = 0 := by dsimp [xL]; exact dif_pos rfl
    have hmul : (M *ᵥ xL) j.1 = (leafSubmatrix c M *ᵥ (B⁻¹ *ᵥ bL)) j := by
      rw [mulVec,dotProduct,sumSplit,hxC,mul_zero,zero_add]
      refine Finset.sum_congr rfl fun r _ => ?_
      have hxr : xL r.1 = (B⁻¹ *ᵥ bL) r := by dsimp [xL]; exact dif_neg r.2
      rw [hxr]; rfl
    have hid : (B *ᵥ (B⁻¹ *ᵥ bL)) j = bL j := by
      rw [Matrix.mulVec_mulVec,hBBinv,Matrix.one_mulVec]
    have hBdef : (B *ᵥ (B⁻¹ *ᵥ bL)) j = (B⁻¹ *ᵥ bL) j - (leafSubmatrix c M *ᵥ (B⁻¹ *ᵥ bL)) j := by
      dsimp [B]; rw [sub_mulVec,one_mulVec]; rfl
    have hbj : b j.1 = bL j := by dsimp [b]; exact dif_neg j.2
    change (M *ᵥ xL) j.1 + b j.1 = (B⁻¹ *ᵥ bL) j
    rw [hbj]
    linarith
  have atCenter : (M *ᵥ xL + b) c = (∑ r : {j : α // j ≠ c}, M r.1 c * (B⁻¹ *ᵥ bL) r) + m := by
    have hxC : xL c = 0 := by dsimp [xL]; exact dif_pos rfl
    have hbc : b c = m := by dsimp [b]; exact dif_pos rfl
    change (M *ᵥ xL) c + b c = _
    rw [hbc]
    congr 1
    rw [mulVec,dotProduct,sumSplit,hxC,mul_zero,zero_add]
    refine Finset.sum_congr rfl fun r _ => ?_
    have hxr : xL r.1 = (B⁻¹ *ᵥ bL) r := by dsimp [xL]; exact dif_neg r.2
    rw [hxr,hsym r.1 c]
  have hdot : (B⁻¹ *ᵥ bL) j - (∑ r : {j : α // j ≠ c}, M r.1 c * (B⁻¹ *ᵥ bL) r) =
      starLeafVec c M j ⬝ᵥ bL := by
    have h1 : (B⁻¹ *ᵥ bL) j = Pi.single j (1 : ℝ) ⬝ᵥ (B⁻¹ *ᵥ bL) := by simp
    have h2 : (∑ r : {j : α // j ≠ c}, M r.1 c * (B⁻¹ *ᵥ bL) r) =
        (fun r : {j : α // j ≠ c} => M r.1 c) ⬝ᵥ (B⁻¹ *ᵥ bL) := rfl
    rw [h1,h2,← sub_dotProduct,Matrix.dotProduct_mulVec,← Matrix.mulVec_transpose,hinvT]
    rfl
  rw [atLeaf,atCenter]
  linarith

private lemma star_bias_leaves_iff (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (positive : (1 - M).PosDef) (priority : List α) (nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ)
    (bL : {j : α // j ≠ c} → ℝ) (hbL : ∀ j, 0 < bL j) (m : ℝ)
    (hne : Nonempty {j : α // j ≠ c}) :
    let b : α → ℝ := fun i => if h : i = c then m else bL ⟨i,h⟩
    let B := 1 - leafSubmatrix c M
    let xL : α → ℝ := fun i => if h : i = c then 0 else (B⁻¹ *ᵥ bL) ⟨i,h⟩
    ((∃ j : {j : α // j ≠ c}, m < starLeafVec c M j ⬝ᵥ bL) →
      retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ xL + b)) (M *ᵥ xL + b) = xL) ∧
    ((∀ j : {j : α // j ≠ c}, starLeafVec c M j ⬝ᵥ bL < m) →
      retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ xL + b)) (M *ᵥ xL + b) ≠ xL) := by
  intro b B xL
  obtain ⟨_,hBBinv,_,_⟩ := leaf_inv_props c positive
  have sumSplit (f : α → ℝ) :
      (∑ i : α, f i) = f c + ∑ r : {j : α // j ≠ c}, f r.1 := by
    have hc := Finset.add_sum_erase Finset.univ f (Finset.mem_univ c)
    rw [← hc]
    congr 1
    refine (Finset.sum_bij (fun r _ => r.1) ?_ ?_ ?_ ?_).symm
    · intro r _; exact Finset.mem_erase.mpr ⟨r.2,Finset.mem_univ _⟩
    · intro _ _ _ _ h; exact Subtype.ext h
    · intro x hx; exact ⟨⟨x,(Finset.mem_erase.mp hx).1⟩,Finset.mem_univ _,rfl⟩
    · intro _ _; rfl
  have atLeaf (j : {j : α // j ≠ c}) : (M *ᵥ xL + b) j.1 = (B⁻¹ *ᵥ bL) j := by
    have hxC : xL c = 0 := by dsimp [xL]; exact dif_pos rfl
    have hmul : (M *ᵥ xL) j.1 = (leafSubmatrix c M *ᵥ (B⁻¹ *ᵥ bL)) j := by
      rw [mulVec,dotProduct,sumSplit,hxC,mul_zero,zero_add]
      refine Finset.sum_congr rfl fun r _ => ?_
      have hxr : xL r.1 = (B⁻¹ *ᵥ bL) r := by dsimp [xL]; exact dif_neg r.2
      rw [hxr]; rfl
    have hid : (B *ᵥ (B⁻¹ *ᵥ bL)) j = bL j := by
      rw [Matrix.mulVec_mulVec,hBBinv,Matrix.one_mulVec]
    have hBdef : (B *ᵥ (B⁻¹ *ᵥ bL)) j = (B⁻¹ *ᵥ bL) j - (leafSubmatrix c M *ᵥ (B⁻¹ *ᵥ bL)) j := by
      dsimp [B]; rw [sub_mulVec,one_mulVec]; rfl
    have hbj : b j.1 = bL j := by dsimp [b]; exact dif_neg j.2
    change (M *ᵥ xL) j.1 + b j.1 = (B⁻¹ *ᵥ bL) j
    rw [hbj]
    linarith
  constructor
  · rintro ⟨j,hgt⟩
    have beat : ∃ u, u ≠ c ∧ (M *ᵥ xL + b) c < (M *ᵥ xL + b) u := by
      refine ⟨j.1,j.2,?_⟩
      have hdiff := leaf_diff_formula c M psd positive bL m j
      linarith
    rw [star_sorted_scan_leaves c priority nodup full _ beat]
    ext i
    by_cases hi : i = c
    · subst i; simp [retain,xL]
    · have hxi : xL i = (B⁻¹ *ᵥ bL) ⟨i,hi⟩ := by dsimp [xL]; exact dif_neg hi
      simp only [retain,Finset.mem_erase,ne_eq,hi,not_false_eq_true,Finset.mem_univ,and_self,
        ↓reduceIte]
      rw [hxi]
      exact atLeaf ⟨i,hi⟩
  · intro hlt hfixed
    have highest : ∀ j, j ≠ c → (M *ᵥ xL + b) j < (M *ᵥ xL + b) c := by
      intro j hj
      have hdiff := leaf_diff_formula c M psd positive bL m ⟨j,hj⟩
      have hltj := hlt ⟨j,hj⟩
      linarith
    rw [star_sorted_scan_center c priority nodup full _ highest] at hfixed
    have hzero : B⁻¹ *ᵥ bL = 0 := by
      ext r
      have atR := congrFun hfixed r.1
      have hxr : xL r.1 = (B⁻¹ *ᵥ bL) r := by dsimp [xL]; exact dif_neg r.2
      simp only [retain,Finset.mem_singleton,r.2,↓reduceIte] at atR
      rw [hxr] at atR
      exact atR.symm
    obtain ⟨r0⟩ := hne
    have hinv : bL r0 = (B *ᵥ (B⁻¹ *ᵥ bL)) r0 := by
      rw [Matrix.mulVec_mulVec,hBBinv,Matrix.one_mulVec]
    rw [hzero,Matrix.mulVec_zero,Pi.zero_apply] at hinv
    have hpos := hbL r0
    linarith

private lemma star_fixed_implies_branch (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (positive : (1 - M).PosDef) (priority : List α) (nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ)
    (bL : {j : α // j ≠ c} → ℝ) (m : ℝ) (x : α → ℝ)
    (hfixed : retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ x +
      (fun i => if h : i = c then m else bL ⟨i,h⟩))) (M *ᵥ x +
      (fun i => if h : i = c then m else bL ⟨i,h⟩)) = x) :
    (∀ j : {j : α // j ≠ c}, starCenterU c M j * bL j ≤ m) ∨
      (∃ j : {j : α // j ≠ c}, m ≤ starLeafVec c M j ⬝ᵥ bL) := by
  let b : α → ℝ := fun i => if h : i = c then m else bL ⟨i,h⟩
  have entry := spectral_entry_bounds M psd positive
  have hc : 0 < 1 - M c c := by linarith [entry c c]
  have perm : (scoreOrder priority (M *ᵥ x + b)).Perm priority := List.mergeSort_perm _ _
  have sorted : (scoreOrder priority (M *ᵥ x + b)).Pairwise
      (fun u v => (M *ᵥ x + b) v ≤ (M *ᵥ x + b) u) := by
    have pair := List.pairwise_mergeSort
      (le := fun a b' => decide ((M *ᵥ x + b) b' ≤ (M *ᵥ x + b) a))
      (by intro a b' d hab hbd; simp only [decide_eq_true_eq] at *; exact le_trans hbd hab)
      (by intro a b'; simp only [Bool.or_eq_true,decide_eq_true_eq]; exact le_total _ _) priority
    simpa only [scoreOrder,decide_eq_true_eq] using pair
  rcases star_sorted_scan_cases c priority nodup full (M *ᵥ x + b) with hC | hL
  · left
    rw [hC] at hfixed
    have hxEq : x = Pi.single c (m / (1 - M c c)) := by
      have hx_other (i : α) (hi : i ≠ c) : x i = 0 := by
        have hi0 := congrFun hfixed i
        simp [retain,hi] at hi0
        exact hi0.symm
      have hxC : x c = (M *ᵥ x + b) c := by
        have hc0 := congrFun hfixed c
        simp only [retain,Finset.mem_singleton,↓reduceIte] at hc0
        exact hc0.symm
      have hmulC : (M *ᵥ x) c = M c c * x c := by
        simp only [mulVec,dotProduct]
        rw [Finset.sum_eq_single c]
        · intro r _ hrc; simp [hx_other r hrc]
        · simp
      have hbc : b c = m := by dsimp [b]; exact dif_pos rfl
      have hxm : (1 - M c c) * x c = m := by
        change x c = (M *ᵥ x) c + b c at hxC
        rw [hbc] at hxC
        linarith
      have hcval : x c = m / (1 - M c c) := (eq_div_iff (ne_of_gt hc)).mpr (by linarith)
      ext i
      by_cases hi : i = c
      · subst i; simp [hcval]
      · simp [hx_other i hi,hi]
    have hcAt : ∀ j : {j : α // j ≠ c}, (M *ᵥ x + b) j.1 ≤ (M *ᵥ x + b) c := by
      intro j
      cases hord : scoreOrder priority (M *ᵥ x + b) with
      | nil =>
        have hmem : c ∈ (scoreOrder priority (M *ᵥ x + b)).toFinset := by
          rw [List.mem_toFinset,perm.mem_iff,← List.mem_toFinset,full]; simp
        rw [hord] at hmem; simp at hmem
      | cons a rest =>
        have ha : a = c := by
          by_contra hac
          have hsc : sortedScan (graphOracle (starGraph c)) priority (M *ᵥ x + b) =
              scan (graphOracle (starGraph c)) rest {a} := by
            have singleton : graphOracle (starGraph c) ({a} : Finset α) := by
              simp [graphOracle,SimpleGraph.IsIndepSet]
            simp [sortedScan,hord,scan,singleton]
          rw [hsc,scan_star_after_leaf c rest {a} (by simp [Ne.symm hac])
            (Finset.singleton_nonempty a)] at hC
          have hcMem : c ∈ ({c} : Finset α) := Finset.mem_singleton_self c
          rw [← hC] at hcMem
          simp [Ne.symm hac] at hcMem
        subst a
        have hjmem : j.1 ∈ rest := by
          have hj0 : j.1 ∈ scoreOrder priority (M *ᵥ x + b) := by
            rw [perm.mem_iff,← List.mem_toFinset,full]; simp
          rw [hord] at hj0
          rcases List.mem_cons.mp hj0 with hjc | hjrest
          · exact (j.2 hjc).elim
          · exact hjrest
        rw [hord] at sorted
        exact (List.pairwise_cons.mp sorted).1 j.1 hjmem
    intro j
    have hjc : 0 < 1 - M j.1 c := by linarith [entry j.1 c]
    have hc0 : 1 - M c c ≠ 0 := ne_of_gt hc
    have hscoreC : (M *ᵥ x + b) c = m / (1 - M c c) := by
      rw [hxEq]
      have hmulC : (M *ᵥ Pi.single c (m / (1 - M c c))) c = M c c * (m / (1 - M c c)) := by
        rw [mulVec,dotProduct,Finset.sum_eq_single c]
        · simp
        · intro r _ hrc; simp [hrc]
        · simp
      have hbc : b c = m := dif_pos rfl
      have harith : M c c * (m / (1 - M c c)) + m = m / (1 - M c c) := by
        field_simp; ring
      change (M *ᵥ Pi.single c (m / (1 - M c c))) c + b c = m / (1 - M c c)
      rw [hmulC,hbc,harith]
    have hscoreJ : (M *ᵥ x + b) j.1 = M j.1 c * (m / (1 - M c c)) + bL j := by
      rw [hxEq]
      have hmulJ : (M *ᵥ Pi.single c (m / (1 - M c c))) j.1 = M j.1 c * (m / (1 - M c c)) := by
        rw [mulVec,dotProduct,Finset.sum_eq_single c]
        · simp
        · intro r _ hrc; simp [hrc]
        · simp
      have hbj : b j.1 = bL j := dif_neg j.2
      change (M *ᵥ Pi.single c (m / (1 - M c c))) j.1 + b j.1 = _
      rw [hmulJ,hbj]
    have hle := hcAt j
    rw [hscoreC,hscoreJ] at hle
    have hlin : ((1 - M j.1 c) / (1 - M c c)) * (starCenterU c M j * bL j - m) ≤ 0 := by
      dsimp [starCenterU]
      have heq : (1 - M j.1 c) / (1 - M c c) * ((1 - M c c) / (1 - M j.1 c) * bL j - m) =
          M j.1 c * (m / (1 - M c c)) + bL j - m / (1 - M c c) := by
        have hjc0 : 1 - M j.1 c ≠ 0 := ne_of_gt hjc
        field_simp
        ring
      rw [heq]
      linarith
    have posFac : 0 < (1 - M j.1 c) / (1 - M c c) := div_pos hjc hc
    nlinarith
  · right
    rw [hL] at hfixed
    let B := 1 - leafSubmatrix c M
    obtain ⟨_,hBBinv,_,_⟩ := leaf_inv_props c positive
    have hxC : x c = 0 := by
      have hc0 := congrFun hfixed c
      simp [retain] at hc0
      exact hc0.symm
    have hsumSplit (f : α → ℝ) :
        (∑ i : α, f i) = f c + ∑ r : {j : α // j ≠ c}, f r.1 := by
      have hc' := Finset.add_sum_erase Finset.univ f (Finset.mem_univ c)
      rw [← hc']
      congr 1
      refine (Finset.sum_bij (fun r _ => r.1) ?_ ?_ ?_ ?_).symm
      · intro r _; exact Finset.mem_erase.mpr ⟨r.2,Finset.mem_univ _⟩
      · intro _ _ _ _ h; exact Subtype.ext h
      · intro u hu; exact ⟨⟨u,(Finset.mem_erase.mp hu).1⟩,Finset.mem_univ _,rfl⟩
      · intro _ _; rfl
    let xsub : {j : α // j ≠ c} → ℝ := fun r => x r.1
    have hB : B *ᵥ xsub = bL := by
      ext r
      have hr0 := congrFun hfixed r.1
      have hbr : b r.1 = bL r := by dsimp [b]; exact dif_neg r.2
      simp only [retain,Finset.mem_erase,ne_eq,r.2,not_false_eq_true,Finset.mem_univ,and_self,
        ↓reduceIte] at hr0
      change (M *ᵥ x) r.1 + b r.1 = x r.1 at hr0
      rw [hbr] at hr0
      have hmul : (M *ᵥ x) r.1 = (leafSubmatrix c M *ᵥ xsub) r := by
        rw [mulVec,dotProduct,hsumSplit,hxC,mul_zero,zero_add]
        rfl
      have hBdef : (B *ᵥ xsub) r = xsub r - (leafSubmatrix c M *ᵥ xsub) r := by
        dsimp [B]; rw [sub_mulVec,one_mulVec]; rfl
      rw [hBdef,← hmul]
      dsimp [xsub]
      linarith
    have hxsub : xsub = B⁻¹ *ᵥ bL := by
      have h1 := congrArg (fun v => B⁻¹ *ᵥ v) hB
      rw [Matrix.mulVec_mulVec,(leaf_inv_props c positive).2.2.1,Matrix.one_mulVec] at h1
      exact h1
    have hxEq : x = fun i => if h : i = c then 0 else (B⁻¹ *ᵥ bL) ⟨i,h⟩ := by
      ext i
      by_cases hi : i = c
      · subst i; simp [hxC]
      · simp only [dif_neg hi]
        exact congrFun hxsub ⟨i,hi⟩
    cases hord : scoreOrder priority (M *ᵥ x + b) with
    | nil =>
      have hmem : c ∈ (scoreOrder priority (M *ᵥ x + b)).toFinset := by
        rw [List.mem_toFinset,perm.mem_iff,← List.mem_toFinset,full]; simp
      rw [hord] at hmem; simp at hmem
    | cons a rest =>
      have ha : a ≠ c := by
        intro hac
        subst a
        have hsc : sortedScan (graphOracle (starGraph c)) priority (M *ᵥ x + b) = {c} := by
          have singleton : graphOracle (starGraph c) ({c} : Finset α) := by
            simp [graphOracle,SimpleGraph.IsIndepSet]
          simp [sortedScan,hord,scan,singleton]
          exact scan_after_universal (starGraph c) c (fun j hj => Or.inl ⟨rfl,hj⟩) rest
        rw [hsc] at hL
        have ha' : c ∈ ({c} : Finset α) := Finset.mem_singleton_self c
        rw [hL] at ha'
        simp at ha'
      have hcmem : c ∈ rest := by
        have hc0 : c ∈ scoreOrder priority (M *ᵥ x + b) := by
          rw [perm.mem_iff,← List.mem_toFinset,full]; simp
        rw [hord] at hc0
        rcases List.mem_cons.mp hc0 with hca | hcrest
        · exact (ha hca.symm).elim
        · exact hcrest
      rw [hord] at sorted
      have hle := (List.pairwise_cons.mp sorted).1 c hcmem
      refine ⟨⟨a,ha⟩,?_⟩
      have hdiff := leaf_diff_formula c M psd positive bL m ⟨a,ha⟩
      rw [hxEq] at hle
      linarith

private lemma star_unique_implies_sup_eq (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (positive : (1 - M).PosDef) (priority : List α) (nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ)
    (unique : ∀ b : α → ℝ, (∀ i, 0 < b i) →
      ∃! x, retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ x + b))
        (M *ᵥ x + b) = x)
    (hne : Nonempty {j : α // j ≠ c}) (bL : {j : α // j ≠ c} → ℝ)
    (hbL : ∀ j, 0 < bL j) :
    Finset.univ.sup' Finset.univ_nonempty (fun j => starLeafVec c M j ⬝ᵥ bL) =
      Finset.univ.sup' Finset.univ_nonempty (fun j => starCenterU c M j * bL j) := by
  let S_L := Finset.univ.sup' Finset.univ_nonempty (fun j => starLeafVec c M j ⬝ᵥ bL)
  let S_C := Finset.univ.sup' Finset.univ_nonempty (fun j => starCenterU c M j * bL j)
  have entry := spectral_entry_bounds M psd positive
  have hc : 0 < 1 - M c c := by linarith [entry c c]
  have j0 : {j : α // j ≠ c} := hne.some
  have hj0 : 0 < starCenterU c M j0 := div_pos hc (by linarith [entry j0.1 c])
  have hSCpos : 0 < S_C :=
    lt_of_lt_of_le (mul_pos hj0 (hbL j0)) (Finset.le_sup' (fun j => starCenterU c M j * bL j) (Finset.mem_univ j0))
  have noBoth (m : ℝ) (hm : 0 < m)
      (hC : ∀ j, starCenterU c M j * bL j < m)
      (hL : ∃ j, m < starLeafVec c M j ⬝ᵥ bL) : False := by
    let b : α → ℝ := fun i => if h : i = c then m else bL ⟨i,h⟩
    have hb : ∀ i, 0 < b i := fun i => by by_cases hi : i = c <;> simp [b,hi,hm,hbL]
    obtain ⟨z,_,only⟩ := unique b hb
    have fxC := (star_bias_center_iff c M psd positive priority nodup full bL m hm).1 hC
    have fxL := (star_bias_leaves_iff c M psd positive priority nodup full bL hbL m hne).1 hL
    have same := congrFun ((only _ fxC).trans (only _ fxL).symm) c
    rw [Pi.single_eq_same] at same
    split_ifs at same with hcc
    · have posXC : 0 < m / (1 - M c c) := div_pos hm hc
      linarith
    · exact absurd rfl hcc
  by_contra hne_sup
  rcases lt_or_gt_of_ne hne_sup with hlt | hgt
  · let m := (max S_L 0 + S_C) / 2
    have hm : 0 < m := by dsimp [m]; linarith [le_max_right S_L 0]
    have hmL : S_L < m := by
      dsimp [m]; linarith [le_max_left S_L 0,max_lt_iff.mpr ⟨hlt,hSCpos⟩]
    have hmC : m < S_C := by
      dsimp [m]; linarith [max_lt_iff.mpr ⟨hlt,hSCpos⟩]
    let b : α → ℝ := fun i => if h : i = c then m else bL ⟨i,h⟩
    have hb : ∀ i, 0 < b i := fun i => by by_cases hi : i = c <;> simp [b,hi,hm,hbL]
    obtain ⟨x,hx,_⟩ := unique b hb
    rcases star_fixed_implies_branch c M psd positive priority nodup full bL m x hx with h1 | ⟨j,h2⟩
    · have hle : S_C ≤ m := Finset.sup'_le _ _ fun j _ => h1 j
      linarith
    · have hle : starLeafVec c M j ⬝ᵥ bL ≤ S_L :=
        Finset.le_sup' (fun j => starLeafVec c M j ⬝ᵥ bL) (Finset.mem_univ j)
      linarith
  · let m := (S_C + S_L) / 2
    have hm : 0 < m := by dsimp [m]; linarith
    have hmC : S_C < m := by dsimp [m]; linarith
    have hmL : m < S_L := by dsimp [m]; linarith
    obtain ⟨j,_,hj⟩ := Finset.exists_mem_eq_sup' ⟨j0,Finset.mem_univ j0⟩
      (fun j => starLeafVec c M j ⬝ᵥ bL)
    apply noBoth m hm
    · intro r
      exact lt_of_le_of_lt
        (Finset.le_sup' (fun j => starCenterU c M j * bL j) (Finset.mem_univ r)) hmC
    · refine ⟨j,?_⟩
      dsimp [S_L] at hmL
      linarith

private lemma exists_point_avoiding_nonzero_linear {L : Type*} [Fintype L] [DecidableEq L]
    (Ω : Set (L → ℝ)) (hopen : IsOpen Ω) (b0 : L → ℝ) (hb0 : b0 ∈ Ω)
    (J : Finset L) (v : L → L → ℝ) (hnz : ∀ j ∈ J, v j ≠ 0) :
    ∃ b ∈ Ω, ∀ j ∈ J, v j ⬝ᵥ b ≠ 0 := by
  classical
  induction J using Finset.induction_on generalizing b0 with
  | empty => exact ⟨b0,hb0,by simp⟩
  | @insert j0 J' hj0 ih =>
    have hnz' : ∀ j ∈ J', v j ≠ 0 := fun j hj => hnz j (Finset.mem_insert_of_mem hj)
    obtain ⟨b1,hb1,havoid⟩ := ih b0 hb0 hnz'
    by_cases hv : v j0 ⬝ᵥ b1 = 0
    · have hvne : v j0 ≠ 0 := hnz j0 (Finset.mem_insert_self j0 J')
      have hcoord : ∃ r : L, v j0 r ≠ 0 := by
        by_contra none
        apply hvne
        ext r
        simpa only [Pi.zero_apply] using not_not.mp (not_exists.mp none r)
      obtain ⟨r,hr⟩ := hcoord
      let ray : ℝ → (L → ℝ) := fun t => b1 + t • Pi.single r 1
      have hcont : Continuous ray := continuous_const.add (continuous_id.smul continuous_const)
      have hΩ : ∀ᶠ t in 𝓝 (0 : ℝ), ray t ∈ Ω := by
        have : ContinuousAt ray 0 := hcont.continuousAt
        rw [ContinuousAt] at this
        have hmem : ray 0 ∈ Ω := by simpa [ray] using hb1
        exact this (hopen.mem_nhds hmem)
      have hother : ∀ᶠ t in 𝓝 (0 : ℝ), ∀ j ∈ J', v j ⬝ᵥ ray t ≠ 0 := by
        rw [Filter.eventually_all]
        intro j
        by_cases hj : j ∈ J'
        · have hdot : ContinuousAt (fun t => v j ⬝ᵥ ray t) 0 := by
            have hlin : Continuous (fun x : L → ℝ => v j ⬝ᵥ x) := by
              simp only [dotProduct]
              fun_prop
            exact (hlin.comp hcont).continuousAt
          have hne0 : v j ⬝ᵥ ray 0 ≠ 0 := by simpa [ray] using havoid j hj
          exact (hdot.eventually_ne hne0).mono fun _ ht _ => ht
        · exact Filter.Eventually.of_forall fun _ h => (hj h).elim
      obtain ⟨δ,hδ,inside⟩ := Metric.eventually_nhds_iff.mp (hΩ.and hother)
      have hmem : dist (δ / 2) (0 : ℝ) < δ := by
        rw [Real.dist_eq,sub_zero,abs_of_pos (by positivity)]; linarith
      have hhalf := inside hmem
      refine ⟨ray (δ / 2),hhalf.1,?_⟩
      intro j hj
      rcases Finset.mem_insert.mp hj with rfl | hj'
      · have hdot : v j ⬝ᵥ Pi.single r (1 : ℝ) = v j r := by
          rw [dotProduct,Finset.sum_eq_single r]
          · simp
          · intro i _ hir; simp [hir]
          · simp
        have hval : v j ⬝ᵥ ray (δ / 2) = (δ / 2) * v j r := by
          dsimp [ray]
          rw [dotProduct_add,dotProduct_smul,smul_eq_mul,hv,zero_add,hdot]
        rw [hval]
        exact mul_ne_zero (by positivity) hr
      · exact hhalf.2 j hj'
    · refine ⟨b1,hb1,?_⟩
      intro j hj
      rcases Finset.mem_insert.mp hj with rfl | hj'
      · exact hv
      · exact havoid j hj'

private lemma star_sup_forces_vec_eq (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (positive : (1 - M).PosDef) (priority : List α) (nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ)
    (unique : ∀ b : α → ℝ, (∀ i, 0 < b i) →
      ∃! x, retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ x + b))
        (M *ᵥ x + b) = x)
    (k : {j : α // j ≠ c}) :
    ∃ j : {j : α // j ≠ c}, starLeafVec c M j = starCenterU c M k • Pi.single k 1 := by
  let L := {j : α // j ≠ c}
  have hne : Nonempty L := ⟨k⟩
  have entry := spectral_entry_bounds M psd positive
  have hc : 0 < 1 - M c c := by linarith [entry c c]
  have hUpos (r : L) : 0 < starCenterU c M r := div_pos hc (by linarith [entry r.1 c])
  let Ω : Set (L → ℝ) := {bL | (∀ r, 0 < bL r) ∧ ∀ r, r ≠ k → starCenterU c M r * bL r < starCenterU c M k * bL k}
  have hopen : IsOpen Ω := by
    have h1 : IsOpen {bL : L → ℝ | ∀ r, 0 < bL r} := by
      rw [show {bL : L → ℝ | ∀ r, 0 < bL r} = ⋂ r : L, {bL | 0 < bL r} by ext; simp]
      exact isOpen_iInter_of_finite fun r => isOpen_lt continuous_const (continuous_apply r)
    have h2 : IsOpen {bL : L → ℝ | ∀ r, r ≠ k → starCenterU c M r * bL r < starCenterU c M k * bL k} := by
      rw [show {bL : L → ℝ | ∀ r, r ≠ k → starCenterU c M r * bL r < starCenterU c M k * bL k} =
          ⋂ r : {r : L // r ≠ k}, {bL | starCenterU c M r.1 * bL r.1 < starCenterU c M k * bL k} from
        Set.ext fun bL => ⟨fun h => Set.mem_iInter.mpr fun r => h r.1 r.2,
          fun h r hr => Set.mem_iInter.mp h ⟨r,hr⟩⟩]
      exact isOpen_iInter_of_finite fun r =>
        isOpen_lt (continuous_const.mul (continuous_apply r.1)) (continuous_const.mul (continuous_apply k))
    exact h1.inter h2
  let b0 : L → ℝ := fun r => if r = k then 1 else starCenterU c M k / (2 * starCenterU c M r)
  have hb0 : b0 ∈ Ω := by
    constructor
    · intro r; by_cases hr : r = k <;> simp [b0,hr,hUpos]
    · intro r hr
      simp only [b0,hr,↓reduceIte]
      have hUr : 0 < starCenterU c M r := hUpos r
      have hUk : 0 < starCenterU c M k := hUpos k
      have heq : starCenterU c M r * (starCenterU c M k / (2 * starCenterU c M r)) = starCenterU c M k / 2 := by
        field_simp
      rw [heq]; linarith
  by_contra hno
  push Not at hno
  let v : L → (L → ℝ) := fun j => starLeafVec c M j - starCenterU c M k • Pi.single k 1
  have hnz : ∀ j ∈ (Finset.univ : Finset L), v j ≠ 0 := by
    intro j _; exact sub_ne_zero.mpr (hno j)
  obtain ⟨bL,hbLΩ,havoid⟩ := exists_point_avoiding_nonzero_linear Ω hopen b0 hb0 Finset.univ v hnz
  have hsup := star_unique_implies_sup_eq c M psd positive priority nodup full unique hne bL hbLΩ.1
  have hSC : Finset.univ.sup' Finset.univ_nonempty (fun j => starCenterU c M j * bL j) =
      starCenterU c M k * bL k := by
    apply le_antisymm
    · exact Finset.sup'_le _ _ fun r _ => by
        by_cases hr : r = k
        · subst hr; exact le_rfl
        · exact le_of_lt (hbLΩ.2 r hr)
    · exact Finset.le_sup' (fun j => starCenterU c M j * bL j) (Finset.mem_univ k)
  obtain ⟨j,_,hj⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty
    (fun j => starLeafVec c M j ⬝ᵥ bL)
  have heq0 : v j ⬝ᵥ bL = 0 := by
    dsimp [v]
    rw [sub_dotProduct,smul_dotProduct,smul_eq_mul]
    have hdotk : Pi.single k (1 : ℝ) ⬝ᵥ bL = bL k := by
      rw [dotProduct,Finset.sum_eq_single k]
      · simp
      · intro i _ hik; simp [hik]
      · simp
    rw [hdotk]
    linarith
  exact havoid j (Finset.mem_univ j) heq0

private lemma star_choice_must_be_self (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (positive : (1 - M).PosDef)
    (hmap : ∀ k : {j : α // j ≠ c}, ∃ j : {j : α // j ≠ c},
      starLeafVec c M j = starCenterU c M k • Pi.single k 1)
    (k : {j : α // j ≠ c}) :
    starLeafVec c M k = starCenterU c M k • Pi.single k 1 := by
  let L := {j : α // j ≠ c}
  let B := 1 - leafSubmatrix c M
  obtain ⟨_,hBBinv,_,_⟩ := leaf_inv_props c positive
  have entry := spectral_entry_bounds M psd positive
  have hc : 0 < 1 - M c c := by linarith [entry c c]
  have hsym (u v : α) : M v u = M u v := by simpa using psd.isHermitian.apply u v
  have hcoord (k0 j0 : L) (heq : starLeafVec c M j0 = starCenterU c M k0 • Pi.single k0 1) (r : L) :
      (1 - M c c) * ((if r = k0 then (1 : ℝ) else 0) - M r.1 k0.1) =
        (1 - M k0.1 c) * ((if r = j0 then (1 : ℝ) else 0) - M r.1 c) := by
    have hmul := congrArg (fun v => B *ᵥ v) heq
    dsimp [starLeafVec] at hmul
    rw [Matrix.mulVec_mulVec,hBBinv,Matrix.one_mulVec] at hmul
    have hr := congrFun hmul r
    have hcol : (B *ᵥ Pi.single k0 (1 : ℝ)) r = (if r = k0 then (1 : ℝ) else 0) - M r.1 k0.1 := by
      rw [mulVec,dotProduct,Finset.sum_eq_single k0]
      · simp [B,Matrix.one_apply,leafSubmatrix,Matrix.submatrix,eq_comm]
      · intro i _ hik; simp [hik]
      · simp
    have hBsingle : (B *ᵥ (starCenterU c M k0 • Pi.single k0 (1 : ℝ))) r =
        starCenterU c M k0 * ((if r = k0 then (1 : ℝ) else 0) - M r.1 k0.1) := by
      rw [Matrix.mulVec_smul,Pi.smul_apply,smul_eq_mul,hcol]
    rw [hBsingle] at hr
    change (Pi.single j0 (1 : ℝ) : L → ℝ) r - M r.1 c = _ at hr
    rw [Pi.single_apply] at hr
    have hkc : 1 - M k0.1 c ≠ 0 := ne_of_gt (by linarith [entry k0.1 c])
    dsimp [starCenterU] at hr
    have hr' := congrArg (fun z => (1 - M k0.1 c) * z) hr.symm
    field_simp at hr'
    linarith
  obtain ⟨j,hj⟩ := hmap k
  by_cases hjk : j = k
  · subst hjk; exact hj
  · have hkk := hcoord k j hj k
    have hkr := hcoord k j hj j
    simp only [hjk,Ne.symm hjk,↓reduceIte] at hkk hkr
    have hkc_pos : 0 < 1 - M k.1 c := by linarith [entry k.1 c]
    have hjc_pos : 0 < 1 - M j.1 c := by linarith [entry j.1 c]
    have hkk_diag : 0 < 1 - M k.1 k.1 := by linarith [entry k.1 k.1]
    have hkc_neg : M k.1 c < 0 := by nlinarith
    obtain ⟨j2,hj2⟩ := hmap j
    have hjr := hcoord j j2 hj2 k
    have hj2_eq : j2 = k := by
      by_contra hne2
      simp only [Ne.symm hjk,Ne.symm hne2,↓reduceIte] at hjr
      have hjk_sym : M k.1 j.1 = M j.1 k.1 := hsym j.1 k.1
      have hmulEq : (1 - M j.1 c) * (-M k.1 c) = (1 - M j.1 c) * (1 - M k.1 c) := by nlinarith
      have : -M k.1 c = 1 - M k.1 c := mul_left_cancel₀ (ne_of_gt hjc_pos) hmulEq
      linarith
    rw [hj2_eq] at hj2
    have hjj := hcoord j k hj2 j
    simp only [hjk,↓reduceIte] at hjj
    have hjj_diag : 0 < 1 - M j.1 j.1 := by linarith [entry j.1 j.1]
    have hjc_neg : M j.1 c < 0 := by nlinarith
    have hkk' : (1 - M c c) * (1 - M k.1 k.1) = -M k.1 c * (1 - M k.1 c) := by linarith
    have hjj' : (1 - M c c) * (1 - M j.1 j.1) = -M j.1 c * (1 - M j.1 c) := by linarith
    have hkr' : (1 - M c c) * M j.1 k.1 = -((1 - M k.1 c) * (1 - M j.1 c)) := by linarith
    have hdet2 : (1 - M c c)^2 * ((1 - M k.1 k.1) * (1 - M j.1 j.1) - M j.1 k.1 ^ 2) =
        (1 - M k.1 c) * (1 - M j.1 c) * (M k.1 c * M j.1 c - (1 - M k.1 c) * (1 - M j.1 c)) := by
      calc
        (1 - M c c)^2 * ((1 - M k.1 k.1) * (1 - M j.1 j.1) - M j.1 k.1 ^ 2)
            = ((1 - M c c) * (1 - M k.1 k.1)) * ((1 - M c c) * (1 - M j.1 j.1)) -
                ((1 - M c c) * M j.1 k.1) ^ 2 := by ring
        _ = (-M k.1 c * (1 - M k.1 c)) * (-M j.1 c * (1 - M j.1 c)) -
                (-((1 - M k.1 c) * (1 - M j.1 c))) ^ 2 := by rw [hkk',hjj',hkr']
        _ = (1 - M k.1 c) * (1 - M j.1 c) * (M k.1 c * M j.1 c - (1 - M k.1 c) * (1 - M j.1 c)) := by ring
    have hne_val : k.1 ≠ j.1 := fun h => hjk (Subtype.ext h.symm)
    have inj : Function.Injective (![k.1,j.1] : Fin 2 → α) := by
      intro a b hab
      fin_cases a <;> fin_cases b
      · rfl
      · exact absurd hab hne_val
      · exact absurd hab.symm hne_val
      · rfl
    have hdetpos := (positive.submatrix inj).det_pos
    have hdetval : ((1 - M).submatrix ![k.1,j.1] ![k.1,j.1]).det =
        (1 - M k.1 k.1) * (1 - M j.1 j.1) - M j.1 k.1 ^ 2 := by
      rw [Matrix.det_fin_two]
      simp [Matrix.submatrix,Matrix.one_apply,hsym k.1 j.1,hne_val,hne_val.symm]
      ring
    rw [hdetval] at hdetpos
    have hlhs : 0 < (1 - M c c)^2 * ((1 - M k.1 k.1) * (1 - M j.1 j.1) - M j.1 k.1 ^ 2) :=
      mul_pos (sq_pos_of_pos hc) hdetpos
    have hfac : M k.1 c * M j.1 c - (1 - M k.1 c) * (1 - M j.1 c) = M k.1 c + M j.1 c - 1 := by ring
    rw [hfac] at hdet2
    have hrhs : (1 - M k.1 c) * (1 - M j.1 c) * (M k.1 c + M j.1 c - 1) < 0 :=
      mul_neg_of_pos_of_neg (mul_pos hkc_pos hjc_pos) (by linarith)
    linarith

theorem star_spectral_unique_iff_rows (c : α)
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1 - M).PosDef) :
    (∀ i j, (starGraph c).Adj i j → M i = M j) ↔
      ∀ b : α → ℝ, (∀ i, 0 < b i) →
        ∃! x, retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ x + b))
          (M *ᵥ x + b) = x := by
  constructor
  · intro rows b _
    have fixed := edge_row_equal_spectral_unique_fixed (starGraph c) priority nodup M 1 b
      rows (by simpa using positive)
    simpa only [one_smul] using fixed
  · intro unique i j hadj
    suffices hall : ∀ k : α, k ≠ c → M c = M k by
      rcases hadj with ⟨rfl,hj⟩ | ⟨rfl,hi⟩
      · exact hall j hj
      · exact (hall i hi).symm
    intro k hk
    have hself := star_choice_must_be_self c M psd positive
      (star_sup_forces_vec_eq c M psd positive priority nodup full unique) ⟨k,hk⟩
    let B := 1 - leafSubmatrix c M
    obtain ⟨_,hBBinv,_,_⟩ := leaf_inv_props c positive
    have hmul := congrArg (fun v => B *ᵥ v) hself
    dsimp [starLeafVec] at hmul
    rw [Matrix.mulVec_mulVec,hBBinv,Matrix.one_mulVec] at hmul
    have hr := congrFun hmul ⟨k,hk⟩
    have entry := spectral_entry_bounds M psd positive
    have hkc : 1 - M k c ≠ 0 := ne_of_gt (by linarith [entry k c])
    have hcol : (B *ᵥ Pi.single ⟨k,hk⟩ (1 : ℝ)) ⟨k,hk⟩ = 1 - M k k := by
      rw [mulVec,dotProduct,Finset.sum_eq_single ⟨k,hk⟩]
      · simp [B,leafSubmatrix,Matrix.submatrix]
      · intro i _ hik; simp [hik]
      · simp
    have hB : (B *ᵥ (starCenterU c M ⟨k,hk⟩ • Pi.single ⟨k,hk⟩ (1 : ℝ))) ⟨k,hk⟩ =
        starCenterU c M ⟨k,hk⟩ * (1 - M k k) := by
      rw [Matrix.mulVec_smul,Pi.smul_apply,smul_eq_mul,hcol]
    rw [hB] at hr
    simp only [Pi.sub_apply,Pi.single_eq_same] at hr
    dsimp [starCenterU] at hr
    have hcrit : (1 - M k c) ^ 2 = (1 - M c c) * (1 - M k k) := by
      have hr' := congrArg (fun z => (1 - M k c) * z) hr
      field_simp at hr'
      linarith
    exact spectral_critical_pair_rows M psd positive c k (by
      have hsym : M c k = M k c := by simpa using psd.isHermitian.apply k c
      rw [hsym]; exact hcrit)

theorem star_spectral_signed_unique_iff_rows (c : α)
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1 - M).PosDef) :
    (∀ i j, (starGraph c).Adj i j → M i = M j) ↔
      ∀ b : α → ℝ,
        ∃! x, retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ x + b))
          (M *ᵥ x + b) = x := by
  constructor
  · intro rows b
    have fixed := edge_row_equal_spectral_unique_fixed (starGraph c) priority nodup M 1 b
      rows (by simpa using positive)
    simpa only [one_smul] using fixed
  · intro unique
    exact (star_spectral_unique_iff_rows c priority nodup full M psd positive).mpr
      (fun b _ => unique b)

theorem star_spectral_unique_iff_constant (c : α) (hl : Nonempty {j : α // j ≠ c})
    (priority : List α) (nodup : priority.Nodup) (full : priority.toFinset = Finset.univ)
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1 - M).PosDef) :
    (∃ k : ℝ, 0 ≤ k ∧ (Fintype.card α : ℝ) * k < 1 ∧ ∀ i j, M i j = k) ↔
      ∀ b : α → ℝ, (∀ i, 0 < b i) →
        ∃! x, retain (sortedScan (graphOracle (starGraph c)) priority (M *ᵥ x + b))
          (M *ᵥ x + b) = x := by
  constructor
  · rintro ⟨k,_,_,constant⟩
    apply (star_spectral_unique_iff_rows c priority nodup full M psd positive).mp
    intro i j _
    ext r
    simp only [constant]
  · intro unique
    have rows := (star_spectral_unique_iff_rows c priority nodup full M psd positive).mpr unique
    have allRows (i : α) : M i = M c := by
      by_cases hi : i = c
      · subst hi; rfl
      · exact rows i c (Or.inr ⟨rfl,hi⟩)
    have symmetry (i j : α) : M j i = M i j := by simpa using psd.isHermitian.apply i j
    have constant (i j : α) : M i j = M c c := by
      calc
        M i j = M c j := congrFun (allRows i) j
        _ = M j c := symmetry j c
        _ = M c c := congrFun (allRows j) c
    have diag : 0 ≤ M c c := psd.diag_nonneg
    refine ⟨M c c,diag,?_,constant⟩
    have nonzero : (fun _ : α => (1 : ℝ)) ≠ 0 := by
      intro same
      have entry := congrFun same c
      norm_num at entry
    have form := positive.dotProduct_mulVec_pos nonzero
    have eval : star (fun _ : α => (1 : ℝ)) ⬝ᵥ ((1 - M) *ᵥ (fun _ : α => (1 : ℝ))) =
        (Fintype.card α : ℝ) - (Fintype.card α : ℝ)^2 * M c c := by
      rw [star_trivial,sub_mulVec,one_mulVec,dotProduct_sub]
      have oneNorm : (fun _ : α => (1 : ℝ)) ⬝ᵥ (fun _ : α => (1 : ℝ)) = (Fintype.card α : ℝ) := by
        simp [dotProduct]
      have mNorm : (fun _ : α => (1 : ℝ)) ⬝ᵥ (M *ᵥ (fun _ : α => (1 : ℝ))) =
          (Fintype.card α : ℝ)^2 * M c c := by
        simp [dotProduct,mulVec,constant]
        ring
      rw [oneNorm,mNorm]
    rw [eval] at form
    have cardPos : (0 : ℝ) < (Fintype.card α : ℝ) := by exact_mod_cast (@Fintype.card_pos α _ ⟨c⟩)
    nlinarith

#print axioms star_spectral_unique_iff_rows
#print axioms star_spectral_signed_unique_iff_rows
#print axioms star_spectral_unique_iff_constant

end StarLeaves
end
end ZcvidStarSpectralUniqueness
