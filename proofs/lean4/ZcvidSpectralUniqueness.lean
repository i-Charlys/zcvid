import ZcvidGraphMatrixUniqueness

namespace ZcvidSpectralUniqueness
open Matrix ZcvidRealFixedPoint ZcvidMatrixBranch ZcvidGraphRecognition
open ZcvidGreedyScoreWall ZcvidGraphMatrixUniqueness
noncomputable section
variable {α : Type*} [Fintype α] [DecidableEq α]

/-- The masked branch is nonsingular under the spectral condition
    I-eK > 0. No row-sum bound is needed. -/
theorem posDef_branch_invertible (K : Matrix α α ℝ) (e : ℝ)
    (positive : (1-e • K).PosDef) (S : Finset α) :
    IsUnit (branchMatrix K S e).det := by
  have kernelZero (y : α → ℝ) (kernel : branchMatrix K S e *ᵥ y = 0) : y = 0 := by
    rw [branchMatrix,sub_mulVec,one_mulVec,smul_mulVec,mask_mulVec] at kernel
    have scores : y = e • (K *ᵥ retain S y) := sub_eq_zero.mp kernel
    let x := retain S y
    have projected : retain S ((e • K) *ᵥ x) = x := by
      rw [smul_mulVec,← scores]
    have zeroEnergy : star x ⬝ᵥ ((1-e • K) *ᵥ x) = 0 := by
      rw [star_trivial,sub_mulVec,one_mulVec]
      unfold dotProduct
      apply Finset.sum_eq_zero
      intro i _
      by_cases present : i ∈ S
      · have value := congrFun projected i
        simp only [retain,present,↓reduceIte] at value
        simp [Pi.sub_apply,value]
      · have value : x i = 0 := by simp [x,retain,present]
        simp [value]
    have xZero : x = 0 := by
      by_contra nonzero
      have strictlyPositive := positive.dotProduct_mulVec_pos nonzero
      rw [zeroEnergy] at strictlyPositive
      exact (lt_irrefl _ strictlyPositive).elim
    change y = e • (K *ᵥ x) at scores
    simpa [xZero] using scores
  apply (branchMatrix K S e).isUnit_iff_isUnit_det.mp
  apply Matrix.mulVec_injective_iff_isUnit.mp
  intro y z same
  have kernel : branchMatrix K S e *ᵥ (y-z) = 0 := by rw [mulVec_sub,same,sub_self]
  exact sub_eq_zero.mp (kernelZero (y-z) kernel)

theorem edge_row_equal_spectral_unique_fixed
    (G : SimpleGraph α) [DecidableRel G.Adj] (priority : List α) (nodup : priority.Nodup)
    (K : Matrix α α ℝ) (e : ℝ) (b : α → ℝ)
    (rowsEqual : ∀ i j, G.Adj i j → K i = K j)
    (positive : (1-e • K).PosDef) :
    ∃! x, retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ x+b))
      ((e • K) *ᵥ x+b) = x :=
  edge_row_equal_unique_fixed G priority nodup K e b rowsEqual
    (posDef_branch_invertible K e positive)

omit [DecidableEq α] in
theorem quadratic_abs_total_bound (K : Matrix α α ℝ) (x : α → ℝ) :
    x ⬝ᵥ (K *ᵥ x) ≤ (∑ i, ∑ j, |K i j|)*(∑ i, (x i)^2) := by
  let S := ∑ i, (x i)^2
  have entry (i : α) : (x i)^2 ≤ S :=
    Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)
  have product (i j : α) : |x i*x j| ≤ S := by
    rw [abs_mul]
    nlinarith [sq_abs (x i),sq_abs (x j),sq_nonneg (|x i|-|x j|),entry i,entry j]
  calc
    x ⬝ᵥ (K *ᵥ x) = ∑ i, ∑ j, x i*K i j*x j := by
      simp [dotProduct,mulVec,Finset.mul_sum,mul_assoc]
    _ ≤ ∑ i, ∑ j, |K i j| * S := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro j _
      calc
        x i*K i j*x j ≤ |x i*K i j*x j| := le_abs_self _
        _ = |K i j| * |x i*x j| := by simp only [abs_mul]; ring
        _ ≤ |K i j| * S := mul_le_mul_of_nonneg_left (product i j) (abs_nonneg _)
    _ = (∑ i, ∑ j, |K i j|)*(∑ i, (x i)^2) := by simp only [S,Finset.sum_mul]

theorem small_posDef_interval (K : Matrix α α ℝ) (psd : K.PosSemidef) :
    ∃ epsilon : ℝ, 0 < epsilon ∧ ∀ e : ℝ, 0 < e → e < epsilon →
      (1-e • K).PosDef := by
  let C := ∑ i, ∑ j, |K i j|
  have cn : 0 ≤ C := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _
  refine ⟨1/(C+1),by positivity,?_⟩
  intro e ep es
  have ec : e*C < 1 := by
    have bound := (lt_div_iff₀ (show 0 < C+1 by linarith)).mp es
    nlinarith
  apply Matrix.PosDef.of_dotProduct_mulVec_pos
    (isHermitian_one.sub (psd.smul (le_of_lt ep)).isHermitian)
  intro x nonzero
  have existsEntry : ∃ i, x i ≠ 0 := by
    by_contra none
    apply nonzero
    ext i
    simpa only [Pi.zero_apply] using not_not.mp (not_exists.mp none i)
  obtain ⟨i,hi⟩ := existsEntry
  have sp : 0 < ∑ j, (x j)^2 :=
    Finset.sum_pos' (fun j _ => sq_nonneg _) ⟨i,Finset.mem_univ i,sq_pos_of_ne_zero hi⟩
  have bound := quadratic_abs_total_bound K x
  have scaled := mul_le_mul_of_nonneg_left bound (le_of_lt ep)
  have strict := mul_pos (show 0 < 1-e*C by linarith) sp
  have formula : star x ⬝ᵥ ((1-e • K) *ᵥ x) =
      (∑ j, (x j)^2)-e*(x ⬝ᵥ (K *ᵥ x)) := by
    rw [star_trivial,sub_mulVec,one_mulVec,smul_mulVec,dotProduct_sub,dotProduct_smul]
    simp [dotProduct,pow_two]
  rw [formula]
  change e*(x ⬝ᵥ (K *ᵥ x)) ≤ e*(C*(∑ j, (x j)^2)) at scaled
  nlinarith

theorem rankOne_posDef (u : α → ℝ) (small : (∑ i, (u i)^2) < 1) :
    (1-vecMulVec u u).PosDef := by
  have psd : (vecMulVec u u).PosSemidef := by simpa using posSemidef_vecMulVec_self_star u
  apply Matrix.PosDef.of_dotProduct_mulVec_pos (isHermitian_one.sub psd.isHermitian)
  intro x nonzero
  have existsEntry : ∃ i, x i ≠ 0 := by
    by_contra none
    apply nonzero
    ext i
    simpa only [Pi.zero_apply] using not_not.mp (not_exists.mp none i)
  obtain ⟨i,hi⟩ := existsEntry
  have sp : 0 < ∑ j, (x j)^2 :=
    Finset.sum_pos' (fun j _ => sq_nonneg _) ⟨i,Finset.mem_univ i,sq_pos_of_ne_zero hi⟩
  have cauchy := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u x
  have rankScores : vecMulVec u u *ᵥ x = (u ⬝ᵥ x) • u := by
    ext j
    simp [mulVec,vecMulVec,dotProduct,Finset.mul_sum,mul_comm,mul_left_comm]
  have form : star x ⬝ᵥ ((1-vecMulVec u u) *ᵥ x) =
      (∑ j, (x j)^2)-(u ⬝ᵥ x)^2 := by
    rw [star_trivial,sub_mulVec,one_mulVec,rankScores,dotProduct_sub,dotProduct_smul,dotProduct_comm x u]
    simp [dotProduct,pow_two]
  rw [form]
  have strict := mul_pos (show 0 < 1-∑ j, (u j)^2 by linarith) sp
  change (u ⬝ᵥ x)^2 ≤ (∑ j, (u j)^2)*(∑ j, (x j)^2) at cauchy
  nlinarith

theorem edge_row_equal_iff_psd_spectral_uniqueness
    (G : SimpleGraph α) [DecidableRel G.Adj] (priority : List α) (nodup : priority.Nodup)
    (full : priority.toFinset = Finset.univ) (K : Matrix α α ℝ) (psd : K.PosSemidef) :
    (∀ i j, G.Adj i j → K i = K j) ↔
      ∀ e : ℝ, 0 < e → (1-e • K).PosDef → ∀ b : α → ℝ,
        ∃! x, retain (sortedScan (graphOracle G) priority ((e • K) *ᵥ x+b))
          ((e • K) *ᵥ x+b) = x := by
  constructor
  · intro rows e _ positive b
    exact edge_row_equal_spectral_unique_fixed G priority nodup K e b rows positive
  · intro unique
    apply (edge_row_equal_iff_psd_weak_universal_uniqueness G priority nodup full K psd).mpr
    obtain ⟨epsilon,ep,bound⟩ := small_posDef_interval K psd
    exact ⟨epsilon,ep,fun e epos es b _ => unique e epos (bound e epos es) b⟩

#print axioms posDef_branch_invertible
#print axioms rankOne_posDef
#print axioms edge_row_equal_iff_psd_spectral_uniqueness
end
end ZcvidSpectralUniqueness
