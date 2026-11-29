import ZcvidSpectralUniqueness
import ZcvidPathMatrixUniqueness

namespace ZcvidPathSpectralUniqueness
open Matrix Filter Topology ZcvidRealFixedPoint ZcvidPathPhase ZcvidPathMatrixBranches
open ZcvidPathMatrixThresholds ZcvidPathMatrixUniqueness ZcvidGraphPsdMultiplicity
open ZcvidGraphMatrixUniqueness ZcvidSpectralUniqueness
noncomputable section

theorem affine_max_forced (C D U V : ℝ) (vp : 0 < V)
    (same : ∀ l : ℝ, 0 < l → max (U*l) (C*l+D) = max (U*l) V) : C = 0 ∧ D = V := by
  have ev : ∀ᶠ l in 𝓝 (0 : ℝ), U*l < V := by
    apply (show ContinuousAt (fun l : ℝ => U*l) 0 by fun_prop).eventually_lt continuousAt_const
    simpa using vp
  obtain ⟨delta,positive,inside⟩ := Metric.eventually_nhds_iff.mp ev
  have evaluate (l : ℝ) (lp : 0 < l) (small : l < delta) : C*l+D = V := by
    have inactive := inside (show dist l (0 : ℝ) < delta by simpa [Real.dist_eq,abs_of_pos lp] using small)
    have value := same l lp
    rw [max_eq_right (le_of_lt inactive)] at value
    rcases le_total (U*l) (C*l+D) with right | left
    · rwa [max_eq_right right] at value
    · rw [max_eq_left left] at value
      linarith
  have one := evaluate (delta/2) (by positivity) (by linarith)
  have two := evaluate (delta/4) (by positivity) (by linarith)
  have zero : C = 0 := by nlinarith
  exact ⟨zero,by simpa [zero] using one⟩

theorem envelope_coefficients (A B C D U V : ℝ) (up : 0 < U) (vp : 0 < V)
    (gap : C < A ∨ B < D)
    (same : ∀ l r : ℝ, 0 < l → 0 < r →
      max (A*l+B*r) (C*l+D*r) = max (U*l) (V*r)) :
    A = U ∧ B = 0 ∧ C = 0 ∧ D = V := by
  have leftCase (A B C D U V : ℝ) (up : 0 < U) (vp : 0 < V) (gap : C < A)
      (same : ∀ l r : ℝ, 0 < l → 0 < r →
        max (A*l+B*r) (C*l+D*r) = max (U*l) (V*r)) :
      A = U ∧ B = 0 ∧ C = 0 ∧ D = V := by
    have left := affine_max_axis A B C D U V gap up (by
      intro r rp
      simpa using same 1 r (by norm_num) rp)
    have right := affine_max_forced C D U V vp (by
      intro l lp
      simpa [left.1,left.2] using same l 1 lp (by norm_num))
    exact ⟨left.1,left.2,right.1,right.2⟩
  rcases gap with left | right
  · exact leftCase A B C D U V up vp left same
  · have swapped := leftCase D C B A V U vp up right (by
      intro l r lp rp
      simpa only [max_comm,add_comm,mul_comm] using same r l rp lp)
    exact ⟨swapped.2.2.2,swapped.2.2.1,swapped.2.1,swapped.1⟩

theorem spectral_entry_bounds {α : Type*} [Fintype α] [DecidableEq α]
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1-M).PosDef) :
    ∀ i j, M i j < 1 := by
  have diagonal (i : α) : M i i < 1 := by
    have hp : 0 < (1-M) i i := positive.diag_pos
    simpa using hp
  intro i j
  by_cases equal : M i = M j
  · have entry := congrFun equal j
    rw [entry]
    exact diagonal j
  · have gap := psd_unequal_rows_positive_gap M psd i j equal
    linarith [diagonal i,diagonal j]

theorem spectral_leaf_parameters (a c d g e f : ℝ)
    (psd : (matrix a c d g e f).PosSemidef)
    (positive : (1-matrix a c d g e f).PosDef) :
    0 < leafDen a d f ∧ 0 < 1-c ∧ 0 < 1-e ∧ 0 < 1-g ∧
      (0 < 1-f-d ∨ 0 < 1-a-d) := by
  have entry := spectral_entry_bounds _ psd positive
  have aSmall : a < 1 := by simpa [matrix] using entry 0 0
  have fSmall : f < 1 := by simpa [matrix] using entry 2 2
  have cSmall : c < 1 := by simpa [matrix] using entry 0 1
  have eSmall : e < 1 := by simpa [matrix] using entry 1 2
  have gSmall : g < 1 := by simpa [matrix] using entry 1 1
  have injection : Function.Injective (![0,2] : Fin 2 → Fin 3) := by
    intro i j same
    fin_cases i <;> fin_cases j <;> norm_num at *
  have determinant := (positive.submatrix injection).det_pos
  have den : 0 < leafDen a d f := by
    simpa [Matrix.det_fin_two,Matrix.submatrix,matrix,leafDen,Matrix.one_apply,pow_two] using determinant
  refine ⟨den,by linarith,by linarith,by linarith,?_⟩
  by_contra noMargin
  have both := not_or.mp noMargin
  have one := mul_nonneg (show 0 ≤ d-(1-a) by linarith [both.2])
    (show 0 ≤ 1-f by linarith)
  have two := mul_nonneg (show 0 ≤ d by linarith [both.2])
    (show 0 ≤ d-(1-f) by linarith [both.1])
  dsimp [leafDen] at den
  nlinarith

theorem spectral_critical_pair_rows {α : Type*} [Fintype α] [DecidableEq α]
    (M : Matrix α α ℝ) (psd : M.PosSemidef) (positive : (1-M).PosDef)
    (p q : α) (critical : (1-M p q)^2 = (1-M p p)*(1-M q q)) : M p = M q := by
  have entry := spectral_entry_bounds M psd positive
  by_contra different
  have gap := psd_unequal_rows_positive_gap M psd p q different
  have product1 := mul_pos gap (show 0 < 2-M p p-M q q by linarith [entry p p,entry q q])
  have product2 := mul_pos gap (show 0 < 1-M p q by linarith [entry p q])
  nlinarith [sq_nonneg (M p p-M q q)]

theorem spectral_uniform_rows_unique (M : Matrix (Fin 3) (Fin 3) ℝ)
    (positive : (1-M).PosDef) (rows : M 0 = M 1 ∧ M 1 = M 2) (b : Fin 3 → ℝ) :
    ∃! x, pathProject (M *ᵥ x+b) = x := by
  have constant (x : Fin 3 → ℝ) : pathSelect (M *ᵥ x+b) = pathSelect b := by
    have s01 : (M *ᵥ x) 0 = (M *ᵥ x) 1 := by change (M 0) ⬝ᵥ x = (M 1) ⬝ᵥ x; rw [rows.1]
    have s12 : (M *ᵥ x) 1 = (M *ᵥ x) 2 := by change (M 1) ⬝ᵥ x = (M 2) ⬝ᵥ x; rw [rows.2]
    have cmp0 : (M *ᵥ x+b) 1 ≤ (M *ᵥ x+b) 0 ↔ b 1 ≤ b 0 := by
      change (M *ᵥ x) 1+b 1 ≤ (M *ᵥ x) 0+b 0 ↔ b 1 ≤ b 0
      rw [s01]
      exact add_le_add_iff_left _
    have cmp2 : (M *ᵥ x+b) 1 < (M *ᵥ x+b) 2 ↔ b 1 < b 2 := by
      change (M *ᵥ x) 1+b 1 < (M *ᵥ x) 2+b 2 ↔ b 1 < b 2
      rw [s12]
      exact add_lt_add_iff_left _
    simp only [pathSelect,cmp0,cmp2]
  have unique := unique_fixed_of_constant_affine_support pathSelect M 1 b (pathSelect b)
    (posDef_branch_invertible M 1 (by simpa using positive) _) (by simpa using constant)
  simpa only [one_smul,pathSelect_is_pathProject] using unique

theorem path_parameters_spectral_unique_iff_rows (a c d g e f : ℝ)
    (psd : (matrix a c d g e f).PosSemidef)
    (positive : (1-matrix a c d g e f).PosDef) :
    (matrix a c d g e f 0 = matrix a c d g e f 1 ∧
      matrix a c d g e f 1 = matrix a c d g e f 2) ↔
      ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
        ∃! x, pathProject (matrix a c d g e f *ᵥ x+b) = x := by
  constructor
  · intro rows b _
    exact spectral_uniform_rows_unique _ positive rows b
  · intro unique
    obtain ⟨den,dc,de,dg,margin⟩ := spectral_leaf_parameters a c d g e f psd positive
    have gap : A2 a c d e f < A0 a c d e f ∨ B0 a c d e f < B2 a c d e f := by
      rcases margin with left | right
      · left; apply (div_lt_div_iff_of_pos_right den).mpr; nlinarith
      · right; apply (div_lt_div_iff_of_pos_right den).mpr; nlinarith
    have identities := envelope_coefficients (A0 a c d e f) (B0 a c d e f)
      (A2 a c d e f) (B2 a c d e f) ((1-g)/(1-c)) ((1-g)/(1-e))
      (div_pos dg dc) (div_pos dg de) gap (by
        intro l r lp rp
        have same := universal_unique_implies_max_thresholds a c d g e f l r
          (ne_of_gt den) dc de dg lp rp (by
            intro m mp
            apply unique (bias l m r)
            intro i
            fin_cases i <;> simpa [bias] using (by assumption))
        simpa only [L0_expand,L2_expand] using same)
    have critical := coefficient_identities_imply_critical a c d g e f
      (ne_of_gt den) (ne_of_gt dc) (ne_of_gt de) identities
    constructor
    · apply spectral_critical_pair_rows _ psd positive 0 1
      simpa [matrix] using critical.1
    · apply spectral_critical_pair_rows _ psd positive 1 2
      simpa [matrix] using critical.2

theorem path_spectral_sorted_unique_iff_rows (M : Matrix (Fin 3) (Fin 3) ℝ)
    (psd : M.PosSemidef) (positive : (1-M).PosDef) :
    (M 0 = M 1 ∧ M 1 = M 2) ↔ ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
      ∃! x, retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (M *ᵥ x+b))
        (M *ᵥ x+b) = x := by
  have symmetry (i j : Fin 3) : M j i = M i j := by simpa using psd.isHermitian.apply i j
  have representation : matrix (M 0 0) (M 0 1) (M 0 2) (M 1 1) (M 1 2) (M 2 2) = M := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [matrix,symmetry 0 1,symmetry 0 2,symmetry 1 2]
  have result := path_parameters_spectral_unique_iff_rows (M 0 0) (M 0 1) (M 0 2) (M 1 1) (M 1 2) (M 2 2)
    (by simpa only [representation] using psd) (by simpa only [representation] using positive)
  simpa only [representation,sorted_path_scan,pathSelect_is_pathProject] using result

theorem path_spectral_sorted_unique_iff_constant (M : Matrix (Fin 3) (Fin 3) ℝ)
    (psd : M.PosSemidef) (positive : (1-M).PosDef) :
    (∃ k : ℝ, 0 ≤ k ∧ 3*k < 1 ∧ ∀ i j, M i j = k) ↔
      ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
        ∃! x, retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (M *ᵥ x+b))
          (M *ᵥ x+b) = x := by
  constructor
  · rintro ⟨k,_,_,constant⟩
    apply (path_spectral_sorted_unique_iff_rows M psd positive).mp
    constructor <;> ext j <;> simp only [constant]
  · intro unique
    have rows := (path_spectral_sorted_unique_iff_rows M psd positive).mpr unique
    have allRows (i : Fin 3) : M i = M 0 := by
      fin_cases i
      · rfl
      · exact rows.1.symm
      · exact rows.2.symm.trans rows.1.symm
    have symmetry (i j : Fin 3) : M j i = M i j := by simpa using psd.isHermitian.apply i j
    have constant (i j : Fin 3) : M i j = M 0 0 := by
      calc
        M i j = M 0 j := congrFun (allRows i) j
        _ = M j 0 := symmetry j 0
        _ = M 0 0 := congrFun (allRows j) 0
    have diag : 0 ≤ M 0 0 := psd.diag_nonneg
    refine ⟨M 0 0,diag,?_,constant⟩
    have nonzero : (fun _ : Fin 3 => (1 : ℝ)) ≠ 0 := by
      intro same
      have entry := congrFun same 0
      norm_num at entry
    have form := positive.dotProduct_mulVec_pos nonzero
    norm_num [dotProduct,mulVec,Fin.sum_univ_succ,constant] at form
    linarith

def beyondRow : Matrix (Fin 3) (Fin 3) ℝ :=
  vecMulVec (![19/20,1/10,1/4] : Fin 3 → ℝ) ![19/20,1/10,1/4]

theorem beyond_row_spectral_example :
    beyondRow.PosSemidef ∧ (1-beyondRow).PosDef ∧
      1 < (∑ j, |beyondRow 0 j|) ∧
      ¬ ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
        ∃! x, retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (beyondRow *ᵥ x+b))
          (beyondRow *ᵥ x+b) = x := by
  have psd : beyondRow.PosSemidef := by
    simpa [beyondRow] using (posSemidef_vecMulVec_self_star (![19/20,1/10,1/4] : Fin 3 → ℝ))
  have positive : (1-beyondRow).PosDef := by
    apply rankOne_posDef (![19/20,1/10,1/4] : Fin 3 → ℝ)
    norm_num [Fin.sum_univ_succ]
  refine ⟨psd,positive,by norm_num [beyondRow,vecMulVec,Fin.sum_univ_succ],?_⟩
  intro unique
  have rows := (path_spectral_sorted_unique_iff_rows beyondRow psd positive).mpr unique
  have entry := congrFun rows.1 0
  norm_num [beyondRow,vecMulVec] at entry

theorem beyond_row_two_fixed :
    let b := bias 1 2 1
    let x : Fin 3 → ℝ := ![235/7,0,67/7]
    let y : Fin 3 → ℝ := ![0,200/99,0]
    x ≠ y ∧
      retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (beyondRow *ᵥ x+b))
        (beyondRow *ᵥ x+b) = x ∧
      retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (beyondRow *ᵥ y+b))
        (beyondRow *ᵥ y+b) = y := by
  dsimp only
  refine ⟨?_,?_,?_⟩
  · intro same
    have entry := congrFun same 0
    norm_num at entry
  all_goals
    rw [sorted_path_scan,pathSelect_is_pathProject]
    ext i
    fin_cases i <;> norm_num [beyondRow,vecMulVec,bias,pathProject,Matrix.vecHead,Matrix.vecTail]

#print axioms path_parameters_spectral_unique_iff_rows
#print axioms path_spectral_sorted_unique_iff_constant
#print axioms beyond_row_spectral_example
#print axioms beyond_row_two_fixed
end
end ZcvidPathSpectralUniqueness
