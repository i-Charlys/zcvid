import ZcvidPathMatrixThresholds

namespace ZcvidPathMatrixUniqueness
open Matrix ZcvidRealFixedPoint ZcvidPathPhase ZcvidPathMatrixBranches
open ZcvidPathMatrixThresholds ZcvidGraphMatrixUniqueness ZcvidGraphPsdMultiplicity
noncomputable section

theorem psd_critical_pair_equal_rows {α : Type*} [Fintype α] [DecidableEq α]
    (M : Matrix α α ℝ) (psd : M.PosSemidef)
    (budget : ∀ i, (∑ j, |M i j|) < 1) (p q : α)
    (critical : (1-M p q)^2 = (1-M p p)*(1-M q q)) : M p = M q := by
  have entry (i j : α) : M i j < 1 := by
    apply lt_of_le_of_lt (le_abs_self _) (lt_of_le_of_lt ?_ (budget i))
    exact Finset.single_le_sum (fun k _ => abs_nonneg (M i k)) (Finset.mem_univ j)
  by_contra different
  have gap := psd_unequal_rows_positive_gap M psd p q different
  have product1 := mul_pos gap (show 0 < 2-M p p-M q q by linarith [entry p p,entry q q])
  have product2 := mul_pos gap (show 0 < 1-M p q by linarith [entry p q])
  nlinarith [sq_nonneg (M p p-M q q)]

theorem path_budget_parameters (a c d g e f : ℝ)
    (budget : ∀ i, (∑ j, |matrix a c d g e f i j|) < 1) :
    0 < leafDen a d f ∧ 0 < 1-c ∧ 0 < 1-e ∧ 0 < 1-g ∧
      0 < 1-f-d ∧ 0 < 1-a-d := by
  have row0 : |a|+(|c|+|d|) < 1 := by simpa [matrix,Fin.sum_univ_succ] using budget 0
  have row1 : |c|+(|g|+|e|) < 1 := by simpa [matrix,Fin.sum_univ_succ] using budget 1
  have row2 : |d|+(|e|+|f|) < 1 := by simpa [matrix,Fin.sum_univ_succ] using budget 2
  have ad : |d| < 1-a := by linarith [le_abs_self a,abs_nonneg c]
  have fd : |d| < 1-f := by linarith [le_abs_self f,abs_nonneg e]
  have af := mul_pos (show 0 < 1-a-|d| by linarith) (show 0 < 1-f by linarith [abs_nonneg d])
  have df := mul_nonneg (abs_nonneg d) (show 0 ≤ 1-f-|d| by linarith)
  have den : 0 < leafDen a d f := by dsimp [leafDen]; nlinarith [sq_abs d]
  refine ⟨den,?_,?_,?_,?_,?_⟩
  · linarith [le_abs_self c,abs_nonneg g,abs_nonneg e]
  · linarith [le_abs_self e,abs_nonneg c,abs_nonneg g]
  · linarith [le_abs_self g,abs_nonneg c,abs_nonneg e]
  · linarith [le_abs_self d]
  · linarith [le_abs_self d]

theorem coefficient_identities_imply_critical (a c d g e f : ℝ)
    (den : leafDen a d f ≠ 0) (dc : 1-c ≠ 0) (de : 1-e ≠ 0)
    (identities : A0 a c d e f = (1-g)/(1-c) ∧ B0 a c d e f = 0 ∧
      A2 a c d e f = 0 ∧ B2 a c d e f = (1-g)/(1-e)) :
    (1-c)^2 = (1-a)*(1-g) ∧ (1-e)^2 = (1-g)*(1-f) := by
  have left : A0 a c d e f*(1-a)-B0 a c d e f*d = 1-c := by
    unfold A0 B0
    field_simp [den]; dsimp [leafDen]; ring
  have right : -A2 a c d e f*d+B2 a c d e f*(1-f) = 1-e := by
    unfold A2 B2
    field_simp [den]; dsimp [leafDen]; ring
  rw [identities.1,identities.2.1] at left
  rw [identities.2.2.1,identities.2.2.2] at right
  simp only [zero_mul,sub_zero,neg_zero,zero_add] at left right
  rw [div_mul_eq_mul_div] at left right
  have cl := (div_eq_iff dc).mp left
  have cr := (div_eq_iff de).mp right
  constructor <;> nlinarith

theorem path_uniform_rows_unique (M : Matrix (Fin 3) (Fin 3) ℝ)
    (budget : ∀ i, (∑ j, |M i j|) < 1) (rows : M 0 = M 1 ∧ M 1 = M 2)
    (b : Fin 3 → ℝ) : ∃! x, pathProject (M *ᵥ x+b) = x := by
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
    (row_budget_branch_invertible M 1 (by simpa using budget) _)
    (by simpa using constant)
  simpa only [one_smul,pathSelect_is_pathProject] using unique

theorem path_parameters_unique_iff_rows (a c d g e f : ℝ)
    (psd : (matrix a c d g e f).PosSemidef)
    (budget : ∀ i, (∑ j, |matrix a c d g e f i j|) < 1) :
    (matrix a c d g e f 0 = matrix a c d g e f 1 ∧
      matrix a c d g e f 1 = matrix a c d g e f 2) ↔
      ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
        ∃! x, pathProject (matrix a c d g e f *ᵥ x+b) = x := by
  constructor
  · intro rows b _
    exact path_uniform_rows_unique _ budget rows b
  · intro unique
    obtain ⟨den,dc,de,dg,leftMargin,rightMargin⟩ := path_budget_parameters a c d g e f budget
    have identities := unique_implies_coefficient_identities a c d g e f
      den dc de dg leftMargin rightMargin (by
        intro l m r hl hm hr
        apply unique (bias l m r)
        intro i
        fin_cases i <;> simpa [bias] using (by assumption))
    have critical := coefficient_identities_imply_critical a c d g e f
      (ne_of_gt den) (ne_of_gt dc) (ne_of_gt de) identities
    constructor
    · apply psd_critical_pair_equal_rows _ psd budget 0 1
      simpa [matrix] using critical.1
    · apply psd_critical_pair_equal_rows _ psd budget 1 2
      simpa [matrix] using critical.2

theorem path_algebraic_unique_iff (a c d g e f : ℝ)
    (budget : ∀ i, (∑ j, |matrix a c d g e f i j|) < 1) :
    (A0 a c d e f = (1-g)/(1-c) ∧ B0 a c d e f = 0 ∧
      A2 a c d e f = 0 ∧ B2 a c d e f = (1-g)/(1-e)) ↔
      ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
        ∃! x, pathProject (matrix a c d g e f *ᵥ x+b) = x := by
  obtain ⟨den,dc,de,dg,leftMargin,rightMargin⟩ := path_budget_parameters a c d g e f budget
  constructor
  · intro identities b _
    have bias_eq : bias (b 0) (b 1) (b 2) = b := by ext i; fin_cases i <;> rfl
    simpa only [bias_eq] using coefficient_identities_unique a c d g e f
      (ne_of_gt den) dc de dg identities (b 0) (b 1) (b 2)
  · intro unique
    apply unique_implies_coefficient_identities a c d g e f den dc de dg leftMargin rightMargin
    intro l m r hl hm hr
    apply unique (bias l m r)
    intro i
    fin_cases i <;> simpa [bias] using (by assumption)

theorem path_matrix_unique_iff_rows (M : Matrix (Fin 3) (Fin 3) ℝ) (psd : M.PosSemidef)
    (budget : ∀ i, (∑ j, |M i j|) < 1) :
    (M 0 = M 1 ∧ M 1 = M 2) ↔ ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
      ∃! x, pathProject (M *ᵥ x+b) = x := by
  have symmetry (i j : Fin 3) : M j i = M i j := by simpa using psd.isHermitian.apply i j
  have representation : matrix (M 0 0) (M 0 1) (M 0 2) (M 1 1) (M 1 2) (M 2 2) = M := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [matrix,symmetry 0 1,symmetry 0 2,symmetry 1 2]
  have result := path_parameters_unique_iff_rows (M 0 0) (M 0 1) (M 0 2) (M 1 1) (M 1 2) (M 2 2)
    (by simpa only [representation] using psd) (by simpa only [representation] using budget)
  simpa only [representation] using result

theorem path_sorted_unique_iff_rows (M : Matrix (Fin 3) (Fin 3) ℝ) (psd : M.PosSemidef)
    (budget : ∀ i, (∑ j, |M i j|) < 1) :
    (M 0 = M 1 ∧ M 1 = M 2) ↔ ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
      ∃! x, retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (M *ᵥ x+b))
        (M *ᵥ x+b) = x := by
  simpa only [sorted_path_scan,pathSelect_is_pathProject] using path_matrix_unique_iff_rows M psd budget

theorem path_indefinite_unique (b : Fin 3 → ℝ) :
    ∃! x, pathProject (matrix (-1/80) (1/10) (9/80) (1/5) (1/10) (-1/80) *ᵥ x+b) = x := by
  have bias_eq : bias (b 0) (b 1) (b 2) = b := by ext i; fin_cases i <;> rfl
  simpa only [bias_eq] using coefficient_identities_unique (-1/80) (1/10) (9/80) (1/5) (1/10) (-1/80)
    (by norm_num [leafDen]) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num [A0,B0,A2,B2,leafDen]) (b 0) (b 1) (b 2)

theorem path_sorted_unique_iff_constant (M : Matrix (Fin 3) (Fin 3) ℝ) (psd : M.PosSemidef)
    (budget : ∀ i, (∑ j, |M i j|) < 1) :
    (∃ k : ℝ, 0 ≤ k ∧ 3*k < 1 ∧ ∀ i j, M i j = k) ↔
      ∀ b : Fin 3 → ℝ, (∀ i, 0 < b i) →
        ∃! x, retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (M *ᵥ x+b))
          (M *ᵥ x+b) = x := by
  constructor
  · rintro ⟨k,_,_,constant⟩
    apply (path_sorted_unique_iff_rows M psd budget).mp
    constructor <;> ext j <;> simp only [constant]
  · intro unique
    have rows := (path_sorted_unique_iff_rows M psd budget).mpr unique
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
    have total : (∑ j, |M 0 j|) = 3*M 0 0 := by
      simp [constant,abs_of_nonneg diag]
    have row := budget 0
    rwa [total] at row

theorem path_indefinite_counterexample :
    ∃ M : Matrix (Fin 3) (Fin 3) ℝ,
      (∀ i, (∑ j, |M i j|) < 1) ∧ ¬ M.PosSemidef ∧ M 0 ≠ M 1 ∧
      ∀ b : Fin 3 → ℝ, ∃! x,
        retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (M *ᵥ x+b)) (M *ᵥ x+b) = x := by
  let M := matrix (-1/80) (1/10) (9/80) (1/5) (1/10) (-1/80)
  refine ⟨M,?_,?_,?_,?_⟩
  · intro i
    fin_cases i <;> norm_num [M,matrix,Fin.sum_univ_succ]
  · intro psd
    have diag : 0 ≤ M 0 0 := psd.diag_nonneg
    norm_num [M,matrix] at diag
  · intro same
    have entry := congrFun same 0
    norm_num [M,matrix] at entry
  · intro b
    simpa only [sorted_path_scan,pathSelect_is_pathProject] using path_indefinite_unique b

theorem positive_indefinite_counterexample :
    ∃ M : Matrix (Fin 3) (Fin 3) ℝ,
      (∀ i j, 0 < M i j) ∧ (∀ i, (∑ j, |M i j|) < 1) ∧
      ¬ M.PosSemidef ∧ M 0 ≠ M 1 ∧
      ∀ b : Fin 3 → ℝ, ∃! x,
        retain (ZcvidGreedyScoreWall.sortedScan pathFeasible [0,1,2] (M *ᵥ x+b)) (M *ᵥ x+b) = x := by
  let M := matrix (13/45) (1/5) (8/45) (1/10) (1/5) (13/45)
  refine ⟨M,?_,?_,?_,?_,?_⟩
  · intro i j
    fin_cases i <;> fin_cases j <;> norm_num [M,matrix]
  · intro i
    fin_cases i <;> norm_num [M,matrix,Fin.sum_univ_succ]
  · intro psd
    have nonnegative := psd.dotProduct_mulVec_nonneg (![1,-2,0] : Fin 3 → ℝ)
    norm_num [M,matrix,mulVec,dotProduct,Fin.sum_univ_succ] at nonnegative
  · intro same
    have entry := congrFun same 0
    norm_num [M,matrix] at entry
  · intro b
    have bias_eq : bias (b 0) (b 1) (b 2) = b := by ext i; fin_cases i <;> rfl
    have result := coefficient_identities_unique (13/45) (1/5) (8/45) (1/10) (1/5) (13/45)
      (by norm_num [leafDen]) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num [A0,B0,A2,B2,leafDen]) (b 0) (b 1) (b 2)
    simpa only [sorted_path_scan,pathSelect_is_pathProject,bias_eq] using result

#print axioms psd_critical_pair_equal_rows
#print axioms path_parameters_unique_iff_rows
#print axioms path_algebraic_unique_iff
#print axioms path_sorted_unique_iff_rows
#print axioms path_indefinite_unique
#print axioms path_sorted_unique_iff_constant
#print axioms path_indefinite_counterexample
#print axioms positive_indefinite_counterexample
end
end ZcvidPathMatrixUniqueness
