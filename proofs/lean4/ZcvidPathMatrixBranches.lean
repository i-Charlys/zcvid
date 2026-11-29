import ZcvidGraphMatrixUniqueness
import ZcvidPathPhase

namespace ZcvidPathMatrixBranches
open Matrix ZcvidRealFixedPoint ZcvidPathPhase
noncomputable section

def matrix (a c d g e f : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![a,c,d; c,g,e; d,e,f]
def leafDen (a d f : ℝ) : ℝ := (1-a)*(1-f)-d^2
def leaf0 (a d f l r : ℝ) : ℝ := ((1-f)*l+d*r)/leafDen a d f
def leaf2 (a d f l r : ℝ) : ℝ := (d*l+(1-a)*r)/leafDen a d f
def leafPoint (a d f l r : ℝ) : Fin 3 → ℝ := ![leaf0 a d f l r,0,leaf2 a d f l r]
def centerPoint (g m : ℝ) : Fin 3 → ℝ := ![0,m/(1-g),0]
def L0 (a c d e f l r : ℝ) : ℝ := (1-c)*leaf0 a d f l r-e*leaf2 a d f l r
def L2 (a c d e f l r : ℝ) : ℝ := -c*leaf0 a d f l r+(1-e)*leaf2 a d f l r
def leafValid (a c d e f l m r : ℝ) : Prop :=
  m ≤ L0 a c d e f l r ∨ m < L2 a c d e f l r
def centerValid (c g e l m r : ℝ) : Prop :=
  (1-g)/(1-c)*l < m ∧ (1-g)/(1-e)*r ≤ m

theorem leafPoint_scores (a c d g e f l m r : ℝ) (den : leafDen a d f ≠ 0) :
    matrix a c d g e f *ᵥ leafPoint a d f l r+bias l m r =
      ![leaf0 a d f l r,c*leaf0 a d f l r+e*leaf2 a d f l r+m,leaf2 a d f l r] := by
  ext i
  fin_cases i <;> simp [matrix,leafPoint,bias,mul_comm]
  all_goals
    unfold leaf0 leaf2
    field_simp [den]; dsimp [leafDen]; ring

theorem centerPoint_scores (a c d g e f l m r : ℝ) (den : 1-g ≠ 0) :
    matrix a c d g e f *ᵥ centerPoint g m+bias l m r =
      ![c*(m/(1-g))+l,m/(1-g),e*(m/(1-g))+r] := by
  ext i
  fin_cases i <;> simp [matrix,centerPoint,bias,mul_comm]
  field_simp [den]; ring

theorem solve_leaf (a d f l r x z : ℝ) (den : leafDen a d f ≠ 0)
    (left : a*x+d*z+l = x) (right : d*x+f*z+r = z) :
    x = leaf0 a d f l r ∧ z = leaf2 a d f l r := by
  constructor
  · apply (eq_div_iff den).mpr
    have one := congrArg (fun v : ℝ => (1-f)*v) left
    have two := congrArg (fun v : ℝ => d*v) right
    dsimp [leafDen]
    nlinarith
  · apply (eq_div_iff den).mpr
    have one := congrArg (fun v : ℝ => d*v) left
    have two := congrArg (fun v : ℝ => (1-a)*v) right
    dsimp [leafDen]
    nlinarith

theorem center_compare_lt (c g l m : ℝ) (dc : 0 < 1-c) (dg : 0 < 1-g) :
    c*(m/(1-g))+l < m/(1-g) ↔ (1-g)/(1-c)*l < m := by
  have difference : m/(1-g)-c*(m/(1-g)) = (1-c)*m/(1-g) := by ring
  have first : c*(m/(1-g))+l < m/(1-g) ↔ l < (1-c)*m/(1-g) := by
    rw [← difference]
    constructor <;> intro h <;> linarith
  rw [first,lt_div_iff₀ dg,div_mul_eq_mul_div,div_lt_iff₀ dc]
  constructor <;> intro h <;> nlinarith

theorem center_compare_le (c g l m : ℝ) (dc : 0 < 1-c) (dg : 0 < 1-g) :
    c*(m/(1-g))+l ≤ m/(1-g) ↔ (1-g)/(1-c)*l ≤ m := by
  have difference : m/(1-g)-c*(m/(1-g)) = (1-c)*m/(1-g) := by ring
  have first : c*(m/(1-g))+l ≤ m/(1-g) ↔ l ≤ (1-c)*m/(1-g) := by
    rw [← difference]
    constructor <;> intro h <;> linarith
  rw [first,le_div_iff₀ dg,div_mul_eq_mul_div,div_le_iff₀ dc]
  constructor <;> intro h <;> nlinarith

theorem leaf_valid_fixed (a c d g e f l m r : ℝ) (den : leafDen a d f ≠ 0)
    (valid : leafValid a c d e f l m r) :
    pathProject (matrix a c d g e f *ᵥ leafPoint a d f l r+bias l m r) = leafPoint a d f l r := by
  rw [leafPoint_scores a c d g e f l m r den]
  have selected : c*leaf0 a d f l r+e*leaf2 a d f l r+m ≤ leaf0 a d f l r ∨
      c*leaf0 a d f l r+e*leaf2 a d f l r+m < leaf2 a d f l r := by
    rcases valid with left | right
    · left; dsimp [L0] at left; linarith
    · right; dsimp [L2] at right; linarith
  simp [pathProject,leafPoint,selected]

theorem center_valid_fixed (a c d g e f l m r : ℝ)
    (dc : 0 < 1-c) (de : 0 < 1-e) (dg : 0 < 1-g)
    (valid : centerValid c g e l m r) :
    pathProject (matrix a c d g e f *ᵥ centerPoint g m+bias l m r) = centerPoint g m := by
  rw [centerPoint_scores a c d g e f l m r (ne_of_gt dg)]
  have selected : ¬ (m/(1-g) ≤ c*(m/(1-g))+l ∨ m/(1-g) < e*(m/(1-g))+r) := by
    refine not_or.mpr ⟨?_,?_⟩
    · exact not_le_of_gt ((center_compare_lt c g l m dc dg).mpr valid.1)
    · exact not_lt_of_ge ((center_compare_le e g r m de dg).mpr valid.2)
  simp [pathProject,centerPoint,selected]

theorem fixed_iff_branches (a c d g e f l m r : ℝ)
    (den : leafDen a d f ≠ 0) (dc : 0 < 1-c) (de : 0 < 1-e) (dg : 0 < 1-g)
    (x : Fin 3 → ℝ) :
    pathProject (matrix a c d g e f *ᵥ x+bias l m r) = x ↔
      (leafValid a c d e f l m r ∧ x = leafPoint a d f l r) ∨
      (centerValid c g e l m r ∧ x = centerPoint g m) := by
  constructor
  · intro fixed
    unfold pathProject at fixed
    split_ifs at fixed with side
    · have x1 : x 1 = 0 := by simpa using (congrFun fixed 1).symm
      have eq0 := congrFun fixed 0
      have eq2 := congrFun fixed 2
      simp [matrix,bias] at eq0 eq2
      change a*x 0+(c*x 1+d*x 2)+l = x 0 at eq0
      change d*x 0+(e*x 1+f*x 2)+r = x 2 at eq2
      rw [x1] at eq0 eq2
      have solved := solve_leaf a d f l r (x 0) (x 2) den (by nlinarith) (by nlinarith)
      have point : x = leafPoint a d f l r := by
        ext i
        fin_cases i <;> simp [leafPoint,x1,solved.1,solved.2]
      refine Or.inl ⟨?_,point⟩
      rw [point,leafPoint_scores a c d g e f l m r den] at side
      change c*leaf0 a d f l r+e*leaf2 a d f l r+m ≤ leaf0 a d f l r ∨
        c*leaf0 a d f l r+e*leaf2 a d f l r+m < leaf2 a d f l r at side
      rcases side with left | right
      · left; dsimp [L0]; linarith
      · right; dsimp [L2]; linarith
    · have x0 : x 0 = 0 := by simpa using (congrFun fixed 0).symm
      have x2 : x 2 = 0 := by simpa using (congrFun fixed 2).symm
      have eq1 := congrFun fixed 1
      simp [matrix,bias] at eq1
      change c*x 0+(g*x 1+e*x 2)+m = x 1 at eq1
      rw [x0,x2] at eq1
      have x1 : x 1 = m/(1-g) := (eq_div_iff (ne_of_gt dg)).mpr (by nlinarith)
      have point : x = centerPoint g m := by
        ext i
        fin_cases i <;> simp [centerPoint,x0,x1,x2]
      refine Or.inr ⟨?_,point⟩
      rw [point,centerPoint_scores a c d g e f l m r (ne_of_gt dg)] at side
      change ¬ (m/(1-g) ≤ c*(m/(1-g))+l ∨ m/(1-g) < e*(m/(1-g))+r) at side
      have both := not_or.mp side
      exact ⟨(center_compare_lt c g l m dc dg).mp (lt_of_not_ge both.1),
        (center_compare_le e g r m de dg).mp (le_of_not_gt both.2)⟩
  · rintro (⟨valid,rfl⟩ | ⟨valid,rfl⟩)
    · exact leaf_valid_fixed a c d g e f l m r den valid
    · exact center_valid_fixed a c d g e f l m r dc de dg valid

#print axioms solve_leaf
#print axioms leaf_valid_fixed
#print axioms center_valid_fixed
#print axioms fixed_iff_branches
end
end ZcvidPathMatrixBranches
