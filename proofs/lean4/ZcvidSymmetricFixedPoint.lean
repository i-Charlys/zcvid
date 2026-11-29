import Std

namespace ZcvidSymmetricFixedPoint

def edgeFixed (l r yl yr : Rat) : Prop :=
  (yr ≤ yl ∧ l = yl ∧ r = 0) ∨ (yl < yr ∧ l = 0 ∧ r = yr)

/-- Variable with bounded nonnegative feedback from clause vertices. -/
theorem variable_left (l feedback other : Rat)
    (eqn : l = 7 + l / 8 + feedback) (hp : 0 ≤ feedback) (ho : other < 1) :
    edgeFixed l 0 (7 + l / 8 + feedback) (7 + other) := by
  unfold edgeFixed
  left
  grind

theorem variable_right (r feedback other : Rat)
    (eqn : r = 7 + r / 8 + feedback) (hp : 0 ≤ feedback) (ho : other < 1) :
    edgeFixed 0 r (7 + other) (7 + r / 8 + feedback) := by
  unfold edgeFixed
  right
  grind

theorem active_variable_lower (x f : Rat)
    (h : x = 7 + x / 8 + f) (hf : 0 ≤ f) : 8 ≤ x := by grind

/-- Scale-independent margin. Branch inversion supplies nonnegativity. -/
theorem scaled_variable_margin (d x f other : Rat)
    (hd : 0 ≤ d) (hx : 7 ≤ x) (hf : 0 ≤ f)
    (eqn : x = 7 + d*x + f) (ho : other < 7*d) : 7 + other < x := by
  have hm := Rat.mul_nonneg hd (show 0 ≤ x-7 by grind)
  grind

/-- Symmetric internal coupling c, present in BOTH directions. -/
def clauseFixed (c k l r : Rat) := edgeFixed l r (7 + c*r) (7 + k + c*l)

theorem clause_impossible (c l r : Rat) (hc : 0 < c) :
    ¬ clauseFixed c 0 l r := by
  unfold clauseFixed edgeFixed
  have h7 : 0 < c * 7 := Rat.mul_pos hc (by decide)
  intro h
  rcases h with ⟨h,hl,rfl⟩ | ⟨h,rfl,hr⟩
  all_goals simp_all
  all_goals grind

theorem clause_sound (c k l r : Rat) (hc : 0 < c) (hk : 0 ≤ k)
    (h : clauseFixed c k l r) : l = 0 ∧ r = 7 + k ∧ 0 < k := by
  unfold clauseFixed edgeFixed at h
  have h7 : 0 < c * 7 := Rat.mul_pos hc (by decide)
  rcases h with ⟨h,hl,rfl⟩ | ⟨h,rfl,hr⟩
  · simp_all; grind
  · simp_all
    have hrpos : 0 < 7 + k := by grind
    have hm := Rat.mul_pos hc hrpos
    grind

theorem clause_complete (c k r : Rat) (eqn : r = 7 + k)
    (margin : c*r < k) : clauseFixed c k 0 r := by
  unfold clauseFixed edgeFixed
  right
  grind

/-- The symmetric two-vertex contraction can have no fixed point. -/
theorem small_symmetric_no_fixed (c l r : Rat) (hc : 0 < c) :
    ¬ edgeFixed l r (1 + c*r) (1 + c*l) := by
  unfold edgeFixed
  intro h
  rcases h with ⟨h,hl,rfl⟩ | ⟨h,rfl,hr⟩
  all_goals simp_all
  all_goals grind

/-- A strictly positive spectral shift does not repair the example if
    the conflict coupling exceeds the diagonal. -/
theorem diagonal_threshold (d c l r : Rat)
    (hd : d < 1) (hc : d < c) :
    ¬ edgeFixed l r (1+d*l+c*r) (1+c*l+d*r) := by
  unfold edgeFixed
  intro h
  have positive (x : Rat) (hx : x = 1 + d*x) : 0 < x := by
    have hp : 0 < (1-d)*x := by grind
    have hd' : 0 < 1-d := by grind
    exact (Rat.mul_pos_iff_of_pos_left hd').mp hp
  rcases h with ⟨h,hl,rfl⟩ | ⟨h,rfl,hr⟩
  · simp only [Rat.mul_zero, Rat.add_zero] at h hl
    have hp := positive l hl
    have hm := Rat.mul_lt_mul_of_pos_right hc hp
    grind
  · simp only [Rat.mul_zero, Rat.add_zero] at h hr
    have hp := positive r hr
    have hm := Rat.mul_lt_mul_of_pos_right hc hp
    grind

/-- Equal-amplitude exchange at a constrained quadratic minimum.
    For a PSD M, applying its quadratic form to e_i-e_j gives diag.
    delta is E(x + a(e_j-e_i)) - E(x), using stationarity y_i=a. -/
theorem energy_exchange (a y di dj c delta : Rat)
    (ha : 0 < a) (diag : 2*c ≤ di+dj)
    (formula : delta = a*(a-y) + a*a*(2*c-di-dj)/2)
    (minimal : 0 ≤ delta) : y ≤ a := by
  have hsquare := Rat.mul_pos ha ha
  have correction := Rat.mul_nonneg (show 0 ≤ a*a by grind)
    (show 0 ≤ di+dj-2*c by grind)
  apply Classical.byContradiction
  intro h
  have hy : 0 < y-a := by grind
  have strict := Rat.mul_pos ha hy
  grind

#print axioms variable_left
#print axioms variable_right
#print axioms clause_sound
#print axioms clause_complete
#print axioms diagonal_threshold
#print axioms energy_exchange

/-- Rank-one PSD example on the path A-B-C.
    u=(1/5,3/10,1/5), M=u*u^T, b=(1,24/25,1).
    t=u^T*x. By symmetry the greedy mask is either {A,C} or {B}.
    The two implications below express exact branch self-consistency. -/
theorem psd_path_no_branch (t : Rat) :
    ¬ ((t = (2/5 : Rat) + (2/25 : Rat)*t ∧
          (24/25 : Rat) + (3/10 : Rat)*t ≤ 1 + (1/5 : Rat)*t) ∨
       (t = (36/125 : Rat) + (9/100 : Rat)*t ∧
          1 + (1/5 : Rat)*t < (24/25 : Rat) + (3/10 : Rat)*t)) := by
  grind

#print axioms psd_path_no_branch

/-- Generic endpoint branch of the regularized PSD path. den=23/25-delta,
    loss=22/25, e=1+literal signal. -/
theorem endpoint_reject (s e f den loss : Rat) (hd : 0 < den)
    (eqn : den*s = e) (bad : loss*e < den*f) :
    ¬ f ≤ loss*s := by
  intro h
  have hm := Rat.mul_le_mul_of_nonneg_left h (show 0 ≤ den by grind)
  have rearrange : den*(loss*s) = loss*e := by
    rw [← Rat.mul_assoc, Rat.mul_comm den loss, Rat.mul_assoc, eqn]
  rw [rearrange] at hm
  grind

theorem endpoint_accept (s e f den loss : Rat) (hd : 0 < den)
    (eqn : den*s = e) (good : den*f < loss*e) : f < loss*s := by
  apply (Rat.mul_lt_mul_left (a := f) (b := loss*s) hd).mp
  rw [← Rat.mul_assoc, Rat.mul_comm den loss, Rat.mul_assoc, eqn]
  exact good

/-- Center branch. den=91/100-delta, loss=47/50. -/
theorem center_reject (s e f den loss : Rat) (hd : 0 < den)
    (eqn : den*s = f) (bad : loss*f ≤ den*e) :
    ¬ e < loss*s := by
  intro h
  have hm := Rat.mul_lt_mul_of_pos_left h hd
  have rearrange : den*(loss*s) = loss*f := by
    rw [← Rat.mul_assoc, Rat.mul_comm den loss, Rat.mul_assoc, eqn]
  rw [rearrange] at hm
  grind

#print axioms endpoint_reject
#print axioms endpoint_accept
#print axioms center_reject

structure Triple where
  a : Rat
  b : Rat
  c : Rat
  deriving DecidableEq

def pathSignal (x : Triple) : Rat := x.a/5 + 3*x.b/10 + x.c/5

/-- Exact greedy output on A-B-C, priority A before B before C.
    One endpoint preceding B forces selection of both endpoints. -/
def pathProject (a b c : Rat) : Triple :=
  if b ≤ a ∨ b < c then ⟨a,0,c⟩ else ⟨0,b,0⟩

/-- Full three-coordinate update for the explicit rank-one example. -/
def psdPathMap (x : Triple) : Triple :=
  let t := pathSignal x
  pathProject (1+t/5) (24/25+3*t/10) (1+t/5)

theorem psd_path_no_fixed (x : Triple) : psdPathMap x ≠ x := by
  intro h
  cases x with
  | mk a b c =>
    unfold psdPathMap pathProject pathSignal at h
    dsimp only at h
    split at h
    all_goals
      have ha := congrArg Triple.a h
      have hb := congrArg Triple.b h
      have hc := congrArg Triple.c h
      simp only at ha hb hc
      grind

#print axioms psd_path_no_fixed
end ZcvidSymmetricFixedPoint
