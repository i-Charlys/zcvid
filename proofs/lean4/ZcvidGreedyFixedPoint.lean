import Std

namespace ZcvidGreedyFixedPoint

/-- Branch equation on a single edge, giving priority to the left on ties. -/
def edgeFixed (l r yl yr : Rat) : Prop :=
  (yr ≤ yl ∧ l = yl ∧ r = 0) ∨ (yl < yr ∧ l = 0 ∧ r = yr)

def variableFixed (l r : Rat) := edgeFixed l r (7 + l / 8) (7 + r / 8)

theorem variable_iff (l r : Rat) :
    variableFixed l r ↔ (l = 8 ∧ r = 0) ∨ (l = 0 ∧ r = 8) := by
  unfold variableFixed edgeFixed
  constructor
  · rintro (⟨_, h, rfl⟩ | ⟨_, rfl, h⟩)
    · left; constructor
      · grind
      · rfl
    · right; constructor
      · rfl
      · grind
  · rintro (⟨rfl,rfl⟩ | ⟨rfl,rfl⟩) <;> grind

/-- k is the sum of active literal amplitudes divided by eight. -/
def clauseFixed (k l r : Rat) := edgeFixed l r 7 (7 + k + l / 8)

theorem clause_iff (k l r : Rat) (hk : 0 ≤ k) :
    clauseFixed k l r ↔ 0 < k ∧ l = 0 ∧ r = 7 + k := by
  unfold clauseFixed edgeFixed
  grind

abbrev Pair := Rat × Rat
abbrev Literal (n : Nat) := Fin n × Bool

def amplitude (x : Fin n → Pair) (lit : Literal n) : Rat :=
  if lit.2 then (x lit.1).2 else (x lit.1).1

def signal (x : Fin n → Pair) (c : List (Literal n)) : Rat :=
  (c.map (fun lit => amplitude x lit / 8)).sum

def encode (a : Fin n → Bool) (i : Fin n) : Pair :=
  if a i then (0,8) else (8,0)

theorem signal_spec (a : Fin n → Bool) (c : List (Literal n)) :
    0 ≤ signal (encode a) c ∧
    (0 < signal (encode a) c ↔ ∃ lit ∈ c, a lit.1 = lit.2) := by
  induction c with
  | nil => simp [signal]
  | cons lit tail ih =>
    obtain ⟨i,b⟩ := lit
    cases b <;> cases h : a i <;>
      simp [signal, amplitude, encode, h] at ih ⊢ <;> grind

def networkFixed (cs : Fin m → List (Literal n)) (x : Fin n → Pair)
    (z : Fin m → Pair) : Prop :=
  (∀ i, variableFixed (x i).1 (x i).2) ∧
  ∀ j, clauseFixed (signal x (cs j)) (z j).1 (z j).2

theorem reduction (cs : Fin m → List (Literal n)) :
    (∃ x z, networkFixed cs x z) ↔
    ∃ a : Fin n → Bool, ∀ j, ∃ lit ∈ cs j, a lit.1 = lit.2 := by
  constructor
  · rintro ⟨x,z,hv,hc⟩
    let a := fun i => decide ((x i).1 = 0)
    have hx : x = encode a := by
      funext i
      rcases (variable_iff ..).mp (hv i) with h | h <;>
        apply Prod.ext <;> simp [encode,a,h.1,h.2]
    rw [hx] at hc
    exact ⟨a, fun j => (signal_spec a _).2.mp
      ((clause_iff _ _ _ (signal_spec a _).1).mp (hc j)).1⟩
  · rintro ⟨a,ha⟩
    refine ⟨encode a, fun j => (0, 7 + signal (encode a) (cs j)), ?_, ?_⟩
    · intro i
      apply (variable_iff ..).mpr
      cases h : a i <;> simp [encode,h]
    · intro j
      exact (clause_iff _ _ _ (signal_spec a _).1).mpr
        ⟨(signal_spec a _).2.mpr (ha j),rfl,rfl⟩

#print axioms reduction
end ZcvidGreedyFixedPoint
