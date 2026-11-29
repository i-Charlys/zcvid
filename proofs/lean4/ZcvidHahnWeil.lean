/-
  ZcvidHahnWeil.lean — Machine-Checked Formal Proofs in Pure Lean 4 Core
  (0 sorry, 0 Mathlib dependencies, 0 custom axioms):

  Formalizes the Causal Hahn-Weil Algebra & Sub-32x32 Weil Tiling foundations:
  1. Causal Ghost Semiring (`CausalScalar`): proves commutativity, strict
     associativity (preserved even when signed amplitudes cancel to 0),
     and left-distributivity of `mulCausal` over `addCausal`.
  2. Pareto-Weil Dominance Ideal Preservation (`pareto_dom_mul_preserved`):
     if `σ1 ⊆ σ2`, any Weil branch `σw` that annihilates `σ1` annihilates `σ2`,
     and whenever both survive, `(σw ∪ σ1) ⊆ (σw ∪ σ2)`.
  3. Hahn-Cantor Order Isomorphism (`hahn_cantor_strict_mono`): proves that
     the greedy subset valuation `∑_{j ∈ S} 2^j` strictly preserves greedy
     priority order (`S1 ≻_greedy S2 → Ψ(S2) < Ψ(S1)`).
  4. Weil Exact Disjoint Cover (`weil_disjoint_cover_card`, `popcount_full_iff`):
     proves that disjoint tile blocks sum their cell counts and reaching count
     `n` guarantees every cell of the `4x4` grid is covered strictly once.
-/

namespace ZcvidHahnWeil

-- ============================================================================
-- 1. Causal Hahn-Weil Semiring with Causal Ghost Axiom
-- ============================================================================

inductive CausalScalar where
  | zero : CausalScalar
  | live (val eta : Nat) (amp : Int) : CausalScalar
  deriving DecidableEq, Repr

def addLive (va ea : Nat) (aa : Int) (vb eb : Nat) (ab : Int) : CausalScalar :=
  if vb < va then .live va ea aa
  else if va < vb then .live vb eb ab
  else if ea < eb then .live va ea aa
  else if eb < ea then .live vb eb ab
  else .live va ea (aa + ab) -- Causal Ghost preserved even when aa + ab = 0!

def addCausal : CausalScalar → CausalScalar → CausalScalar
  | .zero, b => b
  | a, .zero => a
  | .live va ea aa, .live vb eb ab => addLive va ea aa vb eb ab

def mulCausal : CausalScalar → CausalScalar → CausalScalar
  | .zero, _ => .zero
  | _, .zero => .zero
  | .live va ea aa, .live vb eb ab => .live (va + vb) (ea + eb) (aa * ab)

theorem addCausal_zero (a : CausalScalar) : addCausal a .zero = a := by
  cases a <;> rfl

theorem addLive_comm (va ea : Nat) (aa : Int) (vb eb : Nat) (ab : Int) :
    addLive va ea aa vb eb ab = addLive vb eb ab va ea aa := by
  unfold addLive
  by_cases h1 : vb < va
  · have h2 : ¬(va < vb) := by omega
    simp [h1, h2]
  · by_cases h2 : va < vb
    · simp [h1, h2]
    · have hv : va = vb := by omega
      subst hv
      by_cases e1 : ea < eb
      · have e2 : ¬(eb < ea) := by omega
        simp [h1, e1, e2]
      · by_cases e2 : eb < ea
        · simp [h1, e1, e2]
        · have he : ea = eb := by omega
          subst he
          simp [h1, e1, Int.add_comm]

theorem addCausal_comm (a b : CausalScalar) :
    addCausal a b = addCausal b a := by
  cases a with
  | zero => exact (addCausal_zero b).symm
  | live va ea aa =>
    cases b with
    | zero => rfl
    | live vb eb ab => exact addLive_comm va ea aa vb eb ab

private theorem addCausal_live_right_assoc (va ea : Nat) (aa : Int) (vb eb : Nat) (ab : Int)
    (vc ec : Nat) (ac : Int) :
    addCausal (addLive va ea aa vb eb ab) (.live vc ec ac) =
    addCausal (.live va ea aa) (addLive vb eb ab vc ec ac) := by
  unfold addLive
  by_cases hv1 : vb < va <;> by_cases hv2 : va < vb <;>
  by_cases hv3 : vc < vb <;> by_cases hv4 : vb < vc
  all_goals try omega
  all_goals
    by_cases hv5 : vc < va <;> by_cases hv6 : va < vc <;>
    by_cases he1 : ea < eb <;> by_cases he2 : eb < ea <;>
    by_cases he3 : eb < ec <;> by_cases he4 : ec < eb <;>
    by_cases he5 : ea < ec <;> by_cases he6 : ec < ea
    all_goals try omega
    all_goals
      simp only [hv1, hv2, hv3, hv4, hv5, hv6, he1, he2, he3, he4, he5, he6,
                 ↓reduceIte, addCausal, addLive]
    all_goals
      try rfl
      try (simp [Int.add_assoc])

theorem addCausal_assoc (a b c : CausalScalar) :
    addCausal (addCausal a b) c = addCausal a (addCausal b c) := by
  cases a with
  | zero => rfl
  | live va ea aa =>
    cases b with
    | zero => rfl
    | live vb eb ab =>
      cases c with
      | zero => exact addCausal_zero (addCausal (.live va ea aa) (.live vb eb ab))
      | live vc ec ac =>
        exact addCausal_live_right_assoc va ea aa vb eb ab vc ec ac

theorem mulCausal_left_distrib (w a b : CausalScalar) :
    mulCausal w (addCausal a b) = addCausal (mulCausal w a) (mulCausal w b) := by
  cases w with
  | zero =>
    have h0 : addCausal .zero .zero = .zero := rfl
    simp [mulCausal, h0]
  | live vw ew aw =>
    cases a with
    | zero => simp [mulCausal, addCausal]
    | live va ea aa =>
      cases b with
      | zero => simp only [mulCausal, addCausal_zero]
      | live vb eb ab =>
        simp only [addCausal, mulCausal, addLive]
        by_cases hv1 : vb < va
        · have hw1 : vw + vb < vw + va := by omega
          simp [hv1, hw1]
        · by_cases hv2 : va < vb
          · have hw1 : ¬(vw + vb < vw + va) := by omega
            have hw2 : vw + va < vw + vb := by omega
            simp [hv1, hv2, hw1, hw2]
          · have hv : va = vb := by omega
            subst hv
            have hw1 : ¬(vw + va < vw + va) := by omega
            by_cases he1 : ea < eb
            · have he2 : ¬(eb < ea) := by omega
              have hew1 : ew + ea < ew + eb := by omega
              simp [hv1, hw1, he1, hew1]
            · by_cases he2 : eb < ea
              · have hew1 : ¬(ew + ea < ew + eb) := by omega
                have hew2 : ew + eb < ew + ea := by omega
                simp [hv1, hw1, he1, he2, hew1, hew2]
              · have he : ea = eb := by omega
                subst he
                have hew1 : ¬(ew + ea < ew + ea) := by omega
                simp [hv1, hw1, he1, hew1, Int.mul_add]

-- ============================================================================
-- 2. Pareto-Weil Dominance Ideal Preservation
-- ============================================================================

def sigSubset {m : Nat} (s1 s2 : Fin m → Bool) : Prop :=
  ∀ i, s1 i = true → s2 i = true

def sigUnion {m : Nat} (s1 s2 : Fin m → Bool) : Fin m → Bool :=
  fun i => s1 i || s2 i

def sigDisjoint {m : Nat} (s1 s2 : Fin m → Bool) : Prop :=
  ∀ i, !(s1 i && s2 i) = true

theorem pareto_dom_mul_preserved {m : Nat} (s1 s2 sw : Fin m → Bool)
    (hsub : sigSubset s1 s2) :
    (sigDisjoint sw s2 → sigDisjoint sw s1) ∧
    sigSubset (sigUnion sw s1) (sigUnion sw s2) := by
  constructor
  · intro hdisj i
    have h2 := hdisj i
    cases hw : sw i <;> cases h1 : s1 i <;> simp_all
    have hs2 := hsub i h1
    rw [hs2] at h2
    simp at h2
  · intro i hu
    simp only [sigUnion, Bool.or_eq_true] at hu ⊢
    cases hu with
    | inl h => exact Or.inl h
    | inr h => exact Or.inr (hsub i h)

-- ============================================================================
-- 3. Hahn-Cantor Order Isomorphism (Bitset Power-of-2 Dominance)
-- ============================================================================

def hahnCantorVal : Nat → (Nat → Bool) → Nat
  | 0, _ => 0
  | n + 1, s => hahnCantorVal n s + (if s n then 2 ^ n else 0)

theorem hahnCantorVal_le_all_ones (n : Nat) (s : Nat → Bool) :
    hahnCantorVal n s ≤ hahnCantorVal n (fun _ => true) := by
  induction n with
  | zero => simp [hahnCantorVal]
  | succ k ih =>
    cases hsk : s k <;> simp [hahnCantorVal, hsk]
    · exact Nat.le_trans ih (Nat.le_add_right _ _)
    · exact ih

theorem geom_sum_lt (n : Nat) :
    hahnCantorVal n (fun _ => true) < 2 ^ n := by
  induction n with
  | zero => simp [hahnCantorVal]
  | succ k ih =>
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
      rw [Nat.pow_succ, Nat.mul_two]
    simp only [hahnCantorVal, ↓reduceIte]
    omega

theorem hahnCantorVal_agree_above (lo hi : Nat) (s1 s2 : Nat → Bool)
    (hle : lo ≤ hi)
    (hagree : ∀ j, lo ≤ j → j < hi → s1 j = s2 j) :
    hahnCantorVal hi s1 - hahnCantorVal lo s1 =
    hahnCantorVal hi s2 - hahnCantorVal lo s2 ∧
    hahnCantorVal lo s1 ≤ hahnCantorVal hi s1 ∧
    hahnCantorVal lo s2 ≤ hahnCantorVal hi s2 := by
  induction hi with
  | zero =>
    have : lo = 0 := by omega
    subst this
    simp [hahnCantorVal]
  | succ m ih =>
    by_cases hlt : lo = m + 1
    · subst hlt
      simp
    · have hle' : lo ≤ m := by omega
      have ha' : ∀ j, lo ≤ j → j < m → s1 j = s2 j := fun j hj1 hj2 => hagree j hj1 (by omega)
      have ⟨hdiff, h1, h2⟩ := ih hle' ha'
      have hm : s1 m = s2 m := hagree m hle' (by omega)
      simp [hahnCantorVal, hm]
      omega

theorem hahn_cantor_strict_mono (n k : Nat) (s1 s2 : Nat → Bool)
    (hk : k < n)
    (hs1 : s1 k = true) (hs2 : s2 k = false)
    (hagree : ∀ j, k < j → j < n → s1 j = s2 j) :
    hahnCantorVal n s2 < hahnCantorVal n s1 := by
  have ⟨hdiff, hle1, hle2⟩ :=
    hahnCantorVal_agree_above (k + 1) n s1 s2 hk (fun j hj1 hj2 => hagree j (by omega) hj2)
  have h1k : hahnCantorVal (k + 1) s1 = hahnCantorVal k s1 + 2 ^ k := by
    simp [hahnCantorVal, hs1]
  have h2k : hahnCantorVal (k + 1) s2 = hahnCantorVal k s2 := by
    simp [hahnCantorVal, hs2]
  have hbound : hahnCantorVal k s2 < 2 ^ k :=
    Nat.lt_of_le_of_lt (hahnCantorVal_le_all_ones k s2) (geom_sum_lt k)
  omega

-- ============================================================================
-- 4. Weil Exact Disjoint Cover Conservation on a Grid of n Cells (e.g. n = 16)
-- ============================================================================

def maskCount : (n : Nat) → (Fin n → Bool) → Nat
  | 0, _ => 0
  | n + 1, c => maskCount n (fun i => c ⟨i.1, by omega⟩) + (if c ⟨n, by omega⟩ then 1 else 0)

theorem weil_disjoint_cover_card : ∀ (n : Nat) (c1 c2 : Fin n → Bool),
    (∀ i : Fin n, !(c1 i && c2 i) = true) →
    maskCount n (fun i => c1 i || c2 i) = maskCount n c1 + maskCount n c2
  | 0, _, _, _ => rfl
  | n + 1, c1, c2, hdisj => by
    have hdisj' : ∀ i : Fin n, !(c1 ⟨i.1, by omega⟩ && c2 ⟨i.1, by omega⟩) = true :=
      fun i => hdisj ⟨i.1, by omega⟩
    have ih := weil_disjoint_cover_card n (fun i => c1 ⟨i.1, by omega⟩) (fun i => c2 ⟨i.1, by omega⟩) hdisj'
    have hlast := hdisj ⟨n, by omega⟩
    simp only [maskCount]
    by_cases hc1 : c1 ⟨n, by omega⟩ = true <;> by_cases hc2 : c2 ⟨n, by omega⟩ = true
    · rw [hc1, hc2] at hlast
      simp at hlast
    all_goals
      simp_all
      try omega

theorem popcount_full_iff : ∀ (n : Nat) (c : Fin n → Bool),
    maskCount n c ≤ n ∧ (maskCount n c = n ↔ ∀ i : Fin n, c i = true)
  | 0, _ => by
    constructor
    · exact Nat.le_refl 0
    · constructor
      · intro _ i; exact Fin.elim0 i
      · intro _; rfl
  | n + 1, c => by
    have ih := popcount_full_iff n (fun i => c ⟨i.1, by omega⟩)
    simp only [maskCount]
    cases hlast : c ⟨n, by omega⟩
    · constructor
      · simp; omega
      · constructor
        · intro heq; simp at heq; omega
        · intro hall
          have h := hall ⟨n, by omega⟩
          rw [hlast] at h
          contradiction
    · constructor
      · simp; omega
      · constructor
        · intro heq
          simp at heq
          have hall_pre : ∀ i : Fin n, c ⟨i.1, by omega⟩ = true := ih.2.mp (by omega)
          intro i
          by_cases hlt : i.1 < n
          · exact hall_pre ⟨i.1, hlt⟩
          · have heqn : i.1 = n := by omega
            have hi : i = ⟨n, by omega⟩ := Fin.ext heqn
            rw [hi]
            exact hlast
        · intro hall
          have hall_pre : ∀ i : Fin n, c ⟨i.1, by omega⟩ = true := fun i => hall ⟨i.1, by omega⟩
          have hmc := ih.2.mpr hall_pre
          simp [hmc]

-- ============================================================================
-- 5. Corollaire C.1: Butterfly Cancellation at Exact Closure (K_e (B_e u) = K_e u)
-- ============================================================================

def shiftEta : CausalScalar → CausalScalar
  | .zero => .zero
  | .live v e a => .live v (e + 1) a

theorem pareto_butterfly_cancels_at_closure (u0 u1 : CausalScalar) :
    addCausal u0 (addCausal u1 (shiftEta u0)) = addCausal u0 u1 := by
  have h0 : addCausal u0 (shiftEta u0) = u0 := by
    cases u0 with
    | zero => rfl
    | live v e a =>
      simp only [shiftEta, addCausal, addLive]
      have h1 : ¬(v < v) := Nat.lt_irrefl v
      have h2 : e < e + 1 := Nat.lt_succ_self e
      simp [h1, h2]
  rw [addCausal_comm u1 (shiftEta u0), ← addCausal_assoc, h0]

-- ============================================================================
-- 6. Théorème CR & MC: CvRDT Join-Semilattice on (val, eta) & Zero Misranking
-- ============================================================================

inductive DecisionKey where
  | dead : DecisionKey
  | alive (val eta : Nat) : DecisionKey
  deriving DecidableEq, Repr

def joinDec : DecisionKey → DecisionKey → DecisionKey
  | .dead, b => b
  | a, .dead => a
  | .alive va ea, .alive vb eb =>
    if vb < va then .alive va ea
    else if va < vb then .alive vb eb
    else if ea < eb then .alive va ea
    else .alive vb eb

def mulDec : DecisionKey → DecisionKey → DecisionKey
  | .dead, _ => .dead
  | _, .dead => .dead
  | .alive va ea, .alive vb eb => .alive (va + vb) (ea + eb)

def projDec : CausalScalar → DecisionKey
  | .zero => .dead
  | .live v e _ => .alive v e

theorem joinDec_idem (a : DecisionKey) : joinDec a a = a := by
  cases a with
  | dead => rfl
  | alive v e => simp [joinDec, Nat.lt_irrefl]

theorem joinDec_comm (a b : DecisionKey) : joinDec a b = joinDec b a := by
  cases a with
  | dead => cases b <;> rfl
  | alive va ea =>
    cases b with
    | dead => rfl
    | alive vb eb =>
      simp only [joinDec]
      by_cases h1 : vb < va
      · have h2 : ¬(va < vb) := by omega
        simp [h1, h2]
      · by_cases h2 : va < vb
        · simp [h1, h2]
        · have hv : va = vb := by omega
          subst hv
          by_cases e1 : ea < eb
          · have e2 : ¬(eb < ea) := by omega
            simp [h1, e1, e2]
          · by_cases e2 : eb < ea
            · simp [h1, e1, e2]
            · have he : ea = eb := by omega
              subst he
              simp [h1, e1]

theorem projDec_addCausal (a b : CausalScalar) :
    projDec (addCausal a b) = joinDec (projDec a) (projDec b) := by
  cases a with
  | zero => cases b <;> rfl
  | live va ea aa =>
    cases b with
    | zero => rfl
    | live vb eb ab =>
      simp only [addCausal, addLive, projDec, joinDec]
      by_cases h1 : vb < va
      · simp [h1]
      · by_cases h2 : va < vb
        · simp [h1, h2]
        · by_cases e1 : ea < eb
          · simp [h1, h2, e1]
          · by_cases e2 : eb < ea
            · simp [h1, h2, e1, e2]
            · have hv : va = vb := by omega
              have he : ea = eb := by omega
              subst hv; subst he
              simp [h1, e1]

theorem projDec_mulCausal (a b : CausalScalar) :
    projDec (mulCausal a b) = mulDec (projDec a) (projDec b) := by
  cases a <;> cases b <;> rfl

theorem joinDec_assoc (a b c : DecisionKey) :
    joinDec (joinDec a b) c = joinDec a (joinDec b c) := by
  let wa : CausalScalar := match a with | .dead => .zero | .alive v e => .live v e 0
  let wb : CausalScalar := match b with | .dead => .zero | .alive v e => .live v e 0
  let wc : CausalScalar := match c with | .dead => .zero | .alive v e => .live v e 0
  have ha : projDec wa = a := by cases a <;> rfl
  have hb : projDec wb = b := by cases b <;> rfl
  have hc : projDec wc = c := by cases c <;> rfl
  rw [← ha, ← hb, ← hc, ← projDec_addCausal, ← projDec_addCausal,
      addCausal_assoc, projDec_addCausal, projDec_addCausal]

-- ============================================================================
-- 7. Axiome A1: Graded Nilpotence Budget Algebra (theta^{K+1} = 0)
-- ============================================================================

def mulBudget (K : Nat) : Option Nat → Option Nat → Option Nat
  | some a, some b => if a + b ≤ K then some (a + b) else none
  | _, _ => none

theorem mulBudget_comm (K : Nat) (x y : Option Nat) :
    mulBudget K x y = mulBudget K y x := by
  cases x with
  | none => cases y <;> rfl
  | some a =>
    cases y with
    | none => rfl
    | some b => simp [mulBudget, Nat.add_comm]

theorem mulBudget_assoc (K : Nat) (x y z : Option Nat) :
    mulBudget K (mulBudget K x y) z = mulBudget K x (mulBudget K y z) := by
  cases x with
  | none => rfl
  | some a =>
    cases y with
    | none => rfl
    | some b =>
      cases z with
      | none => simp [mulBudget]
      | some c =>
        simp only [mulBudget]
        by_cases h1 : a + b ≤ K <;> by_cases h2 : b + c ≤ K <;>
        by_cases h3 : a + b + c ≤ K
        all_goals simp_all [Nat.add_assoc]
        all_goals try omega

theorem mulBudget_annihilates (K a b : Nat) (h : K < a + b) :
    mulBudget K (some a) (some b) = none := by
  simp only [mulBudget]
  have hle : ¬(a + b ≤ K) := by omega
  simp [hle]

-- Standard-axiom audit (only propext / Quot.sound / Classical.choice expected)
#print axioms addCausal_comm
#print axioms addCausal_assoc
#print axioms mulCausal_left_distrib
#print axioms pareto_dom_mul_preserved
#print axioms hahn_cantor_strict_mono
#print axioms weil_disjoint_cover_card
#print axioms popcount_full_iff
#print axioms pareto_butterfly_cancels_at_closure
#print axioms joinDec_idem
#print axioms joinDec_comm
#print axioms joinDec_assoc
#print axioms projDec_addCausal
#print axioms projDec_mulCausal
#print axioms mulBudget_comm
#print axioms mulBudget_assoc
#print axioms mulBudget_annihilates

end ZcvidHahnWeil
