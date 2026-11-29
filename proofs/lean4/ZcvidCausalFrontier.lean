/- Frontière d'une coupe d'un graphe simple. P et F sont les types de
   sommets passés et futurs. Les historiques considérés sont déjà stables.
   Le prédicat interne « stable » admet tous les singletons. -/
namespace ZcvidCausalFrontier

/- Certificat statique du glouton. Un arc u → v est un conflit dont
   l'extrémité u est prioritaire. Même rang permis hors conflit. -/
def certificate {V : Type} (arc : V → V → Prop) (chosen : V → Prop) :=
  ∀ v, chosen v ↔ ∀ u, arc u v → ¬ chosen u

theorem certificate_unique {V : Type} (arc : V → V → Prop) (rank : V → Nat)
    (earlier : ∀ u v, arc u v → rank u < rank v) {s t : V → Prop}
    (hs : certificate arc s) (ht : certificate arc t) : s = t := by
  have agree (n : Nat) : ∀ v, rank v = n → (s v ↔ t v) := by
    induction n using Nat.strongRecOn with
    | ind n ih =>
      intro v hv
      rw [hs v, ht v]
      exact forall_congr' fun u => imp_congr_right fun huv =>
        not_congr (ih (rank u) (hv ▸ earlier u v huv) u rfl)
  exact funext fun v => propext (agree (rank v) v rfl)

def greedyMask {V : Type} (arc : V → V → Prop) (rank : V → Nat)
    (earlier : ∀ u v, arc u v → rank u < rank v) (v : V) : Prop :=
  ∀ u, (h : arc u v) → ¬ greedyMask arc rank earlier u
termination_by rank v
decreasing_by exact earlier u v h

theorem greedy_certificate {V : Type} (arc : V → V → Prop) (rank : V → Nat)
    (earlier : ∀ u v, arc u v → rank u < rank v) :
    certificate arc (greedyMask arc rank earlier) := by
  intro v
  rw [greedyMask]

/-- Deux priorités qui orientent chaque conflit de la même façon donnent
    le même masque, même si elles inversent des sommets non adjacents. -/
theorem orientation_invariance {V : Type} (arc : V → V → Prop) (r q : V → Nat)
    (hr : ∀ u v, arc u v → r u < r v) (hq : ∀ u v, arc u v → q u < q v) :
    greedyMask arc r hr = greedyMask arc q hq :=
  certificate_unique arc r hr (greedy_certificate arc r hr) (greedy_certificate arc q hq)

variable {P F : Type}

/-- Règles locales d'engagement irrévocable. none = encore indécis. -/
inductive Ready {V : Type} (arc : V → V → Prop) (state : V → Option Bool)
    (v : V) : Bool → Prop where
  | accept : (∀ u, arc u v → state u = some false) → Ready arc state v true
  | reject : (∃ u, arc u v ∧ state u = some true) → Ready arc state v false

def soundState {V : Type} (s : V → Prop) (state : V → Option Bool) :=
  ∀ v b, state v = some b → (s v ↔ b = true)

theorem ready_sound {V : Type} {arc : V → V → Prop} {s : V → Prop}
    {state : V → Option Bool} (hs : certificate arc s) (ok : soundState s state)
    {v b} (h : Ready arc state v b) : s v ↔ b = true := by
  cases h with
  | accept hall =>
    have hv := (hs v).mpr fun u he hu => Bool.noConfusion ((ok u false (hall u he)).mp hu)
    exact ⟨fun _ => rfl, fun _ => hv⟩
  | reject hex =>
    obtain ⟨u,he,hu⟩ := hex
    have hn : ¬ s v := fun hv => (hs v).mp hv u he ((ok u true hu).mpr rfl)
    exact ⟨fun hv => (hn hv).elim, fun h => Bool.noConfusion h⟩

/-- On peut publier n'importe quel lot de décisions prêtes simultanément. -/
theorem publish_sound {V : Type} {arc : V → V → Prop} {s : V → Prop}
    {old next : V → Option Bool} (hs : certificate arc s) (ok : soundState s old)
    (sources : ∀ v b, next v = some b → old v = some b ∨ Ready arc old v b) :
    soundState s next := by
  intro v b h
  rcases sources v b h with prev | fresh
  · exact ok v b prev
  · exact ready_sound hs ok fresh

/-- Une exécution arrêtée faute de sommet prêt est complète.
    La vivacité du planificateur est une hypothèse distincte. -/
theorem terminal_complete {V : Type} (arc : V → V → Prop) (rank : V → Nat)
    (earlier : ∀ u v, arc u v → rank u < rank v) (state : V → Option Bool)
    (terminal : ∀ v, state v = none → ∀ b, ¬ Ready arc state v b) :
    ∀ v, state v ≠ none := by
  classical
  have complete (n : Nat) : ∀ v, rank v = n → state v ≠ none := by
    induction n using Nat.strongRecOn with
    | ind n ih =>
      intro v hv pending
      by_cases witness : ∃ u, arc u v ∧ state u = some true
      · exact terminal v pending false (.reject witness)
      · apply terminal v pending true
        apply Ready.accept
        intro u he
        have done := ih (rank u) (hv ▸ earlier u v he) u rfl
        cases h : state u with
        | none => exact (done h).elim
        | some b =>
          cases b with
          | false => rfl
          | true => exact (witness ⟨u, he, h⟩).elim
  exact fun v => complete _ v rfl

/-- Caractérisation lexicographique du certificat. Au premier désaccord
    avec un autre stable, le sommet appartient au glouton. Le rang k est
    encodé avec les petites valeurs prioritaires. -/
theorem first_disagreement {V : Type} {arc : V → V → Prop} {rank : V → Nat}
    (earlier : ∀ u v, arc u v → rank u < rank v) {s t : V → Prop}
    (hs : certificate arc s) (indep : ∀ u v, arc u v → t u → ¬ t v)
    (v : V) (before : ∀ u, rank u < rank v → (s u ↔ t u))
    (diff : ¬ (s v ↔ t v)) : s v ∧ ¬ t v := by
  classical
  have implies : t v → s v := by
    intro hv
    apply (hs v).mpr
    intro u he hu
    exact indep u v he ((before u (earlier u v he)).mp hu) hv
  by_cases hv : t v
  · exact False.elim (diff ⟨fun _ => hv, implies⟩)
  · refine ⟨?_, hv⟩
    exact Classical.byContradiction fun h => diff ⟨fun x => (h x).elim, implies⟩

theorem certificate_independent {V : Type} {arc : V → V → Prop} {s : V → Prop}
    (h : certificate arc s) {u v} (he : arc u v) (hu : s u) : ¬ s v :=
  fun hv => (h v).mp hv u he hu

/-- Version ordinale du théorème 6, avec optimum strict désigné. -/
theorem preserved_winner {V : Type} (score approx : V → Int) (w : V)
    (lower : ∀ v, approx v ≤ score v) (tight : approx w = score w)
    (unique : ∀ v, v ≠ w → score v < score w) :
    ∀ v, v ≠ w → approx v < approx w := by
  intro v hv
  rw [tight]
  exact Int.lt_of_le_of_lt (lower v) (unique v hv)

/-- Section II, après multiplication par deux, D = diag(1,0,1). -/
theorem static_branch (a b c : Int) :
    (2*a = b+c+6 ∧ b = 0 ∧ 2*c = a+b) ↔ (a = 4 ∧ b = 0 ∧ c = 2) := by
  omega

def blocked (edge : P → F → Prop) (past : P → Prop) (v : F) : Prop :=
  ∃ u, past u ∧ edge u v

def permits (edge : P → F → Prop) (stable : (F → Prop) → Prop)
    (past : P → Prop) (future : F → Prop) : Prop :=
  stable future ∧ ∀ v, future v → ¬ blocked edge past v

/-- Deux historiques ont exactement les mêmes continuations faisables
    si et seulement si leurs voisinages futurs coïncident. -/
theorem residual_iff (edge : P → F → Prop) (stable : (F → Prop) → Prop)
    (single : ∀ v, stable (fun w => w = v)) (s t : P → Prop) :
    (∀ q, permits edge stable s q ↔ permits edge stable t q) ↔
      (∀ v, blocked edge s v ↔ blocked edge t v) := by
  classical
  constructor
  · intro same v
    have test (p : P → Prop) :
        permits edge stable p (fun w => w = v) ↔ ¬ blocked edge p v := by
      constructor
      · intro h
        exact h.2 v rfl
      · intro h
        exact ⟨single v, fun _ he => he ▸ h⟩
    have h := same (fun w => w = v)
    rw [test, test] at h
    constructor
    · intro hs
      exact Classical.byContradiction fun ht => h.mpr ht hs
    · intro ht
      exact Classical.byContradiction fun hs => h.mp hs ht
  · intro same q
    exact and_congr_right fun _ => forall_congr' fun v =>
      imp_congr_right fun _ => not_congr (same v)

/-- Borne inférieure pour tout résumé qui répond à toutes les requêtes. -/
theorem summary_separates {S : Type} (edge : P → F → Prop)
    (stable : (F → Prop) → Prop) (single : ∀ v, stable (fun w => w = v))
    (encode : (P → Prop) → S) (answer : S → (F → Prop) → Prop)
    (valid : (P → Prop) → Prop)
    (correct : ∀ p, valid p → ∀ q, answer (encode p) q ↔ permits edge stable p q)
    {s t} (hs : valid s) (ht : valid t) (h : encode s = encode t) :
    ∀ v, blocked edge s v ↔ blocked edge t v := by
  apply (residual_iff edge stable single s t).mp
  intro q
  rw [← correct s hs, ← correct t ht, h]

/-- Fusion de deux fragments compatibles, pour une même frontière future. -/
theorem blocked_union (edge : P → F → Prop) (s t : P → Prop) (v : F) :
    blocked edge (fun u => s u ∨ t u) v ↔ blocked edge s v ∨ blocked edge t v := by
  constructor
  · rintro ⟨u, hs | ht, he⟩
    · exact Or.inl ⟨u, hs, he⟩
    · exact Or.inr ⟨u, ht, he⟩
  · rintro (⟨u, hs, he⟩ | ⟨u, ht, he⟩)
    · exact ⟨u, Or.inl hs, he⟩
    · exact ⟨u, Or.inr ht, he⟩

/-- Sur une coupe avec une seule arête (a,b), un bit suffit. -/
theorem bridge_bit (a : P) (b : F) (s : P → Prop) (v : F) :
    blocked (fun u w => u = a ∧ w = b) s v ↔ s a ∧ v = b := by
  constructor
  · rintro ⟨u, hu, rfl, hv⟩
    exact ⟨hu, hv⟩
  · rintro ⟨ha, hv⟩
    exact ⟨a, ha, rfl, hv⟩

/-- Coupe complète bipartie, en particulier toute coupe d'une clique.
    Les conflits internes aux deux côtés restent à vérifier localement. -/
theorem complete_cut_bit (s : P → Prop) (v : F) :
    blocked (fun _ _ => True) s v ↔ ∃ u, s u := by
  constructor
  · rintro ⟨u, hu, _⟩
    exact ⟨u, hu⟩
  · rintro ⟨u, hu⟩
    exact ⟨u, hu, trivial⟩

/-- Couple de registres sur une chaîne. none signifie « impossible ».
    Chaque valeur présente est le meilleur score additif de sa classe. -/
def best : Option Nat → Option Nat → Option Nat
  | none, b => b
  | a, none => a
  | some a, some b => some (max a b)

def advance (w : Nat) (old : Option Nat × Option Nat) :=
  (best old.1 old.2, old.1.map (· + w))

def bounds (a : Option Nat) (s : Nat) : Prop := ∃ v, a = some v ∧ s ≤ v

theorem best_bounds (a b : Option Nat) (s : Nat) :
    bounds (best a b) s ↔ bounds a s ∨ bounds b s := by
  cases a <;> cases b <;> simp [bounds, best] <;> omega

theorem advance_spec (w s : Nat) (a b : Option Nat) :
    (bounds (advance w (a,b)).1 s ↔ bounds a s ∨ bounds b s) ∧
    (bounds (advance w (a,b)).2 s ↔ ∃ v, a = some v ∧ s ≤ v + w) := by
  constructor
  · exact best_bounds a b s
  · cases a <;> simp [advance, bounds]

/-- Les poids arrivent du bout de la liste vers la tête. Le booléen
    indique la sélection du dernier sommet traité. -/
inductive PathScore : List Nat → Bool → Nat → Prop where
  | empty : PathScore [] false 0
  | skip : PathScore ws b v → PathScore (w :: ws) false v
  | take : PathScore ws false v → PathScore (w :: ws) true (v + w)

def solve : List Nat → Option Nat × Option Nat
  | [] => (some 0, none)
  | w :: ws => advance w (solve ws)

def represents (slot : Option Nat) (feasible : Nat → Prop) : Prop :=
  (∀ x, feasible x → bounds slot x) ∧ (∀ m, slot = some m → feasible m)

theorem solve_exact (ws : List Nat) :
    represents (solve ws).1 (PathScore ws false) ∧
    represents (solve ws).2 (PathScore ws true) := by
  induction ws with
  | nil =>
    constructor <;> constructor
    · intro x hx; cases hx; exact ⟨0, rfl, Nat.le_refl _⟩
    · intro m hm; cases hm; exact .empty
    · intro x hx; cases hx
    · intro m hm; cases hm
  | cons w ws ih =>
    obtain ⟨ha,hb⟩ := ih
    constructor <;> constructor
    · intro x hx
      apply (best_bounds _ _ _).mpr
      cases hx with
      | skip h =>
        cases ‹Bool›
        · exact Or.inl (ha.1 _ h)
        · exact Or.inr (hb.1 _ h)
    · intro m hm
      change best (solve ws).1 (solve ws).2 = some m at hm
      have winner (a b : Option Nat) (h : best a b = some m) :
          a = some m ∨ b = some m := by
        cases a <;> cases b <;> simp_all [best] <;> omega
      rcases winner _ _ hm with h | h
      · exact .skip (ha.2 _ h)
      · exact .skip (hb.2 _ h)
    · intro x hx
      cases hx with
      | take h =>
        obtain ⟨m,hm,hle⟩ := ha.1 _ h
        exact (advance_spec w _ _ _).2.mpr ⟨m,hm,by omega⟩
    · intro m hm
      change (solve ws).1.map (· + w) = some m at hm
      cases h : (solve ws).1 with
      | none => simp [h] at hm
      | some a =>
        simp [h] at hm
        exact hm ▸ PathScore.take (ha.2 _ h)

/-- MC : un écart entre niveaux distincts ne protège pas une égalité.
    Scores entiers, départage initial en faveur du premier sommet. -/
def leftWins (left right : Int) : Bool := decide (right ≤ left)

theorem tie_margin_counterexample :
    (2 : Int) * 1 < 10 ∧ leftWins 0 0 ≠ leftWins (-1) 1 := by decide

/-- Version locale de la marge MC, appliquée à chaque arête. -/
theorem strict_edge_margin (high low dh dl budget : Int)
    (h : 2 * budget < high - low) (lo : -budget ≤ dh) (hi : dl ≤ budget) :
    low + dl < high + dh := by omega

/-- Sur le matroïde libre à trois éléments de poids 4,3,2,
    le premier singleton gagne au premier désaccord, mais perd en somme. -/
theorem free_matroid_orders_differ :
    (2 ^ 2 : Nat) > 2 ^ 1 + 2 ^ 0 ∧ (4 : Nat) < 3 + 2 := by decide

/-- Contre-exemple à AT.2 lu universellement. Chemin 0-1-2-3.
    Les arguments sont les positions des sommets dans la disposition. -/
def overlapAt (pos : Fin 4 → Nat) (k : Nat) :=
  [(0,1), (1,2), (2,3)].countP fun (u,v) =>
    decide (min (pos u) (pos v) ≤ k ∧ k ≤ max (pos u) (pos v))

theorem path_layout_counterexample :
    (∀ k : Fin 4, overlapAt (fun i => i.val) k.val ≤ 2) ∧
    overlapAt (fun i => [0,2,1,3][i.val]!) 1 = 3 := by decide

/-- Aucune clôture multiplicative préservant 0 ne peut envoyer un
    nilpotent d'indice deux sur l'unité d'une cible non triviale. -/
theorem closure_obstruction {A B : Type} (mul : A → A → A) (prod : B → B → B)
    (f : A → B) (x z : A) (zero one : B) (hn : mul x x = z)
    (hm : ∀ a b, f (mul a b) = prod (f a) (f b))
    (hz : f z = zero) (hu : prod one one = one) (hne : zero ≠ one) :
    f x ≠ one := by
  intro hx
  apply hne
  rw [← hz, ← hn, hm, hx, hu]

#print axioms orientation_invariance
#print axioms first_disagreement
#print axioms publish_sound
#print axioms terminal_complete
#print axioms residual_iff
#print axioms summary_separates
#print axioms solve_exact
#print axioms path_layout_counterexample
#print axioms closure_obstruction

end ZcvidCausalFrontier
