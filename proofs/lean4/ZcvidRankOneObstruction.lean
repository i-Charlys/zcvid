import Std

namespace ZcvidRankOneObstruction

/-- The two possible greedy supports straddle a single score crossing.
    Their affine scalar branches point across that crossing. -/
theorem no_crossing_fixed_point (offsetL slopeL offsetR slopeR cut t : Rat)
    (hL : slopeL < 1) (hR : slopeR < 1)
    (left : cut < offsetL + slopeL*cut)
    (right : offsetR + slopeR*cut < cut) :
    ¬ ((t ≤ cut ∧ t = offsetL + slopeL*t) ∨
       (cut ≤ t ∧ t = offsetR + slopeR*t)) := by
  intro h
  rcases h with ⟨side,eqn⟩ | ⟨side,eqn⟩
  · have hm := Rat.mul_nonneg (show 0 ≤ 1-slopeL by grind)
      (show 0 ≤ cut-t by grind)
    grind
  · have hm := Rat.mul_nonneg (show 0 ≤ 1-slopeR by grind)
      (show 0 ≤ t-cut by grind)
    grind

/-- Choose the crossing halfway between the two support signals.
    In a rank-one network, offset = signal - slope*cut follows from
    bias_i = weight_i - u_i*cut. -/
theorem midpoint_obstruction (signalL signalR slopeL slopeR t : Rat)
    (gap : signalR < signalL) (hL : slopeL < 1) (hR : slopeR < 1) :
    let cut := (signalL+signalR)/2
    ¬ ((t ≤ cut ∧ t = signalL-slopeL*cut + slopeL*t) ∨
       (cut ≤ t ∧ t = signalR-slopeR*cut + slopeR*t)) := by
  dsimp
  apply no_crossing_fixed_point _ _ _ _ _ _ hL hR
  · grind
  · grind

/-- At the crossing the pair has equal prescribed weight. Positive slope
    difference determines the execution order on either side exactly. -/
theorem score_crossing (w up uq cut t : Rat) (slopes : up < uq) :
    ((w-up*cut+up*t < w-uq*cut+uq*t) ↔ cut < t) := by
  have positive : 0 < uq-up := by grind
  have h := Rat.mul_pos_iff_of_pos_left (b := t-cut) positive
  grind

#print axioms no_crossing_fixed_point
#print axioms midpoint_obstruction
#print axioms score_crossing
end ZcvidRankOneObstruction
