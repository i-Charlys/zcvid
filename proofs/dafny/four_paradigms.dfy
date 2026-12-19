// four_paradigms.dfy
// Independent Dafny 4.11 + Z3 SMT verification of the 4 zero-float zcvid
// compression paradigms (cross-checking proofs/lean4/ZcvidFourParadigms.lean
// plus imperative bounds/memory-safety invariants).

module ZcvidFourParadigms {

  // =========================================================================
  // 1. Causal Operator Bytecode VM (zcvid_causal_vm.h)
  // =========================================================================

  function ClampU8(x: int): int {
    if x < 0 then 0 else if x > 255 then 255 else x
  }

  lemma ClampU8Bounds(x: int)
    ensures 0 <= ClampU8(x) <= 255
  {}

  lemma ModularDeltaRoundTrip(s: bv8, c: bv8)
    ensures s + (c - s) == c
  {}

  // Proves the exact bounds fix in zcvid_cvm_exec_scroll (caught by ASan fuzz):
  // when -w < dx < w, both destination and source spans stay strictly in [0, w].
  lemma ScrollSpanInBounds(w: int, dx: int)
    requires w > 0
    requires -w < dx < w
    ensures var dstX0 := if dx > 0 then dx else 0;
            var dstX1 := if dx < 0 then w + dx else w;
            0 <= dstX0 <= dstX1 <= w &&
            0 <= dstX0 - dx &&
            dstX1 - dx <= w
  {}

  // =========================================================================
  // 2. 1D Integer Optimal Transport Warp (zcvid_ot_warp.h)
  // =========================================================================

  function LerpInt(y0: int, y1: int, t: int, span: int): int
    requires span > 0
  {
    y0 + ((y1 - y0) * t) / span
  }

  lemma OtInterpInRange(y0: int, y1: int, t: int, span: int)
    requires y0 <= y1
    requires 0 <= t <= span
    requires span > 0
    ensures y0 <= LerpInt(y0, y1, t, span) <= y1
  {
    var diff := y1 - y0;
    assert 0 <= diff;
    assert 0 <= diff * t <= diff * span;
  }

  lemma OtInterpMonotone(y0: int, y1: int, t1: int, t2: int, span: int)
    requires y0 <= y1
    requires t1 <= t2
    requires span > 0
    ensures LerpInt(y0, y1, t1, span) <= LerpInt(y0, y1, t2, span)
  {
    var diff := y1 - y0;
    var n1 := diff * t1;
    var n2 := diff * t2;
    assert n1 <= n2;
    var q1 := n1 / span;
    var q2 := n2 / span;
    // Euclidean division bounds: q1 * span <= n1 <= n2 < (q2 + 1) * span => q1 < q2 + 1
    assert q1 * span <= n1;
    assert n2 < (q2 + 1) * span;
    assert q1 * span < (q2 + 1) * span;
    assert q1 <= q2;
  }

  // Verified imperative prefix-sum knot deserialization preserves monotonicity
  // and stays bounded in [0, 255].
  method DeserializeMonotoneKnots(deltas: array<int>) returns (knots: array<int>)
    requires deltas.Length > 0
    requires forall i :: 0 <= i < deltas.Length ==> deltas[i] >= 0
    ensures knots.Length == deltas.Length
    ensures forall i :: 0 <= i < knots.Length ==> 0 <= knots[i] <= 255
    ensures forall i :: 0 <= i < knots.Length - 1 ==> knots[i] <= knots[i + 1]
  {
    knots := new int[deltas.Length];
    var acc := if deltas[0] > 255 then 255 else deltas[0];
    knots[0] := acc;
    var k := 1;
    while k < deltas.Length
      invariant 1 <= k <= deltas.Length
      invariant 0 <= acc <= 255
      invariant knots[k - 1] == acc
      invariant forall i :: 0 <= i < k ==> 0 <= knots[i] <= 255
      invariant forall i :: 0 <= i < k - 1 ==> knots[i] <= knots[i + 1]
    {
      acc := acc + deltas[k];
      if acc > 255 { acc := 255; }
      knots[k] := acc;
      k := k + 1;
    }
  }

  // =========================================================================
  // 3. Rateless Interval-Shrinking Coding (zcvid_rateless_iv.h)
  // =========================================================================

  // Portable floor division by 2 matching zcvid_riv_floor_div2 in C11.
  function FloorDiv2(x: int): int {
    if x >= 0 then x / 2 else -(((-x) + 1) / 2)
  }

  lemma STransformExact(a: int, b: int)
    ensures var d := b - a;
            var l := a + FloorDiv2(d);
            var a2 := l - FloorDiv2(d);
            var b2 := d + a2;
            a2 == a && b2 == b
  {}

  function BisectLo(lo: int, hi: int, bit: bool): int {
    var mid := lo + (hi - lo) / 2;
    if bit then mid + 1 else lo
  }

  function BisectHi(lo: int, hi: int, bit: bool): int {
    var mid := lo + (hi - lo) / 2;
    if bit then hi else mid
  }

  lemma BisectStrictContract(lo: int, hi: int, bit: bool)
    requires lo < hi
    ensures lo <= BisectLo(lo, hi, bit) <= BisectHi(lo, hi, bit) <= hi
    ensures BisectHi(lo, hi, bit) - BisectLo(lo, hi, bit) < hi - lo
  {}

  lemma BisectSound(lo: int, hi: int, c: int)
    requires lo <= c <= hi
    ensures var mid := lo + (hi - lo) / 2;
            var bit := c > mid;
            BisectLo(lo, hi, bit) <= c <= BisectHi(lo, hi, bit)
  {}

  // Verified imperative convergence loop: terminates in finite steps with lo == hi == c.
  method BisectToExact(lo0: int, hi0: int, c: int) returns (lo: int, hi: int, steps: nat)
    requires lo0 <= c <= hi0
    ensures lo == c && hi == c
    ensures steps <= hi0 - lo0
  {
    lo := lo0;
    hi := hi0;
    steps := 0;
    while lo < hi
      invariant lo0 <= lo <= c <= hi <= hi0
      invariant steps + (hi - lo) <= hi0 - lo0
      decreases hi - lo
    {
      var mid := lo + (hi - lo) / 2;
      if c > mid {
        lo := mid + 1;
      } else {
        hi := mid;
      }
      steps := steps + 1;
    }
  }

  // =========================================================================
  // 4. Streaming 2D+t Hierarchical Grammar (zcvid_st_grammar.h)
  // =========================================================================

  lemma RepairProfitable(k: nat)
    ensures (2 + k < 2 * k) <==> (k >= 3)
  {}

  function ExpandOne(r: nat, a: nat, b: nat, s: nat): seq<nat> {
    if s == r then [a, b] else [s]
  }

  lemma DigramExpandExact(r: nat, a: nat, b: nat, s: nat)
    ensures ExpandOne(r, a, b, r) == [a, b]
    ensures s != r ==> ExpandOne(r, a, b, s) == [s]
  {}
}
