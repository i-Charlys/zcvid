"""Exact rank-one greedy fixed-point enumeration by affine score crossings.

The Lean companion proves coverage and a 2*n*n+4 sample bound over R.
This executable uses rational arithmetic and compares every output with
an independent exhaustive support search on small instances.
"""
from fractions import Fraction as Q
from itertools import combinations
from random import Random

from check_matroid_fixed_point import greedy, hereditary_systems


def selected_at(n, feasible, priority, u, bias, t):
    scores = [b + a*t for a, b in zip(u, bias)]
    # Python's sort is stable, as is Lean's mergeSort.
    return greedy(sorted(priority, key=lambda i: -scores[i]), feasible)


def branch_value(n, support, u, bias):
    offset = sum((u[i]*bias[i] for i in range(n) if support >> i & 1), Q(0))
    slope = sum((u[i]**2 for i in range(n) if support >> i & 1), Q(0))
    return offset/(1-slope)


def fixed_points(n, feasible, u, bias, priority=None):
    """Return all real fixed points as exact rational vectors.

    The feasibility oracle here is represented by a set of bit masks.
    It can be replaced by an oracle without changing the crossing method.
    No hereditary or matroid assumption is used.
    """
    if priority is None:
        priority = list(range(n))
    if sorted(priority) != list(range(n)) or len(u) != n or len(bias) != n:
        raise ValueError("Expected n coordinates and a complete tie-priority permutation")
    u, bias = tuple(map(Q, u)), tuple(map(Q, bias))
    curvature = sum((a*a for a in u), Q(0))
    if any(a < 0 for a in u) or any(b < 0 for b in bias) or curvature >= 1:
        raise ValueError("Requires u,b nonnegative and sum(u_i**2) < 1")
    upper = sum((a*b for a, b in zip(u, bias)), Q(0))/(1-curvature)
    # All pair crossings, including those outside the candidate interval,
    # reproduce searchWalls in the Lean source. Duplicate roots are removed.
    walls = {Q(0), upper}
    for i, j in combinations(range(n), 2):
        if u[i] != u[j]:
            walls.add((bias[j]-bias[i])/(u[i]-u[j]))
    ordered = sorted(walls)
    samples = walls | {(a+b)/2 for a, b in zip(ordered, ordered[1:])}
    assert len(samples) <= 2*n*n+4
    values = {branch_value(n, selected_at(n, feasible, priority, u, bias, sample), u, bias)
              for sample in samples}
    output = set()
    for t in values:
        support = selected_at(n, feasible, priority, u, bias, t)
        if branch_value(n, support, u, bias) != t:
            continue
        x = tuple(bias[i]+u[i]*t if support >> i & 1 else Q(0) for i in range(n))
        signal = sum((a*z for a, z in zip(u, x)), Q(0))
        assert signal == t
        # Recheck the full vector equation, independently of branch inversion.
        actual = selected_at(n, feasible, priority, u, bias, signal)
        assert x == tuple(bias[i]+u[i]*signal if actual >> i & 1 else Q(0)
                          for i in range(n))
        output.add(x)
    assert len(output) <= 2*n*n+4
    return output


def exhaustive_points(n, feasible, u, bias, priority):
    """Independent reference: visit all 2**n supports, not score chambers."""
    output = set()
    for support in range(1 << n):
        t = branch_value(n, support, u, bias)
        if selected_at(n, feasible, priority, u, bias, t) == support:
            output.add(tuple(bias[i]+u[i]*t if support >> i & 1 else Q(0)
                             for i in range(n)))
    return output


def main():
    rng = Random(20261129)
    count = 0

    def audit(n, feasible, u, bias, priority):
        nonlocal count
        actual = fixed_points(n, feasible, u, bias, priority)
        expected = exhaustive_points(n, feasible, u, bias, priority)
        assert actual == expected, (n, feasible, u, bias, priority, actual, expected)
        count += 1
        return actual

    for n in range(5):
        for feasible in hereditary_systems(n):
            for mode in range(12):
                priority = list(range(n))
                rng.shuffle(priority)
                if mode == 0:
                    u = [Q(0)]*n
                    bias = [Q(0)]*n
                elif mode == 1:
                    u = [Q(1, 4*(n+1))]*n
                    bias = [Q(1)]*n
                elif mode == 2:
                    # All affine scores meet simultaneously inside the interval.
                    u = [Q(i+1, 4*(n+1)) for i in range(n)]
                    bias = [1-a/2 for a in u]
                else:
                    u = [Q(rng.randrange(5), 8*(n+1)) for _ in range(n)]
                    bias = [Q(rng.randrange(7), 3) for _ in range(n)]
                audit(n, feasible, u, bias, priority)

    # The theorem also permits nonhereditary oracles. Include these deliberately.
    for n in range(1, 9):
        for _ in range(40):
            feasible = {mask for mask in range(1 << n) if rng.randrange(3) == 0}
            u = [Q(rng.randrange(8), 12*(n+1)) for _ in range(n)]
            bias = [Q(rng.randrange(11), 5) for _ in range(n)]
            priority = list(range(n))
            rng.shuffle(priority)
            audit(n, feasible, u, bias, priority)

    # At this triple tie the middle-slope singleton occurs only at the wall.
    # Sampling only open intervals loses this fixed point.
    u = [Q(1,10), Q(1,5), Q(3,10)]
    bias = [Q(49,50), Q(24,25), Q(47,50)]
    triple = audit(3, {0,1,2,4}, u, bias, [1,0,2])
    assert (Q(0), Q(1), Q(0)) in triple
    assert len(triple) == 3

    # An actual positive PSD rank-one contraction with no fixed point on P3.
    u = [Q(1,5), Q(3,10), Q(1,5)]
    bias = [Q(1), Q(24,25), Q(1)]
    assert audit(3, {0,1,2,4,5}, u, bias, [0,1,2]) == set()

    print(f"{count} exact rank-one searches matched exhaustive support enumeration")
    print("Triple score ties, zero scores, empty ground sets and nonhereditary oracles verified")


if __name__ == "__main__":
    main()
