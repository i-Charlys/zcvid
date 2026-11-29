"""Exact audit of a fixed-direction exchange criterion for rank-one feedback.

Failure yields an exact counterexample, checked against every support.
Passing is compared to all jumps along randomly chosen affine score lines.
The Lean companion proves necessity and sufficiency for weak universal
solvability, and sufficiency at every scale of spectral norm below one.
"""
from fractions import Fraction as Q
from itertools import permutations, product
from math import isqrt
from random import Random

from check_matroid_fixed_point import greedy, hereditary_systems
from check_rank_one_search import fixed_points, selected_at


def weighted(mask, v):
    return sum(v[i] for i in range(len(v)) if mask >> i & 1)


def exchange_patterns(n, feasible):
    seen = set()
    patterns = []
    for order in permutations(range(n)):
        before = greedy(order, feasible)
        for k in range(n-1):
            swapped = list(order)
            swapped[k], swapped[k+1] = swapped[k+1], swapped[k]
            after = greedy(swapped, feasible)
            if before == after:
                continue
            prefix = 0
            for length, i in enumerate(order, 1):
                prefix |= 1 << i
                if length < k+2:
                    continue
                lost, gained = (before & ~after & prefix), (after & ~before & prefix)
                key = order[k], order[k+1], lost, gained
                if key not in seen:
                    seen.add(key)
                    patterns.append((order, k, length, before, after, lost, gained))
    return patterns


def failure(patterns, v):
    for data in patterns:
        order, k, _, _, _, lost, gained = data
        if v[order[k]] < v[order[k+1]] and weighted(gained,v) < weighted(lost,v):
            return data
    return None


def counterexample(n, feasible, v, data):
    order, k, length, before, after, lost, gained = data
    w = [Q(0)]*n
    for i, element in enumerate(order):
        w[element] = n+1-i
    w[order[k+1]] = w[order[k]]
    base_gap = sum(v[i]*w[i]*((after>>i&1)-(before>>i&1)) for i in range(n))
    prefix_gap = weighted(gained,v)-weighted(lost,v)
    assert prefix_gap < 0
    # Add a common offset to the offending prefix, preserving the sole tie.
    boost = (abs(base_gap)+1)/(-prefix_gap)
    for i in order[:length]:
        w[i] += boost
    assert w[order[k]] == w[order[k+1]]
    assert all(w[order[i]] >= w[order[i+1]]+1
               for i in range(n-1) if i != k)
    gap = sum(v[i]*w[i]*((after>>i&1)-(before>>i&1)) for i in range(n))
    assert gap < 0
    h = 1/(100*n*sum(v[i]*w[i] for i in range(n)))
    u = [h*a for a in v]
    signal = lambda mask: sum(u[i]*w[i] for i in range(n) if mask>>i&1)
    cut = (signal(before)+signal(after))/2
    bias = [w[i]-u[i]*cut for i in range(n)]
    assert min(bias) > 0 and max(u)*sum(u) < Q(1,2)
    # Exhaustive independent verification of every possible support.
    for support in range(1 << n):
        offset = sum(u[i]*bias[i] for i in range(n) if support>>i&1)
        slope = sum(u[i]**2 for i in range(n) if support>>i&1)
        candidate = offset/(1-slope)
        assert selected_at(n,feasible,list(range(n)),u,bias,candidate) != support
    return u,bias


def monotone_jumps(n, feasible, v, bias, priority):
    """Check left/actual/right values at every nonnegative score crossing,
    including simultaneous ties and permanently coincident score lines.
    """
    rank = {i:k for k,i in enumerate(priority)}
    walls = {Q(0)}
    for i in range(n):
        for j in range(i):
            if v[i] != v[j]:
                t = (bias[j]-bias[i])/(v[i]-v[j])
                if t >= 0:
                    walls.add(t)
    for t in walls:
        y = [bias[i]+v[i]*t for i in range(n)]
        orders = [sorted(range(n),key=lambda i:(-y[i],v[i],rank[i])),
                  sorted(range(n),key=lambda i:(-y[i],rank[i])),
                  sorted(range(n),key=lambda i:(-y[i],-v[i],rank[i]))]
        signals = [sum(v[i]*y[i] for i in range(n) if greedy(order,feasible)>>i&1)
                   for order in orders]
        assert signals[0] <= signals[1] <= signals[2], (v,bias,t,orders,signals)


def main():
    rng = Random(20261130)
    passed = failed = lines = strong = 0
    for n in range(1,5):
        for feasible in hereditary_systems(n):
            patterns = exchange_patterns(n,feasible)
            for v in product([Q(1),Q(2),Q(3)],repeat=n):
                data = failure(patterns,v)
                if data is not None:
                    counterexample(n,feasible,v,data)
                    failed += 1
                else:
                    curvature = sum(a*a for a in v)
                    assert curvature.denominator == 1
                    # An exact rational scale just below the spectral boundary.
                    h = Q(1000,isqrt(1000000*curvature.numerator)+1)
                    u = [h*a for a in v]
                    assert sum(a*a for a in u) < 1
                    for mode in range(3):
                        # Include a simultaneous positive triple/four-way tie.
                        bias = [Q(10)-a if mode == 0 else Q(rng.randrange(1,20),4)
                                for a in v]
                        priority = list(range(n))
                        rng.shuffle(priority)
                        monotone_jumps(n,feasible,v,bias,priority)
                        assert fixed_points(n,feasible,u,bias,priority)
                        strong += 1
                        lines += 1
                    passed += 1
    print(f"{passed} family-direction pairs passed the weighted prefix criterion")
    print(f"{failed} failed pairs produced exact positive no-fixed-point counterexamples")
    print(f"{lines} affine score lines passed all left/actual/right jump tests")
    print(f"{strong} instances had exact fixed points just below the spectral boundary")


if __name__ == "__main__":
    main()
