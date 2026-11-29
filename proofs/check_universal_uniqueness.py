"""Exact finite checks for the Lean-verified edge-equality criterion.

Weak universal uniqueness holds exactly when the positive rank-one
direction has equal weights at both ends of every edge.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import isqrt
from random import Random

from check_matroid_fixed_point import greedy
from check_rank_one_search import fixed_points, exhaustive_points


def two_fixed_bias(n, feasible, v, p, q, priority):
    assert v[p] < v[q]
    order = [p,q]+[i for i in range(n) if i not in {p,q}]
    other = [q,p]+order[2:]
    s, t = greedy(order,feasible), greedy(other,feasible)
    assert s>>p&1 and not s>>q&1 and t>>q&1 and not t>>p&1
    w = [Q(0)]*n
    for k,i in enumerate(order):
        w[i] = n+1-k
    w[q] = w[p]
    gap = sum(v[i]*w[i]*((t>>i&1)-(s>>i&1)) for i in range(n))
    boost = (abs(gap)+1)/(v[q]-v[p])
    w[p] += boost
    w[q] += boost
    assert sum(v[i]*w[i]*((t>>i&1)-(s>>i&1)) for i in range(n)) > 0
    h = 1/(100*n*sum(a*b for a,b in zip(v,w)))
    u = [h*a for a in v]
    signal = lambda support: sum(u[i]*w[i] for i in range(n) if support>>i&1)
    cut = (signal(s)+signal(t))/2
    bias = [w[i]-u[i]*cut for i in range(n)]
    assert min(bias) > 0 and max(u)*sum(u) < Q(1,2)
    answers = fixed_points(n,feasible,u,bias,priority)
    assert answers == exhaustive_points(n,feasible,u,bias,priority)
    assert len(answers) >= 2, (n,feasible,v,p,q,w,u,bias,answers)
    return answers


def main():
    # A minimal exact witness, independent of the automatic construction.
    assert fixed_points(2,{0,1,2},[Q(1,10),Q(1,5)],
                        [Q(197,200),Q(97,100)]) == {
                            (Q(197,198),Q(0)), (Q(0),Q(97,96))}
    rng = Random(20261201)
    unique = multiple = signed = 0
    for n in range(1,5):
        edges = list(combinations(range(n),2))
        for graph in range(1 << len(edges)):
            conflicts = [(i,j) for k,(i,j) in enumerate(edges) if graph>>k&1]
            feasible = {mask for mask in range(1 << n)
                        if all(not (mask>>i&1 and mask>>j&1) for i,j in conflicts)}
            for v in product([Q(1),Q(2),Q(3)],repeat=n):
                priority = list(range(n))
                rng.shuffle(priority)
                offending = next(((i,j) for i,j in conflicts if v[i] != v[j]),None)
                if offending is not None:
                    p,q = sorted(offending,key=lambda i:v[i])
                    two_fixed_bias(n,feasible,v,p,q,priority)
                    multiple += 1
                else:
                    curvature = sum(a*a for a in v)
                    h = Q(1000,isqrt(1000000*curvature.numerator)+1)
                    u = [h*a for a in v]
                    for mode in range(3):
                        bias = [Q(rng.randrange(-10,11),3) if mode else Q(0) for _ in range(n)]
                        answers = exhaustive_points(n,feasible,u,bias,priority)
                        assert len(answers) == 1, (n,feasible,v,bias,answers)
                        initial = greedy(sorted(priority,key=lambda i:-bias[i]),feasible)
                        for time in [Q(-100),Q(-3),Q(0),Q(1,5),Q(2),Q(100)]:
                            chosen = greedy(sorted(priority,key=lambda i:-(bias[i]+u[i]*time)),feasible)
                            assert chosen == initial
                        signed += 1
                    unique += 1
    print(f"{unique} graph-direction pairs satisfied edge equality")
    print(f"{signed} signed-bias instances had exactly one real fixed point")
    print(f"{multiple} other pairs produced positive inputs with at least two fixed points")


if __name__ == "__main__":
    main()
