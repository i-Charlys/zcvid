"""Exact LRA probe of uniqueness at one fixed spectral scale.

This strengthens the proved near-zero criterion and is exploratory only.
Requires the isolated research environment's z3-solver package.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import isqrt
from random import Random
import z3

from check_matroid_fixed_point import greedy
from check_rank_one_search import fixed_points
from explore_single_scale import real, no_fixed_bias


def two_fixed_bias(n, feasible, u, priority):
    rank = {i:k for k,i in enumerate(priority)}
    bias = [z3.Real(f"b_{i}") for i in range(n)]
    solver = z3.Solver()
    solver.set(timeout=10000)
    solver.add(*(b > 0 for b in bias), z3.Sum(bias) == 1)
    branches = {}
    for order in permutations(range(n)):
        branches.setdefault(greedy(order,feasible),[]).append(order)
    valid = []
    for support,orders in branches.items():
        slope = sum(u[i]**2 for i in range(n) if support>>i&1)
        signal = z3.Sum([real(u[i])*bias[i] for i in range(n) if support>>i&1])/real(1-slope)
        scores = [bias[i]+real(u[i])*signal for i in range(n)]
        valid.append(z3.Or(*(z3.And(*(
            scores[i] >= scores[j] if rank[i] < rank[j] else scores[i] > scores[j]
            for i,j in zip(order,order[1:]))) for order in orders)))
    solver.add(z3.PbGe([(condition,1) for condition in valid],2))
    result = solver.check()
    if result == z3.sat:
        model = solver.model()
        witness = [Q(model.eval(b).numerator_as_long(),model.eval(b).denominator_as_long())
                   for b in bias]
        assert len(fixed_points(n,feasible,u,witness,priority)) >= 2
        return "sat",witness
    return str(result),None


def main():
    rng = Random(20261202)
    cases = []
    for n in range(2,5):
        edges = list(combinations(range(n),2))
        for mask in range(1 << len(edges)):
            conflicts = [edge for k,edge in enumerate(edges) if mask>>k&1]
            feasible = {s for s in range(1<<n)
                        if all(not (s>>i&1 and s>>j&1) for i,j in conflicts)}
            for v in product([Q(1),Q(2),Q(3)],repeat=n):
                if any(v[i] != v[j] for i,j in conflicts):
                    cases.append((n,feasible,v))
    rng.shuffle(cases)
    # This path refutes the stronger assertion that every unequal edge
    # forces multiplicity at every admissible scale. It does not refute
    # the proved near-zero uniqueness classification.
    cases.insert(0,(3,{0,1,2,4,5},(Q(3),Q(3),Q(2))))
    checked = 0
    for n,feasible,v in cases[:500]:
        curvature = sum(a*a for a in v)
        # Positive rational h just below 1/sqrt(sum(v_i^2)).
        h = Q(1000,isqrt(1000000*curvature.numerator)+1)
        priority = list(range(n))
        rng.shuffle(priority)
        result,bias = two_fixed_bias(n,feasible,[h*a for a in v],priority)
        if result != "sat":
            print({"result":result,"n":n,"feasible":sorted(feasible),
                   "v":list(map(str,v)),"h":str(h),"priority":priority},flush=True)
            if result == "unsat":
                missing,witness = no_fixed_bias(n,feasible,[h*a for a in v],priority)
                print({"no_fixed_status":missing,
                       "bias":list(map(str,witness)) if witness else None,
                       "note":"At most one fixed point does not imply existence."},flush=True)
            return
        checked += 1
    print(f"{checked} unequal-edge instances at near-spectral scales admitted two fixed points",flush=True)


if __name__ == "__main__":
    main()
