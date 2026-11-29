"""Exact LRA search for positive inputs with no rank-one greedy fixed point.

Run with proofs/.research-venv/Scripts/python.exe (z3-solver 5.4.1.0).
This exploratory check is separate from the Lean proof verification suite.
"""
from fractions import Fraction as Q
from itertools import permutations, product
from math import isqrt
from random import Random
import json
from pathlib import Path

import z3

from check_matroid_fixed_point import greedy, hereditary_systems
from check_directional_exchange import exchange_patterns, failure
from check_rank_one_search import fixed_points


def real(q):
    q = Q(q)
    return z3.RealVal(f"{q.numerator}/{q.denominator}")


def no_fixed_bias(n, feasible, u, priority=None):
    if priority is None:
        priority = list(range(n))
    assert sum(a*a for a in u) < 1
    rank = {i:k for k,i in enumerate(priority)}
    bias = [z3.Real(f"b_{i}") for i in range(n)]
    solver = z3.Solver()
    solver.set(timeout=20000)
    solver.add(*(b > 0 for b in bias), z3.Sum(bias) == 1)
    branches = {}
    for order in permutations(range(n)):
        branches.setdefault(greedy(order,feasible),[]).append(order)
    for support, orders in branches.items():
        slope = sum(u[i]**2 for i in range(n) if support>>i&1)
        signal = z3.Sum([real(u[i])*bias[i] for i in range(n) if support>>i&1])/real(1-slope)
        scores = [bias[i]+real(u[i])*signal for i in range(n)]
        chambers = []
        for order in orders:
            comparisons = [scores[i] >= scores[j] if rank[i] < rank[j] else scores[i] > scores[j]
                           for i,j in zip(order,order[1:])]
            chambers.append(z3.And(*comparisons))
        solver.add(z3.Not(z3.Or(*chambers)))
    result = solver.check()
    if result == z3.sat:
        model = solver.model()
        witness = [Q(model.eval(b).numerator_as_long(),model.eval(b).denominator_as_long())
                   for b in bias]
        assert min(witness) > 0
        assert not fixed_points(n,feasible,u,witness,priority)
        return "sat",witness
    if result == z3.unsat:
        return "unsat",None
    return "unknown",None


def main():
    rng = Random(20261130)
    sat = unknown = 0
    cases = []
    for n in [3,4]:
        for feasible in hereditary_systems(n):
            patterns = exchange_patterns(n,feasible)
            directions = list(product([Q(1),Q(2),Q(3)],repeat=n))
            rng.shuffle(directions)
            for v in directions:
                if failure(patterns,v) is not None:
                    cases.append((n,feasible,v))
    rng.shuffle(cases)
    # All 3-element cases and a reproducible sample of larger cases.
    selected = [case for case in cases if case[0] == 3]
    selected.extend([case for case in cases if case[0] == 4][:300])
    for n,feasible,v in selected:
        curvature = sum(a*a for a in v)
        h = Q(1000,isqrt(1000000*curvature.numerator)+1)
        u = [h*a for a in v]
        result,bias = no_fixed_bias(n,feasible,u)
        if result == "sat":
            sat += 1
        elif result == "unknown":
            unknown += 1
        else:
            data = {"n":n,"feasible":sorted(feasible),"v":list(map(str,v)),
                    "h":str(h),"u":list(map(str,u)),"result":result,
                    "note":"Prefix condition fails, but SMT says all positive biases have fixed points at this scale."}
            destination = Path(__file__).with_name("single_scale_counterexample.json")
            destination.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
            print(json.dumps(data),flush=True)
            return
    print(f"{sat} exact near-boundary nonexistence witnesses; {unknown} inconclusive solver queries")


if __name__ == "__main__":
    main()
