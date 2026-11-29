"""Exact SMT search for exceptions to a single-scale PSD uniqueness criterion.

Separate from the Lean verification suite. Requires z3-solver in the
isolated research environment. No conclusion of novelty follows here.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations
from random import Random
import z3

from check_matroid_fixed_point import greedy
from check_psd_uniqueness import inverse, all_fixed
from explore_single_scale import real


def probe(matrix,feasible,priority,signed=False):
    n = len(matrix)
    rank = {i:k for k,i in enumerate(priority)}
    bias = [z3.Real(f"b_{i}") for i in range(n)]
    groups = {}
    for order in permutations(range(n)):
        groups.setdefault(greedy(order,feasible),[]).append(order)
    valid = []
    for support,orders in groups.items():
        system = [[Q(i == j)-(matrix[i][j] if support>>j&1 else 0)
                   for j in range(n)] for i in range(n)]
        inv = inverse(system)
        scores = [z3.Sum([real(a)*b for a,b in zip(row,bias)]) for row in inv]
        valid.append(z3.Or(*(z3.And(*(
            scores[i] >= scores[j] if rank[i] < rank[j] else scores[i] > scores[j]
            for i,j in zip(order,order[1:]))) for order in orders)))
    outcomes = {}
    for label,condition in [('zero',z3.Not(z3.Or(*valid))),
                            ('two',z3.PbGe([(v,1) for v in valid],2))]:
        solver = z3.Solver()
        solver.set(timeout=10000)
        if signed:
            solver.add(*(z3.And(b >= -1,b <= 1) for b in bias))
        else:
            solver.add(*(b > 0 for b in bias),z3.Sum(bias) == 1)
        solver.add(condition)
        status = solver.check()
        outcomes[label] = str(status)
        if status == z3.sat:
            model = solver.model()
            witness = [Q(model.eval(b).numerator_as_long(),model.eval(b).denominator_as_long())
                       for b in bias]
            answers = all_fixed(matrix,witness,feasible,priority)
            assert (not answers) if label == 'zero' else len(answers) >= 2
    return outcomes


def main(signed_gram=False,signed_bias=False):
    rng = Random(20261205)
    checked = 0
    for _ in range(300):
        n = rng.randrange(2,5)
        edges = [edge for edge in combinations(range(n),2) if rng.randrange(2)]
        if not edges:
            continue
        feasible = {s for s in range(1<<n)
                    if all(not(s>>i&1 and s>>j&1) for i,j in edges)}
        generators = [[Q(rng.randrange(-3 if signed_gram else 0,4))
                       for _ in range(n)] for _ in range(n)]
        K = [[sum(a*b for a,b in zip(left,right)) for right in generators] for left in generators]
        if all(K[i] == K[j] for i,j in edges):
            continue
        rownorm = max(sum(abs(a) for a in row) for row in K)
        matrix = [[a/(rownorm+Q(1,100)) for a in row] for row in K]
        priority = list(range(n))
        rng.shuffle(priority)
        result = probe(matrix,feasible,priority,signed=signed_bias)
        if result == {'zero':'unsat','two':'unsat'} or 'unknown' in result.values():
            print({'result':result,'K':[[str(a) for a in row] for row in K],
                   'scale':str(1/(rownorm+Q(1,100))),'edges':edges,'priority':priority},flush=True)
            return
        checked += 1
    print(f"{checked} near-row-boundary PSD instances with unequal-row edges failed universal uniqueness "
          f"(signed_gram={signed_gram}, signed_bias={signed_bias})",flush=True)


if __name__ == '__main__':
    main()
