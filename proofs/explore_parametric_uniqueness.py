"""Exploratory quantified-real search over all spectral rank-one scales.

This does not provide a Lean proof. It asks for a scale with universal
positive-input uniqueness despite an unequal-weight graph edge.
"""
from itertools import combinations, product
from random import Random
import z3


def query(n,edges,v,priority=None,timeout=15000):
    if priority is None:
        priority = list(range(n))
    rank = {i:k for k,i in enumerate(priority)}
    neighbors = [{j for a,b in edges for j in ([b] if a == i else [a] if b == i else [])}
                 for i in range(n)]
    supports = [s for s in range(1<<n)
                if all(not(s>>i&1 and s>>j&1) for i,j in edges) and
                all(s>>i&1 or any(s>>j&1 for j in neighbors[i]) for i in range(n))]
    scale = z3.Real('scale')  # M=scale*v*v^T
    bias = [z3.Real(f'b_{i}') for i in range(n)]
    valid = []
    for support in supports:
        slope = sum(v[i]**2 for i in range(n) if support>>i&1)
        signal = z3.Sum([v[i]*bias[i] for i in range(n) if support>>i&1])
        blockers = []
        for i in range(n):
            if support>>i&1:
                continue
            alternatives = []
            for j in neighbors[i]:
                if support>>j&1:
                    contrast = (1-scale*slope)*(bias[j]-bias[i])+scale*(v[j]-v[i])*signal
                    alternatives.append(contrast >= 0 if rank[j] < rank[i] else contrast > 0)
            blockers.append(z3.Or(*alternatives))
        valid.append(z3.And(*blockers))
    unique = z3.And(z3.Or(*valid),*(z3.Not(z3.And(left,right))
                    for left,right in combinations(valid,2)))
    universal = z3.ForAll(bias,z3.Implies(z3.And(*(b > 0 for b in bias),z3.Sum(bias) == 1),unique))
    solver = z3.Solver()
    solver.set(timeout=timeout)
    solver.add(scale > 0, scale*sum(a*a for a in v) < 1, universal)
    result = solver.check()
    return str(result),str(solver.model().eval(scale)) if result == z3.sat else solver.reason_unknown() if result == z3.unknown else None


def batch(limit=500):
    rng = Random(20261208)
    cases = []
    for n in range(2,5):
        potential = list(combinations(range(n),2))
        for graph in range(1<<len(potential)):
            edges = [edge for k,edge in enumerate(potential) if graph>>k&1]
            for v in product([1,2,3],repeat=n):
                if any(v[i] != v[j] for i,j in edges):
                    cases.append((n,edges,v))
    rng.shuffle(cases)
    unsat = unknown = 0
    for n,edges,v in cases[:limit]:
        priority = list(range(n))
        rng.shuffle(priority)
        status,detail = query(n,edges,v,priority,timeout=5000)
        if status == 'sat':
            print({'status':status,'scale':detail,'n':n,'edges':edges,'v':v,
                   'priority':priority},flush=True)
            return
        unsat += status == 'unsat'
        unknown += status == 'unknown'
        if (unsat+unknown)%100 == 0:
            print({'checked':unsat+unknown,'unsat':unsat,'unknown':unknown},flush=True)
    print({'finished':True,'unsat':unsat,'unknown':unknown},flush=True)


if __name__ == '__main__':
    examples = [(3,[(0,1),(1,2)],[3,3,2]),
                (4,[(0,1),(1,2),(2,3)],[1,2,3,2]),
                (4,[(0,1),(0,3),(2,1),(2,3)],[3,2,3,2])]
    for n,edges,v in examples:
        print({'n':n,'edges':edges,'v':v,'result':query(n,edges,v)},flush=True)
