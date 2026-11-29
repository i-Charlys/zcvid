"""Exact finite checks for the Lean-verified PSD uniqueness criterion.

For a fixed symmetric positive-semidefinite direction K,
weak universal uniqueness on a graph is equivalent to equality of the
rows of K on every edge. The general proof is in
ZcvidGraphMatrixUniqueness.lean; these checks use rational Gram matrices.
"""
from fractions import Fraction as Q
from itertools import combinations
from random import Random

from check_matroid_fixed_point import greedy


def inverse(matrix):
    n = len(matrix)
    work = [[Q(value) for value in row]+[Q(i == j) for j in range(n)]
            for i,row in enumerate(matrix)]
    for j in range(n):
        pivot = next(i for i in range(j,n) if work[i][j])
        work[j],work[pivot] = work[pivot],work[j]
        scale = work[j][j]
        work[j] = [value/scale for value in work[j]]
        for i in range(n):
            if i != j:
                scale = work[i][j]
                work[i] = [a-scale*b for a,b in zip(work[i],work[j])]
    return [row[n:] for row in work]


def mul(matrix,vector):
    return [sum(a*b for a,b in zip(row,vector)) for row in matrix]


def candidate(matrix,bias,support):
    n = len(matrix)
    system = [[Q(i == j)-(matrix[i][j] if support>>j&1 else 0)
               for j in range(n)] for i in range(n)]
    scores = mul(inverse(system),bias)
    vector = tuple(scores[i] if support>>i&1 else Q(0) for i in range(n))
    assert scores == [a+b for a,b in zip(mul(matrix,vector),bias)]
    return scores,vector


def all_fixed(matrix,bias,feasible,priority):
    answers = set()
    for support in feasible:
        scores,vector = candidate(matrix,bias,support)
        actual = greedy(sorted(priority,key=lambda i:-scores[i]),feasible)
        if actual == support:
            answers.add(vector)
    return answers


def wall_witness(K,feasible,priority,p,q):
    n = len(K)
    order = [p,q]+[i for i in priority if i not in {p,q}]
    S = greedy(order,feasible)
    T = greedy([q,p]+order[2:],feasible)
    w = [Q(0)]*n
    for j,i in enumerate(order):
        w[i] = Q(n+1-j)
    w[q] = w[p]
    contrast = lambda support: sum((K[p][i]-K[q][i])*w[i]
                                   for i in range(n) if support>>i&1)
    delta = K[p][p]+K[q][q]-2*K[p][q]
    assert delta > 0
    boost = (abs(contrast(S)-contrast(T))+1)/delta
    w[p] += boost
    w[q] += boost
    assert contrast(S) > contrast(T)
    c = (contrast(S)+contrast(T))/2
    epsilon = 1/(100*(1+sum(abs(cij) for row in K for cij in row))*(1+abs(c)))
    for _ in range(100):
        matrix = [[epsilon*value for value in row] for row in K]
        assert max(sum(abs(value) for value in row) for row in matrix) < 1
        bias = [w[i]-(epsilon*c if i == p else 0) for i in range(n)]
        if min(bias) > 0:
            yS,xS = candidate(matrix,bias,S)
            yT,xT = candidate(matrix,bias,T)
            if (greedy(sorted(priority,key=lambda i:-yS[i]),feasible) == S and
                greedy(sorted(priority,key=lambda i:-yT[i]),feasible) == T):
                assert xS != xT
                answers = all_fixed(matrix,bias,feasible,priority)
                assert xS in answers and xT in answers
                for factor in [Q(1,2),Q(1,4),Q(1,8)]:
                    scaled = [[factor*value for value in row] for row in matrix]
                    shifted = [w[i]-(factor*epsilon*c if i == p else 0) for i in range(n)]
                    assert min(shifted) > 0
                    ys,xs = candidate(scaled,shifted,S)
                    yt,xt = candidate(scaled,shifted,T)
                    assert greedy(sorted(priority,key=lambda i:-ys[i]),feasible) == S
                    assert greedy(sorted(priority,key=lambda i:-yt[i]),feasible) == T
                    assert xs != xt
                return epsilon
        epsilon /= 2
    raise AssertionError((K,feasible,priority,p,q,w,c))


def main():
    rng = Random(20261204)
    unequal = equal = 0
    for test in range(400):
        n = rng.randrange(2,5)
        edges = [edge for edge in combinations(range(n),2) if rng.randrange(2)]
        feasible = {s for s in range(1<<n)
                    if all(not(s>>i&1 and s>>j&1) for i,j in edges)}
        priority = list(range(n))
        rng.shuffle(priority)
        rank = rng.randrange(1,n+1)
        rows = [[Q(rng.randrange(-2,3)) for _ in range(rank)] for _ in range(n)]
        if test % 5 == 0:
            # Force equality on each connected component.
            for _ in range(n):
                for i,j in edges:
                    rows[j] = rows[i]
        K = [[sum(a*b for a,b in zip(left,right)) for right in rows] for left in rows]
        offending = next(((i,j) for i,j in edges if K[i] != K[j]),None)
        if offending:
            wall_witness(K,feasible,priority,*offending)
            unequal += 1
        else:
            epsilon = 1/(1+max(sum(abs(value) for value in row) for row in K))
            matrix = [[epsilon*value for value in row] for row in K]
            bias = [Q(rng.randrange(-10,11),3) for _ in range(n)]
            assert len(all_fixed(matrix,bias,feasible,priority)) == 1
            equal += 1
    print(f"{unequal} general signed Gram directions produced exact positive-bias two-fixed-point witnesses")
    print(f"{equal} edge-row-equal directions had unique fixed points for signed inputs")


if __name__ == "__main__":
    main()
