"""Exact spectral-domain checks, using rational principal minors only."""
from fractions import Fraction as Q
from itertools import combinations
from random import Random
from check_psd_uniqueness import all_fixed
from check_path_matrix_uniqueness import classified_unique, bad_bias


def determinant(A):
    n = len(A)
    if n == 0:
        return Q(1)
    return sum((-1)**j*A[0][j]*determinant([row[:j]+row[j+1:] for row in A[1:]])
               for j in range(n))


def principal(A,indices):
    return [[A[i][j] for j in indices] for i in indices]


def positive_definite(A):
    assert all(A[i][j] == A[j][i] for i in range(len(A)) for j in range(len(A)))
    return all(determinant(principal(A,list(range(k)))) > 0 for k in range(1,len(A)+1))


def positive_semidefinite(A):
    assert all(A[i][j] == A[j][i] for i in range(len(A)) for j in range(len(A)))
    return all(determinant(principal(A,list(indices))) >= 0
               for k in range(1,len(A)+1) for indices in combinations(range(len(A)),k))


def complement(M):
    return [[Q(i == j)-M[i][j] for j in range(len(M))] for i in range(len(M))]


def main():
    rng = Random(20261207)
    beyond = one_sided = good = bad = missing = multiple = 0
    for test in range(300):
        rank = rng.randrange(1,4)
        rows = [[Q(rng.randrange(-3,4)) for _ in range(rank)] for _ in range(3)]
        K = [[sum(a*b for a,b in zip(left,right)) for right in rows] for left in rows]
        if test % 10 == 0:
            K = [[Q(test%4)]*3 for _ in range(3)]
        low = Q(0)
        high = 1/(max(K[i][i] for i in range(3))+Q(1,100))
        for _ in range(16):
            mid = (low+high)/2
            scaled = [[mid*a for a in row] for row in K]
            if positive_definite(complement(scaled)):
                low = mid
            else:
                high = mid
        M = [[low*a for a in row] for row in K]
        assert positive_semidefinite(M) and positive_definite(complement(M))
        beyond += max(sum(abs(a) for a in row) for row in M) >= 1
        one_sided += min(1-M[0][0]-M[0][2],1-M[2][2]-M[0][2]) <= 0
        uniform = all(a == M[0][0] for row in M for a in row)
        assert classified_unique(M) == uniform
        if uniform:
            for _ in range(5):
                bias = [Q(rng.randrange(-10,11),3) for _ in range(3)]
                assert len(all_fixed(M,bias,{0,1,2,4,5},[0,1,2])) == 1
            good += 1
        else:
            count = bad_bias(M)
            missing += count == 0
            multiple += count == 2
            bad += 1
    # A rank-two PSD example with frozen support, beyond row contraction.
    M = [[Q(1,5),Q(1,5),Q(3,10)],
         [Q(1,5),Q(1,5),Q(3,10)],
         [Q(3,10),Q(3,10),Q(1,2)]]
    assert positive_semidefinite(M) and positive_definite(complement(M))
    assert sum(M[2]) == Q(11,10)
    # Only 0--1 is an edge; 2 is isolated. Equal rows on that edge.
    feasible = {s for s in range(8) if not (s&1 and s&2)}
    for _ in range(100):
        bias = [Q(rng.randrange(-20,21),7) for _ in range(3)]
        assert len(all_fixed(M,bias,feasible,[0,1,2])) == 1
    u = [Q(19,20),Q(1,10),Q(1,4)]
    example = [[a*b for b in u] for a in u]
    assert sum(a*a for a in u) == Q(39,40)
    assert sum(example[0]) == Q(247,200)
    assert positive_definite(complement(example)) and bad_bias(example) == 2
    assert all_fixed(example,[Q(1),Q(2),Q(1)],{0,1,2,4,5},[0,1,2]) == {
        (Q(235,7),Q(0),Q(67,7)),(Q(0),Q(200,99),Q(0))}
    print(f"{good} uniform and {bad} nonuniform PSD path matrices matched the spectral classifier")
    print(f"{beyond} cases exceeded the row bound; {one_sided} required the one-sided envelope argument")
    print(f"{missing} exact no-solution and {multiple} exact two-solution witnesses")
    print("100 signed inputs on a rank-two example beyond row contraction had unique fixed points")


if __name__ == '__main__':
    main()
