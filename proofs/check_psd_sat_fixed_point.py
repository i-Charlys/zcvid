"""Positive definite symmetric SAT gadget, rational arithmetic throughout."""
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from check_symmetric_fixed_point import linear_solve


def construct(n, clauses):
    m = len(clauses)
    size = 2*n+3*m
    eps = Q(1, 1000000*(m+1))
    delta = 256*(m+1)*eps**2
    f = (1-Q(3,25))/(1-delta-Q(2,25))*(1+3*eps)
    rows = [[Q(0)]*size for _ in range(size)]
    bias = [Q(7)]*(2*n)+[Q(1),f,Q(1)]*m
    for i in range(2*n):
        rows[i][i] = Q(1,8)
    u = [Q(1,5), Q(3,10), Q(1,5)]
    for j, clause in enumerate(clauses):
        start = 2*n+3*j
        for a,b in product(range(3),repeat=2):
            rows[start+a][start+b] = u[a]*u[b]+delta*(a == b)
        for literal in clause:
            for endpoint in [start,start+2]:
                rows[literal][endpoint] += eps
                rows[endpoint][literal] += eps
    assert all(sum(row)<Q(1,2) for row in rows)
    # Exact LDL test, independent of the proposed Schur bound.
    work = [list(row) for row in rows]
    for i in range(size):
        assert work[i][i]>0
        for j in range(i+1,size):
            for k in range(j,size):
                work[j][k] -= work[j][i]*work[k][i]/work[i][i]
                work[k][j] = work[j][k]
    return rows,bias


def fixed_masks(n, clauses):
    rows,bias = construct(n,clauses)
    for mask in product(range(2),repeat=n+len(clauses)):
        active = [2*i+mask[i] for i in range(n)]
        for j,b in enumerate(mask[n:]):
            start = 2*n+3*j
            active += [start+1] if b else [start,start+2]
        a = [[Q(i == j)-rows[i][j] for j in active] for i in active]
        vals = linear_solve(a,[bias[i] for i in active])
        x = [Q(0)]*len(rows)
        for i,v in zip(active,vals):
            x[i]=v
        y = [bias[i]+sum(a*b for a,b in zip(row,x)) for i,row in enumerate(rows)]
        predicted = tuple(int(y[2*i+1]>y[2*i]) for i in range(n))
        predicted += tuple(int(y[2*n+3*j+1]>y[2*n+3*j]) for j in range(len(clauses)))
        if predicted == mask:
            yield mask


def check():
    n=2
    choices = [c for k in range(4)
               for c in combinations_with_replacement(range(2*n),k)]
    count=0
    for length in range(3):
        for clauses in combinations_with_replacement(choices,length):
            expected = {bits+(0,)*length for bits in product(range(2),repeat=n)
                        if all(any(bits[i//2] == i%2 for i in c) for c in clauses)}
            assert set(fixed_masks(n,clauses)) == expected, clauses
            count += 1
    print(f"{count} positive definite SAT gadgets verified exactly")


if __name__ == "__main__":
    check()
