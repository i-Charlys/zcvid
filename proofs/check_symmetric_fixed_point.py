"""Exact branch enumeration for the symmetric SAT construction."""
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product


def matrix(n, clauses, diagonal=Q(1, 8)):
    size = 2 * (n + len(clauses))
    rows = [[Q(0) for _ in range(size)] for _ in range(size)]
    eps = diagonal / (16 * (len(clauses) + 1))
    for i in range(2*n):
        rows[i][i] = diagonal
    for j, clause in enumerate(clauses):
        left = 2 * (n+j)
        rows[left][left+1] = rows[left+1][left] = eps**2
        for literal in clause:
            rows[left+1][literal] += eps
            rows[literal][left+1] += eps
    assert all(rows[i][j] == rows[j][i] for i in range(size) for j in range(size))
    assert all(sum(row) < Q(1, 2) for row in rows)
    return rows


def linear_solve(a, b):
    aug = [list(row) + [rhs] for row, rhs in zip(a, b)]
    for i in range(len(aug)):
        pivot = aug[i][i]
        assert pivot
        aug[i] = [v / pivot for v in aug[i]]
        for j in range(len(aug)):
            if j != i:
                factor = aug[j][i]
                aug[j] = [v-factor*w for v, w in zip(aug[j], aug[i])]
    return [row[-1] for row in aug]


def fixed_masks(rows):
    for mask in product(range(2), repeat=len(rows)//2):
        selected = [2*i+b for i, b in enumerate(mask)]
        a = [[Q(i == j) - rows[i][j] for j in selected] for i in selected]
        active = linear_solve(a, [Q(7)] * len(selected))
        x = [Q(0)] * len(rows)
        for i, v in zip(selected, active):
            x[i] = v
        y = [7 + sum(a*b for a,b in zip(row,x)) for row in rows]
        if all(b == int(y[2*i+1] > y[2*i]) for i,b in enumerate(mask)):
            yield mask


def general_fixed_points(rows, bias, edges):
    """Check all coordinate supports against the graph's normal greedy entry."""
    size = len(rows)
    for bits in product(range(2), repeat=size):
        active = [i for i in range(size) if bits[i]]
        a = [[Q(i == j)-rows[i][j] for j in active] for i in active]
        values = linear_solve(a, [bias[i] for i in active])
        x = [Q(0)] * size
        for i, v in zip(active, values):
            x[i] = v
        y = [bias[i]+sum(a*b for a,b in zip(row,x)) for i,row in enumerate(rows)]
        chosen = set()
        for i in sorted(range(size), key=lambda i: (-y[i], i)):
            if all(tuple(sorted((i,j))) not in edges for j in chosen):
                chosen.add(i)
        projected = [y[i] if i in chosen else Q(0) for i in range(size)]
        if x == projected:
            yield x


def check_induced_paths():
    all_edges = list(combinations(range(4), 2))
    count = 0
    for bits in product(range(2), repeat=len(all_edges)):
        edges = {e for e,b in zip(all_edges,bits) if b}
        witness = next(((a,b,c) for a,b,c in product(range(4),repeat=3)
                        if len({a,b,c}) == 3
                        and tuple(sorted((a,b))) in edges
                        and tuple(sorted((b,c))) in edges
                        and tuple(sorted((a,c))) not in edges), None)
        if witness is None:
            continue
        for scale in [Q(1,5), Q(1,100), Q(1,1000000)]:
            a,b,c = witness
            u = [Q(0)] * 4
            u[a] = u[c] = scale
            u[b] = 3*scale/2
            lower = (1-2*u[a]*u[b])/(1-2*u[a]**2)
            upper = (1-u[b]**2)/(1-u[a]*u[b])
            assert lower < upper
            bias = [Q(1,100)] * 4
            bias[a] = bias[c] = 1
            bias[b] = (lower+upper)/2
            rows = [[v*w for w in u] for v in u]
            assert not list(general_fixed_points(rows,bias,edges))
            count += 1
    print(f"{count} induced-path embeddings verified through full greedy projection")


def check():
    n = 2
    clauses = [c for k in range(4)
               for c in combinations_with_replacement(range(2*n), k)]
    count = 0
    for diagonal in [Q(1,8), Q(1,1024), Q(1,1048576)]:
        for length in range(3):
            for formula in combinations_with_replacement(clauses, length):
                expected = {bits + (1,) * length for bits in product(range(2), repeat=n)
                            if all(any(bits[v//2] == v % 2 for v in c) for c in formula)}
                assert set(fixed_masks(matrix(n,formula,diagonal))) == expected, formula
                count += 1
    print(f"{count} symmetric constructions verified with exact rational arithmetic")


if __name__ == "__main__":
    check()
    check_induced_paths()
