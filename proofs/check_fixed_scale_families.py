"""Exact rational tests for fixed-scale spectral complete-graph and star theorems."""
from fractions import Fraction as Q
from itertools import combinations
from random import Random

from check_psd_uniqueness import all_fixed, inverse, mul
from check_spectral_uniqueness import complement, positive_definite, positive_semidefinite


def feasible_from_edges(n, edges):
    return {
        s for s in range(1 << n)
        if all(not ((s >> i & 1) and (s >> j & 1)) for i, j in edges)
    }


def random_spectral_psd(rng, n, uniform=False, rank_one=False):
    if uniform:
        val = Q(rng.randrange(0, n + 2), max(1, (n + 2) * n))
        if val * n >= 1:
            val = Q(1, n + 1)
        M = [[val for _ in range(n)] for _ in range(n)]
        assert positive_semidefinite(M) and positive_definite(complement(M))
        return M
    if rank_one:
        u = [Q(rng.randrange(-3, 4)) for _ in range(n)]
        if len(set(u)) <= 1:
            u[0] += 1
        K = [[a * b for b in u] for a in u]
    else:
        r = rng.randrange(1, n + 1)
        rows = [[Q(rng.randrange(-3, 4)) for _ in range(r)] for _ in range(n)]
        K = [[sum(a * b for a, b in zip(left, right)) for right in rows] for left in rows]
        if all(K[i] == K[0] for i in range(n)):
            K[0][0] += 1
    low = Q(0)
    high = 1 / (max(K[i][i] for i in range(n)) + Q(1, 20))
    for _ in range(14):
        mid = (low + high) / 2
        scaled = [[mid * a for a in row] for row in K]
        if positive_definite(complement(scaled)):
            low = mid
        else:
            high = mid
    if low == 0:
        low = Q(1, max(1, sum(abs(a) for row in K for a in row) + 2))
    M = [[low * a for a in row] for row in K]
    assert positive_semidefinite(M) and positive_definite(complement(M))
    return M


def universal_pair_witness(M, p, q):
    n = len(M)
    A = 1 - M[p][p]
    B = 1 - M[q][q]
    C = 1 - M[p][q]
    assert (B / C) < (C / A)
    t = (B / C + C / A) / 2
    xp = 1 / A
    xq = t / B
    bias = []
    for i in range(n):
        if i == p:
            bias.append(Q(1))
        elif i == q:
            bias.append(t)
        else:
            bias.append(min((1 - M[i][p]) * xp, (1 - M[i][q]) * xq) / 2)
    x = tuple(xp if i == p else Q(0) for i in range(n))
    y = tuple(xq if i == q else Q(0) for i in range(n))
    assert all(b > 0 for b in bias)
    return bias, x, y


def star_witness(M, c, feasible, priority):
    n = len(M)
    leaves = [j for j in range(n) if j != c]
    m_size = len(leaves)
    B_L = [[Q(i == j) - M[leaves[i]][leaves[j]] for j in range(m_size)] for i in range(m_size)]
    A_L = inverse(B_L)
    U = [(1 - M[c][c]) / (1 - M[j][c]) for j in leaves]
    W = []
    for idx in range(m_size):
        rhs = [Q(r == idx) - M[leaves[r]][c] for r in range(m_size)]
        W.append(mul(A_L, rhs))

    for k in range(m_size):
        bL = [Q(1) if r == k else U[k] / (2 * U[r]) for r in range(m_size)]
        for step in range(25):
            SL = max(sum(a * b for a, b in zip(w_row, bL)) for w_row in W)
            SC = max(U[r] * bL[r] for r in range(m_size))
            if SL != SC:
                m = (max(SL, Q(0)) + SC) / 2 if SL < SC else (SC + SL) / 2
                bias = [m if i == c else bL[leaves.index(i)] for i in range(n)]
                assert all(v > 0 for v in bias)
                ans = all_fixed(M, bias, feasible, priority)
                if len(ans) != 1:
                    return len(ans)
            bL[(k + step + 1) % m_size] += Q(1, 7 * (step + 2))
    raise AssertionError("Failed to witness star fixed-scale failure on non-uniform edges")


def main():
    rng = Random(20261209)
    kn_uniform = kn_nonuniform = kn_beyond_row = 0
    univ_noncomplete = 0
    star_uniform = star_zero = star_two = star_beyond_row = 0

    # 1. Complete graphs K_n for n in {2, 3, 4, 5}.
    for test in range(160):
        n = 2 + (test % 4)
        edges = list(combinations(range(n), 2))
        feasible = feasible_from_edges(n, edges)
        priority = list(range(n))
        rng.shuffle(priority)
        uniform = (test % 5 == 0)
        M = random_spectral_psd(rng, n, uniform=uniform, rank_one=(test % 3 == 0))
        if max(sum(abs(a) for a in row) for row in M) >= 1:
            kn_beyond_row += 1
        if uniform:
            for _ in range(4):
                bias = [Q(rng.randrange(-9, 10), 4) for _ in range(n)]
                assert len(all_fixed(M, bias, feasible, priority)) == 1
            kn_uniform += 1
        else:
            p, q = next((i, j) for i in range(n) for j in range(i + 1, n) if M[i] != M[j])
            bias, x, y = universal_pair_witness(M, p, q)
            ans = all_fixed(M, bias, feasible, priority)
            assert len(ans) >= 2 and x in ans and y in ans
            kn_nonuniform += 1

    # 2. Non-complete graphs with two conflicting universal vertices (n in {4, 5}).
    for test in range(60):
        n = 4 + (test % 2)
        p, q = rng.sample(range(n), 2)
        edges = set()
        for u in range(n):
            if u != p:
                edges.add((min(p, u), max(p, u)))
            if u != q:
                edges.add((min(q, u), max(q, u)))
        # Keep non-complete by omitting at least one non-(p,q) edge.
        others = [e for e in combinations(range(n), 2) if e not in edges]
        if len(others) > 1:
            for e in rng.sample(others, len(others) // 2):
                edges.add(e)
        feasible = feasible_from_edges(n, sorted(edges))
        priority = list(range(n))
        rng.shuffle(priority)
        M = random_spectral_psd(rng, n, uniform=False, rank_one=(test % 2 == 0))
        if M[p] == M[q]:
            # Force unequal rows on (p,q) while staying in 0 <= M < I.
            M = random_spectral_psd(rng, n, uniform=False, rank_one=False)
            while M[p] == M[q]:
                M = random_spectral_psd(rng, n, uniform=False, rank_one=False)
        bias, x, y = universal_pair_witness(M, p, q)
        ans = all_fixed(M, bias, feasible, priority)
        assert len(ans) >= 2 and x in ans and y in ans
        univ_noncomplete += 1

    # 3. General stars K_{1,m} with arbitrary center and arbitrary priority (n in {2, 3, 4, 5}).
    for test in range(180):
        n = 2 + (test % 4)
        c = rng.randrange(n)
        edges = [(min(c, j), max(c, j)) for j in range(n) if j != c]
        feasible = feasible_from_edges(n, edges)
        priority = list(range(n))
        rng.shuffle(priority)
        uniform = (test % 6 == 0)
        M = random_spectral_psd(rng, n, uniform=uniform, rank_one=(test % 3 == 1))
        edge_equal = all(M[i] == M[j] for i, j in edges)
        assert edge_equal == all(M[j] == M[c] for j in range(n))
        if max(sum(abs(a) for a in row) for row in M) >= 1:
            star_beyond_row += 1
        if edge_equal:
            for _ in range(4):
                bias = [Q(rng.randrange(-11, 12), 5) for _ in range(n)]
                assert len(all_fixed(M, bias, feasible, priority)) == 1
            star_uniform += 1
        else:
            count = star_witness(M, c, feasible, priority)
            if count == 0:
                star_zero += 1
            else:
                assert count >= 2
                star_two += 1

    print(
        f"K_n: {kn_uniform} uniform signed-unique, {kn_nonuniform} nonuniform multi-fixed "
        f"({kn_beyond_row} beyond row bound)"
    )
    print(f"Non-complete graphs with unequal universal pair: {univ_noncomplete} exact two-fixed witnesses")
    print(
        f"Stars K_{{1,m}}: {star_uniform} uniform signed-unique, "
        f"{star_zero} no-solution and {star_two} multi-fixed witnesses "
        f"({star_beyond_row} beyond row bound)"
    )


if __name__ == "__main__":
    main()
