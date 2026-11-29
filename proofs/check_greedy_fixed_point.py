"""Enumerate rational fixed points independently of the Boolean clause test."""
from fractions import Fraction
from itertools import combinations_with_replacement, product


def matrix(n, clauses):
    size = 2 * (n + len(clauses))
    rows = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    weight = Fraction(1, 8)
    for i in range(2 * n):
        rows[i][i] = weight
    for j, clause in enumerate(clauses):
        left = 2 * (n + j)
        rows[left + 1][left] = weight
        for literal in clause:
            rows[left + 1][literal] += weight
    return rows


def fixed_masks(rows):
    for mask in product(range(2), repeat=len(rows) // 2):
        x = [Fraction(0)] * len(rows)
        for i, row in enumerate(rows):
            if mask[i // 2] == i % 2:
                # The matrix is lower triangular, including its diagonal.
                x[i] = (7 + sum(row[j] * x[j] for j in range(i))) / (1 - row[i])
        y = [7 + sum(a * b for a, b in zip(row, x)) for row in rows]
        if all(side == int(y[2*i+1] > y[2*i]) for i, side in enumerate(mask)):
            yield mask


def check():
    n = 2
    clauses = [c for k in range(1, 4)
               for c in combinations_with_replacement(range(2*n), k)]
    count = 0
    for length in range(3):
        for formula in combinations_with_replacement(clauses, length):
            expected = {bits + (1,) * length for bits in product(range(2), repeat=n)
                        if all(any(bits[v//2] == v % 2 for v in c) for c in formula)}
            assert set(fixed_masks(matrix(n, formula))) == expected, formula
            count += 1
    print(f"{count} formulas verified")


if __name__ == "__main__":
    check()
