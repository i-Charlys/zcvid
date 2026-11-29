"""Exhaustive hereditary-system audit and exact rank-one counterexamples."""
from fractions import Fraction as Q
from itertools import permutations


def greedy(order, feasible):
    chosen = 0
    for i in order:
        if chosen | (1 << i) in feasible:
            chosen |= 1 << i
    return chosen


def matroid(n, feasible):
    return all(any(a | (1 << i) in feasible
                   for i in range(n) if b >> i & 1 and not a >> i & 1)
               for a in feasible for b in feasible if a.bit_count() < b.bit_count())


def bad_swap(n, feasible, orders):
    for order in orders:
        s = greedy(order, feasible)
        for j in range(n-1):
            other = list(order)
            other[j], other[j+1] = other[j+1], other[j]
            t = greedy(other, feasible)
            pair = (1 << order[j]) | (1 << order[j+1])
            extra = (s ^ t) & ~pair
            if extra:
                if not s & extra:
                    order, other, s, t = tuple(other), list(order), t, s
                lost = s & ~t & ~pair
                k = next(i for i in range(n) if lost >> i & 1)
                return order, j, s, t, k
    return None


def witness(n, feasible, data):
    order, j, s, t, k = data
    slopes = [Q(1)] * n
    slopes[order[j+1]] = 2
    slopes[k] = 16*n*n
    weights = [Q(0)] * n
    for pos, i in enumerate(order):
        weights[i] = n+1-pos
    weights[order[j+1]] = weights[order[j]]
    scale = 1 / (100*n*sum(a*b for a,b in zip(slopes, weights)))
    u = [scale*a for a in slopes]
    signal = lambda mask: sum(u[i]*weights[i] for i in range(n) if mask >> i & 1)
    assert signal(s) > signal(t)
    threshold = (signal(s)+signal(t))/2
    bias = [w-a*threshold for w,a in zip(weights,u)]
    assert min(bias) > 0
    assert max(u)*sum(u) < Q(1,1000)
    for mask in feasible:
        numerator = sum(u[i]*bias[i] for i in range(n) if mask >> i & 1)
        denominator = 1-sum(u[i]**2 for i in range(n) if mask >> i & 1)
        value = numerator / denominator
        scores = [b+a*value for b,a in zip(bias,u)]
        output = greedy(sorted(range(n), key=lambda i: (-scores[i], i)), feasible)
        assert output != mask, (feasible, data, mask)
    return u, bias


def hereditary_systems(n):
    if n == 0:
        return [frozenset({0})]
    previous = hereditary_systems(n-1)
    bit = 1 << (n-1)
    return [frozenset(lower | {s | bit for s in upper})
            for lower in previous
            for upper in [frozenset(), *previous] if upper <= lower]


def check(n):
    orders = list(permutations(range(n)))
    total = good = counterexamples = 0
    # All nonempty hereditary families on the labeled ground set.
    for feasible in hereditary_systems(n):
        total += 1
        is_matroid = matroid(n, feasible)
        obstruction = bad_swap(n, feasible, orders)
        assert (obstruction is None) == is_matroid
        if is_matroid:
            good += 1
        else:
            witness(n, feasible, obstruction)
            counterexamples += 1
    print(f"n={n}: {total} hereditary systems, {good} matroids, "
          f"{counterexamples} exact rank-one counterexamples")


if __name__ == "__main__":
    for n in range(1,6):
        check(n)
