"""Independent exact polyhedral audit of the rank-one P3 classification."""
from fractions import Fraction as Q
from itertools import combinations, product

from check_rank_one_search import fixed_points


def bad_bias(a, c, b):
    den = 1-c*(a+b)
    left_corner = (1-a*(a+b))/den
    right_corner = (1-b*(a+b))/den
    left_threshold = (1-a*c)/(1-c*c)
    right_threshold = (1-b*c)/(1-c*c)
    if a < c:
        q = (left_corner+left_threshold)/(2*left_corner)
    else:
        q = (right_corner+right_threshold)/(2*right_corner)
    assert 0 < q < 1
    return (q*left_corner, Q(1), q*right_corner)


def polyhedral_obstruction(a, c, b):
    """Scale center bias to 1. Optimize both leaf biases over the closed
    region where the leaf branch would choose the center instead.

    The two dominance inequalities and four box inequalities are linear.
    Under sum(u)<1, each bias in this region is below 4. A strict violation
    of a center threshold yields an interior nonexistence witness by mixing
    with small positive leaf biases. Vertex enumeration is independent of
    the proposed parameter criterion and of the explicit bad-bias formula.
    """
    d = 1-a*a-b*b
    lines = [(-Q(1), Q(0), Q(0)), (Q(0), -Q(1), Q(0)),
             (Q(1), Q(0), Q(4)), (Q(0), Q(1), Q(4)),
             (1-b*b-a*c, -b*(c-a), d),
             (-a*(c-b), 1-a*a-b*c, d)]
    vertices = []
    for (p, q, r), (s, t, v) in combinations(lines, 2):
        determinant = p*t-q*s
        if not determinant:
            continue
        x = (r*t-q*v)/determinant
        y = (p*v-r*s)/determinant
        if all(P*x+R*y <= V for P, R, V in lines):
            vertices.append((x, y))
    assert vertices
    A, B = (1-a*c)/(1-c*c), (1-b*c)/(1-c*c)
    return any(x > A or y > B for x, y in vertices)


def main():
    count = witnesses = 0
    priority = [0,1,2]
    feasible = {0,1,2,4,5}
    for a, c, b in product([Q(i,40) for i in range(1,15)], repeat=3):
        if a+c+b >= 1:
            continue
        middle = min(a,b) < c < a+b
        assert polyhedral_obstruction(a,c,b) == middle, (a,c,b)
        if middle:
            bias = bad_bias(a,c,b)
            assert min(bias) > 0
            assert not fixed_points(3,feasible,[a,c,b],bias,priority)
            # The witness has strict violations, so changing tie priority
            # must not create a solution.
            assert not fixed_points(3,feasible,[a,c,b],bias,[2,1,0])
            witnesses += 1
        else:
            for bias in [(Q(1),Q(1),Q(1)), (Q(1,10),Q(1),Q(3,2))]:
                assert fixed_points(3,feasible,[a,c,b],bias,priority)
        count += 1
    print(f"{count} exact P3 parameter triples matched the polyhedral phase criterion")
    print(f"{witnesses} explicit positive bad biases verified by the full rank-one solver")

    # Every induced P3 passes, while the complete P4 fails.
    u = [Q(1,1000),Q(1,1000),Q(2,1000),Q(3,1000)]
    w = [Q(5),Q(6),Q(6),Q(4)]
    bias = [score-weight*Q(35,2000) for score,weight in zip(w,u)]
    path_four = {s for s in range(16) if not (s&1 and s&2)
                 and not (s&2 and s&4) and not (s&1 and s&8)}
    assert not fixed_points(4,path_four,u,bias,[2,1,0,3])
    assert max(u)*sum(u) == Q(21,1000000)
    assert u[1] <= min(u[0],u[2]) and u[0] <= min(u[1],u[3])
    print("P4 counterexample passes both induced-P3 universal criteria and has no fixed point")


if __name__ == "__main__":
    main()
