"""Exact audit of the K2,2 restoration threshold h=1/6."""
from fractions import Fraction as Q
from random import Random

from check_rank_one_search import fixed_points, exhaustive_points


FEASIBLE = {0,1,2,4,5,8,10}
PRIORITY = [0,2,1,3]


def parameters(h):
    return [3*h,2*h,3*h,2*h]


def bad_bias(h):
    square = h*h
    low_ratio = (1-15*square)/(1-18*square)
    high_ratio = (1-8*square)/(1-12*square)
    middle = (low_ratio+high_ratio)/2
    epsilon = (1-36*square)/(12*(1-12*square))
    assert 0 < epsilon < 1 and 0 < middle
    return [Q(1),middle,epsilon,middle]


def main():
    rng = Random(20261130)
    weak = strong = 0
    scales = sorted({Q(k,1000) for k in range(1,197)} | {Q(1,6),Q(1,12)})
    for h in scales:
        assert 26*h*h < 1
        u = parameters(h)
        if 36*h*h < 1:
            bias = bad_bias(h)
            assert not fixed_points(4,FEASIBLE,u,bias,PRIORITY)
            assert not exhaustive_points(4,FEASIBLE,u,bias,PRIORITY)
            weak += 1
        else:
            for _ in range(25):
                bias = [Q(rng.randrange(1,1000),rng.randrange(1,100)) for _ in range(4)]
                actual = fixed_points(4,FEASIBLE,u,bias,PRIORITY)
                expected = exhaustive_points(4,FEASIBLE,u,bias,PRIORITY)
                assert actual == expected and actual
                strong += 1
            # Approach the limiting positive-input boundary at the exact threshold.
            for denominator in [10,1000,1000000]:
                bias = [Q(1),Q(7,6),Q(1,denominator),Q(7,6)]
                assert fixed_points(4,FEASIBLE,u,bias,PRIORITY)
                strong += 1
    assert bad_bias(Q(1,12)) == [Q(1),Q(949,924),Q(3,44),Q(949,924)]
    print(f"{weak} weak scales produced explicit positive inputs without fixed points")
    print(f"{strong} strong-scale instances, including h=1/6, had exact fixed points")


if __name__ == "__main__":
    main()
