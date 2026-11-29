"""Exact checks for loss of multiplicity under stronger path feedback.

The universal at-most-one implication and a concrete no-solution example
are proved over the reals in ZcvidPathMultiplicityPhase.lean. The weak
coexistence examples below are exact finite experiments.
"""
from fractions import Fraction as Q
from random import Random

from check_rank_one_search import fixed_points, exhaustive_points


def main():
    feasible = {0,1,2,4,5}  # path 0--1--2
    rng = Random(20261203)
    missing = multiple = single = 0
    for k in range(1,214):
        h = Q(k,1000)
        z = h*h
        assert 22*z < 1
        u = [3*h,3*h,2*h]
        upper = (1-6*z)/(1-9*z)
        lower = (1-13*z+3*z/2)/(1-15*z)
        assert 0 < upper < lower
        bias = [Q(1,2),Q(1),(lower+upper)/2]
        assert not fixed_points(3,feasible,u,bias)
        assert not exhaustive_points(3,feasible,u,bias,[0,1,2])
        missing += 1
        if 27*z < 1:
            left = (1-27*z)/(6*(1-9*z))
            lower = (1-13*z+3*z*left)/(1-15*z)
            assert 0 < left < 1 and lower < upper
            bias = [left,Q(1),(lower+upper)/2]
            points = fixed_points(3,feasible,u,bias)
            assert len(points) == 2
            assert points == exhaustive_points(3,feasible,u,bias,[0,1,2])
            multiple += 1
        else:
            for _ in range(25):
                bias = [Q(rng.randrange(1,101),rng.randrange(1,31)) for _ in range(3)]
                points = exhaustive_points(3,feasible,u,bias,[0,1,2])
                assert len(points) <= 1
                single += 1
    assert not fixed_points(3,feasible,[Q(3,5),Q(3,5),Q(2,5)],
                            [Q(1,2),Q(1),Q(203,160)])
    print(f"{missing} spectral scales had explicit positive inputs without fixed points")
    print(f"{multiple} weak-scale inputs had exactly two fixed points")
    print(f"{single} strong-scale inputs had at most one fixed point")


if __name__ == "__main__":
    main()
