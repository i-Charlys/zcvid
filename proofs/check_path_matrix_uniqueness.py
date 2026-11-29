"""Exact single-scale path uniqueness checks; Lean proves the classifier.

Positive-semidefinite matrices are generated as rational Gram matrices.
No SMT dependency: failures give direct rational zero/two-point witnesses.
"""
from fractions import Fraction as Q
from random import Random
from check_psd_uniqueness import all_fixed

FEASIBLE = {0,1,2,4,5}


def coefficients(M):
    a,c,d = M[0]
    _,g,e = M[1]
    _,_,f = M[2]
    den = (1-a)*(1-f)-d*d
    assert den > 0
    return (((1-c)*(1-f)-e*d)/den,
            ((1-c)*d-e*(1-a))/den,
            (-c*(1-f)+(1-e)*d)/den,
            (-c*d+(1-e)*(1-a))/den,
            (1-g)/(1-c),(1-g)/(1-e))


def classified_unique(M):
    A,B,C,D,U,V = coefficients(M)
    return A == U and B == 0 and C == 0 and D == V


def bad_bias(M):
    A,B,C,D,U,V = coefficients(M)
    assert not classified_unique(M)
    for k in range(61):
        small = Q(1,2**k)
        for left,right in [(Q(1),small),(small,Q(1))]:
            low = max(A*left+B*right,C*left+D*right)
            high = max(U*left,V*right)
            if low == high:
                continue
            assert high > 0
            middle = (max(low,Q(0))+high)/2 if low < high else (low+high)/2
            bias = [left,middle,right]
            answers = all_fixed(M,bias,FEASIBLE,[0,1,2])
            assert len(answers) == (0 if low < high else 2)
            return len(answers)
    raise AssertionError((M,coefficients(M)))


def main():
    rng = Random(20261206)
    psd_good = psd_bad = other_bad = family_good = signed = missing = multiple = 0
    for test in range(300):
        rows = [[Q(rng.randrange(-3,4)) for _ in range(3)] for _ in range(3)]
        K = [[sum(x*y for x,y in zip(left,right)) for right in rows] for left in rows]
        if test % 10 == 0:
            K = [[Q(test%4)]*3 for _ in range(3)]
        norm = max(sum(abs(x) for x in row) for row in K)
        M = [[x/(norm+Q(1,100)) for x in row] for row in K]
        uniform = all(x == M[0][0] for row in M for x in row)
        assert classified_unique(M) == uniform
        if uniform:
            psd_good += 1
            for _ in range(5):
                bias = [Q(rng.randrange(-10,11),3) for _ in range(3)]
                assert len(all_fixed(M,bias,FEASIBLE,[0,1,2])) == 1
                signed += 1
        else:
            result = bad_bias(M)
            psd_bad += 1
            missing += result == 0
            multiple += result == 2
    for _ in range(200):
        a,c,d,g,e,f = [Q(rng.randrange(-5,6)) for _ in range(6)]
        K = [[a,c,d],[c,g,e],[d,e,f]]
        norm = max(sum(abs(x) for x in row) for row in K)
        M = [[x/(norm+Q(1,100)) for x in row] for row in K]
        if not classified_unique(M):
            result = bad_bias(M)
            other_bad += 1
            missing += result == 0
            multiple += result == 2
    for numerator_g in range(-8,9):
        for numerator_c in range(-8,9):
            g,c = Q(numerator_g,40),Q(numerator_c,40)
            a = 1-(1-c)**2/(1-g)
            d = c*(1-c)/(1-g)
            M = [[a,c,d],[c,g,c],[d,c,a]]
            if max(sum(abs(x) for x in row) for row in M) >= 1:
                continue
            assert classified_unique(M)
            family_good += 1
            for _ in range(5):
                bias = [Q(rng.randrange(-10,11),3) for _ in range(3)]
                assert len(all_fixed(M,bias,FEASIBLE,[0,1,2])) == 1
                signed += 1
    example = [[Q(-1,80),Q(1,10),Q(9,80)],
               [Q(1,10),Q(1,5),Q(1,10)],
               [Q(9,80),Q(1,10),Q(-1,80)]]
    assert classified_unique(example) and example[0][0] < 0
    positive_example = [[Q(13,45),Q(1,5),Q(8,45)],
                        [Q(1,5),Q(1,10),Q(1,5)],
                        [Q(8,45),Q(1,5),Q(13,45)]]
    assert min(x for row in positive_example for x in row) > 0
    assert classified_unique(positive_example)
    vector = [Q(1),Q(-2),Q(0)]
    quadratic = sum(vector[i]*positive_example[i][j]*vector[j]
                    for i in range(3) for j in range(3))
    assert quadratic == Q(-1,9)
    print(f"{psd_good} uniform and {psd_bad} nonuniform PSD path matrices matched the exact fixed-scale criterion")
    print(f"{other_bad} further symmetric path matrices produced counterexamples")
    print(f"{family_good} matrices in the non-PSD-permitted family passed; {signed} signed inputs had unique solutions")
    print(f"{missing} exact positive-input no-solution witnesses and {multiple} two-solution witnesses")


if __name__ == '__main__':
    main()
