"""Exact audit of the Independent Set reduction for direction recognition.

For a graph H, join a universal center and assign it weight
K>1, with every old vertex of weight 1. The prefix exchange condition
holds exactly when every independent set of H has size at most K.
The general reduction is verified in ZcvidGraphRecognition.lean.
"""
from itertools import combinations
from fractions import Fraction as Q

from check_directional_exchange import exchange_patterns, failure, counterexample


def main():
    count = bad = 0
    for n in range(1,5):
        edges = list(combinations(range(n),2))
        for graph in range(1 << len(edges)):
            independent = {mask for mask in range(1 << n)
                           if all(not (graph>>k&1 and mask>>i&1 and mask>>j&1)
                                  for k,(i,j) in enumerate(edges))}
            alpha = max(s.bit_count() for s in independent)
            cone = independent | {1 << n}
            patterns = exchange_patterns(n+1,cone)
            for K in range(2,n+2):
                v = [Q(1)]*n+[Q(K)]
                witness = failure(patterns,v)
                assert (witness is None) == (alpha <= K), (n,graph,K,alpha)
                if witness is not None:
                    counterexample(n+1,cone,v,witness)
                    bad += 1
                count += 1
    print(f"{count} cone-graph recognition cases matched alpha(H)<=K")
    print(f"{bad} failed cases also produced exact positive rank-one counterexamples")


if __name__ == "__main__":
    main()
