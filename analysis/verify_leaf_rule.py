"""Check the weak-noise order dependence against individual physical faults.

Run python analysis/verify_leaf_rule.py.  No search data are changed.
The calculation works in integer units after clearing the rate denominators.
"""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import lcm
from functools import cache


def graph(n, edges):
    neighbors = [0] * n
    for i, j in edges:
        neighbors[i] |= 1 << j
        neighbors[j] |= 1 << i
    return tuple(neighbors)


def sites(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def verify(neighbors, w, a, g, m):
    # w is the weight of any nonzero initial label relative to the ideal one.
    # a, g, and m multiply the star, depolarizing, and readout error rates.
    n = len(neighbors)
    num, den = w.numerator, w.denominator
    scale = lcm(15, *(2 ** (v.bit_count() + 1) - 1 for v in neighbors))
    events = []
    for v, hood in enumerate(neighbors):
        support = hood | (1 << v)
        faults = []
        star_rate = a * (scale // ((1 << support.bit_count()) - 1))
        for label in range(1, 1 << support.bit_count()):
            pattern = sum(((label >> h) & 1) << u for h, u in enumerate(sites(support)))
            faults.append((pattern & hood, (pattern >> v) & 1, star_rate))
        for j in sites(support):
            faults.append((0, 1, m * scale))
            for x, z, x_aux, z_aux in product((0, 1), repeat=4):
                if x or z or x_aux or z_aux:
                    shift = (neighbors[j] * x) ^ (z << j)
                    parity = z_aux if j == v else x_aux
                    faults.append((shift, parity, g * (scale // 15)))
        events.append(faults)

    @cache
    def event_loss(v, before):
        loss = 0
        for shift, parity, rate in events[v]:
            initial = (shift & ~(before | (1 << v))) | (parity << v)
            if initial ^ shift:
                loss += rate * (num if initial else den)
        return loss

    def score(order):
        s = 0
        before = 0
        for v in order:
            k = (neighbors[v] & before).bit_count()
            d = neighbors[v].bit_count()
            s += a * ((1 << k) - 1) * (scale // ((1 << (d + 1)) - 1))
            if k == d and d > 0:
                s += 2 * g * (scale // 15)
            before |= 1 << v
        return s

    leaves = [(v, next(sites(h))) for v, h in enumerate(neighbors)
              if h.bit_count() == 1 and neighbors[next(sites(h))].bit_count() > 1]
    values = {}
    offset = None
    for order in permutations(range(n)):
        before = loss = 0
        for v in order:
            loss += event_loss(v, before)
            before |= 1 << v
        remainder = loss - (den - num) * score(order) + num * score(order[::-1])
        if offset is None:
            offset = remainder
        assert remainder == offset
        values[order] = loss
    if a > 0 and w <= 1:
        for order, loss in values.items():
            for u, v in leaves:
                if order.index(u) > order.index(v):
                    moved = list(order)
                    moved.remove(u)
                    moved.insert(moved.index(v), u)
                    assert values[tuple(moved)] < loss
    return values


def main():
    edges = list(combinations(range(4), 2))
    cases = [(Fraction(0), 1, 0, 0), (Fraction(0), 0, 1, 0),
             (Fraction(1, 60), 2, 3, 5), (Fraction(1), 1, 1, 1)]
    for mask in range(1 << len(edges)):
        neighbors = graph(4, (edges[i] for i in sites(mask)))
        for args in cases:
            verify(neighbors, *args)
    print("All labeled four-vertex graphs and orders passed.")


if __name__ == "__main__":
    main()
