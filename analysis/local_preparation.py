"""Propagate local single faults to check Proposition 1 on connected graphs."""
from itertools import combinations, permutations

def sinks(nb, order):
    rank = {v:i for i,v in enumerate(order)}
    return sum(all(rank[v] > rank[u] for u in ns) for v,ns in enumerate(nb))


def counts(nb, order):
    # Propagate every single physical fault on a perfect background. For a
    # graph state a Pauli anticommutes with K_i iff its label shift has bit i.
    hood = [sum(1 << u for u in ns) for ns in nb]
    def label(j, pauli, mask):
        return (mask if pauli & 1 else 0) ^ (((pauli >> 1) & 1) << j)
    def escapes(v, delta, parity):
        state = 0
        for u in order:
            if ((state >> u) & 1) != (parity if u == v else 0):
                return 0
            if u == v:
                state ^= delta
        return int(state != 0)
    x = z = y = gates = readouts = 0
    for v,ns in enumerate(nb):
        for j in (v,*ns):
            star_neighbors = hood[v] if j == v else 1 << v
            def star(p):
                s = label(j,p,star_neighbors)
                return escapes(v,s & hood[v],(s >> v) & 1)
            x += star(1)
            z += star(2)
            y += star(3)
            readouts += escapes(v,0,1)
            for pair in range(1,16):
                shift = label(j,pair & 3,hood[j])
                toggle = (pair >> (3 if j == v else 2)) & 1
                gates += escapes(v,shift,toggle)
    return x,z,y,gates,readouts


def verify():
    ngraphs = norders = 0
    for n in range(2,6):
        links = list(combinations(range(n),2))
        for mask in range(1 << len(links)):
            nb = [set() for _ in range(n)]
            for i,(v,u) in enumerate(links):
                if (mask >> i) & 1:
                    nb[v].add(u)
                    nb[u].add(v)
            reached = {0}
            for _ in range(n):
                reached |= set().union(*(nb[v] for v in reached))
            if len(reached) != n:
                continue
            alpha = max(s.bit_count() for s in range(1 << n)
                        if all(not (mask >> i & 1 and s >> u & 1 and s >> v & 1)
                               for i,(u,v) in enumerate(links)))
            e = mask.bit_count()
            seen = set()
            for order in permutations(range(n)):
                t = sinks(nb,order)
                seen.add(t)
                assert counts(nb,order) == (t,e,0,2*(3*n+e+t),0)
                norders += 1
            assert min(seen) == 1 and max(seen) == alpha
            ngraphs += 1
    print('Connected graphs and permutations checked:', ngraphs,norders)


if __name__ == "__main__":
    verify()
