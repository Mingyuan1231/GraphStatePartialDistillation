"""Fixed 36-site graph set. Vertex identifiers in the data are one-based."""
from pathlib import Path
import csv, random
HERE=Path(__file__).resolve().parent
N=36
SQUARE={(i,i+1) for i in range(1,N+1) if i%6} | {(i,i+6) for i in range(1,31)}
BRIDGE=SQUARE-{(i,i+1) for i in range(3,36,6) if i!=15}

def connected(edges):
    adj=[[] for _ in range(N+1)]
    for a,b in edges:
        adj[a].append(b); adj[b].append(a)
    seen={1}
    todo=[1]
    while todo:
        for v in adj[todo.pop()]:
            if v not in seen:
                seen.add(v); todo.append(v)
    return len(seen)==N

def rewire(seed):
    rng=random.Random(seed)
    edges=SQUARE.copy()
    for _ in range(3600):
        (a,b),(c,d)=rng.sample(sorted(edges),2)
        if len({a,b,c,d})<4: continue
        if rng.getrandbits(1): c,d=d,c
        swapped={tuple(sorted(pair)) for pair in ((a,c),(b,d))}
        if edges & swapped: continue
        trial=(edges-{(a,b),tuple(sorted((c,d)))}) | swapped
        if connected(trial): edges=trial
    return edges

def degrees(edges):
    return [sum(i in e for e in edges) for i in range(1,N+1)]

def generate():
    graphs=[SQUARE,BRIDGE]+[rewire(836000+i) for i in range(1,11)]
    assert len(set(map(frozenset,graphs)))==len(graphs)
    assert len(BRIDGE)==55 and len(SQUARE)==60
    with (HERE/'edges.csv').open('w',newline='') as out:
        w=csv.writer(out,lineterminator="\n")
        w.writerow(('graph','a','b'))
        for k,edges in enumerate(graphs):
            assert connected(edges) and all(1<=a<b<=N for a,b in edges)
            assert k==1 or degrees(edges)==degrees(SQUARE)
            for a,b in sorted(edges): w.writerow((k,a,b))
if __name__=='__main__': generate()
