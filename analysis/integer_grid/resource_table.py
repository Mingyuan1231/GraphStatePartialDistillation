"""Reproduce the fidelity, acceptance and auxiliary qubit columns of Table I.

Compute the conditional fidelity and the cost per accepted output at each
setting before averaging. The CSV stores both probabilities in percent.

The random columns in four_graphs.csv already average over permutations
for a new draw on each attempt. For fixed sequences we replay the exact
kernels of src/exact_walsh_reference.jl, charging a check only when reached.
"""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
GRAPHS = {
    "primary7": [(1, 2), (2, 3), (2, 4), (3, 5), (4, 5), (5, 6), (6, 7)],
    "depth2_tree": [(i // 2, i) for i in range(2, 8)],
    "rgs_k6": ([(i, j) for i in range(1, 7) for j in range(i + 1, 7)]
               + [(i, i + 6) for i in range(1, 7)]),
    "cluster_3x4": ([(i, i + 1) for i in range(1, 13) if i % 4]
                    + [(i, i + 4) for i in range(1, 9)]),
}
METHODS = ("uniform", "immediate", "look2", "pairs")


def topology(edges):
    n = max(max(e) for e in edges)
    adj = np.zeros((n, n), dtype=int)
    for i, j in edges:
        adj[i - 1, j - 1] = adj[j - 1, i - 1] = 1
    indices = np.arange(1 << n)
    masks = 1 << np.arange(n)
    bits = ((indices[:, None] & masks) != 0).astype(int)
    neighbors = bits @ adj
    support = adj + np.eye(n, dtype=int)
    counts = ((bits | (neighbors % 2)) @ support).T
    return support.sum(axis=0), counts, neighbors.T > 0, indices ^ masks[:, None]


def evaluate(row, topo):
    m, counts, flag, flip = topo
    n = len(m)
    f0, fa, p = (float(row[k]) for k in ("F0", "FA", "p"))
    alpha = 1 - 16 * p / 15
    kappa = fa - (1 - fa) / (2**m - 1)
    a = 0.5 * alpha**counts * np.where(flag, kappa[:, None], 1.0)
    b = 0.5 * kappa * (alpha * (1 - 2*p))**m
    initial = np.full(1 << n, f0 - (1 - f0) / ((1 << n) - 1))
    initial[0] = 1.0

    results = []
    for method in METHODS:
        if method == "uniform":
            f, prob, aux = (float(row["uniform_" + k])
                            for k in ("fidelity", "acceptance", "aux_qubits"))
        else:
            order = [int(v) - 1 for v in row[method + "_order"].split("-")]
            assert sorted(order) == list(range(n))
            x = initial
            charge = 0.0
            for v in order:
                charge += m[v] * x[0]  # x[0] is the probability of reaching v.
                x = a[v] * x + b[v] * x[flip[v]]
            prob = x[0]
            aux = charge / prob
            f = x.mean() / prob
            assert abs(f - float(row[method])) < 1e-11
            if method == "pairs":
                assert abs(prob - float(row["rank1_acceptance"])) < 1e-12
                assert abs(aux - float(row["rank1_aux_qubits"])) < 1e-9
        assert 0 < prob <= 1 and aux >= m.sum() - 1e-9
        results.append((prob, aux, f, prob * f))
    return np.array(results)


def main():
    with (DATA / "four_graphs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    table = []
    grid = {(i / 100, j / 1000) for i in range(80, 101) for j in range(0, 21, 2)}
    for graph, edges in GRAPHS.items():
        group = [r for r in rows if r["graph"] == graph]
        settings = [(float(r["FA"]), float(r["p"])) for r in group]
        assert len(group) == len(grid) and set(settings) == grid
        assert all(float(r["F0"]) == 0.8 for r in group)
        topo = topology(edges)
        results = np.stack([evaluate(r, topo) for r in group])
        # Apply the same strict, unrounded fidelity criterion to every strategy
        # at this graph and setting, including the accepted random ensemble.
        f0 = np.array([float(r["F0"]) for r in group])
        keep = (results[:, :, 2] > f0[:, None]).all(axis=1)
        count = int(keep.sum())
        if not count:
            raise ValueError(f"No common purification settings for {graph}")
        selected = results[keep]
        # Average the three metrics separately over the same retained settings.
        for method, (prob, aux, fidelity, _) in zip(METHODS, selected.mean(axis=0)):
            table.append((graph, method, count, fidelity * 100, prob * 100, aux))
    with (DATA / "resource_table.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("graph", "method", "common_settings",
                         "mean_conditional_fidelity_percent", "mean_acceptance_percent",
                         "mean_auxiliary_qubits_per_accepted_output"))
        writer.writerows(table)
    print("Graph         Method       N   Fcond (%)  Pacc (%)  Aux/accepted")
    for name, method, count, fidelity, prob, aux in table:
        print(f"{name:13} {method:10} {count:3d}   {fidelity:7.2f}   {prob:7.2f}    {aux:8.3f}")


if __name__ == "__main__":
    main()
