"""Aggregate the independent evaluation of the 36-qubit sequences (Table II)."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
F0 = 0.60


def evaluate(g):
    with (HERE / "independent" / f"g{g}_60_96_10.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["method"] for r in rows] == ["PM"] * 64 + [f"r{i}" for i in range(1, 129)]
    assert len({r["sequence"] for r in rows[:64]}) == 1
    counts = np.array([[int(r[k]) for k in ("records", "input_zero", "output_zero", "both_zero")]
                       for r in rows])
    assert (counts[:64, 0] == 2**19).all() and (counts[64:, 0] == 2**25).all()
    initial, final, joint = (counts[:, 1:] / counts[:, :1]).T
    b = (1 - F0) / (2**36 - 1)
    acceptance = b + (F0 - b) * initial
    yield_zero = b * final + (F0 - b) * joint
    a, y = acceptance[:64], yield_zero[:64]
    f = y.mean() / a.mean()
    se = ((y - f * a) / a.mean()).std(ddof=1) / np.sqrt(len(a))
    random = yield_zero[64:] / acceptance[64:]
    assert f > F0 > random.max()
    return f, se, random


def main():
    with (HERE / "tableII.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["graph", "random_median", "random_max", "PairMoment", "standard_error"])
        for name, ids in (("open", [0]), ("bridge", [1]), ("rewired", range(2, 12))):
            estimates, errors, samples = zip(*(evaluate(g) for g in ids))
            x = np.concatenate(samples)
            values = np.median(x), x.max(), np.mean(estimates), np.linalg.norm(errors) / len(ids)
            writer.writerow([name, *values])
            print(name, *(f"{v:.4f}" for v in values[:3]), f"SE {values[-1]:.6f}")


if __name__ == "__main__":
    main()
