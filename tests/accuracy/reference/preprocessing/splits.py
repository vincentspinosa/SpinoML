"""Reference partitions for split_train_val_test and split_temporal (Proving scientific accuracy §3.5).

stdin:  {"cases": [{"op", "n", "params", "time": [..] | null}]}
stdout: {"results": [{"train": [...], "validation": [...], "test": [...], "sizes": [n_tr, n_va, n_te]}]}

Sizes: SpinoML's documented rule, largest-remainder apportionment of n over the proportions read as
their 12-significant-digit decimals (exact fractions; drops binary noise such as
1 − 0.14 − 0.18 = 0.6799999999999999): floors, then the leftover rows to the largest fractional parts,
ties to the earlier partition. (sklearn's train_test_split rounds test_size·n up instead: a documented
divergence; the exported code passes these exact counts to sklearn.)
split_train_val_test: unshuffled, the first rows are train, then validation, then test (exact
membership); shuffled, sizes only (the membership depends on the random generator).
split_temporal: rows ordered by time (stable), earliest → train, then validation, latest → test.
"""

import json
import sys

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
from common import emit  # noqa: E402


def sizes(n, props):
    from fractions import Fraction

    exact = [Fraction(format(float(p), ".12g")) * n for p in props]  # 12 significant digits, as SpinoML
    out = [int(x) for x in exact]
    for i in sorted(range(len(props)), key=lambda i: -(exact[i] - out[i]))[: n - sum(out)]:
        out[i] += 1
    return out


def cut(order, sz):
    a, b = sz[0], sz[0] + sz[1]
    return order[:a], order[a:b], order[b:]


def tvt(n, p):
    v, t = p["validation"], p["test"]
    return cut(list(range(n)), sizes(n, [1 - v - t, v, t]))


def temporal(n, p, time):
    order = sorted(range(n), key=lambda i: time[i]) if time is not None else list(range(n))
    v, t = p.get("validation", 0), p["test"]
    sz = sizes(n, [1 - v - t, v, t]) if v > 0 else sizes(n, [1 - t, t]) + [0]
    if v <= 0:
        sz = [sz[0], 0, sz[1]]
    return cut(order, sz)


def train_test(n, p):
    t = p["test"]
    sz = sizes(n, [1 - t, t])
    return cut(list(range(n)), [sz[0], 0, sz[1]])


def group(n, p, groups):
    """Whole groups (first-appearance order; unshuffled: the first groups train), group counts by the same
    exact apportionment over groups."""
    order = list(dict.fromkeys(groups))
    t = p["test"]
    g_tr, g_te = sizes(len(order), [1 - t, t])
    train_groups = set(order[:g_tr])
    tr = [i for i in range(n) if groups[i] in train_groups]
    te = [i for i in range(n) if groups[i] not in train_groups]
    return tr, [], te, [g_tr, g_te]


def main():
    out = []
    for c in json.load(sys.stdin)["cases"]:
        try:
            if c["op"] == "split_group":
                tr, va, te, gs = group(c["n"], c["params"], c["groups"])
                out.append({"train": tr, "validation": va, "test": te, "sizes": [len(tr), len(va), len(te)], "groupSizes": gs})
                continue
            tr, va, te = {"split_train_val_test": lambda: tvt(c["n"], c["params"]), "split_train_test": lambda: train_test(c["n"], c["params"])}.get(c["op"], lambda: temporal(c["n"], c["params"], c.get("time")))()
            out.append({"train": tr, "validation": va, "test": te, "sizes": [len(tr), len(va), len(te)]})
        except Exception as e:  # reported, never hidden
            out.append({"error": f"{type(e).__name__}: {e}"})
    emit({"results": out})


if __name__ == "__main__":
    main()
