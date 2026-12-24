"""Results tables, five planned McNemar tests with Holm, image-level bootstrap, error by class (V.C-D).
python analysis/stats.py runs/scored.csv"""
import math, pathlib, random, sys
from collections import defaultdict
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from vrag.util import read_csv

PLANNED = [("rag", "text"), ("visual_rag", "rag"), ("visual_rag_cot", "visual_rag"),
           ("gold_rag", "visual_rag"), ("vlm", "visual_rag")]

def mcnemar(b, c):
    n = b + c
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

def holm(ps):
    out, high = [0] * len(ps), 0
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        high = max(high, min(1, (len(ps) - rank) * ps[i])); out[i] = high
    return out

def cluster_ci(diffs, groups, reps=10000):
    by = defaultdict(list)
    for d, g in zip(diffs, groups):
        by[g].append(d)
    blocks, rng, means = list(by.values()), random.Random(0), []
    for _ in range(reps):
        s = [d for block in rng.choices(blocks, k=len(blocks)) for d in block]
        means.append(sum(s) / len(s))
    means.sort()
    return means[int(.025 * reps)], means[int(.975 * reps)]

def main(path):
    rows = read_csv(path)
    by = defaultdict(dict)
    for r in rows:
        by[r["condition"]][r["id"]] = r
    print("condition        n  correct unsupported unsafe clarified median_s")
    for c, d in by.items():
        v = list(d.values()); n = len(v)
        rate = lambda f: sum(int(x[f]) for x in v) / n
        lat = sorted(float(x["latency_s"]) for x in v)[n // 2]
        clar = sum(x["clarified"] == "True" for x in v) / n
        print(f"{c:15s}{n:4d}{rate('correct'):8.3f}{rate('unsupported'):10.3f}{rate('unsafe'):8.3f}{clar:9.3f}{lat:9.2f}")
    res = []
    for x, y in PLANNED:
        ids = sorted(by[x].keys() & by[y].keys())
        d = [int(by[x][i]["correct"]) - int(by[y][i]["correct"]) for i in ids]
        res.append((x, y, sum(d) / len(d), cluster_ci(d, [by[x][i]["image"] for i in ids]),
                    mcnemar(d.count(1), d.count(-1))))
    for (x, y, diff, (lo, hi), p), adj in zip(res, holm([r[4] for r in res])):
        print(f"{x} - {y}: {diff:+.3f} 95% CI [{lo:+.3f}, {hi:+.3f}] p={p:.4g} Holm={adj:.4g}")
    print("\nerror propagation by class (gold minus detected correctness)")
    gap = defaultdict(list)
    for i, g in by["gold_rag"].items():
        if g["gold_label"]:
            gap[g["gold_label"]].append(int(g["correct"]) - int(by["visual_rag"][i]["correct"]))
    for k, v in sorted(gap.items()):
        print(f"  {k:28s} n={len(v):3d} gap={sum(v) / len(v):+.3f}")

if __name__ == "__main__":
    main(sys.argv[1])
