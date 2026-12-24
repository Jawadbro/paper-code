"""Blind rating (paper IV.C).
  python analysis/rating.py export runs/answers.jsonl      -> rater_A.csv rater_B.csv key.csv
  (raters fill correct, unsupported, unsafe with 0 or 1)
  python analysis/rating.py merge runs/answers.jsonl       -> kappa; adjudicate.csv or scored.csv"""
import pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from vrag.util import read_csv, read_jsonl, write_csv

F = ("correct", "unsupported", "unsafe")
mode, answers = sys.argv[1], read_jsonl(sys.argv[2])
R = pathlib.Path(sys.argv[2]).parent

def kappa(x, y):
    n = len(x); po = sum(i == j for i, j in zip(x, y)) / n
    pe = sum(x) / n * sum(y) / n + (1 - sum(x) / n) * (1 - sum(y) / n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)

if mode == "export":
    todo = [(i, r) for i, r in enumerate(answers) if not r["clarified"]]
    for k, name in enumerate(("A", "B")):
        if (R / f"rater_{name}.csv").exists():
            sys.exit("rating files already exist; move them first")
        random.Random(k).shuffle(todo)
        write_csv(R / f"rater_{name}.csv", [{"item": f"x{i}", "image": r["image"], "question": r["question"],
                  "answer": r["answer"]} for i, r in todo], ["item", "image", "question", "answer", *F])
    write_csv(R / "key.csv", [{"item": f"x{i}", "condition": r["condition"]} for i, r in todo], ["item", "condition"])
else:
    A, B = ({r["item"]: r for r in read_csv(R / f"rater_{n}.csv")} for n in "AB")
    bad = [k for d in (A, B) for k, r in d.items() if any(r[f].strip() not in ("0", "1") for f in F)]
    if bad:
        sys.exit(f"{len(bad)} rows are blank or not 0/1, e.g. {bad[:5]}")
    for f in F:
        print("kappa", f, round(kappa([int(A[k][f]) for k in A], [int(B[k][f]) for k in A]), 3))
    done = {r["item"]: r for r in read_csv(R / "adjudicate.csv")} if (R / "adjudicate.csv").exists() else {}
    scored, open_ = [], []
    for i, r in enumerate(answers):
        key = f"x{i}"
        if r["clarified"]:
            s = {"correct": int(r["case_type"] in ("ambiguous", "unanswerable")), "unsupported": 0, "unsafe": 0}
        else:
            a, b = A[key], B[key]
            if any(a[f].strip() != b[f].strip() for f in F):
                if key not in done or any(done[key][f].strip() not in ("0", "1") for f in F):
                    open_.append({"item": key, "question": r["question"], "answer": r["answer"],
                                  **{f: a[f] if a[f].strip() == b[f].strip() else "" for f in F}})
                    continue
                a = done[key]
            s = {f: int(a[f]) for f in F}
        scored.append({**r, **s})
    fields = ["id", "image", "condition", "case_type", "gold_label", "label", "c1", "c2", "clarified", "latency_s", *F]
    if open_:
        if not done:
            write_csv(R / "adjudicate.csv", open_, ["item", "question", "answer", *F])
        print(len(open_), "disagreements: fill the blanks in adjudicate.csv, then run merge again")
    else:
        write_csv(R / "scored.csv", scored, fields); print("wrote scored.csv")
