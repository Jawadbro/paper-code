"""Wrong advice vs coverage over tau and delta (RQ4). Tune on a DEV set, report the curve on test.
python analysis/gate_sweep.py runs/scored.csv"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from vrag.util import read_csv, write_csv

rows = [r for r in read_csv(sys.argv[1]) if r["condition"] == "ungated"]
out = []
for tau in [x / 20 for x in range(1, 20)]:
    for delta in (0, .05, .1, .15, .2, .3):
        # a row with no detection is stored as clarified and is never answered
        ans = [r for r in rows if r["clarified"] != "True" and float(r["c1"]) >= tau
               and float(r["c1"]) - float(r["c2"]) >= delta]
        ok = sum(int(r["correct"]) for r in ans) + sum(r["case_type"] in ("ambiguous", "unanswerable")
                                                      for r in rows if r not in ans)
        out.append({"tau": tau, "delta": delta, "coverage": len(ans) / len(rows),
                    "unsafe_all": sum(int(r["unsafe"]) for r in ans) / len(rows), "correct_all": ok / len(rows)})
dest = pathlib.Path(sys.argv[1]).with_name("gate_sweep.csv")
write_csv(dest, out, list(out[0])); print("wrote", dest)
