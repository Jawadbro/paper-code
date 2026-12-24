"""Run all conditions on a frozen question file (paper III.B).
python experiments/run.py questions.jsonl runs/answers.jsonl --weights best.pt --tau 0.6 --delta 0.15
Question line: {"id","image","question","case_type":"answerable|ambiguous|unanswerable|out_of_class",
"gold_label":"beaker" or null}.  --fake = dry run without models."""
import utils.transport
import utils.session
import argparse, json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from vrag.core import BM25, CONDITIONS, LLM, Det, YoloDetector, answer
from vrag.util import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("questions"); p.add_argument("out")
p.add_argument("--kb", default="corpus/chunks.jsonl"); p.add_argument("--weights")
p.add_argument("--tau", type=float, default=0.6); p.add_argument("--delta", type=float, default=0.15)
p.add_argument("--fake", action="store_true")
a = p.parse_args()
if a.fake:
    detector = lambda img: [Det("beaker", 0.8), Det("volumetric flask", 0.3)]
    llm = lambda s, u, image=None: "FAKE ANSWER"
else:
    detector, llm = YoloDetector(a.weights), LLM()
kb = BM25(a.kb)
with open(a.out, "x", encoding="utf-8") as out:  # never overwrites earlier results
    for q in read_jsonl(a.questions):
        # 'ungated' is visual_rag with the gate off, used for the threshold sweep (RQ4)
        for cond in (*CONDITIONS, "ungated"):
            t = time.perf_counter()
            r = answer(q["question"], "visual_rag" if cond == "ungated" else cond, image=q["image"],
                       gold_label=q.get("gold_label"), detector=detector, kb=kb, llm=llm,
                       tau=0 if cond == "ungated" else a.tau, delta=0 if cond == "ungated" else a.delta)
            out.write(json.dumps({**q, **r, "condition": cond,
                                  "latency_s": time.perf_counter() - t}, ensure_ascii=False) + "\n")
            out.flush()
