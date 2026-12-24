"""YOLOv8n and v8m, three seeds (paper IV.A, V.B).  python detection/train.py --data data.yaml"""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from ultralytics import YOLO
from vrag.util import write_csv

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--epochs", type=int, default=150)
a = p.parse_args()
rows = []
for size in "nm":
    for seed in (0, 1, 2):
        model = YOLO(f"yolov8{size}.pt")
        model.train(data=a.data, epochs=a.epochs, patience=30, imgsz=640, seed=seed, name=f"v8{size}_s{seed}")
        best = str(model.trainer.best)
        m = YOLO(best).val(data=a.data, split="test", name=f"v8{size}_s{seed}_test")
        rows.append({"model": f"yolov8{size}", "seed": seed, "test": "ChemEq25", "map50_95": m.box.map,
                     "map50": m.box.map50, "precision": m.box.mp, "recall": m.box.mr,
                     "inference_ms": m.speed["inference"], "weights": best})
        write_csv("runs/detection.csv", rows, list(rows[0]))
