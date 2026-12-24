"""Test saved weights on the local lab set, with per-class results and confusion matrix.
python detection/evaluate.py local.yaml best.pt [more.pt ...]   (local.yaml 'test:' = your own photos,
same class names and order as training)"""
import sys
from ultralytics import YOLO

data, *weights = sys.argv[1:]
for i, w in enumerate(weights):
    m = YOLO(w).val(data=data, split="test", plots=True, name=f"local_{i}")
    print(w, "mAP50-95", m.box.map, "P", m.box.mp, "R", m.box.mr, "ms", m.speed["inference"])
    for k, c in enumerate(m.box.ap_class_index):
        p, r, _, ap = m.box.class_result(k)
        print(f"  {m.names[c]:28s} P={p:.3f} R={r:.3f} mAP50-95={ap:.3f}")
