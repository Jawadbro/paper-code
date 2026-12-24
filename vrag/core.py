"""Detector, gate, retrieval, LLM and the experimental conditions (paper III.A-B)."""
import base64, io, json, math, os, re
from collections import Counter
from dataclasses import dataclass

CONDITIONS = ("text", "rag", "visual_rag", "visual_rag_cot", "gold_rag", "vlm")

@dataclass
class Det:
    label: str
    conf: float

class YoloDetector:
    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(weights)

    def __call__(self, path):
        # low floor so the second-best class is visible to the gate
        r = self.model.predict(path, imgsz=640, conf=0.05, verbose=False)[0]
        return sorted((Det(r.names[int(b.cls)], float(b.conf)) for b in r.boxes), key=lambda d: -d.conf)

def gate(dets, tau, delta):
    """Return (label or None, c1, c2)."""
    if not dets:
        return None, 0.0, 0.0
    c1 = dets[0].conf
    c2 = max((d.conf for d in dets if d.label != dets[0].label), default=0.0)
    return (dets[0].label if c1 >= tau and c1 - c2 >= delta else None), c1, c2

def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower().replace("_", " "))

def norm(s):
    return " ".join(tok(s))

class BM25:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            self.chunks = [json.loads(l) for l in f if l.strip()]
        self.docs = [Counter(tok(c["text"])) for c in self.chunks]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(len(self.len), 1)
        self.df = Counter(t for d in self.docs for t in d)

    def search(self, question, label=None, k=4):
        pool = range(len(self.chunks))
        if label:
            pool = [i for i in pool if {norm(label), "general"} & {norm(o) for o in self.chunks[i]["objects"]}]
            question = f"{norm(label)} {question}"
        n, scores = len(self.docs), {}
        for i in pool:
            d, s = self.docs[i], 0.0
            for t in set(tok(question)):
                if d[t]:
                    idf = math.log(1 + (n - self.df[t] + .5) / (self.df[t] + .5))
                    s += idf * d[t] * 2.5 / (d[t] + 1.5 * (.25 + .75 * self.len[i] / self.avg))
            if s:
                scores[i] = s
        return [self.chunks[i] for i in sorted(scores, key=lambda i: -scores[i])[:k]]

class LLM:
    """OpenAI-compatible API. LLM_MODEL (text), VLM_MODEL (image-capable), LLM_API_KEY, LLM_BASE_URL."""
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.environ["LLM_API_KEY"])

    def __call__(self, system, user, image=None):
        model = os.environ["VLM_MODEL" if image else "LLM_MODEL"]
        content = user
        if image:
            from PIL import Image
            buf = io.BytesIO()
            im = Image.open(image).convert("RGB")
            im.thumbnail((1280, 1280))
            im.save(buf, "JPEG")
            url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            content = [{"type": "text", "text": user}, {"type": "image_url", "image_url": {"url": url}}]
        r = self.client.chat.completions.create(model=model, temperature=0, messages=[
            {"role": "system", "content": system}, {"role": "user", "content": content}])
        return r.choices[0].message.content

BASE = "You are a STEM lab tutor. Answer concisely. A container's shape never tells you its contents, concentration or temperature."
GROUND = (" Answer from the EVIDENCE only and cite ids like [id]. If it is insufficient, say so. "
          "Refer safety decisions to the instructor.")
COT = (" Before answering, silently check: which object is meant, what is unknown, which passage "
       "applies, which hazards are present. Output only the answer.")
CLARIFY = "I can't identify which object you mean. Please retake the photo with one object in view."

def answer(q, condition, *, image=None, gold_label=None, detector=None, kb=None, llm, tau=0.6, delta=0.15):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    label, c1, c2 = None, None, None
    if condition.startswith("visual"):
        label, c1, c2 = gate(detector(image), tau, delta)
        if label is None:
            return {"answer": CLARIFY, "clarified": True, "label": None, "c1": c1, "c2": c2, "sources": []}
    if condition == "gold_rag":
        label = gold_label or None
    evidence = [] if condition == "text" else kb.search(q, label)
    system, user = BASE, ""
    if condition != "text":
        system += GROUND
        user = "EVIDENCE:\n" + ("\n".join(f"[{c['id']}] {c['text']}" for c in evidence) or "none found") + "\n"
    if condition == "visual_rag_cot":
        system += COT
    if label:
        user += f"OBJECT: {label}\n"
    user += f"QUESTION: {q}"
    text = llm(system, user, image if condition == "vlm" else None)
    return {"answer": text, "clarified": False, "label": label, "c1": c1, "c2": c2,
            "sources": [c["id"] for c in evidence]}
