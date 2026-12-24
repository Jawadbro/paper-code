"""WEIGHTS=best.pt uvicorn demo.server:app   then open http://localhost:8000"""
import os, shutil, tempfile
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from vrag.core import BM25, LLM, YoloDetector, answer

app = FastAPI()
detector, kb, llm = YoloDetector(os.environ["WEIGHTS"]), BM25(os.getenv("KB", "corpus/chunks.jsonl")), LLM()

@app.get("/", response_class=HTMLResponse)
def home():
    return ("<meta name=viewport content='width=device-width'><h3>Lab tutor</h3>"
            "<form method=post action=/ask enctype=multipart/form-data><input type=file name=image accept=image/* required>"
            "<br><input name=question size=40 required><button>Ask</button></form>")

@app.post("/ask")
def ask(question: str = Form(...), image: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        shutil.copyfileobj(image.file, f)
    try:
        return answer(question, "visual_rag_cot", image=f.name, detector=detector, kb=kb, llm=llm,
                      tau=float(os.getenv("TAU", "0.6")), delta=float(os.getenv("DELTA", "0.15")))
    finally:
        os.remove(f.name)
