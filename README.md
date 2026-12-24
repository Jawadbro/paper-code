# Run guide (run every command from this folder)

## 0. Setup
    pip install -r requirements.txt
    python -m pytest -q tests

## 1. Data (IV.A)
Download ChemEq25 (doi 10.17632/zptphkynt6.4), record the version and licence, then
    python data/check_dataset.py PATH_TO_DATASET
Compare the counts with the paper (3220 / 920 / 459). Remove confirmed duplicates BEFORE training.

## 2. Detector (V.B)
    python detection/train.py --data data.yaml          # six runs, needs a GPU
    python detection/evaluate.py local.yaml runs/detect/v8n_s0/weights/best.pt
Weight paths are listed in runs/detection.csv.

## 3. Corpus (IV.B)
Put instructor-approved text in docs_in/*.txt (first line: `objects: beaker`), then
    python corpus/ingest.py docs_in corpus/chunks.jsonl data.yaml

## 4. Model settings
    export LLM_API_KEY=... LLM_MODEL=... VLM_MODEL=...     # LLM_BASE_URL for a local server
Record the exact names and versions for the paper.

## 5. Choose tau and delta on DEV questions (never the test questions)
    mkdir -p runs/dev
    python experiments/run.py dev.jsonl runs/dev/answers.jsonl --weights best.pt
    (rate and merge as in step 7, then)
    python analysis/gate_sweep.py runs/dev/scored.csv

## 6. Test run (III.B), with frozen tau and delta
    python experiments/run.py test.jsonl runs/answers.jsonl --weights best.pt --tau T --delta D
Question format is at the top of experiments/run.py.

## 7. Blind rating (IV.C)
    python analysis/rating.py export runs/answers.jsonl
    python analysis/rating.py merge runs/answers.jsonl
Do not give key.csv or answers.jsonl to raters. Citations such as [id] can reveal the condition.

## 8. Results (V.C-D) and power (IV.D-E)
    python analysis/stats.py runs/scored.csv
    python analysis/gate_sweep.py runs/scored.csv
    python analysis/power.py

## Demo
    WEIGHTS=best.pt uvicorn demo.server:app

Not covered: the student pilot's analysis (its tasks and measures are still to be defined in the paper).
