"""python corpus/ingest.py docs_in corpus/chunks.jsonl [data.yaml]
Each .txt starts with 'objects: beaker, volumetric flask' (or 'objects: general')."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from vrag.core import norm

src, out = pathlib.Path(sys.argv[1]), sys.argv[2]
rows, tags = [], set()
for path in sorted(src.glob("*.txt")):
    head, _, body = path.read_text(encoding="utf-8-sig").partition("\n")
    if not head.lower().startswith("objects:"):
        sys.exit(f"{path.name}: first line must start with 'objects:'")
    objects = [o.strip() for o in head[8:].split(",") if o.strip()]
    tags.update(map(norm, objects))
    words = body.split()
    rows += [{"id": f"{path.stem}-{n}", "objects": objects, "text": " ".join(words[i:i + 250])}
             for n, i in enumerate(range(0, len(words), 200))]
pathlib.Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
print(len(rows), "passages")
if len(sys.argv) > 3:
    import yaml
    names = yaml.safe_load(open(sys.argv[3]))["names"]
    names = names.values() if isinstance(names, dict) else names
    print("classes with no passage:", sorted({norm(n) for n in names} - tags) or "none")
    print("tags matching no class:", sorted(tags - {norm(n) for n in names} - {"general"}) or "none")
