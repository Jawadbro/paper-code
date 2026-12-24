"""Count images and instances per split, and flag near-duplicates across splits (paper IV.A).
python data/check_dataset.py DATASET_DIR   (expects train|valid|test/{images,labels})"""
import pathlib, sys
from collections import Counter
from PIL import Image

def dhash(p):
    im = Image.open(p).convert("L").resize((17, 16))
    px = list(im.getdata())
    return sum(1 << i for i, (r, c) in enumerate((r, c) for r in range(16) for c in range(16))
               if px[r * 17 + c] > px[r * 17 + c + 1])

root, items = pathlib.Path(sys.argv[1]), []
for split in ("train", "valid", "val", "test"):
    images = sorted(p for p in (root / split / "images").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        continue
    classes = Counter()
    for p in images:
        lab = root / split / "labels" / (p.stem + ".txt")
        if lab.exists():
            classes.update(l.split()[0] for l in lab.read_text().splitlines() if l.strip())
        items.append((split, p, dhash(p)))
    print(split, "images", len(images), "instances", sum(classes.values()), "classes", len(classes))
pairs = [(a[1], b[1]) for i, a in enumerate(items) for b in items[i + 1:]
         if a[0] != b[0] and bin(a[2] ^ b[2]).count("1") <= 12]
pathlib.Path("runs/duplicates.txt").write_text("\n".join(f"{a}\t{b}" for a, b in pairs))
print(len(pairs), "suspect cross-split pairs written to runs/duplicates.txt (check by eye)")
