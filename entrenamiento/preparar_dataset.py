"""Crea data_local.yaml (rutas absolutas) y cuenta instancias por clase -> instancias_por_clase.csv."""
import csv
from pathlib import Path

from ultralytics.utils import YAML

ROOT = Path(__file__).resolve().parent
DS = ROOT / "dataset"
SPLITS = {"train": "train", "valid": "valid", "test": "test"}

src = YAML.load(DS / "data.yaml")
names = list(src["names"])
assert src["nc"] == 12 and len(names) == 12, f"nc={src['nc']} names={len(names)}"

for s, exp in {"train": 249, "valid": 18, "test": 17}.items():
    n = sum(1 for p in (DS / s / "images").iterdir() if p.is_file())
    assert n == exp, f"{s}: {n} imágenes (esperadas {exp})"

local = {
    "path": str(DS),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(names),
    "names": {i: n for i, n in enumerate(names)},
}
YAML.save(ROOT / "data_local.yaml", local)

counts = {s: [0] * len(names) for s in SPLITS}
imgs_with = {s: [0] * len(names) for s in SPLITS}
empty = {s: 0 for s in SPLITS}
for s in SPLITS:
    for f in sorted((DS / s / "labels").glob("*.txt")):
        rows = [ln.split() for ln in f.read_text().splitlines() if ln.strip()]
        if not rows:
            empty[s] += 1
        seen = set()
        for r in rows:
            c = int(r[0])
            counts[s][c] += 1
            seen.add(c)
        for c in seen:
            imgs_with[s][c] += 1

out = ROOT / "instancias_por_clase.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["id", "clase", "train", "valid", "test", "total"])
    for i, n in enumerate(names):
        t = [counts[s][i] for s in SPLITS]
        w.writerow([i, n, *t, sum(t)])
    tot = [sum(counts[s]) for s in SPLITS]
    w.writerow(["", "TOTAL", *tot, sum(tot)])

print(f"{'id':>2} {'clase':<24}{'train':>7}{'valid':>7}{'test':>7}{'total':>7}")
for i, n in enumerate(names):
    t = [counts[s][i] for s in SPLITS]
    print(f"{i:>2} {n:<24}{t[0]:>7}{t[1]:>7}{t[2]:>7}{sum(t):>7}")
tot = [sum(counts[s]) for s in SPLITS]
print(f"   {'TOTAL':<24}{tot[0]:>7}{tot[1]:>7}{tot[2]:>7}{sum(tot):>7}")
print("etiquetas vacías (imágenes sin objetos):", empty)
print("guardado:", out)
