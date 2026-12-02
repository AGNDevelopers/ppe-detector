"""Build a YOLO training set for the PPE model from labelled sources.

    .venv\\Scripts\\python.exe -I tools\\build_train_set.py --out datasets\\ppe-train-v1
        [--cppe datasets\\construction-ppe-raw\\construction-ppe]
        [--add datasets\\ph-site-2026-12 ...]      more YOLO folders (data.yaml + images/ + labels/)
        [--val-share 0.1] [--seed 1]

- Class names are mapped with eval.ALIASES (helmet -> Hard_Hat, vest -> Reflective_Vest,
  goggles -> Safety_Glasses, Person ...); negatives (no_helmet ...) and others are dropped.
- Construction-PPE: its *train* split is split again into train / val (for picking the
  best checkpoint). Its *val* split is NEVER copied: it stays the untouched test set.
- --add folders: images go to train/val by --val-share. Folders named like
  *holdout* / *test* are refused: holdout footage must not be trained on (playbook).
- Folders made by tools/extract_frames.py have a SOURCES.csv: only frames of clips marked
  "may train on (yes/no)" = yes are used (clips of unknown licence are test-only).
- An ATTRIBUTION.txt in an --add folder (CC BY sources) is copied into SOURCES.md.
- Pictures are hard-linked (no extra disk space) when possible.
Writes data.yaml, SOURCES.md (attribution + counts) next to images/ and labels/.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval import canonical, find_pairs, read_yaml_names  # noqa: E402

CLASSES = ["Hard_Hat", "Reflective_Vest", "Safety_Glasses", "Gloves", "Boots", "Person"]
CPPE_ATTRIBUTION = ("Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, CC BY 4.0 "
                    "(https://docs.ultralytics.com/datasets/detect/construction-ppe). "
                    "Changes: class names remapped, negative and forklift classes dropped, train split re-split.")


def remap_label(text: str, id_map: dict[int, int]) -> tuple[str, int]:
    out = []
    for ln in text.splitlines():
        parts = ln.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        if cid in id_map:
            out.append(" ".join([str(id_map[cid])] + parts[1:]))
    return "\n".join(out) + ("\n" if out else ""), len(out)


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def trainable_clips(folder: Path) -> set[str] | None:
    """Clips marked "may train on: yes" in the SOURCES.csv of an extract_frames.py folder
    (next to it or one level up); None when there is no SOURCES.csv."""
    import csv
    for p in (folder / "SOURCES.csv", folder.parent / "SOURCES.csv"):
        if p.exists():
            with open(p, encoding="utf-8-sig") as fh:
                rows = list(csv.DictReader(fh))
            col = next((c for c in (rows[0].keys() if rows else []) if c.lower().startswith("may train")), None)
            return {r["clip"] for r in rows if col and str(r.get(col, "")).strip().lower() in ("yes", "y", "true")}
    return None


def add_source(folder: Path, split: str | None, out: Path, tag: str, val_share: float, rng: random.Random,
               counts: dict, force_split: str | None = None) -> None:
    names = read_yaml_names(folder)
    if not names:
        raise SystemExit(f"{folder}: no data.yaml with names:")
    id_map = {i: CLASSES.index(canonical(n)) for i, n in enumerate(names) if canonical(n) in CLASSES}
    pairs = find_pairs(folder, split)
    if not pairs:
        raise SystemExit(f"{folder}: no labelled pictures")
    allowed = trainable_clips(folder)
    if allowed is not None:
        before = len(pairs)
        pairs = [(i, l) for i, l in pairs if i.stem.split("__t")[0] in allowed]
        print(f"{folder}: {len(pairs)} of {before} labelled pictures are from clips we may train on (SOURCES.csv)")
        if not pairs:
            raise SystemExit(f"{folder}: no clip is marked 'may train on: yes' in SOURCES.csv (unknown licence = test only)")
    rng.shuffle(pairs)
    n_val = 0 if force_split else max(1, round(len(pairs) * val_share))
    for i, (img, lbl) in enumerate(sorted(pairs[:n_val]) + sorted(pairs[n_val:])):
        part = force_split or ("val" if i < n_val else "train")
        stem = f"{tag}__{img.stem}"
        text, n = remap_label(lbl.read_text(encoding="utf-8"), id_map)
        link(img, out / "images" / part / (stem + img.suffix.lower()))
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part / (stem + ".txt")).write_text(text, encoding="utf-8")
        c = counts.setdefault(tag, {"train": 0, "val": 0, "boxes": 0})
        c[part] += 1
        c["boxes"] += n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cppe", default=str(ROOT / "datasets" / "construction-ppe-raw" / "construction-ppe"))
    ap.add_argument("--no-cppe", action="store_true")
    ap.add_argument("--add", nargs="*", default=[], help="more YOLO folders (each with data.yaml)")
    ap.add_argument("--val-share", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(a.seed)
    counts: dict = {}
    if not a.no_cppe:
        add_source(Path(a.cppe), "train", out, "cppe", a.val_share, rng, counts)
    credits = []
    for f in a.add:
        f = Path(f)
        if any(k in f.name.lower() for k in ("holdout", "test")):
            raise SystemExit(f"{f}: holdout/test folders must not be trained on (see the playbook)")
        add_source(f, None, out, f.parent.name if f.name == "tune" else f.name, a.val_share, rng, counts)
        if (f / "ATTRIBUTION.txt").exists():  # CC BY sources: credit travels with the training set
            credits.append((f / "ATTRIBUTION.txt").read_text(encoding="utf-8").strip())
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")
    lines = ["# Training set sources", ""]
    for tag, c in counts.items():
        lines.append(f"- **{tag}**: {c['train']} train / {c['val']} val pictures, {c['boxes']} boxes")
    if not a.no_cppe:
        lines += ["", "Attribution: " + CPPE_ATTRIBUTION]
    for c in credits:
        lines += ["", "Attribution: " + c]
    lines += ["", "Test sets NOT included: Construction-PPE val split (200), any *holdout* folders."]
    (out / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten {out}")


if __name__ == "__main__":
    main()
