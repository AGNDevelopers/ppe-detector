"""Convert an open PPE dataset (Pascal VOC XML) into a YOLO folder that
tools/build_train_set.py --add can use.

    .venv\\Scripts\\python.exe -I tools\\convert_voc.py chvg   datasets\\_downloads\\chvg\\CHVG-Dataset  datasets\\chvg
    .venv\\Scripts\\python.exe -I tools\\convert_voc.py shel5k datasets\\_downloads\\shel5k\\<unzipped>  datasets\\shel5k
        [--review-conf 0.25] [--no-review] [--no-dedupe] [--limit N]

- Class names are mapped per dataset (PRESETS); unlisted names stop the run (no silent guesses).
- Classes a dataset never labels (e.g. gloves/boots in CHVG, vests in SHEL5K) would teach the
  model "that's background" wherever they appear. So pictures where ppe_v1 sees one of them
  (score >= --review-conf, 0.25) go to OUT-review/ (images + prelabels/ = the dataset's labels +
  the model's guesses) for a person to check in Label Studio; the rest go to OUT/ for training.
  Auto-filling with the model's guesses was tried and rejected (2026-12-02): even at 0.9+ it
  called red/pink shirts and helmets "vests".
- Pictures that look the same as a test picture (Construction-PPE val split, web-clips tune +
  holdout) are left out (8x8 difference hash, Hamming distance <= 6): no test leakage.
- Writes OUT/images, OUT/labels, data.yaml, ATTRIBUTION.txt (CC BY credit), README.txt, and OUT-review/.
Pictures are hard-linked when possible (no extra disk space). OUT must not exist.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from build_train_set import CLASSES  # noqa: E402

PRESETS = {
    "chvg": {
        "map": {"white": "Hard_Hat", "yellow": "Hard_Hat", "blue": "Hard_Hat", "red": "Hard_Hat",
                "vest": "Reflective_Vest", "glass": "Safety_Glasses", "person": "Person", "head": None},
        "attribution": ("CHVG Dataset, Md. Ferdous and Sk. Md. Masudul Ahsan (2022), figshare "
                        "https://figshare.com/articles/dataset/CHVG_Dataset/19625166 , CC BY 4.0 "
                        "(https://creativecommons.org/licenses/by/4.0/). Paper: PPE detector: a YOLO-based "
                        "architecture to detect personal protective equipment (PPE) for construction sites, "
                        "PeerJ Computer Science 8:e999, https://doi.org/10.7717/peerj-cs.999 . Changes: VOC -> YOLO, "
                        "hard-hat colours merged into Hard_Hat, head boxes dropped, unlabelled classes "
                        "(gloves, boots) held for human review, near-duplicates of test pictures removed."),
        "note": "Web / stock photos resized to 640x640 by the authors (aspect not kept).",
    },
    "shel5k": {
        "map": {"helmet": "Hard_Hat", "person with helmet": "Person", "person_with_helmet": "Person",
                "person no helmet": "Person", "person_no_helmet": "Person", "person": "Person",
                "head with helmet": None, "head_with_helmet": None, "head": None, "face": None},
        "attribution": ("Safety Helmet detection with Extended Labels 5K images (SHEL5K), Munkhjargal Gochoo et al., "
                        "Mendeley Data v4, https://doi.org/10.17632/9rcv8mm682.4 , CC BY 4.0 "
                        "(https://creativecommons.org/licenses/by/4.0/). Paper: Otgonbold et al., Sensors 22(6) 2315 (2022). "
                        "Changes: VOC -> YOLO, head/face boxes dropped, person-with/without-helmet merged into Person, "
                        "pictures that may show vests/glasses/gloves/boots (never labelled) held for human review, "
                        "near-duplicates of test pictures removed."),
        "note": ("Re-labelled Kaggle 'hard hat workers' pictures; the photos themselves may come from the web. "
                 "Nearly all were padded to square with MIRRORED copies of the picture (ghost workers, only "
                 "sometimes labelled): those strips are cropped off (mirror_crop)."),
        "mirror_crop": True,
    },
}
TEST_DIRS = [ROOT / "datasets" / "construction-ppe-raw" / "construction-ppe" / "images" / "val",
             ROOT / "datasets" / "web-clips-2026-12" / "tune" / "images",
             ROOT / "datasets" / "web-clips-2026-12" / "holdout" / "images"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def dhash(path: Path) -> int | None:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def near(h: int, pool: list[int], dist: int = 6) -> bool:
    return any(bin(h ^ p).count("1") <= dist for p in pool)


def mirror_rows(a: np.ndarray, max_frac: float = 0.45, thr: float = 6.0, min_p: int = 6) -> int:
    """Largest p such that the first p rows of grey picture `a` mirror the rows after them
    (cv2.BORDER_REFLECT / REFLECT_101 padding)."""
    a = a.astype(np.float32)
    best = 0
    for p in range(min_p, int(a.shape[0] * max_frac)):
        k = min(p, 24)
        top = a[p - k:p][::-1]
        for off in (0, 1):
            nxt = a[p + off:p + off + k]
            if len(nxt) == k and np.abs(top - nxt).mean() < thr:
                best = p
                break
    return best


def mirror_border(bgr: np.ndarray) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) mirrored padding. Real letterbox padding is the same on both
    sides, so each pair takes the smaller value (plain sky can fake a longer mirror on one side)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t, b = mirror_rows(g), mirror_rows(g[::-1])
    lft, rgt = mirror_rows(g.T), mirror_rows(g.T[::-1])
    v, h = min(t, b), min(lft, rgt)
    return v, v, h, h


def crop_boxes(boxes, x0: int, y0: int, x1: int, y1: int, keep: float = 0.6):
    """Shift boxes into the crop; drop ones with < `keep` of their area inside (mirror ghosts)."""
    out = []
    for c, b in boxes:
        area = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        nb = [max(b[0], x0), max(b[1], y0), min(b[2], x1), min(b[3], y1)]
        if nb[2] <= nb[0] or nb[3] <= nb[1] or (nb[2] - nb[0]) * (nb[3] - nb[1]) / area < keep:
            continue
        out.append((c, [nb[0] - x0, nb[1] - y0, nb[2] - x0, nb[3] - y0]))
    return out


def read_voc(xml: Path, cmap: dict) -> tuple[str, int, int, list[tuple[str, list[float]]]]:
    r = ET.parse(xml).getroot()
    w, h = int(float(r.findtext("size/width") or 0)), int(float(r.findtext("size/height") or 0))
    boxes = []
    for o in r.findall("object"):
        name = (o.findtext("name") or "").strip()
        key = name.lower()
        if key not in cmap:
            raise SystemExit(f"{xml.name}: class '{name}' is not in the preset map; add it (or map it to None)")
        if cmap[key] is None:
            continue
        b = [float(o.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((cmap[key], b))
    return (r.findtext("filename") or "").strip(), w, h, boxes


def yolo_line(cls: str, b, w: int, h: int) -> str | None:
    x1, y1, x2, y2 = max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (f"{CLASSES.index(cls)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")


def link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preset", choices=sorted(PRESETS))
    ap.add_argument("src", help="folder with the pictures + VOC .xml files (searched recursively)")
    ap.add_argument("out")
    ap.add_argument("--review-conf", type=float, default=0.25,
                    help="ppe_v1 score at which an unlabelled class counts as 'maybe present' -> review queue")
    ap.add_argument("--no-review", action="store_true", help="keep every picture (unlabelled classes = background)")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pictures (testing)")
    a = ap.parse_args(argv)
    preset = PRESETS[a.preset]
    cmap = {k.lower(): v for k, v in preset["map"].items()}
    labelled = {v for v in cmap.values() if v}
    missing = [c for c in CLASSES if c not in labelled]
    src, out = Path(a.src), Path(a.out)
    rev = out.with_name(out.name + "-review")
    for d in (out, rev):
        if d.exists():
            raise SystemExit(f"{d} exists; remove it first")

    xmls = sorted(src.rglob("*.xml"))
    if a.limit:
        xmls = xmls[:a.limit]
    if not xmls:
        raise SystemExit(f"{src}: no .xml files")

    # pictures may sit next to the XML or in a sibling folder (Images/ vs Annotations/)
    pictures = {p.name.lower(): p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT}
    test_hashes = []
    if not a.no_dedupe:
        for d in TEST_DIRS:
            if d.is_dir():
                test_hashes += [h for p in d.iterdir() if p.suffix.lower() in IMG_EXT and (h := dhash(p)) is not None]
        print(f"{len(test_hashes)} test pictures hashed for the leakage check")

    det = None
    if missing and not a.no_review:
        import ppe_detect
        det = ppe_detect.load_detector(ppe_detect.V1_PPE_MODEL)
        print(f"Classes this dataset never labels: {missing}. Pictures where ppe_v1 sees one >= {a.review_conf} "
              f"go to {rev.name} (review in Label Studio before training).")

    folders = (out, rev) if det is not None else (out,)
    for d in folders:
        (d / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    if det is not None:
        (rev / "prelabels").mkdir()
    counts = {c: 0 for c in CLASSES}
    maybe = {c: 0 for c in CLASSES}
    skipped = {"no picture": 0, "looks like a test picture": 0, "unreadable": 0, "duplicate inside set": 0}
    seen: list[int] = []
    rows = []
    n_ok = n_rev = n_cropped = boxes_in_mirror = 0
    for i, xml in enumerate(xmls, 1):
        fname, w, h, boxes = read_voc(xml, cmap)
        img = pictures.get(fname.lower()) or next((pictures[xml.stem.lower() + e] for e in IMG_EXT
                                                   if xml.stem.lower() + e in pictures), None)
        if img is None:
            skipped["no picture"] += 1
            continue
        hsh = dhash(img)
        if hsh is None:
            skipped["unreadable"] += 1
            continue
        if test_hashes and near(hsh, test_hashes):
            skipped["looks like a test picture"] += 1
            continue
        if not a.no_dedupe and near(hsh, seen, 2):
            skipped["duplicate inside set"] += 1
            continue
        seen.append(hsh)
        bgr = cv2.imread(str(img))
        ih, iw = bgr.shape[:2]
        if w and h and (w, h) != (iw, ih):  # trust the picture, scale the boxes
            sx, sy = iw / w, ih / h
            boxes = [(c, [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]) for c, b in boxes]
        cropped = False
        if preset.get("mirror_crop"):
            t, bt, lf, rt = mirror_border(bgr)
            if t or lf:
                n_before = len(boxes)
                boxes = crop_boxes(boxes, lf, t, iw - rt, ih - bt)
                boxes_in_mirror += n_before - len(boxes)
                bgr = bgr[t:ih - bt, lf:iw - rt].copy()
                ih, iw = bgr.shape[:2]
                cropped = True
                n_cropped += 1
        lines = [ln for c, b in boxes if (ln := yolo_line(c, b, iw, ih))]
        guesses = []
        if det is not None:
            import ppe_detect
            lb, r = ppe_detect.letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), det.size)
            for x1, y1, x2, y2, sc, cl in det.detect(lb, a.review_conf):
                name = det.classes.get(int(cl))
                if name in missing:
                    b = [x1 / r, y1 / r, x2 / r, y2 / r]
                    if (ln := yolo_line(name, b, iw, ih)):
                        guesses.append(ln)
                        maybe[name] += 1
                        rows.append([img.name, name, f"{sc:.3f}"] + [f"{v:.1f}" for v in b])
        # No guess for a class the dataset never labels -> its absence is (almost surely) real: train on it.
        # A guess -> a person checks the picture first (the model's own guesses are too noisy to train on).
        dest = rev if guesses else out
        stem = f"{a.preset}_{img.stem}"
        if cropped:
            cv2.imwrite(str(dest / "images" / (stem + img.suffix.lower())), bgr)
        else:
            link(img, dest / "images" / (stem + img.suffix.lower()))
        if guesses:
            (rev / "prelabels" / (stem + ".txt")).write_text("\n".join(lines + guesses) + "\n", encoding="utf-8")
            n_rev += 1
        else:
            (out / "labels" / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            n_ok += 1
            for c, _ in boxes:
                counts[c] += 1
        if i % 500 == 0:
            print(f"  {i}/{len(xmls)}", flush=True)

    names = "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    for d in folders:
        (d / "data.yaml").write_text(names, encoding="utf-8")
        (d / "ATTRIBUTION.txt").write_text(preset["attribution"] + "\n", encoding="utf-8")
    if det is not None:
        with open(rev / "model_guesses.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["picture", "class", "score", "x1", "y1", "x2", "y2"])
            wr.writerows(rows)
    lines = [f"{a.preset}: {n_ok} pictures ready to train on in {out.name} (from {src})", preset["note"], "",
             "Boxes from the dataset's own labels (training pictures):"]
    lines += [f"  {c}: {n}" for c, n in counts.items() if n]
    if det is not None:
        lines += ["", f"{n_rev} pictures held back in {rev.name}: ppe_v1 thinks they may show a class the dataset "
                      f"never labels ({', '.join(missing)}); training on them unchecked would teach 'that's background'.",
                  f"Model guesses there (>= {a.review_conf}): " + ", ".join(f"{c} {maybe[c]}" for c in missing),
                  f"Review: tools\\labelstudio.py import {rev} -> fix in Label Studio -> export; then "
                  f"build_train_set.py --add {rev} (only checked pictures have labels/)."]
    lines += ["", "Left out:"] + [f"  {k}: {v} pictures" for k, v in skipped.items() if v]
    if preset.get("mirror_crop"):
        lines += [f"  boxes in mirrored borders: {boxes_in_mirror}", f"Mirrored borders cropped off: {n_cropped} pictures"]
    lines += ["", "Attribution (CC BY 4.0): " + preset["attribution"]]
    (out / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
