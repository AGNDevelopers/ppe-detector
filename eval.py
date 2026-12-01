"""Measure the PPE item detector on labelled photos and tune per-item thresholds.

Labels: YOLO / Roboflow text files, one per picture, same name, one box per line:
    <class id> <centre x> <centre y> <width> <height>     (fractions 0-1)
Class ids follow the model's order (0 Boots, 1 Ear_Muffs, 2 Gloves, 3 Hard_Hat,
4 Reflective_Vest, 5 Safety_Glasses, 6 vests_hard_hats_glasses_PPE). If the
folder (or its parent) has a Roboflow data.yaml with a different `names:` order,
ids are remapped by name.

Folder layouts accepted:  DIR/*.jpg + DIR/*.txt   or   DIR/images/*.jpg + DIR/labels/*.txt
A picture without a .txt is skipped (unlabelled); an empty .txt means "no PPE here".

    .venv\\Scripts\\python.exe -I eval.py datasets\\site_test
    .venv\\Scripts\\python.exe -I eval.py datasets\\site_test --save             # write best thresholds to ppe_config.json
    .venv\\Scripts\\python.exe -I eval.py datasets\\site_test --min-precision 0.9 --save
    .venv\\Scripts\\python.exe -I eval.py datasets\\site_test --draw             # pictures of misses / false alarms

Writes outputs/eval/<folder>_<time>/: report.txt, per_class.csv, sweep.csv, summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ppe_detect import (CONFIG_FILE, IMG_EXT, LABELS, PERSON_MODEL, PPE_MODEL, NXDetector, PPEChecker, load_detector, model_path,  # noqa: E402
                        iou, load_config, save_config)

FLOOR = 0.05            # the model's own score floor while evaluating: see everything it can find
IOU_MATCH = 0.5
STEPS = [round(x, 2) for x in np.arange(0.10, 0.96, 0.05)]


# ----------------------------------------------------------------------------- data

# Other datasets' class names -> ours. "Person" is scored against the person model.
# Negative classes (no_helmet, no_vest, ...) are ignored here.
ALIASES = {
    "hard_hat": "Hard_Hat", "hardhat": "Hard_Hat", "helmet": "Hard_Hat", "hard-hat": "Hard_Hat", "safety_helmet": "Hard_Hat",
    "reflective_vest": "Reflective_Vest", "vest": "Reflective_Vest", "safety_vest": "Reflective_Vest",
    "safety-vest": "Reflective_Vest", "hi-vis": "Reflective_Vest",
    "safety_glasses": "Safety_Glasses", "goggles": "Safety_Glasses", "glasses": "Safety_Glasses",
    "ear_muffs": "Ear_Muffs", "earmuffs": "Ear_Muffs", "ear-muffs": "Ear_Muffs",
    "gloves": "Gloves", "boots": "Boots", "shoes": "Boots",
    "person": "Person", "worker": "Person", "human": "Person",
    "vests_hard_hats_glasses_ppe": "vests_hard_hats_glasses_PPE",
}
PERSON = "Person"


def canonical(name: str) -> str | None:
    return ALIASES.get(name.strip().lower().replace(" ", "_"))


def read_yaml_names(folder: Path) -> list[str] | None:
    """names: from a Roboflow/Ultralytics data yaml (list or `0: name` form), no PyYAML needed."""
    cands = [folder / "data.yaml", folder.parent / "data.yaml"] + sorted(folder.glob("*.yaml"))
    for p in cands:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        m = re.search(r"^names:\s*\[(.*?)\]", text, re.M | re.S)
        if m:
            return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]
        m = re.search(r"^names:\s*\n((?:\s+(?:-|\d+:).*\n?)+)", text, re.M)
        if m:
            return [re.sub(r"^\s*(?:-|\d+:)\s*", "", ln).strip().strip("'\"")
                    for ln in m.group(1).splitlines() if ln.strip()]
    return None


def find_pairs(folder: Path, split: str | None = None) -> list[tuple[Path, Path]]:
    """DIR/images + DIR/labels (optionally /<split>, Ultralytics layout), or side by side."""
    img_dir = folder / "images" if (folder / "images").is_dir() else folder
    lbl_dir = folder / "labels" if (folder / "labels").is_dir() else folder
    if split:
        img_dir, lbl_dir = img_dir / split, lbl_dir / split
    pairs = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() in IMG_EXT:
            lbl = lbl_dir / (img.stem + ".txt")
            if lbl.exists():
                pairs.append((img, lbl))
    return pairs


def read_labels(path: Path, w: int, h: int, id_map: dict[int, str]) -> list[tuple[str, tuple]]:
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        if cid not in id_map:
            continue
        if len(parts) > 5:  # polygon (segmentation export): use its bounding box
            xs = [float(v) for v in parts[1::2]]
            ys = [float(v) for v in parts[2::2]]
            box = (min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h)
        else:
            cx, cy, bw, bh = map(float, parts[1:5])
            box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        out.append((id_map[cid], box))
    return out


# ----------------------------------------------------------------------------- scoring

def match_image(dets: list[tuple[str, float, tuple]], gts: list[tuple[str, tuple]], thr=IOU_MATCH):
    """Greedy by score, per class. Returns [(cls, score, is_tp)], [(cls, box) missed at any score]."""
    used = set()
    out = []
    for cls, sc, box in sorted(dets, key=lambda d: -d[1]):
        best, best_iou = None, thr
        for j, (gcls, gbox) in enumerate(gts):
            if gcls != cls or j in used:
                continue
            v = iou(box, gbox)
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
        out.append((cls, sc, best is not None))
    return out


def average_precision(scored: list[tuple[float, bool]], n_gt: int) -> float:
    """All-point interpolated AP (VOC 2010+/COCO style at one IoU)."""
    if n_gt == 0:
        return float("nan")
    if not scored:
        return 0.0
    scored = sorted(scored, key=lambda s: -s[0])
    tp = np.cumsum([s[1] for s in scored])
    fp = np.cumsum([not s[1] for s in scored])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def prf_at(scored: list[tuple[float, bool]], n_gt: int, t: float) -> dict:
    tp = sum(1 for s, ok in scored if s >= t and ok)
    fp = sum(1 for s, ok in scored if s >= t and not ok)
    fn = n_gt - tp
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / n_gt if n_gt else float("nan")
    f1 = 2 * p * r / (p + r) if tp else 0.0
    return {"t": t, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def best_threshold(scored, n_gt, min_precision: float | None) -> dict | None:
    rows = [prf_at(scored, n_gt, t) for t in STEPS]
    if min_precision is not None:
        ok = [r for r in rows if r["tp"] and r["precision"] >= min_precision]
        return max(ok, key=lambda r: (r["recall"], -r["t"])) if ok else None
    ok = [r for r in rows if r["tp"]]
    # Best F1; ties -> the higher threshold (fewer false alarms).
    return max(ok, key=lambda r: (round(r["f1"], 4), r["t"])) if ok else None


def evaluate(folder: Path, det=None, cfg: dict | None = None,
             min_precision: float | None = None, draw_dir: Path | None = None,
             split: str | None = None, person_det=None, zoom: str = "off") -> dict:
    """person_det: score the person model too (if the labels have a Person class), and
    supplies the workers for zoom="people". zoom: off | people | tiles (see ppe_detect)."""
    det = det or load_detector(PPE_MODEL)
    cfg = cfg or load_config()
    model_names = det.classes
    names = read_yaml_names(folder)
    if names:   # map by name (aliases), so any dataset's order works
        id_map = {i: canonical(n) for i, n in enumerate(names) if canonical(n)}
    else:
        id_map = dict(model_names)
    people_from_ppe = PERSON in model_names.values()      # fine-tuned model finds workers itself
    if people_from_ppe:
        person_det = None
    can_people = people_from_ppe or person_det is not None
    if zoom == "people" and not can_people:
        raise SystemExit("--zoom people needs the person model")
    checker = PPEChecker.wrap(cfg, det, person_det, people_from_ppe)
    score_people = can_people and PERSON in id_map.values()   # score people only if labelled
    pairs = find_pairs(folder, split)
    if not pairs:
        raise SystemExit(f"No labelled pictures in {folder}{'/' + split if split else ''} (need image + same-name .txt)")

    classes_seen = [c for c in model_names.values() if c != PERSON] + ([PERSON] if score_people else [])
    thr_of = (lambda c: cfg["person_threshold"] if c == PERSON else cfg["thresholds"].get(c, 0.5))
    scored: dict[str, list] = {c: [] for c in classes_seen}
    n_gt: dict[str, int] = {c: 0 for c in classes_seen}
    per_image = []
    n_passes = 0
    t0 = time.time()
    for img_path, lbl_path in pairs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = read_labels(lbl_path, w, h, id_map)
        if not score_people:
            gts = [g for g in gts if g[0] != PERSON]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        people = checker.detect_people(rgb, FLOOR) if (score_people or zoom == "people") else []
        workers = [p for p in people if p.score >= cfg["person_threshold"]]
        found, passes = checker.detect_items(rgb, FLOOR, [p.box for p in workers], zoom=zoom)
        n_passes += passes
        dets = [(d.cls, d.score, d.box) for d in found]
        if score_people:
            dets += [(PERSON, p.score, p.box) for p in people]
        matched = match_image(dets, gts)
        for cls, sc, ok in matched:
            scored.setdefault(cls, []).append((sc, ok))
        for cls, _ in gts:
            n_gt[cls] = n_gt.get(cls, 0) + 1
        # at the configured thresholds, for the per-picture list and drawings
        kept = [(c, s, b) for c, s, b in dets if s >= thr_of(c)]
        m2 = match_image(kept, gts)
        tp = sum(ok for _, _, ok in m2)
        fp = [(c, b) for (c, s, b), (_, _, ok) in zip(sorted(kept, key=lambda d: -d[1]), m2) if not ok]
        missed = missed_gts(kept, gts)
        per_image.append({"file": img_path.name, "labels": len(gts), "found": tp,
                          "false_alarms": len(fp), "missed": len(missed),
                          "missed_items": sorted(c for c, _ in missed), "false_items": sorted(c for c, _ in fp)})
        if draw_dir and (fp or missed):
            draw_dir.mkdir(parents=True, exist_ok=True)
            vis = img.copy()
            for c, b in missed:
                cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (68, 68, 239), 2)
                cv2.putText(vis, "MISSED " + c, (int(b[0]), int(b[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (68, 68, 239), 1)
            for c, b in fp:
                cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (36, 168, 245), 2)
                cv2.putText(vis, "FALSE " + c, (int(b[0]), int(b[3]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36, 168, 245), 1)
            cv2.imwrite(str(draw_dir / f"{img_path.stem}.jpg"), vis)

    classes = []
    for cls in classes_seen:
        s, n = scored.get(cls, []), n_gt.get(cls, 0)
        if n == 0 and not s:
            continue
        cur_t = thr_of(cls)
        best = best_threshold(s, n, min_precision) if n else None
        classes.append({"item": cls, "label": LABELS.get(cls, cls), "labels": n,
                        "ap50": average_precision(s, n), "current": prf_at(s, n, cur_t), "best": best,
                        "sweep": [prf_at(s, n, t) for t in STEPS]})
    aps = [c["ap50"] for c in classes if c["labels"] and c["item"] != PERSON]   # PPE items only
    return {"folder": str(folder) + (f" [{split}]" if split else ""), "pictures": len(per_image),
            "seconds": round(time.time() - t0, 1), "zoom": zoom,
            "ppe_passes_per_picture": round(n_passes / max(1, len(per_image)), 2),
            "map50": float(np.mean(aps)) if aps else float("nan"), "classes": classes,
            "per_image": per_image, "min_precision": min_precision}


def missed_gts(dets, gts):
    used = set()
    for cls, sc, box in sorted(dets, key=lambda d: -d[1]):
        best, best_iou = None, IOU_MATCH
        for j, (gcls, gbox) in enumerate(gts):
            if gcls == cls and j not in used:
                v = iou(box, gbox)
                if v >= best_iou:
                    best, best_iou = j, v
        if best is not None:
            used.add(best)
    return [g for j, g in enumerate(gts) if j not in used]


# ----------------------------------------------------------------------------- report

def pct(v):
    return "  -  " if v != v else f"{100 * v:5.1f}%"


def report_text(res: dict) -> str:
    L = [f"PPE detector on {res['folder']}: {res['pictures']} labelled pictures, {res['seconds']} s, "
         f"zoom {res.get('zoom', 'off')} ({res.get('ppe_passes_per_picture', 1)} PPE passes per picture)",
         f"mAP@0.5 = {pct(res['map50'])}  (average over items that have labels)", ""]
    goal = f"best recall with precision >= {res['min_precision']:.0%}" if res["min_precision"] else "best F1"
    L.append(f"{'item':<16}{'labels':>7}{'AP50':>8} | {'now':>5}{'prec':>8}{'recall':>8} | "
             f"{'tuned':>5}{'prec':>8}{'recall':>8}   ({goal})")
    for c in res["classes"]:
        cur, b = c["current"], c["best"]
        tuned = f"{b['t']:5.2f}{pct(b['precision']):>8}{pct(b['recall']):>8}" if b else f"{'  n/a':>5}{'':>16}"
        L.append(f"{c['label']:<16}{c['labels']:>7}{pct(c['ap50']):>8} | {cur['t']:5.2f}{pct(cur['precision']):>8}"
                 f"{pct(cur['recall']):>8} | {tuned}")
    L += ["", "Items with fewer than ~50 labels: treat the numbers as rough.",
          "Pictures with misses or false alarms at the current thresholds:"]
    for p in res["per_image"]:
        if p["missed"] or p["false_alarms"]:
            L.append(f"  {p['file']}: missed {', '.join(p['missed_items']) or '-'}; "
                     f"false {', '.join(p['false_items']) or '-'}")
    return "\n".join(L)


def write_outputs(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(report_text(res), encoding="utf-8")
    with open(out / "per_class.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "labels", "AP50", "threshold now", "precision now", "recall now",
                    "tuned threshold", "precision tuned", "recall tuned"])
        for c in res["classes"]:
            b = c["best"] or {}
            w.writerow([c["item"], c["labels"], round(c["ap50"], 4), c["current"]["t"],
                        round(c["current"]["precision"], 4), round(c["current"]["recall"], 4),
                        b.get("t", ""), round(b["precision"], 4) if b else "", round(b["recall"], 4) if b else ""])
    with open(out / "sweep.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "threshold", "tp", "fp", "fn", "precision", "recall", "f1"])
        for c in res["classes"]:
            for r in c["sweep"]:
                w.writerow([c["item"], r["t"], r["tp"], r["fp"], r["fn"],
                            round(r["precision"], 4), round(r["recall"], 4), round(r["f1"], 4)])
    slim = {k: v for k, v in res.items() if k != "classes"}
    slim["classes"] = [{k: v for k, v in c.items() if k != "sweep"} for c in res["classes"]]
    (out / "summary.json").write_text(json.dumps(slim, indent=1, default=float), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", help="output folder (default outputs/eval/<folder>_<time>)")
    ap.add_argument("--config", help=f"settings file (default {CONFIG_FILE.name})")
    ap.add_argument("--min-precision", type=float, help="tune for best recall with at least this precision (e.g. 0.9)")
    ap.add_argument("--min-labels", type=int, default=20, help="--save skips items with fewer labels than this")
    ap.add_argument("--save", action="store_true", help="write the tuned thresholds into the settings file")
    ap.add_argument("--draw", action="store_true", help="save pictures of misses and false alarms")
    ap.add_argument("--split", help="Ultralytics layout: images/<split> + labels/<split>, e.g. val")
    ap.add_argument("--no-person", action="store_true", help="don't score the person model on Person labels")
    ap.add_argument("--ppe-model", help="model to test (NX or tools/train_ppe.py export); default: the app's model")
    ap.add_argument("--zoom", choices=["off", "people", "tiles"], default="off",
                    help="second zoomed look for small workers (default off = the raw model)")
    a = ap.parse_args(argv)
    folder = Path(a.folder)
    name = folder.name + (f"-{a.split}" if a.split else "")
    out = Path(a.out) if a.out else ROOT / "outputs" / "eval" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    cfg = load_config(a.config, model=a.ppe_model)
    person = None if a.no_person or not PERSON_MODEL.exists() else NXDetector(PERSON_MODEL)
    det = load_detector(model_path(cfg["ppe_model"]))
    res = evaluate(folder, det=det, cfg=cfg, min_precision=a.min_precision, draw_dir=out / "pictures" if a.draw else None,
                   split=a.split, person_det=person, zoom=a.zoom)
    write_outputs(res, out)
    print(report_text(res))
    print(f"\nWritten to {out}")
    if a.save:
        changed = []
        for c in res["classes"]:
            if c["best"] and c["labels"] >= a.min_labels:
                key = c["item"]
                old = cfg["person_threshold"] if key == PERSON else cfg["thresholds"].get(key)
                if key == PERSON:
                    cfg["person_threshold"] = c["best"]["t"]
                else:
                    cfg["thresholds"][key] = c["best"]["t"]
                changed.append(f"{c['label']} {old} -> {c['best']['t']}")
            elif c["labels"]:
                changed.append(f"{c['label']} kept ({c['labels']} labels < {a.min_labels})")
        save_config(cfg, a.config or CONFIG_FILE)
        print("Saved thresholds: " + "; ".join(changed))


if __name__ == "__main__":
    main()
