"""Turn a folder of video clips into frames ready for labelling (playbook §2.3).

    .venv\\Scripts\\python.exe -I tools\\extract_frames.py C:\\path\\to\\clips --out datasets\\web-clips-2026-12
        [--every 2] [--min-change 8] [--keep-empty 0.15] [--holdout 0.3] [--seed 1]
        [--holdout-clips "name part" ...] [--no-people-filter] [--no-prelabel] [--max-per-clip 80]

What it does, per clip (whole clips only go to one side of the split):
  1. one frame every --every seconds;
  2. drops near-duplicates of the last kept frame: no block of a 6x8 grid changed by
     --min-change grey levels. Per block, not over the whole frame: on a fixed CCTV camera
     workers are a small part of the picture (whole-frame change 1-6 levels on the first
     clips, so a whole-frame rule dropped moving workers; busiest block 10-36);
  3. drops frames with no worker in them (the app's model, Person class; if the whole frame
     finds nobody, 4 zoomed quarters are tried, as far CCTV workers are small), but keeps a
     share (--keep-empty) of them: empty frames teach the model what is NOT PPE;
  4. assigns the clip to tune/ or holdout/ (about --holdout of the frames go to holdout;
     --holdout-clips forces clips whose name contains that text into holdout).

Writes
  <out>/tune/images/*.jpg, <out>/tune/labels/ (empty: your labels go here), data.yaml
  <out>/holdout/... the same (never trained on: tools/build_train_set.py refuses it)
  <out>/<split>/prelabels/*.txt + classes.txt   the model's guesses (YOLO format) to correct in
                CVAT / Label Studio. NOT labels: eval.py would score the model against itself.
  <out>/review/<clip>.jpg                        contact sheet of the kept frames
  <out>/SOURCES.csv                              one row per clip: fill in source + licence
  <out>/README.txt                               what to do next
Frame names: <clip>__t<seconds>.jpg (the time in the clip), so any frame can be found again.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ppe_detect import PERSON_CLASS, PPEChecker, load_config, zoom_regions  # noqa: E402

VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".webm", ".mpg", ".mpeg", ".wmv"}
CLASSES = ["Hard_Hat", "Reflective_Vest", "Safety_Glasses", "Gloves", "Boots", "Person"]   # = build_train_set
PRELABEL_FLOOR = {"Person": 0.35}      # else the app's own thresholds for the model


def slug(name: str, n: int = 40) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")
    return (s[:n].rstrip("-") or "clip")


def small_grey(img) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def block_change(a: np.ndarray, b: np.ndarray) -> float:
    """Largest mean grey change over a 6x8 grid of blocks (54x96 picture)."""
    return float(np.abs(a - b).reshape(6, 9, 8, 12).mean(axis=(1, 3)).max())


def has_worker(checker: PPEChecker, frame, floor: float) -> bool:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if checker.detect_people(rgb, floor):
        return True
    h, w = rgb.shape[:2]
    for x0, y0, x1, y1 in zoom_regions("tiles", w, h, [], checker.ppe.size):
        if checker.detect_people(np.ascontiguousarray(rgb[y0:y1, x0:x1]), floor):
            return True
    return False


def sample_clip(path: Path, every: float, min_change: float):
    """(time, frame) every `every` s, skipping near-duplicates of the last kept frame."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(fps * every))
    last, i, dupes = None, 0, 0
    out = []
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                g = small_grey(frame)
                if last is not None and block_change(g, last) < min_change:
                    dupes += 1
                else:
                    out.append((i / fps, frame))
                    last = g
        i += 1
    cap.release()
    return out, {"fps": round(fps, 2), "seconds": round((n_frames or i) / fps, 1), "duplicates": dupes}


def prelabels(checker: PPEChecker, frame) -> list[str]:
    """The model's boxes as YOLO lines (class cx cy w h), for a person to correct."""
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    people = checker.detect_people(rgb, PRELABEL_FLOOR["Person"])
    items, _ = checker.detect_items(rgb, min(checker.cfg["thresholds"].values()), [p.box for p in people])
    rows = [(PERSON_CLASS, p.box) for p in people]
    rows += [(d.cls, d.box) for d in items if d.score >= checker.cfg["thresholds"].get(d.cls, 0.5)]
    lines = []
    for cls, (x1, y1, x2, y2) in rows:
        if cls in CLASSES:
            lines.append(f"{CLASSES.index(cls)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def contact_sheet(frames: list, path: Path, cols: int = 6, tile_w: int = 240) -> None:
    if not frames:
        return
    tiles = []
    for t, f in frames:
        s = tile_w / f.shape[1]
        tile = cv2.resize(f, (tile_w, max(1, int(f.shape[0] * s))), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{t:.0f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def choose_holdout(counts: dict[str, int], share: float, forced: list[str], seed: int) -> set[str]:
    """Whole clips into holdout until about `share` of the frames are there."""
    hold = {c for c in counts if any(f.lower() in c.lower() for f in forced)}
    total = sum(counts.values()) or 1
    order = sorted(c for c in counts if c not in hold)
    random.Random(seed).shuffle(order)
    for c in order:
        if sum(counts[h] for h in hold) / total >= share:
            break
        if counts[c] and (sum(counts[h] for h in hold) + counts[c]) / total <= share + 0.12:
            hold.add(c)
    return hold


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", help="folder with video files (or one video file)")
    ap.add_argument("--out", required=True, help="e.g. datasets\\web-clips-2026-12")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between frames")
    ap.add_argument("--min-change", type=float, default=8, help="skip frames where no block changed this many grey levels")
    ap.add_argument("--keep-empty", type=float, default=0.15, help="share of frames without workers to keep")
    ap.add_argument("--max-per-clip", type=int, default=80)
    ap.add_argument("--holdout", type=float, default=0.3, help="share of frames (whole clips) for holdout")
    ap.add_argument("--holdout-clips", nargs="*", default=[], help="clips whose name contains this go to holdout")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-people-filter", action="store_true", help="keep frames without workers too")
    ap.add_argument("--no-prelabel", action="store_true", help="don't write the model's guesses")
    a = ap.parse_args(argv)

    src = Path(a.clips)
    clips = sorted(p for p in (src.iterdir() if src.is_dir() else [src]) if p.suffix.lower() in VIDEO_EXT)
    if not clips:
        sys.exit(f"No video files in {src}")
    out = Path(a.out)
    if any(k in out.name.lower() for k in ("holdout", "test")):
        sys.exit("Name the output folder after the footage (e.g. web-clips-2026-12); it gets tune/ and holdout/ inside")
    if (out / "tune").exists() or (out / "holdout").exists():
        sys.exit(f"{out} already has frames: pick a new folder (never mix two extractions)")
    rng = random.Random(a.seed)
    checker = PPEChecker(load_config(ROOT / "does_not_exist.json")) if not (a.no_people_filter and a.no_prelabel) else None
    print(f"Model: {checker.model_name if checker else '-'}; {len(clips)} clips -> {out}")

    kept: dict[str, list] = {}
    info: dict[str, dict] = {}
    names: dict[str, str] = {}
    for clip in clips:
        name = slug(clip.stem)
        while name in names:
            name += "-2"
        names[name] = clip.name
        frames, meta = sample_clip(clip, a.every, a.min_change)
        sampled = len(frames)
        keep, empty = [], 0
        for t, f in frames:
            worker = True if a.no_people_filter else has_worker(checker, f, PRELABEL_FLOOR["Person"])
            if worker or rng.random() < a.keep_empty:
                keep.append((t, f, worker))
                empty += not worker
        if len(keep) > a.max_per_clip:      # spread over the whole clip
            idx = np.linspace(0, len(keep) - 1, a.max_per_clip).round().astype(int)
            keep = [keep[i] for i in sorted(set(idx))]
        kept[name] = keep
        info[name] = {**meta, "sampled": sampled, "kept": len(keep), "empty_kept": sum(not k[2] for k in keep),
                      "size": f"{frames[0][1].shape[1]}x{frames[0][1].shape[0]}" if frames else "-"}
        print(f"  {clip.name[:60]:60}  {meta['seconds']:6.1f} s  sampled {sampled:3}  "
              f"near-duplicates {meta['duplicates']:3}  kept {len(keep):3} ({info[name]['empty_kept']} without workers)")

    hold = choose_holdout({k: len(v) for k, v in kept.items()}, a.holdout, a.holdout_clips, a.seed)
    names_yaml = "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    for split in ("tune", "holdout"):
        for sub in ("images", "labels") + (() if a.no_prelabel else ("prelabels",)):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        (out / split / "data.yaml").write_text(f"# {split} frames from {src}\n{names_yaml}", encoding="utf-8")
        if not a.no_prelabel:
            (out / split / "prelabels" / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    (out / "review").mkdir(parents=True, exist_ok=True)

    n_pre = 0
    for name, keep in kept.items():
        split = "holdout" if name in hold else "tune"
        for t, f, _ in keep:
            stem = f"{name}__t{t:07.1f}"
            cv2.imwrite(str(out / split / "images" / f"{stem}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not a.no_prelabel:
                lines = prelabels(checker, f)
                n_pre += len(lines)
                (out / split / "prelabels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        contact_sheet([(t, f) for t, f, _ in keep], out / "review" / f"{name}.jpg")
        info[name]["split"] = split

    with open(out / "SOURCES.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "file", "split", "seconds", "size", "fps", "frames kept", "without workers",
                    "source (where it came from)", "licence", "may train on (yes/no)", "notes"])
        for name in kept:
            i = info[name]
            w.writerow([name, names[name], i["split"], i["seconds"], i["size"], i["fps"], i["kept"], i["empty_kept"],
                        "", "unknown", "no", ""])
    n_t = sum(len(v) for k, v in kept.items() if k not in hold)
    n_h = sum(len(v) for k, v in kept.items() if k in hold)
    (out / "README.txt").write_text(f"""Frames for labelling, made by tools/extract_frames.py from {src}

tune/     {n_t} frames from {len(kept) - len(hold)} clips: label these; may be used for tuning (and training, once licences are cleared)
holdout/  {n_h} frames from {len(hold)} clips: label these too, but NEVER train on them; test only, once per candidate
review/   one contact sheet per clip

Next steps (playbook §2.3 and §4):
1. Fill in SOURCES.csv: where each clip came from, its licence, and whether we may train on it.
   Clips from YouTube / vendor demo reels: licence "unknown", may train on "no" (test only).
2. Label each split in CVAT or Label Studio (local). Start from prelabels/ (the model's guesses,
   YOLO format, classes.txt) and CORRECT them: fix wrong boxes, delete false ones, add missed ones.
   Export as YOLO into <split>/labels/ (same file names as the images; empty .txt = nothing there).
   Labelling rules: playbook §2.3 (orange shirt without stripes is not a vest; a cap is not a hard hat).
3. Measure the current model on the corrected labels:
   .venv\\Scripts\\python.exe -I eval.py {out}\\tune --zoom people --draw
4. Only clips marked "may train on: yes" may go into a training set (tools/build_train_set.py checks this).
""", encoding="utf-8")
    print(f"\ntune: {n_t} frames ({len(kept) - len(hold)} clips)   holdout: {n_h} frames ({len(hold)} clips: "
          f"{', '.join(sorted(hold))})")
    if not a.no_prelabel:
        print(f"pre-labels: {n_pre} boxes (the model's guesses, in prelabels/, to correct)")
    print(f"Written {out}  (next: fill in SOURCES.csv, then label; see README.txt)")


if __name__ == "__main__":
    main()
