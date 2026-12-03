"""PPE check: find workers and their safety gear, say who is missing what.

Two ONNX models in the NX AI Manager ("sclblonnx") format, run here with plain
ONNX Runtime:
  models/FINAL_NX_PPE_MODEL_PERFECT.onnx   PPE items (boots, ear muffs, gloves,
                                           hard hat, reflective vest, safety glasses)
  models/human_v2_deployment.onnx          people (our own model, from 1Rotary)

Both take  image- [1,3,640,640] float RGB 0-255 (NOT 0-1: that gives nothing),
           nms_sensitivity- [1]  = score floor (boxes below it are dropped),
           mask- [640,640] bool  = where detections are allowed,
and return xyxy + score + class rows in the 640x640 letterboxed frame.

    .venv\\Scripts\\python.exe -I ppe_detect.py photo.jpg --out outputs\\annotated
    .venv\\Scripts\\python.exe -I ppe_detect.py samples\\commons --json
    .venv\\Scripts\\python.exe -I ppe_detect.py site.mp4 --events events.jsonl --show
    .venv\\Scripts\\python.exe -I ppe_detect.py rtsp://cam/stream --every 3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
NX_PPE_MODEL = MODELS / "FINAL_NX_PPE_MODEL_PERFECT.onnx"   # the surviving NX model
V1_PPE_MODEL = MODELS / "ppe_v1.onnx"                         # fine-tuned 2026-12-01 (playbook §4.6)
# The app's default PPE model: v1, or the NX model on a PC that doesn't have v1 yet.
PPE_MODEL = V1_PPE_MODEL if V1_PPE_MODEL.exists() else NX_PPE_MODEL
PERSON_MODEL = MODELS / "human_v2_deployment.onnx"
# Settings that belong to a model, by file name (each model's scores run differently).
# v1: tuned on its 80 checkpoint pictures (not the test sets); person 0.35 rather than
# the F1-best 0.15 because a false worker becomes a false "missing gear" alert.
MODEL_SETTINGS = {
    "ppe_v1.onnx": {"thresholds": {"Hard_Hat": 0.35, "Reflective_Vest": 0.30, "Safety_Glasses": 0.30,
                                   "Gloves": 0.45, "Boots": 0.40}, "person_threshold": 0.35},
    "FINAL_NX_PPE_MODEL_PERFECT.onnx": {"thresholds": {}, "person_threshold": 0.45},   # 0.50 defaults
}
CONFIG_FILE = ROOT / "ppe_config.json"
PERSON_CLASS = "Person"   # fine-tuned models (tools/train_ppe.py) detect workers themselves

# Model class name -> what people read. "vests_hard_hats_glasses_PPE" is the
# dataset's umbrella class (Roboflow export); never seen firing, ignored in checks.
LABELS = {
    "Boots": "Safety boots",
    "Ear_Muffs": "Ear protection",
    "Gloves": "Gloves",
    "Hard_Hat": "Hard hat",
    "Reflective_Vest": "Hi-vis vest",
    "Safety_Glasses": "Safety glasses",
    "vests_hard_hats_glasses_PPE": "PPE (general)",
}
ITEM_ORDER = ["Hard_Hat", "Reflective_Vest", "Safety_Glasses", "Ear_Muffs", "Gloves", "Boots"]

# Where on a person each item sits, as a fraction of the person box height
# from the top (y) and how far outside the box sideways it may be (x pad).
BODY_ZONES = {
    "Hard_Hat": (-0.20, 0.30),
    "Safety_Glasses": (-0.05, 0.30),
    "Ear_Muffs": (-0.05, 0.30),
    "Reflective_Vest": (0.12, 0.80),
    "Gloves": (0.15, 1.00),
    "Boots": (0.60, 1.10),
}
SIDE_PAD = 0.20
# Item needs this part of the body in the picture to be judged.
NEEDS_VISIBLE = {"Hard_Hat": "head", "Safety_Glasses": "head", "Ear_Muffs": "head",
                 "Reflective_Vest": "body", "Gloves": "body", "Boots": "feet"}

DEFAULT_CONFIG = {
    "required": ["Hard_Hat", "Reflective_Vest"],
    "thresholds": {   # per item; tuned with eval.py --save once labelled site photos exist
        "Boots": 0.50, "Ear_Muffs": 0.50, "Gloves": 0.50, "Hard_Hat": 0.50,
        "Reflective_Vest": 0.50, "Safety_Glasses": 0.50, "vests_hard_hats_glasses_PPE": 0.50,
    },
    "person_threshold": 0.45,
    # People shorter than this in the 640 px model frame are too small to judge
    # (their hats/vests are ~10 px and get missed). 9 Commons photos: false
    # "missing" at 67-87 px, correct verdicts from 94 px. Re-tune on site footage.
    "min_person_px": 90,
    # Missing-gear alerts: a person without a required item is flagged (red box, alert, log entry).
    # Off = detection only: equipment is still found and counted, nobody is judged.
    "alerts": True,
    "zone": None,               # optional polygon [[x, y], ...] as fractions 0-1 of the picture
    "ppe_model": None,          # filled by load_config: models/ppe_v1.onnx (or the NX model if v1 is missing)
    # Second look, zoomed in, for small far-away workers (CCTV). The model finds
    # hard hats < 10 px in its 640 frame 0/80 times (Construction-PPE CCTV images).
    #   off     one pass (fastest)
    #   people  zoom into each worker shorter than zoom_below_px (model frame)
    #   tiles   full frame + 4 overlapping zoomed quarters (~5x time)
    "zoom": "people",
    "zoom_below_px": 200,
    "zoom_max_crops": 6,
}

COLORS = {  # BGR
    "ok": (94, 197, 34), "missing": (68, 68, 239), "unclear": (36, 168, 245), "person": (212, 182, 6),
    "Hard_Hat": (21, 204, 250), "Reflective_Vest": (0, 140, 255), "Safety_Glasses": (246, 130, 59),
    "Ear_Muffs": (247, 85, 168), "Gloves": (153, 211, 52), "Boots": (180, 160, 140),
    "vests_hard_hats_glasses_PPE": (160, 160, 160),
}


# ----------------------------------------------------------------------------- config

def model_path(p: Path | str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_config(path: Path | str | None = None, model: str | Path | None = None) -> dict:
    """Built-in defaults <- the chosen model's own settings (MODEL_SETTINGS) <- the settings file.
    model: use this PPE model instead of the file's / the default (--ppe-model); the file's
    thresholds are then ignored, as they were set for another model."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    p = Path(path) if path else CONFIG_FILE
    user = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if model is not None:
        mp = Path(model)
        user = {k: v for k, v in user.items() if k not in ("thresholds", "person_threshold")}
        user["ppe_model"] = mp.relative_to(ROOT).as_posix() if mp.is_absolute() and ROOT in mp.parents else str(model)
    model = user.get("ppe_model")
    if not model:
        model = PPE_MODEL.relative_to(ROOT).as_posix()
        if PPE_MODEL == NX_PPE_MODEL and not V1_PPE_MODEL.exists():
            print(f"Note: {V1_PPE_MODEL.relative_to(ROOT).as_posix()} not found; using the NX model. "
                  "Copy ppe_v1.onnx into models/ to use the fine-tuned model.", file=sys.stderr)
    cfg["ppe_model"] = model
    ms = MODEL_SETTINGS.get(Path(model).name, {})
    cfg["thresholds"].update(ms.get("thresholds", {}))
    if "person_threshold" in ms:
        cfg["person_threshold"] = ms["person_threshold"]
    for k, v in user.items():
        if k == "thresholds" and isinstance(v, dict):
            cfg["thresholds"].update({c: float(t) for c, t in v.items()})
        elif k in cfg and k != "ppe_model":
            cfg[k] = v
    cfg["required"] = [r for r in cfg["required"] if r in BODY_ZONES]
    return cfg


def save_config(cfg: dict, path: Path | str | None = None) -> None:
    p = Path(path) if path else CONFIG_FILE
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tmp.replace(p)


# ----------------------------------------------------------------------------- geometry

def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Resize keeping aspect, pad bottom/right with grey. Returns (padded, scale)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = max(1, round(h * r)), max(1, round(w * r))
    out = np.full((size, size, 3), 114, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    return out, r


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def zone_mask(zone, img_w: int, img_h: int, size: int, scale: float) -> np.ndarray:
    """Polygon (fractions of the picture) -> model mask in letterbox space."""
    m = np.zeros((size, size), np.uint8)
    pts = np.array([[x * img_w * scale, y * img_h * scale] for x, y in zone], np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


# ----------------------------------------------------------------------------- models

@dataclass
class Det:
    cls: str
    score: float
    box: tuple  # x1, y1, x2, y2 in original picture pixels (float)

    def as_dict(self):
        return {"item": self.cls, "label": LABELS.get(self.cls, self.cls),
                "score": round(self.score, 3), "box": [round(v, 1) for v in self.box]}


def ort_options(threads: int = 0) -> ort.SessionOptions:
    """ONNX Runtime settings copied from Scene Intelligence (models.py, 2026-10-03): a few threads
    and no busy-waiting between inferences. ORT's default keeps every core spinning; measured here
    (2026-12-03, ppe_v1 + people model, one check every 0.2 s): 88 ms / 2.4 cores by default vs
    82 ms / 0.8 cores like this. PPE_ORT_THREADS overrides the thread count (default 4)."""
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = threads or int(os.environ.get("PPE_ORT_THREADS", "4"))
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return so


class NXDetector:
    """Any sclblonnx detector: image- / nms_sensitivity- / mask- in, xyxysc out."""

    def __init__(self, path: Path | str, threads: int = 0):
        so = ort_options(threads)   # log level 3: the model declares [20,6] but returns [N,6]
        self.path = Path(path)
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        ins = {i.name: i for i in self.sess.get_inputs()}
        self.size = int(ins["image-"].shape[2])
        self.out_name = self.sess.get_outputs()[0].name
        self.classes = parse_classes(self.out_name)

    def detect(self, rgb_letterboxed: np.ndarray, floor: float, mask: np.ndarray | None = None) -> np.ndarray:
        x = rgb_letterboxed.astype(np.float32).transpose(2, 0, 1)[None]
        if mask is None:
            mask = np.ones((self.size, self.size), bool)
        out = self.sess.run(None, {"image-": x, "nms_sensitivity-": np.array([floor], np.float32), "mask-": mask})[0]
        return np.asarray(out, np.float32).reshape(-1, 6)


class YOLODetector:
    """Ultralytics-exported ONNX (tools/train_ppe.py): input `images` RGB 0-1, output
    [1,300,6] xyxy+score+class (end2end, YOLO26) or [1,4+nc,anchors] (older heads, NMS here).
    Same detect() contract as NXDetector: rows in letterbox space, score >= floor."""

    def __init__(self, path: Path | str, threads: int = 0):
        import ast
        so = ort_options(threads)
        self.path = Path(path)
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.in_name, self.size = inp.name, int(inp.shape[2])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.classes = {int(k): v for k, v in ast.literal_eval(meta.get("names", "{}")).items()}

    def detect(self, rgb_letterboxed: np.ndarray, floor: float, mask: np.ndarray | None = None) -> np.ndarray:
        x = (rgb_letterboxed.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = np.asarray(self.sess.run(None, {self.in_name: x})[0], np.float32)[0]
        if out.ndim == 2 and out.shape[1] == 6:            # end2end: x1,y1,x2,y2,score,class
            rows = out[out[:, 4] >= floor]
        else:                                              # [4+nc, anchors]: cx,cy,w,h + class scores
            p = out.T
            cls = p[:, 4:].argmax(1)
            sc = p[np.arange(len(p)), 4 + cls]
            keep = sc >= floor
            p, cls, sc = p[keep], cls[keep], sc[keep]
            xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
            idx = cv2.dnn.NMSBoxesBatched([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
                                          sc.tolist(), cls.tolist(), floor, 0.6) if len(sc) else []
            idx = np.array(idx, int).reshape(-1)
            rows = np.concatenate([xyxy[idx], sc[idx, None], cls[idx, None]], 1).astype(np.float32) if len(idx) else np.zeros((0, 6), np.float32)
        if mask is not None and len(rows):
            cx = np.clip(((rows[:, 0] + rows[:, 2]) / 2).astype(int), 0, self.size - 1)
            cy = np.clip(((rows[:, 1] + rows[:, 3]) / 2).astype(int), 0, self.size - 1)
            rows = rows[mask[cy, cx]]
        return rows.reshape(-1, 6)


def load_detector(path: Path | str):
    """NX/sclblonnx model (input `image-`) or an Ultralytics export (input `images`)."""
    names = {i.name for i in ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).get_inputs()}
    return NXDetector(path) if "image-" in names else YOLODetector(path)


def parse_classes(output_name: str) -> dict[int, str]:
    """'bboxes-format:xyxysc;0:Boots;1:Ear_Muffs' -> {0: 'Boots', 1: 'Ear_Muffs'}"""
    out = {}
    for part in output_name.split(";")[1:]:
        k, _, v = part.partition(":")
        if k.strip().isdigit():
            out[int(k)] = v.strip()
    return out


# ----------------------------------------------------------------------------- checking

@dataclass
class Person:
    box: tuple
    score: float
    items: dict = field(default_factory=dict)        # item -> best Det
    status: str = "ok"                               # ok | missing | unclear
    missing: list = field(default_factory=list)
    unseen: list = field(default_factory=list)       # required but that body part is out of view
    track: int | None = None                         # tracker's internal id
    number: int | None = None                        # "Person 3": given in order once seen in 2 checks

    def as_dict(self):
        return {"box": [round(v, 1) for v in self.box], "score": round(self.score, 3),
                "status": self.status, "missing": self.missing, "unseen": self.unseen,
                "wearing": sorted(self.items, key=ITEM_ORDER.index),
                "items": {k: d.as_dict() for k, d in self.items.items()},
                **({"track": self.track} if self.track is not None else {}),
                **({"number": self.number} if self.number is not None else {})}


def item_on_person(item: Det, person_box) -> float | None:
    """How well an item fits a person's body zone; None if it doesn't. Lower = better."""
    zone = BODY_ZONES.get(item.cls)
    if zone is None:
        return None
    px1, py1, px2, py2 = person_box
    pw, ph = px2 - px1, py2 - py1
    cx = (item.box[0] + item.box[2]) / 2
    cy = (item.box[1] + item.box[3]) / 2
    if not (px1 - SIDE_PAD * pw <= cx <= px2 + SIDE_PAD * pw):
        return None
    fy = (cy - py1) / ph if ph > 0 else 9
    if not (zone[0] <= fy <= zone[1]):
        return None
    mid = (zone[0] + zone[1]) / 2
    return abs(fy - mid) + abs(cx - (px1 + px2) / 2) / max(pw, 1)


def assign_items(people: list[Person], items: list[Det]) -> list[Det]:
    """Give each item to the person it fits best. Returns items nobody wears."""
    loose = []
    for it in sorted(items, key=lambda d: -d.score):
        best, best_cost = None, None
        for p in people:
            c = item_on_person(it, p.box)
            if c is not None and (best_cost is None or c < best_cost):
                best, best_cost = p, c
        if best is None:
            loose.append(it)
        elif it.cls not in best.items or best.items[it.cls].score < it.score:
            best.items[it.cls] = it
    return loose


def visible_parts(person_box, img_w: int, img_h: int) -> set:
    """Which body parts are inside the picture (a box touching the edge is cut off)."""
    x1, y1, x2, y2 = person_box
    edge = 3
    parts = {"body"}
    if y1 > edge:
        parts.add("head")
    if y2 < img_h - edge:
        parts.add("feet")
    return parts


def judge(p: Person, required: list[str], img_w: int, img_h: int, min_px: int, scale: float = 1.0) -> None:
    """scale = model frame / picture, so min_px is measured as the model saw the person."""
    h = (p.box[3] - p.box[1]) * scale
    vis = visible_parts(p.box, img_w, img_h)
    p.missing = [r for r in required if r not in p.items and NEEDS_VISIBLE[r] in vis]
    p.unseen = [r for r in required if r not in p.items and NEEDS_VISIBLE[r] not in vis]
    if h < min_px:
        p.status = "unclear"
    elif p.missing:
        p.status = "missing"
    elif p.unseen:
        p.status = "unclear"
    else:
        p.status = "ok"


class PPEChecker:
    """ppe_model: path (default: config "ppe_model", else the NX model).
    person_model: "auto" = the PPE model's own Person class if it has one (fine-tuned
    models), else models/human_v2_deployment.onnx; a path; or None = no worker check."""

    def __init__(self, config: dict | None = None, ppe_model=None, person_model="auto"):
        self.cfg = config or load_config()
        path = model_path(ppe_model or self.cfg.get("ppe_model") or PPE_MODEL)
        if not path.exists():
            raise SystemExit(f"PPE model not found: {path}")
        self.ppe = load_detector(path)
        self.model_name = path.name
        if person_model == "auto":
            person_model = None if PERSON_CLASS in self.ppe.classes.values() else PERSON_MODEL
            self.people_from_ppe = person_model is None
        else:
            self.people_from_ppe = False
        self.person = load_detector(person_model) if person_model and Path(person_model).exists() else None
        self._full = None   # (id(rgb), floor, rows, scale): the PPE model's full-frame pass, shared

    @classmethod
    def wrap(cls, cfg: dict, ppe, person, people_from_ppe: bool = False) -> "PPEChecker":
        """A checker around already-loaded models (eval.py, tests)."""
        ck = cls.__new__(cls)
        ck.cfg, ck.ppe, ck.person, ck.people_from_ppe, ck._full = cfg, ppe, person, people_from_ppe, None
        ck.model_name = getattr(ppe, "path", Path("?")).name
        return ck

    def _ppe_full(self, rgb: np.ndarray, floor: float):
        """Full-frame PPE pass, run once per picture even when it also supplies the people."""
        if self._full is not None and self._full[0] is rgb and self._full[1] <= floor:
            return self._full[2], self._full[3]
        h, w = rgb.shape[:2]
        lb, r = letterbox(rgb, self.ppe.size)
        mask = zone_mask(self.cfg["zone"], w, h, self.ppe.size, r) if self.cfg.get("zone") else None
        rows = self.ppe.detect(lb, floor, mask)
        self._full = (rgb, floor, rows, r)
        return rows, r

    def supported_items(self) -> set:
        return set(self.ppe.classes.values()) & set(BODY_ZONES)

    def _all_floor(self) -> float:
        return min(list(self.cfg["thresholds"].values()) + [self.cfg["person_threshold"]])

    def detect_people(self, rgb: np.ndarray, floor: float) -> list[Person]:
        h, w = rgb.shape[:2]
        if self.people_from_ppe:
            rows, r = self._ppe_full(rgb, min(floor, self._all_floor()))
            return dedupe_people([Person(clip_box((x1 / r, y1 / r, x2 / r, y2 / r), w, h), float(sc))
                                  for x1, y1, x2, y2, sc, c in rows
                                  if sc >= floor and self.ppe.classes.get(int(c)) == PERSON_CLASS])
        if self.person is None:
            return []
        lb, r = letterbox(rgb, self.person.size)
        mask = zone_mask(self.cfg["zone"], w, h, self.person.size, r) if self.cfg.get("zone") else None
        return dedupe_people([Person(clip_box((x1 / r, y1 / r, x2 / r, y2 / r), w, h), float(sc))
                              for x1, y1, x2, y2, sc, _ in self.person.detect(lb, floor, mask)])

    def detect_items(self, rgb: np.ndarray, floor: float, people_boxes=(), zoom: str | None = None) -> tuple[list[Det], int]:
        """PPE items over the whole picture plus zoomed regions. Returns (items >= floor, passes run)."""
        cfg = self.cfg
        h, w = rgb.shape[:2]
        zoom = cfg.get("zoom", "off") if zoom is None else zoom
        regions = [(0, 0, w, h)] + zoom_regions(zoom, w, h, people_boxes, self.ppe.size,
                                               cfg.get("zoom_below_px", 200), cfg.get("zoom_max_crops", 6))
        out = []
        for i, (x0, y0, x1, y1) in enumerate(regions):
            if i == 0:
                rows, r = self._ppe_full(rgb, floor)
            else:
                crop = rgb[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                lb, r = letterbox(crop, self.ppe.size)
                mask = None
                if cfg.get("zone"):   # zone in picture fractions -> this crop's fractions
                    zone = [[(x * w - x0) / cw, (y * h - y0) / ch] for x, y in cfg["zone"]]
                    mask = zone_mask(zone, cw, ch, self.ppe.size, r)
                rows = self.ppe.detect(lb, floor, mask)
            for a, b, c, d, sc, k in rows:
                name = self.ppe.classes.get(int(k), str(int(k)))
                if sc >= floor and name != PERSON_CLASS:
                    out.append(Det(name, float(sc), clip_box((a / r + x0, b / r + y0, c / r + x0, d / r + y0), w, h)))
        self._full = None
        return (merge_dets(out) if len(regions) > 1 else out), len(regions)

    def check(self, bgr: np.ndarray, required: list[str] | None = None) -> dict:
        cfg = self.cfg
        required = cfg["required"] if required is None else required
        if not cfg.get("alerts", True):
            required = []          # detection only: nobody is judged against a required list
        # an item this model can't detect would make every worker "missing" it
        required = [r for r in required if r in self.supported_items()]
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        people = self.detect_people(rgb, cfg["person_threshold"])
        t1 = time.perf_counter()
        floor = min(cfg["thresholds"].values())
        found, passes = self.detect_items(rgb, floor, [p.box for p in people])
        items = [d for d in found if d.score >= cfg["thresholds"].get(d.cls, 0.5)]
        t2 = time.perf_counter()
        loose = assign_items(people, items)
        model_scale = self.ppe.size / max(w, h)
        for p in people:
            judge(p, required, w, h, cfg["min_person_px"], model_scale)
        people.sort(key=lambda p: p.box[0])
        return {
            "people": people, "items": items, "loose": loose, "required": list(required),
            "size": [w, h],
            "counts": summarize(people),
            "found": found_counts(people, items),
            "ms": {"person": round((t1 - t0) * 1000), "ppe": round((t2 - t1) * 1000),
                   "total": round((time.perf_counter() - t0) * 1000)},
            "passes": passes,
        }


def zoom_regions(mode: str, w: int, h: int, people_boxes, model_size: int = 640,
                 below_px: float = 200, max_crops: int = 6) -> list[tuple]:
    """Extra regions (x0, y0, x1, y1) to run the PPE model on, zoomed in."""
    if mode == "tiles":
        tw, th = int(w * 0.55), int(h * 0.55)
        return [(x, y, x + tw, y + th) for y in (0, h - th) for x in (0, w - tw)]
    if mode != "people":
        return []
    scale = model_size / max(w, h)
    small = sorted((b for b in people_boxes if (b[3] - b[1]) * scale < below_px), key=lambda b: b[3] - b[1])
    crops = []
    for x1, y1, x2, y2 in small:
        ph = y2 - y1
        side = max(ph * 1.4, (x2 - x1) * 1.4, 64)     # square-ish, head to feet + margin
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        crops.append([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2])
    # merge crops that overlap a lot, as long as the result still zooms in >= 2x
    merged = []
    for c in crops:
        for m in merged:
            u = [min(m[0], c[0]), min(m[1], c[1]), max(m[2], c[2]), max(m[3], c[3])]
            if iou(m, c) > 0.2 and max(u[2] - u[0], u[3] - u[1]) <= max(w, h) / 2:
                m[:] = u
                break
        else:
            merged.append(c)
    out = []
    for x0, y0, x1, y1 in merged[:max_crops]:
        x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1))
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            out.append((x0, y0, x1, y1))
    return out


def merge_dets(dets: list[Det], iou_thr: float = 0.5, inside: float = 0.8) -> list[Det]:
    """Per-class NMS across passes; also drop a box mostly inside a stronger one
    (an item cut at a crop edge comes back as a smaller partial box)."""
    keep = []
    for d in sorted(dets, key=lambda d: -d.score):
        dup = False
        for k in keep:
            if k.cls != d.cls:
                continue
            if iou(k.box, d.box) >= iou_thr:
                dup = True
                break
            ix = max(0.0, min(k.box[2], d.box[2]) - max(k.box[0], d.box[0]))
            iy = max(0.0, min(k.box[3], d.box[3]) - max(k.box[1], d.box[1]))
            area = (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])
            if area > 0 and ix * iy / area >= inside:
                dup = True
                break
        if not dup:
            keep.append(d)
    return keep


def clip_box(b, w, h):
    """Into the picture, as plain floats (numpy float32 breaks json.dumps)."""
    return (float(min(max(b[0], 0), w)), float(min(max(b[1], 0), h)),
            float(min(max(b[2], 0), w)), float(min(max(b[3], 0), h)))


def dedupe_people(people: list[Person], thr: float = 0.7) -> list[Person]:
    """The person model has two 'Human' classes; the same body can come back twice."""
    keep = []
    for p in sorted(people, key=lambda p: -p.score):
        if all(iou(p.box, k.box) < thr for k in keep):
            keep.append(p)
    return keep


def found_counts(people, items) -> dict:
    """What was detected, per type: {"Person": n, "Hard_Hat": n, ...} (only types seen)."""
    out = {"Person": len(people)} if people else {}
    for d in items:
        if d.cls in ITEM_ORDER:
            out[d.cls] = out.get(d.cls, 0) + 1
    return out


def summarize(people: list[Person]) -> dict:
    return {"people": len(people),
            "ok": sum(p.status == "ok" for p in people),
            "missing": sum(p.status == "missing" for p in people),
            "unclear": sum(p.status == "unclear" for p in people)}


def result_json(res: dict) -> dict:
    return {"size": res["size"], "required": res["required"], "counts": res["counts"], "found": res.get("found", {}), "ms": res["ms"],
            "people": [p.as_dict() for p in res["people"]],
            "loose_items": [d.as_dict() for d in res["loose"]]}


def short_missing(missing: list[str]) -> str:
    return ", ".join(LABELS[m].lower() for m in missing)


# ----------------------------------------------------------------------------- drawing

def draw(bgr: np.ndarray, res: dict) -> np.ndarray:
    """Every detection boxed and labelled with its type: equipment in its own colour with the
    confidence ("Hard hat 87%"), people as "Person" (label under the box, so it doesn't cover
    the hard hat's). A person missing required gear is red: "NO HARD HAT"."""
    out = bgr.copy()
    h, w = out.shape[:2]
    th = max(1, round(max(h, w) / 700))
    fs = max(0.42, max(h, w) / 1500)
    for p in res["people"]:
        x1, y1, x2, y2 = map(int, p.box)
        missing = p.status == "missing"
        col = COLORS["missing"] if missing else COLORS["person"]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th + 1)
        text = ("NO " + short_missing(p.missing).upper()) if missing else "Person"
        if p.number is not None:
            text += f" {p.number}"
        label(out, text, x1, y2, col, fs, th, below=True)
    for d in res["items"]:
        x1, y1, x2, y2 = map(int, d.box)
        col = COLORS.get(d.cls, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        label(out, f"{LABELS.get(d.cls, d.cls)} {round(d.score * 100)}%", x1, y1, col, fs * 0.9, th)
    return out


def text_colour(col) -> tuple:
    """Black on light label colours (yellow, cyan, green), white on dark ones."""
    b, g, r = col
    return (20, 20, 20) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (255, 255, 255)


def label(img, text, x, y, col, fs, th, below=False):
    """A filled tag with the text: above y (top edge of a box), or below it when below=True;
    moved inside the picture when it would fall off an edge."""
    h, w = img.shape[:2]
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    bh = tht + base + 4
    y0 = y + bh if below else y                       # y0 = bottom of the tag
    y0 = min(h, max(bh, y0))
    x = max(0, min(x, w - tw - 6))
    cv2.rectangle(img, (x, y0 - bh), (x + tw + 6, y0), col, -1)
    cv2.putText(img, text, (x + 3, y0 - base - 1), cv2.FONT_HERSHEY_SIMPLEX, fs, text_colour(col), th, cv2.LINE_AA)


# ----------------------------------------------------------------------------- video

class PersonTracker:
    """Keeps people across frames so one bare head doesn't alert on every frame.

    A track reports a violation once `min_votes` of its last `window` checks were
    'missing' for the same item, then stays quiet for `ttl` seconds.
    A worker who drops out of view for more than `max_age` comes back as a new track; so the
    same item missing at the same spot (box overlap, or centres within one box width) within
    `ttl` is not reported again either (end-to-end test 2026-12-01: one worker re-alerted as
    #7, #12, #19, #27, #30 while a camera looped). Like LPR's "same plate within ttl". Only
    alerts of tracks that have since ended count: while that worker is still tracked, anyone
    next to them is someone else (six workers shoulder to shoulder each get their alert).
    """

    def __init__(self, window=6, min_votes=3, max_age=1.5, ttl=60.0, min_iou=0.3, min_checks=2):
        self.window, self.min_votes, self.max_age, self.ttl, self.min_iou = window, min_votes, max_age, ttl, min_iou
        self.min_checks = min_checks
        self.tracks: dict[int, dict] = {}
        self.next_id = 1
        # Shown numbers: 1, 2, 3 ... in the order people appear, given once a track has been seen in
        # min_checks checks (one-frame false detections used to burn numbers: "#2, #7, #12").
        self.next_number = 1
        self.recent: list[tuple[str, tuple, float, int]] = []   # (item, box, time, track) of reported alerts
        self.ended: list[dict] = []      # people who left the view (sighting(): what they wore); caller takes them

    def _reported_here(self, item: str, box, t: float) -> bool:
        w = max(1.0, box[2] - box[0])
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for it, b, rt, track in self.recent:
            if it != item or t - rt >= self.ttl or track in self.tracks:
                continue
            bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if iou(box, b) >= self.min_iou or ((cx - bx) ** 2 + (cy - by) ** 2) ** 0.5 <= w:
                return True
        return False

    def update(self, people: list[Person], t: float) -> list[dict]:
        events = []
        free = set(self.tracks)
        for p in sorted(people, key=lambda p: -p.score):
            best, best_iou = None, self.min_iou
            for tid in free:
                v = iou(p.box, self.tracks[tid]["box"])
                if v >= best_iou:
                    best, best_iou = tid, v
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = {"history": [], "reported": {}, "first": t, "checks": 0, "seen": {}, "number": None}
            else:
                free.discard(best)
            tr = self.tracks[best]
            tr.update(box=p.box, last=t)
            tr["checks"] += 1
            if tr["number"] is None and tr["checks"] >= self.min_checks:
                tr["number"], self.next_number = self.next_number, self.next_number + 1
            p.number = tr["number"]
            for k in p.items:
                tr["seen"][k] = tr["seen"].get(k, 0) + 1
            p.track = best
            if p.status != "unclear":
                tr["history"] = (tr["history"] + [set(p.missing)])[-self.window:]
            for item in {m for s in tr["history"] for m in s}:
                votes = sum(item in s for s in tr["history"])
                last = tr["reported"].get(item)
                if votes >= self.min_votes and (last is None or t - last >= self.ttl):
                    tr["reported"][item] = t
                    if self._reported_here(item, p.box, t):
                        continue          # same worker back under a new track: already reported
                    self.recent = [r for r in self.recent if t - r[2] < self.ttl] + [(item, tuple(p.box), t, best)]
                    events.append({"track": best, "number": tr["number"], "missing": item, "label": LABELS[item],
                                   "votes": votes, "of": len(tr["history"]),
                                   "first_seen": round(tr["first"], 2), "time": round(t, 2),
                                   "box": [round(v, 1) for v in p.box]})
        for tid in [k for k, v in self.tracks.items() if t - v["last"] > self.max_age]:
            self._end(tid)
        return events

    def _end(self, tid: int) -> None:
        tr = self.tracks.pop(tid)
        if tr["checks"] >= self.min_checks:          # a one-frame "person" is usually a false detection
            self.ended.append(self.sighting(tid, tr))

    def sighting(self, tid: int, tr: dict) -> dict:
        """One person seen: the equipment seen on them in at least 2 checks and 30% of them
        (one stray box doesn't count), the items they were alerted for, when."""
        need = max(2, math.ceil(0.3 * tr["checks"])) if tr["checks"] > 1 else 1
        wore = [k for k in ITEM_ORDER if tr["seen"].get(k, 0) >= need]
        return {"track": tid, "number": tr["number"], "items": wore, "alerted": sorted(tr["reported"], key=ITEM_ORDER.index),
                "checks": tr["checks"], "first_seen": round(tr["first"], 2), "last_seen": round(tr["last"], 2),
                "box": [round(v, 1) for v in tr["box"]]}

    def flush(self) -> list[dict]:
        """End every track (the video ended or the viewer stopped) and return all sightings not yet taken."""
        for tid in list(self.tracks):
            self._end(tid)
        return self.take_ended()

    def take_ended(self) -> list[dict]:
        out, self.ended = self.ended, []
        return out


def open_source(src: str):
    if src.isdigit():
        return cv2.VideoCapture(int(src))
    cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    return cap


def run_video(checker: PPEChecker, src: str, every: int, show: bool, events_path: str | None,
              out_path: str | None, tracker: PersonTracker) -> None:
    cap = open_source(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open {src}")
    live = src.isdigit() or "://" in src
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    ev_f = open(events_path, "a", encoding="utf-8") if events_path else None
    n, t_start, t_proc = 0, time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if (n - 1) % every:
                continue
            t = (time.time() - t_start) if live else n / fps
            a = time.perf_counter()
            res = checker.check(frame)
            t_proc += time.perf_counter() - a
            for e in tracker.update(res["people"], t):
                e.update(source=src, frame=n, wall=time.strftime("%Y-%m-%dT%H:%M:%S"))
                print(json.dumps(e), flush=True)
                if ev_f:
                    ev_f.write(json.dumps(e) + "\n")
                    ev_f.flush()
            if show or out_path:
                vis = draw(frame, res)          # track numbers are in the person labels
                if out_path:
                    if writer is None:
                        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / every,
                                                 (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if show:
                    cv2.imshow("PPE check (q to quit)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if writer:
            writer.release()
        if ev_f:
            ev_f.close()
        if show:
            cv2.destroyAllWindows()
    k = max(1, (n + every - 1) // every)
    print(f"# {n} frames, {k} checked, {1000 * t_proc / k:.0f} ms per check", file=sys.stderr)


# ----------------------------------------------------------------------------- CLI

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="image, folder of images, video file, RTSP URL or webcam number")
    ap.add_argument("--out", help="images: folder for annotated pictures; video: annotated .mp4")
    ap.add_argument("--json", action="store_true", help="print the full result per image as JSON")
    ap.add_argument("--config", help=f"settings file (default {CONFIG_FILE.name} if present)")
    ap.add_argument("--require", help="comma list overriding required items, e.g. Hard_Hat,Reflective_Vest,Boots")
    ap.add_argument("--conf", type=float, help="one threshold for every item (overrides the config)")
    ap.add_argument("--no-person", action="store_true", help="PPE items only (no worker check)")
    ap.add_argument("--ppe-model", help="PPE model .onnx (NX or tools/train_ppe.py export); default: config, else the NX model")
    ap.add_argument("--zoom", choices=["off", "people", "tiles"], help="override the config's zoom mode")
    ap.add_argument("--every", type=int, default=1, help="video: check every Nth frame")
    ap.add_argument("--show", action="store_true", help="video: show a window")
    ap.add_argument("--events", help="video: append violation events (JSON lines) to this file")
    ap.add_argument("--votes", type=int, default=3, help="video: missing in this many of the last 6 checks -> event")
    ap.add_argument("--ttl", type=float, default=60, help="video: seconds before the same person/item alerts again")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, model=a.ppe_model)
    if a.conf is not None:
        cfg["thresholds"] = {k: a.conf for k in cfg["thresholds"]}
    if a.require is not None:
        cfg["required"] = [r.strip() for r in a.require.split(",") if r.strip() in BODY_ZONES]
    if a.zoom:
        cfg["zoom"] = a.zoom
    checker = PPEChecker(cfg, ppe_model=a.ppe_model, person_model=None if a.no_person else "auto")

    src = Path(a.source)
    if src.is_dir() or (src.is_file() and src.suffix.lower() in IMG_EXT):
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print(f"{f.name}: cannot read", file=sys.stderr)
                continue
            res = checker.check(img)
            if a.json:
                print(json.dumps({"file": f.name, **result_json(res)}))
            else:
                c = res["counts"]
                items = {}
                for d in res["items"]:
                    items[d.cls] = items.get(d.cls, 0) + 1
                line = ", ".join(f"{LABELS[k]} {v}" for k, v in sorted(items.items()))
                print(f"{f.name}: {c['people']} people, {c['ok']} ok, {c['missing']} missing gear, "
                      f"{c['unclear']} unclear | items: {line or 'none'} | {res['ms']['total']} ms")
                for p in res["people"]:
                    if p.status == "missing":
                        print(f"    worker at x={int(p.box[0])}: no {short_missing(p.missing)}")
            if a.out:
                cv2.imwrite(str(Path(a.out) / f"{f.stem}_ppe.jpg"), draw(img, res))
        return
    run_video(checker, a.source, max(1, a.every), a.show, a.events, a.out,
              PersonTracker(min_votes=a.votes, ttl=a.ttl))


if __name__ == "__main__":
    main()
