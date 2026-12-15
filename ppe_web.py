"""PPE Detection web app (local, standard library HTTP server, no extra installs).

    .venv\\Scripts\\python.exe -I ppe_web.py [--port 8020] [--open] [--data DIR]

Pages:   /            the checker (web/app.html)
API:     GET  /api/health
         GET  /api/samples                    sample photos (samples/commons)
         GET  /api/sample/<name>.jpg
         POST /api/check?name=<file name>     body = image bytes -> result + annotated picture
         GET  /api/config                     required items, thresholds, item names
         POST /api/config                     JSON {required, thresholds, min_person_px, zoom} (saved to ppe_config.json)
         GET  /api/log?day=YYYY-MM-DD         checks of a day (newest first)
         GET  /api/log/export?day=..&format=csv|json
         GET  /captures/<day>/<id>.jpg        annotated picture of a logged check
  Live (same design as LPR-Demo, see ppe_live.py):
         POST /api/frame?session=&t=&source=video|webcam&name=   body = one JPEG frame from the
                                              browser's video / webcam -> workers, items, new alerts
         POST /api/reset?session=             fresh tracker for that session
         POST /api/end?session=               playback stopped: log everyone still in view
         GET  /stream?src=&session=[&resume=1]   MJPEG of a network camera (rtsp://...) or a
                                              video file on this PC, checked and marked server-side
         GET  /stream?nx=<camera id>&name=&session=   a camera through the NX server (no address/login)
  NX Witness (ppe_nx.py, same as the Pallet Box Counter):
         GET  /api/nx[?check=1]               is NX there, the saved login (never the password)
         POST /api/nx                         JSON {url, user, password}: test the login, then save it
         POST /api/nx/forget                  remove the saved login
         GET  /api/nx/cameras                 the NX server's cameras
         GET  /api/nx/thumb?id=               a still of one camera (for the picker)
         GET  /api/events?session=&since=N    alerts of a /stream session + "camera" signal state
                                              (live | reconnecting | ended, drops, attempt, last_frame_age)

Each photo check is appended to records/<day>.jsonl (with "found": detections per type) and its
annotated picture saved to captures/<day>/<id>.jpg. Live sources log one "sighting" per person
seen (when they leave the view: the equipment detected on them) and, when missing-gear alerts
are on, one "alert" per worker missing a required item (3 of their last 6 checks), each with a
close-up. Binds to localhost by default.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import socket
import sys
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ppe_detect import CONFIG_FILE, ITEM_ORDER, LABELS, PPEChecker, draw, load_config, save_config  # noqa: E402
import ppe_live  # noqa: E402
import ppe_nx  # noqa: E402
from ppe_live import SOURCES, Grabber, close_up, get_session, lost_frame, safe_source_name  # noqa: E402

WEB = ROOT / "web"
SAMPLES = ROOT / "samples" / "commons"
DATA = ROOT
CONFIG_PATH = CONFIG_FILE
MAX_UPLOAD = 25 * 1024 * 1024
MAX_FRAME = 8 * 1024 * 1024
MAX_SIDE = 2560
SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ID_RE = re.compile(r"^[0-9a-f]{12}$")
SAMPLE_RE = re.compile(r"^[A-Za-z0-9_\- ]{1,80}\.jpe?g$")
CTYPES = {".css": "text/css; charset=utf-8", ".woff2": "font/woff2", ".woff": "font/woff", ".html": "text/html; charset=utf-8",
          ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".txt": "text/plain; charset=utf-8"}

CHECKER: PPEChecker | None = None
_NX: ppe_nx.Nx | None = None
THUMBS: dict[str, tuple[float, bytes]] = {}     # NX camera pictures for the picker, kept 30 s


def nx() -> ppe_nx.Nx:
    """The NX Witness connection; its login is kept in nx_login.json next to records/."""
    global _NX
    if _NX is None:
        _NX = ppe_nx.Nx(Path(DATA) / "nx_login.json")
    return _NX
CHECK_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()


def records_dir() -> Path:
    return DATA / "records"


def captures_dir() -> Path:
    return DATA / "captures"


def encode_jpg(img, quality=85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def shrink(img, side):
    s = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def check_picture(data: bytes, name: str) -> dict:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("That file isn't a picture we can open (use JPG, PNG, BMP or WebP).")
    img = shrink(img, MAX_SIDE)
    with CHECK_LOCK:
        res = CHECKER.check(img)
    annotated = draw(img, res)
    now = datetime.now().astimezone()
    day = now.strftime("%Y-%m-%d")
    rid = uuid.uuid4().hex[:12]
    (captures_dir() / day).mkdir(parents=True, exist_ok=True)
    (captures_dir() / day / f"{rid}.jpg").write_bytes(encode_jpg(shrink(annotated, 960), 80))
    c = res["counts"]
    alerts = CHECKER.cfg.get("alerts", True)
    workers = [{"x": round(p.box[0]), "status": p.status, "missing": p.missing, "unseen": p.unseen,
                "wearing": sorted(p.items, key=ITEM_ORDER.index)} for p in res["people"]]
    gaps = {}
    for p in res["people"]:
        for m in p.missing:
            gaps[m] = gaps.get(m, 0) + 1
    entry = {
        "id": rid, "day": day, "time": now.isoformat(timespec="seconds"), "epoch": round(now.timestamp(), 3),
        "file": name, "people": c["people"], "ok": c["ok"], "missing": c["missing"], "unclear": c["unclear"],
        "result": ("violation" if c["missing"] else ("ok" if c["ok"] else ("unclear" if c["people"] else "nobody")))
                  if alerts else ("detected" if res["found"] else "nobody"),
        "found": res["found"], "alerts": alerts,
        "gaps": {k: gaps[k] for k in ITEM_ORDER if k in gaps},
        "required": res["required"], "workers": workers,
        "items": sorted({d.cls for d in res["items"]}, key=lambda k: ITEM_ORDER.index(k) if k in ITEM_ORDER else 99),
        "picture": f"/captures/{day}/{rid}.jpg",
    }
    entry["source"], entry["kind"] = "photo", "photo"
    append_log(entry)
    return {**entry, "ms": res["ms"]["total"], "size": [img.shape[1], img.shape[0]],
            "annotated": "data:image/jpeg;base64," + base64.b64encode(encode_jpg(annotated, 80)).decode()}


def append_log(entry: dict) -> None:
    records_dir().mkdir(parents=True, exist_ok=True)
    with LOG_LOCK, open(records_dir() / f"{entry['day']}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def item_order(k: str) -> int:
    return ITEM_ORDER.index(k) if k in ITEM_ORDER else 99


def log_alerts(sess, events: list[dict], frame, res: dict, t: float) -> list[dict]:
    """One log entry per worker with new alerts in this frame (a worker missing a hat AND a
    vest is one entry), with a close-up of that worker."""
    by_track: dict[int, list[dict]] = {}
    for e in events:
        by_track.setdefault(e["track"], []).append(e)
    if not by_track:
        return []
    annotated = draw(frame, res)
    people = {p.track: p for p in res["people"]}
    out = []
    for track, evs in by_track.items():
        now = datetime.now().astimezone()
        day, rid = now.strftime("%Y-%m-%d"), uuid.uuid4().hex[:12]
        p = people.get(track)
        box = p.box if p else evs[0]["box"]
        (captures_dir() / day).mkdir(parents=True, exist_ok=True)
        (captures_dir() / day / f"{rid}.jpg").write_bytes(encode_jpg(close_up(annotated, box), 82))
        missing = sorted({e["missing"] for e in evs}, key=item_order)
        entry = {
            "id": rid, "day": day, "time": now.isoformat(timespec="seconds"), "epoch": round(now.timestamp(), 3),
            "file": sess.source_name, "source": sess.source, "kind": "alert", "track": track,
            "person": evs[0].get("number"),
            "video_time": round(t, 1) if sess.source == "video" else None,
            "people": 1, "ok": 0, "missing": 1, "unclear": 0, "result": "violation",
            "gaps": {m: 1 for m in missing}, "required": res["required"],
            "workers": [{"x": round(box[0]), "status": "missing", "missing": missing, "unseen": [],
                         "wearing": sorted(p.items, key=item_order) if p else []}],
            "items": sorted({k for k in (p.items if p else {})}, key=item_order),
            "votes": f"{evs[0]['votes']} of {evs[0]['of']}",
            "picture": f"/captures/{day}/{rid}.jpg",
        }
        append_log(entry)
        out.append(entry)
    return out


def keep_snaps(sess, frame, res: dict) -> None:
    """Per tracked person, the close-up where most equipment was seen: the picture of their sighting."""
    annotated = None
    for p in res["people"]:
        if p.track is None:
            continue
        have = sess.snaps.get(p.track)
        if have is None or len(p.items) > have[0]:
            if annotated is None:
                annotated = draw(frame, res)
            sess.snaps[p.track] = (len(p.items), encode_jpg(close_up(annotated, p.box), 82))


def log_sightings(sess, sightings: list[dict]) -> list[dict]:
    """One log entry per person who left the view (or was in view when the video ended):
    the equipment detected on them, with their close-up."""
    out = []
    for g in sightings:
        now = datetime.now().astimezone()
        day, rid = now.strftime("%Y-%m-%d"), uuid.uuid4().hex[:12]
        snap = sess.snaps.pop(g["track"], None)
        picture = None
        if snap:
            (captures_dir() / day).mkdir(parents=True, exist_ok=True)
            (captures_dir() / day / f"{rid}.jpg").write_bytes(snap[1])
            picture = f"/captures/{day}/{rid}.jpg"
        entry = {
            "id": rid, "day": day, "time": now.isoformat(timespec="seconds"), "epoch": round(now.timestamp(), 3),
            "file": sess.source_name, "source": sess.source, "kind": "sighting", "track": g["track"],
            "person": g.get("number"),
            "video_time": round(g["first_seen"], 1) if sess.source == "video" else None,
            "seconds": round(g["last_seen"] - g["first_seen"], 1), "checks": g["checks"],
            "people": 1, "ok": 0, "missing": 0, "unclear": 0, "result": "detected",
            "found": {"Person": 1, **{k: 1 for k in g["items"]}}, "items": g["items"], "alerted": g["alerted"],
            "gaps": {}, "picture": picture,
        }
        append_log(entry)
        out.append(entry)
    # tracks too short to log leave their pictures behind
    for tid in [k for k in sess.snaps if k not in sess.tracker.tracks]:
        del sess.snaps[tid]
    return out


def check_frame(img, sess, t: float) -> tuple[dict, list[dict]]:
    """One live frame: check it, track the people, log new alerts and the people who left."""
    with CHECK_LOCK:
        res = CHECKER.check(img)
    with sess.lock:
        events = sess.tracker.update(res["people"], t)
        keep_snaps(sess, img, res)
        entries = log_alerts(sess, events, img, res, t) + log_sightings(sess, sess.tracker.take_ended())
        sess.entries.extend(entries)
    return res, entries


def end_session(sess) -> list[dict]:
    """The video ended / the viewer stopped: everyone still in view counts as seen."""
    with sess.lock:
        entries = log_sightings(sess, sess.tracker.flush())
        sess.entries.extend(entries)
    return entries


def frame_json(res: dict, entries: list[dict]) -> dict:
    """What the browser needs to draw a frame (it draws the boxes itself)."""
    return {
        "workers": [{"box": [round(v, 1) for v in p.box], "status": p.status, "missing": p.missing,
                     "unseen": p.unseen, "wearing": sorted(p.items, key=item_order), "track": p.track,
                     "number": p.number}
                    for p in res["people"]],
        "items": [{"item": d.cls, "box": [round(v, 1) for v in d.box], "score": round(d.score, 2)} for d in res["items"]],
        "counts": res["counts"], "found": res["found"], "required": res["required"], "ms": res["ms"]["total"],
        "size": list(res["size"]), "entries": entries,
    }


def read_log(day: str) -> list[dict]:
    p = records_dir() / f"{day}.jsonl"
    if not p.exists():
        return []
    with LOG_LOCK:
        lines = p.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    out.reverse()
    return out


def log_days() -> list[str]:
    if not records_dir().exists():
        return []
    return sorted((p.stem for p in records_dir().glob("*.jsonl") if DAY_RE.match(p.stem)), reverse=True)


def csv_cell(v) -> str:
    s = "" if v is None else str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


SOURCE_TEXT = {"photo": "Photo", "video": "Video file", "webcam": "Webcam", "camera": "Network camera"}
EVENT_TEXT = {"photo": "Photo checked", "sighting": "Person detected", "alert": "Missing-gear alert"}


def log_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["time", "event", "source", "photo / camera / video", "people"] + [LABELS[k] for k in ITEM_ORDER]
               + ["missing gear (alert)", "required"])
    for r in rows:
        kind = r.get("kind", "photo")
        found = r.get("found") or {"Person": r.get("people", 0), **{k: 1 for k in r.get("items", [])}}  # older entries
        gaps = "; ".join(f"{LABELS[k]} x{v}" for k, v in r.get("gaps", {}).items())
        src = SOURCE_TEXT.get(r.get("source", "photo"), r.get("source", ""))
        w.writerow([csv_cell(x) for x in (r["time"], EVENT_TEXT.get(kind, kind), src, r["file"], found.get("Person", 0),
                                           *(found.get(k, 0) for k in ITEM_ORDER), gaps,
                                           ", ".join(LABELS[k] for k in r.get("required", [])))])
    return "\ufeff" + buf.getvalue()


def public_config() -> dict:
    cfg = CHECKER.cfg
    return {"required": cfg["required"], "alerts": cfg.get("alerts", True), "thresholds": cfg["thresholds"],
            "min_person_px": cfg["min_person_px"],
            "zoom": cfg.get("zoom", "off"), "model": CHECKER.model_name, "items": [{"id": k, "label": LABELS[k], "supported": k in CHECKER.supported_items()} for k in ITEM_ORDER]}


def apply_config(body: dict) -> None:
    cfg = json.loads(json.dumps(CHECKER.cfg))
    if "required" in body:
        if not isinstance(body["required"], list):
            raise ValueError("required must be a list")
        cfg["required"] = [r for r in ITEM_ORDER if r in body["required"]]
    if "thresholds" in body:
        for k, v in dict(body["thresholds"]).items():
            if k in cfg["thresholds"]:
                v = float(v)
                if not 0.05 <= v <= 0.99:
                    raise ValueError("thresholds must be between 0.05 and 0.99")
                cfg["thresholds"][k] = round(v, 2)
    if "min_person_px" in body:
        v = int(body["min_person_px"])
        if not 20 <= v <= 400:
            raise ValueError("min_person_px must be between 20 and 400")
        cfg["min_person_px"] = v
    if "alerts" in body:
        if not isinstance(body["alerts"], bool):
            raise ValueError("alerts must be true or false")
        cfg["alerts"] = body["alerts"]
    if "zoom" in body:
        if body["zoom"] not in ("off", "people", "tiles"):
            raise ValueError("zoom must be off, people or tiles")
        cfg["zoom"] = body["zoom"]
    with CHECK_LOCK:
        CHECKER.cfg = cfg
    save_config(cfg, CONFIG_PATH)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def send_bytes(self, body: bytes, ctype: str, code=200, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, code=200):
        self.send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

    def send_file(self, path: Path):
        if not path.is_file():
            return self.send_json({"error": "not found"}, 404)
        self.send_bytes(path.read_bytes(), CTYPES.get(path.suffix.lower(), "application/octet-stream"))

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        path = u.path
        if path in ("/", "/index.html", "/app"):
            return self.send_file(WEB / "app.html")
        if path.startswith("/assets/"):
            target = (WEB / path[len("/assets/"):]).resolve()
            if WEB.resolve() not in target.parents or target.suffix.lower() not in CTYPES:
                return self.send_json({"error": "not found"}, 404)
            return self.send_file(target)
        if path == "/api/health":
            return self.send_json({"ok": True, "ready": CHECKER is not None,
                                   "people_model": CHECKER is not None and (CHECKER.person is not None or CHECKER.people_from_ppe),
                                   "model": CHECKER.model_name if CHECKER else None})
        if path == "/api/config":
            return self.send_json(public_config())
        if path == "/api/samples":
            names = sorted(p.name for p in SAMPLES.glob("*.jpg")) if SAMPLES.exists() else []
            return self.send_json({"samples": names})
        m = re.match(r"^/api/sample/([^/]+)$", path)
        if m:
            name = m.group(1).replace("%20", " ")
            if not SAMPLE_RE.match(name):
                return self.send_json({"error": "not found"}, 404)
            return self.send_file(SAMPLES / name)
        m = re.match(r"^/captures/([^/]+)/([^/]+)\.jpg$", path)
        if m:
            day, rid = m.groups()
            if not (DAY_RE.match(day) and ID_RE.match(rid)):
                return self.send_json({"error": "not found"}, 404)
            return self.send_file(captures_dir() / day / f"{rid}.jpg")
        if path in ("/api/log", "/api/log/export"):
            day = q.get("day") or datetime.now().strftime("%Y-%m-%d")
            if not DAY_RE.match(day):
                return self.send_json({"error": "bad day"}, 400)
            rows = read_log(day)
            if path == "/api/log":
                return self.send_json({"day": day, "days": log_days(), "entries": rows})
            fmt = q.get("format", "csv")
            if fmt == "json":
                body, ctype = json.dumps(rows, ensure_ascii=False, indent=1).encode("utf-8"), "application/json; charset=utf-8"
            else:
                body, ctype, fmt = log_csv(rows).encode("utf-8"), "text/csv; charset=utf-8", "csv"
            return self.send_bytes(body, ctype, extra={"Content-Disposition": f'attachment; filename="ppe_{day}.{fmt}"'})
        if path == "/api/events":
            sid = q.get("session", "")
            if not SID_RE.match(sid):
                return self.send_json({"error": "bad session"}, 400)
            sess = get_session(sid)
            try:
                since = max(0, int(q.get("since", 0)))
            except ValueError:
                since = 0
            cam = dict(sess.camera) if sess.camera else None
            if cam:
                cam["last_frame_age"] = round(time.time() - cam.pop("last_frame"), 1)
            return self.send_json({"entries": sess.entries[since:], "next": len(sess.entries), "camera": cam})
        if path == "/api/nx":
            return self.send_json(nx().status(check_login=q.get("check") == "1"))
        if path in ("/api/nx/cameras", "/api/nx/thumb"):
            if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                return self.send_json({"error": "forbidden"}, 403)
            try:
                if path == "/api/nx/cameras":
                    return self.send_json({"cameras": nx().cameras(), **nx().status()})
                cid = ppe_nx.camera_id(q.get("id", ""))
                if not cid:
                    return self.send_json({"error": "bad camera id"}, 400)
                hit = THUMBS.get(cid)
                if not hit or time.time() - hit[0] > 30:
                    hit = THUMBS[cid] = (time.time(), nx().thumbnail(cid))
                return self.send_bytes(hit[1], "image/jpeg")
            except ppe_nx.NxError as e:
                return self.send_json({"error": str(e), "code": e.code}, 502 if e.code == "unreachable" else 400)
        if path == "/stream":
            # An <img> on another website could otherwise make this PC open cameras or files.
            if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                return self.send_json({"error": "forbidden"}, 403)
            return self.stream(q)
        return self.send_json({"error": "not found"}, 404)

    def stream(self, q: dict):
        """MJPEG of a network camera or a video file on this PC, detections marked. A live camera is
        read by a Grabber (newest frame only) and reconnected after a drop (ppe_live.RECONNECT_DELAYS)
        while the viewer sees "signal lost"; a file is played in real time (FilePlayer). Like Scene
        Intelligence, a Ticker checks the newest frame CHECK_FPS times a second and the viewer gets the
        newest picture PREVIEW_FPS times a second with the latest boxes on it. resume=1 re-attaches a
        viewer to the same session. nx=<camera id> = a camera on the NX server: the address and the
        login come from the server side (ppe_nx), never from the page."""
        sid = q.get("session", "")
        if not SID_RE.match(sid):
            return self.send_json({"error": "bad session"}, 400)
        nx_id = ppe_nx.camera_id(q.get("nx", ""))
        if nx_id:
            if not nx().user:
                return self.send_json({"error": "Log in to NX Witness in Settings first."}, 400)
            src = nx().stream_url(nx_id)
            label = re.sub(r"[\r\n\"<>\\]", "", q.get("name", ""))[:80] or nx_id[:8]
            name = f"NX · {label}"
        else:
            src = ppe_live.with_nx_login(q.get("src", "").strip())
            if not src or not ppe_live.stream_source_ok(src):
                return self.send_json({"error": "Enter a camera address (rtsp://...) or the path of a video file."}, 400)
            name = safe_source_name(src)
        resume = q.get("resume") == "1"
        cap = ppe_live.open_capture(src)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return self.send_json({"error": f"Can't open {name}"}, 400)
        sess = get_session(sid, fresh=not resume)
        sess.gen += 1
        gen = sess.gen
        live = "://" in src
        sess.source = "camera" if live else "video"
        sess.source_name = name
        now = time.time()
        cam = sess.camera if resume and sess.camera else {"drops": 0, "outages": []}
        cam.update(state="live", since=now, attempt=0, last_frame=now, live=live)
        sess.camera = cam
        t0 = time.monotonic()
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(img):
            buf = encode_jpg(shrink(img, 1280), 80)
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                             + str(len(buf)).encode() + b"\r\n\r\n" + buf + b"\r\n")
            self.wfile.flush()

        def check(frame, at):
            """The Ticker's check: `at` = monotonic time (camera) or position in the video (file)."""
            return check_frame(frame, sess, at - t0 if live else at)[0]

        running = lambda: not sess.stop and sess.gen == gen  # noqa: E731

        def reconnect(last):
            """The camera dropped: show it, retry until it's back. New Grabber, or None if the viewer left."""
            lost_at = time.time()
            cam.update(state="reconnecting", since=lost_at, attempt=0, drops=cam["drops"] + 1)
            print(f"[!] Camera signal lost at {time.strftime('%H:%M:%S')} ({sess.source_name}); reconnecting", flush=True)
            delays = ppe_live.RECONNECT_DELAYS
            while running():
                cam["attempt"] += 1
                wait_until = time.monotonic() + delays[min(cam["attempt"] - 1, len(delays) - 1)]
                while running() and time.monotonic() < wait_until:
                    send(lost_frame(last, cam["attempt"], lost_at))     # also notices a viewer that left
                    time.sleep(min(1.0, max(0.05, wait_until - time.monotonic())))
                if not running():
                    return None
                c = ppe_live.open_capture(src)
                if c.isOpened():
                    back = time.time()
                    cam["outages"] = (cam["outages"] + [{"lost": round(lost_at, 1), "back": round(back, 1)}])[-20:]
                    cam.update(state="live", since=back, attempt=0, last_frame=back)
                    print(f"[*] Camera back at {time.strftime('%H:%M:%S')} after {back - lost_at:.0f} s", flush=True)
                    return Grabber(c).start()
                c.release()
            return None

        last, grab, ticker = None, None, None
        preview = 1.0 / ppe_live.PREVIEW_FPS
        try:
            grab, cap = (Grabber if live else ppe_live.FilePlayer)(cap).start(), None   # owns the capture now
            ticker = ppe_live.Ticker(grab, check).start()
            while running():
                if not live and grab.ended:
                    break
                got = grab.take(1.0)
                if live and grab.failed:
                    ticker.result = None               # no old boxes on the reconnected picture
                    grab = reconnect(last)
                    if grab is None:
                        break
                    ticker.source = grab
                    continue
                if got is None:
                    continue
                frame, last = got[0], got[0]
                cam["last_frame"] = time.time()
                a = time.monotonic()
                res = ticker.result
                send(draw(frame, res) if res else frame)
                time.sleep(max(0.0, preview - (time.monotonic() - a)))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass      # the viewer left
        finally:
            if cap is not None:
                cap.release()
            if ticker is not None:
                ticker.stop()                  # finish the check in progress before the flush below
            if grab is not None:
                grab.halt.set()
            if sess.gen == gen:
                end_session(sess)          # everyone still in view counts as seen
                cam["state"] = "ended"

    def do_POST(self):
        u = urlparse(self.path)
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host', '')}":
            return self.send_json({"error": "forbidden"}, 403)
        n = int(self.headers.get("Content-Length") or 0)
        if u.path == "/api/config":
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                return self.send_json({"error": "JSON only"}, 415)
            if not 0 < n <= 64 * 1024:
                return self.send_json({"error": "bad body"}, 400)
            try:
                apply_config(json.loads(self.rfile.read(n)))
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                return self.send_json({"error": str(e)}, 400)
            return self.send_json(public_config())
        if u.path in ("/api/nx", "/api/nx/forget"):
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                return self.send_json({"error": "JSON only"}, 415)
            if not 0 < n <= 16 * 1024:
                return self.send_json({"error": "bad body"}, 400)
            try:
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict):
                    raise ValueError("bad body")
                THUMBS.clear()
                if u.path == "/api/nx/forget":
                    return self.send_json(nx().forget())
                pw = body.get("password")
                st = nx().save(str(body.get("url") or ""), str(body.get("user") or ""), str(pw) if pw else None)
                return self.send_json({**st, "logged_in": True})
            except ppe_nx.NxError as e:
                return self.send_json({"error": str(e), "code": e.code}, 400)
            except (ValueError, json.JSONDecodeError) as e:
                return self.send_json({"error": str(e)}, 400)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        if u.path == "/api/reset":
            sid = q.get("session", "")
            if not SID_RE.match(sid):
                return self.send_json({"error": "bad session"}, 400)
            get_session(sid, fresh=True)
            return self.send_json({"ok": True})
        if u.path == "/api/end":
            sid = q.get("session", "")
            if not SID_RE.match(sid):
                return self.send_json({"error": "bad session"}, 400)
            return self.send_json({"entries": end_session(get_session(sid))})
        if u.path == "/api/frame":
            sid = q.get("session", "")
            if not SID_RE.match(sid):
                return self.send_json({"error": "bad session"}, 400)
            if not 0 < n <= MAX_FRAME:
                return self.send_json({"error": "empty or too large frame"}, 400)
            img = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return self.send_json({"error": "could not decode the frame"}, 400)
            sess = get_session(sid)
            src = q.get("source", "video")
            if src in ("video", "webcam"):
                sess.source = src
                name = re.sub(r"[\r\n\"<>\\/]", "", q.get("name", ""))[:100]
                sess.source_name = name or SOURCES[src]
            try:
                t = float(q.get("t", time.monotonic()))
            except ValueError:
                t = time.monotonic()
            res, entries = check_frame(shrink(img, MAX_SIDE), sess, t)
            return self.send_json(frame_json(res, entries))
        if u.path != "/api/check":
            return self.send_json({"error": "not found"}, 404)
        if n <= 0:
            return self.send_json({"error": "No picture received."}, 400)
        if n > MAX_UPLOAD:
            return self.send_json({"error": "That picture is too large (max 25 MB)."}, 413)
        data = self.rfile.read(n)
        name = re.sub(r"[\r\n\"<>]", "", q.get("name", "photo"))[:120] or "photo"
        try:
            return self.send_json(check_picture(data, name))
        except ValueError as e:
            return self.send_json({"error": str(e)}, 400)


class Server(ThreadingHTTPServer):
    """Claims the port exclusively (Windows SO_REUSEADDR would let a second copy share it)."""
    allow_reuse_address = False
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A viewer closing the page mid-stream is normal: no traceback for that.
        if isinstance(sys.exc_info()[1], (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main(argv=None):
    global CHECKER, DATA, CONFIG_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to serve the local network")
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--open", action="store_true", help="open the page in the browser once ready")
    ap.add_argument("--data", help="folder for records/ and captures/ (default: next to this file)")
    ap.add_argument("--config", help=f"settings file (default {CONFIG_FILE.name})")
    a = ap.parse_args(argv)
    if a.data:
        DATA = Path(a.data)
    if a.config:
        CONFIG_PATH = Path(a.config)
    url = f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}"
    try:
        srv = Server((a.host, a.port), Handler)
    except OSError:
        sys.exit(f"Port {a.port} is already in use: PPE Detection may already be running at {url}")
    print("Loading the models...", flush=True)
    t = time.time()
    CHECKER = PPEChecker(load_config(CONFIG_PATH))
    print(f"PPE Detection: {url}  (model {CHECKER.model_name}, ready in {time.time() - t:.1f} s, Ctrl+C to stop)", flush=True)
    st = nx().status()
    if st.get("found"):
        print(f"NX Witness {st.get('system') or ''} found at {st['url']}"
              + (f", login {st['user']} ({st['source']})" if st["user"] else ": log in once in Settings, NX Witness"), flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
