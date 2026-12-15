"""Live sources for the PPE web app: same design as LPR-Demo's lpr_web.py.

- Video file / webcam: the browser plays it and sends frames to POST /api/frame (one
  session per playback); the server checks each frame and tracks workers.
- Network camera (RTSP/HTTP) or a video file on this PC: GET /stream reads it on the
  server and sends back an annotated MJPEG. A live camera is read by a Grabber (newest
  frame only, so a slow check never falls behind real time) and reconnected
  automatically after a drop (RECONNECT_DELAYS) while the viewer sees "signal lost";
  a video file is played in real time by a FilePlayer.
- Pacing like Scene Intelligence (2026-12-03): a Ticker checks the newest frame CHECK_FPS
  times a second; the viewer gets the newest picture PREVIEW_FPS times a second with the
  latest boxes drawn on it, so the picture stays smooth while the boxes step at 3 a second.
  The browser's video / webcam path paces its /api/frame calls the same way.

Every session has a PersonTracker: an alert is raised when the same worker is missing an
item in ALERT_VOTES of their last ALERT_WINDOW checks, then not again for ALERT_REPEAT_SEC.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlparse

import cv2
import numpy as np

from ppe_detect import PersonTracker

CAPTURE_TIMEOUT_MS = 5000
# s before each reconnect attempt after a drop: every 5 s for the first minute, then 10, then 15 (LPR, long test 2026-11-24)
RECONNECT_DELAYS = (1, 2, 2) + (5,) * 11 + (10, 15)
ALERT_WINDOW, ALERT_VOTES, ALERT_REPEAT_SEC = 6, 3, 60.0
# Scene Intelligence's pacing (state.ENGINE_TICK_SEC = 1/3, ENGINE_MIN_SLEEP_SEC, video.PREVIEW_FRAME_SEC):
# detection 3 times a second (a check slower than that runs back to back with a short pause, so the
# server and the camera reader still get CPU), the picture 10 times a second.
CHECK_FPS = min(15.0, max(0.5, float(os.environ.get("PPE_CHECK_FPS", "3"))))
PREVIEW_FPS = min(30, max(1, int(os.environ.get("PPE_PREVIEW_FPS", "10"))))
MIN_SLEEP_SEC = 0.02
SOURCES = {"video": "Video file", "webcam": "Webcam", "camera": "Network camera"}
VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".webm", ".mpg", ".mpeg", ".wmv"}
STREAM_SCHEMES = {"rtsp", "rtsps", "rtmp", "http", "https", "udp", "srt"}


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.tracker = PersonTracker(window=ALERT_WINDOW, min_votes=ALERT_VOTES, ttl=ALERT_REPEAT_SEC)
        self.entries: list[dict] = []     # log entries of this session: alerts + people seen (for /api/events)
        self.snaps: dict[int, tuple[int, bytes]] = {}   # track -> (items seen, close-up JPEG): picture for its sighting
        self.stop = False                 # set when a fresh session replaces this one
        self.gen = 0                      # bumped by each /stream; an older loop sees it and stops
        self.camera: dict | None = None   # network camera signal state, shown by the page
        self.source, self.source_name = "video", SOURCES["video"]


SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = threading.Lock()


def get_session(sid: str, fresh: bool = False) -> Session:
    with SESSIONS_LOCK:
        if fresh and sid in SESSIONS:
            SESSIONS[sid].stop = True
        if fresh or sid not in SESSIONS:
            SESSIONS[sid] = Session()
            if len(SESSIONS) > 50:            # forget the oldest sessions (each page start makes one)
                for k in list(SESSIONS)[:-50]:
                    SESSIONS[k].stop = True
                    del SESSIONS[k]
        return SESSIONS[sid]


def stream_source_ok(src: str) -> bool:
    """Only camera URLs and video files may be opened (not arbitrary local files)."""
    u = urlparse(src)
    if u.scheme.lower() in STREAM_SCHEMES and u.netloc:
        return True
    p = Path(src)
    return p.suffix.lower() in VIDEO_EXT and p.is_file()


NX_PORT = int(os.environ.get("NX_PORT", "7001"))


def with_nx_login(src: str) -> str:
    """An NX Witness address without a login (rtsp://<nx server>:7001/<camera id>) gets the NX_USER /
    NX_PASS environment variables, so the password never has to be typed into the page or appear in
    the browser's address history. A camera's own address (any other port) is left alone, so a wrong
    login can't lock the camera out; a URL that already has a login is left alone too.
    (Pallet Box Counter's pallet_live.with_nx_login.)"""
    user, pw = os.environ.get("NX_USER", ""), os.environ.get("NX_PASS", "")
    u = urlparse(src)
    if not user or u.scheme.lower() not in ("rtsp", "rtsps") or u.username or u.port != NX_PORT:
        return src
    return u._replace(netloc=f"{quote(user, safe='')}:{quote(pw, safe='')}@{u.netloc}").geturl()


def safe_source_name(src: str) -> str:
    """What the log shows for a source: never the camera's username/password or URL query."""
    u = urlparse(src)
    if u.scheme and u.netloc:
        host = u.hostname or "camera"
        port = f":{u.port}" if u.port else ""
        return f"Camera {host}{port}{u.path or ''}"[:120]
    return Path(src).name[:120] or "Video file"


def open_capture(src: str):
    """A capture with open/read timeouts, so a stalled camera can't freeze the loop (tests replace this)."""
    try:
        return cv2.VideoCapture(src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, CAPTURE_TIMEOUT_MS,
                                                      cv2.CAP_PROP_READ_TIMEOUT_MSEC, CAPTURE_TIMEOUT_MS])
    except (cv2.error, TypeError):
        return cv2.VideoCapture(src)


class Grabber(threading.Thread):
    """Reads a live camera as fast as it delivers and keeps only the newest frame. Owns and
    releases the capture."""

    def __init__(self, cap):
        super().__init__(daemon=True, name="camera-grabber")
        self.cap, self.lock = cap, threading.Lock()
        self.frame, self.at, self.seq = None, 0.0, 0
        self.new, self.halt = threading.Event(), threading.Event()
        self.failed = False

    def start(self):
        super().start()
        return self

    def run(self):
        try:
            while not self.halt.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    self.failed = True
                    break
                with self.lock:
                    self.frame, self.at, self.seq = frame, time.monotonic(), self.seq + 1
                self.new.set()
        finally:
            self.cap.release()
            self.new.set()

    def latest(self):
        """(frame, time, sequence no.) of the newest frame without marking it taken (the Ticker's look)."""
        with self.lock:
            return (self.frame, self.at, self.seq) if self.frame is not None else None

    def take(self, timeout: float):
        """(frame, monotonic time, sequence no.) of the newest frame once one arrived since the last
        take; None after `timeout` s without one."""
        if not self.new.wait(timeout):
            return None
        self.new.clear()
        with self.lock:
            return (self.frame, self.at, self.seq) if self.frame is not None else None


class FilePlayer(Grabber):
    """A video file on this PC played in real time (its own frame rate) and read like a camera:
    newest frame only. `at` = position in the video (s); `ended` once the file is over."""

    def __init__(self, cap):
        super().__init__(cap)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        self.fps = fps if 1 <= fps <= 120 else 25
        self.ended = False

    def run(self):
        try:
            t0, n = time.monotonic(), 0
            while not self.halt.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    self.ended = True
                    break
                n += 1
                with self.lock:
                    self.frame, self.at, self.seq = frame, n / self.fps, n
                self.new.set()
                wait = t0 + n / self.fps - time.monotonic()
                if wait > 0:
                    self.halt.wait(wait)
        finally:
            self.cap.release()
            self.new.set()


class Ticker(threading.Thread):
    """Detection on a steady tick, like Scene Intelligence's engine loop: CHECK_FPS times a second
    the newest frame of `source` (a Grabber / FilePlayer; swap it after a reconnect) is checked with
    check(frame, at), whose return value the viewer draws (`result`). A check slower than the tick
    is followed by a short pause instead. A failed check is logged and the tick goes on."""

    def __init__(self, source, check, fps: float = CHECK_FPS):
        super().__init__(daemon=True, name="ppe-ticker")
        self.source, self.check, self.period = source, check, 1.0 / fps
        self.result = None
        self.checks = self.errors = 0
        self.halt = threading.Event()

    def start(self):
        super().start()
        return self

    def stop(self, timeout: float = 10.0) -> None:
        """Stop after the check in progress (so nothing is logged after the caller's flush)."""
        self.halt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self):
        last = None
        while not self.halt.is_set():
            got = self.source.latest()
            if got is None or got[0] is last:          # nothing new since the last check
                self.halt.wait(MIN_SLEEP_SEC)
                continue
            last = got[0]
            t0 = time.monotonic()
            try:
                self.result = self.check(got[0], got[1])
                self.checks += 1
            except Exception as e:  # noqa: BLE001 - one bad check must not stop the camera
                self.errors += 1
                print(f"[!] Check failed, skipped this tick: {e}", flush=True)
            self.halt.wait(max(MIN_SLEEP_SEC, self.period - (time.monotonic() - t0)))


def lost_frame(last, attempt: int, lost_at: float) -> np.ndarray:
    """What the viewer sees while the camera is down: the last picture dimmed, with plain words."""
    img = (last * 0.25).astype(np.uint8) if last is not None else np.full((540, 960, 3), 24, np.uint8)
    h, w = img.shape[:2]
    scale = max(0.6, w / 1100)
    lines = [("CAMERA SIGNAL LOST", 1.4 * scale, (80, 90, 255), 3),
             (f"Reconnecting automatically (attempt {attempt})", 0.8 * scale, (235, 235, 235), 2),
             (f"Lost at {time.strftime('%H:%M:%S', time.localtime(lost_at))}", 0.7 * scale, (190, 190, 190), 2)]
    y = h // 2 - int(40 * scale)
    for text, size, color, thick in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
        cv2.putText(img, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)
        y += th + int(26 * scale)
    return img


def close_up(img: np.ndarray, box, side: int = 640) -> np.ndarray:
    """The worker with some surroundings, for the log picture."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * 0.6 + 20, (y2 - y1) * 0.25 + 20
    crop = img[int(max(0, y1 - ph)):int(min(h, y2 + ph)), int(max(0, x1 - pw)):int(min(w, x2 + pw))]
    if crop.size == 0:
        crop = img
    s = side / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
