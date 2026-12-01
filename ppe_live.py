"""Live sources for the PPE web app: same design as LPR-Demo's lpr_web.py.

- Video file / webcam: the browser plays it and sends frames to POST /api/frame (one
  session per playback); the server checks each frame and tracks workers.
- Network camera (RTSP/HTTP) or a video file on this PC: GET /stream reads it on the
  server and sends back an annotated MJPEG. A live camera is read by a Grabber (newest
  frame only, so a slow check never falls behind real time) and reconnected
  automatically after a drop (RECONNECT_DELAYS) while the viewer sees "signal lost".

Every session has a PersonTracker: an alert is raised when the same worker is missing an
item in ALERT_VOTES of their last ALERT_WINDOW checks, then not again for ALERT_REPEAT_SEC.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from ppe_detect import PersonTracker

CAPTURE_TIMEOUT_MS = 5000
# s before each reconnect attempt after a drop: every 5 s for the first minute, then 10, then 15 (LPR, long test 2026-11-24)
RECONNECT_DELAYS = (1, 2, 2) + (5,) * 11 + (10, 15)
ALERT_WINDOW, ALERT_VOTES, ALERT_REPEAT_SEC = 6, 3, 60.0
SOURCES = {"video": "Video file", "webcam": "Webcam", "camera": "Network camera"}
VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".webm", ".mpg", ".mpeg", ".wmv"}
STREAM_SCHEMES = {"rtsp", "rtsps", "rtmp", "http", "https", "udp", "srt"}


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.tracker = PersonTracker(window=ALERT_WINDOW, min_votes=ALERT_VOTES, ttl=ALERT_REPEAT_SEC)
        self.entries: list[dict] = []     # alert log entries of this session (for /api/events)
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

    def take(self, timeout: float):
        """(frame, monotonic time, sequence no.) of the newest frame once one arrived since the last
        take; None after `timeout` s without one."""
        if not self.new.wait(timeout):
            return None
        self.new.clear()
        with self.lock:
            return (self.frame, self.at, self.seq) if self.frame is not None else None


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
