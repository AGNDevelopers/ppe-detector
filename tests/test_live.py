"""Live sources (ppe_live.py + ppe_web.py): browser frames, /stream of a video file, and a
network camera that drops and comes back (scripted fake capture, like LPR-Demo's test_camera)."""
import json
import shutil
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import ppe_live
import ppe_web
from ppe_detect import NX_PPE_MODEL, PERSON_MODEL, PPEChecker, load_config

BULIDERS = ppe_web.SAMPLES / "Buliders.jpg"   # NX model: one worker without a hard hat


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Names(unittest.TestCase):
    def test_camera_password_never_shown(self):
        self.assertEqual(ppe_live.safe_source_name("rtsp://admin:secret@10.0.0.5:554/stream1?token=abc"),
                         "Camera 10.0.0.5:554/stream1")
        self.assertEqual(ppe_live.safe_source_name(r"C:\clips\site day 1.mp4"), "site day 1.mp4")

    def test_only_cameras_and_video_files_may_be_opened(self):
        self.assertTrue(ppe_live.stream_source_ok("rtsp://10.0.0.5/stream"))
        self.assertFalse(ppe_live.stream_source_ok("rtsp:///nohost"))
        self.assertFalse(ppe_live.stream_source_ok(str(Path(__file__))))          # not a video
        self.assertFalse(ppe_live.stream_source_ok("C:/does/not/exist.mp4"))
        self.assertFalse(ppe_live.stream_source_ok("file:///C:/Windows/win.ini"))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        ppe_web.DATA = cls.tmp
        ppe_web.CONFIG_PATH = cls.tmp / "cfg.json"
        port = free_port()
        cls.srv = ppe_web.Server(("127.0.0.1", port), ppe_web.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def req(self, path, data=None, headers=None):
        r = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def events(self, sid):
        return json.loads(self.req(f"/api/events?session={sid}")[1])


@unittest.skipUnless(NX_PPE_MODEL.exists() and PERSON_MODEL.exists() and BULIDERS.exists(), "needs models/ and samples/")
class WithModels(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # pinned to the NX model: its known result on Buliders is one worker without a hard hat
        ppe_web.CHECKER = PPEChecker(load_config(ppe_web.CONFIG_PATH, model=NX_PPE_MODEL))
        cls.jpg = BULIDERS.read_bytes()

    def frame(self, sid, t, name="site.mp4"):
        code, body = self.req(f"/api/frame?session={sid}&t={t}&source=video&name={name}", self.jpg,
                              {"Content-Type": "image/jpeg"})
        self.assertEqual(code, 200, body[:200])
        return json.loads(body)

    def test_browser_frames_alert_once_after_votes(self):
        sid = "t1"
        self.req(f"/api/reset?session={sid}", b"")
        got = [self.frame(sid, i * 0.5) for i in range(5)]
        self.assertEqual(len(got[0]["workers"]), 2)
        self.assertIn("missing", [w["status"] for w in got[0]["workers"]])
        alerts = [e for g in got for e in g["entries"]]
        self.assertEqual([len(g["entries"]) for g in got], [0, 0, 1, 0, 0])   # 3rd check = 3 votes; then quiet
        e = alerts[0]
        self.assertEqual((e["source"], e["kind"], e["file"], e["gaps"]), ("video", "alert", "site.mp4", {"Hard_Hat": 1}))
        self.assertEqual(self.req(e["picture"])[0], 200)
        log = json.loads(self.req(f"/api/log?day={e['day']}")[1])["entries"]
        self.assertIn(e["id"], [r["id"] for r in log])
        csv_text = self.req(f"/api/log/export?day={e['day']}&format=csv")[1].decode("utf-8-sig")
        self.assertIn("Video file", csv_text)
        # a fresh session (e.g. the next playback) alerts again
        self.req(f"/api/reset?session={sid}", b"")
        again = [self.frame(sid, i * 0.5) for i in range(3)]
        self.assertEqual(len(again[2]["entries"]), 1)

    def test_end_logs_everyone_in_view(self):
        sid = "t2"
        self.req(f"/api/reset?session={sid}", b"")
        got = [self.frame(sid, i * 0.5) for i in range(3)]
        self.assertEqual(got[0]["found"]["Person"], 2)
        code, body = self.req(f"/api/end?session={sid}", b"")
        self.assertEqual(code, 200)
        seen = json.loads(body)["entries"]
        self.assertEqual([e["kind"] for e in seen], ["sighting", "sighting"])
        for e in seen:
            self.assertEqual((e["source"], e["file"], e["checks"], e["found"]["Person"]), ("video", "site.mp4", 3, 1))
            self.assertEqual(self.req(e["picture"])[0], 200)
        self.assertIn(["Hard_Hat"], [e["alerted"] for e in seen])      # the worker without a hard hat
        self.assertEqual(json.loads(self.req(f"/api/end?session={sid}", b"")[1])["entries"], [])   # only once
        csv_text = self.req(f"/api/log/export?day={seen[0]['day']}&format=csv")[1].decode("utf-8-sig")
        self.assertIn("Person detected", csv_text)

    def test_bad_requests(self):
        self.assertEqual(self.req("/api/frame?session=bad%20id%21", self.jpg)[0], 400)
        self.assertEqual(self.req("/api/frame?session=ok", b"not a picture")[0], 400)
        self.assertEqual(self.req("/api/frame?session=ok", self.jpg, {"Origin": "http://evil.example"})[0], 403)

    def test_stream_a_video_file(self):
        clip = self.tmp / "clip.mp4"
        img = cv2.imread(str(BULIDERS))
        vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (img.shape[1], img.shape[0]))
        for _ in range(30):              # 3 s at 10 fps: played in real time, checked ~3 times a second
            vw.write(img)
        vw.release()
        t0 = time.monotonic()
        code, body = self.req(f"/stream?src={clip}&session=v1")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(time.monotonic() - t0, 2.5)                       # real time, not as fast as possible
        self.assertGreaterEqual(body.count(b"--frame"), 15)                      # smooth picture (~10 a second)
        self.assertEqual(body[body.index(b"\r\n\r\n") + 4:][:2], b"\xff\xd8")      # JPEG frames
        ev = self.events("v1")
        self.assertEqual(ev["camera"]["state"], "ended")
        self.assertFalse(ev["camera"]["live"])
        # 1 missing-gear alert + the 2 people, logged when the video ended (with what was seen on them)
        self.assertEqual(sorted(e["kind"] for e in ev["entries"]), ["alert", "sighting", "sighting"])
        self.assertEqual({e["file"] for e in ev["entries"]}, {"clip.mp4"})
        self.assertEqual(sorted(e["person"] for e in ev["entries"] if e["kind"] == "sighting"), [1, 2])
        for e in ev["entries"]:
            if e["kind"] == "sighting":
                self.assertLessEqual(e["checks"], 13)                            # ~3 checks a second, not 30
        self.assertEqual(self.events("v1")["next"], 3)

    def test_stream_refuses_cross_site_and_other_files(self):
        self.assertEqual(self.req(f"/stream?src=rtsp://10.0.0.5/s&session=x", headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.req(f"/stream?src={Path(__file__)}&session=x")[0], 400)


FRAME = np.full((120, 160, 3), 90, np.uint8)


class _Source:
    """Like a Grabber: a new frame every 20 ms."""

    def latest(self):
        return (np.zeros((2, 2, 3), np.uint8), time.monotonic(), 0)


class Pacing(unittest.TestCase):
    """Detection on Scene Intelligence's steady tick (ppe_live.Ticker)."""

    def run_for(self, check, seconds=1.5):
        tk = ppe_live.Ticker(_Source(), check, fps=3).start()
        time.sleep(seconds)
        tk.stop()
        return tk

    def test_three_checks_a_second(self):
        tk = self.run_for(lambda f, at: "boxes")
        self.assertTrue(4 <= tk.checks <= 6, tk.checks)     # 1.5 s at 3 a second (not 75 frames)
        self.assertEqual(tk.result, "boxes")

    def test_slow_check_runs_back_to_back_and_errors_dont_stop_it(self):
        tk = self.run_for(lambda f, at: time.sleep(0.5), 1.6)
        self.assertTrue(2 <= tk.checks <= 4, tk.checks)
        n = [0]

        def flaky(f, at):
            n[0] += 1
            if n[0] == 1:
                raise RuntimeError("bad frame")
            return "ok"
        with mock.patch("builtins.print"):
            tk = self.run_for(flaky)
        self.assertEqual(tk.errors, 1)
        self.assertGreaterEqual(tk.checks, 3)


class FakeCam:
    """Successive open_capture() calls give: N = N frames then a drop; 0 = fails to open; -1 = forever."""

    def __init__(self, plan):
        self.plan, self.opens = list(plan), 0

    def __call__(self, src):
        self.opens += 1
        return _Cap(self.plan.pop(0) if self.plan else -1)


class _Cap:
    def __init__(self, frames):
        self.left, self.opened = frames, frames != 0

    def isOpened(self):  # noqa: N802 - OpenCV's name
        return self.opened

    def get(self, prop):
        return 25.0

    def read(self):
        if self.left == 0:
            return False, None
        if self.left > 0:
            self.left -= 1
        time.sleep(0.02)
        return True, FRAME.copy()

    def release(self):
        pass


def fake_check_frame(img, sess, t):
    return {"people": [], "items": []}, []


class Camera(Base):
    """A live camera that drops: 'signal lost' frames, reconnect, state on /api/events (no models)."""

    def test_drop_and_reconnect(self):
        fake = FakeCam([10, 0, -1])     # 10 frames, drop; 1st retry fails; 2nd works
        with mock.patch.object(ppe_live, "open_capture", fake), \
                mock.patch.object(ppe_live, "RECONNECT_DELAYS", (0.3, 0.3)), \
                mock.patch.object(ppe_web, "check_frame", fake_check_frame), \
                mock.patch("builtins.print"):
            resp = urllib.request.urlopen(self.base + "/stream?src=rtsp://cam.local/live&session=c1", timeout=10)
            seen, deadline = set(), time.time() + 8
            reader = threading.Thread(target=lambda: [resp.read(4096) for _ in range(400)], daemon=True)
            reader.start()
            last = None
            while time.time() < deadline:
                last = self.events("c1")["camera"]
                if last:
                    seen.add(last["state"])
                if "reconnecting" in seen and last and last["state"] == "live" and last["drops"] == 1:
                    break
                time.sleep(0.05)
            resp.close()
        self.assertIn("reconnecting", seen)
        self.assertEqual(last["state"], "live")
        self.assertEqual(last["drops"], 1)
        self.assertEqual(len(last["outages"]), 1)
        self.assertTrue(last["live"])
        self.assertGreaterEqual(fake.opens, 3)


if __name__ == "__main__":
    unittest.main()
