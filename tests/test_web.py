import json
import shutil
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import ppe_web
from ppe_detect import NX_PPE_MODEL, PERSON_MODEL, PPEChecker, load_config

SAMPLE = ppe_web.SAMPLES / "Buliders.jpg"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@unittest.skipUnless(NX_PPE_MODEL.exists() and PERSON_MODEL.exists(), "needs models/")
class Web(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        ppe_web.DATA = cls.tmp
        ppe_web.CONFIG_PATH = cls.tmp / "cfg.json"
        # pinned to the NX model: the assertions below are its known results
        ppe_web.CHECKER = PPEChecker(load_config(ppe_web.CONFIG_PATH, model=NX_PPE_MODEL))
        port = free_port()
        cls.srv = ppe_web.Server(("127.0.0.1", port), ppe_web.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def req(self, path, data=None, headers=None, method=None):
        r = urllib.request.Request(self.base + path, data=data, headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers

    def test_pages_and_assets(self):
        code, body, _ = self.req("/")
        self.assertEqual(code, 200)
        self.assertIn(b"PPE Detection", body)
        self.assertEqual(self.req("/assets/platform.css")[0], 200)
        self.assertEqual(self.req("/assets/../ppe_web.py")[0], 404)
        self.assertEqual(self.req("/captures/2026-01-01/../../x.jpg")[0], 404)

    def test_config_validation_and_save(self):
        j = json.loads(self.req("/api/config")[1])
        self.assertEqual(j["required"], ["Hard_Hat", "Reflective_Vest"])
        h = {"Content-Type": "application/json"}
        self.assertEqual(self.req("/api/config", b'{"thresholds": {"Gloves": 5}}', h)[0], 400)
        self.assertEqual(self.req("/api/config", b'{"required": []}', {"Content-Type": "text/plain"})[0], 415)
        code, body, _ = self.req("/api/config", json.dumps({"required": ["Boots", "Hard_Hat", "Bogus"],
                                                             "thresholds": {"Gloves": 0.7}}).encode(), h)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["required"], ["Hard_Hat", "Boots"])
        saved = json.loads(ppe_web.CONFIG_PATH.read_text())
        self.assertEqual(saved["thresholds"]["Gloves"], 0.7)
        # put the defaults back for the other tests
        self.req("/api/config", json.dumps({"required": ["Hard_Hat", "Reflective_Vest"],
                                            "thresholds": {"Gloves": 0.5}}).encode(), h)

    def test_cross_origin_post_refused(self):
        code, _, _ = self.req("/api/check", b"x", {"Origin": "http://evil.example"})
        self.assertEqual(code, 403)

    def test_not_a_picture(self):
        code, body, _ = self.req("/api/check?name=a.txt", b"hello")
        self.assertEqual(code, 400)
        self.assertIn("picture", json.loads(body)["error"])

    @unittest.skipUnless(SAMPLE.exists(), "needs samples/commons/")
    def test_check_logs_and_exports(self):
        code, body, _ = self.req("/api/check?name=Buliders.jpg", SAMPLE.read_bytes())
        self.assertEqual(code, 200, body[:200])
        j = json.loads(body)
        self.assertEqual(j["people"], 2)
        self.assertEqual(j["result"], "violation")
        self.assertEqual(j["gaps"], {"Hard_Hat": 1})
        self.assertEqual(j["found"]["Person"], 2)
        self.assertGreaterEqual(j["found"].get("Hard_Hat", 0), 1)
        self.assertTrue(j["annotated"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(self.req(j["picture"])[0], 200)
        log = json.loads(self.req(f"/api/log?day={j['day']}")[1])
        self.assertIn(j["id"], [e["id"] for e in log["entries"]])
        code, csv_body, hdr = self.req(f"/api/log/export?day={j['day']}&format=csv")
        self.assertIn("attachment", hdr["Content-Disposition"])
        self.assertIn("Hard hat x1", csv_body.decode("utf-8-sig"))

    @unittest.skipUnless(SAMPLE.exists(), "needs samples/commons/")
    def test_alerts_off_is_detection_only(self):
        h = {"Content-Type": "application/json"}
        self.assertEqual(self.req("/api/config", b'{"alerts": "no"}', h)[0], 400)
        code, body, _ = self.req("/api/config", b'{"alerts": false}', h)
        self.assertEqual((code, json.loads(body)["alerts"]), (200, False))
        try:
            j = json.loads(self.req("/api/check?name=Buliders.jpg", SAMPLE.read_bytes())[1])
            self.assertEqual((j["result"], j["missing"], j["gaps"]), ("detected", 0, {}))
            self.assertEqual(j["found"]["Person"], 2)
        finally:
            self.req("/api/config", b'{"alerts": true}', h)


if __name__ == "__main__":
    unittest.main()
