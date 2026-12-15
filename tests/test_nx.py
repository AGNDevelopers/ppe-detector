"""NX Witness connection (ppe_nx.py, copied from the Pallet Box Counter): find the server, log in
with a local user, list cameras and stills, stream a camera by its id. A fake NX server answers
like NX Witness 6.1; no models needed."""
import json
import os
import shutil
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import ppe_live
import ppe_nx
import ppe_web

CAM_ON, CAM_OFF = "b713a654-3347-4beb-a773-f0187b8c3d05", "8fc1398f-15eb-c015-5692-71537a839084"


class FakeNx(BaseHTTPRequestHandler):
    """Answers like NX Witness 6.1: server info without a login, a session token for a local
    user, 403 for an Nx Cloud (email) login, cameras and stills only with the token."""

    def log_message(self, *a):
        pass

    def reply(self, code, obj=None, raw=None, ctype="application/json"):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        j = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "@" in j["username"]:
            return self.reply(403, {"errorString": "This authorization method is forbidden."})
        if (j["username"], j["password"]) != ("ppe", "s3cret:pw"):
            return self.reply(422, {"errorString": "Wrong password"})
        self.reply(200, {"token": "tok1"})

    def do_GET(self):
        if self.path == "/rest/v2/servers/this/info":
            return self.reply(200, {"systemName": "FUJITSU", "name": "Server PC", "version": "6.1.2"})
        if self.headers.get("Authorization") != "Bearer tok1":
            return self.reply(401, {"errorString": "Unauthorized"})
        if self.path.startswith("/rest/v2/devices?"):
            return self.reply(200, [
                {"id": "{%s}" % CAM_OFF, "name": ".14 gate", "status": "Offline", "deviceType": "Camera", "url": "http://192.168.1.14/onvif"},
                {"id": "{%s}" % CAM_ON, "name": ".53 site", "status": "Online", "deviceType": "Camera", "vendor": "Dahua",
                 "url": "http://192.168.1.53/onvif/device_service"},
                {"id": "{aaaaaaaa-0000-0000-0000-000000000000}", "name": "io", "status": "Online", "deviceType": "IOModule"}])
        if self.path.startswith(f"/rest/v2/devices/{CAM_ON}/image"):
            return self.reply(200, raw=b"\xff\xd8fakejpeg", ctype="image/jpeg")
        self.reply(404, {"errorString": "not found"})


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class NxWeb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        ppe_web.DATA = cls.tmp
        cls.nx_srv = ThreadingHTTPServer(("127.0.0.1", free_port()), FakeNx)
        threading.Thread(target=cls.nx_srv.serve_forever, daemon=True).start()
        with mock.patch.dict(os.environ, {"NX_URL": f"http://127.0.0.1:{cls.nx_srv.server_port}"}):
            os.environ.pop("NX_USER", None), os.environ.pop("NX_PASS", None)
            ppe_web._NX = ppe_nx.Nx(cls.tmp / "nx_login.json")
        port = free_port()
        cls.srv = ppe_web.Server(("127.0.0.1", port), ppe_web.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.nx_srv.shutdown()
        cls.nx_srv.server_close()
        ppe_web._NX = None
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def req(self, path, data=None, headers=None):
        r = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(r, timeout=20) as resp:
                return resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers

    def post_json(self, path, obj):
        code, body, _ = self.req(path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
        return code, json.loads(body)

    def test_login_cameras_stills_and_stream_by_id(self):
        st = json.loads(self.req("/api/nx")[1])
        self.assertEqual((st["found"], st["system"], st["user"]), (True, "FUJITSU", ""))
        self.assertEqual(self.req("/api/nx/cameras")[0], 400)                     # no login yet
        self.assertEqual(self.req(f"/stream?nx={CAM_ON}&session=s1")[0], 400)     # "log in to NX first"
        url = st["url"]
        code, j = self.post_json("/api/nx", {"url": url, "user": "me@mail.com", "password": "x"})
        self.assertEqual((code, j["code"]), (400, "forbidden"))
        self.assertIn("local NX user", j["error"])
        code, j = self.post_json("/api/nx", {"url": url, "user": "ppe", "password": "wrong"})
        self.assertEqual((code, j["code"]), (400, "login"))
        self.assertEqual(self.req("/api/nx", b"{}", {"Content-Type": "text/plain"})[0], 415)
        code, j = self.post_json("/api/nx", {"url": url, "user": "ppe", "password": "s3cret:pw"})
        self.assertEqual((code, j["logged_in"], j["user"]), (200, True, "ppe"), j)
        try:
            self.assertNotIn("s3cret", (self.tmp / "nx_login.json").read_text())   # encrypted at rest
            for body in (self.req("/api/nx")[1], self.req("/api/nx?check=1")[1], self.req("/api/nx/cameras")[1]):
                self.assertNotIn(b"s3cret", body)                                 # never sent to the page
            cams = json.loads(self.req("/api/nx/cameras")[1])["cameras"]
            self.assertEqual([(c["id"], c["status"], c["ip"]) for c in cams],
                             [(CAM_ON, "Online", "192.168.1.53"), (CAM_OFF, "Offline", "192.168.1.14")])
            code, body, h = self.req(f"/api/nx/thumb?id={CAM_ON}")
            self.assertEqual((code, h["Content-Type"], body), (200, "image/jpeg", b"\xff\xd8fakejpeg"))
            self.assertEqual(self.req("/api/nx/thumb?id=../../etc")[0], 400)
            self.assertEqual(self.req(f"/api/nx/thumb?id={CAM_ON}", headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
            # saving again without a password keeps the saved one
            code, j = self.post_json("/api/nx", {"url": url, "user": "ppe"})
            self.assertEqual(code, 200, j)
            port = ppe_web.nx().url.rsplit(":", 1)[1]
            self.assertEqual(ppe_web.nx().stream_url(CAM_ON), f"rtsp://ppe:s3cret%3Apw@127.0.0.1:{port}/{CAM_ON}")
            # /stream?nx= opens the camera through NX; the log shows the NX name, never the login
            opened = []

            def fake_open(src):
                opened.append(src)
                return None
            with mock.patch.object(ppe_live, "open_capture", fake_open):
                code, body, _ = self.req(f"/stream?nx={CAM_ON}&name=.53%20site&session=s2")
            self.assertEqual((code, json.loads(body)["error"]), (400, "Can't open NX · .53 site"))
            self.assertEqual(opened, [ppe_web.nx().stream_url(CAM_ON)])
        finally:
            code, j = self.post_json("/api/nx/forget", {})
            self.assertEqual((code, j["user"], j["source"]), (200, "", None))
            self.assertFalse((self.tmp / "nx_login.json").exists())


class NxAddress(unittest.TestCase):
    def test_nx_login_from_environment(self):
        with mock.patch.dict(os.environ, {"NX_USER": "admin", "NX_PASS": "@pw:1/x"}):
            self.assertEqual(ppe_live.with_nx_login("rtsp://127.0.0.1:7001/b713a654"),
                             "rtsp://admin:%40pw%3A1%2Fx@127.0.0.1:7001/b713a654")
            # a camera's own port, a URL with its own login, or a file: left alone
            for src in ("rtsp://192.168.1.53:554/Streaming/Channels/101",
                        "rtsp://me:pw@127.0.0.1:7001/b713a654", "C:/clips/site.mp4"):
                self.assertEqual(ppe_live.with_nx_login(src), src)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ppe_live.with_nx_login("rtsp://127.0.0.1:7001/x"), "rtsp://127.0.0.1:7001/x")


if __name__ == "__main__":
    unittest.main()
