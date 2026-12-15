"""NX Witness connection for PPE Detection: find the NX server, log in once, list its cameras
and open their streams, so nobody types camera addresses or passwords in the page. Copied from
the Pallet Box Counter (c:/AGN/pallet-box-counting/pallet_nx.py, 2026-12-14); keep them in step.

- The server address defaults to https://localhost:7001 (NX on this PC); Settings can change it.
- The login is a LOCAL NX user. NX 6 refuses an Nx Cloud (email) login from other programs
  ("This authorization method is forbidden"), so the page says so instead of a bare error.
- Saved in nx_login.json next to the database, the password encrypted with Windows DPAPI (only
  this Windows user on this PC can read it back). Without a saved login, the NX_USER / NX_PASS
  environment variables are used. The password is never sent back to the page.
- Streams come through the NX server (rtsp://<server>:7001/<camera id>), so the cameras' own
  logins are never needed and each camera keeps one viewer (NX).
- NX uses a self-signed certificate, so it isn't verified (as the NX desktop app does on first
  connect). Use it on a trusted network.
"""
from __future__ import annotations

import base64
import json
import os
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlparse

DEFAULT_URL = "https://localhost:7001"
CAMERA_ID_RE = re.compile(r"^\{?([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\}?$")
TIMEOUT = 6
_SSL = ssl._create_unverified_context()   # NX's certificate is self-signed


class NxError(Exception):
    """Plain-words NX problem for the page. code: unreachable | login | forbidden | error."""

    def __init__(self, msg: str, code: str = "error"):
        super().__init__(msg)
        self.code = code


# ------------------------------------------------------------ password at rest (Windows DPAPI)
def _dpapi(data: bytes, protect: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    buf = ctypes.create_string_buffer(data, len(data))
    src, out = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), Blob()
    fn = ctypes.windll.crypt32.CryptProtectData if protect else ctypes.windll.crypt32.CryptUnprotectData
    if not fn(ctypes.byref(src), None, None, None, None, 0x1, ctypes.byref(out)):   # 0x1 = no UI
        raise OSError("Windows couldn't encrypt or decrypt the saved NX password")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out.pbData)


def seal(password: str) -> dict:
    raw = password.encode("utf-8")
    if sys.platform == "win32":
        return {"dpapi": base64.b64encode(_dpapi(raw, True)).decode()}
    return {"plain": base64.b64encode(raw).decode()}      # other systems: protect the file itself


def unseal(box: dict) -> str:
    if "dpapi" in box:
        return _dpapi(base64.b64decode(box["dpapi"]), False).decode("utf-8")
    return base64.b64decode(box.get("plain", "")).decode("utf-8")


# ------------------------------------------------------------ settings
def clean_url(url: str) -> str:
    """'localhost', '192.168.1.10:7001', 'https://nx:7001/' -> 'https://host:port'."""
    url = (url or "").strip().rstrip("/") or DEFAULT_URL
    if "://" not in url:
        url = "https://" + url
    u = urlparse(url)
    if u.scheme not in ("https", "http") or not u.hostname or u.username or u.path not in ("", "/") or u.query:
        raise ValueError("Enter the NX server as host:port, for example localhost:7001 or 192.168.1.10:7001.")
    return f"{u.scheme}://{u.hostname}:{u.port or 7001}"


def camera_id(text: str) -> str | None:
    m = CAMERA_ID_RE.match(text or "")
    return m.group(1).lower() if m else None


class Nx:
    """One NX server and its login. Thread-safe; the session token is reused (NX keeps it 30 days)
    and renewed after a 401."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.token: str | None = None
        self.url, self.user, self.password, self.source = DEFAULT_URL, "", "", None
        self.info_cache: tuple[float, dict] | None = None
        self.load()

    # -- login storage
    def load(self) -> None:
        self.token = None
        saved = None
        if self.path.is_file():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self.url, self.user = clean_url(saved.get("url")), str(saved.get("user", ""))
                self.password, self.source = unseal(saved.get("password") or {}), "settings"
            except (OSError, ValueError, KeyError) as e:
                print(f"[!] Couldn't read {self.path.name}: {e}", flush=True)
                saved = None
        if saved is None:
            try:
                self.url = clean_url(os.environ.get("NX_URL", DEFAULT_URL))
            except ValueError:
                self.url = DEFAULT_URL
            self.user, self.password = os.environ.get("NX_USER", ""), os.environ.get("NX_PASS", "")
            self.source = "environment" if self.user else None

    def save(self, url: str, user: str, password: str | None) -> dict:
        """Test the login, then keep it. password None = keep the saved one (only for the same user)."""
        url, user = clean_url(url), (user or "").strip()
        if not user:
            raise ValueError("Enter the NX username.")
        if password is None:
            if user != self.user or not self.password:
                raise ValueError("Enter the password.")
            password = self.password
        token = self._login(url, user, password)          # raises NxError when it doesn't work
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"url": url, "user": user, "password": seal(password),
                                   "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)
        with self.lock:
            self.url, self.user, self.password, self.source, self.token = url, user, password, "settings", token
            self.info_cache = None
        return self.status()

    def forget(self) -> dict:
        self.path.unlink(missing_ok=True)
        with self.lock:
            self.load()
            self.info_cache = None
        return self.status()

    # -- HTTP
    def _open(self, url: str, data: bytes | None = None, headers: dict | None = None, timeout=TIMEOUT):
        req = urllib.request.Request(url, data=data, headers=headers or {})
        try:
            return urllib.request.urlopen(req, context=_SSL, timeout=timeout)
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, OSError) as e:
            raise NxError(f"No NX Witness server answers at {urlparse(url).netloc}.", "unreachable") from e

    def _login(self, url: str, user: str, password: str) -> str:
        body = json.dumps({"username": user, "password": password, "setCookie": False}).encode()
        try:
            with self._open(url + "/rest/v2/login/sessions", body, {"Content-Type": "application/json"}) as r:
                return json.load(r)["token"]
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode("utf-8", "replace")).get("errorString", "")
            except ValueError:
                msg = ""
            if e.code == 403 or "forbidden" in msg.lower():
                raise NxError("NX doesn't let other programs use an Nx Cloud (email) login. Create a local NX user "
                              "(NX app: User Management, Add user, Local, Viewer role) and use that.", "forbidden") from e
            if e.code in (401, 404, 422):
                raise NxError(f"NX didn't accept that login ({msg or 'wrong username or password'}).", "login") from e
            raise NxError(f"NX answered {e.code} {msg}".strip(), "error") from e

    def _get(self, path: str, raw: bool = False, timeout=TIMEOUT):
        """GET with the session token; logs in (again) when needed."""
        if not self.user:
            raise NxError("No NX login saved yet: add one in Settings, NX Witness.", "login")
        for attempt in (1, 2):
            with self.lock:
                if not self.token:
                    self.token = self._login(self.url, self.user, self.password)
                token = self.token
            try:
                with self._open(self.url + path, headers={"Authorization": f"Bearer {token}"}, timeout=timeout) as r:
                    return r.read() if raw else json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 401 and attempt == 1:
                    with self.lock:
                        self.token = None
                    continue
                raise NxError(f"NX answered {e.code} for this request.", "error") from e
        raise NxError("NX keeps refusing the saved login.", "login")

    # -- what the page uses
    def server_info(self) -> dict:
        """Works without a login: is NX there, and what is it called. Cached 10 s."""
        now = time.time()
        if self.info_cache and now - self.info_cache[0] < 10:
            return self.info_cache[1]
        try:
            with self._open(self.url + "/rest/v2/servers/this/info", timeout=3) as r:
                j = json.load(r)
            info = {"found": True, "system": j.get("systemName") or "", "server": j.get("name") or "", "version": j.get("version") or ""}
        except (NxError, urllib.error.HTTPError, ValueError):
            info = {"found": False}
        self.info_cache = (now, info)
        return info

    def status(self, check_login: bool = False) -> dict:
        st = {"url": self.url, "user": self.user, "source": self.source, "has_password": bool(self.password),
              **self.server_info(), "logged_in": None, "error": None, "code": None}
        if check_login and st["found"] and self.user:
            try:
                self._get("/rest/v2/servers/this/info")
                st["logged_in"] = True
            except NxError as e:
                st.update(logged_in=False, error=str(e), code=e.code)
        return st

    def cameras(self) -> list[dict]:
        devs = self._get("/rest/v2/devices?_with=id,name,status,vendor,model,url,deviceType")
        out = []
        for d in devs:
            if d.get("deviceType", "Camera") not in ("Camera", "Encoder", "MultisensorCamera"):
                continue
            cid = camera_id(d.get("id", ""))
            if not cid:
                continue
            out.append({"id": cid, "name": d.get("name") or cid[:8], "status": d.get("status") or "Unknown",
                        "vendor": d.get("vendor") or "", "model": d.get("model") or "",
                        "ip": urlparse(d.get("url") or "").hostname or ""})
        order = {"Recording": 0, "Online": 0, "Unauthorized": 1, "Offline": 2}
        return sorted(out, key=lambda c: (order.get(c["status"], 1), c["name"].lower()))

    def thumbnail(self, cid: str) -> bytes:
        return self._get(f"/rest/v2/devices/{cid}/image?size=480x0", raw=True, timeout=10)

    def stream_url(self, cid: str, low_res: bool = False) -> str:
        """RTSP through the NX server, with the login (never shown to the page or the log)."""
        u = urlparse(self.url)
        auth = f"{quote(self.user, safe='')}:{quote(self.password, safe='')}@" if self.user else ""
        return f"rtsp://{auth}{u.hostname}:{u.port or 7001}/{cid}" + ("?stream=1" if low_res else "")
