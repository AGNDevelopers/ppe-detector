"""Label Studio for PPE frames: start it, load a frame folder with the model's guesses, get YOLO labels back.

    .venv\\Scripts\\python.exe -I tools\\labelstudio.py start
        -> http://127.0.0.1:8090  (this computer only; login in .labelstudio\\credentials.json)
    .venv\\Scripts\\python.exe -I tools\\labelstudio.py import datasets\\web-clips-2026-12\\tune
        -> a project "PPE web-clips-2026-12 / tune" with every frame and the model's boxes as suggestions
    .venv\\Scripts\\python.exe -I tools\\labelstudio.py export datasets\\web-clips-2026-12\\tune
        -> datasets\\...\\tune\\labels\\<frame>.txt (YOLO), for eval.py and build_train_set.py
    .venv\\Scripts\\python.exe -I tools\\labelstudio.py status

Label Studio itself lives in .venv-label (pip install label-studio; Apache-2.0). Its data
(projects, labels, the login) is in .labelstudio\\ (gitignored). Pictures are not uploaded or
copied: Label Studio reads them from datasets\\ (local files serving, limited to that folder).

Only frames someone has submitted (pressed Submit / Update) are exported. A submitted frame
with no boxes means "nothing to label here" and becomes an empty .txt. The model's guesses
are never exported as labels: only what a person submitted.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
LS_DIR = ROOT / ".labelstudio"
CRED = LS_DIR / "credentials.json"
LS_EXE = ROOT / ".venv-label" / "Scripts" / "label-studio.exe"
PORT = 8090
URL = f"http://127.0.0.1:{PORT}"
CLASSES = ["Hard_Hat", "Reflective_Vest", "Safety_Glasses", "Gloves", "Boots", "Person"]   # = build_train_set
COLORS = {"Hard_Hat": "#facc15", "Reflective_Vest": "#ff8c00", "Safety_Glasses": "#3b82f6",
          "Gloves": "#34d399", "Boots": "#8ca0b4", "Person": "#22c55e"}
HOTKEYS = {"Person": "p", "Hard_Hat": "h", "Reflective_Vest": "v", "Safety_Glasses": "g", "Gloves": "l", "Boots": "b"}
LABEL_CONFIG = """<View>
  <Header value="Box every worker (Person) and the gear they wear. A plain orange shirt is not a vest; a cap is not a hard hat."/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2" canRotate="false">
""" + "".join(f'    <Label value="{c}" background="{COLORS[c]}" hotkey="{HOTKEYS[c]}"/>\n' for c in CLASSES) + """  </RectangleLabels>
</View>"""


# ----------------------------------------------------------------------------- login + API

def credentials() -> dict:
    if CRED.exists():
        return json.loads(CRED.read_text(encoding="utf-8"))
    LS_DIR.mkdir(parents=True, exist_ok=True)
    c = {"username": "labeller@ppe.local", "password": secrets.token_urlsafe(12), "token": secrets.token_hex(20)}
    CRED.write_text(json.dumps(c, indent=1), encoding="utf-8")
    return c


def api(method: str, path: str, body=None, raw: bool = False):
    c = credentials()
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(URL + path, data=data, method=method,
                                 headers={"Authorization": f"Token {c['token']}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            out = r.read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Label Studio said {e.code} for {method} {path}: {e.read()[:400].decode('utf-8', 'replace')}")
    except urllib.error.URLError:
        raise SystemExit(f"Label Studio isn't running at {URL}. Start it: .venv\\Scripts\\python.exe -I tools\\labelstudio.py start")
    return out if raw else (json.loads(out) if out else None)


def running() -> bool:
    try:
        with urllib.request.urlopen(URL + "/health", timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


# ----------------------------------------------------------------------------- start

def ls_env() -> dict:
    env = dict(os.environ)
    env.update({
        "LABEL_STUDIO_BASE_DATA_DIR": str(LS_DIR),
        "LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED": "true",
        "LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT": str(DATASETS),
        "LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK": "true",     # nobody else can make an account
        "LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN": "true",         # the token in credentials.json
        "DJANGO_DB": "sqlite",
        # Nothing leaves this PC: by default Label Studio sends error reports (Sentry, with user
        # details) and usage analytics to its makers. Empty = off. (Also avoids a start-up crash:
        # label-studio 1.23.2's Sentry call fails with sentry_sdk 3.x.)
        "LABEL_STUDIO_SENTRY_DSN": "",
        "LABEL_STUDIO_FRONTEND_SENTRY_DSN": "",
        "COLLECT_ANALYTICS": "false",
        "LABEL_STUDIO_COLLECT_ANALYTICS": "false",
    })
    return env


def cmd_start(a) -> None:
    if running():
        print(f"Label Studio is already running: {URL}")
        return
    if not LS_EXE.exists():
        sys.exit("Label Studio isn't installed: python -m venv .venv-label && .venv-label\\Scripts\\pip install label-studio")
    c = credentials()
    args = [str(LS_EXE), "start", "--no-browser", "--internal-host", "127.0.0.1", "--port", str(PORT),
            "--username", c["username"], "--password", c["password"], "--user-token", c["token"]]
    log = open(LS_DIR / "label-studio.log", "a", encoding="utf-8")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(args, env=ls_env(), stdout=log, stderr=subprocess.STDOUT, cwd=str(LS_DIR), creationflags=flags)
    print(f"Starting Label Studio (first start sets up its database: up to a minute)...", flush=True)
    for _ in range(180):
        if running():
            break
        if proc.poll() is not None:
            sys.exit(f"Label Studio stopped while starting; see {LS_DIR / 'label-studio.log'}")
        time.sleep(1)
    else:
        sys.exit(f"Label Studio didn't come up in 3 minutes; see {LS_DIR / 'label-studio.log'}")
    print(f"Label Studio: {URL}  (this computer only)\n  login: {c['username']}\n  password: {c['password']}  "
          f"(also in {CRED})\nIt keeps running in the background; stop it with: tools\\labelstudio.py stop")
    if a.open:
        import webbrowser
        webbrowser.open(URL)


def cmd_stop(a) -> None:
    if not running():
        print("Label Studio isn't running.")
        return
    if os.name == "nt":
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout
        pids = {ln.split()[-1] for ln in out.splitlines() if f"127.0.0.1:{PORT}" in ln and "LISTENING" in ln}
        for pid in pids:
            subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True)
        print(f"Stopped Label Studio (process {', '.join(sorted(pids)) or '?'}).")


# ----------------------------------------------------------------------------- import / export

def split_dir(p: str) -> Path:
    d = Path(p)
    d = d if d.is_absolute() else ROOT / d
    d = d.resolve()
    if DATASETS.resolve() not in d.parents:
        sys.exit(f"{d} must be inside {DATASETS} (Label Studio may only read that folder)")
    if not (d / "images").is_dir():
        sys.exit(f"{d} has no images/ folder (make one with tools/extract_frames.py)")
    return d


def project_title(d: Path) -> str:
    return f"PPE {d.parent.name} / {d.name}"


def find_project(title: str):
    page = api("GET", "/api/projects?page_size=1000")
    items = page.get("results", page) if isinstance(page, dict) else page
    return next((p for p in items if p.get("title") == title), None)


def yolo_to_result(txt: Path) -> list[dict]:
    out = []
    if not txt.exists():
        return out
    for i, ln in enumerate(txt.read_text(encoding="utf-8").splitlines()):
        p = ln.split()
        if len(p) < 5 or not p[0].isdigit() or int(p[0]) >= len(CLASSES):
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        out.append({"id": f"r{i}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                    "value": {"x": 100 * (cx - w / 2), "y": 100 * (cy - h / 2), "width": 100 * w, "height": 100 * h,
                              "rotation": 0, "rectanglelabels": [CLASSES[int(p[0])]]}})
    return out


def cmd_import(a) -> None:
    d = split_dir(a.folder)
    title = project_title(d)
    if find_project(title):
        sys.exit(f'Project "{title}" already exists in Label Studio: carry on labelling there (importing again would duplicate the frames)')
    proj = api("POST", "/api/projects", {"title": title, "label_config": LABEL_CONFIG,
                                        "description": f"Frames from {d.relative_to(ROOT)}. Pre-labels = the PPE model's guesses: "
                                                       "correct them, then Submit. Labelling rules: docs/PPE_TESTING_AND_TRAINING_PLAYBOOK.md §2.3",
                                        "show_collab_predictions": True})
    # Local files: Label Studio may serve pictures from this folder only.
    api("POST", "/api/storages/localfiles", {"project": proj["id"], "title": "frames", "path": str(d / "images"),
                                             "regex_filter": r".*\.(jpg|jpeg|png)$", "use_blob_urls": True})
    rel = (d / "images").relative_to(DATASETS).as_posix()
    tasks = []
    for img in sorted((d / "images").glob("*.jpg")):
        task = {"data": {"image": "/data/local-files/?d=" + urllib.parse.quote(f"{rel}/{img.name}"), "frame": img.stem}}
        pre = yolo_to_result(d / "prelabels" / (img.stem + ".txt"))
        if pre:
            task["predictions"] = [{"model_version": a.model_version, "result": pre}]
        tasks.append(task)
    for i in range(0, len(tasks), 200):
        api("POST", f"/api/projects/{proj['id']}/import", tasks[i:i + 200])
    n_pre = sum(len(t.get("predictions", [{}])[0].get("result", [])) for t in tasks if t.get("predictions"))
    print(f'Project "{title}": {len(tasks)} frames, {n_pre} suggested boxes from the model.\n'
          f"Open {URL}/projects/{proj['id']}/data  -> click a frame, fix the boxes, Submit.")


def latest_annotation(task: dict):
    anns = [x for x in task.get("annotations", []) if not x.get("was_cancelled")]
    return max(anns, key=lambda x: x.get("updated_at") or x.get("created_at") or "") if anns else None


def result_to_yolo(result: list[dict]) -> list[str]:
    lines = []
    for r in result:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        label = (v.get("rectanglelabels") or [None])[0]
        if label not in CLASSES:
            continue
        x, y, w, h = (max(0.0, min(100.0, float(v[k]))) / 100 for k in ("x", "y", "width", "height"))
        w, h = min(w, 1 - x), min(h, 1 - y)
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{CLASSES.index(label)} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
    return lines


def cmd_export(a) -> None:
    d = split_dir(a.folder)
    title = project_title(d)
    proj = find_project(title)
    if not proj:
        sys.exit(f'No Label Studio project "{title}": import the folder first')
    tasks = json.loads(api("GET", f"/api/projects/{proj['id']}/export?exportType=JSON&download_all_tasks=true", raw=True))
    (d / "labels").mkdir(exist_ok=True)
    done = boxes = 0
    for t in tasks:
        ann = latest_annotation(t)
        if ann is None:
            continue
        stem = t["data"].get("frame") or Path(urllib.parse.unquote(t["data"]["image"]).split("?d=")[-1]).stem
        lines = result_to_yolo(ann.get("result", []))
        (d / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        done += 1
        boxes += len(lines)
    print(f"{done} of {len(tasks)} frames labelled ({boxes} boxes) -> {d / 'labels'}")
    if done < len(tasks):
        print(f"{len(tasks) - done} frames not submitted yet (not exported).")
    if done:
        print(f"Next: .venv\\Scripts\\python.exe -I eval.py {d.relative_to(ROOT)} --zoom people --draw")


def cmd_status(a) -> None:
    if not running():
        print(f"Label Studio is not running ({URL}).")
        return
    page = api("GET", "/api/projects?page_size=1000")
    items = page.get("results", page) if isinstance(page, dict) else page
    print(f"Label Studio: {URL}")
    for p in items:
        print(f"  #{p['id']} {p['title']}: {p.get('num_tasks_with_annotations', '?')} of {p.get('task_number', '?')} frames labelled")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--open", action="store_true", help="open it in the browser")
    sub.add_parser("stop")
    sub.add_parser("status")
    i = sub.add_parser("import")
    i.add_argument("folder", help="e.g. datasets\\web-clips-2026-12\\tune (has images/ and prelabels/)")
    i.add_argument("--model-version", default="ppe_v1")
    e = sub.add_parser("export")
    e.add_argument("folder")
    a = ap.parse_args(argv)
    {"start": cmd_start, "stop": cmd_stop, "status": cmd_status, "import": cmd_import, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
