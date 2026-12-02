"""Pack a training set + the training script + base weights into one zip for Google Colab.

    .venv\\Scripts\\python.exe -I tools\\pack_for_colab.py datasets\\ppe-train-v1
        [--out outputs\\colab\\ppe-train-v1.zip] [--max-side 1280] [--base yolo26n.pt yolo26s.pt]

Then open tools\\colab_train.ipynb in Colab (Runtime -> Change runtime type -> GPU),
and give it this zip (upload, or put it in Google Drive). See the playbook §4.4.

- Pictures are shrunk to --max-side on the long side (training runs at 640-960 px, so
  nothing is lost; the upload gets ~4x smaller). Labels are relative, so they don't change.
- The zip unpacks to the same layout as this project (datasets/, tools/, models/base/),
  so tools/train_ppe.py runs unchanged; the notebook fixes the `path:` in data.yaml.
- Refuses folders named *holdout* / *test* (they must never be trained on).
- ONLY public data (Construction-PPE, CHVG, SHEL5K: PUBLIC_SOURCES) may go to Colab without asking. A training
  set that contains client footage needs the client's written OK first (playbook §6):
  pass --client-ok to confirm you have it.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# Openly licensed datasets (CC BY 4.0, attribution in ATTRIBUTION.txt): fine to upload to Colab.
PUBLIC_SOURCES = {"cppe", "chvg", "chvg-review", "shel5k", "shel5k-review"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="folder from tools/build_train_set.py (has data.yaml, images/, labels/)")
    ap.add_argument("--out")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--base", nargs="+", default=["yolo26n.pt", "yolo26s.pt"], help="files from models/base/")
    ap.add_argument("--client-ok", action="store_true", help="confirm the client agreed to cloud training on their footage")
    a = ap.parse_args(argv)

    ds = Path(a.dataset).resolve()
    if any(k in ds.name.lower() for k in ("holdout", "test")):
        sys.exit(f"{ds.name}: holdout/test data must not be trained on")
    if not (ds / "data.yaml").exists():
        sys.exit(f"{ds}: no data.yaml (build it with tools/build_train_set.py)")
    sources = (ds / "SOURCES.md").read_text(encoding="utf-8") if (ds / "SOURCES.md").exists() else ""
    tags = [ln.split("**")[1] for ln in sources.splitlines() if ln.startswith("- **")]
    non_public = [t for t in tags if t not in PUBLIC_SOURCES]
    if non_public and not a.client_ok:
        sys.exit(f"This training set contains non-public sources {non_public}. Client footage may only go to "
                 "Colab with the client's written OK (playbook §6). Re-run with --client-ok once you have it.")

    out = Path(a.out) if a.out else ROOT / "outputs" / "colab" / f"{ds.name}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"datasets/{ds.name}"
    n_img = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ds.rglob("*")):
            if not p.is_file():
                continue
            arc = f"{prefix}/{p.relative_to(ds).as_posix()}"
            if p.suffix.lower() in IMG_EXT:
                img = cv2.imread(str(p))
                if img is None:
                    print(f"skipped unreadable {p.name}")
                    continue
                s = a.max_side / max(img.shape[:2])
                if s < 1:
                    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                z.writestr(arc.rsplit(".", 1)[0] + ".jpg", buf.tobytes(), compress_type=zipfile.ZIP_STORED)
                n_img += 1
            else:
                z.write(p, arc)
        z.write(ROOT / "tools" / "train_ppe.py", "tools/train_ppe.py")
        for b in a.base:
            bp = ROOT / "models" / "base" / b
            if not bp.exists():
                sys.exit(f"missing {bp}")
            z.write(bp, f"models/base/{b}", compress_type=zipfile.ZIP_STORED)
    print(f"{out}  ({out.stat().st_size / 1e6:.0f} MB, {n_img} pictures, dataset folder {prefix})")


if __name__ == "__main__":
    main()
