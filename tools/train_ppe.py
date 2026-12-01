"""Fine-tune a YOLO PPE model and export it to ONNX for ppe_detect.py.

Runs in the TRAINING venv (torch + ultralytics), not the app venv:

    .venv-train\\Scripts\\python.exe tools\\train_ppe.py --data datasets\\ppe-train-v1\\data.yaml --name v1
        [--base models\\base\\yolo26n.pt] [--epochs 60] [--imgsz 640] [--batch 8] [--fraction 1.0]
        [--device cpu|0]   (0 = first CUDA GPU; this laptop has none)

Output: outputs/train/<name>/ (Ultralytics run: weights/best.pt, results.csv, plots)
        models/ppe_<name>.onnx           (exported best.pt, used by the app with --ppe-model / ppe_model setting)
        models/ppe_<name>.json           (what was trained on, with which settings: keep with the model)

Licence note: Ultralytics is AGPL-3.0. Weights trained with it may carry AGPL
obligations for a closed client product unless the company has an Ultralytics
Enterprise licence. Settle this before shipping (same question as SI's yolo26s.pt).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data.yaml from tools/build_train_set.py")
    ap.add_argument("--name", required=True, help="run name, e.g. v1 -> models/ppe_v1.onnx")
    ap.add_argument("--base", default=str(ROOT / "models" / "base" / "yolo26n.pt"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of train images (smoke tests)")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args(argv)

    from ultralytics import YOLO  # imported here so --help works without torch
    import ultralytics

    t0 = time.time()
    model = YOLO(a.base)
    project = ROOT / "outputs" / "train"
    model.train(data=str(Path(a.data).resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                fraction=a.fraction, patience=a.patience, workers=a.workers, device=a.device,
                project=str(project), name=a.name, exist_ok=True, seed=1, deterministic=True,
                plots=True, verbose=False)
    run = project / a.name
    best = run / "weights" / "best.pt"
    info = {"name": a.name, "data": str(Path(a.data).resolve()), "base": a.base, "epochs": a.epochs,
            "imgsz": a.imgsz, "batch": a.batch, "fraction": a.fraction, "device": a.device,
            "ultralytics": ultralytics.__version__, "minutes": round((time.time() - t0) / 60, 1),
            "run": str(run), "trained": time.strftime("%Y-%m-%d %H:%M")}
    sources = Path(a.data).parent / "SOURCES.md"
    if sources.exists():
        info["sources"] = sources.read_text(encoding="utf-8")
    if not a.no_export:
        onnx = YOLO(str(best)).export(format="onnx", imgsz=a.imgsz, simplify=True, opset=17, dynamic=False)
        dst = ROOT / "models" / f"ppe_{a.name}.onnx"
        shutil.copy2(onnx, dst)
        info["onnx"] = str(dst)
        print(f"Exported {dst}")
    (ROOT / "models" / f"ppe_{a.name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"Done in {info['minutes']} min. Run folder: {run}")


if __name__ == "__main__":
    main()
