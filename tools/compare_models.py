"""Compare a new PPE model with the current one on the fixed test sets (playbook §4.5).

    .venv\\Scripts\\python.exe -I tools\\compare_models.py models\\ppe_v1.onnx
        [--baseline models\\FINAL_NX_PPE_MODEL_PERFECT.onnx]   (default: the app's current model, v1)
        [--zoom people]

Test sets (never trained on):
  datasets/_cppe_source        Construction-PPE val, CCTV-style pictures (59)
  datasets/_cppe_ultralytics   Construction-PPE val, close-up pictures (141)
  datasets/*/tune, */holdout   site / clip frames a person labelled (skipped until labelled)
(The two _cppe_ folders are made from datasets/construction-ppe-raw if missing.)

A model with its own Person class (v1 and later) finds workers itself; the NX model uses
the separate person model (models/human_v2_deployment.onnx). Both run with the same --zoom.
Writes outputs/compare/<model>_<time>/compare.md and prints it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import eval as ev  # noqa: E402
from ppe_detect import PERSON_MODEL, PPE_MODEL, NXDetector, load_config, load_detector  # noqa: E402

CPPE = ROOT / "datasets" / "construction-ppe-raw" / "construction-ppe"
ITEMS = ["Hard_Hat", "Reflective_Vest", "Safety_Glasses", "Gloves", "Boots", "Person"]
SHORT = {"Hard_Hat": "Hard hat", "Reflective_Vest": "Vest", "Safety_Glasses": "Glasses",
         "Gloves": "Gloves", "Boots": "Boots", "Person": "Person"}


def ensure_cppe_subsets() -> None:
    """datasets/_cppe_source and _cppe_ultralytics from the val split, by file-name prefix."""
    for grp in ("source", "ultralytics"):
        d = ROOT / "datasets" / f"_cppe_{grp}"
        if (d / "images").is_dir() and any((d / "images").iterdir()):
            continue
        if not (CPPE / "images" / "val").is_dir():
            continue
        shutil.rmtree(d, ignore_errors=True)
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir()
        shutil.copy(CPPE / "data.yaml", d / "data.yaml")
        for img in (CPPE / "images" / "val").glob(f"{grp}-*"):
            for src, dst in ((img, d / "images" / img.name),
                             (CPPE / "labels" / "val" / (img.stem + ".txt"), d / "labels" / (img.stem + ".txt"))):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)


def test_sets() -> list[tuple[str, Path]]:
    sets = []
    for name, sub in (("CCTV-style (CPPE)", "_cppe_source"), ("Close-up (CPPE)", "_cppe_ultralytics")):
        p = ROOT / "datasets" / sub
        if p.is_dir():
            sets.append((name, p))
    # Site / clip frames labelled by a person (Label Studio export -> labels/). Folders not labelled
    # yet are skipped. tune = where thresholds are picked: fair for comparing models (never trained
    # on), but the final go/no-go number comes from holdout.
    for kind, label in (("tune", "Tune"), ("holdout", "Holdout")):
        for h in sorted((ROOT / "datasets").glob(f"*/{kind}")):
            if any((h / "labels").glob("*.txt")):
                sets.append((f"{label} {h.parent.name}", h))
    return sets


def scores(res: dict) -> dict:
    out = {c["item"]: c["ap50"] for c in res["classes"] if c["labels"]}
    out["_sec"] = res["seconds"] / max(1, res["pictures"])
    out["_n"] = res["pictures"]
    return out


def pct(v):
    return "-" if v is None or v != v else f"{100 * v:.0f}%"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="new model .onnx")
    ap.add_argument("--baseline", default=str(PPE_MODEL))
    ap.add_argument("--zoom", default="people", choices=["off", "people", "tiles"])
    a = ap.parse_args(argv)
    ensure_cppe_subsets()
    sets = test_sets()
    if not sets:
        sys.exit("No test sets: download Construction-PPE (see the playbook) or add datasets/<site>/holdout")
    cfg = load_config(ROOT / "does_not_exist.json")   # defaults, so both models are judged alike
    person = NXDetector(PERSON_MODEL) if PERSON_MODEL.exists() else None
    models = {"baseline": load_detector(a.baseline), "new": load_detector(a.model)}
    results = {}
    for set_name, folder in sets:
        for key, det in models.items():
            print(f"... {key} on {set_name}", flush=True)
            res = ev.evaluate(folder, det=det, cfg=cfg, person_det=person, zoom=a.zoom)
            results[(set_name, key)] = scores(res)

    L = [f"# Model comparison: {Path(a.model).name} vs {Path(a.baseline).name}", "",
         f"Zoom: {a.zoom}. AP50 per item (higher is better). Same default thresholds for both.", ""]
    head = "| Test set | Model | " + " | ".join(SHORT[i] for i in ITEMS) + " | s / picture |"
    L += [head, "|" + "---|" * (len(ITEMS) + 3)]
    for set_name, _ in sets:
        for key in ("baseline", "new"):
            s = results[(set_name, key)]
            L.append(f"| {set_name} ({s['_n']}) | {key} | " + " | ".join(pct(s.get(i)) for i in ITEMS)
                     + f" | {s['_sec']:.2f} |")

    def get(set_name, key, item):
        return results.get((set_name, key), {}).get(item)

    checks = []
    cctv, close = "CCTV-style (CPPE)", "Close-up (CPPE)"
    for item in ("Hard_Hat", "Reflective_Vest"):
        b, n = get(cctv, "baseline", item), get(cctv, "new", item)
        if b is not None and n is not None:
            checks.append((f"CCTV-style {SHORT[item]} AP50 not lower ({pct(n)} vs {pct(b)})", n >= b))
        b, n = get(close, "baseline", item), get(close, "new", item)
        if b is not None and n is not None:
            checks.append((f"Close-up {SHORT[item]} AP50 at most 2 points lower ({pct(n)} vs {pct(b)})", n >= b - 0.02))
    b, n = get(cctv, "baseline", "Person"), get(cctv, "new", "Person")
    if b is not None and n is not None:
        checks.append((f"CCTV-style Person AP50 not lower ({pct(n)} vs {pct(b)})", n >= b))
    for set_name, _ in sets:
        if set_name.startswith("Holdout"):
            for item in ("Hard_Hat", "Reflective_Vest"):
                b, n = get(set_name, "baseline", item), get(set_name, "new", item)
                if b is not None and n is not None:
                    checks.append((f"{set_name} {SHORT[item]} AP50 not lower ({pct(n)} vs {pct(b)})", n >= b))
    bt = sum(results[(s, "baseline")]["_sec"] for s, _ in sets)
    nt = sum(results[(s, "new")]["_sec"] for s, _ in sets)
    checks.append((f"Speed: no more than 20% slower ({nt:.2f} vs {bt:.2f} s per picture, summed over sets)", nt <= bt * 1.2))

    L += ["", "## Merge gate checks this tool can do (playbook §4.5)", ""]
    L += [f"- [{'x' if ok else ' '}] {'PASS' if ok else 'FAIL'}: {text}" for text, ok in checks]
    L += ["", "Still to check by hand: unit tests, the target failure from the stress matrix, the model's "
          "`.json` + training `SOURCES.md` (data licences), and the speed on the target box.",
          "", "A Main Developer decides; only they set `\"ppe_model\"` in ppe_config.json."]
    text = "\n".join(L)
    out = ROOT / "outputs" / "compare" / f"{Path(a.model).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n\nWritten {out / 'compare.md'}")


if __name__ == "__main__":
    main()
