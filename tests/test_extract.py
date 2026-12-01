"""tools/extract_frames.py and the SOURCES.csv licence gate in tools/build_train_set.py (no models needed)."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_train_set as bts  # noqa: E402
import extract_frames as ef  # noqa: E402


def write_clip(path: Path, moving: bool, seconds: int = 8, fps: int = 10):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    rng = np.random.default_rng(0)
    bg = rng.integers(60, 120, (240, 320, 3), dtype=np.uint8)
    for i in range(seconds * fps):
        f = bg.copy()
        if moving:        # a small "worker" walking across a fixed camera's view
            x = 10 + i * 3
            cv2.rectangle(f, (x, 150), (x + 18, 200), (0, 140, 255), -1)
        vw.write(f)
    vw.release()


class ChangeMeasure(unittest.TestCase):
    def test_small_local_change_counts_where_the_whole_frame_barely_changes(self):
        a = np.full((240, 320, 3), 90, np.uint8)
        b = a.copy()
        cv2.rectangle(b, (100, 100), (120, 140), (255, 255, 255), -1)     # 1% of the picture: a far worker
        ga, gb = ef.small_grey(a), ef.small_grey(b)
        self.assertLess(float(np.abs(ga - gb).mean()), 4)                  # whole frame: looks unchanged
        self.assertGreater(ef.block_change(ga, gb), 8)                     # one block: clearly changed
        self.assertEqual(ef.block_change(ga, ga), 0)

    def test_holdout_is_whole_clips_near_the_share(self):
        counts = {"a": 30, "b": 20, "c": 25, "d": 25}
        hold = ef.choose_holdout(counts, 0.3, [], seed=1)
        share = sum(counts[h] for h in hold) / 100
        self.assertTrue(0.2 <= share <= 0.45, (hold, share))
        self.assertIn("b", ef.choose_holdout(counts, 0.3, ["B"], seed=1))   # forced, case-insensitive


class Extract(unittest.TestCase):
    def test_end_to_end_without_models(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "clips").mkdir()
            write_clip(d / "clips" / "walking worker.mp4", moving=True)
            write_clip(d / "clips" / "empty yard.mp4", moving=False)
            out = d / "set1"
            ef.main([str(d / "clips"), "--out", str(out), "--every", "1", "--no-people-filter", "--no-prelabel",
                     "--holdout-clips", "empty"])
            tune = sorted(p.name for p in (out / "tune" / "images").glob("*.jpg"))
            hold = sorted(p.name for p in (out / "holdout" / "images").glob("*.jpg"))
            self.assertGreaterEqual(len(tune), 6)                         # moving: (almost) every second kept
            self.assertTrue(all(n.startswith("walking-worker__t") for n in tune))
            self.assertEqual(len(hold), 1)                               # static: only the first frame
            self.assertTrue((out / "review" / "walking-worker.jpg").exists())
            rows = list(csv.DictReader(open(out / "SOURCES.csv", encoding="utf-8-sig")))
            self.assertEqual({r["clip"]: r["split"] for r in rows}, {"empty-yard": "holdout", "walking-worker": "tune"})
            self.assertTrue(all(r["may train on (yes/no)"] == "no" for r in rows))
            with self.assertRaises(SystemExit):                          # never mix two extractions
                ef.main([str(d / "clips"), "--out", str(out), "--no-people-filter", "--no-prelabel"])

            # labelled frames: only clips marked "may train on: yes" reach a training set
            for img in (out / "tune" / "images").glob("*.jpg"):
                (out / "tune" / "labels" / (img.stem + ".txt")).write_text("5 0.5 0.5 0.1 0.2\n")
            with self.assertRaises(SystemExit):
                bts.main(["--out", str(d / "train"), "--no-cppe", "--add", str(out / "tune")])
            for r in rows:
                r["may train on (yes/no)"] = "yes"
            with open(out / "SOURCES.csv", "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            bts.main(["--out", str(d / "train"), "--no-cppe", "--add", str(out / "tune")])
            n = len(list((d / "train" / "images" / "train").glob("*.jpg"))) + len(list((d / "train" / "images" / "val").glob("*.jpg")))
            self.assertEqual(n, len(tune))
            self.assertIn("set1", (d / "train" / "SOURCES.md").read_text())   # tagged by footage set, not "tune"
            with self.assertRaises(SystemExit):                              # holdout is never trained on
                bts.main(["--out", str(d / "train2"), "--no-cppe", "--add", str(out / "holdout")])


if __name__ == "__main__":
    unittest.main()
