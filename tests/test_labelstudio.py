"""tools/labelstudio.py box conversion (no Label Studio needed)."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import labelstudio as ls  # noqa: E402


class Conversion(unittest.TestCase):
    def test_yolo_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.txt"
            p.write_text("5 0.500000 0.400000 0.200000 0.600000\n0 0.510000 0.150000 0.060000 0.050000\n")
            res = ls.yolo_to_result(p)
            self.assertEqual(res[0]["value"]["rectanglelabels"], ["Person"])
            self.assertAlmostEqual(res[0]["value"]["x"], 40.0)          # percent of the picture, top-left corner
            self.assertAlmostEqual(res[0]["value"]["height"], 60.0)
            back = ls.result_to_yolo(res)
            self.assertEqual(back, p.read_text().splitlines())

    def test_export_skips_and_clamps(self):
        res = [{"type": "rectanglelabels", "value": {"x": 90, "y": -5, "width": 20, "height": 10, "rectanglelabels": ["Hard_Hat"]}},
               {"type": "rectanglelabels", "value": {"x": 10, "y": 10, "width": 5, "height": 5, "rectanglelabels": ["Forklift"]}},
               {"type": "choices", "value": {"choices": ["x"]}}]
        out = ls.result_to_yolo(res)
        self.assertEqual(len(out), 1)                                  # unknown label and non-box dropped
        c, cx, cy, w, h = out[0].split()
        self.assertEqual(c, "0")
        self.assertLessEqual(float(cx) + float(w) / 2, 1.0 + 1e-6)     # clamped inside the picture
        self.assertGreaterEqual(float(cy) - float(h) / 2, -1e-6)

    def test_latest_submitted_annotation_wins(self):
        t = {"annotations": [{"updated_at": "2026-12-01T10:00", "result": [1]},
                             {"updated_at": "2026-12-01T11:00", "result": [2]},
                             {"updated_at": "2026-12-01T12:00", "result": [3], "was_cancelled": True}]}
        self.assertEqual(ls.latest_annotation(t)["result"], [2])
        self.assertIsNone(ls.latest_annotation({"annotations": []}))

    def test_label_config_has_our_classes(self):
        for c in ls.CLASSES:
            self.assertIn(f'value="{c}"', ls.LABEL_CONFIG)


if __name__ == "__main__":
    unittest.main()
