import math
import tempfile
import unittest
from pathlib import Path

import cv2

import eval as ev
from ppe_detect import NX_PPE_MODEL, ROOT, NXDetector, letterbox

SAMPLES = ROOT / "samples" / "commons"


class Maths(unittest.TestCase):
    def test_ap_perfect_and_half(self):
        self.assertAlmostEqual(ev.average_precision([(0.9, True), (0.8, True)], 2), 1.0)
        # one hit ranked above one false alarm, one label never found
        self.assertAlmostEqual(ev.average_precision([(0.9, True), (0.8, False)], 2), 0.5)
        self.assertTrue(math.isnan(ev.average_precision([], 0)))

    def test_prf_and_best_threshold(self):
        scored = [(0.9, True), (0.7, True), (0.4, False), (0.3, True), (0.2, False)]
        r = ev.prf_at(scored, 4, 0.5)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (2, 0, 2))
        b = ev.best_threshold(scored, 4, None)
        self.assertLessEqual(b["t"], 0.3)                 # catching the 0.3 hit wins on F1
        b = ev.best_threshold(scored, 4, 1.0)            # precision 100% -> stop above the 0.4 false alarm
        self.assertEqual((b["tp"], b["fp"]), (2, 0))

    def test_match_one_label_once(self):
        gts = [("Hard_Hat", (0, 0, 10, 10))]
        m = ev.match_image([("Hard_Hat", 0.9, (0, 0, 10, 10)), ("Hard_Hat", 0.8, (1, 1, 10, 10)),
                            ("Boots", 0.9, (0, 0, 10, 10))], gts)
        self.assertEqual([ok for _, _, ok in m], [True, False, False])

    def test_aliases_and_split_layout(self):
        self.assertEqual(ev.canonical("helmet"), "Hard_Hat")
        self.assertEqual(ev.canonical("Safety Vest"), "Reflective_Vest")
        self.assertEqual(ev.canonical("Person"), "Person")
        self.assertIsNone(ev.canonical("no_helmet"))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "images" / "val").mkdir(parents=True)
            (d / "labels" / "val").mkdir(parents=True)
            (d / "images" / "val" / "a.jpg").write_bytes(b"x")
            (d / "labels" / "val" / "a.txt").write_text("")
            self.assertEqual(len(ev.find_pairs(d, "val")), 1)

    def test_labels_and_yaml(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "data.yaml").write_text("train: x\nnc: 2\nnames: ['Hard_Hat', 'Boots']\n")
            self.assertEqual(ev.read_yaml_names(d), ["Hard_Hat", "Boots"])
            (d / "data.yaml").write_text("names:\n  0: Hard_Hat\n  1: Boots\n")
            self.assertEqual(ev.read_yaml_names(d), ["Hard_Hat", "Boots"])
            (d / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.3 0.1 0.3 0.3\n9 0.5 0.5 0.1 0.1\n")
            got = ev.read_labels(d / "a.txt", 100, 200, {0: "Hard_Hat", 1: "Boots"})
            self.assertEqual(got[0], ("Hard_Hat", (40.0, 60.0, 60.0, 140.0)))
            self.assertEqual(got[1][0], "Boots")          # polygon -> its bounding box
            self.assertEqual(len(got), 2)                 # unknown class 9 ignored


@unittest.skipUnless(NX_PPE_MODEL.exists() and SAMPLES.exists() and any(SAMPLES.glob("*.jpg")),
                     "needs models/ and samples/commons/")
class EndToEnd(unittest.TestCase):
    def test_model_scores_its_own_confident_boxes_as_labels(self):
        """Plumbing check: labels = the model's own >= 0.8 boxes -> those all match."""
        det = NXDetector(NX_PPE_MODEL)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            n = 0
            for img_path in sorted(SAMPLES.glob("*.jpg"))[:4]:
                img = cv2.imread(str(img_path))
                h, w = img.shape[:2]
                lb, r = letterbox(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), det.size)
                lines = []
                for x1, y1, x2, y2, sc, c in det.detect(lb, 0.8):
                    x1, y1, x2, y2 = x1 / r, y1 / r, x2 / r, y2 / r
                    lines.append(f"{int(c)} {(x1 + x2) / 2 / w} {(y1 + y2) / 2 / h} {(x2 - x1) / w} {(y2 - y1) / h}")
                    n += 1
                cv2.imwrite(str(d / img_path.name), img)
                (d / (img_path.stem + ".txt")).write_text("\n".join(lines))
            self.assertGreater(n, 0)
            res = ev.evaluate(d, det=det)
            for c in res["classes"]:
                if c["labels"]:
                    self.assertEqual(c["sweep"][-2]["tp"] + c["sweep"][-2]["fn"], c["labels"])
                    self.assertEqual(c["current"]["recall"], 1.0, c["item"])
            ev.write_outputs(res, d / "out")
            self.assertTrue((d / "out" / "report.txt").exists())


if __name__ == "__main__":
    unittest.main()
