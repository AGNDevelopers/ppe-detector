"""tools/convert_voc.py: VOC -> YOLO for open PPE datasets (no models needed: --no-review)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_train_set as bts  # noqa: E402
import convert_voc as cv  # noqa: E402


def scene(h=200, w=300, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(img, (5, 5), 0)


def voc(path: Path, fname: str, w: int, h: int, objs):
    o = "".join(f"<object><name>{n}</name><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin>"
                f"<xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>" for n, b in objs)
    path.write_text(f"<annotation><filename>{fname}</filename><size><width>{w}</width><height>{h}</height>"
                    f"<depth>3</depth></size>{o}</annotation>", encoding="utf-8")


class MirrorBorder(unittest.TestCase):
    def test_finds_reflect_padding_both_sides(self):
        img = cv2.copyMakeBorder(scene(), 40, 40, 0, 0, cv2.BORDER_REFLECT)
        self.assertEqual(cv.mirror_border(img), (40, 40, 0, 0))

    def test_reflect_101_too(self):
        img = cv2.copyMakeBorder(scene(seed=1), 30, 30, 0, 0, cv2.BORDER_REFLECT_101)
        t, b, _, _ = cv.mirror_border(img)
        self.assertTrue(abs(t - 30) <= 1 and t == b, (t, b))

    def test_plain_picture_has_none(self):
        self.assertEqual(cv.mirror_border(scene(seed=2)), (0, 0, 0, 0))

    def test_one_sided_mirror_is_ignored(self):
        # letterbox padding is symmetric: a mirror on one side only (plain sky) is not cropped
        img = cv2.copyMakeBorder(scene(seed=3), 40, 0, 0, 0, cv2.BORDER_REFLECT)
        self.assertEqual(cv.mirror_border(img)[:2], (0, 0))


class Boxes(unittest.TestCase):
    def test_crop_shifts_and_drops_ghosts(self):
        boxes = [("Person", [10, 50, 60, 150]),     # inside the kept band
                 ("Hard_Hat", [10, 5, 30, 25]),      # entirely in the top mirror strip
                 ("Person", [100, 30, 150, 130])]    # 80% inside -> kept, clipped
        out = cv.crop_boxes(boxes, 0, 40, 300, 240)
        self.assertEqual([c for c, _ in out], ["Person", "Person"])
        self.assertEqual(out[0][1], [10, 10, 60, 110])
        self.assertEqual(out[1][1], [100, 0, 150, 90])

    def test_yolo_line(self):
        self.assertEqual(cv.yolo_line("Person", [0, 0, 100, 50], 200, 100),
                         f"{bts.CLASSES.index('Person')} 0.250000 0.250000 0.500000 0.500000")
        self.assertIsNone(cv.yolo_line("Person", [5, 5, 6, 6], 200, 100))  # too small


class Convert(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.src = self.d / "src"
        (self.src / "Images").mkdir(parents=True)
        (self.src / "Annotations").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, name, img, objs):
        cv2.imwrite(str(self.src / "Images" / f"{name}.png"), img)
        voc(self.src / "Annotations" / f"{name}.xml", f"{name}.png", img.shape[1], img.shape[0], objs)

    def test_chvg_mapping_and_attribution(self):
        self.add("a", scene(seed=4), [("white", [10, 10, 40, 40]), ("vest", [20, 50, 80, 120]),
                                      ("head", [10, 10, 40, 40]), ("person", [5, 5, 90, 190])])
        with mock.patch.object(cv, "TEST_DIRS", []):
            cv.main(["chvg", str(self.src), str(self.d / "out"), "--no-review"])
        lbl = (self.d / "out" / "labels" / "chvg_a.txt").read_text().split("\n")
        ids = sorted(int(ln.split()[0]) for ln in lbl if ln)
        self.assertEqual(ids, sorted(bts.CLASSES.index(c) for c in ("Hard_Hat", "Reflective_Vest", "Person")))
        self.assertIn("CC BY 4.0", (self.d / "out" / "ATTRIBUTION.txt").read_text())
        self.assertEqual(bts.read_yaml_names(self.d / "out"), bts.CLASSES)

    def test_unknown_class_stops(self):
        self.add("a", scene(seed=5), [("forklift", [10, 10, 40, 40])])
        with mock.patch.object(cv, "TEST_DIRS", []), self.assertRaises(SystemExit):
            cv.main(["chvg", str(self.src), str(self.d / "out"), "--no-review"])

    def test_test_pictures_are_left_out(self):
        test_dir = self.d / "testset"
        test_dir.mkdir()
        same = scene(seed=6)
        cv2.imwrite(str(test_dir / "t.jpg"), same)
        self.add("dup", same, [("person", [5, 5, 90, 190])])
        self.add("new", scene(seed=7), [("person", [5, 5, 90, 190])])
        with mock.patch.object(cv, "TEST_DIRS", [test_dir]):
            cv.main(["chvg", str(self.src), str(self.d / "out"), "--no-review"])
        self.assertEqual(sorted(p.name for p in (self.d / "out" / "images").iterdir()), ["chvg_new.png"])

    def test_shel5k_mirror_strips_cropped(self):
        img = cv2.copyMakeBorder(scene(seed=8), 40, 40, 0, 0, cv2.BORDER_REFLECT)   # 280 x 300
        self.add("m", img, [("person_with_helmet", [20, 60, 80, 220]), ("helmet", [30, 5, 50, 30])])
        with mock.patch.object(cv, "TEST_DIRS", []):
            cv.main(["shel5k", str(self.src), str(self.d / "out"), "--no-review"])
        out_img = cv2.imread(str(self.d / "out" / "images" / "shel5k_m.png"))
        self.assertEqual(out_img.shape[:2], (200, 300))
        lines = [ln for ln in (self.d / "out" / "labels" / "shel5k_m.txt").read_text().split("\n") if ln]
        self.assertEqual([int(ln.split()[0]) for ln in lines], [bts.CLASSES.index("Person")])  # ghost helmet gone

    def test_refuses_existing_output(self):
        (self.d / "out").mkdir()
        self.add("a", scene(seed=9), [("person", [5, 5, 90, 190])])
        with self.assertRaises(SystemExit):
            cv.main(["chvg", str(self.src), str(self.d / "out"), "--no-review"])


class BuilderCredits(unittest.TestCase):
    def test_attribution_copied_into_sources(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src = t / "chvg"
            (src / "images").mkdir(parents=True)
            (src / "labels").mkdir()
            cv2.imwrite(str(src / "images" / "a.png"), scene(seed=10))
            (src / "labels" / "a.txt").write_text("5 0.5 0.5 0.2 0.4\n")
            (src / "data.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(bts.CLASSES)))
            (src / "ATTRIBUTION.txt").write_text("CHVG test credit, CC BY 4.0\n")
            bts.main(["--out", str(t / "train"), "--no-cppe", "--add", str(src)])
            self.assertIn("CHVG test credit", (t / "train" / "SOURCES.md").read_text())


if __name__ == "__main__":
    unittest.main()
