"""Real models: pins the preprocessing facts found on 2026-12-01."""
import json
import unittest

import cv2
import numpy as np

from ppe_detect import (PERSON_MODEL, PPE_MODEL, ROOT, NXDetector, PersonTracker, PPEChecker, letterbox,
                        load_config, result_json)

SAMPLES = ROOT / "samples" / "commons"
CREW = SAMPLES / "Ground_crew_at_Turbine_No_23_on_Scout_Mo.jpg"


@unittest.skipUnless(PPE_MODEL.exists() and PERSON_MODEL.exists(), "needs models/")
class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ppe = NXDetector(PPE_MODEL)

    def test_interface(self):
        self.assertEqual(self.ppe.size, 640)
        self.assertEqual(self.ppe.classes[3], "Hard_Hat")
        self.assertEqual(len(self.ppe.classes), 7)
        self.assertEqual(NXDetector(PERSON_MODEL).size, 640)

    @unittest.skipUnless(CREW.exists(), "needs samples/commons/")
    def test_raw_0_255_rgb_and_floor(self):
        img = cv2.imread(str(CREW))
        lb, _ = letterbox(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 640)
        out = self.ppe.detect(lb, 0.5)
        self.assertGreaterEqual(len(out), 10)
        self.assertGreaterEqual(float(out[:, 4].min()), 0.5)          # nms_sensitivity- = score floor
        self.assertGreater(len(self.ppe.detect(lb, 0.2)), len(out))
        x = (lb.astype(np.float32) / 255).transpose(2, 0, 1)[None]    # 0-1 scaling finds nothing
        o = self.ppe.sess.run(None, {"image-": x, "nms_sensitivity-": np.array([0.5], np.float32),
                                     "mask-": np.ones((640, 640), bool)})[0]
        self.assertEqual(len(o), 0)

    @unittest.skipUnless(CREW.exists(), "needs samples/commons/")
    def test_crew_photo_all_wearing_hat_and_vest(self):
        cfg = load_config(ROOT / "does_not_exist.json")      # defaults, not the local settings
        res = PPEChecker(cfg).check(cv2.imread(str(CREW)))
        self.assertEqual(res["counts"]["people"], 6)
        self.assertEqual(res["counts"]["ok"], 6)
        json.dumps(result_json(res))        # numpy floats would fail here

    @unittest.skipUnless(CREW.exists(), "needs samples/commons/")
    def test_tracker_events_are_json(self):
        cfg = load_config(ROOT / "does_not_exist.json")
        cfg["required"] = ["Ear_Muffs"]                       # nobody in the photo wears them
        checker, tr = PPEChecker(cfg), PersonTracker(min_votes=2)
        img = cv2.imread(str(CREW))
        evs = []
        for i in range(3):
            evs += tr.update(checker.check(img)["people"], i * 0.5)
        self.assertEqual(len(evs), 6)                         # one per worker, not per frame
        json.dumps(evs)


if __name__ == "__main__":
    unittest.main()
