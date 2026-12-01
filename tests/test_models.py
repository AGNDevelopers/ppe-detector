"""Real models: pins the facts found on 2026-12-01 (NX model) and the v1 model's behaviour."""
import json
import unittest

import cv2
import numpy as np

from ppe_detect import (MODEL_SETTINGS, NX_PPE_MODEL, PERSON_MODEL, PPE_MODEL, ROOT, V1_PPE_MODEL, NXDetector,
                        PersonTracker, PPEChecker, YOLODetector, letterbox, load_config, load_detector, result_json)

SAMPLES = ROOT / "samples" / "commons"
CREW = SAMPLES / "Ground_crew_at_Turbine_No_23_on_Scout_Mo.jpg"
BULIDERS = SAMPLES / "Buliders.jpg"
NO_FILE = ROOT / "does_not_exist.json"      # built-in defaults, not the local settings


@unittest.skipUnless(NX_PPE_MODEL.exists() and PERSON_MODEL.exists(), "needs models/")
class NXModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ppe = NXDetector(NX_PPE_MODEL)

    def nx_cfg(self):
        return load_config(NO_FILE, model=NX_PPE_MODEL)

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
    def test_crew_photo_nx(self):
        cfg = self.nx_cfg()
        self.assertEqual(cfg["person_threshold"], 0.45)
        checker = PPEChecker(cfg)
        self.assertIsNotNone(checker.person)                  # NX model has no Person class
        res = checker.check(cv2.imread(str(CREW)))
        self.assertEqual(res["counts"]["people"], 6)
        # NX marks all 6 OK, although worker 4 wears no hi-vis vest (v1 catches it, below)
        self.assertEqual(res["counts"]["ok"], 6)
        json.dumps(result_json(res))                          # numpy floats would fail here

    @unittest.skipUnless(CREW.exists(), "needs samples/commons/")
    def test_tracker_events_are_json(self):
        cfg = self.nx_cfg()
        cfg["required"] = ["Ear_Muffs"]                       # nobody in the photo wears them
        checker, tr = PPEChecker(cfg), PersonTracker(min_votes=2)
        img = cv2.imread(str(CREW))
        evs = []
        for i in range(3):
            evs += tr.update(checker.check(img)["people"], i * 0.5)
        self.assertEqual(len(evs), 6)                         # one per worker, not per frame
        json.dumps(evs)


@unittest.skipUnless(V1_PPE_MODEL.exists(), "needs models/ppe_v1.onnx")
class V1Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(NO_FILE)
        cls.checker = PPEChecker(cls.cfg)

    def test_is_the_default_with_its_own_thresholds(self):
        self.assertEqual(PPE_MODEL, V1_PPE_MODEL)
        self.assertEqual(self.cfg["ppe_model"], "models/ppe_v1.onnx")
        self.assertEqual(self.cfg["thresholds"]["Hard_Hat"], MODEL_SETTINGS["ppe_v1.onnx"]["thresholds"]["Hard_Hat"])
        self.assertEqual(self.cfg["person_threshold"], 0.35)
        d = load_detector(V1_PPE_MODEL)
        self.assertIsInstance(d, YOLODetector)
        self.assertIn("Person", d.classes.values())
        self.assertTrue(self.checker.people_from_ppe)         # one model finds workers and gear
        self.assertIsNone(self.checker.person)

    @unittest.skipUnless(CREW.exists(), "needs samples/commons/")
    def test_crew_photo_catches_the_worker_without_a_vest(self):
        res = self.checker.check(cv2.imread(str(CREW)))
        self.assertEqual(res["counts"]["people"], 6)
        missing = [p for p in res["people"] if p.status == "missing"]
        self.assertEqual([p.missing for p in missing], [["Reflective_Vest"]])

    @unittest.skipUnless(CREW.exists(), "needs samples/commons/")
    def test_items_the_model_cannot_see_are_not_required(self):
        """v1 has no Ear_Muffs class: requiring them must not flag every worker."""
        self.assertNotIn("Ear_Muffs", self.checker.supported_items())
        res = self.checker.check(cv2.imread(str(CREW)), required=["Ear_Muffs"])
        self.assertEqual(res["required"], [])
        self.assertEqual(res["counts"]["missing"], 0)

    @unittest.skipUnless(BULIDERS.exists(), "needs samples/commons/")
    def test_bent_over_worker_white_hat_found(self):
        """The case that started the retraining: NX read this hat as 'gloves' (0.40)."""
        res = self.checker.check(cv2.imread(str(BULIDERS)))
        hats = [(p.status, p.items["Hard_Hat"]) for p in res["people"] if "Hard_Hat" in p.items]
        front = [(st, d) for st, d in hats if 540 <= d.box[0] <= 640 and 380 <= d.box[1] <= 460]
        self.assertEqual(len(front), 1)
        self.assertEqual(front[0][0], "ok")
        self.assertGreaterEqual(front[0][1].score, 0.8)


if __name__ == "__main__":
    unittest.main()
