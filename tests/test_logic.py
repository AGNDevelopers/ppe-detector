"""Pure logic: no models needed."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ppe_detect import (Det, Person, PersonTracker, assign_items, dedupe_people, judge, letterbox, merge_dets, zoom_regions,
                        load_config, parse_classes, save_config, visible_parts, zone_mask, MODEL_SETTINGS, PPE_MODEL, ROOT,
                        draw, found_counts, text_colour, COLORS)


def person(x1, y1, x2, y2, s=0.8):
    return Person((x1, y1, x2, y2), s)


class Geometry(unittest.TestCase):
    def test_parse_classes(self):
        name = "bboxes-format:xyxysc;0:Boots;1:Ear_Muffs;3:Hard_Hat"
        self.assertEqual(parse_classes(name), {0: "Boots", 1: "Ear_Muffs", 3: "Hard_Hat"})

    def test_letterbox_keeps_aspect_and_pads_bottom_right(self):
        img = np.zeros((300, 600, 3), np.uint8)
        out, r = letterbox(img, 640)
        self.assertEqual(out.shape, (640, 640, 3))
        self.assertAlmostEqual(r, 640 / 600)
        self.assertEqual(int(out[639, 0, 0]), 114)   # padding below the picture
        self.assertEqual(int(out[0, 0, 0]), 0)

    def test_zone_mask_in_model_space(self):
        m = zone_mask([[0, 0], [0.5, 0], [0.5, 1], [0, 1]], 1280, 640, 640, 0.5)
        self.assertTrue(m[100, 100])
        self.assertFalse(m[100, 400])     # right half of the picture
        self.assertFalse(m[400, 100])     # letterbox padding below the picture

    def test_visible_parts(self):
        self.assertEqual(visible_parts((10, 10, 50, 100), 200, 200), {"head", "body", "feet"})
        self.assertEqual(visible_parts((10, 0, 50, 200), 200, 200), {"body"})


class Zoom(unittest.TestCase):
    def test_people_mode_only_small_workers(self):
        # 1920 px wide picture -> model scale 1/3; 300 px tall = 100 px for the model (small)
        small, big = (100, 100, 200, 400), (1000, 100, 1400, 1000)
        regs = zoom_regions("people", 1920, 1080, [small, big], 640, below_px=200)
        self.assertEqual(len(regs), 1)
        x0, y0, x1, y1 = regs[0]
        self.assertTrue(x0 <= 100 and y0 <= 100 and x1 >= 200 and y1 >= 400)
        self.assertEqual(zoom_regions("off", 1920, 1080, [small], 640), [])
        self.assertEqual(len(zoom_regions("tiles", 1920, 1080, [], 640)), 4)

    def test_people_mode_merges_neighbours_and_caps(self):
        group = [(100 + 30 * i, 100, 160 + 30 * i, 300) for i in range(3)]
        self.assertEqual(len(zoom_regions("people", 1920, 1080, group, 640)), 1)
        spread = [(100 + 250 * i, 100, 160 + 250 * i, 300) for i in range(7)]
        self.assertEqual(len(zoom_regions("people", 1920, 1080, spread, 640, max_crops=6)), 6)

    def test_merge_dets(self):
        dets = [Det("Hard_Hat", 0.9, (0, 0, 20, 20)), Det("Hard_Hat", 0.6, (1, 1, 21, 21)),   # duplicate
                Det("Hard_Hat", 0.5, (0, 0, 10, 20)),                                           # cut-off part
                Det("Reflective_Vest", 0.7, (0, 0, 20, 20)),                                    # other class
                Det("Hard_Hat", 0.8, (100, 0, 120, 20))]
        self.assertEqual([(d.cls, d.score) for d in merge_dets(dets)],
                         [("Hard_Hat", 0.9), ("Hard_Hat", 0.8), ("Reflective_Vest", 0.7)])


class Assignment(unittest.TestCase):
    def test_items_go_to_the_right_body_part(self):
        a, b = person(0, 100, 100, 400), person(300, 100, 400, 400)
        items = [Det("Hard_Hat", 0.9, (20, 90, 80, 130)),         # a's head
                 Det("Reflective_Vest", 0.8, (310, 180, 390, 280)),  # b's torso
                 Det("Boots", 0.7, (20, 370, 80, 400)),            # a's feet
                 Det("Hard_Hat", 0.6, (40, 330, 70, 360))]         # a hat lying at a's feet
        loose = assign_items([a, b], items)
        self.assertEqual(set(a.items), {"Hard_Hat", "Boots"})
        self.assertEqual(a.items["Hard_Hat"].score, 0.9)
        self.assertEqual(set(b.items), {"Reflective_Vest"})
        self.assertEqual([d.cls for d in loose], ["Hard_Hat"])

    def test_overlapping_people_hat_goes_to_nearest_head(self):
        front, back = person(100, 150, 200, 450), person(150, 100, 250, 400)
        hat = Det("Hard_Hat", 0.9, (185, 90, 225, 120))   # above the back person's centre
        assign_items([front, back], [hat])
        self.assertIn("Hard_Hat", back.items)
        self.assertNotIn("Hard_Hat", front.items)

    def test_dedupe_people(self):
        ps = dedupe_people([person(0, 0, 100, 300, 0.9), person(2, 3, 101, 298, 0.6), person(300, 0, 400, 300)])
        self.assertEqual(len(ps), 2)


class Judging(unittest.TestCase):
    REQ = ["Hard_Hat", "Reflective_Vest", "Boots"]

    def test_ok_and_missing(self):
        p = person(100, 100, 200, 400)
        p.items = {"Hard_Hat": None, "Reflective_Vest": None, "Boots": None}
        judge(p, self.REQ, 1000, 1000, 90)
        self.assertEqual(p.status, "ok")
        p.items = {"Reflective_Vest": None, "Boots": None}
        judge(p, self.REQ, 1000, 1000, 90)
        self.assertEqual((p.status, p.missing), ("missing", ["Hard_Hat"]))

    def test_feet_out_of_picture_is_not_missing_boots(self):
        p = person(100, 100, 200, 1000)
        p.items = {"Hard_Hat": None, "Reflective_Vest": None}
        judge(p, self.REQ, 1000, 1000, 90)
        self.assertEqual((p.status, p.missing, p.unseen), ("unclear", [], ["Boots"]))

    def test_too_small_measured_in_model_frame(self):
        p = person(100, 100, 150, 260)       # 160 px tall in a 1920 px picture
        judge(p, ["Hard_Hat"], 1920, 1080, 90, scale=640 / 1920)   # = 53 px for the model
        self.assertEqual(p.status, "unclear")
        judge(p, ["Hard_Hat"], 1920, 1080, 90, scale=1.0)
        self.assertEqual(p.status, "missing")


class Tracking(unittest.TestCase):
    def frame(self, missing, x=100):
        p = person(x, 100, x + 100, 400)
        p.status = "missing" if missing else "ok"
        p.missing = list(missing)
        return [p]

    def test_one_event_after_votes_then_quiet(self):
        tr = PersonTracker(window=6, min_votes=3, ttl=60)
        evs = []
        for i in range(10):
            evs += tr.update(self.frame(["Hard_Hat"], x=100 + i * 5), i * 0.5)
        self.assertEqual(len(evs), 1)
        self.assertEqual((evs[0]["missing"], evs[0]["votes"]), ("Hard_Hat", 3))

    def test_flicker_below_votes_does_not_alert(self):
        tr = PersonTracker(window=6, min_votes=3)
        evs = []
        for i, m in enumerate([["Hard_Hat"], [], [], ["Hard_Hat"], [], []]):
            evs += tr.update(self.frame(m), i * 0.5)
        self.assertEqual(evs, [])

    def test_track_expires(self):
        tr = PersonTracker(max_age=1.0)
        tr.update(self.frame([]), 0)
        tr.update(self.frame([], x=600), 5)
        self.assertEqual(len(tr.tracks), 1)

    def test_worker_back_under_a_new_track_is_not_alerted_again(self):
        tr = PersonTracker(window=6, min_votes=3, max_age=1.0, ttl=60)
        evs = []
        for t in (0, 0.5, 1.0):                         # alert
            evs += tr.update(self.frame(["Hard_Hat"]), t)
        for t in (5, 5.5, 6.0):                         # out of view > max_age, back at the same spot
            evs += tr.update(self.frame(["Hard_Hat"], x=110), t)
        self.assertEqual(len(evs), 1)
        self.assertEqual(len({p.track for p in self.frame([])} | set(tr.tracks)), 2)   # it is a new track
        for t in (8, 8.5, 9.0):                         # a different item at that spot still alerts
            evs += tr.update(self.frame(["Reflective_Vest"], x=110), t)
        self.assertEqual([e["missing"] for e in evs], ["Hard_Hat", "Reflective_Vest"])
        for t in (10, 10.5, 11.0):                      # someone elsewhere without a hat still alerts
            evs += tr.update(self.frame(["Hard_Hat"], x=900), t)
        self.assertEqual(len(evs), 3)
        for t in (70, 70.5, 71.0):                      # after ttl the first spot alerts again
            evs += tr.update(self.frame(["Hard_Hat"], x=100), t)
        self.assertEqual(len(evs), 4)

    def test_neighbours_each_get_their_alert(self):
        """Workers shoulder to shoulder (centres one box width apart) are different people."""
        tr = PersonTracker(window=6, min_votes=3)
        evs = []
        for t in (0, 0.5, 1.0):
            people = []
            for x in (100, 200, 300):
                people += self.frame(["Hard_Hat"], x=x)
            evs += tr.update(people, t)
        self.assertEqual(len(evs), 3)


class Sightings(unittest.TestCase):
    """Video / cameras log each person once, when they leave the view, with the equipment seen on them."""

    def seen(self, items, x=100):
        p = person(x, 100, x + 100, 400)
        p.items = {k: Det(k, 0.9, (x, 100, x + 50, 130)) for k in items}
        return [p]

    def test_person_logged_when_they_leave_with_steady_items(self):
        tr = PersonTracker(max_age=1.0)
        # hard hat in every check, vest in 1 of 6 (a stray box): only the hat counts
        for i in range(6):
            tr.update(self.seen(["Hard_Hat"] + (["Reflective_Vest"] if i == 2 else [])), i * 0.5)
        self.assertEqual(tr.take_ended(), [])          # still in view
        tr.update([], 10)
        (g,) = tr.take_ended()
        self.assertEqual((g["items"], g["checks"], g["first_seen"], g["last_seen"]), (["Hard_Hat"], 6, 0, 2.5))
        self.assertEqual(tr.take_ended(), [])          # taken once

    def test_one_frame_person_is_not_logged_and_flush_ends_everyone(self):
        tr = PersonTracker(max_age=1.0)
        tr.update(self.seen([]), 0)
        tr.update([], 5)
        self.assertEqual(tr.take_ended(), [])          # seen in one check only: likely a false detection
        for t in (6, 6.5):
            tr.update(self.seen(["Reflective_Vest"], x=500), t)
        (g,) = tr.flush()                              # video ended with them in view
        self.assertEqual(g["items"], ["Reflective_Vest"])
        self.assertEqual(tr.tracks, {})

    def test_alerted_items_are_on_the_sighting(self):
        tr = PersonTracker(window=6, min_votes=3, max_age=1.0)
        for t in (0, 0.5, 1.0):
            p = self.seen([])
            p[0].status, p[0].missing = "missing", ["Hard_Hat"]
            tr.update(p, t)
        self.assertEqual(tr.flush()[0]["alerted"], ["Hard_Hat"])


class Numbers(unittest.TestCase):
    """People are numbered 1, 2, 3 in the order they appear; a one-frame false detection gets no number."""

    def test_numbers_in_order_and_false_detections_skip(self):
        tr = PersonTracker(max_age=1.0)
        ghost = person(600, 100, 650, 200)
        a = person(100, 100, 200, 400)
        tr.update([a, ghost], 0)
        self.assertEqual((a.number, ghost.number), (None, None))          # not confirmed yet
        tr.update([person(100, 100, 200, 400)], 0.5)                      # the ghost is gone
        b = person(300, 100, 400, 400)
        tr.update([person(102, 100, 202, 400), b], 1.0)
        tr.update([person(104, 100, 204, 400), b2 := person(301, 100, 401, 400)], 1.5)
        self.assertEqual(b2.number, 2)                                    # not 3: the ghost burned nothing
        self.assertEqual(tr.flush()[0]["number"], 1)


class Drawing(unittest.TestCase):
    def test_every_detection_is_labelled_in_its_colour(self):
        img = np.zeros((300, 400, 3), np.uint8)
        p = person(50, 40, 150, 260)
        hat = Det("Hard_Hat", 0.87, (70, 40, 120, 70))
        out = draw(img, {"people": [p], "items": [hat]})
        hat_px = (out == np.array(COLORS["Hard_Hat"], np.uint8)).all(axis=2)
        self.assertGreater(hat_px[:40].sum(), 100)     # the "Hard hat 87%" tag above the hat box
        person_px = (out == np.array(COLORS["person"], np.uint8)).all(axis=2)
        self.assertGreater(person_px[262:].sum(), 100)  # the "Person" tag under the person box
        p.status, p.missing = "missing", ["Hard_Hat"]
        out = draw(img, {"people": [p], "items": []})
        self.assertGreater((out == np.array(COLORS["missing"], np.uint8)).all(axis=2).sum(), 100)

    def test_tag_stays_inside_the_picture(self):
        img = np.zeros((100, 100, 3), np.uint8)
        out = draw(img, {"people": [person(80, 0, 100, 100)], "items": [Det("Gloves", 0.5, (90, 0, 100, 5))]})
        self.assertEqual(out.shape, img.shape)

    def test_text_colour_and_counts(self):
        self.assertEqual(text_colour(COLORS["Hard_Hat"]), (20, 20, 20))      # black on yellow
        self.assertEqual(text_colour(COLORS["missing"]), (255, 255, 255))    # white on red
        items = [Det("Hard_Hat", 0.9, (0, 0, 1, 1)), Det("Hard_Hat", 0.9, (0, 0, 1, 1)), Det("Gloves", 0.9, (0, 0, 1, 1))]
        self.assertEqual(found_counts([person(0, 0, 1, 1)], items), {"Person": 1, "Hard_Hat": 2, "Gloves": 1})
        self.assertEqual(found_counts([], []), {})


class Config(unittest.TestCase):
    def test_round_trip_and_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text(json.dumps({"required": ["Hard_Hat", "Nonsense"], "thresholds": {"Gloves": 0.7},
                                     "ppe_model": "models/FINAL_NX_PPE_MODEL_PERFECT.onnx"}))
            cfg = load_config(p)
            self.assertEqual(cfg["required"], ["Hard_Hat"])
            self.assertEqual(cfg["thresholds"]["Gloves"], 0.7)
            self.assertEqual(cfg["thresholds"]["Boots"], 0.5)          # NX model's own default
            save_config(cfg, p)
            self.assertEqual(load_config(p), cfg)

    def test_model_settings_layering(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            # the chosen model's own thresholds apply, the file's override them
            p.write_text(json.dumps({"ppe_model": "models/ppe_v1.onnx", "thresholds": {"Gloves": 0.7}}))
            cfg = load_config(p)
            self.assertEqual(cfg["thresholds"]["Hard_Hat"], MODEL_SETTINGS["ppe_v1.onnx"]["thresholds"]["Hard_Hat"])
            self.assertEqual(cfg["thresholds"]["Gloves"], 0.7)
            self.assertEqual(cfg["person_threshold"], MODEL_SETTINGS["ppe_v1.onnx"]["person_threshold"])
            # another model on the command line: the file's thresholds were for v1, so they are dropped
            cfg = load_config(p, model="models/FINAL_NX_PPE_MODEL_PERFECT.onnx")
            self.assertEqual(cfg["ppe_model"], "models/FINAL_NX_PPE_MODEL_PERFECT.onnx")
            self.assertEqual(cfg["thresholds"]["Gloves"], 0.5)
            self.assertEqual(cfg["person_threshold"], 0.45)
            # no model in the file: the app default (v1 when present, else NX)
            p.write_text("{}")
            self.assertEqual(load_config(p)["ppe_model"], PPE_MODEL.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    unittest.main()
