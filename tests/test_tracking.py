import unittest

from detector import CLASSES
from aerial.tracking import ReviewIDs


def detection(x, label="DRONE"):
    return {"class": label, "box": [x, 15, x+12, 27]}


class TrackingTests(unittest.TestCase):
    def test_motion_across_empty_and_skipped_frames(self):
        for label in CLASSES:
            with self.subTest(label=label):
                ids = ReviewIDs()
                ids.assign(0, [detection(0, label)])
                ids.assign(1, [detection(9, label)])
                empty = []
                ids.assign(2, empty)
                self.assertEqual(empty, [])
                row = detection(72, label)
                ids.assign(8, [row])
                self.assertEqual(row["id"], 1)

    def test_crossing_and_reordered_detections(self):
        ids = ReviewIDs()
        ids.assign(0, [detection(0), detection(60)])
        ids.assign(1, [detection(10), detection(50)])
        ids.assign(2, [detection(20), detection(40)])
        rows = [detection(20), detection(40)]
        ids.assign(4, rows)
        self.assertEqual([r["id"] for r in rows], [2, 1])

    def test_expiration_and_class_isolation(self):
        ids = ReviewIDs()
        ids.assign(0, [detection(0)])
        bird = detection(0, "BIRD")
        ids.assign(1, [bird])
        drone = detection(0)
        ids.assign(16, [drone])
        self.assertEqual((bird["id"], drone["id"]), (2, 1))
        ids.assign(33, [drone])
        self.assertEqual(drone["id"], 3)

    def test_distant_object_does_not_take_id(self):
        ids = ReviewIDs()
        ids.assign(0, [detection(0)])
        other = detection(400)
        ids.assign(2, [other])
        self.assertEqual(other["id"], 2)
