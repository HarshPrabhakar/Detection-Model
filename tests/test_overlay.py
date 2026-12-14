import unittest
import numpy as np
from hda.overlay import draw, intersects


class Overlay(unittest.TestCase):
    def test_nested_and_edge_labels(self):
        for bg in (0, 255):
            canvas = np.full((392, 611, 3), bg, dtype=np.uint8)
            items = [{"label": name, "score": .54, "xyxy": box}
                     for name, box in [("DRONE", [37,106,91,146]),
                                       ("DRONE", [41,110,87,140]),
                                       ("AIRPLANE", [470,0,605,195]),
                                       ("HELICOPTER", [484,3,589,180])]]
            labels = draw(canvas, items)
            self.assertEqual(len(labels), 4)
            for i, rect in enumerate(labels):
                self.assertFalse(any(intersects(rect, b) for b in labels[:i]))
                self.assertFalse(any(intersects(rect, d["xyxy"]) for d in items))
