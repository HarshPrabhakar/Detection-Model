import unittest
import numpy as np
import torch

from detector import CLASSES, Detector, decode, inference_model
from aerial.metrics import counts
from aerial.infrared import render_ir
from aerial.overlay import draw, intersects


class MergeTests(unittest.TestCase):
    def test_duplicate_and_wrong_class(self):
        box = torch.tensor([[.25, .25, .75, .75]])
        result = (box.repeat(3,1), torch.ones(3), torch.tensor([1,1,2]))
        target = torch.tensor([.5,.5,.5,.5,1])
        stats = counts(result, target, CLASSES)
        self.assertEqual(stats.tolist(), [[0,0,0],[1,1,0],[0,1,0],[0,0,0]])
        self.assertEqual(counts(result, target*0, CLASSES).sum(0).tolist(), [0,3,0])

    def test_cross_class_suppression(self):
        pred = torch.zeros(4,4,4,9)
        pred[0,1,1,[4,5]] = 10
        pred[1,1,1,[4,6]] = 9
        pred[1,1,1,2:4] = torch.log(.035/torch.tensor([.09,.065]))
        self.assertEqual(decode(pred,.3,legacy=True)[2].tolist(), [0,1])
        self.assertEqual(decode(pred,.3)[2].tolist(), [0])

    def test_thermal_contrast(self):
        gray = np.array([[5100,5101]], dtype=np.uint16)
        self.assertEqual(render_ir(gray).tolist(), [[[0]*3,[255]*3]])
        self.assertFalse(render_ir(gray[:, :1]).any())

    def test_labels_do_not_overlap(self):
        image = np.zeros((240,320,3), np.uint8)
        labels = draw(image, [dict(xyxy=[80,100,120,130],label=c,score=.8)
                              for c in CLASSES[:2]])
        self.assertEqual(len(labels),2)
        self.assertFalse(intersects(*labels))

    def test_fused_model(self):
        original = Detector().eval()
        fused = inference_model(dict(state=original.state_dict()), "cpu")
        x = torch.randn(1,3,128,128)
        with torch.no_grad():
            torch.testing.assert_close(fused(x), original(x), atol=1e-5, rtol=1e-4)
