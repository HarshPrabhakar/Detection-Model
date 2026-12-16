import unittest

import torch

from detector import ANCHORS, Detector, SIZES, decode, loss


class DetectorTests(unittest.TestCase):
    def test_shapes(self):
        model = Detector().eval()
        with torch.no_grad():
            for size in SIZES.values():
                output = model(torch.zeros(1, 3, size, size))
                self.assertEqual(output.shape, (1, len(ANCHORS), size//16, size//16, 9))

    def test_empty_and_positive_loss(self):
        pred = torch.zeros(2, len(ANCHORS), 16, 16, 9, requires_grad=True)
        target = torch.zeros(2, 5)
        self.assertTrue(loss(pred, target).isfinite())
        target[0] = torch.tensor([.3, .8, .1, .05, 2])
        loss(pred, target).backward()
        self.assertTrue(pred.grad.isfinite().all())

    def test_grid_and_class(self):
        pred = torch.zeros(len(ANCHORS), 4, 4, 9)
        self.assertEqual(len(decode(pred, .3)[0]), 0)
        pred[0, 1, 2, [4, 7]] = 10
        boxes, scores, classes = decode(pred, .3)
        self.assertEqual(classes.tolist(), [2])
        self.assertGreater(scores.item(), .99)
        center = (boxes[0, :2] + boxes[0, 2:])/2
        torch.testing.assert_close(center, torch.tensor([.625, .375]))
