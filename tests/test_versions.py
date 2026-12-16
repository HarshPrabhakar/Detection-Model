import json
from pathlib import Path
import tempfile
import unittest

import torch

from aerial.versions import Version, latest


class VersionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / "runs/versions"

    def reserve(self, *sensors):
        return Version("test", {s: latest(s, self.root) for s in sensors},
                       {"epochs": 2}, self.directory)

    def save(self, version, sensor):
        torch.save(dict(sensor=sensor, state={"weight": torch.ones(1)}, epoch=2,
                        threshold=.45), version.path(sensor))

    def test_partial_run_and_sensor_history(self):
        pair = self.reserve("V", "IR")
        self.save(pair, "V")
        with self.assertRaises(FileNotFoundError):
            pair.publish()
        self.assertEqual(latest("V", self.root), self.root / "models/V.pt")
        self.save(pair, "IR")
        pair.publish()
        before = pair.path("V").read_bytes()
        image = self.reserve("V")
        self.assertEqual(image.folder.name, "v0002")
        self.save(image, "V")
        link = self.root / "custom/output.pt"
        image.publish({"V": link})
        data = json.loads((image.folder / "manifest.json").read_text())
        self.assertEqual(data["sources"]["V"], str(pair.path("V")))
        self.assertEqual(data["results"]["V"]["threshold"], .45)
        self.assertEqual(link.resolve(), latest("V", self.root))
        self.assertEqual(latest("IR", self.root), pair.path("IR"))
        self.assertEqual(pair.path("V").read_bytes(), before)

    def test_unfinished_numbers_are_never_reused(self):
        first = self.reserve("V")
        second = self.reserve("V")
        self.assertNotEqual(first.folder, second.folder)
        self.save(second, "V")
        second.publish()
        self.save(first, "V")
        first.publish()
        self.assertEqual(latest("V", self.root), second.path("V"))
