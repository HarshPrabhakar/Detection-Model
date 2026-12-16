import json
from pathlib import Path
import tempfile
import unittest

import torch

from aerial.versions import Version, history, latest


class VersionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / "models/versions"

    def reserve(self, *sensors):
        return Version("test", {s: latest(s, self.root) for s in sensors},
                       {"epochs": 2}, root=self.root)

    def test_upgrade_keeps_numbering_and_sensor_fallback(self):
        legacy = self.root / "runs/versions/v0006"
        legacy.mkdir(parents=True)
        (legacy / "IR.pt").touch()
        (legacy / "manifest.json").write_text("{}")
        image = self.reserve("V")
        self.assertEqual(image.folder, self.directory / "v0007")
        self.save(image, "V")
        image.publish()
        self.assertEqual(latest("IR", self.root), legacy / "IR.pt")
        self.assertEqual(latest("V", self.root), image.path("V"))

    def test_compatibility_link_does_not_duplicate_history(self):
        image = self.reserve("V")
        (self.root / "runs").mkdir()
        (self.root / "runs/versions").symlink_to(self.directory)
        self.assertEqual(history(self.root), [image.folder])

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
