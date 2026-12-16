"""Numbered local checkpoints. A manifest publishes a whole run atomically."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from aerial.paths import ROOT, RUN


def history(directory):
    if not directory.is_dir():
        return []
    return sorted((p for p in directory.iterdir()
                   if p.name.startswith("v") and p.name[1:].isdigit() and p.is_dir()),
                  key=lambda p: int(p.name[1:]), reverse=True)


def latest(sensor, root=ROOT):
    if sensor not in ("V", "IR"):
        raise ValueError(sensor)
    runs = root / "runs"
    name = f"{sensor}.pt"
    for folder in history(runs / "versions"):
        if (folder / "manifest.json").is_file() and (folder / name).is_file():
            return folder / name
    candidates = [runs / "video" / name]
    if sensor == "V":
        candidates.extend([runs / "V_drone_combined.pt", runs / "V_drone_images.pt"])
    candidates.append(runs / name)
    return next((p for p in candidates if p.is_file()), root / "models" / name)


def describe(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def check_alias(path):
    if path is not None and (path.exists() or path.is_symlink()):
        raise FileExistsError(f"Output already exists: {path}. Omit the output option for automatic versioning.")


class Version:
    def __init__(self, kind, sources, settings, directory=RUN / "versions"):
        directory.mkdir(parents=True, exist_ok=True)
        previous = history(directory)
        number = int(previous[0].name[1:]) + 1 if previous else 1
        while True:
            self.folder = directory / f"v{number:04d}"
            try:
                self.folder.mkdir()
                break
            except FileExistsError:
                number += 1
        self.metadata = dict(version=self.folder.name, kind=kind, settings=settings,
                             created=datetime.now(timezone.utc).isoformat(),
                             sources={s: describe(p) for s, p in sources.items()})
        print(f"Model version  {self.folder}", flush=True)

    def path(self, sensor):
        return self.folder / f"{sensor}.pt"

    def publish(self, aliases=None):
        import torch
        results = {}
        for sensor in self.metadata["sources"]:
            checkpoint = torch.load(self.path(sensor), map_location="cpu", weights_only=True)
            if checkpoint["sensor"] != sensor or not checkpoint["state"]:
                raise ValueError(f"Invalid checkpoint for {sensor}")
            results[sensor] = {k: checkpoint[k] for k in
                               ("threshold", "epoch", "validation_loss", "macro_f1")
                               if k in checkpoint}
        temp = self.folder / "manifest.tmp"
        with temp.open("x") as stream:
            json.dump(dict(self.metadata, results=results), stream, indent=2, default=str)
            stream.write("\n")
        temp.rename(self.folder / "manifest.json")
        for sensor, alias in (aliases or {}).items():
            if alias is not None:
                alias.parent.mkdir(parents=True, exist_ok=True)
                alias.symlink_to(os.path.relpath(self.path(sensor), alias.parent))


if __name__ == "__main__":
    for folder in history(RUN / "versions"):
        manifest = folder / "manifest.json"
        if not manifest.exists():
            print(folder.name, "incomplete")
            continue
        data = json.loads(manifest.read_text())
        print(folder.name, data["kind"], data["created"], ", ".join(data["results"]))
    for sensor in ("V", "IR"):
        print(sensor, "active", latest(sensor))
