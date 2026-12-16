"""Fine-tune independent visible and infrared detectors on annotated video frames."""
import argparse
import random
from pathlib import Path
from time import monotonic

import torch

from aerial.paths import ROOT, RUN, VIDEOS
from detector import CLASSES, Detector, samples, train
from aerial.training_display import duration, log

SENSORS = ("V", "IR")


def starting_weights(sensor):
    candidates = [RUN / f"{sensor}.pt", ROOT / "models" / f"{sensor}.pt"]
    if sensor == "V":
        candidates.insert(0, RUN / "V_drone_combined.pt")
    return next((path for path in candidates if path.is_file()), candidates[-1])


def check_frames(sensor, stride):
    for validation in (False, True):
        step = 60 if validation else stride
        count = 0
        classes = set()
        for _, target in samples(sensor, None, step, validation):
            count += 1
            if target[2] > 0:
                classes.add(CLASSES[int(target[4])])
        phase = "Validation" if validation else "Training"
        log(f"{phase}  |  {count:,} frames  |  {len(classes)} classes  |  stride {step}")
        if not classes:
            raise ValueError(f"No labeled {sensor} frames for {phase}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Verify checkpoints and sampled frames without training or writing files")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs per sensor")
    parser.add_argument("--stride", type=int, default=30, help="Sample every Nth training frame")
    parser.add_argument("--output-dir", type=Path, default=RUN / "video")
    args = parser.parse_args()
    if min(args.stride, args.epochs) < 1:
        parser.error("Epochs and stride must be positive")
    started = monotonic()
    torch.set_num_threads(4)
    jobs = []
    for sensor in SENSORS:
        folder = VIDEOS / f"Video_{sensor}"
        clips = sorted(folder.glob(f"{sensor}_*.mp4"))
        if not clips:
            parser.error(f"No clips in {folder}")
        for clip in clips:
            if not clip.with_name(clip.stem + "_LABELS.mat").is_file():
                parser.error(f"Missing annotations for {clip}")
        source = starting_weights(sensor)
        output = args.output_dir / f"{sensor}.pt"
        if not args.check and (output.exists() or output.is_symlink()):
            parser.error(f"{output} already exists. Choose a new --output-dir.")
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        if checkpoint["sensor"] != sensor:
            parser.error(f"Expected {sensor} weights in {source}")
        model = Detector()
        model.load_state_dict(checkpoint["state"])
        log(f"{folder}  |  {len(clips)} clips  |  {source}", "1;36")
        jobs.append((sensor, model, output))

    if not args.check:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
    for sensor, model, output in jobs:
        if args.check:
            log(f"Checking {sensor} frames and labels")
            check_frames(sensor, args.stride)
            continue
        random.seed(42)
        torch.manual_seed(42)
        log(f"Fine-tuning {sensor} on {device}  |  {output}", "1;36")
        config = argparse.Namespace(sensor=sensor, weights=output, limit=None,
                                    stride=args.stride, epochs=args.epochs)
        train(config, device, model=model, lr=.0001)
        model.cpu()
    action = "Checks complete" if args.check else "Training complete"
    log(f"{action}  |  {duration(monotonic()-started)}", "1;32")


if __name__ == "__main__":
    main()
