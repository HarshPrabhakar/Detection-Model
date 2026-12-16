"""Fine-tune the visible detector on YOLO and Pascal VOC drone images."""
import argparse
import hashlib
import math
import random
import xml.etree.ElementTree as ET
from datetime import datetime
from itertools import batched
from pathlib import Path
from time import monotonic

import cv2
import torch

from aerial.training_display import Progress, duration, log, style
from aerial.paths import IMAGES
from aerial.versions import Version, check_alias, latest
from detector import CLASSES, SIZES, Detector, loss, transform

DATA = IMAGES / "yolo"
EXTRA = IMAGES / "test"
DRONE = CLASSES.index("DRONE")

def yolo_boxes(path):
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        label, x, y, w, h = map(float, line.split())
        if label != 0 or not all(map(math.isfinite, (x, y, w, h))):
            raise ValueError(f"Invalid drone label in {path}:{number}")
        yield x-w/2, y-h/2, x+w/2, y+h/2


def voc_boxes(path):
    root = ET.parse(path).getroot()
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))
    if min(width, height) <= 0:
        raise ValueError(f"Invalid image size in {path}")
    for obj in root.findall("object"):
        if obj.findtext("name", "").strip().lower() not in {"uav", "drone"}:
            raise ValueError(f"Unexpected class in {path}")
        # Pascal VOC uses one-based inclusive corners.
        x, y, xmax, ymax = (int(obj.findtext("bndbox/" + key))
                           for key in ("xmin", "ymin", "xmax", "ymax"))
        yield (x-1)/width, (y-1)/height, xmax/width, ymax/height


def read_boxes(path):
    boxes = []
    cells = set()
    grid = SIZES["V"] // 16
    source = voc_boxes if path.suffix == ".xml" else yolo_boxes
    for number, (left, top, right, bottom) in enumerate(source(path), 1):
        left, top = max(0., left), max(0., top)
        right, bottom = min(1., right), min(1., bottom)
        if left >= right or top >= bottom:
            raise ValueError(f"Invalid bounding box in {path}:{number}")
        x, y = (left+right)/2, (top+bottom)/2
        cell = int(x*grid), int(y*grid)
        if cell in cells:
            raise ValueError(f"Overlapping target cells need anchor matching in {path}")
        cells.add(cell)
        boxes.append([x, y, right-left, bottom-top, DRONE])
    if not boxes:
        raise ValueError(f"Missing annotations in {path}")
    return torch.tensor(boxes, dtype=torch.float32)


def unique_records(folder, labels, seen):
    records = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest not in seen:
            records.append((path, read_boxes(labels(path))))
            seen.add(digest)
    return records


def split_dataset(folder, extra, rng):
    if (folder / "classes.txt").read_text().strip().lower() != "drone":
        raise ValueError("Expected a single YOLO class named drone")
    seen = set()
    records = unique_records(folder, lambda p: p.with_suffix(".txt"), seen)
    if len(records) < 2:
        raise ValueError("Need at least two unique labeled images")
    # Keep the previous validation set stable when continuing from existing weights.
    rng.shuffle(records)
    split = max(1, len(records) // 5)
    validation, training = records[:split], records[split:]
    if extra is not None:
        added = unique_records(extra / "img", lambda p: extra / "xml" / (p.stem + ".xml"), seen)
        log(f"Additional training images from {extra.name}  |  {len(added):,} unique")
        training.extend(added)
    return training, validation


def batches(records, batch_size):
    for group in batched(records, batch_size):
        images, targets, indices = [], [], []
        for i, (path, boxes) in enumerate(group):
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Cannot read {path}")
            images.append(transform(frame, SIZES["V"]))
            targets.append(boxes)
            indices.extend([i] * len(boxes))
        yield torch.stack(images), torch.cat(targets), torch.tensor(indices)


def run_epoch(model, records, batch_size, device, optimizer=None):
    training = optimizer is not None
    model.head.train(training)
    total = 0.
    done = 0
    progress = Progress("Train" if training else "Validate", len(records))
    with torch.set_grad_enabled(training):
        for images, targets, indices in batches(records, batch_size):
            pred = model(images.to(device))
            value = loss(pred, targets.to(device), indices.to(device))
            if not torch.isfinite(value):
                raise ValueError("Nonfinite loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                optimizer.step()
            total += value.item() * len(images)
            done += len(images)
            progress.update(done, total / done)
    return total / len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=latest("V"))
    parser.add_argument("--output", type=Path, help="Optional link to the numbered checkpoint")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 0 < args.lr < math.inf:
        parser.error("Epochs, batch size and learning rate must be positive and finite")
    check_alias(args.output)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = monotonic()
    print(style("\n  AERIAL MONITOR  /  Visible drone training", "1;36"))
    log(datetime.now().astimezone().strftime("%d %b %Y %Z") + "  |  Reading image labels")
    torch.manual_seed(42)
    rng = random.Random(42)
    extra = EXTRA if args.data.resolve() == DATA.resolve() and EXTRA.exists() else None
    training, validation = split_dataset(args.data, extra, rng)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if checkpoint["sensor"] != "V":
        parser.error("Expected visible-light weights")
    model = Detector()
    model.load_state_dict(checkpoint["state"])
    model.to(device).eval()  # Keep the frozen encoder's batch statistics fixed.
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    log(f"{hardware}  |  {len(training):,} train  |  {len(validation):,} validation")
    log(f"{args.epochs} epochs  |  Batch size {args.batch_size}  |  Learning rate {args.lr:g}")
    log(f"Starting weights  {args.weights}")
    version = Version("images", {"V": args.weights}, dict(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, data=args.data,
        extra=extra, train_count=len(training), validation_count=len(validation), seed=42))
    output = version.path("V")
    best = math.inf
    best_epoch = 0
    loop_start = monotonic()
    for epoch in range(1, args.epochs + 1):
        epoch_start = monotonic()
        print()
        log(f"Epoch {epoch:02}/{args.epochs:02}  " + "─" * 32, "1;36")
        rng.shuffle(training)
        train_loss = run_epoch(model, training, args.batch_size, device, optimizer)
        val_loss = run_epoch(model, validation, args.batch_size, device)
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            temp = output.with_suffix(".pt.tmp")
            with temp.open("xb") as stream:
                torch.save(dict(sensor="V", state=model.state_dict(), epoch=epoch,
                                threshold=checkpoint.get("threshold", .3),
                                validation_loss=best), stream)
            temp.replace(output)
            log(f"New best  |  Validation loss {best:.4f}  |  Checkpoint saved", "1;32")
        now = monotonic()
        remaining = (now - loop_start) / epoch * (args.epochs - epoch)
        summary = f"Train {train_loss:.4f}  |  Validation {val_loss:.4f}  |  {duration(now-epoch_start)}"
        if epoch < args.epochs:
            summary += f"  |  Run ETA {duration(remaining)}"
        log(summary)
    print()
    version.publish({"V": args.output})
    log(f"Training complete  |  Total time {duration(monotonic()-started)}", "1;32")
    log(f"Best epoch {best_epoch}/{args.epochs}  |  Validation loss {best:.4f}")
    log(f"Saved model  {output}")


if __name__ == "__main__":
    main()
