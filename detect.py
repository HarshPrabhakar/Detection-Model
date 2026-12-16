"""HDA visual and thermal detection CLI."""
import argparse
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import cv2
import torch
from hda.model import Predictor, draw
from hda.infrared import render_ir
from hda.sources import frames, is_live

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def preview(stack, title):
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    import pygame as pg
    pg.display.init()
    stack.callback(pg.display.quit)
    clock = pg.time.Clock()
    screen = None

    def show(frame, fps, still, items):
        nonlocal screen
        size = frame.shape[1::-1]
        if screen is None:
            w, h = pg.display.get_desktop_sizes()[0]
            scale = min(2, .9*w/size[0], .85*h/size[1])
            screen = pg.display.set_mode(tuple(int(v*scale) for v in size))
            pg.display.set_caption(title+" | Space: pause | Q / Esc: exit")
        canvas = cv2.resize(frame, screen.get_size())
        draw(canvas, items, size)
        surface = pg.image.frombuffer(canvas, screen.get_size(), "BGR")
        screen.blit(surface, (0, 0))
        pg.display.flip()
        paused = still
        while True:
            clock.tick(30 if paused else fps)
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    return False
                if event.type == pg.KEYDOWN:
                    if event.key in (pg.K_q, pg.K_ESCAPE):
                        return False
                    if event.key == pg.K_SPACE:
                        paused = not paused
            if not paused:
                return True
    return show


def run(args):
    live = is_live(args.source)
    path = Path(args.source)
    if not live and not path.is_file():
        raise FileNotFoundError(path)
    photo = not live and path.suffix.lower() in IMAGES
    out = args.output
    if out and out.suffix.lower() not in (IMAGES if photo else {".mp4"}):
        raise ValueError("Choose an image extension for photos or .mp4 for video")
    for dest in (out, args.jsonl):
        if dest:
            if dest.exists():
                raise FileExistsError(f"Choose a new destination, already exists: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
    if args.jsonl and args.jsonl.suffix != ".jsonl":
        raise ValueError("Use a .jsonl report filename")
    torch.set_num_threads(4)
    predictor = Predictor(args.sensor, args.threshold, args.device)
    device = predictor.device
    label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Inference device: {device} ({label})", flush=True)
    count = total = 0
    writer = None
    with ExitStack() as stack:
        show = preview(stack, "HDA "+args.sensor) if args.show or not (out or args.jsonl) else None
        report = stack.enter_context(args.jsonl.open("x")) if args.jsonl else None
        if photo:
            mode = cv2.IMREAD_UNCHANGED if args.sensor == "IR" else cv2.IMREAD_COLOR
            stream = [(cv2.imread(str(path), mode), 0)]
        else:
            stream = stack.enter_context(closing(frames(args.source)))
        for frame, fps in stream:
            if frame is None:
                raise ValueError("Cannot decode image")
            if args.sensor == "IR":
                frame = render_ir(frame)
            items = predictor(frame)
            count += 1
            total += len(items)
            if report:
                print(json.dumps({"frame": count, "sensor": args.sensor, "detections": items}), file=report, flush=True)
            original = frame
            if out:
                if show:
                    frame = frame.copy()
                draw(frame, items)
            if out and photo:
                if not cv2.imwrite(str(out), frame):
                    raise OSError("Cannot write image")
            elif out:
                if writer is None:
                    size = frame.shape[1::-1]
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise OSError("Cannot open video writer")
                if size != frame.shape[1::-1]:
                    raise ValueError("Stream resolution changed during recording")
                writer.write(frame)
            if show and not show(original, 0 if live else fps, photo, items):
                break
            if args.limit and count >= args.limit:
                break
    if not count:
        raise ValueError("No readable frames")
    print(f"Processed {count} frames, {total} detections across all classes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Photo, video, camera index or stream URL")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="Prefer CUDA automatically, or require a specific device")
    parser.add_argument("--sensor", choices=["V", "IR"], default="V")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--show", action="store_true", help="Preview even when saving")
    parser.add_argument("--output", type=Path, help="New image or MP4 path")
    parser.add_argument("--jsonl", type=Path, help="New per-frame .jsonl report")
    parser.add_argument("--limit", type=int, help="Stop after N frames")
    args = parser.parse_args()
    if (args.threshold is not None and not 0 <= args.threshold <= 1) or (args.limit is not None and args.limit < 1):
        parser.error("Threshold must be in [0,1] and limit must be positive")
    try:
        run(args)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped\n")
