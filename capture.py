"""Local capture, paced playback and bounded recording."""
import logging
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent


def settings(path=ROOT / 'configs/settings.yaml'):
    cfg = yaml.safe_load(Path(path).read_text())
    types = dict(source=str, width=int, height=int, fps=int, checkpoint=str,
                 device=str, overlays=bool, fullscreen=bool, recordings=str,
                 log_level=str, retry_seconds=int)
    if not isinstance(cfg, dict) or cfg.keys() != types.keys():
        raise ValueError(f"Expected settings {list(types)}")
    for name, kind in types.items():
        if type(cfg[name]) is not kind:
            raise ValueError(f"Invalid setting {name}")
    if not (0 <= cfg['width'] <= 8192 and 0 <= cfg['height'] <= 8192
            and bool(cfg['width']) == bool(cfg['height']) and 0 <= cfg['fps'] <= 240
            and 1 <= cfg['retry_seconds'] <= 120 and cfg['recordings'].strip()
            and cfg['device'] in ('cpu', 'cuda', 'auto')
            and cfg['log_level'] in ('DEBUG', 'INFO', 'WARNING', 'ERROR')):
        raise ValueError("Invalid capture, storage, compute or logging settings")
    return cfg


def camera_wait_reason(node):
    device = Path('/sys/class/video4linux', Path(node).name)
    try:
        if device.joinpath('state').read_text().strip() == 'output':
            name = device.joinpath('name').read_text().strip()
            return f'{name}: start the video stream in the camera app'
    except OSError:
        # Physical cameras may not expose the loopback state attribute.
        pass
    return ''


def devices():
    for node in sorted(Path('/dev').glob('video[0-9]*')):
        label = Path('/sys/class/video4linux', node.name, 'name')
        try:
            name = label.read_text().strip()
        except OSError:
            name = 'Video device'
        yield str(node), name


def capabilities(node):
    try:
        result = subprocess.run(['v4l2-ctl', '-d', node, '--list-formats-ext'],
                                capture_output=True, text=True, timeout=3)
        return result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired):
        return 'Modes unavailable. Install v4l-utils and check device permissions.'


def free_mb(folder):
    return shutil.disk_usage(folder).free // 2**20


class Recorder(threading.Thread):
    def __init__(self, directory, fps):
        super().__init__(daemon=True)
        directory.mkdir(exist_ok=True, parents=True)
        self.path = directory / datetime.now().strftime('%Y%m%d-%H%M%S-%f.mp4')
        self.path.touch(exist_ok=False)
        self.frames = queue.Queue(maxsize=8)
        self.done = threading.Event()
        self.fps = fps
        self.count = self.drops = 0
        self.error = ''
        self.start_time = time.monotonic()

    def submit(self, frame):
        if not self.done.is_set():
            try:
                self.frames.put_nowait(frame)
            except queue.Full:
                self.drops += 1

    def run(self):
        writer = None
        try:
            while not self.done.is_set() or not self.frames.empty():
                try:
                    frame = self.frames.get(timeout=.1)
                except queue.Empty:
                    continue
                if self.count % 15 == 0 and free_mb(self.path.parent) < 256:
                    raise OSError('Less than 256 MiB free')
                if writer is None:
                    size = frame.shape[1::-1]
                    writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'),
                                             self.fps, size)
                    if not writer.isOpened():
                        raise OSError('MP4 writer unavailable')
                if frame.shape[1::-1] != size:
                    raise ValueError('Source dimensions changed')
                writer.write(frame)
                self.count += 1
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.done.set()
            if writer is not None:
                writer.release()
            if not self.count:
                self.path.unlink(missing_ok=True)


class Source(threading.Thread):
    """Publish immutable (sequence, timestamp, frame index, pixels) snapshots."""
    def __init__(self, path, cfg):
        super().__init__(daemon=True)
        self.path, self.cfg = path, cfg
        self.live = path.startswith('/dev/video')
        self.stop_event = threading.Event()
        self.paused = threading.Event()
        self.seek = None
        self.latest = self.recorder = None
        self.count = self.total = 0
        self.fps = 30
        self.status = 'Opening'
        self.connected = False

    def run(self):
        while not self.stop_event.is_set():
            cap = None
            try:
                if not self.live and not Path(self.path).is_file():
                    raise ValueError('Select a local video or camera')
                if self.live:
                    reason = camera_wait_reason(self.path)
                    if reason:
                        raise OSError(reason)
                cap = cv2.VideoCapture(self.path, cv2.CAP_V4L2 if self.live else cv2.CAP_ANY)
                if not cap.isOpened():
                    raise OSError('Cannot open source. Check connection, permissions or device use')
                if self.live:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    for key, prop in [('width', 3), ('height', 4), ('fps', 5)]:
                        if self.cfg[key]:
                            cap.set(prop, self.cfg[key])
                else:
                    self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                rate = cap.get(cv2.CAP_PROP_FPS)
                self.fps = rate if 0 < rate <= 1000 else 30
                index = 0
                deadline = time.monotonic()
                while not self.stop_event.is_set():
                    if not self.live:
                        if self.seek is not None:
                            index, self.seek = self.seek, None
                            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                                raise ValueError('Seeking unavailable')
                        elif self.paused.is_set():
                            self.stop_event.wait(.02)
                            continue
                    ok, frame = cap.read()
                    if not ok or frame is None or not frame.size:
                        if self.live or not self.count:
                            raise OSError('No frames received')
                        self.paused.set()
                        self.status = 'End of file · seek to replay'
                        continue
                    if frame.ndim != 3 or frame.shape[2] != 3:
                        raise ValueError('Unsupported camera pixel format')
                    now = time.monotonic()
                    self.connected = True
                    self.status = 'Connected' if self.live else 'Playback'
                    if self.live and any(self.cfg[k] and abs(self.cfg[k]-v) > .1
                                         for k,v in zip(('width','height','fps'),
                                                        (*frame.shape[1::-1], self.fps))):
                        self.status = 'Connected · device substituted mode'
                    self.count += 1
                    self.latest = self.count, now, index, frame
                    recorder = self.recorder
                    if recorder:
                        recorder.submit(frame)
                    index += 1
                    if not self.live:
                        deadline = max(deadline + 1/self.fps, now)
                        self.stop_event.wait(max(0, deadline-time.monotonic()))
            except Exception as exc:
                if self.status != f'{exc} · retrying':
                    logging.warning('%s', exc)
                self.status = str(exc)
            finally:
                self.connected = False
                self.latest = None
                if cap is not None:
                    cap.release()
            if not self.live:
                return
            self.status += ' · retrying'
            self.stop_event.wait(self.cfg['retry_seconds'])
