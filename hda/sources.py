"""Read files sequentially and keep only the newest pending live frame."""
from queue import Queue, Empty, Full
from threading import Event, Thread
from urllib.parse import urlsplit
import logging
import cv2


def is_live(source):
    return source.isdecimal() or urlsplit(source).scheme in {
        "http", "https", "rtsp", "rtsps", "rtmp", "udp"
    }


def frames(source):
    if not is_live(source):
        cap = cv2.VideoCapture(source)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, fps if 0 < fps < 1000 else 30
        finally:
            cap.release()
        return

    stop = Event()
    pending = Queue(maxsize=1)

    def reader():
        failures = 0
        while not stop.is_set() and failures < 4:
            if source.isdecimal():
                cap = cv2.VideoCapture(int(source))
            else:
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                while not stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    failures = 0
                    item = (frame, fps if 0 < fps < 1000 else 30)
                    try:
                        pending.put_nowait(item)
                    except Full:
                        try:
                            pending.get_nowait()
                        except Empty:
                            pass
                        pending.put_nowait(item)
            finally:
                cap.release()
            failures += 1
            if failures < 4 and not stop.is_set():
                logging.warning("Feed unavailable, reconnecting (%d/3)", failures)
                stop.wait(failures)

    worker = Thread(target=reader, daemon=True)
    worker.start()
    try:
        while worker.is_alive() or not pending.empty():
            try:
                yield pending.get(timeout=.2)
            except Empty:
                continue
        raise OSError("Feed disconnected. Check the camera, URL and codec.")
    finally:
        stop.set()
        worker.join(timeout=6)
