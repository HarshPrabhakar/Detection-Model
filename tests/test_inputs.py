"""Offline integration checks including a loopback network camera."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import json
import os
import subprocess
import tempfile
import time
import unittest
import cv2
import numpy as np
from hda.infrared import render_ir

ROOT = Path(__file__).resolve().parents[1]


class Camera(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        name = "thermal" if self.path == "/IR" else "visible"
        cap = cv2.VideoCapture(str(ROOT / f"examples/{name}.mp4"))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                jpg = cv2.imencode(".jpg", frame)[1].tobytes()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 +str(len(jpg)).encode()+b"\r\n\r\n"+jpg+b"\r\n")
                time.sleep(.04)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            cap.release()


class Inputs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def launch(self, *args, launcher="run"):
        subprocess.run([ROOT / launcher, *args], cwd=ROOT, check=True, timeout=60,
                       env=dict(os.environ, SDL_VIDEODRIVER="dummy"))

    def test_photos(self):
        for name, sensor in [("visible","V"), ("thermal","IR")]:
            dest = self.tmp / (name+".png")
            self.launch(f"examples/{name}.png", "--sensor", sensor, "--output", dest)
            self.assertIsNotNone(cv2.imread(str(dest)))

    def test_video(self):
        dest = self.tmp / "video.mp4"
        self.launch("examples/visible.mp4", "--output", dest, "--limit", "12")
        cap = cv2.VideoCapture(str(dest))
        self.assertEqual(sum(cap.read()[0] for _ in range(13)), 12)
        cap.release()

    def test_ir_depth(self):
        raw = np.arange(256, dtype=np.uint16).reshape(16,16) + 12000
        self.assertEqual(render_ir(raw).shape, (16,16,3))
        self.assertEqual(int(render_ir(raw).max()), 255)
        self.assertEqual(int(render_ir(raw).min()), 0)
        self.assertFalse(render_ir(np.full_like(raw,12000)).any())
        for ext in ("png", "tiff"):
            path = self.tmp / ("sensor."+ext)
            self.assertTrue(cv2.imwrite(str(path), raw))
            dest = self.tmp / (ext+".png")
            self.launch(path, "--output", dest, launcher="run-ir")
            self.assertEqual(cv2.imread(str(dest)).shape, (16,16,3))

    def test_network_preview(self):
        self.check_feed("V", "run")

    def test_ir_network_preview(self):
        self.check_feed("IR", "run-ir")

    def check_feed(self, sensor, launcher):
        with ThreadingHTTPServer(("127.0.0.1",0), Camera) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                report = self.tmp / "stream.jsonl"
                self.launch(f"http://127.0.0.1:{server.server_port}/{sensor}", "--limit", "15",
                            "--show", "--jsonl", report, launcher=launcher)
                rows = [json.loads(row) for row in report.read_text().splitlines()]
                self.assertEqual({r["sensor"] for r in rows}, {sensor})
                self.assertEqual([r["frame"] for r in rows], list(range(1,16)))
            finally:
                server.shutdown()
