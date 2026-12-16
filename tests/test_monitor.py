import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
import torch

from aerial.analysis_worker import Analysis, ReviewIDs
from app import Console, QApplication, video_weights
from aerial.capture import ROOT, Recorder, Source, settings
from detector import Detector


class MonitorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.cfg = dict(settings(), source='', checkpoint='', recordings=temp.name)
        self.frame = np.zeros((64,64,3), dtype=np.uint8)

    def wait_for(self, condition):
        deadline = time.monotonic()+4
        while not condition() and time.monotonic()<deadline:
            if QApplication.instance():
                QApplication.processEvents()
            time.sleep(.005)
        self.assertTrue(condition())

    def test_invalid_config_and_input(self):
        bad = self.directory/'bad.yaml'
        bad.write_text('width: -100')
        with self.assertRaises(ValueError):
            settings(bad)
        source = Source(str(self.directory/'no.mp4'), self.cfg)
        source.run()
        self.assertIsNone(source.latest)
        self.assertIn('Select',source.status)

    def test_loopback_waits_for_stream(self):
        source = Source('/dev/video999', dict(self.cfg, retry_seconds=1))
        camera = MagicMock()
        camera.get.return_value = 30
        camera.read.side_effect = lambda: (time.sleep(.005) is None, self.frame)
        with patch('aerial.capture.Path.read_text', side_effect=['output', 'DroidCam', 'capture']), \
                patch('aerial.capture.cv2.VideoCapture', return_value=camera) as opener:
            source.start()
            try:
                self.wait_for(lambda: 'retrying' in source.status)
                self.assertIn('DroidCam', source.status)
                opener.assert_not_called()
                self.wait_for(lambda: source.count > 0)
            finally:
                source.stop_event.set()
                source.join(2)

    def test_disconnect_reconnect(self):
        first, second = MagicMock(), MagicMock()
        first.get.return_value = second.get.return_value = 30
        first.read.return_value = False,None
        second.read.side_effect = lambda: (time.sleep(.005) is None,self.frame)
        source = Source('/dev/video999',dict(self.cfg,retry_seconds=1))
        with patch('aerial.capture.cv2.VideoCapture',side_effect=[first,second]):
            source.start()
            try:
                self.wait_for(lambda: 'retrying' in source.status)
                self.wait_for(lambda: source.count>5)
                self.assertTrue(first.release.called)
                self.assertIs(source.latest[-1],self.frame)
            finally:
                source.stop_event.set()
                source.join(2)
            self.assertTrue(second.release.called)

    def test_writer_bounded_and_low_disk(self):
        w = Recorder(self.directory,30)
        for _ in range(100):
            w.submit(self.frame)
        self.assertEqual(w.drops,92)
        with patch('aerial.capture.free_mb',return_value=1):
            w.run()
        self.assertTrue(w.error)
        self.assertFalse(w.path.exists())

    def test_missing_corrupt_and_synthetic_checkpoint(self):
        path = self.directory/'model.pt'
        with self.assertRaises(FileNotFoundError):
            Analysis(path,'cpu')
        torch.save({},path)
        with self.assertRaises(KeyError):
            Analysis(path,'cpu')
        torch.save(dict(sensor='IR',state=Detector().state_dict()),path)
        model = Analysis(path,'cpu')
        result = model.process((1,0,0,self.frame),False)
        self.assertEqual(result[3].shape,self.frame.shape)

    def test_video_checkpoint_priority(self):
        with patch('app.ROOT', self.directory):
            for sensor, path in [('V', 'other.mp4'), ('IR', 'Video_IR/night.mp4'),
                                 ('IR', 'demo_ir_clip.mp4'), ('IR', 'IR_clip.mp4')]:
                name = sensor + '.pt'
                trained = self.directory / 'runs/video' / name
                original = self.directory / 'runs' / name
                trained.parent.mkdir(parents=True, exist_ok=True)
                original.touch()
                trained.touch()
                self.assertEqual(video_weights(path), trained)
                trained.unlink()
                self.assertEqual(video_weights(path), original)
                original.unlink()
                self.assertEqual(video_weights(path), self.directory / 'models' / name)

    def test_review_ids(self):
        ids = ReviewIDs()
        row = {'box':[1,2,10,11],'class':'BIRD'}
        ids.assign(0,[row])
        rows = [row.copy(),row.copy()]
        ids.assign(1,rows)
        self.assertEqual([r['id'] for r in rows],[1,2])
        ids.assign(0,[row])
        self.assertEqual(row['id'],3)

    def test_preview_seek_switch_record_and_close(self):
        app = QApplication.instance() or QApplication([])
        window = Console(self.cfg)
        window.show()
        try:
            window.start(str(ROOT/'examples/Demo_IR_DRONE_146.mp4'))
            self.wait_for(lambda: window.last>=3)
            self.assertIsNone(window.model)
            window.pause.click()
            window.slider.setValue(37)
            window.seek()
            self.wait_for(lambda: window.source.latest[2]==37)
            old = window.source
            window.start(str(ROOT/'examples/Demo_V_DRONE_017.mp4'))
            self.assertFalse(old.is_alive())
            self.wait_for(lambda: window.last>=2)
            window.rec.click()
            writer = window.writer
            self.wait_for(lambda: writer.count>=5)
        finally:
            window.close()
            app.processEvents()
        self.assertFalse(writer.is_alive())
        video = cv2.VideoCapture(str(writer.path))
        self.assertTrue(video.read()[0])
        video.release()

    def test_annotated_recording_and_json(self):
        app = QApplication.instance() or QApplication([])
        path = self.directory/'fixture.pt'
        torch.save(dict(sensor='IR',state=Detector().state_dict()),path)
        window = Console(self.cfg)
        window.show()
        try:
            window.load(path)
            window.start(str(ROOT/'examples/Demo_IR_DRONE_146.mp4'))
            self.wait_for(lambda: len(window.history)>1)
            window.annotated.setChecked(True)
            window.rec.click()
            writer = window.writer
            self.wait_for(lambda: writer.count>=3)
            window.rec.click()
            window.export()
            self.assertTrue(list(self.directory.glob('*.json')))
            self.assertTrue(writer.path.stat().st_size>0)
        finally:
            window.close()
            app.processEvents()

    def test_main_view_shows_scored_file_frame_and_restores_raw(self):
        app = QApplication.instance() or QApplication([])
        window = Console(self.cfg)
        window.show()
        class Fixture:
            threshold = .3
            sensor, device = 'V', 'cpu'
            def process(self, packet, live, ids):
                seq, stamp, index, image = packet
                return seq, stamp, index, np.full_like(image, 77), [
                    {'class':'BIRD','id':4,'score':.875,'frame':index,'box':[2,3,20,30]}]
        try:
            window.model = Fixture()
            window.start(str(ROOT/'datasets/videos/Video_V/V_DRONE_017.mp4'))
            self.wait_for(lambda: window.rendered is not None)
            window.pause_seek()
            self.assertIn('87.5%',window.result.text())
            self.assertEqual(window.view.pixmap().toImage().pixelColor(5,5).red(),77)
            window.overlay.setChecked(False)
            self.wait_for(lambda: window.rendered is None)
            self.assertNotEqual(window.view.pixmap().toImage().pixelColor(5,5).red(),77)
        finally:
            window.close()
            app.processEvents()

    def test_live_main_view_and_raw_toggle(self):
        app = QApplication.instance() or QApplication([])
        window = Console(self.cfg)
        window.show()
        source = Source('/dev/video999', self.cfg)
        model = MagicMock(sensor='V', device='cpu', threshold=.3)
        model.process.return_value = (1, time.monotonic(), 0, np.full_like(self.frame, 77),
                                      [{'score':.875, 'box':[2,3,20,30], 'class':'DRONE'}])
        try:
            window.model = model
            with patch.object(Source, 'start'):
                window.start(source.path)
            source = window.source
            source.latest = (1, time.monotonic(), 0, self.frame)
            self.wait_for(lambda: window.rendered is not None)
            self.assertIn('DRONE', window.result.text())
            self.assertEqual(window.view.pixmap().toImage().pixelColor(5,5).red(), 77)
            window.overlay.setChecked(False)
            self.wait_for(lambda: window.rendered is None)
            self.assertEqual(window.view.pixmap().toImage().pixelColor(5,5).red(), 0)
        finally:
            window.source = None
            window.close()
            app.processEvents()
