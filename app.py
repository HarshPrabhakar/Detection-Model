"""Orqa local preview and file review console."""
import argparse
import json
import logging
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import psutil
import yaml
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSlider, QSpinBox, QTextEdit, QVBoxLayout, QWidget)

from aerial.analysis_worker import Analysis, ReviewIDs
from aerial.capture import ROOT, Recorder, Source, capabilities, devices, free_mb, settings

from aerial.field_theme import STYLE, VideoSurface


def label(text, name='dim'):
    item = QLabel(text)
    item.setObjectName(name)
    return item


def button(text, callback, name=''):
    item = QPushButton(text)
    item.setObjectName(name)
    item.clicked.connect(callback)
    return item


def row(layout, *items):
    line = QHBoxLayout()
    for item in items:
        if item is None:
            line.addStretch()
        else:
            line.addWidget(item)
    layout.addLayout(line)


def display(widget, frame):
    h,w = frame.shape[:2]
    image = QImage(frame.data,w,h,frame.strides[0],QImage.Format_BGR888)
    widget.setPixmap(QPixmap.fromImage(image).scaled(widget.size(),Qt.KeepAspectRatio,
                                                      Qt.SmoothTransformation))


def gpu_usage():
    try:
        return subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu',
            '--format=csv,noheader,nounits'],timeout=1,text=True,
            stderr=subprocess.DEVNULL).splitlines()[0] + '%'
    except (OSError, subprocess.SubprocessError, IndexError):
        return '—'


def video_weights(path):
    path = Path(path)
    infrared = (path.stem.upper().startswith(('IR_', 'DEMO_IR_'))
                or path.parent.name.upper() == 'VIDEO_IR')
    name = 'IR.pt' if infrared else 'V.pt'
    for folder in (ROOT / 'runs/video', ROOT / 'runs'):
        if (folder / name).is_file():
            return folder / name
    return ROOT / 'models' / name


class Console(QMainWindow):
    def __init__(self,cfg):
        super().__init__()
        self.cfg = cfg
        self.auto_weights = cfg.get('auto_weights', False)
        self.rendered = None
        self.resume_source = None
        self.last_mode = None
        self.folder = ROOT / cfg['recordings']
        self.source = self.writer = self.model = self.job = self.gpu_job = None
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.history = deque(maxlen=500)
        self.gpu = '—'
        self.last = self.drawn = self.dropped = self.prev = 0
        self.last_tick = time.monotonic()
        self.process = psutil.Process()
        self.setWindowTitle('Aerial  /  Video monitor')
        self.resize(1200,780)
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(22,18,22,18)
        root.setSpacing(14)
        self.clock = label('', 'clock')
        self.status = label('Idle','state')
        row(root,label('Aerial<span style="color:#c6d795">Monitor.</span>','title'),self.status,None,self.clock,
            button('Settings',self.options),button('Fullscreen',self.fullscreen))
        def divider():
            line = label('', 'rule')
            line.setFixedHeight(1)
            return line
        root.addWidget(divider())
        body = QHBoxLayout()
        body.setSpacing(18)
        root.addLayout(body,1)
        left = QVBoxLayout()
        body.addLayout(left,1)
        left.setSpacing(12)
        self.mode = label('No input')
        row(left,label('01  /  VIDEO MONITOR','section'),None,self.mode)
        self.view = VideoSurface(self.open_file)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(380,240)
        self.view.setSizePolicy(self.view.sizePolicy().Policy.Ignored,
                                self.view.sizePolicy().Policy.Ignored)
        left.addWidget(self.view,1)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderPressed.connect(self.pause_seek)
        self.slider.sliderReleased.connect(self.seek)
        self.slider.setEnabled(False)
        self.position = label('')
        self.position.setMinimumWidth(108)
        self.slider.setMinimumWidth(150)
        row(left,self.slider,self.position)
        self.pause = button('Pause',self.toggle)
        self.rec = button('●  Record',self.record,'rec')
        self.rec.setCheckable(True)
        self.duration = label('')
        row(left,button('Stop',self.stop),self.pause,button('−1',lambda:self.step(-1)),
            button('+1',lambda:self.step(1)),None,self.duration,self.rec)
        panel = QWidget()
        panel.setObjectName('rail')
        panel.setFixedWidth(323)
        body.addWidget(panel)
        side = QVBoxLayout(panel)
        side.setContentsMargins(18,0,0,0)
        side.setSpacing(9)
        row(side,label('02  /  SOURCE','section'),None,button('Refresh',self.refresh))
        self.inputs = QComboBox()
        self.inputs.setMinimumWidth(0)
        self.inputs.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        side.addWidget(self.inputs)
        self.refresh()
        row(side,button('Connect',self.connect_camera),button('Open file',self.open_file,'primary'),
            button('Modes',self.modes))
        side.addWidget(divider())
        row(side,label('03  /  MODEL','section'),None,button('Load .pt',self.load_dialog))
        self.model_info = label('Preview only · no checkpoint')
        self.model_info.setWordWrap(True)
        side.addWidget(self.model_info)
        self.overlay = QCheckBox('Show model predictions')
        self.overlay.setChecked(cfg['overlays'])
        side.addWidget(self.overlay)
        self.result = label('Analysis preview','results')
        self.result.setFixedSize(304,166)
        self.result.setAlignment(Qt.AlignCenter)
        side.addWidget(self.result)
        self.analysis_info = label('No predictions')
        side.addWidget(self.analysis_info)
        row(side,button('History',self.review),button('Export JSON',self.export))
        self.annotated = QCheckBox('Record analyzed frames only')
        side.addWidget(self.annotated)
        side.addStretch()
        self.stats = label('Waiting for frames','metric')
        side.addWidget(self.stats)
        self.notice = label('Local session')
        self.system = label('')
        root.addWidget(divider())
        row(root,self.notice,None,self.system)
        QShortcut('F11', self, activated=self.fullscreen)
        QShortcut('Escape', self, activated=self.showNormal)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(10)
        if cfg['source']:
            self.start(str(ROOT / cfg['source']))
        if cfg['checkpoint']:
            self.load(str(ROOT / cfg['checkpoint']))
        if cfg['fullscreen']:
            self.showFullScreen()

    def fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def refresh(self):
        self.inputs.clear()
        for node,name in devices():
            self.inputs.addItem(f'{node} · {name}',node)
        if not self.inputs.count():
            self.inputs.addItem('No camera detected')

    def modes(self):
        node = self.inputs.currentData()
        if node:
            self.popup('Capture modes',capabilities(node))

    def popup(self,title,text):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        box = QVBoxLayout(dialog)
        area = QTextEdit()
        area.setReadOnly(True)
        area.setPlainText(text)
        box.addWidget(area)
        dialog.resize(640,480)
        dialog.exec()

    def options(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('Capture settings · next connection')
        form = QFormLayout(dialog)
        fields = {}
        for key,limit in [('width',8192),('height',8192),('fps',240),('retry_seconds',120)]:
            field = QSpinBox()
            field.setRange(int(key=='retry_seconds'),limit)
            field.setValue(self.cfg[key])
            fields[key] = field
            form.addRow(key,field)
        form.addRow(label('Zero uses the camera default'))
        form.addRow(button('Apply',dialog.accept))
        if dialog.exec():
            if bool(fields['width'].value()) != bool(fields['height'].value()):
                QMessageBox.warning(self,'Invalid resolution','Set both dimensions or leave both zero.')
                return
            self.cfg.update({k:v.value() for k,v in fields.items()})

    def connect_camera(self):
        if self.inputs.currentData():
            self.start(self.inputs.currentData())
        else:
            self.notice.setText('Connect a USB capture device and refresh')

    def open_file(self):
        path,_ = QFileDialog.getOpenFileName(self,'Open video',str(ROOT),'Video (*.mp4 *.avi *.mkv *.mov)')
        if path:
            self.start(path)

    def start(self,path):
        self.stop()
        self.view.welcome.hide()
        self.source = Source(str(path),self.cfg.copy())
        self.owner = None
        self.notice.setText(Path(path).name[:45])
        self.history.clear()
        self.prev = self.last = self.drawn = self.dropped = self.sent = 0
        self.last_tick = time.monotonic()
        self.last_size = None
        self.review_ids = ReviewIDs()
        self.last_mode = None
        if self.auto_weights and not self.source.live:
            # Reopen even for the same sensor so newly trained weights take effect.
            self.load(video_weights(path), automatic=True)
        self.resume_source = None
        if not self.source.live and self.job and self.loading:
            self.source.paused.set()
            self.resume_source = self.source
        self.source.start()

    def stop(self):
        if self.source:
            self.source.stop_event.set()
            self.source.join(timeout=.4)
            self.source = None
        self.end_record()
        self.owner = None
        self.rendered = None
        self.view.idle()
        self.result.setText('Analysis preview')
        self.analysis_info.setText('No predictions')
        self.mode.setText('No input')
        self.position.clear()
        self.slider.setEnabled(False)
        self.status.setText('Idle')
        self.stats.setText('Waiting for frames')

    def pause_seek(self):
        if self.source and not self.source.live:
            self.source.paused.set()

    def seek(self):
        if self.source and not self.source.live:
            self.source.seek = self.slider.value()

    def step(self,delta):
        if self.source and not self.source.live and self.source.latest:
            self.pause_seek()
            self.slider.setValue((self.rendered[2] if self.rendered else self.source.latest[2])+delta)
            self.seek()

    def toggle(self):
        s = self.source
        if s and not s.live:
            if s.paused.is_set():
                if s.status.startswith('End'):
                    s.seek = 0
                s.paused.clear()
            else:
                s.paused.set()

    def load_dialog(self):
        path,_ = QFileDialog.getOpenFileName(self,'Load checkpoint',str(ROOT),'Checkpoint (*.pt)')
        if path:
            self.load(path)

    def load(self,path,automatic=False):
        if self.writer and self.annotated.isChecked():
            self.end_record()
        if not automatic:
            self.auto_weights = False
        if self.job:
            self.job.cancel()
        self.last_mode = None
        self.rendered = None
        self.model = None
        self.review_ids = ReviewIDs()
        self.history.clear()
        self.result.setText('Analysis preview')
        self.analysis_info.setText('No predictions')
        self.model_info.setText('Loading checkpoint…')
        self.job = self.pool.submit(Analysis,path,self.cfg['device'])
        self.loading = True
        self.sent = 0

    def analyze(self,s,packet):
        if self.job and self.job.done():
            job,self.job = self.job,None
            if self.loading and s and s is self.resume_source:
                s.paused.clear()
                self.resume_source = None
            try:
                value = job.result()
                if self.loading:
                    self.model = value
                elif s and s is self.owner and packet and self.overlay.isChecked():
                    seq,stamp,index,image,rows = value
                    self.rendered = (seq, stamp, index, image)
                    details = [('' if s.live else f"#{r['id']}   ") +
                               f"{r['class']}   {r['score']:.1%}" for r in rows]
                    if len(rows) == 1:
                        x, y, right, bottom = rows[0]['box']
                        details.extend(['', f'Position   {x}, {y} px',
                                        f'Size   {right-x} × {bottom-y} px'])
                    self.result.setText('\n'.join(details[:7]) or f'No predictions ≥ {self.model.threshold:.0%}')
                    elapsed = (time.monotonic()-self.began)*1000
                    noun = 'prediction' if len(rows) == 1 else 'predictions'
                    self.analysis_info.setText(f'Frame {index}  ·  {len(rows)} {noun}  ·  {elapsed:.0f} ms')
                    if not s.live:
                        self.history.append(dict(frame=index,predictions=rows))
                    if self.writer and self.annotated.isChecked() and seq > self.record_after:
                        self.writer.submit(image)
                if self.model:
                    info = f'{self.model.sensor}  ·  {self.model.device.upper()}  ·  ≥{self.model.threshold:.0%}'
                    if isinstance(self.model, Analysis):
                        path = self.model.path
                        info += '\n' + str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name)
                        if self.model.epoch is not None:
                            info += f'  ·  Epoch {self.model.epoch}'
                    self.model_info.setText(info)
            except Exception as exc:
                self.model = None
                self.model_info.setText('Preview only · '+str(exc)[:90])
                logging.exception('Analysis failed')
                if self.annotated.isChecked():
                    self.end_record()
        if not self.model and packet:
            self.result.setText('Preview only')
        elif not self.overlay.isChecked():
            self.result.setText('Analysis off')
            self.analysis_info.setText('Predictions hidden')
            self.sent = 0
        elif self.model and not self.job and packet and packet[0] != self.sent:
            self.loading = False
            self.owner = s
            self.sent = packet[0]
            self.began = time.monotonic()
            self.job = self.pool.submit(self.model.process,packet,s.live,self.review_ids)

    def review(self):
        self.popup('Recent file predictions',json.dumps(list(self.history),indent=2))

    def export(self):
        try:
            self.folder.mkdir(exist_ok=True,parents=True)
            path = self.folder / datetime.now().strftime('review-%Y%m%d-%H%M%S-%f.json')
            with path.open('x') as file:
                json.dump(list(self.history),file,indent=2)
            self.notice.setText(path.name)
        except OSError as exc:
            self.notice.setText(str(exc)[:55])

    def record(self,checked):
        if not checked:
            self.end_record()
            return
        try:
            if self.annotated.isChecked() and not (self.model and self.overlay.isChecked()):
                raise ValueError('Load a model and enable predictions first')
            self.writer = Recorder(self.folder,self.source.fps)
            self.record_after = self.source.count
            self.writer.start()
            if not self.annotated.isChecked():
                self.source.recorder = self.writer
            self.annotated.setEnabled(False)
            self.overlay.setEnabled(not self.annotated.isChecked())
        except (OSError,ValueError) as exc:
            self.rec.setChecked(False)
            self.notice.setText(str(exc)[:55])

    def end_record(self):
        if self.source:
            self.source.recorder = None
        if self.writer:
            w,self.writer = self.writer,None
            w.done.set()
            w.join()
            self.notice.setText(w.error or (f'{w.path.name} · {w.count} frames · {w.drops} skipped'
                                            if w.count else 'No frames recorded'))
        self.rec.setChecked(False)
        self.annotated.setEnabled(True)
        self.overlay.setEnabled(True)
        self.duration.clear()

    def tick(self):
        now = time.monotonic()
        s = self.source
        packet = s.latest if s else None
        stale = bool(packet and s.live and now - packet[1] > 2)
        if stale:
            packet = None
        self.clock.setText(time.strftime('%H:%M:%S'))
        self.rec.setEnabled(packet is not None)
        if not self.writer and not (self.model and self.overlay.isChecked()):
            self.annotated.setChecked(False)
            self.annotated.setEnabled(False)
        elif not self.writer:
            self.annotated.setEnabled(True)
        self.pause.setEnabled(bool(s and not s.live))
        self.analyze(s,packet)
        if s:
            annotated = self.model is not None and self.overlay.isChecked()
            if self.last_mode != annotated:
                self.last_mode = annotated
                self.last = 0
                if not annotated:
                    self.rendered = None
            if s.live and not packet:
                self.rendered = None
                self.last = 0
            if annotated and packet:
                packet = self.rendered
            self.status.setText('Signal stalled' if stale else s.status[:70])
            self.pause.setText('Play' if s.paused.is_set() else 'Pause')
            if not packet:
                self.view.setText('Loading model…' if s is self.resume_source else ('Analyzing video…' if annotated else 'Waiting for video'))
                self.result.setText('No signal' if s.live and (stale or not s.latest) else 'Waiting for analysis')
                self.analysis_info.setText('No predictions')
                self.stats.setText('Waiting for frames')
                self.mode.setText('No input')
            elif packet[0] != self.last:
                seq,stamp,index,frame = packet
                self.dropped += max(0,seq-self.last-1) if self.last else 0
                self.last = seq
                self.drawn += 1
                display(self.view,frame)
                self.mode.setText(f'{frame.shape[1]} × {frame.shape[0]}  ·  {s.fps:g} fps nominal')
                if not s.live and not self.slider.isSliderDown():
                    self.slider.setEnabled(True)
                    self.slider.setRange(0,max(0,s.total-1))
                    self.slider.setValue(index)
                    self.position.setText(f'{index} / {s.total-1}')
                self.age = (time.monotonic()-stamp)*1000
                self.last_size = self.view.size()
            elif self.view.size() != self.last_size:
                display(self.view, packet[3])
                self.last_size = self.view.size()
        if self.writer:
            if self.writer.done.is_set() or not s or not s.latest or stale:
                self.end_record()
            else:
                self.duration.setText(f'{now-self.writer.start_time:.0f}s  ·  {self.writer.drops} skipped')
        dt = now-self.last_tick
        if dt >= 1:
            if self.gpu_job is None or self.gpu_job.done():
                if self.gpu_job:
                    self.gpu = self.gpu_job.result()
                self.gpu_job = self.pool.submit(gpu_usage)
            try:
                disk = free_mb(self.folder if self.folder.exists() else self.folder.parent)
            except OSError:
                disk = '—'
            self.system.setText(f'CPU {psutil.cpu_percent()}%    GPU {self.gpu}    RAM '
                f'{self.process.memory_info().rss//2**20} MiB    Free {disk} MiB')
            if packet:
                self.stats.setText(f'Capture {(s.count-self.prev)/dt:.1f}   Display {self.drawn/dt:.1f} fps\n'
                                   f'Last render {self.age:.1f} ms   Skipped {self.dropped}')
                self.prev = s.count
            self.drawn = 0
            self.last_tick = now

    def closeEvent(self,event):
        self.timer.stop()
        self.stop()
        self.pool.shutdown(wait=True,cancel_futures=True)
        event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--list-devices',action='store_true')
    parser.add_argument('--source')
    parser.add_argument('--weights')
    parser.add_argument('--preview-only',action='store_true')
    parser.add_argument('--config',default=ROOT/'configs/settings.yaml')
    args = parser.parse_args()
    if args.list_devices:
        nodes = list(devices())
        if not nodes:
            print('No video devices detected')
        for node,name in nodes:
            print(node,name,capabilities(node),sep='\n')
        return
    try:
        cfg = settings(args.config)
    except (ValueError,OSError,yaml.YAMLError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=cfg['log_level'])
    if args.source:
        cfg['source'] = str(Path(args.source).absolute())
    if args.weights:
        cfg['checkpoint'] = str(Path(args.weights).absolute())
    if args.preview_only:
        cfg['checkpoint'] = ''
    cfg['auto_weights'] = not (args.preview_only or cfg['checkpoint'])
    app = QApplication(sys.argv[:1])
    app.setStyleSheet(STYLE)
    window = Console(cfg)
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
