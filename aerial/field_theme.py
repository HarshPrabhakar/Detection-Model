"""Visual treatment for the desktop monitor."""
from math import sin, exp

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QLabel, QVBoxLayout, QPushButton

STYLE = """
QWidget {background:#131613;color:#f2f3eb;font:13px 'DejaVu Sans'}
QLabel {background:transparent}
QLabel#title {font: bold 27px 'DejaVu Sans';letter-spacing:-1px}
QLabel#dim,QLabel#section,QLabel#clock,QLabel#state,QLabel#metric {
 font:12px 'DejaVu Sans Mono';color:#b4beb1}
QLabel#section {color:#c6d795;letter-spacing:1px;font-weight:bold}
QLabel#state {background:#242b20;color:#d4e7a1;padding:5px 10px}
QLabel#clock {color:#e1c28b;font-size:15px}
QLabel#metric {color:#d5ddce;border-top:1px solid #41473c;padding-top:9px}
QLabel#rule {background:#3c4439}
QLabel#view,QLabel#results {background:#090c0a;color:#aeb8a8;border:1px solid #424a3e}
QLabel#results {font:13px 'DejaVu Sans Mono';color:#d2e4a6;background:#10140f}
QPushButton,QComboBox,QSpinBox,QTextEdit {
 background:#1b201b;border:1px solid #50584d;padding:8px 10px;selection-background-color:#50603f}
QPushButton {font:bold 12px 'DejaVu Sans Mono';text-transform:uppercase;letter-spacing:1px}
QPushButton:hover,QComboBox:hover {background:#2c3529;border-color:#a1ad91}
QPushButton:focus,QComboBox:focus,QSpinBox:focus {border-color:#d4e69f}
QPushButton:pressed {background:#414c35}
QPushButton#primary {background:#d1e39d;color:#11150d;border:1px solid #d1e39d}
QPushButton#primary:hover {background:#e7f5ba}
QPushButton#rec {color:#f1b39f;border-color:#835c4d}
QPushButton#rec:checked {background:#973e30;color:white}
QPushButton:disabled,QPushButton#rec:disabled {color:#798076;border-color:#32382f;background:#171b16}
QSlider::groove:horizontal {height:4px;background:#384034}
QSlider::sub-page:horizontal {background:#c6d795}
QSlider::handle:horizontal {width:9px;background:#dce7bc;margin:-5px 0}
QCheckBox {spacing:9px;color:#dce2d6}
QCheckBox::indicator {width:13px;height:13px;border:1px solid #7a8672;background:#111410}
QCheckBox::indicator:checked {border:3px solid #303c24;background:#c6d795;width:9px;height:9px}
QCheckBox:disabled {color:#858c81}
QWidget#rail {border-left:1px solid #3c4439}
"""


class VideoSurface(QLabel):
    """Keep the idle artwork completely outside the video painting path."""
    def __init__(self, open_file):
        super().__init__()
        self.setObjectName('view')
        self.setAlignment(Qt.AlignCenter)
        self.welcome = QLabel(self)
        layout = QVBoxLayout(self.welcome)
        layout.setContentsMargins(38,0,10,0)
        layout.addStretch(3)
        for text, style in [
            ('AERIAL   /   VIDEO WORKSPACE', 'color:#dec390;font:12px "DejaVu Sans Mono";letter-spacing:2px'),
            ('Ready for <span style="color:#d1e39d">review.</span>', 'font:bold 38px "DejaVu Sans";letter-spacing:-2px'),
            ('Open a video or connect a capture device.', 'color:#c0c9bc;font-size:14px')]:
            item = QLabel(text)
            item.setStyleSheet(style)
            layout.addWidget(item)
        layout.addSpacing(16)
        action = QPushButton('Open file   ↗')
        action.setObjectName('primary')
        action.clicked.connect(open_file)
        action.setFixedSize(154,40)
        layout.addWidget(action)
        layout.addStretch(5)
        self.idle()

    def idle(self):
        self.clear()
        self.welcome.show()
        self.update()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.welcome.setGeometry(self.rect())

    def paintEvent(self,event):
        super().paintEvent(event)
        if self.welcome.isHidden():
            return
        w,h = self.width(), self.height()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor('#20271f'))
        for x in range(24,w,48):
            for y in range(24,h,48):
                painter.drawLine(x-2,y,x+2,y)
                painter.drawLine(x,y-2,x,y+2)
        for i in range(48):
            points = []
            for x in range(1,w,4):
                u = x/w
                ridge = .33*exp(-((u-.84+i*.002)/.19)**2) + .12*exp(-((u-.26)/.24)**2)
                y = .87+i*.008-ridge*(1-i/62)+.021*sin(21*u+i*.12)+.009*sin(60*u-i*.08)
                points.append(QPointF(x,y*h))
            painter.setPen(QColor('#677a50' if i%6==0 else '#35442f'))
            painter.drawPolyline(QPolygonF(points))
        painter.setPen(QPen(QColor('#a2ac8b'),2))
        for x,dx in [(1,14),(w-2,-14)]:
            for y,dy in [(1,14),(h-2,-14)]:
                painter.drawLine(x,y,x+dx,y)
                painter.drawLine(x,y,x,y+dy)
        painter.end()
