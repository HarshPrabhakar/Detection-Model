"""Run with QT_QPA_PLATFORM=offscreen python -m tests.benchmark."""
import time
start = time.monotonic()
import tempfile
import statistics
import cv2
from app import QApplication, Console, ROOT, STYLE, settings

with tempfile.TemporaryDirectory() as folder:
    app = QApplication([])
    app.setStyleSheet(STYLE)
    window = Console(dict(settings(), recordings=folder, checkpoint='', source=''))
    window.show()
    window.start(str(ROOT/'datasets/videos/Video_V/V_DRONE_017.mp4'))
    source = window.source
    ages, memory = [], []
    last = 0
    while time.monotonic() - start < 20:
        app.processEvents()
        if window.last != last:
            if not last:
                print('startup', time.monotonic()-start)
                window.rec.click()
                writer = window.writer
                begin = time.monotonic()
            last = window.last
            ages.append(window.age)
            memory.append(window.process.memory_info().rss/2**20)
        if source.paused.is_set():
            break
        time.sleep(.001)
    elapsed = time.monotonic() - begin
    print(window.mode.text(), window.system.text(), window.stats.text())
    print('elapsed, source frames, renders, skipped', elapsed, source.count, len(ages), window.dropped)
    print('render age median/p95', statistics.median(ages), statistics.quantiles(ages,n=20)[18])
    print('rss first/last/max',memory[0],memory[-1],max(memory))
    window.close()
    reader = cv2.VideoCapture(str(writer.path))
    n = 0
    while reader.read()[0]:
        n += 1
    reader.release()
    print('written, decoded, skipped',writer.count,n,writer.drops)
