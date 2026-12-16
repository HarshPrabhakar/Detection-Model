"""Terminal progress shared by image and video training."""
import os
import shutil
import sys
from datetime import datetime
from time import monotonic

INTERACTIVE = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
COLOR = INTERACTIVE and "NO_COLOR" not in os.environ


def style(text, code):
    return f"\033[{code}m{text}\033[0m" if COLOR else text


def duration(seconds):
    hours, rest = divmod(round(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def log(message, code="0"):
    stamp = datetime.now().strftime("[%H:%M:%S]")
    print(style(stamp, "2"), style(message, code), flush=True)


class Progress:
    """Refresh one terminal line, or emit one summary per phase in log files."""

    def __init__(self, phase, count):
        self.phase = phase
        self.count = count
        self.started = monotonic()
        self.last = None

    def update(self, done, average):
        now = monotonic()
        finished = done == self.count
        if not finished and (not INTERACTIVE or
                             (self.last is not None and now - self.last < .15)):
            return
        self.last = now
        elapsed = max(now - self.started, 1e-6)
        rate = done / elapsed
        fraction = done / self.count
        stamp = datetime.now().strftime("[%H:%M:%S]")
        prefix = f"{stamp} {self.phase:<8} "
        stats = f" {fraction:5.1%}  {done}/{self.count}  loss {average:.4f}"
        timing = ("in " + duration(elapsed) if finished else
                  "ETA " + duration((self.count - done) / rate))
        width = shutil.get_terminal_size().columns - 1
        if width >= 92:
            stats += f"  {rate:.1f} img/s"
        stats += "  " + timing
        size = min(32, width - len(prefix) - len(stats))
        filled = int(size * fraction)
        bar = (style("█" * filled, "36") + style("░" * (size - filled), "2")
               if size >= 6 else "")
        line = style(prefix, "2") + bar + stats
        if INTERACTIVE:
            if len(prefix) + len(stats) > width:
                line = f"{self.phase} {fraction:.0%}  loss {average:.4f}  {timing}"[:width]
            line = "\r\033[2K" + line
        print(line, end="\n" if finished else "", flush=True)
