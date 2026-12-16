"""Repository paths shared by the desktop app and training scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs"
IMAGES = ROOT / "datasets" / "images"
VIDEOS = ROOT / "datasets" / "videos"
