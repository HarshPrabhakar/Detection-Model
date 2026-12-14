# Aerial Monitor

Local Linux desktop preview for USB video capture and file review. The original
training, evaluation and prediction commands remain available below.

## Quick start

From this repository on the prepared computer, run

```bash
.venv/bin/python app.py --source Data/Video_V/V_DRONE_017.mp4
.venv/bin/python live.py --list-devices
.venv/bin/python app.py
```

On a fresh Linux installation use Python 3.14, create the virtual environment
and install requirements. For CPU-only PyTorch follow the CPU wheel instructions
in the rebuild section before installing requirements.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

The desktop needs a working Qt display backend. Native Wayland was tested here.
For X11 on Ubuntu install libxcb-cursor0 if the xcb plugin fails to load.
Install the optional Linux package v4l-utils for detailed format, resolution and
frame rate listings in **Modes** and the CLI. Enumeration and playback work
without it.

## Connect a video source

```text
GCS video output → HDMI IN on compatible UVC capture device
                     ├─ HDMI passthrough → existing monitor
                     └─ USB → Linux V4L2 → capture thread → latest frame → Qt preview
                                              ├─ bounded queue → raw MP4
                                              └─ optional inference → prediction view
                                                                        └─ analyzed MP4
```

Confirm the actual output and capture functionality on your equipment.
HDMI passthrough alone cannot provide a USB video device. The app reads
pixels locally and has no flight control or telemetry interface.

1. Choose **Refresh**, select the capture node, and inspect **Modes**.
2. Under **Settings**, leave width, height and FPS at zero for device defaults
   or request a supported mode. Changes apply on the next connection.
3. Click **Connect**. Check the actual dimensions and nominal FPS.
   If no node appears, check the USB data connection and video permissions.
   Close other camera apps if the node is busy. A failed live read retries
   the same path. Refresh and reconnect if Linux assigns a new node.
   A stalled feed is hidden after two seconds without a decoded frame.
   A capture card can itself repeat a frozen image. That is not detectable
   from read success alone.
4. **Open file** switches to local video. Pause, drag the timeline or step
   one frame at a time. Seeking pauses playback. Play at EOF restarts.
   F11 toggles fullscreen and Escape restores the window.
5. **Load .pt** accepts a trusted detector.py checkpoint with sensor and
   state fields. Choose the matching visible or infrared model. A missing
   or invalid model leaves preview available. For files, the main view shows the analyzed frame with boxes, class,
   confidence percentage and temporary IDs. The side panel lists scores.
   Disable **Show model predictions** to see the original frame. Scores below
   30% are hidden. Inference can skip frames during playback. For camera
   inputs the large preview remains raw with separate analysis.
   Predictions are unverified. The two root demo files may already contain
   labels. Use Data/Video_V or Data/Video_IR for clean input.
6. During file review, temporary IDs match overlapping same-class boxes on
   consecutive analyzed frames. They can change across misses, crossings
   and seeks. They are not persistent identities. **History** and **Export
   JSON** cover the most recent 500 analyzed file frames in the current
   review, using zero-based indices and pixel corner coordinates. Switching
   sources or loading another model resets history. No live IDs are assigned.
7. **Record** writes a silent re-encoded MP4 without application overlays.
   Select **Record analyzed frames only** before starting for the annotated
   stream. Stop recording to finalize the file. Source changes and shutdown
   also finalize recording. Files use exclusive timestamp names. Recording
   stops on low space (256 MiB reserve). Source FPS is used for playback
   (30 fallback). Skipped frames, pauses, seeks and sparse inference can
   change video duration. For every frame of a file use detector.py predict
   with --output as documented below.

Both entry points accept the same options. Replace the example device path
with the actual enumerated node. The weights example requires a trained file.

```bash
.venv/bin/python live.py --source /dev/video2 --preview-only
.venv/bin/python live.py --source Data/Video_V/V_DRONE_017.mp4 --weights runs/V.pt
.venv/bin/python app.py --config configs/settings.yaml
```

Edit [settings.yaml](configs/settings.yaml) for persistent defaults. Keep all
keys. Paths in YAML are relative to the repository or absolute. Empty source starts idle. With an empty checkpoint setting, opening a
file automatically tries runs/IR.pt for IR_ or Demo_IR_ filenames and runs/V.pt
otherwise. Use **Load .pt** to override this selection for the session, or
--preview-only to skip automatic loading. Trained checkpoints are local and
ignored by Git. Rebuild them using the commands below on a new checkout. Device accepts auto, cpu or cuda with CPU fallback.
Retry interval accepts 1–120 seconds. Recordings and JSON default to recordings/.
The GPU readout uses nvidia-smi when available. RAM is application RSS, CPU is
system utilization. Skips count decoded frames missed by the UI, excluding
camera or transport losses. Last render measures decode completion to Qt
pixmap assignment. It excludes transmission, decode and monitor scanout.
Analysis time includes worker scheduling and result pickup.

## Verification and limitations

```bash
.venv/bin/python -m unittest -v
QT_QPA_PLATFORM=offscreen .venv/bin/python -m tests.benchmark
```

See [local verification report](PERFORMANCE.md). No inference result should
be used to infer physical distance or collision risk. Keep the primary GCS
display independent.

---

# Drone-detection-dataset
Dataset containing IR, visible and audio data that can be used to train and evaluate drone detection sensors and systems.

Video labels: Airplane, Bird, Drone and Helicopter.
Audio labels: Drone, Helicopter and Background.

The dataset contains 90 audio clips and 650 videos (365 IR and 285 visible). If all images are extracted from all the videos the dataset has a total of 203328 annotated images.

Free to download, use and edit.
Descriptions of the videos are found in "Video_dataset_description.xlsx".
The videos can be used as they are, or together with the respective label-files.
The annotations are in .mat-format and have been done using the Matlab video labeler.
Some instructions and examples are found in "Create_a_dataset_from_videos_and_labels.m"

## Reading the labels in Python (no MATLAB required)

The `.mat` label files use MATLAB Computer Vision Toolbox `groundTruth`
MCOS objects, which `scipy.io.loadmat`, `pymatreader`, and `mat73` cannot
decode (see [Issue #3](https://github.com/DroneDetectionThesis/Drone-detection-dataset/issues/3)).

You can now read the labels in pure Python with
[**mcos-decoder**](https://github.com/bozdemir/mcos-decoder)
([PyPI](https://pypi.org/project/mcos-decoder/),
[DOI 10.5281/zenodo.19728531](https://doi.org/10.5281/zenodo.19728531)):

```bash
pip install mcos-decoder
```

```python
from mcos_decoder import load_groundtruth

bboxes = load_groundtruth("Data/Video_IR/IR_DRONE_001_LABELS.mat")
# → list[(x, y, w, h) | None] of length n_frames
# Each entry is the per-frame bbox in pixels, or None when target absent.

for frame_idx, bbox in enumerate(bboxes, start=1):
    if bbox is None:
        print(f"Frame {frame_idx}: target absent")
    else:
        x, y, w, h = bbox
        print(f"Frame {frame_idx}: bbox=({x:.1f}, {y:.1f}, {w:.1f}, {h:.1f})")
```

The decoder has been validated on all 365 IR sequences across the four
target classes (AIRPLANE, BIRD, DRONE, HELICOPTER) — bbox counts match
the official MATLAB reference. See
[mcos-decoder/README.md](https://github.com/bozdemir/mcos-decoder#readme)
for details.

Please cite:  
"Svanström F. (2020). Drone Detection and Classification using Machine Learning and Sensor Fusion".
[Link to thesis](https://hh.diva-portal.org/smash/get/diva2:1434532/FULLTEXT02.pdf)  
or  
"Svanström F, Englund C and Alonso-Fernandez F. (2020). Real-Time Drone Detection and Tracking With Visible, Thermal and Acoustic Sensors".
[Link to ICPR2020-paper](https://arxiv.org/pdf/2007.07396.pdf)  
or  
"Svanström F, Alonso-Fernandez F and Englund C. (2021). A Dataset for Multi-Sensor Drone Detection".
[Link to Data in Brief](https://www.sciencedirect.com/science/article/pii/S2352340921007976#!)

[![DOI](https://zenodo.org/badge/doi/10.5281/zenodo.5500576.svg)](http://dx.doi.org/10.5281/zenodo.5500576)

Contact:  
DroneDetectionThesis@gmail.com

## Local PyTorch detector

This implementation uses a frozen ImageNet MobileNetV2 encoder, a custom
YOLOv2-style anchor head and a simplified loss. It approximates the visual
detectors described in the [related paper](https://www.mdpi.com/2504-446x/6/11/317).
It does not reproduce the MATLAB model, audio classifier or sensor fusion.
The two checkpoints are independent. Use IR for infrared and V for visible video.

### Run locally

From the project root with the prepared environment and checkpoints, run

```bash
.venv/bin/python detector.py predict Data/Video_IR/IR_DRONE_001.mp4 --weights runs/IR.pt --output runs/IR-demo.mp4
.venv/bin/python detector.py predict Data/Video_V/V_DRONE_017.mp4 --weights runs/V.pt --output runs/V-demo.mp4
.venv/bin/python detector.py evaluate --weights runs/IR.pt
.venv/bin/python detector.py evaluate --weights runs/V.pt
```

Prediction writes a silent MP4 with class and score overlays for detections
above the default score threshold of 0.3. Existing output files are replaced.
Evaluation reports drone-only frame detections at IoU ≥ 0.5, using every
60th frame in the validation videos. These videos also select the checkpoint,
so these figures are validation estimates. Example videos may be training clips.

### Rebuild locally

Tested with Python 3.14 on Linux CPU. Generated files in runs/ and the
virtual environment are ignored by Git. On a fresh checkout run

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
mkdir -p runs
curl -fsSL https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth -o runs/mobilenet.pth
echo '7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f  runs/mobilenet.pth' | sha256sum -c -
.venv/bin/python detector.py train IR --weights runs/IR.pt
.venv/bin/python detector.py train V --weights runs/V.pt
```

Training uses 256×256 IR or 416×416 visible frames, four filename-derived
classes and one annotated object per frame. A seeded split reserves roughly
20% of videos per class before filtering. Clips with no decoded boxes or a
frame-count discrepancy above one are skipped. For a difference of one,
alignment starts at frame one and the unmatched tail is discarded.
The default 10 epochs use every 60th frame and keep the lowest validation
loss. Features are cached in RAM. Smaller strides increase memory use.

### Live preview

Omit --output to watch detection during playback without saving a file.
Press Space to pause or resume, and Q or Escape to exit. Playback follows
the source frame rate when inference is fast enough.

```bash
.venv/bin/python detector.py predict Data/Video_V/V_DRONE_031.mp4 --weights runs/V.pt
```

Add `--show --output runs/preview.mp4` to watch and save together.
With --output alone, processing runs without a window.
