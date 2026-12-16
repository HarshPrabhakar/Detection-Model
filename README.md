# Aerial Monitor

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15.0](https://img.shields.io/badge/PyTorch-2.15.0-C84125?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TorchVision 0.29.2](https://img.shields.io/badge/TorchVision-0.29.2-C84125)](https://pytorch.org/vision/)
[![OpenCV 5.1.0.95](https://img.shields.io/badge/OpenCV-5.1.0.95-5145CD?logo=opencv&logoColor=white)](https://opencv.org/)
[![Qt for Python 6.12.1](https://img.shields.io/badge/PySide6-6.12.1-217846?logo=qt&logoColor=white)](https://www.qt.io/qt-for-python)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy 1.18.1](https://img.shields.io/badge/SciPy-1.18.1-2563A6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Linux](https://img.shields.io/badge/Linux-222222?logo=linux&logoColor=FCC624)](https://www.kernel.org/)

A Linux desktop app for reviewing **visible and infrared video** of drones, birds, airplanes and helicopters. Open a recording to follow objects across frames, inspect scores and export detections. Connect a USB camera or capture card for a live preview. Processing runs locally with PyTorch, OpenCV and Qt.

## Quick start

Use a Linux desktop with an NVIDIA GPU and a driver compatible with CUDA 13.2. You’ll also need Git and Python 3.14 with `venv` support available as `python3`. Both trained models and sample videos are included.

**1. Clone the repository.** If you already have a copy, open a terminal in the project folder and skip to step 2.

```bash
git clone --depth 1 https://github.com/saubhagya7dev/Detection-Model.git
cd Detection-Model
```

**2. Create the virtual environment and install dependencies.** The setup script creates `.venv` and installs PyTorch with CUDA 13.2 support and the other dependencies. The app reads the bundled checkpoints directly from `models/`.

```bash
./setup.sh
```

**3. Launch the app with a sample video.** Run this from the project folder each time you want to start the app. It uses the virtual environment directly, so you don’t need to activate it, even in a new terminal.

```bash
.venv/bin/python app.py --source datasets/videos/Video_V/V_DRONE_021.mp4
```

When the video opens, check that the model panel shows **V** and **CUDA**. Click **Open file** and choose `datasets/videos/Video_IR/IR_HELICOPTER_021.mp4` to try infrared. The panel should switch to **IR**.

To start with your own video, run `.venv/bin/python app.py` and click **Open file**.

[Quick start](#quick-start) · [Setup options](#setup-options) · [Desktop controls](#desktop-controls) · [Tracking](#tracking) · [Video export](#video-export) · [Architecture](#architecture) · [Validation](#validation) · [Training](#training) · [Troubleshooting](#troubleshooting)

## Project layout

| Location | Contents |
|---|---|
| [datasets/images/yolo](datasets/images/yolo) | Images and matching YOLO labels used for training and validation |
| [datasets/images/test](datasets/images/test) | Additional **training** images in `img/` and annotations in `xml/`. This folder is included in training and cannot serve as an independent test set. |
| [datasets/images/voc](datasets/images/voc) | Original XML collection retained for reference. Its images already appear in the YOLO collection. |
| [datasets/videos](datasets/videos) | `Video_V/` and `Video_IR/` contain MP4 files alongside their MATLAB labels. The spreadsheet and MATLAB example are in the parent folder. |
| [datasets/audio](datasets/audio) | Original audio clips, excluded from both trainers |
| [examples](examples) | Demo videos and sample images for playback and tests |
| [aerial](aerial) and [hda](hda) | Desktop and training components, and the separate command-line inference package |
| [models](models) | Bundled weights in `models/` and trained checkpoints in `models/versions/` |
| [docs](docs) and [tests](tests) | Reports, screenshots, upstream documentation and automated tests |

## Setup options

- **Model selection** — When opening a recording the desktop app chooses IR for files in `Video_IR` or names starting with `IR_` or `Demo_IR_` (case-insensitive), and V otherwise. It loads the newest completed version for that sensor, then falls back to earlier local paths or bundled weights. The model panel shows the checkpoint, saved epoch when available, and active confidence threshold. For a thermal file named `night.mp4` elsewhere, use **Load .pt** to select the infrared checkpoint. Restart without a manual or configured override to resume automatic selection.
- **Existing models** — Git tracks the bundled `models/V.pt` and `models/IR.pt`. Training writes to numbered subfolders in `models/versions/` and leaves the bundled files intact.
- **Display** — On Ubuntu with X11, install `libxcb-cursor0` if the Qt xcb plugin fails to load. The optional `v4l-utils` package provides detailed camera modes.

![Aerial Monitor reviewing a visible video with drone track 1, its box and score, playback controls and model panel](docs/images/V-review.png)

*Visible video, frame 35 of `V_DRONE_021.mp4`. The model reports a drone at 88.7% confidence. The tracker assigned ID 1.*

![Infrared helicopter detection in the desktop app with a 45 percent score threshold and a 20 by 15 pixel box](docs/images/IR-review.png)

*Infrared video, frame 35 of `IR_HELICOPTER_021.mp4`. The original frame is 320 × 256. The side panel reports box dimensions in source pixels even when the preview is enlarged.*

## Desktop controls

| Task | How to do it |
|---|---|
| Start without a file | Run `.venv/bin/python app.py`. The `live.py` launcher accepts the same options. |
| Inspect a frame | Pause and use **−1** or **+1**. Dragging the timeline pauses playback. **Play** at the end restarts the file. |
| Compare with the source | Toggle **Show model predictions**. Both files and live cameras show boxes on the main image. Turn predictions off for the raw feed. |
| Load a model | Select **Load .pt** and choose a trusted checkpoint. The model panel shows sensor, compute device and minimum score. |
| Review detections | **History** shows up to 500 recently analyzed file frames. **Export JSON** saves that history. Changing the source or model clears it. |
| Save video | Choose raw or **Record analyzed frames only** before clicking **Record**. Stop recording to finalize the MP4. |
| Change window size | **F11** toggles fullscreen. **Escape** returns to the window. |

### Read a prediction

In the first screenshot, `DRONE #1 0.89` combines three separate values.

- **DRONE** is the class predicted for this frame.
- **#1** is a temporary track ID. IDs count tracks allocated in the session. The largest number cannot tell you how many distinct objects appeared.
- **0.89** is the rounded model score. The side panel shows the same value as 88.7%. This score measures model confidence and does not guarantee a correct identification.

The side panel gives the upper-left corner and size in pixels when there is one detection. The JSON export stores two corners instead. Here is the first screenshot's entry with the score rounded for readability.

```json
[
  {
    "frame": 35,
    "predictions": [
      {"frame": 35, "box": [254, 231, 352, 273], "score": 0.88693, "class": "DRONE", "id": 1}
    ]
  }
]
```

Frames start at zero. A box uses `[left, top, right, bottom]`, so this one measures 98 × 42 pixels. An empty `predictions` array means the analyzed frame had no retained detections. A skipped frame has no entry.

## Tracking

The desktop file reviewer and `detector.py predict` use the same tracker for all four classes and both sensors. Live camera analysis shows detections without IDs.

### A real one-frame classification error

These consecutive outputs come from `V_DRONE_021.mp4` processed from frame zero.

| Frame 51 · Drone #1 | Frame 52 · Helicopter #7 | Frame 53 · Drone #1 |
|---|---|---|
| ![Drone track 1 before a missed drone classification](docs/images/track-51.png) | ![The detector briefly misclassifies the drone as a helicopter](docs/images/track-52.png) | ![Drone track 1 recovered after the classification error](docs/images/track-53.png) |

At frame 52, the detector reports a helicopter. The tracker keeps the drone track in memory and assigns the helicopter prediction a separate ID. When the drone label returns, the location and size still match track 1. The original ID returns without hiding the classification error.

```mermaid
flowchart TD
    A[New analyzed file frame] --> B[Expire tracks beyond the gap limit]
    B --> C[Estimate positions from recent motion]
    C --> D[Compare same-class boxes by position, size and age]
    D --> E[Find a one-to-one assignment]
    E --> F[Matched detection keeps its ID]
    E --> G[Unmatched detection gets a new ID]
    E --> H[Unmatched track stays in memory]
    F --> I[Draw current detections and update history]
    G --> I
```

The tracker can bridge **15 missing source frames**, or half a second at 30 FPS. A detection at frame 10 can still match at frame 26 if frames 11 through 25 were missed. Playback skips count toward the same limit. During a gap, the app draws no speculative box for the missing object.

[tracking.py](aerial/tracking.py) estimates velocity from recent matches, limits forward prediction to eight frames and considers the last known position if the object stops. It rejects implausible matches and uses SciPy's linear assignment solver to prevent two detections from taking the same ID. Closely crossing objects, abrupt movement and longer gaps can still break continuity. A backward seek clears active matches. Opening another source or loading a checkpoint starts a new tracker.

## Video export

Desktop recording prioritizes responsive playback. It writes silent MP4 files under `recordings/` by default. The recorder queues up to eight frames, can drop frames when full and stops if free space falls below 256 MiB. Pauses, seeking and skipped analysis can change the saved duration.

The examples below use the bundled weights. For a trained model, use the corresponding active path from `.venv/bin/python -m aerial.versions` with `--weights`.

For **every decodable frame** of a recording, use the command line. Pick a new output path each time because existing output files are replaced.

```bash
.venv/bin/python detector.py predict datasets/videos/Video_V/V_DRONE_021.mp4 --weights models/V.pt --output runs/visible-tracked.mp4
.venv/bin/python detector.py predict datasets/videos/Video_IR/IR_HELICOPTER_021.mp4 --weights models/IR.pt --output runs/infrared-tracked.mp4
```

- With `--output` alone, the command runs without opening a window.
- Add `--show` to watch and save together. Omit `--output` to watch only. In this player, **Space** pauses or resumes and **Q** or **Escape** exits.
- Use `--threshold 0.50` to try a different cutoff. Raising it filters more low-score boxes and can increase misses. The checkpoint supplies the default, with 0.30 for older files.

### USB capture and settings

```bash
.venv/bin/python live.py --list-devices
.venv/bin/python live.py --source /dev/video2 --preview-only
.venv/bin/python app.py --config configs/settings.yaml
```

Replace `/dev/video2` with the listed capture node. For HDMI input, use a compatible USB video capture device. HDMI passthrough alone cannot create a Linux video device.

1. Click **Refresh**, choose the node and check **Modes**.
2. In **Settings**, keep width, height and FPS at zero for device defaults or request a supported mode. Reconnect to apply changes.
3. Click **Connect**, check the actual resolution and frame rate, then use **Load .pt** for the correct sensor.

Edit [configs/settings.yaml](configs/settings.yaml) for persistent defaults. Keep all keys. Relative paths resolve from the repository root.

| Settings | Meaning |
|---|---|
| `source`, `checkpoint` | Empty values start idle and allow automatic file model selection. |
| `width`, `height`, `fps` | Set both dimensions together. Zero selects device defaults. |
| `device` | `auto`, `cpu` or `cuda` for desktop analysis. |
| `overlays`, `fullscreen` | Initial prediction visibility and window mode. |
| `recordings` | Destination directory for MP4 recordings and JSON exports. |
| `retry_seconds`, `log_level` | Camera retry delay from 1 to 120 seconds and logging level. |

## Architecture

```mermaid
flowchart LR
    A[Video file] --> C[OpenCV capture]
    B[USB camera or capture card] --> C
    C --> D[Latest decoded frame]
    D --> E[Qt preview]
    D --> F[Raw recorder]
    D --> G[Analysis worker]
    G --> H[Visible or infrared model]
    H --> I[Filter scores and overlaps]
    I -->|File| J[Track IDs]
    I -->|Live| L[Annotated main view]
    J --> L
    J --> M[History and JSON]
    L --> N[Optional analyzed MP4]
    K --> N
```

The capture thread publishes the most recent frame. The desktop schedules analysis separately so that a slow detector can skip frames while playback continues. The offline prediction command reads frames sequentially and bypasses the desktop queue.

### How a frame becomes a detection

1. **Prepare the input.** OpenCV decodes video. The input helper expands grayscale to three channels and scales unsigned 16-bit arrays to 8-bit when provided. It cannot recover raw temperature values from a rendered thermal recording. The detector resizes to the sensor's square input, converts BGR to RGB and applies ImageNet normalization.
2. **Extract features.** The first 14 MobileNetV2 feature blocks produce a grid with 96 channels. The grid is 26 × 26 for visible images and 16 × 16 for infrared images.
3. **Predict boxes.** A YOLOv2-style head evaluates four anchor sizes per grid cell. Each candidate has four box values, an objectness value and four class scores. Objectness multiplied by the highest class probability gives the displayed score.
4. **Remove duplicates.** The decoder applies the score cutoff and non-maximum suppression across classes at 0.30 intersection over union (IoU). IoU is the area shared by two boxes divided by their combined area. Suppression reduces duplicate labels but can hide nearby overlapping objects.
5. **Display results.** The app converts boxes back to source pixels. File predictions receive IDs, then the overlay renderer looks for label positions that avoid other boxes and labels.

Inference combines adjacent convolution and batch normalization layers and uses channels-last memory layout. The [model comparison](docs/MODEL_RESULTS.md) reports median CPU forward times of 6.9 ms visible and 3.7 ms infrared on the test machine. Video decoding, drawing and display take additional time.

| Source | Responsibility |
|---|---|
| [app.py](app.py) and [live.py](live.py) | Desktop controls, file review, history and launch options |
| [capture.py](aerial/capture.py) | Device enumeration, video reading, recording and settings validation |
| [analysis_worker.py](aerial/analysis_worker.py) | Checkpoint loading, device fallback and frame analysis |
| [detector.py](detector.py) | Model, training, prediction and evaluation |
| [infrared.py](aerial/infrared.py) and [overlay.py](aerial/overlay.py) | Image conversion and label drawing |
| [tracking.py](aerial/tracking.py) | Short-term motion estimates and one-to-one ID matching |
| [metrics.py](aerial/metrics.py) and [compare.py](compare.py) | Per-class counts, threshold selection and model comparison |

## Validation

Both earlier projects shared an encoder and architecture but had different learned detection heads. The current version uses freshly trained heads, sensor-specific score thresholds and overlap filtering across classes.

| Sensor | Original F1 | Upgraded folder F1 | Current F1 | Current precision | Current recall |
|---|---:|---:|---:|---:|---:|
| Visible | 48.2% | 46.9% | **64.0%** | 60.5% | 68.0% |
| Infrared | 44.2% | 43.4% | **59.9%** | 58.7% | 61.2% |

**Precision** measures how many reported detections matched an annotation. **Recall** measures how many annotated objects were found. **F1** is their harmonic mean. The table pools detection counts across classes. These scores do not measure ID continuity.

| Class | Visible precision | Visible recall | Infrared precision | Infrared recall |
|---|---:|---:|---:|---:|
| Drone | 53.7% | 73.4% | 68.5% | 78.0% |
| Bird | 61.1% | 64.7% | 32.6% | 43.5% |
| Airplane | 67.2% | 59.1% | 53.8% | 50.0% |
| Helicopter | 69.7% | 69.7% | 78.6% | 50.0% |

**Where the model struggles.** Visible drone recall fell from 86.2% to 73.4% compared with the original model. Infrared birds still generate more false detections than true positives. The same validation clips helped select the checkpoints and thresholds, so performance on unfamiliar footage may be lower.

These commands evaluate the bundled checkpoints. To evaluate a trained version, replace the path with its checkpoint, for example `models/versions/v0006/V.pt` if available. Each command prints true positives, false positives, false negatives, precision, recall and F1 by class and overall.

```bash
.venv/bin/python detector.py evaluate --weights models/V.pt
.venv/bin/python detector.py evaluate --weights models/IR.pt
```

Evaluation samples every 60th validation frame. A match requires the correct class and **IoU of at least 0.50** against the annotation. That threshold is separate from the 0.30 IoU used to suppress duplicate predictions. Only one detection can match each frame's single annotation. Additional predictions count as false positives, including any real objects left unlabeled.

For a side-by-side comparison, run `.venv/bin/python compare.py` with both `V.pt` and `IR.pt` in each of `runs/original/`, `runs/upgraded/` and `runs/merged/`. See [MODEL_RESULTS.md](docs/MODEL_RESULTS.md) for the individual comparisons and [PERFORMANCE.md](docs/PERFORMANCE.md) for the earlier preview benchmark.

## Training

The training pipeline uses the video files and their paired MATLAB labels. It takes the class from the filename and the location from the annotation. The two sensors train independently. The audio clips are separate research data and are unused by this detector.

```mermaid
flowchart TD
    A[650 videos with label files] --> B[Split videos by sensor and class with seed 42]
    B --> C[Check annotation and video lengths]
    C --> D[503 training clips]
    C --> E[120 validation clips]
    C --> F[27 clips excluded]
    D --> G[Sample every 30 frames and alternate horizontal flips]
    E --> H[Sample every 60 frames without flips]
    G --> I[Cache frozen encoder features]
    I --> J[Train a detection head for each sensor]
    J --> K[Measure per-class F1 at seven thresholds]
    H --> K
    K --> L[Save best epoch and threshold for each sensor]
```

| Sensor | Training clips | Training frames | Validation clips | Validation frames | Excluded clips | Selected epoch |
|---|---:|---:|---:|---:|---:|---:|
| Visible | 220 | 2,407 | 51 | 305 | 14 | 7 of 10 |
| Infrared | 283 | 3,098 | 69 | 410 | 13 | 8 of 10 |

The split reserves roughly 20% of the clips per class before filtering. This keeps frames from the same video together. Clips with no decoded boxes or a frame-count mismatch greater than one are skipped. With a one-frame difference the loader aligns from the start and drops the unmatched tail.

### Model versions

Run `.venv/bin/python -m aerial.versions` to see the local history and active paths. Each training command reserves one numbered folder under `models/versions/`, such as `v0007/`. A completed folder contains:

- `V.pt` for visible training, `IR.pt` for infrared training, or both for a combined video run.
- `manifest.json` with the source checkpoint for each sensor, timestamp, settings, selected epoch, threshold and validation metric when available. Imported checkpoints only have the metadata available at import.

The image trainer (`.venv/bin/python train_images.py`) starts from the newest completed visible checkpoint. Use its `--weights` option to start from a specific file. The video trainer continues each sensor independently. Training starts a new optimizer and schedule. Fine-tuning can change performance on earlier data. Previous checkpoints stay available through **Load .pt** or explicit evaluation paths.

The desktop app and `./run` use the highest completed version number for the requested sensor and its saved threshold. An image run leaves the infrared selection unchanged. Incomplete runs have no manifest and are skipped. A new version can score lower than an earlier version. Compare checkpoints on the same validation set before deciding which to use.

Git ignores `models/versions/` and `runs/`. Back up `models/versions/` to keep local training history. Older installations can still read `runs/versions/`. New runs continue the numbering in `models/versions/`. If `runs/versions/` is a compatibility link, it points to the same files.

Legacy checkpoint links point to specific versions and do not follow future runs. Optional output paths (`train_images.py --output`, `train_videos.py --output-dir`, and `detector.py train --weights`) create links to the new version. Omit them for repeated training.

### Fine-tune both models from video

Run the first command to check the starting weights and decode the sampled frames without training. The second starts training, first on `datasets/videos/Video_V` and then on `datasets/videos/Video_IR`.

```bash
.venv/bin/python train_videos.py --check
.venv/bin/python train_videos.py --epochs 10 --stride 30
```

The trainer updates the detection head using individual frames from all four classes. It keeps every 30th training frame by default and every 60th validation frame. Smaller training strides increase RAM use because the encoder features are cached.

The best validation macro F1 within each run determines the saved checkpoint and threshold per sensor. Both checkpoints become active together after the run completes.

### Rebuild the checkpoints

If `runs/mobilenet.pth` is missing, download the pretrained encoder and verify its checksum before training.

```bash
mkdir -p runs
curl -fsSL https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth -o runs/mobilenet.pth
echo '7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f  runs/mobilenet.pth' | sha256sum -c -
```

Use `--fresh` to initialize a new detection head. Each completed run becomes the default for its sensor.

```bash
.venv/bin/python detector.py train V --fresh --epochs 10 --stride 30
.venv/bin/python detector.py train IR --fresh --epochs 10 --stride 30
.venv/bin/python -m aerial.versions
```

Use **Load .pt** to review any saved version in `models/versions/`.

- **Sampling.** A smaller `--stride` selects more training frames and increases memory use. Validation stays at every 60th frame. Use `--limit` for a small trial with a cap on clips per class in each split.
- **Optimization.** The frozen encoder's features are cached in RAM at half precision. AdamW updates the detection head with a cosine learning rate schedule. Training combines box regression, objectness and class loss with label smoothing.
- **Selection.** After each epoch the trainer checks thresholds of 0.30, 0.45, 0.60, 0.70, 0.80, 0.90 and 0.95. It saves the best mean of the four class F1 scores, giving each class equal weight. A checkpoint stores the sensor, weights, epoch and threshold.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Preview works but there are no boxes | Confirm **Show model predictions** is enabled and the model panel shows the expected sensor. Check the weights path and score cutoff. |
| Thermal file opens with V | Use **Load .pt** for the IR weights or start the filename with `IR_`. |
| Camera is missing or stalls | Check USB data connectivity and device permissions, close other capture apps and refresh the node list. A failed read retries the same path. Reconnect if Linux changes the device number. |
| IDs change after a gap | Check the source frame indices, class label and elapsed frames. The tracker expires after 15 missed frames and resets on backward seeks. |
| Exported video is shorter | Desktop recording can skip frames. Use [offline video export](#video-export) for a complete file pass. |
| GPU status shows a dash | The utilization display relies on `nvidia-smi`. Check the model panel for the device actually running inference. |

The status bar shows system CPU use and application resident memory. **Skipped** counts decoded frames the UI missed. **Last render** measures the interval from decode completion to Qt pixmap assignment. It excludes camera transmission, decoding and screen scanout.

Run the test suite and the separate offscreen playback benchmark from the project root.

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -v
QT_QPA_PLATFORM=offscreen .venv/bin/python -m tests.benchmark
```

The app reads video pixels locally and has no flight control or telemetry interface. A bounding box cannot establish physical distance or collision risk. Keep an independent primary display and review detections manually.

## Dataset and references

The [Svanström drone detection dataset](https://doi.org/10.5281/zenodo.5500576) includes 365 infrared videos, 285 visible videos and 90 audio clips. The dataset description lists 203,328 annotated images across the full video collection. The audio labels are drone, helicopter and background.

- [Video descriptions](datasets/videos/Video_dataset_description.xlsx)
- [MATLAB dataset creation example](datasets/videos/Create_a_dataset_from_videos_and_labels.m)
- [CC0 1.0 license](LICENSE)
- [Related research on visual detection](https://www.mdpi.com/2504-446x/6/11/317)

### Reading the labels in Python (no MATLAB required)

The `.mat` label files use MATLAB Computer Vision Toolbox `groundTruth`
MCOS objects, which `scipy.io.loadmat`, `pymatreader`, and `mat73` cannot
decode (see [Issue #3](https://github.com/DroneDetectionThesis/Drone-detection-dataset/issues/3)).

The project reads labels in Python with
[**mcos-decoder**](https://github.com/bozdemir/mcos-decoder)
([PyPI](https://pypi.org/project/mcos-decoder/),
[DOI 10.5281/zenodo.19728531](https://doi.org/10.5281/zenodo.19728531)).

```bash
.venv/bin/python -m pip install mcos-decoder
```

```python
from mcos_decoder import load_groundtruth

bboxes = load_groundtruth("datasets/videos/Video_IR/IR_DRONE_001_LABELS.mat")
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

### Dataset citations

When using the dataset, cite one of the following works.

- Svanström F. (2020). [Drone Detection and Classification using Machine Learning and Sensor Fusion](https://hh.diva-portal.org/smash/get/diva2:1434532/FULLTEXT02.pdf).
- Svanström F., Englund C. and Alonso-Fernandez F. (2020). [Real-Time Drone Detection and Tracking With Visible, Thermal and Acoustic Sensors](https://arxiv.org/pdf/2007.07396.pdf).
- Svanström F., Alonso-Fernandez F. and Englund C. (2021). [A Dataset for Multi-Sensor Drone Detection](https://www.sciencedirect.com/science/article/pii/S2352340921007976#!).

For dataset questions, contact [DroneDetectionThesis@gmail.com](mailto:DroneDetectionThesis@gmail.com).
