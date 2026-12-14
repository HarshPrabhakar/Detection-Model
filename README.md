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
