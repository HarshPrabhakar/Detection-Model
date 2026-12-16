# Local verification · 14 December 2026

Linux, Python 3.14.4, 24 logical CPUs visible, 14 GiB RAM, approximately
169 GiB free on the project volume at audit. Existing virtual environment
contained PyTorch, torchvision, pygame, OpenCV and mcos-decoder. Installed
Qt Essentials, psutil and PyYAML in that environment. Pip dependency checks
passed. PyTorch reported no CUDA and nvidia-smi could not contact the driver.

## Preview and recording

A short offscreen Qt run used datasets/videos/Video_V/V_DRONE_017.mp4 at 640 × 512,
30 FPS with CPU playback, no inference, and a temporary MP4 writer.

| Measurement | Observed |
|---|---|
| Time from benchmark module startup to first preview | 246 ms |
| Playback duration | 10.92 s |
| Frames read / preview updates | 328 / 328 |
| Capture / preview update rate in last reporting interval | 30 / 30 FPS |
| Preview skips / writer queue drops | 0 / 0 |
| Decoded frame to Qt update, median / 95th percentile | 6.7 / 10.5 ms |
| Frames recorded after first preview / decoded on readback | 327 / 327 |
| System CPU at final sample | 2.5% |
| Process RSS first / last / peak sampled | 135.7 / 159.0 / 159.4 MiB |
| GPU utilization | Unavailable |

A separate native Wayland smoke test reached frame sequence 79 and closed
automatically. Ten automated tests passed, including the three original
detector tests, simulated disconnect and retry, file navigation, queue bounds,
low disk handling, checkpoint errors, review IDs, recording, shutdown and JSON
export. Randomly initialized test weights only check the integration path.

No camera node, trained IR/V checkpoint or working CUDA device was available.
The exact ORQA interface, HDMI capture modes, physical disconnect behavior,
GPU throughput, detection accuracy, long-session memory stability and
camera-to-screen latency remain unverified. The optional v4l2-ctl utility was
absent. The short file benchmark is not a live hardware measurement.

## Recorded-video overlay follow-up

After the preview benchmark, both models trained locally for 10 epochs
using the default split and stride. The app loaded runs/V.pt and runs/IR.pt
automatically when switching between V_DRONE_017 and IR_DRONE_146. Both
produced scored overlays on the main view. Several IR boxes overlapped
and predicted different classes for the same region. Confidence scores
are model outputs and do not establish correctness. The expanded suite
passed 11 tests. The preview benchmark above excludes inference.
