# Visible and infrared detector comparison

Both supplied projects use the same MobileNetV2 encoder weights, image sizes,
anchors, class order and head architecture. The learned heads differ. I ran
each project's own model and decoder on identical primary-project validation
frames. The primary version had higher overall F1 for both sensors. The other
version had slightly higher bird and drone F1 on each sensor.

## Results

Every 60th frame from the seeded validation videos was scored. A true positive
needs the right class and at least 0.50 intersection over union with the box.
At most one detection can match the single annotation on each frame. Extra
detections count as false positives, including any real objects left unlabeled.
The tables pool counts over frames. P means precision and R means recall.

| Sensor | Model | P | R | F1 |
|---|---|---:|---:|---:|
| Infrared | Primary | 34.2% | 62.8% | 44.2% |
| Infrared | Upgraded | 33.4% | 61.7% | 43.4% |
| Infrared | Retrained | 58.7% | 61.2% | 59.9% |
| Visible | Primary | 36.9% | 69.8% | 48.2% |
| Visible | Upgraded | 35.3% | 69.8% | 46.9% |
| Visible | Retrained | 60.5% | 68.0% | 64.0% |

### Retrained checkpoints by class

| Class | Infrared P | Infrared R | Infrared F1 | Visible P | Visible R | Visible F1 |
|---|---:|---:|---:|---:|---:|---:|
| Airplane | 53.8% | 50.0% | 51.9% | 67.2% | 59.1% | 62.9% |
| Bird | 32.6% | 43.5% | 37.3% | 61.1% | 64.7% | 62.9% |
| Drone | 68.5% | 78.0% | 73.0% | 53.7% | 73.4% | 62.0% |
| Helicopter | 78.6% | 50.0% | 61.1% | 69.7% | 69.7% | 69.7% |

Overall precision improved at a small cost in overall recall. The visible
drone recall drop is larger, from 86.2% to 73.4%. Infrared birds still
produce more false detections than true positives. The held-out videos
also selected the checkpoints and thresholds, so these validation results
may overestimate performance on new footage. The upgraded checkpoints'
original training split was not independently verified.

### Training and evaluation

| Sensor | Train clips | Train frames | Validation clips | Validation frames | Skipped clips | Epoch selected | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| IR | 283 | 3,098 | 69 | 410 | 13 | 8 | 0.45 |
| V | 220 | 2,407 | 51 | 305 | 14 | 7 | 0.30 |

All 650 videos were considered. Clips with empty or unreliable labels were
skipped. For each sensor, a new head trained for 10 epochs on CPU using a
frozen ImageNet encoder. Every 30th training frame was sampled. The selection
criterion was mean per-class F1 across seven score thresholds. The supplied
models used their original 0.30 threshold and class-specific suppression.
The merged decoder suppresses overlaps across classes. This can remove
valid detections when objects overlap.

With merged suppression and the same threshold search, the primary weights
reached 52.2% IR and 57.7% visible overall F1. The upgraded weights reached
49.6% and 54.8%. With original suppression and a 0.30 threshold, the new
weights alone reached 56.5% and 58.2%.

On this CPU, median single-frame forward time over 100 warmed iterations
fell from 10.7 to 3.7 ms for IR and 20.7 to 6.9 ms for visible with fused
layers and channels-last layout. These are model-only timings under variable
system load. They exclude decoding, preprocessing, drawing and display.
All 16 automated tests passed. Both generated demo videos decoded fully
(313 IR and 328 visible frames). No CUDA or physical camera test was run.

### Local files

The app uses runs/IR.pt and runs/V.pt. The supplied versions are preserved in
runs/original and runs/upgraded. Training logs, comparison logs, selected
weights and demo videos are in runs/merged. Git ignores runs, so keep a copy
when moving the project. To repeat the comparison with these three folders, run

```bash
.venv/bin/python compare.py
```
