# HDA visual detector

Run a photo, recording or authorized live feed through one of two local
MobileNetV2 detectors with YOLOv2-style heads. The labels are DRONE, BIRD,
AIRPLANE and HELICOPTER. The model only recognizes these categories.

## Start here

This folder has its own CUDA-enabled environment. The launcher selects it even if
another virtual environment is active. From a Linux desktop terminal run

```sh
cd "$HOME/Documents/Code_saub/Optimized CV model HDA dd"
./run examples/visible.mp4
```

Space pauses or resumes playback. Q, Escape or closing the window exits.
A photo stays open until you dismiss it. Use Ctrl+C in a terminal to stop
a stream. Use unique filenames because existing outputs are protected.

## GPU inference

Both launchers select CUDA when available and print the selected device.
Use `./run examples/visible.mp4 --device cuda` or
`./run-ir examples/thermal.mp4 --device cuda` to require NVIDIA acceleration.
Use `--device cpu` to override automatic selection.
Model inference and box decoding run on the selected device. File decoding,
image preparation, drawing and video encoding still use the CPU.
The default installer targets CUDA 13.2. Use `./setup.sh cpu` on CPU-only hosts.

## Infrared inputs

Use `./run-ir` to select models/IR.pt. This is equivalent to `./run SOURCE --sensor IR`.
Choose the camera's thermal channel explicitly when a controller provides separate
visible and infrared feeds. Use the actual playback URL in place of the example.

```sh
./run-ir examples/thermal.png
./run-ir examples/thermal.mp4
./run-ir examples/thermal.mp4 --show --output outputs/ir-session.mp4
./run-ir 0
./run-ir "rtsp://192.0.2.10:8554/thermal"
```

For photos, unsigned 16-bit PNG and TIFF values are stretched from the
image minimum and maximum to 8-bit intensity before inference. Grayscale
is expanded to three channels. Flat 16-bit images become black. Outputs
are display images without temperature calibration. Original files remain
unchanged. Prefer grayscale thermal imagery resembling the training clips.
Rendered video and camera inputs use OpenCV's decoded frames. Proprietary
raw packets and radiometric metadata require a vendor decoder. Near-IR
night vision and false-color thermal accuracy have not been validated.

## Inputs and outputs

```sh
# Watch a photo or save a thermal result
./run examples/visible.png
./run examples/thermal.png --sensor IR --output outputs/infrared.png

# Watch a recording and save the annotated frames and detection data
./run examples/visible.mp4 --show --output outputs/session.mp4 --jsonl outputs/session.jsonl

# Read the first local camera or USB capture device
./run 0

# Process the first 100 frames without opening a window
./run examples/visible.mp4 --limit 100 --jsonl outputs/first100.jsonl
```

Quote paths containing spaces. JPEG, PNG, BMP, WebP and TIFF photos are
read as 8-bit color. Video codecs depend on OpenCV's FFmpeg build.
Use the default V for ordinary imagery and IR for rendered thermal imagery.
See infrared inputs above for 16-bit photos. The default score threshold is 0.3.
Use `--threshold 0.5` to hide lower scores. Scores are uncalibrated.
JSONL contains a 1-based processed frame counter and detections with label,
score and xyxy pixel coordinates from the top left. Saving suppresses the
window unless --show is supplied. MP4 files have no audio.

## Drone video input

Check what the drone controller or ground station exports. Connect this
computer to the authorized network carrying the video. Replace the entire
example URL with the actual playback URL from the controller or media server.
These are examples with reserved addresses, not configured endpoints.

```sh
./run "rtsp://192.0.2.10:8554/live"
./run "http://192.0.2.10:8080/video"
./run "udp://0.0.0.0:5600" --sensor IR
```

RTSP and HTTP MJPEG are pull inputs. For UDP the sender must be configured
to send a decodable stream such as MPEG-TS to this computer's IP and port.
For a controller with HDMI output, connect a UVC capture adapter and use
its camera index, for example `./run 1`. Proprietary apps and RTMP push-only
outputs need a compatible vendor bridge or media server first. This program
reads video only. It sends no flight commands.

Live mode keeps the newest pending frame, discards stale ones and retries
failed connections three times. Source buffering may still add latency.
Live recordings use the source FPS or 30 FPS fallback, so their duration
can differ from wall time. For a missing feed check the same URL in a
video player, confirm the network route and verify codec support.
Use --jsonl or --output without --show on a headless computer.

## Maintenance and verification

- detect.py owns the CLI, display and output writers.
- hda/model.py contains the model, preprocessing, decoding and drawing.
- hda/sources.py handles files, cameras and streams.
- models/V.pt and models/IR.pt are copied checkpoints from Drone-detection-dataset/runs.
  Keep them with the Python code. They are state dictionaries.
- examples/ contains V_DRONE_031 and frames from that clip and IR_DRONE_001
  from the [Svanström dataset](https://doi.org/10.5281/zenodo.5500576).
  See examples/LICENSE. Generated results belong under outputs/.

On another Linux machine copy the project without .venv and outputs.
Use Python 3.14 with venv support and internet access for installation.
Run these commands from the project directory.

```sh
./setup.sh
sha256sum -c models/SHA256SUMS
.venv/bin/python -m unittest discover -s tests -v
```

The tests cover both photo models, recorded video and a local HTTP MJPEG
camera with a virtual display. A physical drone and RTSP/UDP endpoints
were unavailable for verification.

## Model limits

These are existing research baselines. On sampled validation frames from
the original project, visible drone precision/recall was 34.6%/85.3% and
thermal was 43.9%/76.3% at score 0.3 and IoU 0.5. Duplicate boxes, false
positives and missed objects occur. An airborne camera looking down sees
different scenes than the original dataset. Accuracy on that footage is
unknown. Review results manually and avoid safety-critical use.
