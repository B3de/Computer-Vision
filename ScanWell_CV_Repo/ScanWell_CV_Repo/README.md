# ScanWell — Vision-Based Fall Detection and Mobility Monitoring

**Computer Vision Course & Senior Project Prototype**  
**Team:** Abdullah Alhussain & Jasim Alfadhli | **Adviser:** Dr. Shahabuddin Muhammad  
**Institution:** Prince Mohammed Bin Fahd University (Fall 2026)

ScanWell is a privacy-preserving, local computer vision prototype for real-time human pose estimation, skeletonization, standing/seated posture classification, activity tracking, and fall detection with confirmation and CSV event logging. It runs on a single fixed, upright webcam or a constant-frame-rate video using OpenCV and Google's pretrained MediaPipe Pose Landmarker Lite model, processing frames strictly in volatile memory without storing raw video.

> **Disclaimer:** This repository is an experimental computer vision prototype for academic evaluation, not a clinically validated medical or emergency-monitoring device.

---

## Repository Structure

```text
ScanWell_CV/
├── main.py                     # CLI entry point: webcam/video capture, HUD overlay, CSV event logging
├── requirements.txt            # Pinned Python 3.12 dependencies (MediaPipe, OpenCV, NumPy)
├── README.md                   # Setup, architecture, and reproducibility guide
├── EVALUATION.md               # Manual webcam/video evaluation checklist and protocol
├── scanwell/
│   ├── __init__.py             # Package metadata
│   ├── model.py                # Official MediaPipe Pose Landmarker Lite downloader & validator
│   ├── pose.py                 # Synchronous VIDEO-mode MediaPipe Pose Landmarker wrapper
│   ├── drawing.py              # OpenCV skeleton & HUD overlay renderer
│   └── analysis.py             # Geometric feature extraction, posture classification, & fall state machine
├── scripts/
│   └── run_benchmark.py        # Reproducible synthetic kinematic benchmark & skeleton frame generator
└── tests/
    └── test_analysis.py        # Pure-Python unit tests for geometry & temporal state machine
```

---

## Setup Instructions (Python 3.12)

### Windows (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scanwell.model
.\.venv\Scripts\python.exe main.py
```

### Linux / Jetson Orin
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python3 -m scanwell.model
python3 main.py --backend auto
```

*Note:* `python -m scanwell.model` downloads the official pretrained `pose_landmarker_lite.task` bundle (~6 MB) from Google Storage into `models/pose_landmarker_lite.task` and verifies its integrity. Official documentation: [Google MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).

---

## Running Live & Recorded Inference

- **Live webcam:** `python main.py` (press `Q` to quit; try `--camera 1` or `--backend auto` if needed).
- **Recorded constant-frame-rate video:**
  ```bash
  python main.py --video "path/to/clip.mp4"
  python main.py --video "path/to/clip.mp4" --headless
  ```
- **CSV Event Logging:** Logs are written to `logs/<timestamp>_events.csv` with columns:
  `source_elapsed_s, event, posture, activity, torso_tilt_deg, hip_speed_torso_per_s`

---

## Reproducing Key Results

1. **Run the Unit Test Suite** (pure Python, no webcam or model file required):
   ```bash
   python -m unittest discover -s tests -v
   ```
   Verifies 7 core geometric and temporal state-machine behaviors (fall detection, non-repeated alert latching, already-horizontal suppression, no-drop suppression, lost-pose candidate cancellation, upright recovery reset, and still/moving activity proxy).

2. **Run the Synthetic Kinematic Benchmark** (reproduces report metrics, CSV logs, and skeleton frames):
   ```bash
   python scripts/run_benchmark.py
   ```
   Outputs:
   - Posture classification accuracy & confusion matrix across 25 jittered synthetic pose samples (`STANDING`, `BENT KNEES / SEATED`, `UPRIGHT`, `HORIZONTAL`, `LEANING / OTHER`).
   - Event-level fall detection metrics (`TP`, `FP`, `FN`, `TN`, Precision, Recall, F1) across 8 synthetic 30 Hz temporal sequences.
   - Sample CSV log in `logs/benchmark_events.csv` and annotated OpenCV frames in `benchmark_outputs/`.

3. **Live / Video Evaluation Protocol:** Follow `EVALUATION.md` to record real-world FPS, usable pose percentage, and event-level Precision/Recall on consented video clips.

---

## Computer Vision Pipeline Summary

1. **Pose Estimation & Skeletonization:** OpenCV captures BGR frames; MediaPipe receives RGB frames in `VIDEO` mode and estimates 33 body landmarks. Confident, in-frame landmarks (`min(visibility, presence) >= 0.5`) are rendered as a 2D skeleton overlay.
2. **Geometric Feature Extraction (`scanwell/analysis.py`):**
   - **Torso Tilt:** Angle of the shoulder-midpoint to hip-midpoint vector relative to vertical (`atan2(|dx|, |dy|)` in degrees).
   - **Knee Flexion:** Interior angle at visible knee joints (`hip-knee-ankle`).
   - **Posture Classification:** `HORIZONTAL` (tilt >= 60°), `STANDING` (tilt <= 35°, upright, knee >= 150°), `BENT KNEES / SEATED` (tilt <= 45°, upright, knee <= 125°), `UPRIGHT` (tilt <= 35°, knees occluded), `LEANING / OTHER`, or `UNKNOWN`.
   - **Activity Proxy:** Hip-center displacement normalized by earlier torso length and elapsed time (`>= 0.25 torso/s` -> `MOVING`, else `STILL`).
3. **Fall Detection & Confirmation State Machine:**
   - **Candidate (`CHECKING FALL`):** Triggered when `HORIZONTAL` follows an upright posture within `1.5 s` with downward hip drop `>= 0.5` torso lengths.
   - **Confirmation (`POSSIBLE FALL (LATCHED)`):** Triggered if `HORIZONTAL` persists for `>= 0.7 s`. Logs a single `POSSIBLE_FALL` event to CSV and remains latched until upright recovery persists for `>= 0.5 s`. Missing landmarks cancel an unconfirmed candidate.
