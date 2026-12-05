<div align="center">

# 🌲🔥 AI Wildlife & Fire Surveillance System

**Real-time detection of forest fires, wildlife and intruders from a camera feed, with prioritised alerts.**

[![Live demo](https://img.shields.io/badge/%E2%96%B6%20live%20demo-open%20camera-brightgreen)](https://satya12214747.github.io/wildlife-monitoring-yolov8/)
[![CI](https://github.com/satya12214747/wildlife-monitoring-yolov8/actions/workflows/ci.yml/badge.svg)](https://github.com/satya12214747/wildlife-monitoring-yolov8/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![YOLOv8](https://img.shields.io/badge/model-YOLOv8s-purple)
![License](https://img.shields.io/badge/license-MIT-green)

### [▶ Try the live demo: open your camera in the browser](https://satya12214747.github.io/wildlife-monitoring-yolov8/)

<sub>No install needed. Both models run on your device, so the video never leaves it.</sub>

<img src="docs/images/demo_output.jpg" width="720" alt="Annotated output of the surveillance system">

</div>

---

## Table of contents

- [Overview](#overview)
- [Live demo](#live-demo)
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Model performance](#model-performance)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [License](#license)

## Overview

Forest rangers cannot watch every camera all the time. This project turns any webcam, CCTV stream or video file into an automated watcher that:

1. spots **fire** early,
2. recognises **10 wildlife species**, flagging dangerous ones (tiger, bear), and
3. detects **people entering a protected zone** (a possible poaching sign),

then raises on-screen banners and an audible alarm, ranked by severity.

It combines two YOLOv8 models: a **custom YOLOv8s** model trained on 11 classes (10 animals + fire) and the **pretrained COCO YOLOv8n** model, used only for its `person` class.

## Live demo

**https://satya12214747.github.io/wildlife-monitoring-yolov8/**

Open the link, click **Start camera** and allow camera access. It works on laptops and phones; use **Switch camera** on a phone for the back camera. You can also upload an image or video, or try the sample image.

- **Runs entirely in the browser.** Both models are converted to ONNX and run with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), on WebGPU when available and WebAssembly otherwise. Nothing is uploaded to a server.
- **Same logic as `final_demo.py`:** 5-frame fire confirmation, dangerous-animal and intrusion alerts, an alarm sound, and adjustable thresholds.
- **Deployed automatically.** The [`pages.yml`](.github/workflows/pages.yml) workflow exports `weights/*.pt` to ONNX, checks the exported models, and publishes [`web/`](web) to GitHub Pages on every push.

> **No tiger handy?** Point the camera at an animal or fire photo shown on another screen.

## Features

| | Feature | Details |
|---|---|---|
| 🔥 | **Fire detection with confirmation** | Fire must appear in **5 consecutive frames** before the alarm fires, cutting false alarms from a single noisy frame. |
| 🐅 | **Dangerous-animal alerts** | Tiger and bear trigger an orange alert; other species are logged in green. |
| 🚷 | **Protected-zone intrusion** | A configurable polygon (defined as fractions of the frame, so it fits any resolution). A person whose box centre falls inside it triggers an intrusion alert. |
| 🔊 | **Non-blocking audio alarm** | `alert.mp3` plays on a background thread with a 5 s cooldown, so the video never freezes. |
| 🎛️ | **Per-class thresholds** | Separate confidence thresholds for animals, fire and people. |
| 🖥️ | **Any source** | Webcam index, video file, RTSP URL or a single image. Image mode can run headless (`--no-show`). |

## How it works

```mermaid
flowchart LR
    A[Camera / video / image] --> B[Frame]
    B --> C[Custom YOLOv8s<br/>10 animals + fire]
    B --> D[COCO YOLOv8n<br/>person only]
    C --> E{Fire seen?}
    E -->|5 frames in a row| F[🔥 FIRE ALERT]
    C --> G{Tiger / bear?}
    G -->|yes| H[⚠️ DANGEROUS ANIMAL]
    D --> I{Centre inside<br/>protected zone?}
    I -->|yes| J[🚨 INTRUSION]
    F & H & J --> K[Banner + alarm sound<br/>5 s cooldown]
```

Alert priority: **Fire → Dangerous animal → Intrusion**. Banners stack in that order on screen.

## Quick start

**Requirements:** Python 3.10+, a webcam (optional), and roughly 2 GB of free disk space for PyTorch.

```bash
git clone https://github.com/satya12214747/wildlife-monitoring-yolov8.git
cd wildlife-monitoring-yolov8

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt

# Try it on the sample image
python final_demo.py --source assets/test_image.png
```

The trained weights (`weights/best.pt`, 22 MB) are included, so no training is needed to run the demo.

> **GPU (optional):** install a CUDA build of PyTorch first, following [pytorch.org](https://pytorch.org/get-started/locally/). Ultralytics uses the GPU automatically when one is available.

## Usage

```bash
python final_demo.py                                   # default webcam (index 0)
python final_demo.py --source 1                        # second webcam
python final_demo.py --source forest.mp4               # video file
python final_demo.py --source rtsp://user:pass@ip/stream   # IP / CCTV camera
python final_demo.py --source assets/test_image.png --no-show   # headless, saves output.jpg
python final_demo.py --conf 0.7 --fire-conf 0.85       # tune thresholds
```

Press **`q`** to quit the live view.

| Option | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index, video path, stream URL or image path |
| `--conf` | `0.80` | Minimum confidence for animals |
| `--fire-conf` | `0.80` | Minimum confidence for fire |
| `--person-conf` | `0.50` | Minimum confidence for people |
| `--output` | `output.jpg` | Where image mode saves the annotated result |
| `--no-show` | off | Image mode only: save the result without opening a window |

The constants at the top of [`final_demo.py`](final_demo.py) control the rest of the behaviour:

| Constant | Default | Meaning |
|---|---|---|
| `PROTECTED_ZONE` | 70 % × 70 % box in the lower centre | Polygon vertices as `(x, y)` fractions of the frame |
| `DANGEROUS_ANIMALS` | `{"tiger", "bear"}` | Classes that raise an alert |
| `FIRE_CONFIRM_FRAMES` | `5` | Consecutive frames needed to confirm fire |
| `ALERT_COOLDOWN_SEC` | `5` | Minimum gap between alarm sounds |

## Model performance

Two architectures were trained on the same data and compared on the same 1,073-image validation set ([full details](docs/MODEL_CARD.md)):

| Model | Params | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | GPU inference* | Size |
|---|---|---|---|---|---|---|---|
| YOLOv8n | 3.0 M | 0.966 | 0.939 | 0.984 | 0.983 | **0.7 ms** | **6 MB** |
| **YOLOv8s** ✅ | 11.1 M | **0.979** | **0.967** | **0.992** | **0.992** | 1.3 ms | 22 MB |

<sub>*NVIDIA A100 (MIG 3g.20gb), 640 px input.</sub>

**YOLOv8s was chosen.** It wins on every accuracy metric, and its biggest gains are on the hardest classes: bear recall rose from 0.85 to 0.92 and rabbit recall from 0.85 to 0.95. Its 1.3 ms inference time is still far inside a real-time budget. YOLOv8n remains a good option for edge devices such as a Raspberry Pi or Jetson Nano.

<table>
<tr>
<td><img src="docs/images/training_curves.png" alt="Training curves"></td>
</tr>
<tr>
<td align="center"><em>YOLOv8s training curves: 60 epochs, best checkpoint at epoch 57.</em></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/images/confusion_matrix_normalized.png" alt="Normalized confusion matrix"></td>
<td width="50%"><img src="docs/images/label_distribution.jpg" alt="Label distribution"></td>
</tr>
<tr>
<td align="center"><em>Normalised confusion matrix (YOLOv8s)</em></td>
<td align="center"><em>Training label distribution and box geometry</em></td>
</tr>
</table>

> ⚠️ Read [Known limitations](#known-limitations) before relying on these numbers. They measure classification quality more than localisation quality.

## Project structure

```
.
├── final_demo.py              # ⭐ Main application: detection, zone logic, alerts
├── web/                       # Browser live demo (ONNX Runtime Web), deployed to GitHub Pages
├── requirements.txt           # Runtime dependencies
├── requirements-train.txt     # Extra dependencies for the training notebook
├── weights/
│   ├── best.pt                # Custom YOLOv8s (10 animals + fire)
│   └── yolov8n.pt             # Pretrained COCO YOLOv8n (person detection)
├── assets/
│   ├── alert.mp3              # Alarm sound
│   └── test_image.png         # Sample input
├── notebooks/
│   └── training.ipynb         # Dataset split, training (v8n + v8s), evaluation, comparison
├── prototypes/                # Earlier iterations, kept to show how the system evolved
├── docs/
│   ├── MODEL_CARD.md          # Data, metrics, per-class results, limitations
│   ├── TRAINING.md            # How to reproduce training
│   └── images/                # Charts and screenshots used in the docs
└── .github/workflows/
    ├── ci.yml                 # CI: installs deps, runs the pipeline on the sample image
    └── pages.yml              # CD: exports models to ONNX and deploys the live demo
```

<details>
<summary><b>What's in <code>prototypes/</code>?</b></summary>

These scripts were the stepping stones to `final_demo.py`. Run them from the repository root, for example `python prototypes/demo.py`.

| Script | Purpose |
|---|---|
| `test.py` | Environment check: model file, classes, webcam, audio |
| `check_model.py` | Lists trained classes and validates detections on an image and the webcam |
| `demo.py` | Minimal webcam detection with the custom model |
| `combined.py` | First merge of the wildlife model and the COCO person model |
| `detect_multiple.py` | Multi-object counting on an image or webcam |
| `surveillance.py` | First alerting version (fire and tiger) |
| `surveillance_all.py` | Per-class counts plus fire and dangerous-animal alerts |

</details>

## Known limitations

Being upfront about these is part of the engineering:

1. **The boxes are whole-image boxes.** In the training data, every label box is centred at (0.5, 0.5) with width and height 1.0, as the label-distribution plot above shows. In practice the model therefore behaves as an **image classifier**: it answers *what* is in the frame, but not *where*. This is also why mAP@0.5 and mAP@0.5:0.95 are almost identical. **Fix:** re-annotate with tight boxes (Roboflow, CVAT or Label Studio) and retrain.
2. **One object per training image.** The model has not learned to separate several animals in one frame.
3. **Class imbalance.** Fire makes up about 43 % of all labels (2,585 of 6,074 training boxes), while each animal class has 257–492.
4. **Validation is in-distribution.** It is a random split of the same image pool. Real camera-trap footage (night/IR, motion blur, occlusion) has not been tested yet.
5. **The intrusion rule uses the box centre.** A person standing at the edge of the zone can be missed or double-counted.

## Roadmap

- [ ] Re-annotate the dataset with tight bounding boxes and retrain
- [ ] Evaluate on real camera-trap and night/IR footage
- [ ] Add object tracking (ByteTrack) so each animal or person is counted once
- [ ] Send alerts to rangers (Telegram, SMS or e-mail) with a snapshot
- [ ] Export to ONNX / TensorRT and benchmark on a Jetson Nano
- [ ] Web dashboard with a live feed and alert history

## Documentation

- [Model card](docs/MODEL_CARD.md): dataset, training setup, per-class metrics, limitations
- [Training guide](docs/TRAINING.md): how to reproduce `best.pt` from scratch

## License

Released under the [MIT License](LICENSE).

Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and [OpenCV](https://opencv.org/).
