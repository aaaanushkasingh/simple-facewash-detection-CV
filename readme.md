# Simple Facewash Detector (YOLO)

Custom object detection setup trained to identify a single product (`simple-facewash-mini`) using Ultralytics YOLO and Roboflow-exported data.

## Dataset & Training
- **Source:** Roboflow-annotated images of `simple-facewash-mini` with a `data.yaml` configuration.
- **Training:** Fine-tuned on Google Colab (T4 GPU) to produce `best.pt`.
- **Inference:** Runs live webcam or image/video detection via `ultralytics`.

## Project Structure
```text
simple_facewash_cv/
├── webcam_test.py    # Detection/tracking test script
├── best.pt           # Trained YOLO weights (kept local / attached to GitHub Release)
├── .gitignore
└── README.md

Known Limitations & Roadmap (v2)
Hard negatives: Small initial training sets can trigger false positives on similar shapes/clothing; add Null/background shots and retrain.
CSV schema hygiene: Archive or rename previous CSV logs before changing logged columns so headers stay aligned.
Tracking & gaze stability: Tune confidence thresholds, add episode IDs for re-entries, and apply gaze hysteresis/cooldowns to reduce flicker.