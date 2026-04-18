# System for Detection of Road Surface Damages and Defects

**Engineering Thesis** | AGH University of Science and Technology, Kraków, 2026
**Author:** Michał Krzempek | **Supervisor:** dr inż. Mateusz Baran

Real-time road damage detection using YOLOv8 Nano deployed on Raspberry Pi 5 with an optional Hailo-8 AI accelerator. The thesis benchmarks multiple inference backends (Hailo-8, NCNN, OpenVINO, TFLite) for speed and accuracy on constrained edge hardware.

Full methodology, results, and conclusions are in [`thesis.pdf`](thesis.pdf).

---

## Hardware

| Component | Specification |
|---|---|
| Compute | Raspberry Pi 5 (Cortex-A76, 4× 2.4 GHz) |
| Camera | IMX477 (12.3 MP, 1/2.3") |
| AI Accelerator | Hailo-8 (26 TOPS, M.2 HAT) — optional |

---

## Detected Classes

| Code | Class |
|---|---|
| D00 | Longitudinal Crack |
| D10 | Transverse Crack |
| D20 | Alligator Crack |
| D40 | Pothole |
| D50 | Patch |

---

## Repository Structure

```
├── thesis.pdf
├── requirements.txt
├── data.yaml                           # Class definitions for YOLO training
├── src/
│   ├── inference/                      # Real-time inference on Raspberry Pi
│   │   ├── hailo_realtime.py           # Hailo-8 backend
│   │   └── ncnn_realtime.py            # NCNN CPU backend
│   └── edge_deployment/                # MQTT streaming (companion project)
│       ├── hailo_mqtt.py
│       └── ncnn_mqtt.py
├── training/
│   ├── train_model.ipynb               # Training, export, and optimization
│   ├── data_splitter.ipynb             # Stratified train/val/test splitting
│   └── sam_label_refinement.ipynb      # SAM-assisted bounding box refinement
├── models/
│   ├── README.md                       # Export instructions for all formats
│   └── YOLOv8n_rdd.pt                  # Final trained weights
├── img/                                # Benchmark charts
└── scripts/
    └── capture_loop.sh                 # Continuous image capture on RPi
```

---

## Setup

```bash
pip install -r requirements.txt
```

`hailo_platform` and `picamera2` are not pip-installable. `hailo_platform` requires the [HailoRT SDK](https://hailo.ai/developer-zone/). `picamera2` comes pre-installed on Raspberry Pi OS.

---

## Model

Base model: **YOLOv8 Nano** (3.2M parameters), trained on the combined dataset described below.

Only the base PyTorch weights (`YOLOv8n_rdd.pt`) are included in this repository. All other formats (NCNN, OpenVINO, TFLite, ONNX, HEF) are derived from this file — see [`models/README.md`](models/README.md) for export commands.

---

## Inference

| Script | Backend | Hardware |
|---|---|---|
| `src/inference/hailo_realtime.py` | Hailo-8 HEF | RPi 5 + Hailo-8 HAT |
| `src/inference/ncnn_realtime.py` | NCNN FP16 | RPi 5 CPU |

Both scripts capture frames from the IMX477 camera using `picamera2`, run detection with optional object tracking (ByteTrack), and display annotated results in a live preview window. Press `q` to exit.

The tracker configuration (`bytetrack.yaml`) is bundled with the `ultralytics` package and loaded automatically — no additional files are needed. See the [Ultralytics tracking docs](https://docs.ultralytics.com/modes/track/) for configuration options.

---

## Edge Deployment (MQTT)

| Script | Backend | Description |
|---|---|---|
| `src/edge_deployment/ncnn_mqtt.py` | NCNN FP16 | Producer–consumer pipeline with ByteTrack validation and MQTT publishing |
| `src/edge_deployment/hailo_mqtt.py` | Hailo-8 HEF | Same architecture using the Hailo accelerator for inference |

These scripts implement a multi-threaded pipeline designed for integration with an external telemetry module (GPS/IMU). Detections are validated across consecutive frames before being published as JSON payloads over MQTT.

---

## Data Collection

The `scripts/capture_loop.sh` script automates continuous still-image acquisition on the Raspberry Pi using `rpicam-still`. It captures full-resolution frames (4056×3040) at a fixed shutter speed of 1 ms to freeze motion at driving speeds, and saves them sequentially to an output directory. This script was used to collect the custom portion of the training dataset during test drives.

```bash
chmod +x scripts/capture_loop.sh
./scripts/capture_loop.sh
```

Images are saved to `./captures/` by default. Adjust `IMG_WIDTH`, `IMG_HEIGHT`, `SHUTTER_SPEED`, and `LOOP_DELAY` at the top of the script to match your setup.

---

## Training and Dataset Preparation

Training was performed on an NVIDIA GeForce RTX 3060 GPU using the Ultralytics framework. The `training/` directory contains the full pipeline:

| Notebook | Purpose |
|---|---|
| `training/train_model.ipynb` | Model training with hyperparameter configuration and WandB logging |
| `training/data_splitter.ipynb` | Stratified splitting of multi-label images into 70/15/15 train/val/test subsets |
| `training/sam_label_refinement.ipynb` | Semi-automated bounding box refinement using the Segment Anything Model (SAM) |

**SAM Label Refinement** — SAM is used to tighten bounding boxes for potholes and patches, where it reliably segments volumetric objects with clear boundaries. For cracks (longitudinal, transverse, alligator), SAM consistently failed to segment thin linear defects, so the original manual annotations are preserved. See Section 4.2.2 of the thesis for details.

**Stratified Splitting** — A naive random split by image count leads to class imbalance when images contain multiple defect types. The splitter iterates over each class and allocates its images proportionally, resolving conflicts for multi-label images on a first-come basis.

---

## Dataset

Training used a combined dataset of:

- **[N-RDD 2024](https://data.mendeley.com/datasets/27c8pwsd6v/5)** — public road damage dataset (China subset, 1,851 images selected for matching camera perspective)
- **[Pothole Image Dataset](https://www.kaggle.com/datasets/sachinpatel21/pothole-image-dataset)** (Kaggle) — supplementary pothole images
- **[Pothole Detection Dataset](https://www.kaggle.com/datasets/andrewmvd/pothole-detection)** (Kaggle) — supplementary pothole images
- **Custom recordings** — collected on Polish roads with the Raspberry Pi + IMX477 system (1,782 images)

Total: 4,104 images across 5 defect classes + background. Dataset files are not included in this repository.

---

## Benchmark Results (Raspberry Pi 5)

| Configuration | Inference FPS | Pipeline FPS | mAP50 |
|---|---|---|---|
| `.pt` PyTorch — PC baseline | — | — | **0.769** |
| NCNN FP16 416×416 — deployed | 32.3 | **20.7** | 0.727 |
| Hailo-8 HEF 640×640 — accelerated | 203.8 | 52.8 | 0.671 |

NCNN was selected for the final deployment (best speed/accuracy trade-off on ARM CPU, with headroom for tracking and preprocessing). Hailo-8 demonstrates the ceiling for pure inference throughput; mAP drop vs. `.pt` is due to INT8 quantization in the HEF compilation pipeline.

![Accuracy comparison across formats and resolutions](img/benchmark_accuracy.png)
![FPS comparison across formats and resolutions](img/benchmark_fps.png)

---

## License

MIT License — see [`LICENSE`](LICENSE) for details.
