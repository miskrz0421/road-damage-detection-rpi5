# Models

Model binaries are not stored in this repository. All exported formats are derived from the base PyTorch weights.

## Base model

| File | Description |
|---|---|
| `YOLOv8n_rdd.pt` | Final trained YOLOv8n weights |

## Exporting formats

```bash
# NCNN
yolo export model=YOLOv8n_rdd.pt format=ncnn imgsz=416 half=True

# OpenVINO (FP16)
yolo export model=YOLOv8n_rdd.pt format=openvino imgsz=640 half=True

# OpenVINO (INT8) — requires calibration data
yolo export model=YOLOv8n_rdd.pt format=openvino data=data.yaml imgsz=640 int8=True

# TFLite
yolo export model=YOLOv8n_rdd.pt format=tflite imgsz=640 half=True

# ONNX
yolo export model=YOLOv8n_rdd.pt format=onnx imgsz=640
```

## Hailo HEF

HEF files cannot be exported with standard tools. Compilation requires the [Hailo Dataflow Compiler (DFC)](https://hailo.ai/developer-zone/) and access to Hailo hardware. Use the [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) YOLOv8 pipeline as a starting point.
