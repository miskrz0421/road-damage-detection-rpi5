import time
import json
import base64
import threading
from queue import Queue, Empty
from datetime import datetime, timezone
import os
import uuid
import cv2
import numpy as np
from picamera2 import Picamera2
import paho.mqtt.client as mqtt
from hailo_platform import (
    HEF, VDevice, HailoStreamInterface, InferVStreams,
    ConfigureParams, InputVStreamParams, OutputVStreamParams, FormatType
)

# --- MAIN CONFIGURATION ---
DEBUG_MODE = True  # Set to False to enable MQTT and disable local file saving

# Camera and Processing
IMG_WIDTH = 640
IMG_HEIGHT = 640
FRAME_RATE = 90.0
JPEG_QUALITY = 95

# MQTT - Broker Connection
MQTT_BROKER_ADDRESS = "127.0.0.1"
MQTT_PORT = 1883
try:
    DEVICE_ID = ':'.join(['{:02x}'.format((uuid.getnode() >> i) & 0xff) for i in range(0,8*6,8)][::-1])
except Exception:
    DEVICE_ID = "raspberry-pi-unknown-mac"
MQTT_TOPIC = f"devices/{DEVICE_ID}/detections"

# GPS Data File
GPS_DATA_FILE = "gps_data.json"

# Hailo Model Configuration
HEF_PATH = "yolov8n.hef"
CONFIDENCE_THRESHOLD = 0.5

# Diagnostic Variables
DEBUG_LOG_INTERVAL_FRAMES = 40

# --- DETECTION CLASS DEFINITIONS ---
LABELS = {
    0: "unlabeled",
    1: "longitudinal_crack",
    2: "transverse_crack",
    3: "alligator_crack",
    4: "pothole",
    5: "patch"
}

# --- IMAGE ENHANCEMENT ---
def apply_gray_world_white_balance(img_bgr):
    img_float = img_bgr.astype(np.float32)
    b, g, r = cv2.split(img_float)
    avg_b, avg_g, avg_r = np.mean(b), np.mean(g), np.mean(r)
    if avg_b == 0 or avg_g == 0 or avg_r == 0: return img_bgr
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    scale_b, scale_g, scale_r = avg_gray / avg_b, avg_gray / avg_g, avg_gray / avg_r
    b_balanced = np.clip(b * scale_b, 0, 255)
    g_balanced = np.clip(g * scale_g, 0, 255)
    r_balanced = np.clip(r * scale_r, 0, 255)
    return cv2.merge([b_balanced, g_balanced, r_balanced]).astype(np.uint8)

def apply_clahe_color(img_bgr, clip_limit=2.0, grid_size=(8, 8)):
    img_ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(img_ycrcb)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    y_clahe = clahe.apply(y)
    merged_ycrcb = cv2.merge([y_clahe, cr, cb])
    return cv2.cvtColor(merged_ycrcb, cv2.COLOR_YCrCb2BGR)

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize with aspect ratio (letterbox padding)"""
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw // 2, dh // 2

    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = dh, dh
    left, right = dw, dw
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)

# --- HAILO POSTPROCESSING ---
def postprocess_hailo_detections(outputs, img_shape, scale, pad, conf_threshold=0.20):
    """
    Postprocessing for YOLOv8 with built-in NMS in HEF
    Output format: [batch][class_id][detection_list]
    """
    detections =[]

    for output in outputs:
        if isinstance(output, list):
            if len(output) == 0:
                continue

            batch_output = output[0]  # Batch 0

            for class_id, class_detections in enumerate(batch_output):
                if len(class_detections) == 0:
                    continue

                for detection in class_detections:
                    if len(detection) < 5:
                        continue

                    confidence = float(detection[4])

                    if confidence <= conf_threshold:
                        continue

                    # Hailo returns normalized coordinates (0-1)
                    y1 = float(detection[0]) * 640
                    x1 = float(detection[1]) * 640
                    y2 = float(detection[2]) * 640
                    x2 = float(detection[3]) * 640

                    # Scale back from letterbox to original image
                    x1 = (x1 - pad[0]) / scale
                    x2 = (x2 - pad[0]) / scale
                    y1 = (y1 - pad[1]) / scale
                    y2 = (y2 - pad[1]) / scale

                    # Clip to image size
                    x1 = max(0, min(x1, img_shape[1]))
                    x2 = max(0, min(x2, img_shape[1]))
                    y1 = max(0, min(y1, img_shape[0]))
                    y2 = max(0, min(y2, img_shape[0]))

                    # Calculate center and dims
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                    w = x2 - x1
                    h = y2 - y1

                    detections.append({
                        'class': int(class_id),
                        'confidence': confidence,
                        'bbox': [cx, cy, w, h],  # xywh format
                        'bbox_xyxy': [x1, y1, x2, y2]  # for display/debug
                    })

    return detections

# --- THREADING ARCHITECTURE ---
frame_queue = Queue(maxsize=int(FRAME_RATE * 2))
stop_event = threading.Event()
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=DEVICE_ID)

# --- PRODUCER THREAD (CAMERA) ---
def camera_producer(queue, stop_event):
    print("[PRODUCER] Starting camera thread...")
    try:
        picam2 = Picamera2()

        config = picam2.create_video_configuration(
            main={"size": (IMG_WIDTH, IMG_HEIGHT), "format": "RGB888"},
            controls={
                "FrameRate": FRAME_RATE,
                "ExposureTime": 1000,     # --shutter 1000 (microseconds)
                "NoiseReductionMode": 2   
            }
        )
        picam2.configure(config)
        picam2.start()
        time.sleep(2.0)
        print(f"[PRODUCER] Camera ready (capturing at {IMG_WIDTH}x{IMG_HEIGHT}).")

        # FPS Measurement Variables
        batch_start_time = time.perf_counter()
        producer_frame_counter = 0
        frames_in_batch = 30

        while not stop_event.is_set():
            frame_rgb = picam2.capture_array()

            producer_frame_counter += 1

            if producer_frame_counter % frames_in_batch == 0:
                now = time.perf_counter()
                batch_duration = now - batch_start_time
                avg_fps = frames_in_batch / batch_duration

                print(f"[PRODUCER] Avg Camera Speed (last {frames_in_batch}): {avg_fps:.2f} FPS")

                batch_start_time = now

            if not queue.full():
                queue.put(frame_rgb)
    except Exception as e:
        print(f"[PRODUCER] Critical camera error: {e}")
        stop_event.set()
    finally:
        if 'picam2' in locals() and picam2.is_open:
            picam2.stop()
        print("[PRODUCER] Camera thread stopped.")

# --- CONSUMER THREAD (PROCESSING AND SENDING) ---
def processing_consumer(queue, stop_event):
    print("[CONSUMER] Starting processing thread...")

    # Initialize Hailo
    try:
        print(f"[CONSUMER] Loading Hailo model: {HEF_PATH}")

        target = VDevice()
        hef = HEF(HEF_PATH)
        configure_params = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        network_groups = target.configure(hef, configure_params)
        network_group = network_groups[0]

        input_vstreams_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
        output_vstreams_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)

        print(f"[CONSUMER] Hailo model loaded.")
    except Exception as e:
        print(f"[CONSUMER] Critical Error: Cannot load model: {e}")
        stop_event.set()
        return

    frame_counter = 0

    # MAIN LOOP WITH NETWORK GROUP ACTIVATED
    with network_group.activate():
        with InferVStreams(network_group, input_vstreams_params, output_vstreams_params) as infer_pipeline:
            print(f"[CONSUMER] Network group activated - starting processing.")

            while not stop_event.is_set():
                try:
                    frame_rgb = queue.get(timeout=1.0)
                except Empty:
                    continue

                perf_logs = {}
                t_total_start = time.perf_counter()

                # --- Stage 0: Rotation ---
                t_rot_start = time.perf_counter()
                frame_rotated_rgb = cv2.rotate(frame_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
                perf_logs['rotation_ms'] = (time.perf_counter() - t_rot_start) * 1000

                # --- Stage 1: Image Enhancement ---
                t_enhance_start = time.perf_counter()
                img_wb = apply_gray_world_white_balance(frame_rotated_rgb)
                img_final_bgr = apply_clahe_color(img_wb)
                perf_logs['image_enhancement_ms'] = (time.perf_counter() - t_enhance_start) * 1000

                # --- Stage 2: Preprocessing for Hailo ---
                t_preprocess_start = time.perf_counter()
                img_letterbox, scale, pad = letterbox(img_final_bgr, (640, 640))
                img_rgb_hailo = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
                input_data = np.expand_dims(img_rgb_hailo, axis=0).astype(np.uint8)
                perf_logs['preprocessing_ms'] = (time.perf_counter() - t_preprocess_start) * 1000

                # --- Stage 3: Hailo Inference ---
                t_infer_start = time.perf_counter()
                try:
                    infer_results = infer_pipeline.infer(input_data)
                except Exception as e:
                    print(f"[HAILO] Inference error: {e}")
                    continue
                perf_logs['hailo_inference_ms'] = (time.perf_counter() - t_infer_start) * 1000

                # --- Stage 4: Postprocessing ---
                t_postprocess_start = time.perf_counter()
                detections = postprocess_hailo_detections(
                    list(infer_results.values()),
                    (IMG_HEIGHT, IMG_WIDTH),
                    scale,
                    pad,
                    CONFIDENCE_THRESHOLD
                )
                perf_logs['postprocessing_ms'] = (time.perf_counter() - t_postprocess_start) * 1000

                frame_counter += 1
                detections_to_send =[]

                # --- Stage 5: Format Detections ---
                for det in detections:
                    cx, cy, w, h = det['bbox']
                    detections_to_send.append({
                        "className": LABELS.get(det['class'], "unknown"),
                        "confidence": round(det['confidence'], 2),
                        "bbox": {
                            "x": int(cx - w / 2),
                            "y": int(cy - h / 2),
                            "width": int(w),
                            "height": int(h)
                        }
                    })

                # --- Stage 6: Sending / Debugging ---
                if detections_to_send:
                    t_packaging_start = time.perf_counter()

                    if DEBUG_MODE:
                        try:
                            cv2.imwrite("debug_check.jpg", img_final_bgr)
                            print(f"[DEBUG] Saved 'debug_check.jpg' with {len(detections_to_send)} detections.")
                        except Exception as e:
                            print(f"[DEBUG] Error saving image: {e}")
                    else:
                        gps_data = {}
                        try:
                            with open(GPS_DATA_FILE, "r") as f:
                                gps_data = json.load(f)
                        except (FileNotFoundError, json.JSONDecodeError):
                            print(f"[WARNING] Cannot read GPS file: {GPS_DATA_FILE}")

                        _, buffer = cv2.imencode('.jpg', img_final_bgr,[cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                        image_base64 = base64.b64encode(buffer).decode('utf-8')

                        perf_logs['packaging_ms'] = (time.perf_counter() - t_packaging_start) * 1000
                        total_processing_ms = (time.perf_counter() - t_total_start) * 1000
                        perf_logs['total_processing_ms'] = total_processing_ms

                        data_packet = {
                            "deviceId": DEVICE_ID,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "gpsData": gps_data,
                            "detections": detections_to_send,
                            "imageBase64": image_base64,
                            "performanceLogs": {k: round(v, 2) for k, v in perf_logs.items()}
                        }

                        try:
                            payload = json.dumps(data_packet)
                            mqtt_client.publish(MQTT_TOPIC, payload)
                            print(f"[MQTT] Sent {len(detections_to_send)} raw detections.")
                        except Exception as e:
                            print(f"[MQTT] Send error: {e}")

                # --- Diagnostic Logging ---
                if frame_counter % DEBUG_LOG_INTERVAL_FRAMES == 0:
                    total_time_ms = (time.perf_counter() - t_total_start) * 1000
                    current_fps = 1000.0 / total_time_ms if total_time_ms > 0 else 0
                    print(f"--- [DIAGNOSTICS | Frame #{frame_counter}] ---")
                    print(f"  - Rotation Time:       {perf_logs.get('rotation_ms', 0):.1f} ms")
                    print(f"  - Enhance Time:        {perf_logs.get('image_enhancement_ms', 0):.1f} ms")
                    print(f"  - Preprocessing:       {perf_logs.get('preprocessing_ms', 0):.1f} ms")
                    print(f"  - Hailo Inference:     {perf_logs.get('hailo_inference_ms', 0):.1f} ms")
                    print(f"  - Postprocessing:      {perf_logs.get('postprocessing_ms', 0):.1f} ms")
                    print(f"  - Total Process Time:  {total_time_ms:.1f} ms (Proc FPS: {current_fps:.1f})")
                    print(f"  - Detections in frame: {len(detections_to_send)}")

    print("[CONSUMER] Processing thread stopped.")

# --- MAIN SCRIPT ---
if __name__ == "__main__":
    try:
        print(f"--- Starting Detection System (HAILO) ---")
        print(f"--- Device ID (MAC): {DEVICE_ID} ---")
        print(f"--- Model: {HEF_PATH} | Conf Threshold: {CONFIDENCE_THRESHOLD} ---")
        print(f"--- DEBUG MODE: {DEBUG_MODE} ---")

        if not DEBUG_MODE:
            try:
                mqtt_client.connect(MQTT_BROKER_ADDRESS, MQTT_PORT, 60)
                mqtt_client.loop_start()
                print(f"[MAIN] MQTT Connected to {MQTT_BROKER_ADDRESS}")
            except Exception as e:
                print(f"[MAIN] MQTT Connection Error: {e}")
        else:
            print("[MAIN] MQTT connection skipped (Debug Mode).")

        producer_thread = threading.Thread(target=camera_producer, args=(frame_queue, stop_event))
        consumer_thread = threading.Thread(target=processing_consumer, args=(frame_queue, stop_event))

        producer_thread.start()
        consumer_thread.start()

        print("System running. Press CTRL+C to stop.")
        while producer_thread.is_alive() and consumer_thread.is_alive():
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n--- Initiating system stop... ---")
    except Exception as e:
        print(f"Unexpected error in main thread: {e}")
    finally:
        stop_event.set()
        if 'producer_thread' in locals() and producer_thread.is_alive():
            producer_thread.join()
        if 'consumer_thread' in locals() and consumer_thread.is_alive():
            consumer_thread.join()

        if not DEBUG_MODE:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()

        print("--- System stopped safely. ---")