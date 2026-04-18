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
from ultralytics import YOLO

os.environ["OMP_NUM_THREADS"] = "3"
# --- MAIN CONFIGURATION ---
DEBUG_MODE = False  # Set to False to enable MQTT and disable local file saving

# Camera and Processing
IMG_WIDTH = 640
IMG_HEIGHT = 640
FRAME_RATE = 20.0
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

# Model and Tracker Configuration
MODEL_DIR = "YOLOv8n_416_fp16_ncnn_model"
MODEL_INFER_SIZE = 416
TRACKER_CONFIG = "bytetrack.yaml"
CONFIDENCE_THRESHOLD = 0.5

# Detection Validation Logic
DETECTION_VALIDATION_FRAMES = 3

# Diagnostic Variables
DEBUG_LOG_INTERVAL_FRAMES = 40

# --- DETECTION CLASS DEFINITIONS ---
LABELS = {
    0: "longitudinal_crack", 1: "transverse_crack", 2: "alligator_crack",
    3: "pothole", 4: "patch"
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
                "ExposureTime": 1000,     # 1ms shutter — freeze motion at speed
                "NoiseReductionMode": 2
            }
        )
        picam2.configure(config)
        picam2.start()
        time.sleep(2.0)
        print(f"[PRODUCER] Camera ready (capturing at {IMG_WIDTH}x{IMG_HEIGHT}).")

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

    try:
        # YOLO() detects NCNN model based on path
        model = YOLO(MODEL_DIR, task='detect')
        print(f"[CONSUMER] NCNN Model '{MODEL_DIR}' loaded.")
    except Exception as e:
        print(f"[CONSUMER] Critical Error: Cannot load model: {e}")
        stop_event.set()
        return

    frame_counter = 0
    tracked_objects = {}
    sent_ids = set()

    while not stop_event.is_set():
        try:
            frame_rgb = queue.get(timeout=1.0)
        except Empty:
            continue

        perf_logs = {}
        t_total_start = time.perf_counter()

        # --- Stage 0: Conversion and ROTATION ---
        frame_base = frame_rgb

        # Rotation timing
        t_rot_start = time.perf_counter()
        frame_rotated = cv2.rotate(frame_base, cv2.ROTATE_90_COUNTERCLOCKWISE)
        perf_logs['rotation_ms'] = (time.perf_counter() - t_rot_start) * 1000

        # --- Stage 1: Image Enhancement (WB) ---
        t_wb_start = time.perf_counter()
        img_wb = apply_gray_world_white_balance(frame_rotated)
        perf_logs['wb_ms'] = (time.perf_counter() - t_wb_start) * 1000

        # --- Stage 1.5: Image Enhancement (CLAHE) ---
        t_clahe_start = time.perf_counter()
        img_final = apply_clahe_color(img_wb)
        perf_logs['clahe_ms'] = (time.perf_counter() - t_clahe_start) * 1000

        # --- Stage 2: Inference and Tracking ---
        t_track_start = time.perf_counter()
        results = model.track(
            source=img_final,
            tracker=TRACKER_CONFIG,
            persist=True,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False,
            imgsz=MODEL_INFER_SIZE
        )
        t_track_end = time.perf_counter()

        result = results[0]

        # Inference time from YOLO report (ms)
        inference_time_ms = result.speed['inference']

        # Total track block time (ms)
        total_track_block_ms = (t_track_end - t_track_start) * 1000

        # Tracking overhead
        tracking_overhead_ms = total_track_block_ms - inference_time_ms
        if tracking_overhead_ms < 0: tracking_overhead_ms = 0

        perf_logs['ai_inference_ms'] = inference_time_ms
        perf_logs['ai_tracking_ms'] = tracking_overhead_ms

        frame_counter += 1
        current_frame_ids = set()
        detections_to_send = []

        # --- Stage 3: Detection Validation Logic ---
        if result.boxes.id is not None:
            track_ids = result.boxes.id.int().cpu().tolist()
            boxes = result.boxes.xywh.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            clss = result.boxes.cls.cpu().numpy()

            for track_id, box, conf, cls_id in zip(track_ids, boxes, confs, clss):
                current_frame_ids.add(track_id)

                if track_id not in tracked_objects:
                    tracked_objects[track_id] = {'consecutive_frames': 1, 'data': None}
                else:
                    tracked_objects[track_id]['consecutive_frames'] += 1

                x, y, w, h = box
                tracked_objects[track_id]['data'] = {
                    "className": LABELS.get(int(cls_id), "unknown"),
                    "confidence": round(float(conf), 2),
                    "bbox": {"x": int(x - w / 2), "y": int(y - h / 2), "width": int(w), "height": int(h)}
                }

                if tracked_objects[track_id]['consecutive_frames'] == DETECTION_VALIDATION_FRAMES and track_id not in sent_ids:
                    detections_to_send.append(tracked_objects[track_id]['data'])
                    sent_ids.add(track_id)
                    print(f"[VALIDATION] Object ID:{track_id} is valid! Prepared for sending.")

        for track_id in list(tracked_objects.keys()):
            if track_id not in current_frame_ids:
                tracked_objects[track_id]['consecutive_frames'] = 0

        # --- Stage 4: Sending / Debugging ---
        if detections_to_send:
            t_packaging_start = time.perf_counter()

            # If DEBUG_MODE is active, save to file and skip MQTT
            if DEBUG_MODE:
                try:
                    cv2.imwrite("debug_check.jpg", img_final)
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

                _, buffer = cv2.imencode('.jpg', img_final, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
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
                    print(f"[MQTT] Sent {len(detections_to_send)} validated detections.")
                except Exception as e:
                    print(f"[MQTT] Send error: {e}")

        # --- Diagnostic Logging ---
        if frame_counter % DEBUG_LOG_INTERVAL_FRAMES == 0:
            total_time_ms = (time.perf_counter() - t_total_start) * 1000
            current_processing_fps = 1000.0 / total_time_ms if total_time_ms > 0 else 0
            print(f"--- [DIAGNOSTICS | Frame #{frame_counter}] ---")
            print(f"  - Rotation Time:       {perf_logs.get('rotation_ms', 0):.1f} ms")
            print(f"  - White Balance Time:  {perf_logs.get('wb_ms', 0):.1f} ms")
            print(f"  - CLAHE Time:          {perf_logs.get('clahe_ms', 0):.1f} ms")
            print(f"  - AI Inference Time:   {perf_logs.get('ai_inference_ms', 0):.1f} ms")
            print(f"  - Tracking Time:       {perf_logs.get('ai_tracking_ms', 0):.1f} ms")
            print(f"  - Processing Time:     {total_time_ms:.1f} ms (Processing FPS: {current_processing_fps:.1f})")
            print(f"  - Tracked Objects:     {len(tracked_objects)} (Sent IDs: {len(sent_ids)})")

    print("[CONSUMER] Processing thread stopped.")


# --- MAIN SCRIPT ---
if __name__ == "__main__":
    try:
        print(f"--- Starting Detection and Tracking System ---")
        print(f"--- Device ID (MAC): {DEVICE_ID} ---")
        print(f"--- DEBUG MODE: {DEBUG_MODE} ---")

        # Only connect to MQTT if NOT in debug mode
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
