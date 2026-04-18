import time
import cv2
import numpy as np
import tkinter as tk
from picamera2 import Picamera2
from hailo_platform import (
    HEF, VDevice, HailoStreamInterface, InferVStreams,
    ConfigureParams, InputVStreamParams, OutputVStreamParams, FormatType
)

IMG_WIDTH, IMG_HEIGHT, FRAME_RATE = 640, 640, 60.0
HEF_PATH, CONFIDENCE_THRESHOLD = "yolov8n.hef", 0.5
WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT = "Realtime - Hailo (Detections Only)", 640, 640

LABELS = {
    0: "longitudinal_crack", 1: "transverse_crack", 2: "alligator_crack",
    3: "pothole", 4: "patch"
}

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = (new_shape[1] - new_unpad[0]) // 2, (new_shape[0] - new_unpad[1]) // 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom, left, right = dh, dh, dw, dw
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color), r, (dw, dh)

def postprocess_hailo_detections(outputs, img_shape, scale, pad, conf_threshold=0.20):
    detections = []
    for output in outputs:
        if isinstance(output, list) and len(output) > 0:
            batch_output = output[0]
            for class_id, class_detections in enumerate(batch_output):
                for detection in class_detections:
                    if len(detection) < 5: continue
                    confidence = float(detection[4])
                    if confidence <= conf_threshold: continue
                    y1, x1, y2, x2 = [float(coord) * 640 for coord in detection[:4]]
                    x1, y1 = (x1 - pad[0]) / scale, (y1 - pad[1]) / scale
                    x2, y2 = (x2 - pad[0]) / scale, (y2 - pad[1]) / scale
                    x1, x2 = max(0, min(x1, img_shape[1])), max(0, min(x2, img_shape[1]))
                    y1, y2 = max(0, min(y1, img_shape[0])), max(0, min(y2, img_shape[0]))
                    detections.append([x1, y1, x2, y2, confidence, class_id])
    return np.array(detections)

if __name__ == "__main__":
    try:
        picam2 = Picamera2()
        config = picam2.create_video_configuration(
            main={"size": (IMG_WIDTH, IMG_HEIGHT), "format": "RGB888"},
            controls={"FrameRate": FRAME_RATE}
        )
        picam2.configure(config)
        picam2.start()
        time.sleep(2.0)
        print("Camera ready.")
    except Exception as e:
        print(f"Camera error: {e}")
        exit()

    try:
        target = VDevice()
        hef = HEF(HEF_PATH)
        params = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        network_groups = target.configure(hef, params)
        network_group = network_groups[0]
        input_vstreams_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
        output_vstreams_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)
    except Exception as e:
        print(f"Hailo model error: {e}")
        picam2.stop()
        exit()

    try:
        root = tk.Tk()
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        root.destroy()
        pos_x, pos_y = (screen_width - WINDOW_WIDTH) // 2, (screen_height - WINDOW_HEIGHT) // 2
    except tk.TclError:
        pos_x, pos_y = 100, 100
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)
    cv2.moveWindow(WINDOW_NAME, pos_x, pos_y)

    try:
        with network_group.activate():
            with InferVStreams(network_group, input_vstreams_params, output_vstreams_params) as infer_pipeline:
                while True:
                    t_start = time.perf_counter()

                    frame_rgb = picam2.capture_array()

                    img_letterbox_rgb, scale, pad = letterbox(frame_rgb, (640, 640))
                    input_data = np.expand_dims(img_letterbox_rgb, axis=0)

                    infer_results = infer_pipeline.infer(input_data)

                    detections = postprocess_hailo_detections(
                        list(infer_results.values()), (IMG_HEIGHT, IMG_WIDTH), scale, pad, CONFIDENCE_THRESHOLD
                    )

                    annotated_frame = frame_rgb.copy()
                    if detections.size > 0:
                        for x1, y1, x2, y2, conf, cls_id in detections:
                            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                            label = f"{LABELS.get(int(cls_id), 'N/A')}: {conf:.2f}"
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    fps = 1.0 / (time.perf_counter() - t_start)
                    cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    cv2.imshow(WINDOW_NAME, annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        picam2.stop()
        cv2.destroyAllWindows()
