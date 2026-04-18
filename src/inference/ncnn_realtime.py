import time
import cv2
import tkinter as tk
from picamera2 import Picamera2
from ultralytics import YOLO

IMG_WIDTH, IMG_HEIGHT, FRAME_RATE = 640, 640, 30.0
MODEL_DIR, TRACKER_CONFIG = "YOLOv8n_416_fp16_ncnn_model", "bytetrack.yaml"
MODEL_INFER_SIZE, CONFIDENCE_THRESHOLD = 416, 0.5
WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT = "Realtime - NCNN", 640, 640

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
    except Exception as e:
        print(f"Camera error: {e}")
        exit()

    try:
        model = YOLO(MODEL_DIR, task='detect')
    except Exception as e:
        print(f"Model error: {e}")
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
        while True:
            t_start = time.perf_counter()

            frame_rgb = picam2.capture_array()

            results = model.track(
                source=frame_rgb, tracker=TRACKER_CONFIG, persist=True,
                conf=CONFIDENCE_THRESHOLD, verbose=False, imgsz=MODEL_INFER_SIZE
            )

            annotated_frame = results[0].plot()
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
