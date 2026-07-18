from pathlib import Path
import cv2
from ultralytics import YOLO
from collections import Counter
from pathlib import Path
from time import perf_counter

OUTPUT_DIR = Path("outputs")
OUTPUT_VIDEO_PATH = Path("outputs/webcam_detection.mp4")
MODEL_NAME = "yolo26n.pt"
CONFIDENCE_THRESHOLD = 0.40
SAVE_VIDEO = False

def load_model() -> YOLO:

    print(f"Loading model: {MODEL_NAME}")
    return YOLO(MODEL_NAME)

def open_camera() -> cv2.VideoCapture:

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open the webcam. ")

    return camera

def create_video_writer(camera: cv2.VideoCapture) -> cv2.VideoWriter:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera_fps = camera.get(cv2.CAP_PROP_FPS)

    codec = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(str(OUTPUT_VIDEO_PATH), codec, camera_fps, (width, height))

    return writer

def get_object_counts(result) -> Counter:

    counts = Counter()

    if result.boxes is None:
        return counts

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]

        counts[class_name] += 1

    return counts

def draw_information(frame, counts: Counter, fps: float) -> None:

    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    y_position = 70

    for object_name, count in counts.items():
        text = f"{object_name}: {count}"

        cv2.putText(frame, text, (20, y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        y_position += 30

def main() -> None:
    model = load_model()
    camera = open_camera()

    video_writer = None

    if SAVE_VIDEO:
        video_writer = create_video_writer(camera)

    print("Webcam detection started.")
    print("Press q to stop.")

    try:
        while True:
            start_time = perf_counter()

            success, frame = camera.read()

            if not success:
                print("Could not read a frame from the webcam.")
                break

            result = model.predict(source=frame, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]

            annotated_frame = result.plot()

            object_counts = get_object_counts(result)

            elapsed_time = perf_counter() - start_time

            if elapsed_time > 0:
                fps = 1 / elapsed_time
            else:
                fps = 0.0

            draw_information(frame=annotated_frame, counts=object_counts, fps=fps)

            cv2.imshow("YOLO Object Detection", annotated_frame)

            if video_writer is not None:
                video_writer.write(annotated_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    finally:
        camera.release()

        if video_writer is not None:
            video_writer.release()

        cv2.destroyAllWindows()

    print("Detection stopped.")

    if SAVE_VIDEO:
        print(f"Video saved to: {OUTPUT_VIDEO_PATH}")

if __name__ == "__main__":
    main()