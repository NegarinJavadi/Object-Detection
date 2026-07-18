from pathlib import Path
import cv2
from ultralytics import YOLO

IMAGE_PATH = Path("images/test.jpg")
OUTPUT_PATH = Path("outputs/detected_image.jpg")
MODEL_NAME = "yolo26n.pt"

def load_model() -> YOLO:

    print(f"Loading model: {MODEL_NAME}")
    return YOLO(MODEL_NAME)

def load_image(image_path: Path):

    if not image_path.exists():
        raise FileNotFoundError(f"Image was not found: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"OpenCV could not read the image: {image_path}")

    return image

def detect_objects(model: YOLO, image):

    results = model.predict(source=image, conf=0.25, verbose=False,)

    return results[0]                           

def print_detections(result) -> None:

    if result.boxes is None or len(result.boxes) == 0:
        print("No objects were detected.")
        return

    print("\nDetected objects:")

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = result.names[class_id]

        print(
            f"- {class_name}: "
            f"{confidence * 100:.2f}%")

def save_result(result, output_path: Path) -> None:

    output_path.parent.mkdir(parents=True, exist_ok=True,)

    annotated_image = result.plot()

    success = cv2.imwrite(str(output_path), annotated_image)

    if not success:
        raise RuntimeError(f"Could not save output to: {output_path}")

    print(f"\nResult saved to: {output_path}")

def show_result(result) -> None:

    annotated_image = result.plot()

    cv2.imshow("Object Detection", annotated_image)

    print("Press any key to close the window.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main() -> None:
    model = load_model()
    image = load_image(IMAGE_PATH)

    result = detect_objects(model=model, image=image)

    print_detections(result)
    save_result(result, OUTPUT_PATH)
    show_result(result)

if __name__ == "__main__":
    main()