from pathlib import Path
import random
import cv2
from ultralytics import YOLO

MODEL_PATH = Path("runs/detect/runs/hard-hat-test/weights/best.pt")
VALID_IMAGE_DIR = Path("dataset/hard-hat-yolo/images/valid")
OUTPUT_DIR = Path("outputs/custom-model")

def choose_random_image() -> Path:
    images = list(VALID_IMAGE_DIR.glob("*.png"))

    if not images:
        raise FileNotFoundError(f"No validation images found in: {VALID_IMAGE_DIR}")

    return random.choice(images)

def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_path = choose_random_image()

    print(f"Model: {MODEL_PATH}")
    print(f"Selected image: {image_path.name}")

    model = YOLO(str(MODEL_PATH))

    result = model.predict(source=str(image_path), conf=0.25, verbose=False)[0]

    annotated_image = result.plot()

    output_path = OUTPUT_DIR / f"prediction_{image_path.name}"

    saved = cv2.imwrite(str(output_path), annotated_image)

    if not saved:
        raise RuntimeError(f"Could not save result to: {output_path}")

    print("\nDetected objects:")

    if result.boxes is None or len(result.boxes) == 0:
        print("- No objects detected")

    else:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]

            print(
                f"- {class_name}: "
                f"{confidence * 100:.2f}%")

    print(f"\nResult saved to: {output_path}")
    print("Press any key inside the image window to close.")

    cv2.imshow("Custom Hard Hat Model", annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()