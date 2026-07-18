from pathlib import Path
import random
import cv2
from ultralytics import YOLO

DATASET_DIR = Path("dataset/hard-hat-detection/data")
OUTPUT_DIR = Path("outputs")
MODEL_NAME = "yolo26n.pt"

def choose_random_image() -> Path:
    images = list(DATASET_DIR.glob("*.png"))

    return random.choice(images)

def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_path = choose_random_image()

    print(f"Selected image: {image_path.name}")

    image = cv2.imread(str(image_path))

    model = YOLO(MODEL_NAME)

    result = model.predict(source=image, conf=0.30, verbose=False)[0]

    annotated_image = result.plot()

    output_path = OUTPUT_DIR / f"detected_{image_path.name}"

    cv2.imwrite(str(output_path), annotated_image)

    if result.boxes is None or len(result.boxes) == 0:
        print("No objects detected.")

    else:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]

            print(
                f"- {class_name}: "
                f"{confidence * 100:.2f}%")

    cv2.imshow("Hard Hat Dataset Image", annotated_image)

    print(f"\nResult saved to: {output_path}")
    print("Press any key to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()