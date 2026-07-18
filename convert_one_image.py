from pathlib import Path
import json
import shutil
import cv2

DATASET_DIR = Path("dataset/hard-hat-detection")
JSON_PATH = DATASET_DIR / "samples.json"

OUTPUT_DIR = Path("dataset/yolo-test")
OUTPUT_IMAGE_DIR = OUTPUT_DIR / "images"
OUTPUT_LABEL_DIR = OUTPUT_DIR / "labels"

CLASS_NAMES = ["helmet", "head", "person"]

def convert_to_yolo(bounding_box: list[float]) -> tuple[float, float, float, float]:
    x_left, y_top, width, height = bounding_box

    x_center = x_left + width / 2
    y_center = y_top + height / 2

    return x_center, y_center, width, height

def main() -> None:
    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    with JSON_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    sample = dataset["samples"][0]

    relative_image_path = Path(sample["filepath"])
    source_image_path = DATASET_DIR / relative_image_path

    output_image_path = OUTPUT_IMAGE_DIR / source_image_path.name
    output_label_path = OUTPUT_LABEL_DIR / f"{source_image_path.stem}.txt"

    shutil.copy2(source_image_path, output_image_path)

    detections = sample["ground_truth"]["detections"]

    yolo_lines = []

    for detection in detections:
        label = detection["label"]

        if label not in CLASS_NAMES:
            print(f"Skipping unknown class: {label}")
            continue

        class_id = CLASS_NAMES.index(label)

        x_center, y_center, width, height = convert_to_yolo(detection["bounding_box"])

        yolo_line = (
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}")

        yolo_lines.append(yolo_line)

    output_label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

    print(f"Image copied to: {output_image_path}")
    print(f"Label created at: {output_label_path}")
    print(f"Objects converted: {len(yolo_lines)}")

if __name__ == "__main__":
    main()