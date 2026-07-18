from pathlib import Path
import json
import random
import shutil

SOURCE_DATASET_DIR = Path("dataset/hard-hat-detection")
JSON_PATH = SOURCE_DATASET_DIR / "samples.json"

YOLO_DATASET_DIR = Path("dataset/hard-hat-yolo")

TRAIN_IMAGE_DIR = YOLO_DATASET_DIR / "images" / "train"
VALID_IMAGE_DIR = YOLO_DATASET_DIR / "images" / "valid"
TRAIN_LABEL_DIR = YOLO_DATASET_DIR / "labels" / "train"
VALID_LABEL_DIR = YOLO_DATASET_DIR / "labels" / "valid"

CLASS_NAMES = ["helmet", "head", "person"]

VALIDATION_RATIO = 0.20
RANDOM_SEED = 42

def create_directories() -> None:
    directories = [TRAIN_IMAGE_DIR, VALID_IMAGE_DIR, TRAIN_LABEL_DIR, VALID_LABEL_DIR]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def convert_bounding_box(bounding_box: list[float],) -> tuple[float, float, float, float]:
    
    x_left, y_top, box_width, box_height = bounding_box

    x_center = x_left + box_width / 2
    y_center = y_top + box_height / 2

    return x_center, y_center, box_width, box_height

def create_yolo_label(sample: dict, output_label_path: Path) -> int:
    detections = sample.get("ground_truth", {}).get("detections", [])

    yolo_lines = []

    for detection in detections:
        label = detection.get("label")

        if label not in CLASS_NAMES:
            print(f"Skipping unknown class: {label}")
            continue

        bounding_box = detection.get("bounding_box")

        if not bounding_box or len(bounding_box) != 4:
            continue

        class_id = CLASS_NAMES.index(label)

        x_center, y_center, box_width, box_height = (convert_bounding_box(bounding_box))

        # Skip invalid bounding boxes.
        if not all(
            0 <= value <= 1
            for value in [x_center, y_center, box_width, box_height]):
                print("Skipping invalid box:", bounding_box)
                continue

        yolo_lines.append(
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}")

    output_label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

    return len(yolo_lines)

def main() -> None:
    create_directories()

    with JSON_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    samples = dataset["samples"]

    random.seed(RANDOM_SEED)
    random.shuffle(samples)

    validation_count = int(len(samples) * VALIDATION_RATIO)

    validation_samples = samples[:validation_count]
    training_samples = samples[validation_count:]

    total_images = 0
    total_objects = 0
    missing_images = 0

    dataset_splits = [
        ("train", training_samples, TRAIN_IMAGE_DIR, TRAIN_LABEL_DIR),
        ("valid", validation_samples, VALID_IMAGE_DIR, VALID_LABEL_DIR)]

    for (split_name, split_samples, image_output_dir, label_output_dir) in dataset_splits:

        print(
            f"\nConverting {split_name}: "
            f"{len(split_samples)} images")

        for index, sample in enumerate(split_samples, start=1):
            relative_image_path = Path(sample["filepath"])

            source_image_path = (SOURCE_DATASET_DIR / relative_image_path)

            if not source_image_path.exists():
                print(f"Missing image: {source_image_path}")
                missing_images += 1
                continue

            output_image_path = (image_output_dir / source_image_path.name)

            output_label_path = (label_output_dir / f"{source_image_path.stem}.txt")

            shutil.copy2(source_image_path, output_image_path)

            object_count = create_yolo_label(sample, output_label_path)

            total_images += 1
            total_objects += object_count

            if index % 500 == 0:
                print(
                    f"Processed "
                    f"{index}/{len(split_samples)}")

    print("\nConversion complete")
    print(f"Images converted: {total_images}")
    print(f"Objects converted: {total_objects}")
    print(f"Missing images: {missing_images}")

    print(
        f"Training images: "
        f"{len(training_samples)}")

    print(
        f"Validation images: "
        f"{len(validation_samples)}")

    print(
        f"YOLO dataset: {YOLO_DATASET_DIR}")

if __name__ == "__main__":
    main()