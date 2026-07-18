from pathlib import Path
from ultralytics import YOLO

DATASET_CONFIG = Path("dataset/hard-hat-yolo/data.yaml")
RUNS_DIR = Path("runs")

def main() -> None:
    print(f"Project directory: {Path}")
    print(f"Dataset configuration: {DATASET_CONFIG}")

    if not DATASET_CONFIG.exists():
        raise FileNotFoundError(f"data.yaml was not found at: {DATASET_CONFIG}")

    model = YOLO("yolo11n.pt")

    model.train(
        data=str(DATASET_CONFIG),
        epochs=3,
        imgsz=416,
        batch=8,
        device="cpu",
        workers=4,
        fraction=0.1,
        project=str(RUNS_DIR),
        name="hard-hat-test",
        exist_ok=True,
    )

if __name__ == "__main__":
    main()