from pathlib import Path
from huggingface_hub import snapshot_download

DATASET_DIR = Path("dataset/hard-hat-detection") 

def download_dataset() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting dataset download...")
    print(f"Destination: {DATASET_DIR}")

    downloaded_path = snapshot_download(repo_id="Voxel51/hard-hat-detection", repo_type="dataset", local_dir=DATASET_DIR)

    print("\nDownload completed.")
    print(f"Dataset saved at: {downloaded_path}")

if __name__ == "__main__":
    download_dataset()