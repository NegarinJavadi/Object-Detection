# Object Detection

A simple YOLO project for detecting objects in images or from a webcam. It also includes a custom hard-hat model that detects helmets, heads, and people.

## Setup

From this folder, run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Try object detection

Place an image at `images/test.jpg`, then run:

```bash
python -m src.detect_image
```

The detected image is saved in `outputs/`. For live webcam detection, run:

```bash
python -m src.detect_webcam
```

Press `q` to close the webcam window.

## Train the hard-hat model

Install the dataset helper, download the dataset, convert it to YOLO format, and train:

```bash
pip install huggingface-hub
python -m src.download_dataset
python -m src.convert_dataset
python -m src.train
```

Training uses YOLO11n and saves the model and charts in `runs/training/`. To test the trained model on a random validation image, run:

```bash
python -m src.predict_custom_model
```

Some scripts open an image window, so they need a desktop environment.
