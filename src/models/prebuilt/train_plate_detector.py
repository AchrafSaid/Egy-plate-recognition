"""Prebuilt model 4: YOLO plate detector (pretrained on COCO, fine-tuned here).

Finds the license plate in a photo of a whole car (or a camera frame).
The plate is then cut out and passed to the character reader.

Run from the project folder (after make_plate_dataset):
    python -m src.models.prebuilt.train_plate_detector

Output: results/models/yolo_plate_detector.pt
"""

import shutil

from ultralytics import YOLO

from src.config import MODELS_DIR, PLATE_YOLO_DIR, RESULTS_DIR, SEED, get_device

START_WEIGHTS = "yolo11n.pt"  # smallest YOLO11 model, pretrained on COCO


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Training on {device}")

    model = YOLO(START_WEIGHTS)
    model.train(
        data=str(PLATE_YOLO_DIR / "data.yaml"),
        imgsz=640,          # car photos are big and plates can be small, so keep detail
        epochs=100,
        batch=16,
        # Photos are often taken from the side, so also show the model
        # turned, slanted and tilted copies of the training photos
        degrees=10,         # turn by up to 10 degrees
        shear=5,            # slant by up to 5 degrees
        perspective=0.0005, # look at the car from a small angle
        fliplr=0.5,         # mirror half of the photos (fine here: this model only finds the plate, it does not read it)
        device=0 if device.type == "cuda" else "cpu",
        cache="ram",        # keep the resized photos in memory (big photos are slow to decode)
        workers=4,          # load batches in parallel
        seed=SEED,
        project=str(RESULTS_DIR / "yolo_runs"),
        name="plate_detector",
        exist_ok=True,
    )

    best = RESULTS_DIR / "yolo_runs" / "plate_detector" / "weights" / "best.pt"
    shutil.copy(best, MODELS_DIR / "yolo_plate_detector.pt")
    print(f"Saved detector to {MODELS_DIR / 'yolo_plate_detector.pt'}")


if __name__ == "__main__":
    main()
