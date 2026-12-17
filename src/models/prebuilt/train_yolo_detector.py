"""Prebuilt model 3: YOLO character detector (pretrained on COCO, fine-tuned here).

The classifiers need to know where each character is. In the dataset the
boxes are given, but for a new image (or a camera frame) we have to find
them. YOLO, from the ultralytics library, learns to draw those boxes.

Run from the project folder (after make_yolo_dataset):
    python -m src.models.prebuilt.train_yolo_detector

Output: results/models/yolo_char_detector.pt
"""

import shutil

from ultralytics import YOLO

from src.config import MODELS_DIR, RESULTS_DIR, SEED, YOLO_DIR, get_device

START_WEIGHTS = "yolo11n.pt"  # smallest YOLO11 model, pretrained on COCO


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Training on {device}")

    model = YOLO(START_WEIGHTS)
    model.train(
        data=str(YOLO_DIR / "data.yaml"),
        imgsz=224,          # images are 220 x 220, YOLO needs a multiple of 32
        epochs=60,
        batch=32,
        fliplr=0.0,         # no mirror images, plates are never mirrored
        device=0 if device.type == "cuda" else "cpu",
        cache="ram",        # keep the images in memory
        workers=4,          # load batches in parallel
        seed=SEED,
        project=str(RESULTS_DIR / "yolo_runs"),
        name="char_detector",
        exist_ok=True,
    )

    best = RESULTS_DIR / "yolo_runs" / "char_detector" / "weights" / "best.pt"
    shutil.copy(best, MODELS_DIR / "yolo_char_detector.pt")
    print(f"Saved detector to {MODELS_DIR / 'yolo_char_detector.pt'}")


if __name__ == "__main__":
    main()
