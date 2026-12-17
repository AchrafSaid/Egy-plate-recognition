"""Prepare the car photos (EALPR) for training the plate detector.

Run from the project folder (after download_car_dataset):
    python -m src.preprocessing.make_plate_dataset

Steps:
  1. check that every image has a valid label file
  2. remove exact duplicate images (so the same photo is never in train and test)
  3. split into train / valid / test (80 / 10 / 10), the dataset has no split of its own
     and remove broken (cut off) image files
  4. copy into the YOLO folder layout and write data.yaml
  5. save a picture of some samples with their plate boxes

Output: data/processed/yolo_plates/
"""

import hashlib
import random
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image

from src.config import CAR_DATA_DIR, PLATE_YOLO_DIR, RESULTS_DIR, SEED


def read_boxes(label_path):
    """Return the boxes of one label file, or None if the file is not valid."""
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5 or parts[0] != "0":
            return None
        values = [float(v) for v in parts[1:]]
        if not all(0 <= v <= 1 for v in values) or values[2] == 0 or values[3] == 0:
            return None
        boxes.append(values)
    return boxes


def is_broken(image_path):
    """True if the image file is damaged, for example cut off before its end."""
    try:
        with Image.open(image_path) as im:
            im.load()  # decodes every pixel, fails on a cut off file
        return False
    except OSError:
        return True


def main():
    images = sorted((CAR_DATA_DIR / "images").iterdir())
    kept, seen, report = [], set(), {"no label": 0, "bad label": 0, "duplicate": 0}

    for image in images:
        label = CAR_DATA_DIR / "labels" / (image.stem + ".txt")
        if not label.exists():
            report["no label"] += 1
            continue
        boxes = read_boxes(label)
        if not boxes:
            report["bad label"] += 1
            continue
        digest = hashlib.md5(image.read_bytes()).hexdigest()
        if digest in seen:
            report["duplicate"] += 1
            continue
        seen.add(digest)
        kept.append((image, label, boxes))

    print(f"{len(images)} images, removed: {report}, kept {len(kept)}")

    random.Random(SEED).shuffle(kept)
    n_test = n_valid = len(kept) // 10
    splits = {
        "test": kept[:n_test],
        "valid": kept[n_test:n_test + n_valid],
        "train": kept[n_test + n_valid:],
    }

    # Remove broken files after the split, so removing one never moves other
    # photos to a different split
    for split, items in splits.items():
        broken = [image.name for image, _, _ in items if is_broken(image)]
        if broken:
            print(f"{split}: removed broken image files {broken}")
        splits[split] = [item for item in items if item[0].name not in broken]

    if PLATE_YOLO_DIR.exists():
        shutil.rmtree(PLATE_YOLO_DIR)
    for split, items in splits.items():
        (PLATE_YOLO_DIR / split / "images").mkdir(parents=True)
        (PLATE_YOLO_DIR / split / "labels").mkdir(parents=True)
        for image, label, _ in items:
            shutil.copy(image, PLATE_YOLO_DIR / split / "images" / image.name)
            shutil.copy(label, PLATE_YOLO_DIR / split / "labels" / label.name)
        plates = sum(len(b) for _, _, b in items)
        print(f"{split}: {len(items)} images, {plates} plates")

    (PLATE_YOLO_DIR / "data.yaml").write_text(
        f"path: {PLATE_YOLO_DIR.as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: plate\n"
    )

    # Some training photos with their plate boxes, to check the labels by eye
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, (image, _, boxes) in zip(axes.flat, splits["train"][:8]):
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        for xc, yc, bw, bh in boxes:
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            cv2.rectangle(rgb, (x1, y1), (x2, y2), (255, 0, 0), max(2, w // 200))
        ax.imshow(rgb)
        ax.axis("off")
    plt.tight_layout()
    out = RESULTS_DIR / "eda" / "car_samples_with_plates.png"
    plt.savefig(out, dpi=90)
    plt.close()
    print(f"Wrote {PLATE_YOLO_DIR / 'data.yaml'} and {out}")


if __name__ == "__main__":
    main()
