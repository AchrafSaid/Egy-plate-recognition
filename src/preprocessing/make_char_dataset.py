"""Cut every labeled character out of the plate images.

Run from the project folder (after combine_plate_datasets):
    python -m src.preprocessing.make_char_dataset

Output: data/processed/chars/{train,valid,test}.npz
    X: character images, shape (N, CHAR_SIZE, CHAR_SIZE), values 0 to 255
    y: class id of each character (index in config.CLASSES)
"""

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import CHARS_DIR, CLASS_TO_ID, CLASSES, PLATES_DIR, RESULTS_DIR, SPLITS
from src.preprocessing.char_crop import crop_char
from src.preprocessing.load_data import clean_annotations, load_annotations


def build_split(split):
    df, report = clean_annotations(load_annotations(split))
    print(f"{split}: removed {report}")

    images, labels = [], []
    # Read each plate image once, then cut all of its boxes
    for filename, boxes in df.groupby("filename"):
        gray = cv2.imread(str(PLATES_DIR / split / filename), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"  could not read {filename}, skipped")
            continue
        for _, row in boxes.iterrows():
            images.append(crop_char(gray, row.x1, row.y1, row.x2, row.y2))
            labels.append(CLASS_TO_ID[row.label])

    X = np.stack(images)
    y = np.array(labels, dtype=np.int64)
    np.savez_compressed(CHARS_DIR / f"{split}.npz", X=X, y=y)
    print(f"  saved {len(y)} characters")
    return X, y


def save_class_samples(X, y):
    """Save a grid with 8 examples of every class, to check labels by eye."""
    rows = len(CLASSES)
    fig, axes = plt.subplots(rows, 8, figsize=(8, rows * 1.1))
    rng = np.random.default_rng(0)
    for class_id, name in enumerate(CLASSES):
        idx = np.where(y == class_id)[0]
        pick = rng.choice(idx, size=min(8, len(idx)), replace=False)
        for col in range(8):
            ax = axes[class_id, col]
            ax.axis("off")
            if col < len(pick):
                ax.imshow(X[pick[col]], cmap="gray")
        axes[class_id, 0].set_title(name, fontsize=8, loc="left")
    plt.tight_layout()
    out = RESULTS_DIR / "eda" / "char_samples_per_class.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=80)
    plt.close()
    print(f"Sample grid saved to {out}")


def main():
    CHARS_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        X, y = build_split(split)
        if split == "train":
            save_class_samples(X, y)


if __name__ == "__main__":
    main()
