"""Put the plate close-ups of both datasets together, split by car.

Run from the project folder (after make_plate_dataset):
    python -m src.preprocessing.combine_plate_datasets

Dataset 1 (Roboflow) has 3,724 plate close-ups. 1,182 of them were cut from
EALPR car photos. EALPR has about 850 more plates with character boxes that
Roboflow does not have, so we add them. More real plates cut from car photos
help the models read plates found by the plate detector.

Steps:
  1. read the split of every EALPR car photo (made by make_plate_dataset)
  2. Roboflow plates keep their split, except plates cut from an EALPR car
     photo: they go to the split of their car. So the plate of a test car is
     never used for training, and the full system (car photo in, plate text
     out) can be tested fairly on the test car photos.
  3. new EALPR plates: stretch to 220 x 220 (like Roboflow did), turn the
     boxes into pixels and the Arabic labels into our class names
  4. plates whose car photo is not used (duplicate or broken photo) are left out

Output: data/processed/plates/{train,valid,test}/ with the images and an
_annotations.csv file in the same format as the Roboflow dataset.
"""

import re
import shutil

import cv2
import pandas as pd

from src.config import (ARABIC, DATA_DIR, EALPR_PLATES_DIR, PLATE_SIZE, PLATE_YOLO_DIR,
                        PLATES_DIR, SPLITS)
from src.preprocessing.load_data import COLUMNS

# EALPR writes three letters with other Unicode characters than we do
EALPR_LETTERS = {"أ": "alif", "ھ": "haa", "ى": "yaa"}

# EALPR boxes are a little smaller than Roboflow boxes. On the plates that are in
# both datasets they are 1.3 pixels narrower and 2.7 pixels shorter on average,
# so we grow them by half of that on each side.
GROW_X, GROW_Y = 0.65, 1.35


def car_splits():
    """Return {car id: split} of the EALPR car photos (made by make_plate_dataset)."""
    return {path.stem: split for split in SPLITS
            for path in (PLATE_YOLO_DIR / split / "images").iterdir()}


def ealpr_plate(filename):
    """Return the EALPR plate name in a file name (like 0075_license_plate_2), or None
    if the plate is not from EALPR. The first 4 digits are the id of the car photo.
    Roboflow kept this name at the start: 0075_license_plate_2_png.rf.<code>.jpg"""
    match = re.search(r"\d{4}_license_plate_\d", filename)
    return match.group(0) if match else None


def read_ealpr_boxes(label_path, classes, to_name):
    """Return the boxes of one EALPR label file as [x1, y1, x2, y2, label]
    in pixels of the 220 x 220 plate."""
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        xc, yc, w, h = (float(v) * PLATE_SIZE for v in parts[1:])
        boxes.append([round(xc - w / 2 - GROW_X), round(yc - h / 2 - GROW_Y),
                      round(xc + w / 2 + GROW_X), round(yc + h / 2 + GROW_Y),
                      to_name[classes[int(parts[0])]]])
    return boxes


def main():
    cars = car_splits()
    if PLATES_DIR.exists():
        shutil.rmtree(PLATES_DIR)
    for split in SPLITS:
        (PLATES_DIR / split).mkdir(parents=True)

    rows = {split: [] for split in SPLITS}
    report = {"Roboflow plates": 0, "moved to the split of their car": 0,
              "new EALPR plates": 0, "left out, car photo not used": 0,
              "left out, no boxes or no image": 0}

    # 1. Roboflow plates
    in_roboflow = set()
    for split in SPLITS:
        table = pd.read_csv(DATA_DIR / split / "_annotations.csv", header=None,
                            names=COLUMNS, dtype={"label": str})
        boxes_by_file = dict(tuple(table.groupby("filename")))
        for path in sorted((DATA_DIR / split).glob("*.jpg")):
            new_split = split
            plate = ealpr_plate(path.name)
            if plate:
                in_roboflow.add(plate)
                if plate[:4] not in cars:
                    report["left out, car photo not used"] += 1
                    continue
                new_split = cars[plate[:4]]
                report["moved to the split of their car"] += new_split != split
            shutil.copy(path, PLATES_DIR / new_split / path.name)
            if path.name in boxes_by_file:
                rows[new_split] += boxes_by_file[path.name].values.tolist()
            report["Roboflow plates"] += 1

    # 2. EALPR plates that Roboflow does not have
    classes = (EALPR_PLATES_DIR / "classes.txt").read_text(encoding="utf-8").split()
    to_name = {arabic: name for name, arabic in ARABIC.items()}
    to_name.update(EALPR_LETTERS)
    for label_path in sorted((EALPR_PLATES_DIR / "labels").glob("*.txt")):
        plate = label_path.stem
        if plate in in_roboflow:
            continue  # Roboflow has this plate already, with checked labels
        if plate[:4] not in cars:
            report["left out, car photo not used"] += 1
            continue
        boxes = read_ealpr_boxes(label_path, classes, to_name)
        image = cv2.imread(str(EALPR_PLATES_DIR / "images" / (plate + ".png")))
        if not boxes or image is None:
            report["left out, no boxes or no image"] += 1
            continue
        name = f"ealpr_{plate}.jpg"
        split = cars[plate[:4]]
        cv2.imwrite(str(PLATES_DIR / split / name), cv2.resize(image, (PLATE_SIZE, PLATE_SIZE)))
        rows[split] += [[name] + box for box in boxes]
        report["new EALPR plates"] += 1

    # 3. One annotation file per split, same format as Roboflow (no header line)
    for split in SPLITS:
        pd.DataFrame(rows[split], columns=COLUMNS).to_csv(
            PLATES_DIR / split / "_annotations.csv", header=False, index=False)
        n_images = len(list((PLATES_DIR / split).glob("*.jpg")))
        print(f"{split}: {n_images} plate images, {len(rows[split])} character boxes")
    print(report)


if __name__ == "__main__":
    main()
