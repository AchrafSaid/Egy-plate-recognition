"""Convert the annotations to YOLO format so YOLO can learn to find characters.

Run from the project folder (after combine_plate_datasets):
    python -m src.preprocessing.make_yolo_dataset

The detector only answers "where is a character". It uses one class called
"char". Deciding which character it is, is the job of the classifiers.

Output: data/processed/yolo/ with images/, labels/ and data.yaml
"""

import shutil

from src.config import PLATE_SIZE, PLATES_DIR, SPLITS, YOLO_DIR
from src.preprocessing.load_data import clean_annotations, list_images, load_annotations


def convert_split(split):
    image_dir = YOLO_DIR / split / "images"
    label_dir = YOLO_DIR / split / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    df, _ = clean_annotations(load_annotations(split))
    boxes_by_file = dict(tuple(df.groupby("filename")))

    for name in list_images(split):
        shutil.copy(PLATES_DIR / split / name, image_dir / name)

        # One line per box: class x_center y_center width height (all 0 to 1).
        # Images without boxes get an empty file (YOLO treats them as background).
        lines = []
        if name in boxes_by_file:
            for _, row in boxes_by_file[name].iterrows():
                xc = (row.x1 + row.x2) / 2 / PLATE_SIZE
                yc = (row.y1 + row.y2) / 2 / PLATE_SIZE
                w = (row.x2 - row.x1) / PLATE_SIZE
                h = (row.y2 - row.y1) / PLATE_SIZE
                lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        (label_dir / (name[:-4] + ".txt")).write_text("\n".join(lines))

    print(f"{split}: {len(list_images(split))} images converted")


def main():
    # Start from an empty folder, so no old image is left in the wrong split
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for split in SPLITS:
        convert_split(split)

    yaml_text = (
        f"path: {YOLO_DIR.as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: char\n"
    )
    (YOLO_DIR / "data.yaml").write_text(yaml_text)
    print(f"Wrote {YOLO_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()
