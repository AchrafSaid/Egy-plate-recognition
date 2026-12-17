"""Read the annotation files of the plate dataset into a pandas table.

The plate dataset is the Roboflow dataset plus the extra EALPR plates, put
together by combine_plate_datasets (same file format as the Roboflow dataset).
"""

import pandas as pd

from src.config import PLATE_SIZE, PLATES_DIR, SPLITS

COLUMNS = ["filename", "x1", "y1", "x2", "y2", "label"]


def load_annotations(split):
    """Return one row per character box for one split (train, valid or test)."""
    path = PLATES_DIR / split / "_annotations.csv"
    # The csv file has no header line, so we give the column names ourselves.
    # dtype=str for the label keeps digit labels like "0" as text.
    df = pd.read_csv(path, header=None, names=COLUMNS, dtype={"label": str})
    df["split"] = split
    return df


def load_all_annotations():
    """Return the boxes of all three splits in one table."""
    return pd.concat([load_annotations(s) for s in SPLITS], ignore_index=True)


def list_images(split):
    """Return the names of all jpg images in one split folder."""
    return sorted(p.name for p in (PLATES_DIR / split).glob("*.jpg"))


def clean_annotations(df):
    """Remove bad rows and return (clean table, report of what was removed)."""
    report = {}

    before = len(df)
    df = df.dropna()
    report["rows with missing values"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates()
    report["duplicate rows"] = before - len(df)

    # Keep the box inside the image
    df = df.copy()
    for col in ["x1", "y1", "x2", "y2"]:
        df[col] = df[col].clip(0, PLATE_SIZE)

    # A box must have a positive width and height
    before = len(df)
    df = df[(df.x2 > df.x1) & (df.y2 > df.y1)]
    report["boxes with zero size"] = before - len(df)

    return df.reset_index(drop=True), report
