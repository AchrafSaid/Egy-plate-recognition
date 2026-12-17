"""Explore and visualize the dataset before training any model.

Run from the project folder (after combine_plate_datasets):
    python -m src.preprocessing.explore_data

Plots and a text summary are saved in results/eda/.
"""

import matplotlib
matplotlib.use("Agg")  # save plots to files without opening windows
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from PIL import Image

from src.config import CLASSES, DIGITS, PLATES_DIR, RESULTS_DIR, SPLITS
from src.preprocessing.load_data import clean_annotations, list_images, load_all_annotations

OUT_DIR = RESULTS_DIR / "eda"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_all_annotations()
    lines = []  # text summary, saved at the end

    # 1. Basic look at the table (same steps as Lab 2)
    lines.append(f"Table shape: {df.shape}")
    lines.append("First rows:\n" + df.head().to_string())
    lines.append("Missing values per column:\n" + df.isnull().sum().to_string())
    lines.append("Statistics of the box corners:\n" + df.describe().to_string())

    # 2. Images and boxes per split
    for split in SPLITS:
        images = list_images(split)
        labeled = set(df[df.split == split].filename)
        no_label = [name for name in images if name not in labeled]
        from_ealpr = sum(name.startswith("ealpr_") for name in images)
        lines.append(
            f"{split}: {len(images)} images ({len(images) - from_ealpr} from Roboflow, "
            f"{from_ealpr} added from EALPR), {len(labeled)} with labels, "
            f"{len(no_label)} without labels, {(df.split == split).sum()} boxes"
        )

    # 3. Clean the table and report what was removed
    clean, report = clean_annotations(df)
    lines.append("Cleaning report: " + str(report))
    unknown = set(clean.label) - set(CLASSES)
    lines.append(f"Number of classes: {clean.label.nunique()}, unknown labels: {unknown or 'none'}")

    # Extra columns used by the plots
    clean["width"] = clean.x2 - clean.x1
    clean["height"] = clean.y2 - clean.y1
    clean["type"] = clean.label.apply(lambda c: "digit" if c in DIGITS else "letter")

    # 4. Bar chart: number of boxes for each class
    plt.figure(figsize=(14, 5))
    order = clean.label.value_counts().index
    sns.countplot(data=clean, x="label", order=order, color="steelblue")
    plt.title("Number of characters per class (all splits)")
    plt.xlabel("class")
    plt.ylabel("count")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=120)
    plt.close()

    # 5. Pie chart: size of each split
    counts = [clean[clean.split == s].filename.nunique() for s in SPLITS]
    plt.figure(figsize=(5, 5))
    plt.pie(counts, labels=SPLITS, autopct="%1.1f%%")
    plt.title("Images per split")
    plt.axis("equal")
    plt.savefig(OUT_DIR / "split_sizes.png", dpi=120)
    plt.close()

    # 6. Histogram: how many characters each plate has
    per_image = clean.groupby("filename").size()
    plt.figure(figsize=(6, 4))
    plt.hist(per_image, bins=range(1, per_image.max() + 2), align="left", rwidth=0.8)
    plt.title("Characters per plate image")
    plt.xlabel("number of characters")
    plt.ylabel("number of images")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "chars_per_image.png", dpi=120)
    plt.close()

    # 7. Box plots: size of the character boxes (shows outliers)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.boxplot(data=clean, x="type", y="width", ax=axes[0])
    sns.boxplot(data=clean, x="type", y="height", ax=axes[1])
    axes[0].set_title("Box width (pixels)")
    axes[1].set_title("Box height (pixels)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "box_sizes.png", dpi=120)
    plt.close()

    # 8. Scatter plot: width against height of every box
    plt.figure(figsize=(6, 5))
    sns.scatterplot(data=clean, x="width", y="height", hue="type", s=8, alpha=0.4)
    plt.title("Box width vs height")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "box_width_vs_height.png", dpi=120)
    plt.close()

    # 9. A few training images with their boxes drawn on them
    samples = clean[clean.split == "train"].filename.drop_duplicates().sample(8, random_state=1)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, name in zip(axes.flat, samples):
        ax.imshow(Image.open(PLATES_DIR / "train" / name))
        for _, row in clean[clean.filename == name].iterrows():
            rect = patches.Rectangle((row.x1, row.y1), row.width, row.height,
                                     fill=False, color="red", linewidth=1)
            ax.add_patch(rect)
            ax.text(row.x1, row.y1 - 2, row.label, color="yellow", fontsize=8,
                    backgroundcolor="black")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sample_images.png", dpi=120)
    plt.close()

    summary = "\n\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nPlots saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
