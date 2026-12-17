"""Evaluate and compare all models on the test set (never used for training).

Run from the project folder (after all models are trained):
    python -m src.evaluation.evaluate_models

Four parts:
  1. Character classifiers on the true character boxes:
     accuracy, precision, recall, F1, time per character, confusion matrix
  2. YOLO detectors: characters on plates, and plates on car photos
     (precision, recall, mAP)
  3. Plate reading (character detector + each classifier) on test plate close-ups:
     whole plate correct, character error rate, time per plate
  4. The full system on test car photos (find the plate, then read it):
     plate found, whole plate correct, character error rate, time per photo

Everything is saved in results/evaluation/.
"""

import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from ultralytics import YOLO

from src.config import (CLASSES, MODEL_NAMES, MODELS_DIR, PLATE_YOLO_DIR, PLATES_DIR,
                        RESULTS_DIR, YOLO_DIR)
from src.models.classifiers import load_classifier
from src.models.train_utils import load_split
from src.pipeline import CarReader, PlateReader, draw_car_result, draw_result, reading_order
from src.preprocessing.combine_plate_datasets import ealpr_plate
from src.preprocessing.load_data import clean_annotations, load_annotations

OUT_DIR = RESULTS_DIR / "evaluation"


def model_size_mb(name):
    files = {"pca_knn": "pca_knn.joblib", "pca_knn_scratch": "pca_knn_scratch.npz",
             "resnet18": "resnet18.pt", "custom_cnn": "custom_cnn.pt"}
    return (MODELS_DIR / files[name]).stat().st_size / 1e6


def time_per_char_ms(classifier, X):
    """Average time to classify one character when they come one at a time
    (like in a live camera, where each plate has only a few characters)."""
    sample = X[:200]
    classifier.predict(sample[:1])  # warm up (first GPU call is slow)
    start = time.perf_counter()
    for crop in sample:
        classifier.predict(crop[None])
    return (time.perf_counter() - start) / len(sample) * 1000


def evaluate_classifiers():
    """Part 1: every classifier on the true character crops."""
    X_test, y_test = load_split("test")
    rows = []
    per_class = pd.DataFrame({"class": CLASSES})

    for name, title in MODEL_NAMES.items():
        print(f"Evaluating {title}")
        classifier = load_classifier(name)
        pred, _ = classifier.predict(X_test)

        p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro",
                                                      zero_division=0)
        rows.append({
            "model": title,
            "accuracy": accuracy_score(y_test, pred),
            "precision (macro)": p,
            "recall (macro)": r,
            "F1 (macro)": f1,
            "ms per character": time_per_char_ms(classifier, X_test),
            "size (MB)": model_size_mb(name),
        })

        _, _, f1_each, _ = precision_recall_fscore_support(
            y_test, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
        per_class[name] = f1_each

        # Confusion matrix, each row divided by its total (so rows show recall)
        cm = confusion_matrix(y_test, pred, labels=range(len(CLASSES)), normalize="true")
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, xticklabels=CLASSES, yticklabels=CLASSES, cmap="Blues",
                    vmin=0, vmax=1, square=True)
        plt.title(f"Confusion matrix: {title}")
        plt.xlabel("predicted")
        plt.ylabel("true")
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"confusion_{name}.png", dpi=110)
        plt.close()

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "classifier_comparison.csv", index=False)
    per_class.to_csv(OUT_DIR / "f1_per_class.csv", index=False)

    # Bar chart of the four main scores
    scores = table.set_index("model")[["accuracy", "precision (macro)", "recall (macro)",
                                       "F1 (macro)"]]
    ax = scores.plot(kind="bar", figsize=(11, 5), ylim=(0, 1), rot=0)
    ax.set_title("Character classifiers on the test set")
    ax.set_xticklabels([t.split(" (")[0] + "\n(" + t.split(" (")[1] for t in scores.index],
                       fontsize=8)
    ax.set_xlabel("")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "classifier_scores.png", dpi=120)
    plt.close()
    return table


def evaluate_detectors():
    """Part 2: how well the two YOLO detectors find their objects on their test sets."""
    detectors = [
        ("characters on plates", "yolo_char_detector.pt", YOLO_DIR, 224),
        ("plates on car photos", "yolo_plate_detector.pt", PLATE_YOLO_DIR, 640),
    ]
    rows = []
    for task, weights, data_dir, size in detectors:
        print(f"Evaluating the YOLO detector for {task}")
        detector = YOLO(str(MODELS_DIR / weights))
        metrics = detector.val(data=str(data_dir / "data.yaml"), split="test", imgsz=size,
                               workers=0, project=str(RESULTS_DIR / "yolo_runs"),
                               name=f"test_{weights[:-3]}", exist_ok=True, verbose=False)
        rows.append({
            "detector": task,
            "precision": metrics.box.mp,
            "recall": metrics.box.mr,
            "mAP50": metrics.box.map50,
            "mAP50-95": metrics.box.map,
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "detector_results.csv", index=False)
    return table


def edit_distance(a, b):
    """Smallest number of insert, delete or replace steps to turn list a into list b."""
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)]


def true_texts():
    """Return {file name: true plate text} for the test plate close-ups,
    built from the true boxes (the text is a list like ["baa", "jeem", "5", "8"])."""
    df, _ = clean_annotations(load_annotations("test"))
    truth = {}
    for filename, boxes in df.groupby("filename"):
        chars = [{"label": r.label, "x": (r.x1 + r.x2) / 2} for _, r in boxes.iterrows()]
        letters, digits = reading_order(chars)
        truth[filename] = letters + digits
    return truth


def evaluate_plates():
    """Part 3: read the test plate close-ups with the detector + each classifier."""
    truth = true_texts()

    readers = {name: PlateReader(name) for name in MODEL_NAMES}
    first = next(iter(readers.values()))
    images = {name: cv2.imread(str(PLATES_DIR / "test" / name)) for name in truth}

    # Detect once per image and share the boxes, so every classifier gets the same input
    first.detect(next(iter(images.values())))  # warm up
    boxes, detect_ms = {}, []
    for name, image in images.items():
        start = time.perf_counter()
        boxes[name] = first.detect(image)
        detect_ms.append((time.perf_counter() - start) * 1000)

    rows, examples = [], []
    for model_name, reader in readers.items():
        reader.classify(images[next(iter(images))], boxes[next(iter(images))])  # warm up
        correct, errors, total_chars, classify_ms = 0, 0, 0, []
        for name, image in images.items():
            start = time.perf_counter()
            labels, _ = reader.classify(image, boxes[name])
            classify_ms.append((time.perf_counter() - start) * 1000)

            chars = [{"label": l, "x": (b[0] + b[2]) / 2} for l, b in zip(labels, boxes[name])]
            letters, digits = reading_order(chars)
            predicted = letters + digits

            correct += predicted == truth[name]
            errors += edit_distance(predicted, truth[name])
            total_chars += len(truth[name])
            if model_name == "custom_cnn" and len(examples) < 12:
                examples.append((name, predicted, truth[name]))

        rows.append({
            "model": MODEL_NAMES[model_name],
            "plates fully correct": correct / len(images),
            "character error rate": errors / total_chars,
            "ms per plate (detect + classify)": np.mean(detect_ms) + np.mean(classify_ms),
            "plates per second": 1000 / (np.mean(detect_ms) + np.mean(classify_ms)),
        })

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "plate_reading_results.csv", index=False)
    save_examples(examples, readers["custom_cnn"])
    return table


def save_examples(examples, reader):
    """Save test plates with the predicted and the true text."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 13))
    for ax, (name, predicted, truth) in zip(axes.flat, examples):
        image = cv2.imread(str(PLATES_DIR / "test" / name))
        result = reader.read(image)
        drawn = cv2.cvtColor(draw_result(image, result), cv2.COLOR_BGR2RGB)
        ax.imshow(drawn)
        color = "green" if predicted == truth else "red"
        ax.set_title(f"pred: {' '.join(predicted)}\ntrue: {' '.join(truth)}",
                     fontsize=8, color=color)
        ax.axis("off")
    plt.suptitle("Custom CNN plate reading on test images (green = fully correct)")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(OUT_DIR / "sample_predictions.png", dpi=110)
    plt.close()


def evaluate_cars():
    """Part 4: the full system on test car photos: find the plate, then read it.

    EALPR has both the car photo and the plate close-up of the same car, so the
    true text comes from the close-up. Only photos with exactly one plate are
    used, so we know which plate to compare with.
    """
    photos = {p.stem: p for p in (PLATE_YOLO_DIR / "test" / "images").iterdir()}

    # The plate texts of each test car (close-ups not from an EALPR car are skipped)
    texts_of_car = {}
    for filename, text in true_texts().items():
        plate = ealpr_plate(filename)
        if plate:
            texts_of_car.setdefault(plate[:4], []).append(text)

    truth = {}
    for car, texts in texts_of_car.items():
        label = (PLATE_YOLO_DIR / "test" / "labels" / f"{car}.txt").read_text()
        n_boxes = len(label.split()) // 5  # one box is 5 numbers: class x y w h
        if len(texts) == 1 and n_boxes == 1:
            truth[car] = texts[0]

    rows, examples = [], []
    for model_name, title in MODEL_NAMES.items():
        print(f"Reading {len(truth)} test car photos with {title}")
        reader = CarReader(model_name)
        found, correct, errors, total_chars, ms = 0, 0, 0, 0, []
        for car, text in truth.items():
            image = cv2.imread(str(photos[car]))
            result = reader.read(image)
            ms.append(result["find_ms"] + result["read_ms"])
            predicted = []
            if result["plates"]:
                found += 1
                letters, digits = reading_order(result["plates"][0]["result"]["chars"])
                predicted = letters + digits  # the most certain plate
            correct += predicted == text
            errors += edit_distance(predicted, text)
            total_chars += len(text)
            if model_name == "custom_cnn" and len(examples) < 12:
                examples.append((image, result, predicted, text))

        rows.append({
            "model": title,
            "plate found": found / len(truth),
            "plates fully correct": correct / len(truth),
            "character error rate": errors / total_chars,
            # median, because the first photo of each new size is slow on the GPU
            "ms per photo (median)": np.median(ms),
        })

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "car_reading_results.csv", index=False)
    save_car_examples(examples)
    return table


def save_car_examples(examples):
    """Save test car photos with the found plate, the predicted and the true text."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, (image, result, predicted, truth) in zip(axes.flat, examples):
        scale = 640 / max(image.shape[:2])  # draw at a size where the text is readable
        ax.imshow(cv2.cvtColor(draw_car_result(image, result, scale), cv2.COLOR_BGR2RGB))
        color = "green" if predicted == truth else "red"
        ax.set_title(f"pred: {' '.join(predicted) or 'no plate found'}\ntrue: {' '.join(truth)}",
                     fontsize=8, color=color)
        ax.axis("off")
    plt.suptitle("Full system on test car photos, custom CNN (green = fully correct)")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(OUT_DIR / "sample_car_predictions.png", dpi=100)
    plt.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    classifiers = evaluate_classifiers()
    detector = evaluate_detectors()
    plates = evaluate_plates()
    cars = evaluate_cars()

    report = (
        "1. Character classifiers (test set, true boxes)\n"
        f"{classifiers.round(4).to_string(index=False)}\n\n"
        "2. YOLO detectors (test sets)\n"
        f"{detector.round(4).to_string(index=False)}\n\n"
        "3. Plate reading on test plate close-ups (detector + classifier)\n"
        f"{plates.round(4).to_string(index=False)}\n\n"
        "4. Full system on test car photos (find the plate, then read it)\n"
        f"{cars.round(4).to_string(index=False)}\n"
    )
    (OUT_DIR / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"All results saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
