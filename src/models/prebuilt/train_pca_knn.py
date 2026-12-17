"""Prebuilt model 1: PCA + KNN (the classical baseline from the 2021 paper).

Both PCA and KNN come ready made from scikit-learn.
We only choose their settings using the validation set.

Run from the project folder:
    python -m src.models.prebuilt.train_pca_knn

Output: results/models/pca_knn.joblib
"""

import json
import time

import joblib
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, SEED
from src.models.train_utils import load_split, to_features

PCA_OPTIONS = [20, 30, 45, 60, 90, 120]
K_OPTIONS = [1, 3, 5, 7]
# Lab 2 scales every pixel with StandardScaler. We try with and without it,
# because it gives the noisy pixels around a character the same weight as
# the pixels of the character itself.
SCALER_OPTIONS = [False, True]


def build(n_components, k, scaler):
    # 1. (if chosen) scale every pixel, 2. keep the main PCA directions,
    # 3. vote with the k nearest neighbours
    steps = [("scaler", StandardScaler())] if scaler else []
    steps += [
        ("pca", PCA(n_components=n_components, random_state=SEED)),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights="distance")),
    ]
    return Pipeline(steps)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split("train")
    X_valid, y_valid = load_split("valid")
    X_train, X_valid = to_features(X_train), to_features(X_valid)

    # Try each setting. The scaler and PCA are fitted on train only,
    # then checked on valid, so no information leaks from valid into training.
    results = []
    for scaler in SCALER_OPTIONS:
        for n in PCA_OPTIONS:
            for k in K_OPTIONS:
                model = build(n, k, scaler).fit(X_train, y_train)
                acc = model.score(X_valid, y_valid)
                results.append({"pixel_scaler": scaler, "pca_components": n, "k": k,
                                "valid_acc": acc})
                print(f"scaler {str(scaler):5}  PCA {n:3d}  k {k}  valid accuracy {acc:.4f}")

    best = max(results, key=lambda r: r["valid_acc"])
    print(f"Best setting: {best}")

    start = time.time()
    model = build(best["pca_components"], best["k"], best["pixel_scaler"]).fit(X_train, y_train)
    joblib.dump(model, MODELS_DIR / "pca_knn.joblib")

    explained = model.named_steps["pca"].explained_variance_ratio_.sum()
    info = dict(best, explained_variance=float(explained),
                train_seconds=time.time() - start, search=results)
    (MODELS_DIR / "pca_knn.json").write_text(json.dumps(info, indent=2))
    print(f"PCA keeps {explained:.1%} of the variance. Saved to {MODELS_DIR / 'pca_knn.joblib'}")


if __name__ == "__main__":
    main()
