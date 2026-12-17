"""Custom model 2: PCA + KNN written from scratch with NumPy only.

It does the same job as the scikit-learn version (prebuilt model 1),
but every step is our own code, so it shows how the method works.

Run from the project folder:
    python -m src.models.custom.pca_knn_scratch

Output: results/models/pca_knn_scratch.npz
"""

import json
import time

import numpy as np

from src.config import MODELS_DIR, NUM_CLASSES
from src.models.train_utils import load_split, to_features

PCA_OPTIONS = [20, 30, 45, 60, 90, 120]
K_OPTIONS = [1, 3, 5, 7]


class ScratchPCAKNN:
    def fit(self, X, y):
        """X: one row of features per image (from to_features). y: class ids."""
        # 1. Center: subtract the mean row (computed on train only), PCA needs this
        self.mean = X.mean(axis=0)
        self.Z = X - self.mean

        # 2. PCA: the right singular vectors of Z are the main directions of the data.
        # We compute them once and keep all of them, then choose how many to use.
        _, S, self.all_components = np.linalg.svd(self.Z, full_matrices=False)
        self.variance = S ** 2
        self.train_labels = y
        return self

    def set_params(self, n_components, k):
        """Choose how many PCA directions and how many neighbours to use."""
        self.components = self.all_components[:n_components]  # n_components x pixels
        self.explained = float(self.variance[:n_components].sum() / self.variance.sum())
        # 3. KNN has no training step: it just remembers the projected train data
        self.train_points = self.Z @ self.components.T
        self.k = k
        return self

    def project(self, X):
        return (X - self.mean) @ self.components.T

    def predict_proba(self, X, batch=512):
        """Return a (rows x classes) table of vote shares."""
        points = self.project(X)
        train_sq = (self.train_points ** 2).sum(axis=1)
        probs = np.zeros((len(X), NUM_CLASSES))
        for start in range(0, len(X), batch):
            p = points[start:start + batch]
            # Squared distance to every train point: |a|^2 + |b|^2 - 2ab
            d = (p ** 2).sum(axis=1)[:, None] + train_sq[None, :] - 2 * p @ self.train_points.T
            d = np.sqrt(np.maximum(d, 0))
            nearest = np.argsort(d, axis=1)[:, :self.k]
            for row, idx in enumerate(nearest):
                # Closer neighbours get a bigger vote (weight = 1 / distance)
                weights = 1.0 / (d[row, idx] + 1e-8)
                np.add.at(probs[start + row], self.train_labels[idx], weights)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path):
        np.savez_compressed(path, mean=self.mean, components=self.components,
                            train_points=self.train_points, train_labels=self.train_labels,
                            k=self.k)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls()
        model.mean = data["mean"]
        model.components = data["components"]
        model.train_points, model.train_labels = data["train_points"], data["train_labels"]
        model.k = int(data["k"])
        return model


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split("train")
    X_valid, y_valid = load_split("valid")
    X_train, X_valid = to_features(X_train), to_features(X_valid)

    start = time.time()
    model = ScratchPCAKNN().fit(X_train, y_train)
    fit_seconds = time.time() - start

    results = []
    for n in PCA_OPTIONS:
        for k in K_OPTIONS:
            model.set_params(n, k)
            acc = float((model.predict(X_valid) == y_valid).mean())
            results.append({"pca_components": n, "k": k, "valid_acc": acc})
            print(f"PCA {n:3d}  k {k}  valid accuracy {acc:.4f}")

    best = max(results, key=lambda r: r["valid_acc"])
    print(f"Best setting: {best}")

    model.set_params(best["pca_components"], best["k"])
    model.save(MODELS_DIR / "pca_knn_scratch.npz")
    info = dict(best, explained_variance=model.explained,
                train_seconds=fit_seconds, search=results)
    (MODELS_DIR / "pca_knn_scratch.json").write_text(json.dumps(info, indent=2))
    print(f"PCA keeps {model.explained:.1%} of the variance. "
          f"Saved to {MODELS_DIR / 'pca_knn_scratch.npz'}")


if __name__ == "__main__":
    main()
