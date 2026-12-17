"""Load any of the four trained character classifiers behind one simple interface.

Every classifier has:
    predict(crops) -> (class_ids, confidences)
where crops is an array of character images (N x 64 x 64, values 0 to 255).
"""

import json

import joblib
import torch
from threadpoolctl import ThreadpoolController

from src.config import MODELS_DIR, get_device
from src.models.custom.cnn import CustomCNN
from src.models.custom.pca_knn_scratch import ScratchPCAKNN
from src.models.train_utils import to_features


class SklearnClassifier:
    """PCA + KNN from scikit-learn."""

    def __init__(self, path):
        self.model = joblib.load(path)
        self.threads = ThreadpoolController()

    def predict(self, crops):
        # A plate has only a few characters. For so little work, many CPU threads
        # cost more time than they save (and get in the way of the GPU models that
        # run between the calls), so KNN uses one thread here.
        with self.threads.limit(limits=1, user_api="openmp"):
            probs = self.model.predict_proba(to_features(crops))
        # predict_proba columns follow model.classes_, map them back to class ids
        ids = self.model.classes_[probs.argmax(axis=1)]
        return ids, probs.max(axis=1)


class ScratchClassifier:
    """Our own NumPy PCA + KNN."""

    def __init__(self, path):
        self.model = ScratchPCAKNN.load(path)

    def predict(self, crops):
        probs = self.model.predict_proba(to_features(crops))
        return probs.argmax(axis=1), probs.max(axis=1)


class TorchClassifier:
    """ResNet18 or the custom CNN."""

    def __init__(self, model, weights_path):
        self.device = get_device()
        settings = json.loads(weights_path.with_suffix(".json").read_text())
        self.size = settings["image_size"]
        self.channels = settings["channels"]
        self.mean = settings["mean"]
        self.std = settings["std"]
        model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, crops):
        # Same steps as CharDataset in train_utils (without the random changes)
        x = torch.from_numpy(crops).float().div(255).unsqueeze(1)  # N x 1 x H x W
        if x.shape[-1] != self.size:
            x = torch.nn.functional.interpolate(x, size=(self.size, self.size),
                                                mode="bilinear", antialias=True)
        if self.channels == 3:
            x = x.repeat(1, 3, 1, 1)
        x = ((x - self.mean) / self.std).to(self.device)
        probs = torch.softmax(self.model(x), dim=1).cpu().numpy()
        return probs.argmax(axis=1), probs.max(axis=1)


def load_classifier(name):
    """name is one of the keys of config.MODEL_NAMES."""
    if name == "pca_knn":
        return SklearnClassifier(MODELS_DIR / "pca_knn.joblib")
    if name == "pca_knn_scratch":
        return ScratchClassifier(MODELS_DIR / "pca_knn_scratch.npz")
    if name == "resnet18":
        from src.models.prebuilt.train_resnet18 import build_resnet18
        return TorchClassifier(build_resnet18(pretrained=False), MODELS_DIR / "resnet18.pt")
    if name == "custom_cnn":
        return TorchClassifier(CustomCNN(), MODELS_DIR / "custom_cnn.pt")
    raise ValueError(f"Unknown model name: {name}")

