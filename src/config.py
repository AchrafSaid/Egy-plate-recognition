"""Shared settings used by every script in the project."""

from pathlib import Path

# Folders
ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# Dataset 1 (Roboflow): plate close-ups with character boxes
DATA_DIR = ROOT / "data" / "egyptian-car-plates"

# Dataset 2 (EALPR): car photos with plate boxes, and plate crops with character boxes
EALPR_DIR = ROOT / "data" / "ealpr"
CAR_DATA_DIR = EALPR_DIR / "vehicles"
EALPR_PLATES_DIR = EALPR_DIR / "plates"

# Made by the preprocessing scripts
PLATE_YOLO_DIR = PROCESSED_DIR / "yolo_plates"  # car photos for the plate detector
PLATES_DIR = PROCESSED_DIR / "plates"           # plate close-ups of both datasets, split by car
CHARS_DIR = PROCESSED_DIR / "chars"             # character crops for the classifiers
YOLO_DIR = PROCESSED_DIR / "yolo"               # plate close-ups for the character detector

MODELS_DIR = RESULTS_DIR / "models"

SPLITS = ["train", "valid", "test"]

# Size of one character crop after preprocessing (pixels)
CHAR_SIZE = 64

# Size of the plate images in the dataset (the detector works on this size)
PLATE_SIZE = 220

# Class names exactly as they appear in the annotation files.
DIGITS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
LETTERS = [
    "alif", "baa", "taa", "thaa", "jeem", "7aa", "khaa", "daal", "zaal",
    "raa", "zay", "seen", "sheen", "saad", "daad", "Taa", "Thaa", "ain",
    "ghayn", "faa", "qaaf", "kaaf", "laam", "meem", "noon", "haa", "waw", "yaa",
]
CLASSES = DIGITS + LETTERS
NUM_CLASSES = len(CLASSES)
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# How each class is written on the plate (Hindi digits and Arabic letters)
ARABIC = {
    "0": "٠", "1": "١", "2": "٢", "3": "٣", "4": "٤",
    "5": "٥", "6": "٦", "7": "٧", "8": "٨", "9": "٩",
    "alif": "ا", "baa": "ب", "taa": "ت", "thaa": "ث", "jeem": "ج",
    "7aa": "ح", "khaa": "خ", "daal": "د", "zaal": "ذ", "raa": "ر",
    "zay": "ز", "seen": "س", "sheen": "ش", "saad": "ص", "daad": "ض",
    "Taa": "ط", "Thaa": "ظ", "ain": "ع", "ghayn": "غ", "faa": "ف",
    "qaaf": "ق", "kaaf": "ك", "laam": "ل", "meem": "م", "noon": "ن",
    "haa": "ه", "waw": "و", "yaa": "ي",
}

# The four character classifiers we compare (name used in files: name shown to people)
MODEL_NAMES = {
    "pca_knn": "PCA + KNN (prebuilt, scikit-learn)",
    "resnet18": "ResNet18 (prebuilt, ImageNet pretrained)",
    "pca_knn_scratch": "PCA + KNN (custom, from scratch)",
    "custom_cnn": "Custom CNN (custom, trained from zero)",
}

SEED = 42


def get_device():
    """Return the GPU if PyTorch can see one, otherwise the CPU.

    On AMD cards PyTorch (ROCm build) still uses the name "cuda".
    """
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
