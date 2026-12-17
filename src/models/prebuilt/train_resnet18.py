"""Prebuilt model 2: ResNet18 pretrained on ImageNet, fine-tuned on our characters.

The network and its starting weights come ready made from torchvision.
We only replace the last layer so it outputs our 38 classes.

Run from the project folder:
    python -m src.models.prebuilt.train_resnet18

Output: results/models/resnet18.pt (+ .json settings and _curves.png)
"""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.config import MODELS_DIR, NUM_CLASSES, get_device
from src.models.train_utils import make_loaders, set_seed, train_model

# ResNet18 was trained on color photos normalized with these values.
# Our crops are gray, so we copy them into 3 channels and use the average.
SETTINGS = {
    "image_size": 96,
    "channels": 3,
    "mean": 0.449,
    "std": 0.226,
}


def build_resnet18(pretrained=True):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)  # new last layer
    return model


def main():
    set_seed()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Training on {device}")

    train_loader, valid_loader = make_loaders(**SETTINGS)
    model = build_resnet18(pretrained=True)
    # Fine-tuning: all layers keep learning, with a small learning rate
    # so the pretrained features are adjusted, not destroyed.
    train_model(model, train_loader, valid_loader, device,
                epochs=15, lr=3e-4, save_path=MODELS_DIR / "resnet18.pt", info=SETTINGS)


if __name__ == "__main__":
    main()
