"""Train the custom CNN from random weights (no pretraining).

Run from the project folder:
    python -m src.models.custom.train_custom_cnn

Output: results/models/custom_cnn.pt (+ .json settings and _curves.png)
"""

from src.config import CHAR_SIZE, MODELS_DIR, get_device
from src.models.custom.cnn import CustomCNN
from src.models.train_utils import make_loaders, set_seed, train_model

# Gray input, pixels scaled from 0..1 to -1..1
SETTINGS = {
    "image_size": CHAR_SIZE,
    "channels": 1,
    "mean": 0.5,
    "std": 0.5,
}


def main():
    set_seed()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Training on {device}")

    train_loader, valid_loader = make_loaders(**SETTINGS)
    model = CustomCNN()
    params = sum(p.numel() for p in model.parameters())
    print(f"Custom CNN has {params:,} parameters")

    # A model trained from zero needs more epochs and a larger learning rate
    train_model(model, train_loader, valid_loader, device,
                epochs=40, lr=2e-3, save_path=MODELS_DIR / "custom_cnn.pt", info=SETTINGS)


if __name__ == "__main__":
    main()
