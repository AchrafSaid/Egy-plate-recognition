"""Helpers shared by the training scripts."""

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src.config import CHARS_DIR, SEED


def load_split(split):
    """Return (X, y) for one split from the files made by make_char_dataset."""
    data = np.load(CHARS_DIR / f"{split}.npz")
    return data["X"], data["y"]


def to_features(X):
    """Features for the two PCA + KNN models.

    Flatten each 64 x 64 character image into one row of 4096 numbers, then
    standardize every row on its own (minus its mean, divided by its standard
    deviation). So a character on a light plate and the same character on a
    dark plate give almost the same row, and KNN finds them as neighbours.
    """
    rows = X.reshape(len(X), -1).astype(np.float32)
    return (rows - rows.mean(axis=1, keepdims=True)) / (rows.std(axis=1, keepdims=True) + 1e-8)


def set_seed(seed=SEED):
    """Make results repeatable."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class CharDataset(Dataset):
    """Gives (image tensor, label) pairs to the training loop.

    image_size: size the model expects (the crops are resized to it)
    channels:   1 for gray models, 3 for models pretrained on color photos
    mean, std:  values used to normalize the pixels
    augment:    add small random changes (only for training)
    """

    def __init__(self, X, y, image_size, channels, mean, std, augment=False):
        self.X = X
        self.y = y
        self.channels = channels
        steps = [T.Resize((image_size, image_size), antialias=True)]
        if augment:
            # Small rotations, slants, shifts, zoom, blur and lighting changes, like
            # characters cut from real car photos (often small, blurry and seen from
            # the side). No flips, because a flipped character can become a different one.
            steps += [
                T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=8),
                T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3),
                T.ColorJitter(brightness=0.3, contrast=0.3),
            ]
        steps += [T.Normalize([mean] * channels, [std] * channels)]
        self.transform = T.Compose(steps)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        image = torch.from_numpy(self.X[i]).float().div(255).unsqueeze(0)  # 1 x H x W
        if self.channels == 3:
            image = image.repeat(3, 1, 1)  # gray to 3 equal channels
        return self.transform(image), int(self.y[i])


def make_loaders(image_size, channels, mean, std, batch_size=128):
    """Return the train and valid DataLoaders."""
    X_train, y_train = load_split("train")
    X_valid, y_valid = load_split("valid")
    train_set = CharDataset(X_train, y_train, image_size, channels, mean, std, augment=True)
    valid_set = CharDataset(X_valid, y_valid, image_size, channels, mean, std)
    # num_workers=0 keeps loading in the main process (safe on Windows,
    # and fast enough because all crops are already in memory)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, valid_loader


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Train for one epoch if an optimizer is given, otherwise only evaluate.

    Returns (average loss, accuracy).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


def train_model(model, train_loader, valid_loader, device, epochs, lr, save_path, info):
    """Train the model and keep the weights with the best validation accuracy.

    info is a dict saved next to the weights (how to rebuild and feed the model).
    """
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # Lower the learning rate slowly during training
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "valid_loss": [], "train_acc": [], "valid_acc": []}
    best_acc = 0.0
    start = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        valid_loss, valid_acc = run_epoch(model, valid_loader, loss_fn, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)
        history["train_acc"].append(train_acc)
        history["valid_acc"].append(valid_acc)

        note = ""
        if valid_acc > best_acc:
            best_acc = valid_acc
            torch.save(model.state_dict(), save_path)
            note = "  (best, saved)"
        print(f"epoch {epoch:2d}/{epochs}  train loss {train_loss:.3f} acc {train_acc:.3f}  "
              f"valid loss {valid_loss:.3f} acc {valid_acc:.3f}{note}")

    info = dict(info, best_valid_acc=best_acc, train_minutes=(time.time() - start) / 60)
    save_path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    plot_history(history, save_path.with_name(save_path.stem + "_curves.png"))
    print(f"Best valid accuracy {best_acc:.4f}. Weights saved to {save_path}")


def plot_history(history, path):
    """Save loss and accuracy curves for train and valid."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["valid_loss"], label="valid")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["valid_acc"], label="valid")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
