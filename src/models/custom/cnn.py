"""Custom model: a small CNN designed by the team and trained from zero.

Input:  one gray character image, 1 x 64 x 64
Output: one score for each of the 38 classes
"""

from torch import nn

from src.config import NUM_CLASSES


def conv_block(in_ch, out_ch):
    """Two 3x3 convolutions, then halve the image size."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),     # 64x64 -> 32x32, learns edges and strokes
            conv_block(32, 64),    # 32x32 -> 16x16, learns parts of characters
            conv_block(64, 128),   # 16x16 -> 8x8,   learns whole shapes
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # 128 x 8 x 8 -> 128 x 1 x 1
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),           # helps against overfitting
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
