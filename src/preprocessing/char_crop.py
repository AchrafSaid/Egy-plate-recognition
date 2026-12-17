"""Turn one character box into a small normalized image.

The same function is used for training data and for live predictions,
so every model always sees characters prepared the same way.
"""

import cv2
import numpy as np

from src.config import CHAR_SIZE

MARGIN = 2  # extra pixels kept around each box


def to_gray(image):
    """Convert a BGR (OpenCV) or RGB image to one gray channel."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def crop_char(gray, x1, y1, x2, y2):
    """Cut one character out of a gray plate image and return a CHAR_SIZE square."""
    h, w = gray.shape
    x1 = max(int(x1) - MARGIN, 0)
    y1 = max(int(y1) - MARGIN, 0)
    x2 = min(int(x2) + MARGIN, w)
    y2 = min(int(y2) + MARGIN, h)
    crop = gray[y1:y2, x1:x2]

    # Characters are tall and thin. Pad the short side so the crop becomes
    # square, then resizing does not stretch the character shape.
    ch, cw = crop.shape
    side = max(ch, cw)
    top = (side - ch) // 2
    left = (side - cw) // 2
    crop = cv2.copyMakeBorder(crop, top, side - ch - top, left, side - cw - left,
                              cv2.BORDER_REPLICATE)

    crop = cv2.resize(crop, (CHAR_SIZE, CHAR_SIZE), interpolation=cv2.INTER_AREA)

    # Stretch the contrast to the full 0 to 255 range (helps dark or faded plates)
    crop = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)
    return crop.astype(np.uint8)
