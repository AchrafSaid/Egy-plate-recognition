"""The full system.

CarReader:   car photo -> find plates -> read each plate
PlateReader: plate image -> character boxes -> characters -> plate text

Used by the evaluation, the real-time test and the GUI.
"""

import time

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import ARABIC, CHAR_SIZE, CLASSES, DIGITS, MODELS_DIR, PLATE_SIZE, get_device
from src.models.classifiers import load_classifier
from src.preprocessing.char_crop import crop_char, to_gray

DETECTOR_PATH = MODELS_DIR / "yolo_char_detector.pt"
PLATE_DETECTOR_PATH = MODELS_DIR / "yolo_plate_detector.pt"


class PlateReader:
    def __init__(self, classifier_name, min_box_conf=0.4):
        self.classifier_name = classifier_name
        self.classifier = load_classifier(classifier_name)
        self.detector = YOLO(str(DETECTOR_PATH))
        self.device = 0 if get_device().type == "cuda" else "cpu"
        self.min_box_conf = min_box_conf
        self.warm_up()

    def warm_up(self):
        """Run the models once on empty input. The first GPU call is slow because
        the GPU prepares its code, so we do it here and not on the first real frame."""
        self.detect(np.zeros((PLATE_SIZE, PLATE_SIZE, 3), np.uint8))
        for n in range(1, 9):  # a plate has 1 to 8 characters
            self.classifier.predict(np.zeros((n, CHAR_SIZE, CHAR_SIZE), np.uint8))

    def detect(self, plate):
        """Return character boxes (x1, y1, x2, y2) on a PLATE_SIZE x PLATE_SIZE image."""
        result = self.detector.predict(plate, imgsz=224, conf=self.min_box_conf,
                                       device=self.device, verbose=False)[0]
        return result.boxes.xyxy.cpu().numpy()

    def classify(self, plate, boxes):
        """Return (class names, confidences) for the given boxes."""
        if len(boxes) == 0:
            return [], np.array([])
        gray = to_gray(plate)
        crops = np.stack([crop_char(gray, *box) for box in boxes])
        ids, conf = self.classifier.predict(crops)
        return [CLASSES[i] for i in ids], conf

    def read(self, image):
        """Read one plate image (BGR, any size). Returns a dict with the results."""
        h, w = image.shape[:2]
        # The models were trained on plates stretched to 220 x 220, so do the same
        plate = cv2.resize(image, (PLATE_SIZE, PLATE_SIZE))

        t0 = time.perf_counter()
        boxes = self.detect(plate)
        t1 = time.perf_counter()
        labels, conf = self.classify(plate, boxes)
        t2 = time.perf_counter()

        chars = []
        for box, label, c in zip(boxes, labels, conf):
            # Scale the box back to the size of the original image (for drawing)
            x1, y1, x2, y2 = box
            chars.append({
                "box": (int(x1 * w / PLATE_SIZE), int(y1 * h / PLATE_SIZE),
                        int(x2 * w / PLATE_SIZE), int(y2 * h / PLATE_SIZE)),
                "x": (x1 + x2) / 2,
                "label": label,
                "conf": float(c),
            })

        latin, arabic = plate_text(chars)
        return {
            "chars": chars,
            "text": latin,
            "text_arabic": arabic,
            "detect_ms": (t1 - t0) * 1000,
            "classify_ms": (t2 - t1) * 1000,
        }


class CarReader:
    """Reads plates in photos of whole cars or in camera frames."""

    def __init__(self, classifier_name, min_plate_conf=0.4):
        self.plate_reader = PlateReader(classifier_name)
        self.plate_detector = YOLO(str(PLATE_DETECTOR_PATH))
        self.device = self.plate_reader.device
        self.min_plate_conf = min_plate_conf
        self.find_plates(np.zeros((480, 640, 3), np.uint8))  # warm up the GPU

    def find_plates(self, image, look_closer=True):
        """Return the plates found as a list of (x1, y1, x2, y2, confidence),
        the most certain plate first.

        look_closer: if no plate is found, search again with more detail. This is
        for single photos. Camera frames turn it off: a new frame comes many times
        a second anyway, and without a GPU (for example on a Mac) the second search
        takes about 0.3 seconds, which would make the camera stutter.
        """
        plates = self.detect_plates(image, size=640)
        # A small plate (a car far away) can get lost when a big photo is shrunk to
        # 640 pixels. If nothing was found, look again at 1280 pixels (more detail).
        if not plates and look_closer and max(image.shape[:2]) > 640:
            plates = self.detect_plates(image, size=1280)
        return plates

    def detect_plates(self, image, size):
        """Run the plate detector with the photo resized to size pixels (long side)."""
        result = self.plate_detector.predict(image, imgsz=size, conf=self.min_plate_conf,
                                             device=self.device, verbose=False)[0]
        plates = [(*map(int, box), float(conf)) for box, conf in
                  zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy())]
        return sorted(plates, key=lambda p: -p[4])

    def read(self, image, whole_image_if_no_plate=False, look_closer=True):
        """Find and read every plate in the image.

        whole_image_if_no_plate: if no plate is found, read the whole image as one plate
        (useful when the user opens a picture that is already a close-up of a plate).
        look_closer: see find_plates (turn it off for camera frames).
        """
        t0 = time.perf_counter()
        found = self.find_plates(image, look_closer)
        find_ms = (time.perf_counter() - t0) * 1000

        h, w = image.shape[:2]
        if not found and whole_image_if_no_plate:
            found = [(0, 0, w, h, 0.0)]

        plates = []
        for x1, y1, x2, y2, conf in found:
            # Keep a small margin around the plate, so the cut looks like the plate
            # close-ups the character models were trained on. The plate detector already
            # draws its boxes a little bigger than the plate (about 2% wider and 4% taller
            # on the validation photos), so this margin is kept small.
            mx, my = int((x2 - x1) * 0.04), int((y2 - y1) * 0.08)
            x1, y1 = max(x1 - mx, 0), max(y1 - my, 0)
            x2, y2 = min(x2 + mx, w), min(y2 + my, h)
            result = self.plate_reader.read(image[y1:y2, x1:x2])
            plates.append({"box": (x1, y1, x2, y2), "conf": conf, "result": result})

        return {"plates": plates, "find_ms": find_ms,
                "read_ms": sum(p["result"]["detect_ms"] + p["result"]["classify_ms"]
                               for p in plates)}


def reading_order(chars):
    """Return (letters, digits), each in reading order.

    Egyptian plates have the letters on the right and the digits on the left.
    Arabic letters are read from right to left, the number from left to right.
    """
    letters = sorted([c for c in chars if c["label"] not in DIGITS], key=lambda c: -c["x"])
    digits = sorted([c for c in chars if c["label"] in DIGITS], key=lambda c: c["x"])
    return [c["label"] for c in letters], [c["label"] for c in digits]


def plate_text(chars):
    """Return the plate as (latin text, arabic text)."""
    letters, digits = reading_order(chars)
    latin = " ".join(letters) + " | " + "".join(digits)
    arabic = " ".join(ARABIC[x] for x in letters) + "   " + "".join(ARABIC[x] for x in digits)
    return latin.strip(" |"), arabic.strip()


def draw_result(image, result, labels=True):
    """Draw boxes and labels on a copy of the image (labels in latin letters,
    because OpenCV cannot draw Arabic text). labels=False draws only the boxes."""
    out = image.copy()
    for c in result["chars"]:
        x1, y1, x2, y2 = c["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if labels:
            cv2.putText(out, c["label"], (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return out


def draw_car_result(image, car_result, scale=1.0):
    """Draw every found plate (yellow), its characters (green) and its text.

    scale: draw on a copy of the image resized by this factor (use less than 1
    for big photos, so lines and text stay readable on screen).
    """
    h, w = image.shape[:2]
    out = cv2.resize(image, (int(w * scale), int(h * scale))) if scale != 1.0 else image.copy()
    for plate in car_result["plates"]:
        px1, py1, px2, py2 = plate["box"]
        chars = [dict(c, box=(int((c["box"][0] + px1) * scale), int((c["box"][1] + py1) * scale),
                              int((c["box"][2] + px1) * scale), int((c["box"][3] + py1) * scale)))
                 for c in plate["result"]["chars"]]
        # Character labels only fit when the boxes are big enough
        big_enough = all(c["box"][2] - c["box"][0] >= 20 for c in chars)
        out = draw_result(out, {"chars": chars}, labels=big_enough)
        x1, y1, x2, y2 = (int(v * scale) for v in plate["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        text = plate["result"]["text"] or "?"
        cv2.putText(out, text, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)  # dark outline so the text shows on any color
        cv2.putText(out, text, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2, cv2.LINE_AA)
    return out
