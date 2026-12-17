"""Desktop app to read Egyptian license plates from an image or the webcam.

Run from the project folder:
    python -m src.gui.app
    python -m src.gui.app --camera 1    (use another webcam, for example when a
                                         Mac picks the iPhone camera first)

How to use:
  1. Choose a classifier from the list. Its test results are shown under it.
  2. Click "Open image" and pick a photo of a car (or a close-up of a plate).
     The plate is found automatically. If it is missed, drag a box around
     the plate with the mouse to read that area. "Previous" and "Next" (or the
     left and right arrow keys) open the other images of the same folder.
  3. Or click "Start camera": plates are found in every frame.
  4. "Compare models" reads the same picture with all four classifiers.
     With the camera on, it first freezes the current frame.
  5. "Save result" saves the picture with its boxes and reading.

The reading is drawn like a real Egyptian plate. Characters the classifier is
not sure about (confidence below 0.6) are shown in orange.
"""

import argparse
import csv
import time
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.config import ARABIC, DIGITS, MODEL_NAMES, RESULTS_DIR
from src.pipeline import CarReader, draw_car_result

VIEW_W, VIEW_H = 720, 540    # size of the picture area
PLATE_W, PLATE_H = 360, 130  # size of the drawn plate
CUT_W, CUT_H = 360, 110      # size of the plate cut out of the picture
LOW_CONF = 0.6               # below this confidence a character is shown in orange
IMAGE_TYPES = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def to_photo(bgr):
    """Turn an OpenCV picture (BGR) into a picture Tk can show."""
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))


def letters_and_digits(chars):
    """Letters from right to left, then digits from left to right (how a plate is read)."""
    letters = sorted((c for c in chars if c["label"] not in DIGITS), key=lambda c: -c["x"])
    digits = sorted((c for c in chars if c["label"] in DIGITS), key=lambda c: c["x"])
    return letters, digits


def load_test_results():
    """Return {classifier title: short text with its test results}, taken from the
    tables of src.evaluation.evaluate_models (empty if they are not there)."""
    folder = RESULTS_DIR / "evaluation"
    texts = {}
    try:
        with open(folder / "classifier_comparison.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                texts[row["model"]] = f"{float(row['accuracy']):.1%} of test characters"
        with open(folder / "car_reading_results.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["model"] in texts:
                    texts[row["model"]] += (f", {float(row['plates fully correct']):.1%} of"
                                            " test car photos fully correct")
    except (OSError, KeyError, ValueError):
        pass  # no evaluation results yet
    return texts


class PlateApp:
    def __init__(self, root, camera_number=0):
        self.root = root
        self.camera_number = camera_number
        self.root.title("Egyptian License Plate Reader")
        self.readers = {}       # loaded models, kept so each loads only once
        self.camera = None
        self.photo = None       # Tk needs a reference to the shown pictures
        self.cut_photo = None
        self.image = None       # the opened picture (full size)
        self.shown = None       # (picture, result) on screen now, for saving
        self.region = None      # area chosen by mouse (x1, y1, x2, y2), None = find plates
        self.view_scale = 1.0   # picture size on screen / real picture size
        self.offset = (0, 0)    # where the picture starts inside the view area
        self.drag_start = None
        self.folder_images = []  # images in the folder of the opened image
        self.image_index = 0
        self.frame_time = None  # when the last camera frame was shown (for the FPS)
        self.fps = 0.0
        self.compare_window = None
        self.test_results = load_test_results()

        # Fonts made from the normal font of the system (works on Windows and Mac)
        self.title_font = tkfont.nametofont("TkDefaultFont").copy()
        self.title_font.configure(size=12, weight="bold")
        self.text_font = tkfont.nametofont("TkDefaultFont").copy()
        self.text_font.configure(size=12)

        # Top bar: model choice and buttons
        top = ttk.Frame(root, padding=(8, 8, 8, 0))
        top.pack(fill="x")
        ttk.Label(top, text="Classifier:").pack(side="left")
        self.model_titles = {title: name for name, title in MODEL_NAMES.items()}
        self.model_box = ttk.Combobox(top, values=list(self.model_titles), width=40,
                                      state="readonly")
        self.model_box.current(list(MODEL_NAMES).index("custom_cnn"))
        self.model_box.pack(side="left", padx=6)
        self.model_box.bind("<<ComboboxSelected>>", self.model_changed)
        ttk.Button(top, text="Open image", command=self.open_image).pack(side="left", padx=2)
        ttk.Button(top, text="Previous", command=lambda: self.step_image(-1)).pack(side="left",
                                                                                   padx=2)
        ttk.Button(top, text="Next", command=lambda: self.step_image(1)).pack(side="left", padx=2)
        self.camera_button = ttk.Button(top, text="Start camera", command=self.toggle_camera)
        self.camera_button.pack(side="left", padx=(12, 2))
        ttk.Button(top, text="Compare models", command=self.compare_models).pack(side="left",
                                                                                padx=2)
        ttk.Button(top, text="Save result", command=self.save_result).pack(side="left", padx=2)

        # Under the top bar: the test results of the chosen classifier
        self.model_info = ttk.Label(root, text="", foreground="gray", padding=(8, 4, 8, 0))
        self.model_info.pack(fill="x")

        # Left: the picture
        body = ttk.Frame(root, padding=8)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, width=VIEW_W, height=VIEW_H, bg="#202020",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", anchor="n")
        # Mouse drag on the picture selects the plate
        self.canvas.bind("<ButtonPress-1>", self.drag_begin)
        self.canvas.bind("<B1-Motion>", self.drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.drag_end)

        # Right: the results
        side = ttk.Frame(body, padding=(12, 0, 0, 0))
        side.pack(side="left", fill="both", expand=True)
        ttk.Label(side, text="Plate", font=self.title_font).pack(anchor="w")
        # The reading, drawn like a real Egyptian plate
        self.plate_canvas = tk.Canvas(side, width=PLATE_W, height=PLATE_H, highlightthickness=0)
        self.plate_canvas.pack(anchor="w", pady=(4, 6))
        self.text_label = ttk.Label(side, text="", font=self.text_font)
        self.text_label.pack(anchor="w")
        self.time_label = ttk.Label(side, text="")
        self.time_label.pack(anchor="w", pady=(2, 0))
        self.other_label = ttk.Label(side, text="")
        self.other_label.pack(anchor="w")

        ttk.Label(side, text="What the classifier saw", font=self.title_font).pack(
            anchor="w", pady=(10, 0))
        # The plate cut out of the picture, bigger, with a box around every character
        self.cut_canvas = tk.Canvas(side, width=CUT_W, height=CUT_H, bg="#202020",
                                    highlightthickness=0)
        self.cut_canvas.pack(anchor="w", pady=4)

        ttk.Label(side, text="Characters (reading order)", font=self.title_font).pack(
            anchor="w", pady=(10, 0))
        self.table = ttk.Treeview(side, columns=("char", "name", "conf"), show="headings",
                                  height=7)
        for col, title, width in [("char", "Char", 80), ("name", "Class", 140),
                                  ("conf", "Confidence", 140)]:
            self.table.heading(col, text=title)
            self.table.column(col, width=width, anchor="center")
        self.table.tag_configure("low", background="#ffe3cc")
        self.table.pack(anchor="w", pady=4)

        self.status = ttk.Label(root, text="Open an image or start the camera.", padding=6)
        self.status.pack(fill="x")

        root.bind("<Left>", lambda event: self.step_image(-1))
        root.bind("<Right>", lambda event: self.step_image(1))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.draw_plate([])
        self.show_model_info()

    # ----- Models -----

    def get_reader(self, name=None):
        """Return the plate reader of a classifier (load it the first time).
        name: a key of MODEL_NAMES, or None for the classifier chosen in the list."""
        name = name or self.model_titles[self.model_box.get()]
        if name not in self.readers:
            self.status.config(text=f"Loading {MODEL_NAMES[name]} ...")
            self.root.update()
            self.readers[name] = CarReader(name)
            self.status.config(text=f"Model ready: {MODEL_NAMES[name]}")
        return self.readers[name]

    def model_changed(self, event=None):
        self.show_model_info()
        self.read_image()  # read the same picture again with the new classifier

    def show_model_info(self):
        info = self.test_results.get(self.model_box.get())
        self.model_info.config(text=f"Test results of this classifier: {info}" if info else "")

    # ----- Pictures -----

    def open_image(self):
        self.stop_camera()
        path = filedialog.askopenfilename(
            filetypes=[("Images", " ".join("*" + t for t in IMAGE_TYPES)), ("All files", "*")])
        if not path:
            return
        path = Path(path)
        # Remember the other images of this folder for "Previous" and "Next"
        self.folder_images = sorted(p for p in path.parent.iterdir()
                                    if p.suffix.lower() in IMAGE_TYPES)
        self.load_image(path)

    def step_image(self, step):
        """Open the next (step 1) or previous (step -1) image of the same folder."""
        if self.folder_images:
            self.image_index = (self.image_index + step) % len(self.folder_images)
            self.load_image(self.folder_images[self.image_index])

    def load_image(self, path):
        self.stop_camera()
        try:
            # np.fromfile + imdecode also works with Arabic letters in the path
            # (cv2.imread does not on Windows)
            image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        except OSError:
            image = None
        if image is None:
            messagebox.showerror("Error", f"Could not open {path.name}.")
            return
        self.image = image
        if path in self.folder_images:
            self.image_index = self.folder_images.index(path)
        self.root.title(f"Egyptian License Plate Reader - {path.name}")
        self.region = None  # find the plates automatically
        self.read_image()

    def read_picture(self, reader):
        """Read the opened picture (or the area chosen by mouse) with one reader."""
        if self.region is None:
            # Find the plates. If none is found, the picture may already be a
            # close-up of a plate, so the whole picture is read.
            return reader.read(self.image, whole_image_if_no_plate=True)
        x1, y1, x2, y2 = self.region
        plate = reader.plate_reader.read(self.image[y1:y2, x1:x2])
        return {"plates": [{"box": self.region, "conf": 1.0, "result": plate}],
                "find_ms": 0.0, "read_ms": plate["detect_ms"] + plate["classify_ms"]}

    def read_image(self):
        """Read the opened picture with the chosen classifier and show the result."""
        if self.image is None or self.camera is not None:
            return
        result = self.read_picture(self.get_reader())
        found = sum(p["conf"] > 0 for p in result["plates"])
        if self.region is not None:
            self.status.config(text="Selected area read. Drag again to choose another area.")
        elif found:
            self.status.config(text=f"Plates found: {found}. If one is wrong or missing, "
                                    "drag a box around the plate.")
        else:
            self.status.config(text="No plate found, so the picture was read as a plate "
                                    "close-up. If it shows a car, drag a box around the plate.")
        self.show_all(self.image, result)

    def compare_models(self):
        """Read the same picture with all four classifiers and show the readings."""
        if self.camera is not None:
            # Freeze the current camera frame and compare on it
            frame = self.shown[0] if self.shown else None
            self.stop_camera()
            self.image, self.region = frame, None
        if self.image is None:
            messagebox.showinfo("Compare models", "Open an image or start the camera first.")
            return
        rows = []
        for name, title in MODEL_NAMES.items():
            result = self.read_picture(self.get_reader(name))
            if name == self.model_titles[self.model_box.get()]:
                self.show_all(self.image, result)  # the chosen classifier stays on screen
            plates = result["plates"]
            chars = plates[0]["result"]["chars"] if plates else []
            text = (plates[0]["result"]["text"] if plates else "") or "(nothing read)"
            conf = sum(c["conf"] for c in chars) / len(chars) if chars else 0.0
            rows.append((title, text, f"{conf:.2f}", f"{result['read_ms']:.1f}"))
        self.status.config(text="All four classifiers read this picture (see the new window).")
        self.show_comparison(rows)

    def show_comparison(self, rows):
        """Show the readings of all classifiers in a small window."""
        if self.compare_window is not None and self.compare_window.winfo_exists():
            self.compare_window.destroy()
        window = self.compare_window = tk.Toplevel(self.root)
        window.title("Compare models")
        window.transient(self.root)  # stays on top of the main window
        ttk.Label(window, text="The same plate read by every classifier", font=self.title_font,
                  padding=(10, 10, 10, 4)).pack(anchor="w")
        table = ttk.Treeview(window, columns=("model", "reading", "conf", "ms"),
                             show="headings", height=len(rows))
        for col, title, width in [("model", "Classifier", 290), ("reading", "Reading", 220),
                                  ("conf", "Mean confidence", 120), ("ms", "Read time (ms)", 110)]:
            table.heading(col, text=title)
            table.column(col, width=width, anchor="w" if col in ("model", "reading") else "center")
        # A reading that differs from what most classifiers read is shown in orange
        most_common = Counter(row[1] for row in rows).most_common(1)[0][0]
        table.tag_configure("differs", background="#ffe3cc")
        for row in rows:
            table.insert("", "end", values=row, tags=("differs",) if row[1] != most_common else ())
        table.pack(padx=10)
        same = all(row[1] == most_common for row in rows)
        note = ("All classifiers read the same." if same else
                "Orange rows read something different from most classifiers.")
        ttk.Label(window, text=note, foreground="gray", padding=(10, 6, 10, 10)).pack(anchor="w")

    def save_result(self):
        """Save the shown picture with its boxes and reading as an image file."""
        if self.shown is None:
            messagebox.showinfo("Save result", "There is nothing to save yet.")
            return
        image, result = self.shown
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile="plate_result.png",
                                            filetypes=[("PNG image", "*.png"),
                                                       ("JPEG image", "*.jpg")])
        if not path:
            return
        # At most 1280 pixels wide or high, so the lines and text stay readable
        scale = min(1.0, 1280 / max(image.shape[:2]))
        # imencode + tofile also works with Arabic letters in the path
        picture = draw_car_result(image, result, scale)
        ok, data = cv2.imencode(Path(path).suffix.lower() or ".png", picture)
        if ok:
            data.tofile(path)
            self.status.config(text=f"Saved {path}")
        else:
            messagebox.showerror("Save result", "Could not save the picture.")

    # ----- Mouse: drag a box around a plate -----

    def drag_begin(self, event):
        if self.image is not None and self.camera is None:
            self.drag_start = (event.x, event.y)

    def drag_move(self, event):
        if self.drag_start:
            self.canvas.delete("selection")
            self.canvas.create_rectangle(*self.drag_start, event.x, event.y,
                                         outline="yellow", width=2, tags="selection")

    def drag_end(self, event):
        if not self.drag_start:
            return
        (sx, sy), self.drag_start = self.drag_start, None
        self.canvas.delete("selection")
        if abs(event.x - sx) < 10 or abs(event.y - sy) < 10:
            return  # too small, probably a click and not a drag

        # Turn screen positions into positions on the full size picture
        h, w = self.image.shape[:2]
        ox, oy = self.offset
        def to_image(x, y):
            return (min(max(int((x - ox) / self.view_scale), 0), w),
                    min(max(int((y - oy) / self.view_scale), 0), h))
        x1, y1 = to_image(min(sx, event.x), min(sy, event.y))
        x2, y2 = to_image(max(sx, event.x), max(sy, event.y))
        if x2 - x1 < 10 or y2 - y1 < 10:
            return
        self.region = (x1, y1, x2, y2)
        self.read_image()

    # ----- Camera -----

    def toggle_camera(self):
        if self.camera is not None:
            self.stop_camera()
            return
        self.camera = cv2.VideoCapture(self.camera_number)
        if not self.camera.isOpened():
            self.camera = None
            messagebox.showerror(
                "Camera", f"Could not open camera {self.camera_number}.\n\n"
                "On a Mac, allow the camera for Terminal in System Settings, Privacy and "
                "Security, Camera. To use another camera, start the app with --camera 1.")
            return
        self.get_reader()  # load the model before the first frame
        self.frame_time, self.fps = None, 0.0
        self.camera_button.config(text="Stop camera")
        self.root.title("Egyptian License Plate Reader - camera")
        self.time_label.config(text="Camera: starting ...")
        self.status.config(text="Camera on: plates are found in every frame. "
                                "Compare models freezes the frame and compares.")
        self.camera_step()

    def stop_camera(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
            self.camera_button.config(text="Start camera")
            self.status.config(text="Camera stopped")

    def camera_step(self):
        """Read one frame, show it, then plan the next frame."""
        if self.camera is None:
            return
        ok, frame = self.camera.read()
        if ok:
            # No second, closer search for camera frames (keeps the camera smooth)
            result = self.get_reader().read(frame, look_closer=False)
            self.show_all(frame, result)
            now = time.perf_counter()
            if self.frame_time is not None:
                # Smooth the FPS value so the number on screen does not jump around
                fps = 1 / (now - self.frame_time)
                self.fps = fps if self.fps == 0 else 0.9 * self.fps + 0.1 * fps
                self.time_label.config(text=f"Camera: {self.fps:.1f} FPS (find plates "
                                            f"{result['find_ms']:.0f} ms, read "
                                            f"{result['read_ms']:.0f} ms)")
            self.frame_time = now
        # Plan the next frame right away (Tk still handles clicks and keys in between)
        self.root.after(1, self.camera_step)

    # ----- Showing the results -----

    def show_all(self, image, result):
        """Show the picture with its boxes, and the clearest plate in detail."""
        self.shown = (image, result)
        # Shrink the picture to screen size first, then draw the boxes on it,
        # so the lines and labels stay readable on big photos.
        h, w = image.shape[:2]
        self.view_scale = min(VIEW_W / w, VIEW_H / h)
        self.show_image(draw_car_result(image, result, self.view_scale))
        self.show_result(image, result)

    def show_image(self, bgr):
        """Fit the picture inside the view area, centered, and show it."""
        h, w = bgr.shape[:2]
        scale = min(VIEW_W / w, VIEW_H / h)
        new_w, new_h = int(w * scale), int(h * scale)
        self.offset = ((VIEW_W - new_w) // 2, (VIEW_H - new_h) // 2)
        self.photo = to_photo(cv2.resize(bgr, (new_w, new_h)))
        self.canvas.delete("all")
        self.canvas.create_image(*self.offset, image=self.photo, anchor="nw")

    def show_result(self, image, result):
        """Show the clearest plate in detail, and the text of any other plates."""
        plates = result["plates"]
        best = plates[0] if plates else None
        chars = best["result"]["chars"] if best else []
        self.draw_plate(chars)
        self.show_plate_cut(image, best)

        if best is None:
            self.text_label.config(text="Reading: (no plate found)")
        else:
            text = best["result"]["text"] or "(no characters found)"
            self.text_label.config(text=f"Reading: {text}")
        others = [p["result"]["text"] or "?" for p in plates[1:]]
        self.other_label.config(text="Other plates: " + " / ".join(others) if others else "")
        if self.camera is None:  # with the camera, camera_step shows the FPS instead
            total = result["find_ms"] + result["read_ms"]
            self.time_label.config(text=f"Time: {total:.1f} ms (find plates "
                                        f"{result['find_ms']:.1f}, read {result['read_ms']:.1f})")

        self.table.delete(*self.table.get_children())
        letters, digits = letters_and_digits(chars)
        for c in letters + digits:
            self.table.insert("", "end", values=(ARABIC[c["label"]], c["label"],
                                                 f"{c['conf']:.2f}"),
                              tags=("low",) if c["conf"] < LOW_CONF else ())

    def draw_plate(self, chars):
        """Draw the reading like a real Egyptian plate: a blue band with EGYPT and
        مصر on top, the digits on the left half and the letters on the right half."""
        c = self.plate_canvas
        c.delete("all")
        w, h, band = PLATE_W, PLATE_H, 34
        c.create_rectangle(2, 2, w - 2, h - 2, fill="white", outline="#333333", width=3)
        c.create_rectangle(4, 4, w - 3, band, fill="#7cb8e8", outline="")
        c.create_line(4, band, w - 3, band, fill="#333333", width=2)
        c.create_text(14, band // 2 + 2, text="EGYPT", anchor="w", font=("Arial", 14, "bold"))
        c.create_text(w - 14, band // 2 + 2, text="مصر", anchor="e", font=("Arial", 16, "bold"))
        c.create_line(w // 2, band, w // 2, h - 4, fill="#333333", width=3)
        letters, digits = letters_and_digits(chars)
        letters.reverse()  # drawn from left to right, so the first letter ends up on the right
        for group, left in [(digits, 0), (letters, w // 2)]:
            for i, ch in enumerate(group):
                x = left + (i + 0.5) * (w // 2) / len(group)
                color = "black" if ch["conf"] >= LOW_CONF else "#e8590c"
                c.create_text(x, (band + h) // 2 + 2, text=ARABIC[ch["label"]], fill=color,
                              font=("Arial", 36, "bold"))

    def show_plate_cut(self, image, plate):
        """Show the plate cut out of the picture, bigger, with a box around every
        character (green, or orange when the classifier is not sure)."""
        self.cut_canvas.delete("all")
        if plate is None:
            return
        x1, y1, x2, y2 = plate["box"]
        cut = image[y1:y2, x1:x2]
        if cut.size == 0:
            return
        scale = min(CUT_W / cut.shape[1], CUT_H / cut.shape[0])
        new_size = (max(1, int(cut.shape[1] * scale)), max(1, int(cut.shape[0] * scale)))
        cut = cv2.resize(cut, new_size)
        for ch in plate["result"]["chars"]:
            bx1, by1, bx2, by2 = (int(v * scale) for v in ch["box"])
            color = (0, 200, 0) if ch["conf"] >= LOW_CONF else (0, 140, 255)  # BGR
            cv2.rectangle(cut, (bx1, by1), (bx2, by2), color, 2)
        self.cut_photo = to_photo(cut)
        self.cut_canvas.create_image(CUT_W // 2, CUT_H // 2, image=self.cut_photo)

    def close(self):
        self.stop_camera()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Egyptian license plate reader")
    parser.add_argument("--camera", type=int, default=0, help="webcam number (default 0)")
    args = parser.parse_args()
    root = tk.Tk()
    PlateApp(root, camera_number=args.camera)
    root.mainloop()


if __name__ == "__main__":
    main()
