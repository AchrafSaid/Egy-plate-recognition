"""Desktop app to read Egyptian license plates from an image or the webcam.

Run from the project folder:
    python -m src.gui.app
    python -m src.gui.app --camera 1    (use another webcam, for example when a
                                         Mac picks the iPhone camera first)

How to use:
  1. Choose a classifier from the list.
  2. Click "Open image" and pick a photo of a car (or a close-up of a plate).
     The plate is found automatically. If it is missed, drag a box around
     the plate with the mouse to read that area.
  3. Or click "Start camera": plates are found in every frame.
"""

import argparse
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from src.config import ARABIC, MODEL_NAMES
from src.pipeline import CarReader, draw_car_result

VIEW_W, VIEW_H = 640, 480  # size of the picture area


class PlateApp:
    def __init__(self, root, camera_number=0):
        self.root = root
        self.camera_number = camera_number
        self.root.title("Egyptian License Plate Reader")
        self.readers = {}     # loaded models, kept so each loads only once
        self.camera = None
        self.photo = None     # Tk needs a reference to the shown picture
        self.image = None     # the opened picture (full size)
        self.region = None    # area chosen by mouse (x1, y1, x2, y2), None = find plates
        self.view_scale = 1.0  # picture size on screen / real picture size
        self.offset = (0, 0)   # where the picture starts inside the view area
        self.drag_start = None

        # Top bar: model choice and buttons
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Classifier:").pack(side="left")
        self.model_titles = {title: name for name, title in MODEL_NAMES.items()}
        self.model_box = ttk.Combobox(top, values=list(self.model_titles), width=42,
                                      state="readonly")
        self.model_box.current(list(MODEL_NAMES).index("custom_cnn"))
        self.model_box.pack(side="left", padx=6)
        # Read the same picture again when another classifier is chosen
        self.model_box.bind("<<ComboboxSelected>>", lambda event: self.read_image())
        ttk.Button(top, text="Open image", command=self.open_image).pack(side="left", padx=4)
        self.camera_button = ttk.Button(top, text="Start camera", command=self.toggle_camera)
        self.camera_button.pack(side="left", padx=4)

        # Left: the picture
        body = ttk.Frame(root, padding=8)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, width=VIEW_W, height=VIEW_H, bg="#202020",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left")
        # Mouse drag on the picture selects the plate
        self.canvas.bind("<ButtonPress-1>", self.drag_begin)
        self.canvas.bind("<B1-Motion>", self.drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.drag_end)

        # Right: the results
        side = ttk.Frame(body, padding=(12, 0))
        side.pack(side="left", fill="both", expand=True)
        ttk.Label(side, text="Plate", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        # Each character gets its own small box, in the same order as on the plate
        self.plate_row = tk.Frame(side, bg="white", bd=2, relief="solid")
        self.plate_row.pack(anchor="w", pady=6)
        self.text_label = ttk.Label(side, text="", font=("Segoe UI", 12))
        self.text_label.pack(anchor="w", pady=4)
        self.time_label = ttk.Label(side, text="", font=("Segoe UI", 10))
        self.time_label.pack(anchor="w", pady=4)

        self.other_label = ttk.Label(side, text="", font=("Segoe UI", 10))
        self.other_label.pack(anchor="w", pady=4)

        ttk.Label(side, text="Characters", font=("Segoe UI", 12, "bold")).pack(anchor="w",
                                                                              pady=(12, 0))
        self.table = ttk.Treeview(side, columns=("char", "name", "conf"), show="headings",
                                  height=10)
        for col, title, width in [("char", "Char", 60), ("name", "Class", 90),
                                  ("conf", "Confidence", 90)]:
            self.table.heading(col, text=title)
            self.table.column(col, width=width, anchor="center")
        self.table.pack(anchor="w")

        self.status = ttk.Label(root, text="Ready", padding=6)
        self.status.pack(fill="x")
        root.protocol("WM_DELETE_WINDOW", self.close)

    def get_reader(self):
        """Return the plate reader for the chosen classifier (load it the first time)."""
        name = self.model_titles[self.model_box.get()]
        if name not in self.readers:
            self.status.config(text=f"Loading {self.model_box.get()} ...")
            self.root.update()
            self.readers[name] = CarReader(name)
            self.status.config(text=f"Model ready: {self.model_box.get()}")
        return self.readers[name]

    def open_image(self):
        self.stop_camera()
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("Error", "Could not open this image.")
            return
        self.image = image
        self.region = None  # find the plates automatically
        self.read_image()

    def read_image(self):
        """Read the opened picture (or the area chosen by mouse) and show the result."""
        if self.image is None or self.camera is not None:
            return
        reader = self.get_reader()
        if self.region is None:
            # Find the plates. If none is found, the picture may already be a
            # close-up of a plate, so read the whole picture.
            result = reader.read(self.image, whole_image_if_no_plate=True)
            found = sum(p["conf"] > 0 for p in result["plates"])
            if found:
                self.status.config(text=f"Plates found: {found}. If one is wrong or missing, "
                                        "drag a box around the plate.")
            else:
                self.status.config(text="No plate found, so the picture was read as a plate "
                                        "close-up. If it shows a car, drag a box around the plate.")
        else:
            x1, y1, x2, y2 = self.region
            plate = reader.plate_reader.read(self.image[y1:y2, x1:x2])
            result = {"plates": [{"box": self.region, "conf": 1.0, "result": plate}],
                      "find_ms": 0.0, "read_ms": plate["detect_ms"] + plate["classify_ms"]}
            self.status.config(text="Selected area read. Drag again to choose another area.")

        # Shrink the picture to screen size first, then draw the boxes on it,
        # so the lines and labels stay readable on big photos.
        h, w = self.image.shape[:2]
        self.view_scale = min(VIEW_W / w, VIEW_H / h)
        self.show_image(draw_car_result(self.image, result, self.view_scale))
        self.show_result(result)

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

    def toggle_camera(self):
        if self.camera is None:
            self.camera = cv2.VideoCapture(self.camera_number)
            if not self.camera.isOpened():
                self.camera = None
                messagebox.showerror("Error", "No webcam found.")
                return
            self.get_reader()  # load the model before the first frame
            self.camera_button.config(text="Stop camera")
            self.status.config(text="Camera on: plates are found in every frame")
            self.camera_step()
        else:
            self.stop_camera()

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
            self.show_image(draw_car_result(frame, result))
            self.show_result(result)
        self.root.after(10, self.camera_step)

    def show_image(self, bgr):
        """Fit the picture inside the view area, centered, and show it."""
        h, w = bgr.shape[:2]
        scale = min(VIEW_W / w, VIEW_H / h)
        new_w, new_h = int(w * scale), int(h * scale)
        self.offset = ((VIEW_W - new_w) // 2, (VIEW_H - new_h) // 2)
        rgb = cv2.cvtColor(cv2.resize(bgr, (new_w, new_h)), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(*self.offset, image=self.photo, anchor="nw")

    def show_result(self, result):
        """Show the clearest plate in detail, and the text of any other plates."""
        plates = result["plates"]
        chars = plates[0]["result"]["chars"] if plates else []

        # Plate boxes from left to right, exactly as the characters sit on the plate
        for widget in self.plate_row.winfo_children():
            widget.destroy()
        for c in sorted(chars, key=lambda c: c["x"]):
            tk.Label(self.plate_row, text=ARABIC[c["label"]], font=("Arial", 30),
                     bg="white", width=2).pack(side="left", padx=2)

        if not plates:
            self.text_label.config(text="Reading: (no plate found)")
        else:
            text = plates[0]["result"]["text"] or "(no characters found)"
            self.text_label.config(text=f"Reading: {text}")
        others = [p["result"]["text"] or "?" for p in plates[1:]]
        self.other_label.config(text="Other plates: " + " / ".join(others) if others else "")
        total = result["find_ms"] + result["read_ms"]
        self.time_label.config(text=f"Time: {total:.1f} ms (find plates {result['find_ms']:.1f}, "
                                    f"read {result['read_ms']:.1f})")

        self.table.delete(*self.table.get_children())
        for c in sorted(chars, key=lambda c: -c["x"]):  # right to left
            self.table.insert("", "end", values=(ARABIC[c["label"]], c["label"],
                                                 f"{c['conf']:.2f}"))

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
