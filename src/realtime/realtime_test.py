"""Real-time test: read plates from a webcam, a video file or a folder of images.

Run from the project folder, for example:
    python -m src.realtime.realtime_test                      (webcam 0, custom CNN)
    python -m src.realtime.realtime_test --model resnet18
    python -m src.realtime.realtime_test --source my_video.mp4
    python -m src.realtime.realtime_test --source data/processed/yolo_plates/test/images
    python -m src.realtime.realtime_test --source data/processed/plates/test --plates

By default every frame is searched for plates (cars anywhere in the picture).
--plates means every image is already a close-up of one plate (like the
character dataset), so the plate search is skipped.
Images in a folder are fed one after another as fast as possible, which
measures the speed of the full system.

Keys in the window: q = quit, s = save a snapshot.

Every frame's timing is saved to results/realtime/log_<model>_<cars or plates>.csv
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.config import MODEL_NAMES, RESULTS_DIR
from src.pipeline import CarReader, draw_car_result

OUT_DIR = RESULTS_DIR / "realtime"


def frames_from_folder(folder):
    """Yield every image in a folder as if it came from a camera."""
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Could not read {path.name}, skipped")
            continue
        yield frame


def frames_from_camera(source):
    """Yield frames from a webcam number (like 0) or a video file."""
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description="Real-time Egyptian plate reading")
    parser.add_argument("--model", default="custom_cnn", choices=list(MODEL_NAMES))
    parser.add_argument("--source", default="0",
                        help="webcam number, video file, or folder of plate images")
    parser.add_argument("--plates", action="store_true",
                        help="images are close-ups of one plate, skip the plate search")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reader = CarReader(args.model)
    is_folder = Path(args.source).is_dir()
    frames = frames_from_folder(args.source) if is_folder else frames_from_camera(args.source)
    print(f"Model: {MODEL_NAMES[args.model]}. Press q in the window to stop.")

    log = []
    fps = 0.0
    for i, frame in enumerate(frames):
        start = time.perf_counter()

        if args.plates:
            # The whole image is one plate: skip the plate search
            h, w = frame.shape[:2]
            plate = reader.plate_reader.read(frame)
            result = {"plates": [{"box": (0, 0, w, h), "conf": 1.0, "result": plate}],
                      "find_ms": 0.0,
                      "read_ms": plate["detect_ms"] + plate["classify_ms"]}
        else:
            # Like a camera: no second, closer search (see CarReader.find_plates)
            result = reader.read(frame, look_closer=False)

        total_ms = (time.perf_counter() - start) * 1000
        # Smooth the FPS value so the number on screen does not jump around
        fps = 1000 / total_ms if i == 0 else 0.9 * fps + 0.1 * (1000 / total_ms)
        texts = [p["result"]["text"] for p in result["plates"]]
        log.append({"frame": i, "plates": len(texts), "text": " / ".join(texts),
                    "find_plate_ms": result["find_ms"], "read_plates_ms": result["read_ms"],
                    "total_ms": total_ms})

        if not args.no_show:
            # Shrink big frames so they fit on the screen
            scale = min(1.0, 1280 / frame.shape[1], 720 / frame.shape[0])
            shown = draw_car_result(frame, result, scale)
            cv2.putText(shown, f"FPS {fps:.1f}  ({total_ms:.1f} ms)  plates: {len(texts)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Egyptian plate reader (q = quit, s = snapshot)", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                snap = OUT_DIR / f"snapshot_{int(time.time())}.png"
                cv2.imwrite(str(snap), shown)
                print(f"Saved {snap}")

    cv2.destroyAllWindows()
    if not log:
        print("No frames were read.")
        return

    df = pd.DataFrame(log)
    mode = "plates" if args.plates else "cars"
    df.to_csv(OUT_DIR / f"log_{args.model}_{mode}.csv", index=False)
    # Skip the first frame: it includes one-time GPU start-up cost
    steady = df.iloc[1:] if len(df) > 1 else df
    print(f"\nFrames: {len(df)}")
    print(f"Frames with at least one plate: {(df.plates > 0).sum()}")
    print(f"Average time per frame: {steady.total_ms.mean():.1f} ms "
          f"(find plates {steady.find_plate_ms.mean():.1f} ms, "
          f"read plates {steady.read_plates_ms.mean():.1f} ms)")
    print(f"Average FPS: {1000 / steady.total_ms.mean():.1f}")
    print(f"Slowest frame (95th percentile): {np.percentile(steady.total_ms, 95):.1f} ms")


if __name__ == "__main__":
    main()
