"""Download the EALPR dataset (Egyptian car photos and plate crops).

Source: https://github.com/ahmedramadan96/EALPR
Paper:  Youssef, Sayed and Ali, "A New Benchmark Dataset for Egyptian License Plate
        Detection and Recognition", ACIRS 2022.

Run from the project folder (needs git, about 280 MB):
    python -m src.preprocessing.download_ealpr

Output:
    data/ealpr/vehicles/images and labels   car photos with plate boxes (plate detector)
    data/ealpr/plates/images and labels     plate crops with character boxes (more
                                            plates for the character models)
    data/ealpr/plates/classes.txt           the character of each class number
Labels are in YOLO format: class x_center y_center width height (0 to 1).
"""

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from src.config import CAR_DATA_DIR, EALPR_DIR, EALPR_PLATES_DIR

REPO = "https://github.com/ahmedramadan96/EALPR.git"

# Folder names as they are spelled in the repository
VEHICLES = "EALPR Vechicles dataset"
PLATES = "EALPR- Plates dataset"
CHAR_LABELS = "EALPR- LP characters dataset/Characters Labeling"

# If no data arrives for a minute, git stops instead of waiting forever
GIT = ["git", "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=60"]


def git(args, cwd=None, tries=5):
    """Run a git command. The connection to GitHub sometimes breaks off,
    so try again a few times before giving up."""
    for attempt in range(1, tries + 1):
        if subprocess.run(GIT + args, cwd=cwd).returncode == 0:
            return
        print(f"git {args[0]} did not finish (try {attempt} of {tries})")
        time.sleep(10)
    raise RuntimeError("Download failed. Check the internet connection and run the script again.")


def copy_files(source, target, pattern="*"):
    """Copy the files of one folder, except the class list (classes.txt)."""
    target.mkdir(parents=True, exist_ok=True)
    for f in source.glob(pattern):
        if f.name != "classes.txt":
            shutil.copy(f, target / f.name)


def main():
    if EALPR_DIR.exists():
        print(f"Already downloaded: {EALPR_DIR}")
        return

    # ignore_cleanup_errors: git marks some files read-only, which Windows refuses to delete
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp) / "repo"
        # Get the list of files first, then download only the folders we need,
        # one folder at a time (smaller downloads break off less often)
        git(["clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(repo)])
        for folder in [CHAR_LABELS, f"{VEHICLES}/Vehicles Labeling", PLATES, f"{VEHICLES}/Vehicles"]:
            print(f"Downloading {folder}")
            git(["sparse-checkout", "add", folder], cwd=repo)

        copy_files(repo / VEHICLES / "Vehicles", CAR_DATA_DIR / "images")
        copy_files(repo / VEHICLES / "Vehicles Labeling", CAR_DATA_DIR / "labels", "*.txt")
        copy_files(repo / PLATES, EALPR_PLATES_DIR / "images")
        copy_files(repo / CHAR_LABELS, EALPR_PLATES_DIR / "labels", "*.txt")
        shutil.copy(repo / CHAR_LABELS / "classes.txt", EALPR_PLATES_DIR / "classes.txt")

    for folder in [CAR_DATA_DIR / "images", CAR_DATA_DIR / "labels",
                   EALPR_PLATES_DIR / "images", EALPR_PLATES_DIR / "labels"]:
        print(f"{folder}: {len(list(folder.iterdir()))} files")


if __name__ == "__main__":
    main()
