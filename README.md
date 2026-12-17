# Egy-plate-recognition
Detects and reads Egyptian car license plates from images.

The system finds the plate in a photo of a car (or a camera frame) and reads its
Arabic letters and Hindi digits:

```
car photo -> YOLO finds the plate -> YOLO finds each character -> crop and normalize
          -> classifier -> plate text
```

Four character classifiers are built and compared:

| Model | Type | Idea |
|---|---|---|
| PCA + KNN (scikit-learn) | prebuilt | classical baseline from the 2021 paper (Shehata et al.) |
| ResNet18 | prebuilt | pretrained on ImageNet, fine-tuned on our characters |
| PCA + KNN from scratch | custom | the same method written by us with NumPy only |
| Custom CNN | custom | our own small CNN trained from random weights |

Two YOLO11n detectors (prebuilt, pretrained on COCO) are fine-tuned: one finds the plate in a
car photo, the other finds each character on the plate. With them the system reads whole car
photos and live camera frames, not only ready-cut characters.

Two datasets are used: Roboflow plate close-ups with character boxes, and EALPR, which has car
photos with plate boxes and plate crops with character boxes (see Preprocessing).

## Folder layout

```
data/
  egyptian-car-plates/        Roboflow "egyptian car plates" v12 (CC BY 4.0), plate close-ups
    train/  valid/  test/     images + _annotations.csv (filename,x1,y1,x2,y2,class)
  ealpr/                      EALPR (downloaded by a script, git-ignored)
    vehicles/                 car photos with plate boxes
    plates/                   plate crops with character boxes
  processed/                  made by the preprocessing scripts (git-ignored)
src/
  config.py                   paths, class names, settings
  pipeline.py                 full system (find plates, read plates) used everywhere
  preprocessing/              download, dataset merging, data exploration, character crops, YOLO datasets
  models/
    prebuilt/                 PCA + KNN (scikit-learn), ResNet18, YOLO plate and character detectors
    custom/                   PCA + KNN from scratch, custom CNN
    classifiers.py            loads any classifier with one interface
    train_utils.py            shared training code (PyTorch loop, PCA + KNN features)
  realtime/                   webcam / video / folder real-time test
  evaluation/                 metrics and model comparison
  gui/                        desktop app (Tkinter)
results/
  eda/                        data exploration plots
  evaluation/                 comparison tables, confusion matrices, sample predictions
  realtime/                   per-frame timing logs
  models/                     trained weights (git-ignored, made by the training scripts)
docs/
  grading-rubric.pdf
  egyptian-license-plate-designs.pptx       phase 1 presentation
  references/
    shehata-2021-deep-ml-egyptian-lpr-arxiv-2107.11640.pdf
```

## Setup

Python 3.12 is needed (the AMD PyTorch build for Windows supports 3.12).

```powershell
py install 3.12
py -V:3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Install PyTorch. For an AMD RX 7900 XT on Windows (ROCm):

```powershell
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1100]==2.15.0+rocm10.2.0" "torchvision[device-gfx1100]==0.29.2+rocm10.2.0"
```

For an NVIDIA GPU or CPU only, use `pip install torch torchvision` instead. Then:

```powershell
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line should print `True AMD Radeon RX 7900 XT`. AMD cards still use the name "cuda" in PyTorch.
Everything also runs on the CPU, only slower.

### On a Mac (to test the camera)

The trained models are not in git (`results/models/` is ignored), so copy the project folder
together with `results/models/` to the Mac. These steps are for a Mac with Apple Silicon
(M1 or newer).

1. Install Python 3.12 from python.org (its macOS installer includes Tkinter for the GUI).
2. In Terminal, go to the project folder and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt
python -m src.realtime.realtime_test
```

The first time, macOS asks if Terminal may use the camera. Click Allow, then run the last
command again. If the camera was refused before, turn on Terminal in System Settings, Privacy
and Security, Camera, then reopen Terminal. A Mac has no CUDA GPU, so everything runs on the
CPU (about 14 FPS). If the Mac opens the iPhone camera (Continuity Camera), use `--source 1`
in the real-time test or `--camera 1` in the GUI.

## How to run

Run every command from the project folder, in this order.

```powershell
# 1. Dataset selection and preprocessing
python -m src.preprocessing.download_ealpr          # EALPR car photos and plates (needs git, about 280 MB)
python -m src.preprocessing.make_plate_dataset      # split the car photos, YOLO format for the plate detector
python -m src.preprocessing.combine_plate_datasets  # Roboflow + EALPR plate close-ups, split by car
python -m src.preprocessing.explore_data            # plots and summary in results/eda/
python -m src.preprocessing.make_char_dataset       # cuts out every character (64 x 64 gray)
python -m src.preprocessing.make_yolo_dataset       # YOLO format for the character detector

# 2. Prebuilt models
python -m src.models.prebuilt.train_pca_knn
python -m src.models.prebuilt.train_resnet18
python -m src.models.prebuilt.train_yolo_detector
python -m src.models.prebuilt.train_plate_detector

# 3. Custom models
python -m src.models.custom.pca_knn_scratch
python -m src.models.custom.train_custom_cnn

# 4. Evaluation and comparison (test set)
python -m src.evaluation.evaluate_models

# 5. Real-time test
python -m src.realtime.realtime_test                                   # webcam
python -m src.realtime.realtime_test --model resnet18                  # other classifier
python -m src.realtime.realtime_test --source video.mp4                # video file
python -m src.realtime.realtime_test --source data/processed/yolo_plates/test/images
python -m src.realtime.realtime_test --source data/processed/plates/test --plates

# 6. GUI
python -m src.gui.app
python -m src.gui.app --camera 1                                       # another webcam
```

The download comes in four parts, and a part is tried again (up to 5 times) when the
connection to GitHub breaks off. If it still fails, run the script again.

On the RX 7900 XT all training takes about 1 hour 20 minutes in total (plate detector about
27 minutes, character detector about 23, ResNet18 about 13, custom CNN about 13, PCA + KNN a
few minutes). Some of them were trained at the same time, so each one alone is a bit faster.

In the GUI and with the camera the plate is found automatically. `--plates` in the real-time
test means every image is already a plate close-up, so the plate search is skipped.

The GUI (`python -m src.gui.app`):

- Open a photo of a car or a plate close-up, or start the camera. The plates are found
  automatically. If a plate is missed, drag a box around it and only that area is read.
- The reading is drawn like a real Egyptian plate (digits on the left, letters on the right),
  next to the plate cut out of the picture with a box around every character. Characters with
  a confidence below 0.6 are orange.
- Choose any of the four classifiers. Its test results are shown under the list.
- Compare models reads the same plate with all four classifiers and shows the readings side by
  side. With the camera on, it first freezes the current frame.
- Previous and Next (or the arrow keys) open the other images of the same folder. Save result
  saves the picture with its boxes and reading. With the camera, the FPS is shown.

## Preprocessing

Plate close-ups with character boxes (for the character detector and the classifiers):

- Two sources. Roboflow: 3,724 plate close-ups, 38 classes, already stretched to 220 x 220.
  EALPR: 2,069 plate crops cut from its car photos, 1,983 with character boxes, 27 classes
  written as Arabic characters.
- 1,182 of the Roboflow plates are EALPR plates (the same images). For these the Roboflow labels
  are kept: of the 1,134 that have labels in both, 1,084 have exactly the same characters, and
  in 33 of the others Roboflow has a character that EALPR missed.
- The 845 EALPR plates that Roboflow does not have are added. They are stretched to 220 x 220
  like Roboflow did, their Arabic labels are mapped to our class names (checked by eye on a grid
  of crops), and their boxes are grown a little, because EALPR boxes are on average 1.3 pixels
  narrower and 2.7 pixels shorter than Roboflow boxes on the same plates.
- Split by car: a plate cut from an EALPR car photo goes to the same split as that car photo
  (469 Roboflow plates moved). So no test car is ever seen in training, and the full system can
  be tested fairly on the test car photos. Other plates keep the Roboflow split.
  Result: train / valid / test = 3,395 / 713 / 457 plates (17,836 / 3,708 / 2,421 characters).
- Checked for missing values, duplicate rows, empty boxes and unknown labels: none found.
  2 train images have no labels; they are used as background images for YOLO. 5 plates whose
  car photo is not used (a duplicate or the broken photo, see below) are left out.
- Each character is cut out with a 2 pixel margin, turned gray, padded to a square (so the shape
  is not stretched), resized to 64 x 64 and contrast-stretched to 0..255.
- For PCA + KNN, every character image is standardized on its own (minus its mean, divided by
  its standard deviation), so light and dark plates look the same. The per-pixel StandardScaler
  from Lab 2 was tried as well, but it lowered the validation accuracy from 0.92 to 0.82: it
  gives the noisy pixels around a character the same weight as the character itself.
- For the CNNs, training images get small random rotations, slants, shifts, zoom, blur and
  lighting changes, like characters cut from real car photos. No flips, because a flipped
  character can become another character.
- The settings of every model (PCA size, k, best epoch) are chosen on the validation set.
  The test set is used only once, for the final evaluation.

Car photos with plate boxes (EALPR, for the plate detector):

- 2,087 photos of Egyptian cars, one class (plate), labels already in YOLO format.
  51 photos have more than one plate.
- Checked that every photo has a valid label file. Removed 4 exact duplicate photos and
  1 broken photo (`2018.jpg` is cut off in the original repository).
- The dataset has no split of its own, so it is split randomly (fixed seed) into
  train / valid / test = 1,667 / 208 / 207 photos.
- During training YOLO also shows turned, slanted, tilted and mirrored copies of the photos,
  because people often take photos of a car from the side. Mirroring is fine here because this
  model only finds the plate, it does not read it.
- When a plate is found, it is cut out with a small margin (4% left and right, 8% top and
  bottom), so it looks like the plate close-ups the character models were trained on. The
  detector already draws its boxes about 2% wider and 4% taller than the plate, so the margin
  is kept small. This margin was chosen on the validation photos.
- For a single photo (the GUI), if no plate is found, the photo is searched once more at 1280
  pixels instead of 640, because a small plate (a car far away) can get lost when a big photo
  is shrunk. In the 4 frames of the test video where the plate is missed at 640 pixels, it is
  found at 1280. On the 207 test photos with their plates painted out, it found a "plate" in
  2 more photos (10 instead of 8). Camera frames skip this second search: a new frame comes
  many times a second anyway, and without a GPU the second search takes about 0.3 seconds,
  which would make the camera stutter.

## Results (test set)

Character classifiers on the true character boxes (2,421 characters, 38 classes):

| Model | Accuracy | Precision | Recall | F1 | ms / char | Size (MB) |
|---|---|---|---|---|---|---|
| PCA + KNN (scikit-learn) | 0.925 | 0.890 | 0.881 | 0.883 | 2.3 | 4.1 |
| ResNet18 (pretrained) | **0.991** | **0.992** | **0.995** | **0.993** | 4.5 | 44.9 |
| PCA + KNN (from scratch) | 0.926 | 0.888 | 0.879 | 0.881 | **1.5** | 3.7 |
| Custom CNN | 0.989 | 0.988 | 0.988 | 0.988 | 1.7 | **1.3** |

Precision, recall and F1 are macro averages (every class counts the same).

YOLO detectors:

| Detector | Test set | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Plates on car photos | 207 EALPR photos (212 plates) | 0.993 | 0.991 | 1.000 | 0.878 |
| Characters on plates | 457 plate close-ups | 0.994 | 0.997 | 0.987 | 0.655 |

Plate reading on plate close-ups (character detector + classifier, 457 test plates):

| Model | Plates fully correct | Character error rate | ms / plate | Plates / second |
|---|---|---|---|---|
| PCA + KNN (scikit-learn) | 0.788 | 0.063 | 15.2 | 66 |
| ResNet18 (pretrained) | **0.950** | **0.013** | 17.9 | 56 |
| PCA + KNN (from scratch) | 0.775 | 0.066 | 16.1 | 62 |
| Custom CNN | **0.950** | 0.014 | **14.4** | **70** |

Full system on test car photos (find the plate, then read it). The true text comes from the
EALPR plate close-up of the same car. 192 of the 207 test photos have exactly one plate and a
labeled close-up, so their text is known:

| Model | Plate found | Plates fully correct | Character error rate | ms / photo (median) |
|---|---|---|---|---|
| PCA + KNN (scikit-learn) | 192 of 192 | 0.885 | 0.040 | 30.2 |
| ResNet18 (pretrained) | 192 of 192 | 0.969 | 0.011 | 33.0 |
| PCA + KNN (from scratch) | 192 of 192 | 0.880 | 0.043 | 31.1 |
| Custom CNN | 192 of 192 | **0.974** | **0.009** | **29.9** |

Real-time test on the RX 7900 XT with the custom CNN:

| Input | Plate found | Time per frame | FPS |
|---|---|---|---|
| 1280 x 720 video of test car photos (like a camera) | 236 of 240 frames | 29 ms | 35 |
| 207 test car photos of different sizes | 207 of 207 | 33 ms | 31 |
| 457 plate close-ups (`--plates`, no plate search) | not needed | 15 ms | 67 |
| The same video on the CPU only (no GPU, like a Mac) | 236 of 240 frames | 71 ms | 14 |

With the GPU all reach a normal camera speed of 25 to 30 FPS, and even without a GPU the system
runs at 14 FPS, which is enough for a live demo. The 4 missed video frames are one photo of a car
far away, so its plate is small (see Preprocessing). The first frame of a new size is slow
(about 2 seconds) because the AMD GPU prepares its code for that size. A camera always sends the
same size, so this happens only once.

What the results show:

- The deep models are clearly better than PCA + KNN: 99% against 93% of the characters, and
  97% against 88% of the car photos fully correct. PCA + KNN compares pixels, so it mixes up
  characters that look alike (٢ and ٣, the letter أ and the digit ١, و and ل) and small shifts,
  blur and lighting changes confuse it. In 14 test car photos both PCA + KNN models are wrong
  while both CNNs are right.
- Standardizing every character image on its own (see Preprocessing) is the main reason
  PCA + KNN reaches 93%. With the per-pixel scaler from Lab 2 it reached only 82% on the
  validation set.
- ResNet18 is the most accurate per character. The custom CNN is almost as good, 33 times
  smaller, the fastest in the full system and reads the most car photos fully correct, which
  makes it the best choice for real-time use (it is the default in the GUI and the real-time test).
- Our from-scratch PCA + KNN gives almost the same scores as scikit-learn (in all 24 settings of
  PCA size and k, the two differ in at most 2 of the 3,708 validation characters), which
  confirms it is correct.
- The plate detector finds all 212 plates in the 207 test car photos (at the 0.4 confidence the
  system uses), including night shots and parking garages.
- mAP50-95 of the character detector is lower than mAP50 because the hand-drawn boxes in the
  dataset are loose, so exact box edges are hard to match. It does not hurt reading.
- The 5 test car photos the custom CNN gets "wrong" were checked by eye. In 4 of them the model
  reads what is on the plate and the label is wrong: two labels miss digits, one calls the letter
  أ (alif) the digit ١, and one says ق (qaaf) where the plate shows ط (Taa). In the fifth both are
  wrong: the plate starts with the letter ز (zay), which the EALPR labels do not have, so the
  label leaves it out, and the model reads it as ر (raa), which looks the same without its dot.
  The dataset has more wrong labels like these. For example, train plate 0005 shows ط (Taa), but
  its label says ظ (Thaa).

All plots and tables are in `results/eda/` and `results/evaluation/`.

## Grading criteria (15 marks)

| Item | Marks | Where |
|---|---|---|
| Dataset Selection and Preprocessing | 2 | `data/`, `src/preprocessing/`, `results/eda/` |
| Prebuilt Models Implementation | 3 | `src/models/prebuilt/` |
| Custom Models Implementation | 4 | `src/models/custom/` |
| Real-Time Testing | 2 | `src/realtime/`, `results/realtime/` |
| Evaluation and Comparison of Models | 2 | `src/evaluation/`, `results/evaluation/` |
| GUI Implementation | 2 | `src/gui/` |

## Datasets

- Egyptian car plates (character boxes on plate close-ups), CC BY 4.0:
  https://universe.roboflow.com/alyalsayed/egyptian-car-plates
- EALPR (car photos with plate boxes, plate crops with character boxes):
  https://github.com/ahmedramadan96/EALPR
  From Youssef, Sayed and Ali, "A New Benchmark Dataset for Egyptian License Plate Detection
  and Recognition", ACIRS 2022. No license is stated, so it is used here for study only and is
  not copied into this repository (the download script fetches it).
