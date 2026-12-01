# PPE Check

Checks workers in photos and video for safety gear (hard hat, hi-vis vest, safety glasses, ear protection, gloves, boots) and reports who is missing what. Runs on CPU, offline, with plain ONNX Runtime (no NX AI Manager needed).

Rebuilt on 2026-12-01 around the trained model `FINAL_NX_PPE_MODEL_PERFECT.onnx` after the original repo was lost.

## How it works

1. **Find the workers and the gear**: `models/ppe_v1.onnx`, our fine-tuned model (2026-12-01): hard hat, hi-vis vest, safety glasses, gloves, boots and workers in one pass. On a PC without it, the app falls back to the original NX model `models/FINAL_NX_PPE_MODEL_PERFECT.onnx` plus the person detector `models/human_v2_deployment.onnx` (from 1Rotary).
2. **Second look at small workers** (zoom, see below).
3. **Match gear to each worker** by where it sits on the body: hats/glasses/ear muffs at the head, vest on the torso, gloves from shoulders down, boots at the feet.
4. **Verdict per worker**: *OK* (all required gear seen), *missing gear*, or *can't tell* (too small, or the needed body part is outside the picture).
5. **Video**: workers are tracked across frames; an alert fires only when the same item is missing in 3 of the last 6 checks, then stays quiet for 60 s per worker.

## Web app

Double-click `start.bat`, or run `.venv\Scripts\python.exe -I ppe_web.py --open`. It opens http://127.0.0.1:8020 (LPR uses 8000, Container ID 8010).

The Checker has the same three sources as the License Plate Reader:

- **Photos**: drop, choose or paste photos, or click a sample photo.
- **Video & webcam**: open a video file, or use this computer's camera (picker when there are several; warns if the picture stays black). The browser plays it and sends frames to the checker.
- **Network camera**: paste an `rtsp://...` address (or the path of a video file on this PC). The checker reads the camera itself, marks the workers, and reconnects automatically if the signal drops (red "Camera signal lost" banner and alarm, green "Camera back" note).
- Live sources raise an **alert** when a worker is missing an item in 3 of their last 6 checks; it is not repeated for 60 s, even if that worker leaves view and comes back at the same spot. Each alert is a Safety Log entry with a close-up. Camera passwords are never written to the log.
- Shortcuts: `#video`, `#camera`, `#webcam` (starts the webcam: kiosk demos). Browsers only allow the webcam on `localhost` (or HTTPS).
- Settings: which gear is required, how sure the checker must be per item, and the smallest worker size to judge. Saved to `ppe_config.json`.
- The Safety Log is saved to `records/<day>.jsonl` with annotated pictures in `captures/<day>/`. Export CSV (opens in Excel) or JSON.

## Command line

```
.venv\Scripts\python.exe -I ppe_detect.py photo.jpg --out outputs\annotated
.venv\Scripts\python.exe -I ppe_detect.py samples\commons --json
.venv\Scripts\python.exe -I ppe_detect.py site.mp4 --events events.jsonl --out outputs\site_checked.mp4
.venv\Scripts\python.exe -I ppe_detect.py rtsp://user:pass@camera/stream --every 3 --show
.venv\Scripts\python.exe -I ppe_detect.py 0 --show                         # webcam
    --require Hard_Hat,Reflective_Vest,Boots    which gear is required
    --conf 0.4                                 one threshold for every item
    --no-person                                items only, no worker check
```

## Far-away workers (zoom)

Small workers in wide CCTV views get a second, zoomed-in look (`zoom: people`, the default; Settings → "Far-away workers"). On Construction-PPE's CCTV-style test pictures this raised hard hats found from 24% to 57% (AP50) and vests from 30% to 63%, at about 2.7 model passes per picture. Close-up pictures are unaffected.

## Testing, tuning and training

The full process (footage, labelling rules, tuning vs holdout days, Philippine stress tests, training, merge gate, roles) is in [docs/PPE_TESTING_AND_TRAINING_PLAYBOOK.md](docs/PPE_TESTING_AND_TRAINING_PLAYBOOK.md). Short version:

## Testing and tuning on your own footage

1. Clips first? `.venv\Scripts\python.exe -I tools\extract_frames.py <clips folder> --out datasets\<name>-<yyyymm>` makes the frames (tune / holdout split by clip, the model's pre-labels to correct, `SOURCES.csv` to fill in with licences). Then label in YOLO format (Roboflow export works: `images/` + `labels/`, or pictures and `.txt` side by side). Put them in `datasets/<name>/`; that folder is gitignored, so client footage is never committed.
2. `.venv\Scripts\python.exe -I eval.py datasets\<name> --draw` prints precision / recall / AP per item and the best threshold for each, and saves pictures of misses and false alarms.
3. `... eval.py datasets\<name> --save` writes the tuned thresholds to `ppe_config.json`. Items with fewer than 20 labels are left alone. Use `--min-precision 0.9` to favour fewer false alarms.
4. Re-check "Smallest worker" (`min_person_px`) on the client's camera angle.

Thresholds can only move the trade-off. If an item's AP is low, retrain:

```
.venv\Scripts\python.exe -I tools\build_train_set.py --out datasets\ppe-train-v2 --add datasets\<site>\tune
.venv-train\Scripts\python.exe tools\train_ppe.py --data datasets\ppe-train-v2\data.yaml --name v2 --device 0
.venv\Scripts\python.exe -I eval.py datasets\_cppe_source --ppe-model models\ppe_v2.onnx --zoom people
```

Training needs `.venv-train` (`pip install torch==2.13.0 torchvision==0.28.0 ultralytics==8.4.108 onnx onnxslim`) and, realistically, a GPU. **Google Colab:** `tools\pack_for_colab.py datasets\ppe-train-v1` → put the zip in Google Drive → run `tools\colab_train.ipynb` on a T4 GPU → unzip the result into this folder → `tools\compare_models.py models\ppe_v1.onnx`. Details: playbook §4.4.

## Setup on a new PC

Python 3.11, then:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Offline: `pip install --no-index --find-links C:\AGN\LPR-Demo\offline\wheels -r requirements.txt`.

Copy the `.onnx` files into `models/` (`ppe_v1.onnx`, and the NX model + `human_v2_deployment.onnx` as fallback). They are not in git: keep a backup.

Tests: `.venv\Scripts\python.exe -I -m unittest discover -s tests -t .`
