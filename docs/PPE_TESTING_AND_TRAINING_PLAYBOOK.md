# PPE Check: testing, tuning and training playbook

For the people who test, tune, retrain and sign off PPE Check: developers and IT staff,
and from January 2027 the student interns. You don't need a machine-learning background.
You need to be able to run Python scripts, read a results table and look at pictures
carefully.

This playbook follows the structure of the Scene Intelligence Asset Tether playbook
(`cctv_intelligence_platform/scene-intelligence/docs/ASSET_TETHER_TESTING_AND_CALIBRATION_PLAYBOOK.md`):
the same footage discipline, tuning/holdout split, one-change-at-a-time loop, merge gate
and two-tier roles. The big difference: **PPE Check uses trained detectors**, so on top
of calibration it has a **training** stage (§4.4) that Asset Tether doesn't.

All paths are relative to `C:\AGN\PPE` (the project folder). Commands are for Windows:
`.venv\Scripts\python.exe -I ...` for the app and evaluation, `.venv-train\Scripts\python.exe ...`
for training.

---

## Contents

1. [How PPE Check decides](#1-how-ppe-check-decides)
2. [Footage, labels and dataset organisation](#2-footage-labels-and-dataset-organisation)
3. [Stress-test matrix (Philippine sites)](#3-stress-test-matrix-philippine-sites)
4. [Measuring, tuning, training and the merge gate](#4-measuring-tuning-training-and-the-merge-gate)
5. [Team roles](#5-team-roles)
6. [Licences and data handling](#6-licences-and-data-handling)
7. [Glossary](#7-glossary)

---

## 1. How PPE Check decides

### The one-paragraph version

For each picture (or each checked video frame), PPE Check **finds the workers**, **finds
the safety gear** (hard hat, hi-vis vest, safety glasses, ear protection, gloves, boots),
**matches each item to a worker** by where it sits on the body, and compares that with
the **required list**. Each worker gets one verdict: **OK**, **missing gear** (which
item) or **can't tell**. On video, a worker is tracked across frames and an alert fires
only when the same item is missing in several recent checks.

### The pieces, and what each one decides

| Piece | What it is | What it decides | Where |
|---|---|---|---|
| **PPE model** | ONNX detector. **Default since 2026-12-01: `models/ppe_v1.onnx`** (fine-tuned, §4.6; hard hat, vest, glasses, gloves, boots + `Person`, so it also finds the workers; no ear protection). Falls back to the NX model `FINAL_NX_PPE_MODEL_PERFECT.onnx` (6 items + an umbrella class, no workers) on a PC without v1. | Where each item is, with a confidence score | `ppe_detect.py`: `NXDetector`, `YOLODetector`, `load_detector` |
| **Person model** | `models/human_v2_deployment.onnx` (our own, from 1Rotary). Not used when the PPE model has its own `Person` class. | Where the workers are | same |
| **Zoom (second look)** | For workers that look small, the PPE model is run again on a zoomed crop around them (`zoom: people`, default). `tiles` = 4 zoomed quarters of the whole picture. | Finds gear the first pass was too coarse to see | `zoom_regions`, `merge_dets` |
| **Matching rules** | Plain Python. Body zones as a share of the worker's box height: hats/glasses/ear muffs at the top 30 %, vest 12–80 %, gloves 15–100 %, boots 60–110 %. | Which worker wears which item | `BODY_ZONES`, `assign_items` |
| **Verdict rules** | Plain Python. Too small (`min_person_px`, in the 640 px model view) or the needed body part outside the picture = "can't tell". | **Every verdict and alert** | `judge` |
| **Video tracker** | IoU tracking; alert when an item is missing in `min_votes` (3) of the last 6 checks; quiet for `ttl` (60 s) per worker and item, and also for a worker who left view and came back at the same spot. | When to alert, and how often | `PersonTracker` |
| **Live sources** | Web app: video file / webcam (browser sends frames, `POST /api/frame`) and network cameras (`GET /stream`, read on the server, auto-reconnect). Same design as the License Plate Reader. | Which frames get checked; every alert becomes a Safety Log entry | `ppe_live.py`, `ppe_web.py` |

> **Rule of thumb.** If gear is there but **not found**, the fix is in the **model**
> (zoom, thresholds, or retraining). If gear is found but **given to the wrong worker**,
> or a worker is judged who shouldn't be, the fix is in the **matching / verdict
> rules**. If the same worker alerts too often on video, it's the **tracker**.

### Settings (`ppe_config.json`, Settings page in the app)

| Setting | Default | Meaning |
|---|---|---|
| `required` | Hard_Hat, Reflective_Vest | Items a worker must wear |
| `thresholds` | v1: hat 0.35, vest 0.30, glasses 0.30, gloves 0.45, boots 0.40 (NX: 0.50 each) | Minimum confidence to count an item as worn |
| `person_threshold` | v1: 0.35 (NX person model: 0.45) | Minimum confidence to count a worker |
| `min_person_px` | 90 | Smaller workers (in the 640 px model view) are "can't tell" |
| `zoom` | people | off / people / tiles |
| `zoom_below_px`, `zoom_max_crops` | 200, 6 | Who counts as small; most zoomed crops per picture |
| `ppe_model` | `models/ppe_v1.onnx` | Which PPE model file to use. Each model brings its own default thresholds (`MODEL_SETTINGS` in `ppe_detect.py`); the settings file overrides them. Items the model can't detect are ignored in `required` (greyed out in Settings) |
| `zone` | none | Only look inside this polygon (fractions of the picture) |

### Why "tuning" here means three different things

- **Calibration:** changing settings (thresholds, `min_person_px`, zoom) and measuring the
  result on labelled pictures. No model changes. Fast, safe, the first thing to try.
- **Training (fine-tuning):** teaching the model new examples (e.g. Philippine orange/lime
  vests, bent-over workers, overhead CCTV). Produces a new model file. Slow, needs a GPU
  for a sensible turnaround, and must pass the gate (§4.5).
- **Regression testing:** proving a change didn't break what already worked.

Every number we quote comes from `eval.py` on labelled pictures **that were not used to
tune or train**.

---

## 2. Footage, labels and dataset organisation

### 2.1 The data folder

Everything lives in `datasets\` (gitignored: footage and client pictures are **never
committed**).

```
datasets\
  construction-ppe-raw\construction-ppe\   public benchmark (CC BY 4.0), see §6
  _cppe_source\        its 59 CCTV-style val pictures   (TEST ONLY)
  _cppe_ultralytics\   its 141 close-up val pictures    (TEST ONLY)
  <site>-<yyyymm>\                         one folder per site and month
    clips\                                 exported video (NX Witness / phone)
    frames\                                frames pulled from the clips (§2.3)
    tune\    data.yaml  images\  labels\   labelled frames from TUNING days
    holdout\ data.yaml  images\  labels\   labelled frames from HOLDOUT days (never trained on)
    split.txt                              which days are tuning / holdout (§2.4)
    SITE_TEST_REPORT.md                    filled-in copy of docs\templates\PPE_SITE_TEST_REPORT.md
  ppe-train-<version>\                     built by tools\build_train_set.py (§4.4)
```

### 2.2 Capturing footage

**At a client site:** record continuously on the NX Witness server during a learning
period (alerts muted). Each day, note the times of anything worth labelling: a worker
without a hard hat, crowds, rain, glare, night.

**Staged drills** (office yard or site, with permission): ask colleagues to walk past in
each of these, and write down the clip time of each:

- Hard hat on / off / held in the hand / hanging on the back.
- Orange vest with lime stripes; lime vest; vest open; vest under a raincoat; no vest
  but an orange T-shirt (must NOT count as a vest).
- White hard hat; white cap; white towel on the head (must NOT count as a hat).
- Bending, crouching, kneeling, climbing a ladder, back to the camera.
- Groups of 3–8 workers standing close together.
- Near (3 m), middle (10 m) and far (25 m) from the camera.

### 2.3 Turning footage into labelled pictures

1. **Pull frames** with `tools\extract_frames.py`:
   `.venv\Scripts\python.exe -I tools\extract_frames.py <folder of clips> --out datasets\<name>-<yyyymm>`
   It takes one frame every 2 s, drops near-duplicates (per 6x8 block of the picture, so
   small moving workers on a fixed camera count), drops frames without workers (keeps 15 %
   of them as negatives), puts **whole clips** into `tune\` or `holdout\` (about 30 %;
   `--holdout-clips` to choose), writes the model's guesses to `prelabels\` (to correct,
   never to use as labels), a contact sheet per clip in `review\`, and `SOURCES.csv`.
   Fill in `SOURCES.csv` (source, licence, **may train on**): `build_train_set.py` only
   uses clips marked "yes". YouTube / vendor demo clips: "no" (test only). Clips with
   another product's detection boxes burned in: never train on them. For your own
   recordings over several days, run it once per day so days stay separate (§2.4).
2. **Label** in YOLO format with a local tool: **CVAT** or **Label Studio** (both open
   source, run on our own machine). Only use a cloud tool (Roboflow) for client footage
   if the client has agreed in writing (§6).
3. **Export** as YOLO: `images\` + `labels\` + a `data.yaml` whose `names:` use our class
   names or the aliases `eval.py` understands (helmet, vest, goggles, gloves, boots, Person).

**What to draw (labelling rules):**

| Class | Draw a box around | Don't |
|---|---|---|
| `Hard_Hat` | The hat only, any colour, worn or held | Caps, hoods, towels, bare heads |
| `Reflective_Vest` | The hi-vis garment on the torso (orange with lime stripes, lime, yellow); hi-vis jackets/shirts count | Plain orange or yellow clothes without reflective stripes |
| `Safety_Glasses` | The glasses / goggles | Ordinary sunglasses if the client says they don't count (write it in the report) |
| `Gloves` | Each gloved hand | Bare hands |
| `Boots` | Each boot / work shoe | Slippers, sandals (tsinelas): leave unboxed |
| `Person` | Each visible worker, head to the lowest visible point | Reflections, posters |

- Box everything you can recognise, even partly hidden. If you can't tell what it is,
  don't box it.
- Very small things (under ~8 px on the labelling screen at 100 %): skip.
- A second person checks **at least 20 %** of every labeller's pictures (same as SI).
- Unsure pictures: move them to an `unsure\` folder rather than guessing.

### 2.4 Tuning days vs holdout days (non-negotiable)

Copied from the SI playbook because it applies even more to a trained model: a model
trained on Monday's frames **will** score well on Tuesday's frames from the same camera if
they look alike, and that number means nothing.

- Split **by whole calendar day** (and by site), never by frame or clip. Alternate days
  so both sets have mornings, noons, rain and night.
- Write the split in `split.txt` **before** anyone looks at results.
- **Holdout pictures are never trained on.** `tools\build_train_set.py` refuses folders
  named `*holdout*` or `*test*`.
- Run each candidate on the holdout **once**, at the end. If you change something after
  seeing a holdout result, say so in the report: those days are now "seen".
- The Construction-PPE **val** split (200 pictures) is our fixed public test set. It is
  never trained on either.

---

## 3. Stress-test matrix (Philippine sites)

Use this for every new site and every model or rule change. "Fails today" is from the
2026-12-01 baseline (§4.6).

| # | Condition | How to capture | What handles it | Pass = | Fails today? |
|---|---|---|---|---|---|
| 1 | **Orange vest with lime/neon stripes** (common in PH) | Drill; site footage | PPE model; retraining with PH frames | Vest found ≥ as often as lime vests | Unknown: needs PH frames |
| 2 | **Plain orange / yellow clothes, no stripes** | Drill | PPE model | Not counted as a vest | Unknown |
| 3 | **White hard hat** (common in PH) | Drill; site | PPE model | Found like yellow hats | Found when upright; see #5 |
| 4 | **White cap / towel / hood on the head** | Drill | PPE model | Not counted as a hat | Unknown |
| 5 | **Bent-over, crouching, back to camera** | Drill; site | Retraining (pose variety) | Hat and vest found | NX: **yes** (Buliders hat read as "gloves"). v1: fixed for that worker (0.95); a worker seen from directly above still missed |
| 6 | **Far / small workers (wide CCTV)** | Site; Construction-PPE `source-*` | `zoom: people`; `min_person_px`; retraining at bigger `imgsz` | Hat AP ≥ gate | Partly: NX 24 % → 57 % with zoom; v1 73 % |
| 7 | **Groups standing close** | Site; drill | Person model; matching rules | One person box per worker | NX: two workers in one box (Buliders). v1: Buliders fixed, but a leaning group (canteen sample) still gets boxes spanning two people → wrong "missing" |
| 8 | **High overhead camera (looking down)** | Site | Body zones; retraining | Hats found, given to the right worker | Unknown: check `BODY_ZONES` |
| 9 | **Strong noon sun, hard shadows, glare** | Site 11:00–14:00 | PPE model | No drop vs morning | Unknown |
| 10 | **Rain, raincoats over the vest** | Site in the wet season | Labelling rule: vest under raincoat = not visible | "Can't tell" or missing, not OK | Unknown |
| 11 | **Night / IR (black and white)** | Site 18:00–06:00 | PPE model (colour lost!) | Agree with the client what is judged at night | Night beach sample: "can't tell" |
| 12 | **Gloves and boots** | Drill | PPE model | Only require them once AP is acceptable | **Yes**: boots AP 3 %, gloves 33 %. Don't require yet |
| 13 | **Scaffolding / rebar in front of workers** | Site | Verdict rules | "Can't tell" rather than "missing" | Unknown |
| 14 | **Video flicker** (gear found in some frames only) | Site clip | `PersonTracker` votes | One alert per worker, not per frame | Pass on synthetic pan |

**Before tuning anything, rule out the cheap fixes:** camera aimed so workers are at least
~1/6 of the picture's height where they work, lens clean, colour mode in daylight, a
zone drawn around the work area to ignore passers-by and posters.

---

## 4. Measuring, tuning, training and the merge gate

### 4.1 The loop (one problem at a time)

```
 site footage -> label -> split days -> baseline -> change ONE thing -> re-run tuning set
      ^                                                                   |
      +------------------- not good enough <------------------------------+
                                                                          v good
                                holdout (once) -> regression (§4.5) -> review -> merge
```

1. **Pick one failure** from the matrix (e.g. "white hats on bent-over workers").
2. **Baseline** on the tuning set **and** on the public test set (§4.2).
3. **Change one thing:** a setting (`--config` copy), a rule (Main Developer), or a new
   model (§4.4).
4. **Re-run the tuning set.** Look at the pictures (`--draw`), not just the totals.
5. **Holdout once.** Then the regression set and the gate (§4.5).

### 4.2 Measuring: `eval.py`

```powershell
# Today's model on the public CCTV-style test pictures, zoom as in the app:
.venv\Scripts\python.exe -I eval.py datasets\_cppe_source --zoom people --draw

# Whole public test set (Ultralytics layout):
.venv\Scripts\python.exe -I eval.py datasets\construction-ppe-raw\construction-ppe --split val --zoom people

# A site's tuning frames, and (once, at the end) its holdout frames:
.venv\Scripts\python.exe -I eval.py datasets\<site>-<yyyymm>\tune --zoom people --draw
.venv\Scripts\python.exe -I eval.py datasets\<site>-<yyyymm>\holdout --zoom people

# A new model instead of the NX one:
.venv\Scripts\python.exe -I eval.py datasets\_cppe_source --ppe-model models\ppe_v1.onnx --zoom people
```

Each run writes `outputs\eval\<name>_<time>\`: `report.txt`, `per_class.csv` (Excel),
`sweep.csv` (every threshold), `summary.json`, and with `--draw` pictures marked
**MISSED** (red) and **FALSE** (amber).

**Reading the report:**

- **AP50** per item: overall quality, 0–100 %, independent of the threshold. Use it to
  compare models.
- **prec / recall "now":** at the current thresholds. Recall = share of real items found;
  precision = share of found items that are real.
- **"tuned"**: the threshold with the best balance (or the best recall at
  `--min-precision`).
- **Person** row: how well workers are found (by the person model, or the PPE model's own
  `Person` class).
- Fewer than ~50 labels for an item: the numbers are rough.

### 4.3 Calibrating thresholds

```powershell
# Explore (writes nothing):
.venv\Scripts\python.exe -I eval.py datasets\<site>\tune --zoom people --min-precision 0.9
# Save the tuned thresholds into ppe_config.json (items with < 20 labels are kept):
.venv\Scripts\python.exe -I eval.py datasets\<site>\tune --zoom people --save
```

For PPE, a **false "missing hard hat"** (a hat not found) annoys supervisors more than a
missed violation found on the next frame, so prefer **high recall on Hard_Hat and
Reflective_Vest**. The video tracker's voting already filters one-off misses.

### 4.4 Training (fine-tuning) a new model

**When:** calibration can't fix it (the item's **AP** is low, not just its threshold).

**Where:** a machine with an NVIDIA GPU, or Google Colab. On the development laptop
(i5-8365U, no GPU) one epoch of 720 pictures takes ~30 min, so a run takes 15–30 h; on a
free Colab T4 GPU the same run takes ~20–30 min. **Only upload client footage to Colab if
the client has agreed (§6).**

```powershell
# 1. Build the training set: Construction-PPE train split + your tuning folders.
#    (Construction-PPE val and every *holdout* folder are kept out automatically.)
.venv\Scripts\python.exe -I tools\build_train_set.py --out datasets\ppe-train-v2 `
    --add datasets\<site>-<yyyymm>\tune

# 2. Train + export (GPU: --device 0). Base weights: models\base\yolo26n.pt (fast) or yolo26s.pt (more accurate, ~3x slower).
.venv-train\Scripts\python.exe tools\train_ppe.py --data datasets\ppe-train-v2\data.yaml --name v2 `
    --base models\base\yolo26n.pt --epochs 60 --imgsz 640 --device 0

# 3. Compare with the current model on the SAME test pictures and check the gate (§4.5):
.venv\Scripts\python.exe -I tools\compare_models.py models\ppe_v2.onnx
```

`train_ppe.py` writes `outputs\train\<name>\` (training curves, `weights\best.pt`),
`models\ppe_<name>.onnx` and `models\ppe_<name>.json` (what it was trained on and how:
keep it with the model). To use the model in the app: `"ppe_model": "models/ppe_v2.onnx"`
in `ppe_config.json`, or `ppe_detect.py --ppe-model models\ppe_v2.onnx`.

**On Google Colab (free GPU), step by step:**

1. Pack: `.venv\Scripts\python.exe -I tools\pack_for_colab.py datasets\ppe-train-v2`
   → `outputs\colab\ppe-train-v2.zip` (pictures shrunk to 1280 px; ~270 MB for v1).
   It refuses training sets with client footage unless you pass `--client-ok` (§6).
2. Put the zip in Google Drive, e.g. `MyDrive/ppe/ppe-train-v2.zip`.
3. Open `tools\colab_train.ipynb` in Colab (File → Upload notebook), **Runtime → Change
   runtime type → T4 GPU**, set `NAME`, `DRIVE_ZIP`, `BASE`, `EPOCHS`, `IMGSZ` in cell 1,
   and run all cells. It trains, shows the curves, and downloads
   `ppe_<NAME>_result.zip` (also copied to `MyDrive/ppe/results/`).
4. Unzip the result **into `C:\AGN\PPE`** (adds `models\ppe_<NAME>.onnx`, `.json` and
   `outputs\train\<NAME>\`).
5. Compare and check the gate:
   `.venv\Scripts\python.exe -I tools\compare_models.py models\ppe_<NAME>.onnx`
   → `outputs\compare\<model>_<time>\compare.md`: AP50 per item for the current and the
   new model on the CCTV-style, close-up and every site holdout set, plus PASS/FAIL for
   the §4.5 items it can check. Attach it to the handoff.

**Tips:**

- Change one thing per training run (data, base model, `imgsz`, epochs) and name runs
  after it (`v2-ph1`, `v2-imgsz960`).
- Small far workers: train **and** run at `--imgsz 960` (better on small gear, ~2x
  slower at run time). Compare against `zoom: people` at 640.
- More data beats more epochs. 200 well-labelled PH frames covering the matrix rows are
  worth more than another 1,000 stock photos.

### 4.5 Merge gate (proposed: Main Developers approve the numbers)

A change to `ppe_detect.py` rules, a default setting, or the **default model** needs all
of these in the PR / handoff, with the `outputs\eval\...` folder names as evidence:

**Must pass:**

- [ ] `.venv\Scripts\python.exe -I -m unittest discover -s tests -t .` passes.
- [ ] **Public CCTV set** (`datasets\_cppe_source`, `--zoom people`): Hard_Hat AP50 and
      Reflective_Vest AP50 **not lower** than the current default (today 57 % / 63 %).
- [ ] **Public close-up set** (`datasets\_cppe_ultralytics`): Hard_Hat and Vest AP50
      no more than **2 points lower** than today (97 % / 98 %).
- [ ] **Every site holdout** we have: Hard_Hat and Vest recall at the chosen thresholds not
      lower than the current default; the target failure from §3 reduced.
- [ ] **Person** AP50 not lower (today 76 % on the CCTV set with the person model).
- [ ] **Speed:** average check time (`ms` in the app / `ppe_detect.py` output) on the target
      box no more than **20 % higher**, and under the budget agreed for the site (e.g. 1 s
      per check for a 1 fps review).
- [ ] A new rule has a config switch to turn it off and a unit test, including a case
      showing it **still reports a real violation**.
- [ ] A new model comes with its `models\ppe_<name>.json` and its training set's
      `SOURCES.md` (data licences, §6).

### 4.6 Baseline (2026-12-01, NX model, default thresholds 0.50)

| Test set | Zoom | Hard hat AP50 | Vest AP50 | Glasses | Gloves | Boots | Person |
|---|---|---|---|---|---|---|---|
| Construction-PPE val, all 200 | off | 59 % | 61 % | 54 % | 33 % | 3 % | 84 % |
| CCTV-style (59) | off | 24 % | 30 % | (3 labels) | 1 % | 0.5 % | 76 % |
| CCTV-style (59) | **people** | **57 %** | **63 %** | – | 15 % | 1 % | 76 % |
| CCTV-style (59) | tiles | 48 % | 57 % | – | 5 % | 1 % | 76 % |
| Close-up (141) | off | 98 % | 98 % | 55 % | 46 % | 5 % | 93 % |
| Close-up (141) | people | 98 % | 98 % | 57 % | 47 % | 5 % | 93 % |

CCTV-style with `people` zoom ran 2.7 PPE passes per picture on average; close-ups 1.04.
Hard hats under 10 px in the 640 px model view were found 0 of 80 times without zoom.

**v1 (2026-12-01): first fine-tuned model** (`models/ppe_v1.onnx`, yolo26n, Construction-PPE
train 720/80, 60 epochs, 640 px, Colab T4, 17.7 min). `tools\compare_models.py`,
`outputs\compare\ppe_v1_20261201_143239\compare.md`:

| Test set | Zoom | Hard hat | Vest | Glasses | Gloves | Boots | Person | s / picture |
|---|---|---|---|---|---|---|---|---|
| CCTV-style (59) | people | **73 %** (57) | **90 %** (63) | 2 % (3 labels) | 38 % | 46 % | **89 %** (76) | 0.37 (0.58) |
| CCTV-style (59) | off | 68 % | 84 % | – | 40 % | 42 % | 89 % | 0.14 |
| Close-up (141) | people | 98 % (98) | 97 % (98) | **94 %** (57) | **88 %** (47) | **92 %** (5) | 94 % (93) | 0.14 (0.37) |

(Brackets = the NX model.) All automatic gate checks pass. v1 finds workers itself (no
separate person model). **v1 needs its own thresholds**: tuned on the 80 checkpoint
pictures (not the test sets) → Hard_Hat 0.35, Vest 0.30, Glasses 0.30, Gloves 0.45, Boots
0.40, Person **0.35** (best F1 said 0.15; 0.35 cuts false workers 14 → 6 for recall 89 → 84 %,
because a false worker becomes a false "missing gear"). With the NX model's 0.50 it gave
9 "missing" verdicts on the 9 samples, most of them threshold cuts (vests at 0.40–0.43).
With the tuned thresholds (`ppe_config_v1.json`): 5 "missing", of which 2 real (a worker
with no vest the NX model had marked OK; a seated man in a dark jacket), 2 wrong in a crowded
leaning group (person boxes spanning two people), 1 wrong top-down (green hat from above).
The Buliders bent-over worker's white hat (the case that started this) is now found at 0.95.

**v1 became the app default on 2026-12-01** (user decision). Its thresholds live in
`MODEL_SETTINGS` in `ppe_detect.py`, so switching models switches thresholds too. From
now on `tools\compare_models.py` compares against v1 by default (`--baseline` for others).

---

## 5. Team roles

Same two groups as SI (written now, enforced from the interns' first day in January 2027).

| | **Main Developers (Core Team)** | **Interns / Testers** |
|---|---|---|
| Code (`ppe_detect.py`, `ppe_web.py`, `eval.py`, `tools\`, `tests\`) | Modify | **Read-only** |
| Default settings, thresholds, default model | Modify | Never. Explore with a copy: `eval.py --config my_copy.json` |
| Training runs (`train_ppe.py`) | Run, choose what ships | Run **when asked**, on a named data set; report results |
| Merge gate (§4.5) | Approve, change the numbers | Supply the evidence |
| Footage, `datasets\<site>\`, labels, `split.txt` | Review | **Own**: collect, label, second-check, keep tidy |
| Site test reports | Read, act on | **Own**: fill in daily during a learning period |
| `eval.py` runs | Run | Run, and report back |

**Roles:** Field Footage Capture (§2.2) · Labelling & Second Check (§2.3) · Evaluation
Runner (§4.2) · Model Trainer (§4.4, Main Developer or a named intern on request) ·
Config / Model Reviewer (Main Developer; not the person who tuned or trained the change).

**Intern day 1:** read §1 and §3; run the test suite; run the baseline
`eval.py datasets\_cppe_source --zoom people --draw` and compare with §4.6; open five
MISSED pictures and write three lines on what you see.

---

## 6. Licences and data handling

- **NX PPE model** (`FINAL_NX_PPE_MODEL_PERFECT.onnx`): ours, trained earlier through NX.
  Check the NX terms for running it outside NX AI Manager before a client deliverable.
- **Person model** (`human_v2_deployment.onnx`): ours (1Rotary), trained with Ultralytics.
- **Ultralytics** (training tool, `yolo26*.pt` base weights, and therefore every model from
  `train_ppe.py`): **AGPL-3.0**. A closed client product built on it needs an Ultralytics
  Enterprise licence or a legal OK. Same open question as SI's `yolo26s.pt`: settle it
  once for both. Alternatives with Apache-2.0 licences: YOLOX, RT-DETR (would need their
  own training scripts).
- **Construction-PPE dataset:** CC BY 4.0. Commercial use allowed **with attribution**:
  "Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, CC BY 4.0", and
  say what we changed (`tools\build_train_set.py` writes this into `SOURCES.md`).
- **Other public datasets:** check the licence on the original page before adding them.
  **SH17 is non-commercial (CC BY-NC-SA)**: never train a shipped model on it.
- **Client footage:** stays on our machines; never committed; uploaded to a cloud service
  (Colab, Roboflow) only with the client's written OK. Faces are personal data under the
  Philippine Data Privacy Act: keep only the frames needed, delete the rest after the
  project.

---

## 7. Glossary

| Term | Plain meaning |
|---|---|
| **AP50** | How well an item is found overall (0–100 %), at "box overlaps the label by half or more" |
| **Precision / recall** | Of the items found, the share that are real / of the real items, the share found |
| **Threshold** | Minimum confidence to count an item (per item, in Settings) |
| **Zoom (people / tiles)** | A second, zoomed-in look for small workers / for the whole picture in 4 parts |
| **Model view (640 px)** | The picture shrunk so its long side is 640 px, as the model sees it |
| **Tuning / holdout** | Pictures you may tune and train on / pictures you only test on, once |
| **Fine-tuning** | Training an existing model further on our own labelled pictures |
| **Epoch** | One pass of training over all training pictures |
