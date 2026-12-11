# Image Detection: Item Condition

Checks photos of delivered food items and tells you whether each one is in **deliverable
condition**. It's built for a food delivery app: at the customer's door the delivery
partner photographs each item, and the model answers:

| Check | Question |
|---|---|
| **sealed** | Is the seal / tamper tape / lid intact? |
| **leak** | Is there visible leakage, oil or gravy stains, spilled liquid? |
| **damaged** | Is the packaging crushed, torn or dented? |
| **photo quality** | Is the photo sharp, bright enough and showing the item? |

> **What a camera can and cannot see.** The model judges the *outside* of the package.
> It can catch visible signs (broken seal, stains, leaks, crushed boxes) but it cannot
> see spoilage inside a sealed container.

## How it works

```
photo(s) ──► quality gate ──► CNN (MobileNetV3 / EfficientNet) ──► per-label probabilities
               │ blurry/dark/blank                                   │ tuned thresholds
               ▼                                                     ▼
             RETAKE                                 OK / REVIEW / REJECT per item
                                                                     ▼
                                             DELIVERABLE / NEEDS_REVIEW / FLAGGED per order
```

* **Multi-label model.** One pretrained image backbone (from `timm`) with one output per
  check, so an item can be both leaking *and* damaged.
* **Partial labels allowed.** A photo can be labeled for only some checks; unknown labels
  are ignored by the loss.
* **Thresholds tuned for safety.** After training, each check's threshold is chosen on
  the validation set to catch at least 95% of real problems (configurable), with as few
  false alarms as possible.
* **Three-way decision.** Clear cases get OK or REJECT; borderline ones get **REVIEW**
  so a human looks, instead of the model guessing.
* **Several items in one photo (optional).** A package detector (Faster R-CNN,
  MobileNetV3) finds each item. The condition model then checks each crop separately.
* **Runs anywhere.** Use the PyTorch checkpoint, export to **ONNX** for phones (ONNX
  Runtime Mobile on Android/iOS) or servers, or call the **FastAPI** REST server. The
  server includes a phone-friendly demo page and a small Docker image.

### Verdicts

| Item verdict | Meaning | Order verdict | When |
|---|---|---|---|
| `OK` | deliverable | `DELIVERABLE` | every item OK |
| `REVIEW` | model unsure, needs a human look | `NEEDS_REVIEW` | any REVIEW or RETAKE, no REJECT |
| `REJECT` | problem detected | `FLAGGED` | any REJECT |
| `RETAKE` | photo too poor to judge | | |

Example result for an order (trimmed):

```json
{
  "order_verdict": "FLAGGED",
  "deliverable": false,
  "summary": {"total": 2, "ok": 1, "review": 0, "reject": 1, "retake": 0},
  "items": [
    {"image": "biryani.jpg", "verdict": "OK", "confidence": 0.97, "reasons": []},
    {"image": "curry.jpg", "verdict": "REJECT", "confidence": 0.91,
     "reasons": ["Leakage or spill visible"],
     "checks": {"sealed": {"probability": 0.96, "status": "ok"},
                "leak":   {"probability": 0.91, "status": "problem"},
                "damaged":{"probability": 0.04, "status": "ok"}}}
  ]
}
```

## Quick start

Requires Python 3.10+. A GPU is optional but makes training much faster.

```powershell
git clone https://github.com/dhairyabhatt27/Image_Detection_Item_Condition.git
cd Image_Detection_Item_Condition
# NVIDIA GPU: install torch + torchvision first from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
pip install -e .
```

### 1. Smoke test with synthetic images (no real data needed)

Draws cartoon parcels to check that everything runs. **The resulting model is useless on
real photos.**

```powershell
python scripts/make_synthetic_dataset.py --out data/synthetic --n 600
python -m itemcheck.train --labels-csv data/synthetic/labels.csv --image-root data/synthetic/images --no-pretrained --epochs 25 --lr 0.001 --output-dir runs/synthetic
python -m itemcheck.predict --model runs/synthetic/best.pt data/synthetic/images/synthetic_00000.jpg
```

### 2. Zero-shot baseline (no training)

Uses CLIP with text descriptions of sealed, leaking and damaged packages. It's rough, but
it works on day one and helps pre-sort photos for labeling. It downloads about 600 MB on
first use.

```powershell
python -m itemcheck.predict --zero-shot path/to/photo.jpg
```

### 3. Train on real photos

1. Collect and label photos: see **[docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md)**.
   The quickest start is to sort them into `data/images/ok`, `not_sealed`, `leak` and `damaged`, then:
   ```powershell
   python scripts/folders_to_csv.py --root data/images --out data/labels.csv
   ```
2. Train. It uses ImageNet-pretrained weights and the GPU automatically:
   ```powershell
   python -m itemcheck.train --config configs/default.yaml --output-dir runs/v1
   ```
   Output in `runs/v1/`: `best.pt` (model and tuned thresholds), `metrics.json`,
   `history.csv` and `splits.csv`.
3. Evaluate on the held-out test split and look at the confusion matrices:
   ```powershell
   python -m itemcheck.evaluate --checkpoint runs/v1/best.pt --split test
   ```
4. Check an order:
   ```powershell
   python -m itemcheck.predict --model runs/v1/best.pt photos/order_42/
   ```

### 4. Export and serve

```powershell
python -m itemcheck.export --checkpoint runs/v1/best.pt          # -> runs/v1/model.onnx + model.json
python -m itemcheck.api --model runs/v1/model.onnx --host 0.0.0.0 --port 8000
```

* **Demo page:** open http://localhost:8000/ and pick or take photos. To try it on a
  phone, use `http://<your-laptop-IP>:8000/` on the same Wi-Fi, and allow Python
  through the Windows firewall when asked.
* **API docs:** http://localhost:8000/docs
* **From the command line:**
  ```powershell
  curl.exe -F "files=@item1.jpg" -F "files=@item2.jpg" http://localhost:8000/check-order
  ```

**Docker** (serves the ONNX model; the image has no PyTorch, so it stays small):

```powershell
docker build -t itemcheck-api .
docker run -p 8000:8000 -v ${PWD}/runs/v1:/models itemcheck-api
```

To use it from the delivery app, either on the phone or through the API, see
**[docs/APP_INTEGRATION.md](docs/APP_INTEGRATION.md)**.

### 5. Several items in one photo (optional)

1. Draw a box around each package in some multi-item photos. Use Label Studio with
   [docs/labelstudio_config.xml](docs/labelstudio_config.xml), or write `boxes.csv`
   (`image,x1,y1,x2,y2`) by hand.
2. Train the detector. It starts from COCO weights (a one-time download of about 75 MB):
   ```powershell
   python -m itemcheck.train_detector --boxes-csv data/boxes.csv --image-root data/box_images --output-dir runs/detector
   ```
3. Cut the photos into one crop per package, label the crops, and add them to the
   condition model's training data. The model then learns what detector crops look like:
   ```powershell
   python scripts/crops_from_boxes.py --boxes-csv data/boxes.csv --image-root data/box_images --out data/crops
   ```
4. Use the detector together with the condition model:
   ```powershell
   python -m itemcheck.predict --model runs/v1/best.pt --detector runs/detector/detector.pt photos/whole_order.jpg
   python -m itemcheck.api --model runs/v1/best.pt --detector runs/detector/detector.pt
   ```
   Each detected item appears as `photo.jpg#1`, `photo.jpg#2`, and so on, with its `box`.
   A photo with no package found gets `RETAKE`.

## Configuration

Everything is in [`configs/default.yaml`](configs/default.yaml): labels and their reasons,
backbone (`mobilenetv3_large_100` by default; try `efficientnet_b0` for more accuracy),
image size, training settings, photo-quality limits, and the decision settings
(`target_problem_recall`, `uncertainty_margin`). Most settings can also be overridden
on the command line (`python -m itemcheck.train --help`).

## Project layout

```
configs/default.yaml        settings
src/itemcheck/
  data.py                   labels CSV, splits, dataset + augmentations
  model.py                  timm backbone, checkpoints
  train.py                  training, threshold tuning, reports
  evaluate.py               metrics + confusion matrices on any labeled set
  metrics.py                precision/recall/false-alarm, threshold tuning
  decision.py               probabilities -> OK / REVIEW / REJECT / RETAKE
  quality.py                blur / brightness / blank-photo gate
  preprocess.py             image loading (EXIF-aware) + letterbox (shared with the app)
  predictor.py              PyTorch and ONNX predictors
  zero_shot.py              CLIP baseline
  export.py                 ONNX export (verified against PyTorch)
  detect.py                 package detector + multi-item checker
  train_detector.py         detector training
  api.py                    FastAPI server (+ demo page in static/)
scripts/
  make_synthetic_dataset.py cartoon parcels for smoke tests (--multi for detector data)
  folders_to_csv.py         sorted folders -> labels.csv
  labelstudio_to_csv.py     Label Studio JSON export -> labels.csv / boxes.csv
  crops_from_boxes.py       multi-item photos -> one crop per package, for labeling
tests/                      pytest suite (train -> export -> API, detector, scripts)
docs/                       data guide, app integration guide, Label Studio config
Dockerfile                  slim ONNX-only API image
```

## Tests

```powershell
pytest
```

The suite trains a tiny model and a tiny detector on synthetic images on the CPU (about
20 seconds). It checks that the ONNX export matches PyTorch and runs without PyTorch
installed, calls the API, and tests the data scripts. CI also builds the Docker image.

### Results on synthetic data (sanity check only)

The numbers below come from cartoon parcels drawn by the script, so they only show that
the training works. They say nothing about real photos.

| Run | Held-out test result |
|---|---|
| Condition model from scratch, 25 epochs | 71% whole-item accuracy |
| Condition model from ImageNet weights, 15 epochs | 100% whole-item accuracy |
| Package detector from scratch, 20 epochs | 100% box precision and recall |

The jump from 71% to 100% is why `pretrained: true` is the default.

## Measuring "working"

`metrics.json` and `evaluate` report, per check and for the whole item:

* **recall**: the share of real problems caught. This matters most: a missed leak reaches the customer.
* **false alarm rate**: good items flagged by mistake, which slows riders down.
* **missed bad items / false alarms** at the whole-item level.

Always judge the model on the **test** split, or better on photos from a new week, city
or phone model. The validation numbers are optimistic because thresholds are tuned on them.

## Roadmap

- [x] Multi-label classifier, quality gate, tuned thresholds, REVIEW band
- [x] Zero-shot CLIP baseline
- [x] ONNX export and REST API with a demo page
- [x] Several items per photo (package detector + per-crop check)
- [x] Docker image, Label Studio config and converter
- [ ] Collect and label real delivery photos (see the data guide)
- [ ] Boxes around the defect itself (the leak or the broken seal) as evidence
- [ ] ONNX export of the detector, for running multi-item checks on the phone
- [ ] TFLite / Core ML export if ONNX Runtime Mobile is not an option

The detector uses torchvision (BSD-3 licence), so it is fine in a closed-source commercial
app. Ultralytics YOLO is AGPL-3.0 and would need a paid licence for that.
