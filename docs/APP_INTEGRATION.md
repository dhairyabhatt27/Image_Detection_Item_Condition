# Using the model in the delivery app

There are two ways to plug it in. You can also use both: on the phone first, then the
server to double-check.

| | On the phone (ONNX) | Server (REST API) |
|---|---|---|
| Works offline | yes | no |
| Speed | ~20–60 ms per photo on a mid-range phone | network round trip + ~10 ms |
| Update the model | ship a new app version or download the file | replace the file on the server |
| Evidence storage | upload photos separately | photos arrive on the server already |

## Rider flow

1. The rider reaches the customer and opens **Hand over order**.
2. The app asks for one photo per item, shown as a checklist of the order's items.
3. Each photo is checked right away:
   * `RETAKE`: show the reason ("too dark, turn on the flash") and ask again.
   * `REJECT`: show the reasons and let the rider report the issue. Don't hand it over silently.
   * `REVIEW`: ask the rider to confirm visually, or send the photo to support.
   * `OK`: tick the item.
4. When every item is OK the order is `DELIVERABLE`, and the photos are stored as
   proof of condition at handover.

## Option 1: REST API

Start the server (see the README), then send one multipart request per order:

```
POST /check-order
Content-Type: multipart/form-data
files: <item1.jpg>
files: <item2.jpg>
```

```bash
curl -F "files=@item1.jpg" -F "files=@item2.jpg" http://SERVER:8000/check-order
```

Also available: `POST /check-item` (one field `file`) and `GET /health`. Interactive docs
are at `/docs`. Limits: 20 photos per request and 15 MB per photo, which you can change
with `ITEMCHECK_MAX_FILES` and `ITEMCHECK_MAX_MB`.

Response fields the app needs:

| Field | Use |
|---|---|
| `order_verdict` | `DELIVERABLE` / `NEEDS_REVIEW` / `FLAGGED` |
| `items[i].verdict` | `OK` / `REVIEW` / `REJECT` / `RETAKE` |
| `items[i].reasons` | strings to show the rider |
| `items[i].checks.<label>.probability` | raw scores, for logging |

With a detector (`--detector` / `ITEMCHECK_DETECTOR`), one photo can contain several
items. Each detected item becomes its own entry in `items`, with these extra fields:

| Field | Meaning |
|---|---|
| `image` | `photo.jpg#1`, `photo.jpg#2`, …, numbered left to right, top to bottom |
| `photo` | the uploaded photo it came from |
| `box` | `[x1, y1, x2, y2]` in pixels of the photo (after EXIF rotation), to draw on screen |
| `detection_score` | how sure the detector is that this is a package |

A photo where no package is found gets `RETAKE` with the reason "No package found in the
photo". Make sure the number of detected items matches the number of items in the order.

**Deploying:** the [Dockerfile](../Dockerfile) builds a small image that serves an ONNX
model without PyTorch. Mount the folder that holds `model.onnx` and `model.json` at
`/models`. Multi-item photos need the PyTorch detector, so run that setup with the full
requirements rather than the slim image.

Before production, put the API behind your gateway with authentication and HTTPS.

## Option 2: on the phone with ONNX Runtime Mobile

Export:

```powershell
python -m itemcheck.export --checkpoint runs/v1/best.pt --out runs/v1/model.onnx
```

Ship `model.onnx` and `model.json` with the app. `model.json` contains everything the
app needs: label order, thresholds, uncertainty margin, image size, mean and std, and the
quality-gate limits.

* Android: `com.microsoft.onnxruntime:onnxruntime-android`
* iOS: the `onnxruntime-objc` CocoaPod
* Flutter / React Native: community ONNX Runtime plugins

### Preprocessing: must match exactly

Input `image`: float32 `[N, 3, S, S]` with `S = img_size` from `model.json`.

1. Decode the photo as RGB **and apply the EXIF orientation**. Phone photos are often stored rotated.
2. Letterbox: `scale = S / max(w, h)`, resize to `round(w*scale) x round(h*scale)`
   (area or bilinear), and paste it centered on an `S x S` black canvas. The offset is
   `((S - new_w) // 2, (S - new_h) // 2)`.
3. Per pixel and channel: `(value / 255 - mean[c]) / std[c]`.
4. Channels first (NCHW).

Output `probs`: float32 `[N, L]`, the probability that each label is **true**, in the
order of `labels` in `model.json`.

### Decision logic (port of `src/itemcheck/decision.py`)

```text
for each label:
    p  = probs[label]
    pp = (good_when == "present") ? 1 - p : p        # probability of a problem
    t  = thresholds[label];  m = uncertainty_margin
    if  t - m*t <= pp < t + m*(1 - t):  status = unsure
    elif pp >= t:                       status = problem
    else:                               status = ok

item verdict:  photo fails quality gate -> RETAKE
               any problem              -> REJECT
               any unsure               -> REVIEW
               else                     -> OK
order verdict: any REJECT -> FLAGGED; any REVIEW/RETAKE -> NEEDS_REVIEW; else DELIVERABLE
```

The quality gate (`src/itemcheck/quality.py`) is simple to port. On the grayscale image:

* Mean brightness must be within `[min_brightness, max_brightness]`.
* Standard deviation must be at least `min_contrast`.
* Variance of the Laplacian must be at least `blur_threshold`. Measure it after shrinking
  the image to 512 px wide; leave images that are already narrower at their original size.

The quality limits are in `model.json` under `quality`.

## Keeping it honest in production

* Log every photo with its probabilities and what actually happened (customer complaint or
  not). This is your next training set.
* Watch the rates of REVIEW and REJECT per city, restaurant and phone model. A sudden jump usually means
  new packaging the model hasn't seen.
* Re-train regularly with the new photos and re-check the test metrics before shipping a new model.
