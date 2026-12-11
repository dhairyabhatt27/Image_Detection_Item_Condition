# Collecting and labeling photos

The model is only as good as its photos. No public dataset covers food-delivery packages
labeled for seals, leaks and damage, so you need to collect your own. This guide keeps
that consistent.

## How many

| Stage | Photos | What to expect |
|---|---|---|
| First experiment | ~300 total, at least 50 per problem type | Learns the obvious cases |
| Usable pilot | 1,000–2,000, at least 200 per problem type | Decent on familiar packaging |
| Production | 5,000+ from many restaurants, cities and phones, refreshed regularly | Robust |

Real defects are rare, so **stage them**: open a container, break a seal sticker, smear
some gravy on a bag, dent a box. Staged defects are fine as long as they look like what
riders would really see.

## How to photograph

Take the photo the way a rider would at the door:

* One item per photo, filling most of the frame, with the seal or lid visible.
* Use a normal phone camera, held in the hand. Mix phone models.
* Vary the conditions: daylight, night with flash, corridor lights, rain, doorstep,
  bike box, inside the delivery bag.
* Vary the packaging: plastic containers, foil trays, paper bags, boxes, pouches, bottles,
  cups with lids, many restaurants.
* Include **hard negatives**: printed logos or patterns that look like stains,
  condensation that isn't leakage, tape that's crooked but intact.
* Include some bad photos (blurry, dark, half the item) so you can tune the quality gate.

Don't include customers' faces, addresses or phone numbers. Crop or blur order labels
that show personal data.

## Labeling

Each photo gets three yes/no answers. Use **blank** when you can't tell from the photo;
blanks are ignored in training.

| Label | 1 (yes) | 0 (no) |
|---|---|---|
| `sealed` | seal / tamper tape / sticker intact, lid fully closed, bag stapled or heat-sealed | seal missing, torn or cut, lid open or popped, bag open |
| `leak` | liquid, oil, gravy or sauce visible outside the container or on the bag; wet patches | clean and dry |
| `damaged` | crushed, dented, torn, punctured or squashed packaging | intact |

Rules of thumb:

* Judge only what is **visible in the photo**.
* A crooked but unbroken seal is still `sealed = 1`.
* Condensation inside a closed lid is not a leak.
* When two labelers disagree, discuss it and write the decision here, so the rules stay consistent.

### Option A: folders (fastest)

```
data/images/
  ok/           sealed, no leak, not damaged
  not_sealed/   seal problem
  leak/         leakage
  damaged/      packaging damage
```

```powershell
python scripts/folders_to_csv.py --root data/images --out data/labels.csv
```

Photos in `not_sealed/`, `leak/` and `damaged/` get only that one label; the others stay
blank. If a photo has several problems, fix its row in the CSV.

### Option B: CSV directly (most accurate)

`data/labels.csv`:

```csv
image,sealed,leak,damaged,split
restaurant_a/0001.jpg,1,0,0,
restaurant_a/0002.jpg,0,1,1,
restaurant_b/0003.jpg,1,,0,
```

* `image` is relative to `data/images/`.
* `split` is optional (`train` / `val` / `test`). Leave it blank to split randomly.
  Use it to hold out a whole restaurant, city or week as the test set, which gives the most honest score.

### Option C: Label Studio (best for a team)

[Label Studio](https://labelstud.io/) is free and runs on your laptop. It works best in
its own Python environment.

1. Create a project and paste [labelstudio_config.xml](labelstudio_config.xml) into
   *Settings > Labeling Interface > Code*. It sets up yes / no / can't tell for each check,
   with keyboard shortcuts, plus a `package` box tool for multi-item photos.
2. Import the photos and label them.
3. Export as **JSON** and convert:
   ```powershell
   python scripts/labelstudio_to_csv.py export.json --labels-out data/labels.csv --boxes-out data/boxes.csv
   ```

## Multi-item photos (optional)

To check several items in one photo, the detector needs photos with a box around every
package, in `boxes.csv` with one row per package:

```csv
image,x1,y1,x2,y2
order7.jpg,34,80,250,300
order7.jpg,280,95,470,310
```

* Draw boxes around the **whole package**, including any stain running off it.
* Label **every** package in the photo. An unlabeled package teaches the detector to ignore packages.
* About 200 photos is a good start; the detector learns quickly from COCO weights.

Then run `scripts/crops_from_boxes.py` to get one crop per package and label those
crops for `sealed` / `leak` / `damaged` like normal photos. The condition model then learns
what detector crops look like.

## Before training: checklist

- [ ] At least 50 photos with each problem (`sealed = 0`, `leak = 1`, `damaged = 1`)
- [ ] Several restaurants, packaging types, lighting conditions and phones
- [ ] The test split contains photos the model will never train on (ideally a different week or restaurant)
- [ ] No personal data visible
