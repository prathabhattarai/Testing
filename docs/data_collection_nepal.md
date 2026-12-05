# Collecting Original Nepal Road Images (Itahari & Nearby Areas)

RoadGuard AI supports **fine-tuning** the public RDD2022 model with **your own
original road photographs**. **Do not fabricate local road photos or
annotations.** Only real, ethically collected images with genuine human labels
count as local data.

> This is a practical, consent-respecting procedure. It does **not** provide any
> pre-collected Nepal dataset. You collect and annotate your own data.

---

## 1. Locations (Itahari, Nepal + nearby)

Suggested collection areas around **Itahari** (Sunsari District, Koshi Province):

- Itahari sub-metropolitan core roads; Sakela, Sammanbhata, Bhadrapur roads
- Itahari–Dharan corridor (and connecting sections toward Biratnagar)
- Itahari–Damak route; Itahari–Koshi Highway connector
- Nearby market/collector roads in **Dharan, Biratnagar, Biratchowk, Koshi Tappu**
- Residential streets, school zones, bus-park approaches, bridges, and intersections

Cover varied conditions: **dry/wet, daylight/dusk, shade/sun, straight/curved,
highway/urban, good/bad roads.** Do not stage damage.

## 2. Safety & legal/ethical rules (mandatory)

- **Never block traffic, pull over unsafely, or endanger yourself/others.**
  Capture from a safe verge; never photograph while driving.
- **No private individuals, license plates, house numbers, or sensitive property.**
  Crop/blur people and plates before annotation if any appear. Prefer images with
  no people.
- **Ask permission** if photographing private property or residents' land.
- Respect local law, signage, and municipal/police requirements.
- **GPS/location:** record coordinates only with user consent. Never invent
  coordinates. RoadGuard marks manual locations **approximate**, distinct from
  **verified GPS**. Strip/avoid sharing sensitive personal location data.
- **Consent:** you are the photographer collecting public road scenery; document
  that no third-party personal data is retained.

## 3. Equipment

- A smartphone or camera; clean lens.
- Optional GPS/phone location; a notebook or simple app to log `image_id`, date,
  time, location, road name, surface, weather.
- Optional scale reference (e.g., a 30 cm ruler in some shots) for real-world
  size estimation later (not required for YOLO).

## 4. Capture procedure

1. Frame the road surface; keep camera roughly perpendicular; avoid extreme tilt.
2. Capture **≥1080p**; good focus; avoid motion blur.
3. Include some context plus close-ups of damage. Multiple angles per spot are fine.
4. **One image = one file.** Do not edit originals. Keep originals unchanged;
   store copies for annotation.
5. Record `image_id`, timestamp, GPS (if consented), location name, notes in a CSV.

Save originals in `data/local_images/`. **Do not commit** large datasets to GitHub.

### Suggested log CSV

```csv
image_id,filename,timestamp,latitude,longitude,location_source,location_name,road_type,weather,notes
NP-ITA-0001,NP-ITA-0001.jpg,2026-12-05T10:15:00+05:45,26.4525,87.2718,gps,Itahari Sakela,urban,dry,
```

`location_source` ∈ {`gps`, `manual`, `unknown`}. Leave coordinates empty if not known.

## 5. What counts as damage (annotation guidance)

Label only clear, real road-surface damage. **Four classes:**

| Code | Class | Annotate when… |
|------|-------|----------------|
| D00 | **Longitudinal Crack** | crack runs roughly *along* the road direction |
| D10 | **Transverse Crack** | crack runs roughly *across* the road |
| D20 | **Alligator Crack** | interconnected cracks forming a net/web ("crocodile skin") |
| D40 | **Pothole** | open depression/hole in the surface with displaced material |

Rules:
- Draw a **tight bounding box** around each individual object.
- One object per box; multiple boxes per image allowed.
- Skip ambiguous, occluded, tiny (<~20 px), or uncertain cases; do not guess.
- Do **not** label shadows, oil stains, manhole covers, painted lines, or road
  markings as damage.
- **Do not fabricate annotations.** Only label what is actually visible.

## 6. Annotation with CVAT or Label Studio

### Option A — CVAT (recommended for teams)
1. Install/run CVAT (Docker) or use app.cvat.ai.
2. Create a project; add a **task**; upload your `data/local_images`.
3. Create label schema with 4 labels: `D00`, `D10`, `D20`, `D40`
   (RoadGuard maps these to its four classes).
4. Annotate with **boxes (Rectangle)**.
5. **Export → Pascal VOC** (`.xml`) — RoadGuard's converter reads Pascal VOC.
   (YOLO export also works if you map labels to 0-3.)

### Option B — Label Studio
1. Install `label-studio`, create a project.
2. Labeling config:
```xml
<View>
  <Image name="img" value="$image"/>
  <RectangleLabels name="label" toName="img">
    <Label value="D00" background="#2E86DE"/>
    <Label value="D10" background="#f39c12"/>
    <Label value="D20" background="#9b59b6"/>
    <Label value="D40" background="#e74c3c"/>
  </RectangleLabels>
</View>
```
3. Annotate; **Export → Pascal VOC** (or YOLO). Place XMLs in `data/annotations/`.

### Quality control
- Double-check a random ~10% sample; reconcile disagreements.
- Keep a `labels_readme.md` documenting your decisions.

## 7. Convert + fine-tune

```bash
# Put VOC XMLs in data/annotations/, images in data/local_images/
python convert_dataset.py --raw data/local_images ...   # see dataset docs
# or convert your annotated export root directly:
python convert_dataset.py --raw path/to/your_annotated_export --out data/splits

# Fine-tune the public baseline on public + local data (honest, separate run):
python train.py --data data/splits/data.yaml --epochs 50 --name roadguard_nepal
python evaluate.py --model models/trained/best.pt --name nepal_finetuned --record
```

Record a **separate experiment** so the Model Performance page can compare
**public baseline** vs **public + Nepal-local fine-tuned** with *real* metrics.
Keep your local dataset **outside GitHub** (`.gitignore` already excludes
`data/local_images/`, `data/annotations/`, `data/raw/`).
