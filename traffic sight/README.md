# 🚦 TrafficSight

Detects cars and people in a traffic photo, classifies each car's dominant
colour, and draws a **red** box around **blue** cars and a **blue** box
around every other colour — with live car/people counts in a Streamlit GUI.

Built from a formal spec (`PRD.md`) with an objective, testable Definition
of Done (`PRD.md` §11) — see `FINAL_REPORT.md` for the full compliance
evidence.

## What it looks like

| Input | Annotated output |
|---|---|
| A street photo with a parked car | Car boxed in **blue** (classified "silver"), labelled |
| An airport scene with a car, a bus, and a person | Car → blue box, bus → orange box, person → green box + count |

(See `outputs/annotated_*.jpg` for the real, generated results, and
`sample_images/synthetic_blue_car_rule_demo.png` for a quick illustration of
the blue→red rule specifically.)

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`), upload a
traffic photo (or pick a bundled sample from the sidebar), and click **Run
detection**. The first run downloads the pretrained YOLO weights
automatically (a few MB, needs internet once).

## Rules, at a glance

- Every detected **car** gets a bounding box:
  - classified colour **blue** → **RED** box
  - any other colour → **BLUE** box
- Every detected **person** gets a **green** box, and the People count is
  always shown (including `0`).
- Trucks/buses/motorcycles are shown in a neutral **orange** box (detected
  and displayed so the scene looks complete) but are **not** folded into
  the car colour-count — see `PRD.md` §4/§9 for the reasoning.

## Architecture

```
Input Image → YOLO detector (car/truck/bus/motorcycle/person)
            → for each car: crop → HSV + k-means colour classifier
            → colour label → red/blue box rule
            → draw boxes + labels → Streamlit GUI
```

| Module | Responsibility |
|---|---|
| `src/detector.py` | Thin wrapper around a pretrained Ultralytics YOLO model |
| `src/colour_classifier.py` | Crop → dominant colour label (HSV + k-means, no training data needed) |
| `src/colour_rules.py` | Colour label → box colour (the red/blue rule), isolated for easy unit testing |
| `src/annotate.py` | Draws boxes/labels onto the image |
| `src/pipeline.py` | Wires detector → classifier → rule → annotate → counts |
| `src/io_utils.py` | Robust image loading that never crashes on bad input |
| `app.py` | Streamlit GUI |

## Running the tests

```bash
pip install -r requirements.txt
pytest -q      # unit + integration tests
ruff check .   # lint
```

The test suite includes:
- Unit tests for the colour classifier, using **synthetic** solid-colour
  crops (no external dataset or network needed).
- Unit tests for the red/blue box rule, fully isolated from any ML code.
- Unit tests for graceful handling of corrupted/non-image input.
- An integration test using a stub detector (fast, deterministic).
- An integration test using the **real** YOLO detector against a bundled
  real sample photo — it skips itself gracefully if no network/model is
  available, rather than failing the whole suite.
- A headless, code-level GUI test (`streamlit.testing.v1.AppTest`) that
  drives `app.py` itself — selecting a sample image, clicking "Run
  detection", and checking the real UI output — so wiring bugs in the app
  layer are caught too, not just bugs in the underlying pipeline functions.

## Known limitations

- Colour classification is a classical clustering approach, not a trained
  classifier — it can be confused by unusual lighting, two-tone paint
  jobs, or heavy reflections/glare. See `PRD.md` §9 for the exact hue
  thresholds used, and §16 for a supervised-classifier upgrade path.
- Only two real sample photos ship with the repo (see
  `sample_images/SOURCES.md`); neither happens to contain a blue car, so
  the blue→red rule is demonstrated with a clearly-labelled synthetic
  illustration alongside real automated tests. Drop your own traffic
  photos into `sample_images/` (ideally including a blue car) for a fuller
  real-world demo.
- No multi-frame vehicle tracking — a car visible across several video
  frames would currently be recounted each frame (listed as a future
  enhancement in `PRD.md` §16).
- CPU inference on a very large batch of images will be slower than GPU;
  the smallest YOLO variant is used by default to keep this practical on a
  normal laptop.

## Credits

Sample photos are two standard COCO train2017 images, obtained via
Ultralytics' bundled tutorial sample pack — see
`sample_images/SOURCES.md` for full details and how to swap in your own.
