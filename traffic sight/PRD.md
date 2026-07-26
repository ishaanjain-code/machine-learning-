# Product Requirements Document
## Traffic Vehicle Colour & People Counter ("TrafficSight")

| | |
|---|---|
| **Version** | 1.0 |
| **Status** | Ready for build |
| **Date** | July 15, 2026 |
| **Build agent** | Claude Code (Sonnet 5) |
| **Author** | *[your name]* |

### Contents
1. [Assumptions](#1-assumptions)
2. [Background & Motivation](#2-background--motivation)
3. [Goals](#3-goals)
4. [Non-Goals / Out of Scope](#4-non-goals--out-of-scope)
5. [Users](#5-users)
6. [Functional Requirements](#6-functional-requirements)
7. [Non-Functional Requirements](#7-non-functional-requirements)
8. [System Architecture](#8-system-architecture)
9. [Data & Models](#9-data--models)
10. [UI/UX Specification](#10-uiux-specification)
11. [Acceptance Criteria (Definition of Done)](#11-acceptance-criteria-definition-of-done)
12. [Milestones](#12-milestones)
13. [Deliverables / Repo Structure](#13-deliverables--repo-structure)
14. [Risks & Mitigations](#14-risks--mitigations)
15. [Résumé / CV Value](#15-résumé--cv-value)
16. [Future Enhancements](#16-future-enhancements)

---

## 1. Assumptions

The original brief leaves a few implementation choices open. These defaults were picked so the project is buildable in one focused agentic session **and** genuinely portfolio-worthy. This PRD is the contract — if you want a different choice, just tell Claude Code to override the relevant assumption before it starts.

1. **GUI framework: Streamlit.** Fast to build correctly, gives a clean upload-and-preview experience for free, and can be deployed to a free public URL later (nice for a CV link). A desktop-native alternative (PyQt/Tkinter) is a valid substitute if you prefer a "real app" feel — swap it in FR-1/FR-8/§10 and the UI section accordingly.
2. **Primary input: static images** (upload or bundled sample gallery), matching the brief's "preview of input images." Video/webcam support is included as a stretch goal (FR-10), not required for the core build.
3. **Detection backbone:** a pretrained Ultralytics YOLO model (installed via `pip install ultralytics`, latest stable release — don't pin an exact version, let pip resolve it) used for both vehicle and person detection, since it already ships COCO classes for `car`, `truck`, `bus`, `motorcycle`, and `person`.
4. **Colour classification:** an unsupervised dominant-colour approach (HSV + k-means clustering + nearest-named-colour mapping) is the required MVP — it needs no external labelled dataset, so the build never depends on flaky downloads. A supervised classifier trained on a public vehicle-colour dataset (e.g. Kaggle's "Vehicle Colour Recognition" dataset — verify it's still available before relying on it) is an optional stretch goal, not a blocker.
5. **"Car" scope:** the red/blue box rule applies to COCO class `car` only by default. Trucks/buses/motorcycles are still detected and shown (so the scene looks complete) but are labelled separately and not folded into the car colour-count. Flag this to Claude Code if you'd rather group all vehicle classes together.
6. **Build environment:** your own machine (or a VM/container you control) with normal internet access — `pip install` and the first YOLO run both need to fetch things once.
7. **"People" = anonymous headcount only.** No face recognition, no identity tracking, no re-identification across frames — counting presence only, both for scope and for privacy.

---

## 2. Background & Motivation

Traffic-monitoring computer vision (vehicle detection, classification, counting) is a well-established applied-ML problem that touches object detection, classical image processing, and product/UI thinking — a good breadth for a CV/portfolio piece. This PRD scopes a version that is achievable solo, runnable on a laptop without a GPU, and demonstrably meets a written spec (which also makes it a good demonstration of *working with an AI coding agent against a spec*, itself an increasingly relevant skill to show employers).

## 3. Goals

- Detect every car and every person in an input traffic image.
- Classify each car's dominant exterior colour.
- Draw a **red** box around **blue** cars and a **blue** box around every **other-coloured** car (per the original spec, this mapping is intentionally inverted from the "obvious" choice).
- Show live counts: total cars (with a colour breakdown) and total people (including zero).
- Present all of this through a real, usable GUI with an input-image preview.
- Ship with automated tests and a README good enough to put in a public repo.

## 4. Non-Goals / Out of Scope

- License-plate recognition / OCR.
- Face recognition or any per-person identification — headcount only.
- Multi-frame vehicle tracking / de-duplication (a real "count unique cars crossing a signal over time" system) — listed as a future enhancement, not required now.
- Integration with real traffic-signal hardware or control systems.
- Multi-camera fusion or any production/at-scale deployment concerns.

## 5. Users

- **Primary:** you, as the developer, and anyone reviewing your CV/portfolio (recruiter, interviewer) who opens the repo or a live demo link.
- **Secondary:** a casual end user who just wants to drop in a photo and see cars/people counted.

## 6. Functional Requirements

| ID | Requirement |
|---|---|
| FR-1 | Accept one or more input images via GUI upload, or let the user pick from a small bundled sample gallery. |
| FR-2 | Detect all vehicles and all people present in each image. |
| FR-3 | For each detected car, classify its dominant exterior colour into one of a fixed named-colour set. |
| FR-4 | Draw a bounding box on every detected car: **RED** if its colour is blue, **BLUE** for every other colour. |
| FR-5 | Draw a visually distinct box (e.g. green) around every detected person, so it's clear what's being counted. |
| FR-6 | Display a live "Total Cars" count plus a per-colour breakdown (e.g. 2 white, 1 blue, 1 black). |
| FR-7 | Display a "People" count at all times, including when it is zero. |
| FR-8 | Show the original input image and the annotated output image (side-by-side or toggle). |
| FR-9 | Let the user download the annotated image and a CSV/JSON log of the detections. |
| FR-10 *(stretch)* | Accept a short video clip or webcam feed and run the same pipeline frame-by-frame. |

## 7. Non-Functional Requirements

| Category | Requirement |
|---|---|
| Performance | Process a typical 720p–1080p photo in well under ~5 seconds on a CPU-only laptop; use GPU automatically if available. |
| Portability | Runs on Windows/macOS/Linux with Python 3.10+. |
| Reliability | No crash on malformed/non-image input — a clear on-screen error instead. |
| Maintainability | Modular code (detector / classifier / rules / annotator / pipeline kept separate), docstrings, type hints throughout. |
| Reproducibility | `requirements.txt` covers every dependency; a clean machine can go from clone to running app by following the README. |
| Usability | A first-time user gets from clone to seeing an annotated result in under 5 minutes. |

## 8. System Architecture

```mermaid
flowchart LR
    A[Input Image] --> B[YOLO Detector]
    B --> C{Detected class?}
    C -->|car| D[Crop centre region]
    C -->|truck/bus/motorcycle| E2[Draw neutral box + tally separately]
    C -->|person| E[Draw person box + tally]
    D --> F[Colour Classifier<br/>HSV + k-means + nearest-colour]
    F --> G{Colour == blue?}
    G -->|yes| H[Draw RED box]
    G -->|no| I[Draw BLUE box]
    H --> J[Annotated Image + Counts]
    I --> J
    E --> J
    E2 --> J
    J --> K[Streamlit GUI]
```

Suggested module split:

- `detector.py` — thin wrapper around Ultralytics YOLO; returns boxes + class + confidence.
- `colour_classifier.py` — pure function: image crop → colour label (+ dominant RGB/HSV value). No GUI or detection code in here, so it's trivially unit-testable.
- `colour_rules.py` — pure function: colour label → box-draw colour. Deliberately separated from the classifier so the red/blue rule can be unit-tested in complete isolation from the ML model.
- `annotate.py` — draws boxes, labels, and the running counts onto the image.
- `pipeline.py` — orchestrates detector → classifier → rules → annotate for one image, and exposes a batch/folder mode.
- `app.py` — Streamlit GUI that calls `pipeline.py`.

## 9. Data & Models

- **Detector weights:** pretrained COCO weights shipped by Ultralytics, auto-downloaded on first run by the `ultralytics` package — no manual dataset work needed for detection.
- **Colour classifier (MVP):** no dataset required. Approach: crop the box → shrink toward the centre (to reduce road/background contamination) → convert to HSV → k-means to find the dominant colour cluster → map its centroid to the nearest bucket in a fixed palette. Starting palette (OpenCV HSV convention, H in 0–179 — tune by eye once real samples exist):

  | Bucket | Approx. Hue | Notes |
  |---|---|---|
  | Red | 0–10 or 170–179 | wraps around 0 |
  | Orange | 11–20 | |
  | Yellow | 21–33 | |
  | Green | 34–85 | |
  | **Blue** | 86–130 | triggers the RED box rule |
  | Purple | 131–150 | |
  | White | any hue, V>200, S<30 | |
  | Black | any hue, V<50 | |
  | Silver/Grey | any hue, S<30, 50≤V≤200 | |

- **Colour classifier (stretch goal):** if time/data allow, replace the clustering approach with a small supervised classifier (transfer learning, e.g. MobileNetV2) trained on a public vehicle-colour dataset. Treat this as optional polish — it must not block the MVP acceptance criteria in §11.
- **Sample images:** the repo needs a small `sample_images/` set with real traffic photos (varied car colours, at least a couple with pedestrians) to demonstrate the full pipeline end-to-end, plus a synthetic solid-colour set (generated in code, not downloaded) used purely for automated unit tests. See §13 for exactly what each is for.

## 10. UI/UX Specification

**Sidebar:**
- Image uploader (multi-file) + a "use a sample image" picker.
- Confidence-threshold slider for detection.
- Run / re-run button.

**Main panel:**
- Original vs. annotated image, shown side-by-side (or via a toggle).
- Metric cards: **Total Cars**, per-colour mini breakdown, **People**.
- A small results table/gallery when multiple images are processed in one batch.
- Download button for the annotated image and a CSV/JSON detections log.

## 11. Acceptance Criteria (Definition of Done)

These are written to be objectively checkable — Claude Code should be able to demonstrate each one with real command output, not a claim.

| ID | Acceptance Criterion | How it's verified |
|---|---|---|
| AC-1 | Clean install | `pip install -r requirements.txt` exits 0 in a fresh Python 3.10+ venv |
| AC-2 | Clean launch | `streamlit run app.py` starts with no unhandled exceptions |
| AC-3 | Input preview | The original image is shown in the GUI before processing |
| AC-4 | Vehicle count | One box per detected car; "Total Cars" metric equals that box count |
| AC-5 | Blue-car rule | Every car classified as blue → **RED** box |
| AC-6 | Other-car rule | Every car classified as non-blue → **BLUE** box |
| AC-7 | People count always shown | "People" metric is always displayed (including 0) and matches person detections |
| AC-8 | Automated tests pass | `pytest -q` exits 0 — covering the colour classifier, the colour→box rule, and one full-pipeline integration test |
| AC-9 | Sample gallery runs end-to-end | Every file in `sample_images/` processes without crashing and produces an annotated output |
| AC-10 | Graceful error handling | A non-image or corrupted upload shows a friendly in-GUI message, not a crash |
| AC-11 | Documentation | `README.md` covers install, run command, architecture summary, and known limitations |
| AC-12 | Code quality | `ruff check .` (or `flake8`) is clean; public functions/classes have docstrings and type hints |

## 12. Milestones

| Milestone | Covers |
|---|---|
| M0 — Scaffold | Repo structure, venv, `requirements.txt` |
| M1 — Core pipeline | Detector + classifier + rules + annotator, with unit tests green |
| M2 — Sample data | Real sample images sourced/added + integration test green |
| M3 — GUI | Full Streamlit app wired to the pipeline |
| M4 — Self-review & polish | Every AC re-verified with evidence, docs written, final report produced |

## 13. Deliverables / Repo Structure

```
traffic-sight/
├── app.py                      # Streamlit GUI entry point
├── requirements.txt
├── README.md
├── PRD.md
├── FINAL_REPORT.md             # produced at the end of the build
├── src/
│   ├── __init__.py
│   ├── detector.py              # YOLO wrapper: detect cars/trucks/buses/motorcycles/people
│   ├── colour_classifier.py     # crop -> colour label
│   ├── colour_rules.py          # colour label -> box colour (red/blue)
│   ├── annotate.py              # draws boxes + labels + counts on the image
│   └── pipeline.py              # ties detector + classifier + rules + annotate together
├── sample_images/
│   ├── SOURCES.md                # source URL + licence for every real photo used
│   └── *.jpg                     # real traffic photos (see §9)
├── tests/
│   ├── test_colour_classifier.py # uses synthetic solid-colour crops, not real photos
│   ├── test_colour_rules.py
│   └── test_pipeline_integration.py
└── outputs/                     # annotated results + CSV logs get written here
```

## 14. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| No GPU on the build/demo machine → slow inference | Default to the smallest YOLO variant (nano/small); document expected CPU latency |
| Ambiguous colours (silver vs. grey vs. white under glare) | Fixed palette + nearest-colour mapping; document known confusions as a limitation |
| No internet access when Claude Code runs → can't fetch weights or sample photos | Degrade gracefully: synthetic test set still works for AC-8; ask the end user to supply their own photos for AC-9 if needed (see §13) |
| Loose bounding boxes pick up road/background colour | Sample colour from the centre crop of the box, not the full box |
| Build loop runs too long / burns tokens | Turn cap on the `/goal` condition, with a documented fallback report if the cap is hit before every AC passes |

## 15. Résumé / CV Value

A few draft bullets once it's built (edit to taste):

- *Built an end-to-end computer-vision pipeline (YOLO object detection + HSV/k-means colour clustering) with a Streamlit GUI, an automated pytest suite, and a documented PRD-driven acceptance-test process.*
- *Designed a rule-based traffic analytics tool that detects vehicles and pedestrians, classifies vehicle colour, and reports live counts through an interactive dashboard.*
- *Practiced spec-driven development: authored a formal PRD with objectively testable acceptance criteria and used it to drive and verify an AI-assisted build — demonstrating both applied ML and modern AI-augmented engineering workflow skills.*

Push the finished repo to GitHub with a clean README (a short demo GIF helps a lot), and consider deploying the Streamlit app to a free hosted URL so a recruiter can click and try it live instead of just reading code.

## 16. Future Enhancements

- Multi-frame vehicle tracking (e.g. ByteTrack) to avoid re-counting the same car across video frames.
- Supervised colour classifier trained on a labelled vehicle-colour dataset for higher accuracy than clustering.
- Live webcam / RTSP stream support (builds on FR-10).
- A small analytics view (counts over time, colour distribution charts) if extended to video.
