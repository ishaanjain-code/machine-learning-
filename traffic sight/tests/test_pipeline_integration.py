"""Integration tests for the full pipeline (PRD.md AC-8, AC-9).

Two layers, on purpose:
  1. `test_pipeline_with_stub_detector` — fast and fully deterministic. It
     injects a fake detector with hard-coded detections, so it verifies the
     *wiring* (crop -> classify -> colour rule -> draw -> count) without
     needing the ML model, network access, or a GPU.
  2. `test_pipeline_on_real_sample_image` — uses the real YOLO detector
     against a bundled real photo (see sample_images/SOURCES.md). It skips
     itself (rather than failing) if the model can't be loaded, so this
     suite still passes in a network-restricted environment.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detector import Detection, VehicleAndPersonDetector
from src.pipeline import run_pipeline

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_images"


class StubDetector:
    """A fake detector that returns pre-baked detections, for fast tests."""

    def __init__(self, detections: list[Detection]):
        self._detections = detections

    def detect(self, image_bgr):
        return self._detections


def make_test_image(width=300, height=200) -> np.ndarray:
    """A plain grey canvas standing in for a photo."""
    return np.full((height, width, 3), 180, dtype=np.uint8)


def paint_box(image: np.ndarray, box: tuple[int, int, int, int], bgr: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = bgr


def test_pipeline_with_stub_detector():
    image = make_test_image()

    blue_car_box = (10, 10, 80, 60)
    white_car_box = (100, 10, 170, 60)
    person_box = (200, 20, 230, 120)

    paint_box(image, blue_car_box, (255, 0, 0))    # BGR blue
    paint_box(image, white_car_box, (255, 255, 255))
    paint_box(image, person_box, (100, 100, 100))

    stub = StubDetector([
        Detection(label="car", conf=0.9, box=blue_car_box),
        Detection(label="car", conf=0.9, box=white_car_box),
        Detection(label="person", conf=0.9, box=person_box),
    ])

    result = run_pipeline(image, stub)

    assert result.total_cars == 2
    assert result.total_people == 1
    assert result.colour_breakdown.get("blue") == 1
    assert result.colour_breakdown.get("white") == 1
    assert result.annotated_image.shape == image.shape

    # Spot-check that a RED pixel exists somewhere inside the blue car's box
    # (AC-5) and a BLUE pixel exists inside the white car's box (AC-6).
    x1, y1, x2, y2 = blue_car_box
    border = result.annotated_image[y1:y1 + 2, x1:x2]
    assert any((px == [0, 0, 255]).all() for row in border for px in row), \
        "expected a RED box drawn on the blue car"

    x1, y1, x2, y2 = white_car_box
    border = result.annotated_image[y1:y1 + 2, x1:x2]
    assert any((px == [255, 0, 0]).all() for row in border for px in row), \
        "expected a BLUE box drawn on the white car"


def test_pipeline_reports_zero_people_explicitly():
    image = make_test_image()
    stub = StubDetector([Detection(label="car", conf=0.9, box=(10, 10, 80, 60))])
    result = run_pipeline(image, stub)
    assert result.total_people == 0  # AC-7: shown as 0, not omitted


def test_pipeline_on_real_sample_image():
    sample = SAMPLE_DIR / "traffic_01_street_parking.jpg"
    if not sample.exists():
        pytest.skip(f"sample image not found: {sample}")

    try:
        detector = VehicleAndPersonDetector(conf=0.35)
    except Exception as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"could not load the real detector (likely no network): {exc}")

    image = cv2.imread(str(sample))
    assert image is not None, f"failed to read {sample}"

    result = run_pipeline(image, detector)

    # Regression-style expectation, confirmed by manually inspecting this
    # specific bundled photo: it contains a real parked car.
    assert result.total_cars >= 1
    assert result.annotated_image.shape == image.shape
