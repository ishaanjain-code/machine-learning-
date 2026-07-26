"""Orchestrates detection, colour classification, the colour rule, and
annotation into one call per image (PRD.md §8 Architecture).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .annotate import draw_detections
from .colour_classifier import classify_car_colour
from .colour_rules import box_colour_for
from .detector import PERSON_CLASS, VehicleAndPersonDetector


@dataclass
class PipelineResult:
    annotated_image: np.ndarray
    total_cars: int
    colour_breakdown: dict[str, int] = field(default_factory=dict)
    total_people: int = 0
    other_vehicle_counts: dict[str, int] = field(default_factory=dict)


def run_pipeline(image_bgr: np.ndarray, detector: VehicleAndPersonDetector) -> PipelineResult:
    """Run the full car-colour / people-counting pipeline on one image.

    ``detector`` is injected (rather than constructed here) so tests and the
    GUI can share a single loaded model, and so a stub/fake detector can be
    swapped in for fast, deterministic unit tests that don't need the real
    ML model (see tests/test_pipeline_integration.py).
    """
    detections = detector.detect(image_bgr)

    annotated_cars = []
    colour_breakdown: dict[str, int] = {}
    other_vehicle_counts: dict[str, int] = {}
    person_boxes: list[tuple[int, int, int, int]] = []
    other_vehicle_boxes: list[tuple[int, int, int, int]] = []

    for det in detections:
        if det.label == "car":
            x1, y1, x2, y2 = det.box
            crop = image_bgr[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
            colour_label, _ = classify_car_colour(crop)
            colour_breakdown[colour_label] = colour_breakdown.get(colour_label, 0) + 1
            annotated_cars.append({
                "box": det.box,
                "colour_label": colour_label,
                "box_colour": box_colour_for(colour_label),
            })
        elif det.label == PERSON_CLASS:
            person_boxes.append(det.box)
        else:
            other_vehicle_counts[det.label] = other_vehicle_counts.get(det.label, 0) + 1
            other_vehicle_boxes.append(det.box)

    annotated_image = draw_detections(image_bgr, annotated_cars, person_boxes, other_vehicle_boxes)

    return PipelineResult(
        annotated_image=annotated_image,
        total_cars=len(annotated_cars),
        colour_breakdown=colour_breakdown,
        total_people=len(person_boxes),
        other_vehicle_counts=other_vehicle_counts,
    )
