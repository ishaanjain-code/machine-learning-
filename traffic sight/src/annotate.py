"""Draws detection results onto an image.

Kept separate from detection and classification (PRD.md §8 Architecture) so
the drawing logic is testable on its own with plain arrays — no model or
detector needed.
"""
from __future__ import annotations

from typing import TypedDict

import cv2
import numpy as np

PERSON_BOX_COLOUR: tuple[int, int, int] = (0, 200, 0)  # green, BGR
OTHER_VEHICLE_BOX_COLOUR: tuple[int, int, int] = (0, 165, 255)  # orange, BGR
TEXT_COLOUR: tuple[int, int, int] = (255, 255, 255)
BOX_THICKNESS = 2


class AnnotatedCar(TypedDict):
    box: tuple[int, int, int, int]
    colour_label: str
    box_colour: tuple[int, int, int]


def draw_detections(
    image_bgr: np.ndarray,
    annotated_cars: list[AnnotatedCar],
    person_boxes: list[tuple[int, int, int, int]],
    other_vehicle_boxes: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Return a copy of ``image_bgr`` with all detections drawn on it.

    Args:
        image_bgr: the original image (not modified in place).
        annotated_cars: one entry per detected car, already carrying the
            colour label (from the classifier) and the box colour to use
            (from ``colour_rules.box_colour_for``).
        person_boxes: bounding boxes for every detected person.
        other_vehicle_boxes: bounding boxes for detected trucks/buses/
            motorcycles, drawn in a neutral colour so the scene looks
            complete without being folded into the car colour-count.
    """
    out = image_bgr.copy()

    for car in annotated_cars:
        x1, y1, x2, y2 = car["box"]
        colour = car["box_colour"]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, BOX_THICKNESS)
        _put_label(out, car["colour_label"], x1, y1, colour)

    for (x1, y1, x2, y2) in person_boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), PERSON_BOX_COLOUR, BOX_THICKNESS)
        _put_label(out, "person", x1, y1, PERSON_BOX_COLOUR)

    for (x1, y1, x2, y2) in other_vehicle_boxes or []:
        cv2.rectangle(out, (x1, y1), (x2, y2), OTHER_VEHICLE_BOX_COLOUR, BOX_THICKNESS)

    return out


def _put_label(
    image: np.ndarray, text: str, x: int, y: int, box_colour: tuple[int, int, int]
) -> None:
    """Draw a small filled label above a box, matching the box's colour."""
    origin = (x, max(y - 6, 12))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(
        image,
        (origin[0], origin[1] - th - 4),
        (origin[0] + tw + 4, origin[1] + 2),
        box_colour,
        cv2.FILLED,
    )
    cv2.putText(
        image, text, (origin[0] + 2, origin[1] - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOUR, 1, cv2.LINE_AA,
    )
