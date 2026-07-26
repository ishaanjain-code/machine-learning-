"""Generate an illustrative synthetic image demonstrating the blue-car ->
red-box rule (PRD.md AC-5).

This is NOT a real photo and is NOT run through the YOLO detector — plain
drawn rectangles don't look like cars to a real object detector. It exists
purely to make the (deliberately inverted) colour rule visually obvious in
the README/sample gallery, since neither of the two real sample photos in
this repo happens to contain a blue car. The rule itself is verified for
real by tests/test_colour_rules.py and tests/test_colour_classifier.py.

Run with:  python3 scripts/generate_synthetic_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.annotate import draw_detections
from src.colour_classifier import classify_car_colour
from src.colour_rules import box_colour_for

SAMPLE_IMAGES_DIR = Path(__file__).resolve().parent.parent / "sample_images"
OUTPUT_PATH = SAMPLE_IMAGES_DIR / "synthetic_blue_car_rule_demo.png"

CARS = [
    {"box": (30, 120, 160, 210), "bgr": (255, 60, 20)},     # a blue car
    {"box": (190, 120, 320, 210), "bgr": (30, 30, 200)},    # a red car
    {"box": (350, 120, 480, 210), "bgr": (235, 235, 235)},  # a white car
]


def build_scene() -> np.ndarray:
    canvas = np.full((300, 500, 3), (90, 90, 90), dtype=np.uint8)  # road-grey background
    cv2.rectangle(canvas, (0, 220), (500, 300), (60, 60, 60), -1)  # darker 'road' strip
    return canvas


def main() -> None:
    canvas = build_scene()
    annotated_cars = []

    for car in CARS:
        x1, y1, x2, y2 = car["box"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), car["bgr"], -1)
        crop = canvas[y1:y2, x1:x2]
        label, _ = classify_car_colour(crop)
        annotated_cars.append({
            "box": car["box"],
            "colour_label": label,
            "box_colour": box_colour_for(label),
        })
        print(f"{car['bgr']} (BGR) -> classified as '{label}'")

    result = draw_detections(canvas, annotated_cars, person_boxes=[], other_vehicle_boxes=[])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_PATH), result)
    print(f"saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
