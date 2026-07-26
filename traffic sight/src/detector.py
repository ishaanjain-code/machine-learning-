"""Vehicle and person detection: a thin wrapper around a pretrained YOLO model.

Kept separate from colour classification and drawing (PRD.md §8 Architecture)
so it can be swapped, mocked, or upgraded independently.
"""
from __future__ import annotations

from dataclasses import dataclass

from ultralytics import YOLO

# COCO class names this project cares about.
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}
PERSON_CLASS = "person"

DEFAULT_MODEL = "yolov8n.pt"  # small, fast, auto-downloaded on first use


@dataclass(frozen=True)
class Detection:
    """A single detected object."""

    label: str  # raw COCO class name, e.g. "car", "person", "truck"
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 (pixels)


class VehicleAndPersonDetector:
    """Detects cars/trucks/buses/motorcycles and people in an image."""

    def __init__(self, model_name: str = DEFAULT_MODEL, conf: float = 0.35) -> None:
        self.model = YOLO(model_name)
        self.conf = conf

    def detect(self, image_bgr) -> list[Detection]:
        """Run detection on a single BGR image (as loaded by OpenCV).

        Returns only the classes this project cares about (see
        ``VEHICLE_CLASSES`` / ``PERSON_CLASS``) — everything else COCO can
        detect (dogs, chairs, traffic lights, ...) is ignored by design.
        """
        results = self.model.predict(image_bgr, conf=self.conf, verbose=False)
        names = self.model.names

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                label = names[int(boxes.cls[i])]
                if label not in VEHICLE_CLASSES and label != PERSON_CLASS:
                    continue
                x1, y1, x2, y2 = (int(v) for v in boxes.xyxy[i].tolist())
                conf = float(boxes.conf[i])
                detections.append(Detection(label=label, conf=conf, box=(x1, y1, x2, y2)))
        return detections
