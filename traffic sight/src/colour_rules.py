"""Business rule mapping a car's classified colour to a bounding-box colour.

Kept as its own tiny, dependency-free module (per PRD.md, Architecture) so the
red/blue rule is unit-testable in complete isolation from any ML/CV code.
"""
from __future__ import annotations

# BGR tuples (OpenCV drawing convention).
RED: tuple[int, int, int] = (0, 0, 255)
BLUE: tuple[int, int, int] = (255, 0, 0)


def box_colour_for(car_colour: str) -> tuple[int, int, int]:
    """Return the BGR box colour to draw for a given classified car colour.

    Spec (PRD.md FR-4 / AC-5 / AC-6) — deliberately inverted from the
    "obvious" choice:
        - "blue" cars  -> RED box
        - every other colour -> BLUE box

    Args:
        car_colour: a colour label as returned by
            ``colour_classifier.classify_car_colour`` (e.g. "blue", "white").
            Matching is case-insensitive and whitespace-tolerant.

    Returns:
        A ``(B, G, R)`` tuple ready to pass to ``cv2.rectangle``.
    """
    normalised = car_colour.strip().lower()
    if normalised == "blue":
        return RED
    return BLUE
