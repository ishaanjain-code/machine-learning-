"""Dominant-colour classification for a cropped car image.

Approach (PRD.md §9 Data & Models — MVP, no external dataset required):
    1. Shrink the crop toward its centre, to reduce road/background/shadow
       contamination that tends to sit near the edges of a detection box.
    2. Convert to HSV and run k-means to find the dominant colour cluster.
    3. Map that dominant HSV value to the nearest bucket in a fixed named
       palette using simple, documented thresholds.

This is intentionally classical/unsupervised (no training data needed), so
the project never depends on a flaky external download just to classify
colour. A supervised classifier is listed in PRD.md as an optional stretch
goal and can replace `classify_car_colour`'s internals later without
touching any of its callers.
"""
from __future__ import annotations

import cv2
import numpy as np

# Palette buckets, in the same terms as PRD.md's Data & Models table.
# Hue is OpenCV convention: 0-179.
PALETTE = (
    "red", "orange", "yellow", "green", "blue", "purple",
    "white", "black", "silver",
)


def _bucket_for_hsv(h: float, s: float, v: float) -> str:
    """Map a single HSV pixel (H: 0-179, S/V: 0-255) to a named colour bucket."""
    if v < 50:
        return "black"
    if s < 30:
        return "white" if v > 200 else "silver"
    if h < 11 or h >= 170:
        return "red"
    if h < 21:
        return "orange"
    if h < 34:
        return "yellow"
    if h < 86:
        return "green"
    if h < 131:
        return "blue"
    return "purple"


def _dominant_bgr(crop_bgr: np.ndarray, k: int = 3) -> tuple[int, int, int]:
    """Find the dominant BGR colour in a crop via k-means clustering."""
    pixels = crop_bgr.reshape(-1, 3).astype(np.float32)
    k_eff = max(1, min(k, len(pixels)))

    if k_eff == 1:
        mean = pixels.mean(axis=0)
        return tuple(int(c) for c in mean)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k_eff, None, criteria, attempts=5, flags=cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten(), minlength=k_eff)
    dominant = centers[int(np.argmax(counts))]
    return tuple(int(c) for c in dominant)


def classify_car_colour(crop_bgr: np.ndarray, k: int = 3) -> tuple[str, tuple[int, int, int]]:
    """Classify the dominant exterior colour of a cropped car image.

    Args:
        crop_bgr: a BGR ``numpy`` array (as produced by OpenCV) containing
            just the car's bounding-box region.
        k: number of k-means clusters to consider when finding the
            dominant colour. 3 works well in practice for typical car
            crops (body colour, glass/shadow, background sliver).

    Returns:
        ``(label, dominant_bgr)`` where ``label`` is one of ``PALETTE`` and
        ``dominant_bgr`` is the ``(B, G, R)`` value that produced it (handy
        for debugging/inspection, e.g. in tests or a debug UI panel).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return "unknown", (0, 0, 0)

    height, width = crop_bgr.shape[:2]
    y0, y1 = int(height * 0.2), max(int(height * 0.8), 1)
    x0, x1 = int(width * 0.2), max(int(width * 0.8), 1)
    center = crop_bgr[y0:y1, x0:x1]
    if center.size == 0:
        center = crop_bgr

    dominant_bgr = _dominant_bgr(center, k=k)
    b, g, r = dominant_bgr
    hsv_pixel = cv2.cvtColor(
        np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV
    )[0][0]
    label = _bucket_for_hsv(float(hsv_pixel[0]), float(hsv_pixel[1]), float(hsv_pixel[2]))
    return label, dominant_bgr
