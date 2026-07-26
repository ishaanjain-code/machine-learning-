"""Unit tests for the dominant-colour classifier (PRD.md AC-8).

Uses SYNTHETIC solid-colour crops generated in-code (not real photos), so
these tests are fast, deterministic, and need no external data or network
access — see PRD.md §13, tests/ description.
"""
import numpy as np
import pytest

from src.colour_classifier import classify_car_colour


def solid_crop(bgr: tuple[int, int, int], size: int = 60) -> np.ndarray:
    """A synthetic size x size x 3 crop of one solid BGR colour."""
    return np.tile(np.array(bgr, dtype=np.uint8), (size, size, 1))


@pytest.mark.parametrize(
    "bgr,expected_label",
    [
        ((255, 0, 0), "blue"),        # pure blue in BGR
        ((0, 0, 255), "red"),         # pure red in BGR
        ((0, 255, 0), "green"),       # pure green in BGR
        ((0, 255, 255), "yellow"),    # BGR yellow = B0 G255 R255
        ((255, 255, 255), "white"),
        ((0, 0, 0), "black"),
        ((128, 128, 128), "silver"),  # mid-grey
    ],
)
def test_solid_colour_crops_classify_correctly(bgr, expected_label):
    label, _ = classify_car_colour(solid_crop(bgr))
    assert label == expected_label


def test_empty_crop_returns_unknown_without_crashing():
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    label, dominant = classify_car_colour(empty)
    assert label == "unknown"
    assert dominant == (0, 0, 0)


def test_tiny_one_pixel_crop_does_not_crash():
    tiny = np.array([[[255, 0, 0]]], dtype=np.uint8)  # 1x1 blue pixel
    label, _ = classify_car_colour(tiny)
    assert label == "blue"
