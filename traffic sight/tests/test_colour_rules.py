"""Unit tests for the red/blue box-colour rule (PRD.md AC-5, AC-6).

Deliberately has zero dependency on the ML model or OpenCV image data —
this rule must be correct on its own.
"""
from src.colour_rules import BLUE, RED, box_colour_for


def test_blue_car_gets_red_box():
    assert box_colour_for("blue") == RED


def test_non_blue_cars_get_blue_box():
    for colour in ["red", "white", "black", "green", "yellow", "silver", "purple", "orange"]:
        assert box_colour_for(colour) == BLUE, f"{colour} should map to BLUE"


def test_matching_is_case_and_whitespace_insensitive():
    assert box_colour_for("BLUE") == RED
    assert box_colour_for(" Blue ") == RED
    assert box_colour_for("bLuE") == RED


def test_red_and_blue_constants_are_distinct():
    assert RED != BLUE
