# ==========================================================
# test_units.py : kitchen measures and the drop calculator
# ----------------------------------------------------------
# Defines:
#   - tests for eighth measures, cup words and a carrier amount of 0 or less
# Reads data/ only; no API key needed.
# ==========================================================
import pytest

from supemi.dilution import dilute, limit_for
from supemi.library import load_library
from supemi.schemas import Measure
from supemi.units import format_amount, format_count, spoons


def test_eighth_teaspoon():
    assert spoons(0.125) == "1/8"


def test_third_cup_counts():
    assert format_count(1, "cups", Measure(amount=1 / 3, unit="cups")) == "3 third cups"


def test_cup_measure_must_exist():
    with pytest.raises(ValueError):
        Measure(amount=0.75, unit="cups")


@pytest.mark.parametrize("amount", [0, -5, float("nan"), float("inf"), "", None, True],
                         ids=["0 tsp", "-5 tsp", "not a number", "infinity", "blank", "None", "True"])
def test_carrier_must_be_positive(amount):
    with pytest.raises(ValueError):
        dilute(load_library().entries["rosemary_eo"], amount, "tsp")


def test_spoons_round_to_kitchen_fractions():
    assert spoons(0.6) == "2/3"
    assert format_amount(3, "ml") == "3 ml (about 2/3 tsp)"


def test_cups_plural():
    assert format_amount(480, "ml") == "480 ml (about 2 cups)"
    assert format_amount(120, "ml") == "120 ml (about 1/2 cup)"


def test_unknown_use_fails():
    with pytest.raises(ValueError):
        limit_for(load_library().entries["rosemary_eo"], "spray")
