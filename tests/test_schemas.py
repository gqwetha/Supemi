# ==========================================================
# test_schemas.py : the card and recipe rules reject bad data
# ----------------------------------------------------------
# Defines:
#   - tests for cited sources, dilution limits, people studies, units and the kit
# Placeholder data only; no API key needed.
# ==========================================================
import pytest
from pydantic import ValidationError

from supemi.schemas import Claim, Entry, HairProfile, Recipe

SRC = {"source_id": "s1", "used_for": ["safety"], "passages": ["placeholder quote"]}
RULES = {"routine_steps": ["scalp_care"], "max_per_week": 7, "minutes": 5, "source_ids": ["s1"]}


def card(**over):
    base = {"id": "test_oil", "common_names": ["Test oil"], "botanical_name": "Testus oleum",
            "ingredient_type": "essential_oil", "preparation": ["Mix into a carrier oil."],
            "rules": RULES, "cautions": {}, "sources": [SRC],
            "dilution": {"leave_on_pct": 5, "source_id": "s1"}}
    base.update(over)
    return Entry(**base)


def recipe(ingredients, equipment=("measuring_spoons",), **over):
    base = {"id": "r1", "name": "Test", "routine_steps": ["scalp_care"], "ingredients": ingredients,
            "equipment": list(equipment), "method": ["Mix."], "prep_minutes": 0, "use_minutes": 5,
            "shelf_life_days": 0, "storage": "Mix just before use.", "max_per_week": 1,
            "amount_basis": "community_practice"}
    base.update(over)
    return Recipe(**base)


OIL_BLEND = [{"entry_id": "jojoba", "label": "jojoba", "amount": 2, "unit": "tbsp"},
             {"entry_id": "test_oil", "label": "test_oil", "amount": 3, "unit": "drops"}]


def test_valid_card():
    assert card().id == "test_oil"


@pytest.mark.parametrize("over", [
    {"dilution": {"leave_on_pct": 5, "source_id": "missing"}},
    {"rules": {**RULES, "source_ids": ["missing"]}},
    {"claims": [{"finding": "x", "evidence": "lab_or_animal_only", "source_id": "missing"}]},
], ids=["dilution source", "frequency source", "claim source"])
def test_unlisted_source_fails(over):
    with pytest.raises(ValidationError):
        card(**over)


def test_source_needs_a_passage():
    with pytest.raises(ValidationError):
        card(sources=[{**SRC, "passages": []}])


def test_frequency_needs_a_source():
    with pytest.raises(ValidationError):
        card(rules={**RULES, "source_ids": []})


def test_essential_oil_needs_dilution():
    with pytest.raises(ValidationError):
        card(dilution=None)


def test_days_in_a_row_must_be_positive():
    with pytest.raises(ValidationError):
        card(rules={**RULES, "max_days_in_a_row": 0})


def test_blank_passage_fails():
    with pytest.raises(ValidationError):
        card(sources=[{**SRC, "passages": ["   "]}])


def test_carrier_oil_takes_no_dilution():
    with pytest.raises(ValidationError):
        card(ingredient_type="carrier_oil")


def test_people_study_names_population():
    with pytest.raises(ValidationError):
        Claim(finding="x", evidence="studied_in_people", source_id="s1")
    assert Claim(finding="x", evidence="studied_in_people", population="100 men", source_id="s1")


def test_oil_blend_passes():
    assert recipe(OIL_BLEND)


@pytest.mark.parametrize("ingredients,equipment", [
    ([{"entry_id": "water", "label": "water", "amount": 1, "unit": "cups"},
      {"entry_id": "test_oil", "label": "test_oil", "amount": 3, "unit": "drops"}], ("measuring_cup",)),
    (OIL_BLEND, ("spray_bottle",)),
    ([{"entry_id": "jojoba", "label": "jojoba", "amount": 1, "unit": "cups"},
      {"entry_id": "test_oil", "label": "test_oil", "amount": 3, "unit": "drops"}], ("measuring_cup",)),
    ([{"entry_id": "aloe", "label": "aloe gel", "amount": 2, "unit": "tbsp"},
      {"entry_id": "test_oil", "label": "test_oil", "amount": 3, "unit": "drops"}], ("measuring_spoons",)),
], ids=["oil in water", "spray bottle", "carrier in cups", "oil in aloe gel"])
def test_bad_essential_oil_recipes_fail(ingredients, equipment):
    with pytest.raises(ValidationError):
        recipe(ingredients, equipment)


def test_tool_outside_kit_fails():
    with pytest.raises(ValidationError):
        recipe([{"entry_id": "water", "label": "water", "amount": 1, "unit": "cups"}], ("blender",))


def test_grams_fail():
    with pytest.raises(ValidationError):
        recipe([{"entry_id": "water", "label": "water", "amount": 100, "unit": "g"}])


def test_sourced_amounts_need_a_source():
    with pytest.raises(ValidationError):
        recipe(OIL_BLEND, amount_basis="sourced")
    assert recipe(OIL_BLEND, amount_basis="sourced", source_ids=["s1"])


def test_profile_leaves_unasked_questions_unset():
    p = HairProfile(adult_confirmed=True)
    assert p.pregnant is None and p.allergies is None
