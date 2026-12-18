# ==========================================================
# test_library.py : the checks across cards, recipes and the source list
# ----------------------------------------------------------
# Defines:
#   - a test that the Wave 1 library loads clean
#   - 1 test per cross-file check, each on a broken copy of the library
# Reads data/ only; no API key needed.
# ==========================================================
import copy
import shutil
import tempfile
from pathlib import Path

import pytest

from supemi import config
from supemi.library import MAX_FRIDGE_DAYS, LibraryError, check_library, load_library


@pytest.fixture(scope="module")
def lib():
    return load_library()


def broken(lib, recipe_id, **over):
    """A copy of the library with 1 recipe changed."""
    bad = copy.deepcopy(lib)
    bad.recipes[recipe_id] = bad.recipes[recipe_id].model_copy(update=over)
    return check_library(bad)


def test_wave1_loads_clean(lib):
    assert (len(lib.entries), len(lib.recipes)) == (15, 15)
    assert check_library(lib) == []


def test_every_card_has_a_recipe(lib):
    used = {i.entry_id for r in lib.recipes.values() for i in r.ingredients}
    assert set(lib.entries) <= used


def test_card_source_missing_from_registry(lib):
    bad = copy.deepcopy(lib)
    del bad.sources["rice_cir_2006"]
    assert any("rice_cir_2006 is missing" in p for p in check_library(bad))


def test_recipe_source_missing_from_registry(lib):
    assert broken(lib, "fenugreek_rinse", source_ids=["no_such_source"])


def test_unknown_ingredient(lib):
    r = lib.recipes["shea_seal"]
    ing = [r.ingredients[0].model_copy(update={"entry_id": "no_such_entry"})]
    assert any("not in the library" in p for p in broken(lib, "shea_seal", ingredients=ing))


def test_drops_above_card_limit(lib):
    r = lib.recipes["peppermint_scalp_oil"]
    ing = [r.ingredients[0], r.ingredients[1].model_copy(update={"amount": 6})]   # 1 tsp at 5% allows 5
    assert any("above the card's limit" in p for p in broken(lib, "peppermint_scalp_oil", ingredients=ing))


def test_carrier_oil_in_drops(lib):
    r = lib.recipes["almond_seal"]
    ing = [r.ingredients[0].model_copy(update={"amount": 5, "unit": "drops"})]
    assert any("only essential oils" in p for p in broken(lib, "almond_seal", ingredients=ing))


def test_step_outside_the_cards(lib):
    assert any("not a routine step" in p for p in broken(lib, "shea_seal", routine_steps=["cleanse"]))


def test_frequency_above_card(lib):
    assert any("above amla's limit" in p for p in broken(lib, "amla_oil", max_per_week=2))


def test_counts_must_be_whole(lib):
    r = lib.recipes["fenugreek_rinse"]
    ing = [r.ingredients[0], r.ingredients[1].model_copy(update={"amount": 1.3})]
    assert any("whole number of cups" in p for p in broken(lib, "fenugreek_rinse", ingredients=ing))


def test_water_recipe_kept_too_long(lib):
    problems = broken(lib, "hibiscus_rinse", shelf_life_days=MAX_FRIDGE_DAYS + 4)
    assert any("keeps 3 days at most" in p for p in problems)


def test_long_shelf_life_needs_a_source(lib):
    assert any("shelf life source" in p for p in broken(lib, "amla_oil", shelf_life_source_ids=[]))


def test_fresh_gel_kept_a_month_needs_a_source(lib):
    assert any("shelf life source" in p for p in broken(lib, "aloe_gel", shelf_life_days=30))


def test_dry_herb_is_not_carrier_oil(lib):
    r = lib.recipes["peppermint_scalp_oil"]
    herb = r.ingredients[0].model_copy(update={"entry_id": "neem", "label": "neem leaf powder", "amount": 2, "unit": "tbsp"})
    ing = [herb, r.ingredients[0], r.ingredients[1].model_copy(update={"amount": 6})]
    assert any("above the card's limit" in p for p in broken(lib, "peppermint_scalp_oil", ingredients=ing))


def test_duplicate_source_id(lib):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        shutil.copytree(config.DATA_DIR, root)
        with open(root / "sources.yaml", "a", encoding="utf-8") as f:
            f.write("\n- source_id: rice_cir_2006\n  citation: A second copy\n  url: https://example.org\n")
        with pytest.raises(LibraryError, match="duplicate source_id rice_cir_2006"):
            load_library(root)


def test_essential_oils_share_one_limit(lib):
    r = lib.recipes["peppermint_scalp_oil"]
    rosemary = r.ingredients[1].model_copy(update={"entry_id": "rosemary_eo", "label": "rosemary", "amount": 5})
    ing = [*r.ingredients, rosemary]    # 1 drop of peppermint and 5 of rosemary in 1 tsp, each under its own limit
    assert any("together use" in p for p in broken(lib, "peppermint_scalp_oil", ingredients=ing))


def test_water_in_drops(lib):
    r = lib.recipes["peppermint_scalp_oil"]
    ing = [*r.ingredients, r.ingredients[1].model_copy(update={"entry_id": "water", "label": "water"})]
    assert any("not water" in p for p in broken(lib, "peppermint_scalp_oil", ingredients=ing))
