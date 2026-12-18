# ==========================================================
# test_planner.py : follow-up rounds, merging, exclusions and the routine
# ----------------------------------------------------------
# Defines:
#   - tests on hand-built profiles against the Wave 1 library
# Reads data/ only; no API key needed.
# ==========================================================
import copy

import pytest

from supemi.library import load_library
from supemi.planner import (MAX_ROUNDS, WASH_DAY_STEPS, ProfileUpdate, exclusions, merge_profiles,
                            missing_facts, next_action, normalize, plan_routine, shorter, swap)
from supemi.schemas import HairProfile


@pytest.fixture(scope="module")
def lib():
    return load_library()


ADULT = HairProfile(adult_confirmed=True)
SAFE = HairProfile(adult_confirmed=True, pregnant=False, breastfeeding=False,
                   broken_or_irritated_scalp=False, allergies=[])
PROFILES = [ADULT, SAFE,
            SAFE.model_copy(update={"allergies": ["nut"], "pregnant": True}),
            SAFE.model_copy(update={"minutes_per_week": 10, "kept_products": ["seal"]})]
PROFILE_IDS = ["blank", "every safety fact no", "nut allergy, pregnant", "10 minutes, seal kept"]


def test_missing_facts_on_a_blank_profile():
    assert missing_facts(ADULT) == ["pregnant", "breastfeeding", "broken_or_irritated_scalp",
                                    "allergies", "minutes_per_week"]


@pytest.mark.parametrize("profile, rounds, action", [
    (HairProfile(adult_confirmed=False), 0, "stop"),
    (ADULT, 0, "ask"),
    (ADULT, 1, "ask"),
    (ADULT, MAX_ROUNDS, "build"),
    (SAFE.model_copy(update={"minutes_per_week": 30}), 0, "build"),
], ids=["not an adult", "missing facts, round 0", "missing facts, round 1",
        "missing facts, round limit", "nothing missing"])
def test_next_action(profile, rounds, action):
    assert next_action(profile, rounds) == action


def test_not_adult_cannot_build(lib):
    with pytest.raises(ValueError):
        plan_routine(HairProfile(adult_confirmed=False), lib)


@pytest.mark.parametrize("before, update, merged", [
    (["tree nut"], None, ["tree nut"]),
    (None, [], []),
    (["tree nut"], ["sesame", "Tree_Nuts"], ["sesame", "tree nut"]),
    (["tree nut"], [], ["tree nut"]),
], ids=["no new answer", "first answer of none", "new allergy added", "later answer of none"])
def test_merge_never_drops_an_allergy(before, update, merged):
    profile = HairProfile(adult_confirmed=True, allergies=before)
    assert merge_profiles(profile, ProfileUpdate(allergies=update)).allergies == merged


def test_merge_keeps_turn_1_facts():
    turn1 = merge_profiles(ADULT, ProfileUpdate(goals=["moisture"], minutes_per_week=60,
                                                wash_days_per_month=2))
    turn2 = merge_profiles(turn1, ProfileUpdate(pregnant=False, allergies=[]))
    assert (turn2.goals, turn2.minutes_per_week, turn2.wash_days_per_month) == (["moisture"], 60, 2)
    assert (turn2.pregnant, turn2.allergies, turn2.breastfeeding) == (False, [], None)


def test_newest_answer_wins():
    turn1 = merge_profiles(ADULT, ProfileUpdate(broken_or_irritated_scalp=True))
    turn2 = merge_profiles(turn1, ProfileUpdate(broken_or_irritated_scalp=False))
    assert turn2.broken_or_irritated_scalp is False


@pytest.mark.parametrize("term", ["tree nut", "Tree Nuts", "tree_nut", "TREE-NUTS"])
def test_normalize(term):
    assert normalize(term) == "tree nut"


@pytest.mark.parametrize("allergy, entry_id", [
    ("rosemary oil", "rosemary_eo"), ("peanut oil", "fenugreek"), ("aloe vera gel", "aloe"),
    ("shea nut", "shea"), ("tree nuts.", "almond"), ("allergic to nuts", "coconut"),
    ("soybean", "fenugreek"),
], ids=["rosemary oil", "peanut oil", "aloe vera gel", "shea nut", "tree nuts with a full stop",
        "allergic to nuts", "soybean holds soy"])
def test_everyday_allergy_words(lib, allergy, entry_id):
    assert entry_id in exclusions(SAFE.model_copy(update={"allergies": [allergy]}), lib)


@pytest.mark.parametrize("allergy", ["", " ", "oil", "essential oil", "N/A", "Vitamin E"],
                         ids=["empty", "a space", "oil", "essential oil", "N/A", "Vitamin E"])
def test_blank_or_generic_allergy_leaves_out_nothing(lib, allergy):
    assert exclusions(SAFE.model_copy(update={"allergies": [allergy]}), lib) == {}


def test_shea_nut_leaves_almond_in(lib):
    assert set(exclusions(SAFE.model_copy(update={"allergies": ["shea nut"]}), lib)) == {"shea"}


def test_a_sentence_leaves_out_only_what_it_names(lib):
    profile = SAFE.model_copy(update={"allergies": ["I am allergic to rosemary"]})
    assert set(exclusions(profile, lib)) == {"rosemary_eo"}


def test_tree_nut_never_matches_tea_tree(lib):
    wider = copy.deepcopy(lib)
    wider.entries["tea_tree_eo"] = lib.entries["peppermint_eo"].model_copy(
        update={"id": "tea_tree_eo", "common_names": ["Tea tree essential oil"]})
    assert set(exclusions(SAFE.model_copy(update={"allergies": ["tree nuts"]}), wider)) == {"almond"}
    assert set(exclusions(SAFE.model_copy(update={"allergies": ["tea tree oil"]}), wider)) == {"tea_tree_eo"}


@pytest.mark.parametrize("answer", [["none"], ["No known allergies."], ["N/A"], [" "]],
                         ids=["none", "no known allergies", "N/A", "a space"])
def test_no_allergy_answers_mean_none(answer):
    assert merge_profiles(ADULT, ProfileUpdate(allergies=answer)).allergies == []


def test_unanswered_allergies_leave_out_listed_allergens(lib):
    assert {"almond", "fenugreek"} <= set(exclusions(ADULT, lib))
    assert not {"almond", "fenugreek"} & set(exclusions(SAFE, lib))


def test_tree_nut_allergy_leaves_out_almond_only(lib):
    assert set(exclusions(SAFE.model_copy(update={"allergies": ["tree nuts"]}), lib)) == {"almond"}


def test_unanswered_safety_facts_leave_out_essential_oils(lib):
    out = exclusions(HairProfile(adult_confirmed=True, allergies=[]), lib)
    assert set(out) == {"rosemary_eo", "peppermint_eo", "fenugreek"}


def test_safe_profile_leaves_out_nothing(lib):
    assert exclusions(SAFE, lib) == {}


def test_irritated_scalp_leaves_out_essential_oils(lib):
    out = exclusions(SAFE.model_copy(update={"broken_or_irritated_scalp": True}), lib)
    assert set(out) == {"rosemary_eo", "peppermint_eo"}


@pytest.mark.parametrize("profile", PROFILES, ids=PROFILE_IDS)
def test_routine_uses_no_left_out_ingredient(lib, profile):
    routine = plan_routine(profile, lib)
    assert not {i for s in routine.steps for i in s.entry_ids} & set(routine.excluded)


@pytest.mark.parametrize("profile", PROFILES, ids=PROFILE_IDS)
def test_frequency_within_recipe_and_cards(lib, profile):
    for s in plan_routine(profile, lib).steps:
        caps = [lib.recipes[s.recipe_id].max_per_week] + [lib.entries[i].rules.max_per_week for i in s.entry_ids]
        assert s.times_per_week <= min(caps)


@pytest.mark.parametrize("avoid", [(), ("jojoba",), ("coconut", "almond")],
                         ids=["no swap", "jojoba", "coconut and almond"])
def test_card_limits_count_across_the_routine(lib, avoid):
    routine = plan_routine(SAFE.model_copy(update={"allergies": ["nut"]}), lib, avoid)
    uses = {}
    for s in routine.steps:
        for i in s.entry_ids:
            uses[i] = uses.get(i, 0) + s.times_per_week
    assert all(n <= lib.entries[i].rules.max_per_week for i, n in uses.items())
    assert len({s.recipe_id for s in routine.steps}) == len(routine.steps)


def test_skip_reason_names_the_cause(lib):
    routine = plan_routine(SAFE.model_copy(update={"allergies": ["nuts"]}), lib)
    assert routine.skipped["pre_wash"] == "every recipe left for it is already in the routine for another step"


def test_coconut_prewash_uses_the_recipe_frequency(lib):
    step = next(s for s in plan_routine(SAFE, lib).steps if s.step == "pre_wash")
    assert (step.recipe_id, step.times_per_week) == ("coconut_prewash", 0.5)


def test_peppermint_cap_on_the_routine(lib):
    step = next(s for s in plan_routine(SAFE, lib).steps if s.step == "scalp_care")
    assert (step.recipe_id, step.max_days_in_a_row) == ("peppermint_scalp_oil", 14)


def test_wash_days_cap_wash_day_steps(lib):
    routine = plan_routine(SAFE.model_copy(update={"wash_days_per_month": 2}), lib)
    assert all(s.times_per_week <= 0.5 for s in routine.steps if s.step in WASH_DAY_STEPS)


def test_kept_product_step_is_left_to_the_product(lib):
    routine = plan_routine(SAFE.model_copy(update={"kept_products": ["seal"]}), lib)
    assert routine.kept == ["seal"] and "seal" not in [s.step for s in routine.steps]


def test_swapping_jojoba_drops_every_recipe_with_it(lib):
    routine = swap(SAFE, lib, "jojoba")
    assert all("jojoba" not in s.entry_ids for s in routine.steps)
    assert next(s.recipe_id for s in routine.steps if s.step == "scalp_care") == "neem_paste"


@pytest.mark.parametrize("minutes", [0, 5, 10, 30], ids=["0 minutes", "5 minutes", "10 minutes", "30 minutes"])
def test_shorter_routine_fits_the_budget(lib, minutes):
    routine = shorter(SAFE, lib, minutes)
    assert routine.minutes_per_week <= minutes and routine.skipped
