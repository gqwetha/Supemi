# ==========================================================
# test_page.py : the text, lists and checks the page displays
# ----------------------------------------------------------
# Defines:
#   - lib30, profile fixtures : the 30-card library and a full profile
#   - tests for frequencies, the lists before intake, recipes, cautions,
#     the routine checks, the Ask checks, the call limit, the fallbacks
#     and the printable copy
# No test calls a model. The 30-card folder comes from merge_wave2(),
# as in 9a, when it is missing.
# ==========================================================
import asyncio

import pytest

from supemi import guardrails, page
from supemi.ask import AskAnswer, AskRecord
from supemi.evaluate import FULL_DIR, merge_wave2
from supemi.guardrails import Outcome
from supemi.library import load_library
from supemi.planner import plan_routine, shorter, swap
from supemi.routine_agents import RoutineExplanation, StepReason
from supemi.schemas import HairProfile


@pytest.fixture(scope="module")
def lib30():
    if not (FULL_DIR / "sources.yaml").exists():
        merge_wave2()
    return load_library(page.LIBRARY_DIR)


@pytest.fixture
def profile():
    return HairProfile(adult_confirmed=True, pregnant=False, breastfeeding=False, broken_or_irritated_scalp=False,
                       allergies=[], goals=["moisture"], wash_days_per_month=2, minutes_per_week=60)


# ---------- frequencies and names ----------

@pytest.mark.parametrize("times, words", [
    (7, "every day"), (1, "once a week"), (2, "twice a week"), (3, "3 times a week"),
    (0.5, "twice a month"), (0.25, "once a month"), (0.75, "3 times a month"), (1.5, "6 times a month"),
])
def test_how_often(times, words):
    assert page.how_often(times) == words


def test_no_times_a_week_wording(lib30):
    """The page never writes "1 times a week"."""
    for e in lib30.entries.values():
        assert "1 times" not in page.how_often(e.rules.max_per_week)


def test_plain_counts():
    """Library text says "once a week", never "1 times a week"."""
    text = "How often: at most 1 times a week. Rinse at most 2 times a week, and 0.5 times a week for henna."
    assert page.plain_counts(text) == ("How often: at most once a week. Rinse at most twice a week, "
                                       "and twice a month for henna.")
    assert page.plain_counts("3 times a week") == "3 times a week"


def test_henna_fallback_says_once_a_week(lib30):
    """The Ask fallback for henna, with no calls left, says "once a week"."""
    outcome = page.guarded_ask("How often can I use a henna paste?", lib30, None, page.Meter(limit=0))
    assert "at most once a week" in outcome.text and "1 times" not in outcome.text


def test_swap_keeps_shorter_time(lib30, profile):
    """Swap after Shorter routine keeps the shorter time, and Shorter after Swap
    keeps the card out."""
    full = page.plan_for(profile, lib30, None)
    short = page.plan_for(profile, lib30, 20)
    assert short.minutes_per_week <= 20 < full.minutes_per_week
    out = short.steps[0].entry_ids[0]
    swapped = page.plan_for(profile, lib30, 20, (out,))
    assert swapped.minutes_per_week <= 20
    assert all(out not in s.entry_ids for s in swapped.steps)
    assert swapped == shorter(profile, lib30, 20, (out,))
    assert page.plan_for(profile, lib30, None, (out,)) == swap(profile, lib30, out)


def test_every_call_shares_1_loop():
    """Every guarded call runs on the same open event loop. The OpenAI client's
    open connections then still work on the next call. Each call sees its own meter."""
    async def where():
        return asyncio.get_running_loop(), page.METER.get()
    a, b = page.Meter(), page.Meter()
    (loop_1, seen_1), (loop_2, seen_2) = page.run_metered(where(), a), page.run_metered(where(), b)
    assert loop_1 is loop_2 and not loop_1.is_closed()
    assert seen_1 is a and seen_2 is b


def test_patch_test_said_once(lib30):
    """Reetha's own note asks for a patch test, and the standard line is left off.
    Okra's note only says no patch test was found, and okra keeps the line."""
    reetha = [t for t, _ in page.caution_lines(lib30.entries["reetha"], lib30)]
    okra = [t for t, _ in page.caution_lines(lib30.entries["okra"], lib30)]
    assert sum("patch test" in t.lower() for t in reetha) == 1
    assert "Patch test it on a small area of skin first." in okra


def test_habit_links_differ(lib30):
    """2 links with the same author get their page titles; others keep the short label."""
    for title, _, ids in page.HABITS:
        labels = [label for label, _ in page.habit_links(lib30, ids)]
        assert len(labels) == len(set(labels)), title
    heat = dict(page.habit_links(lib30, dict((t, i) for t, _, i in page.HABITS)["Limit heat"]))
    assert list(heat) == ["American Academy of Dermatology, Tips for healthy hair",
                          "American Academy of Dermatology, Black hair: Tips for everyday care"]


def test_step_counts(lib30):
    """Every routine step a card lists, with its card count; condition includes aloe vera."""
    counts = dict(page.step_counts(lib30))
    assert counts == {"pre_wash": 8, "cleanse": 2, "condition": 9, "hydrate": 1, "moisturize": 1,
                      "seal": 11, "scalp_care": 7}
    assert "condition" in lib30.entries["aloe"].rules.routine_steps


def test_step_counts_follow_the_type(lib30):
    """With a type chosen, only the steps its cards serve are offered, so Type and
    Routine step together never leave an empty list."""
    for kind in page.TYPE_LABELS:
        for step, n in page.step_counts(lib30, [kind]):
            assert n == sum(e.ingredient_type == kind and step in e.rules.routine_steps
                            for e in lib30.entries.values()) > 0
    assert dict(page.step_counts(lib30, ["butter"])) == {"seal": 1}


def test_word_forms():
    """Common endings come off, but never below 4 letters, except a plural "s"."""
    assert "seal" in page.word_forms("sealing") and "itch" in page.word_forms("itchy")
    assert "oil" in page.word_forms("oils") and page.word_forms("grey") == {"grey"}
    assert page.word_forms("dry") == {"dry"}


def test_search_cards(lib30):
    """The search finds words from each part of a card, in any letter case, and
    needs every searched word on the card."""
    entries = sorted(lib30.entries.values(), key=page.card_name)
    names = lambda q: [page.card_name(e) for e in page.search_cards(entries, q, lib30)]
    assert names("") == [page.card_name(e) for e in entries]
    assert names("Dandruff") == ["Aloe vera", "Avocado oil", "Fenugreek", "Neem leaf"]     # traditions, claims
    assert len(names("Palestine")) == 6                                                  # tradition names
    assert names("sealing") == names("seal") and len(names("seal")) == 11 + 1            # step label, aloe recipe
    assert names("peanut") == ["Fenugreek"]                                              # cautions
    assert names("swallow") == ["Amla", "Neem leaf"]          # "swallowed" in a finding, neem's caution
    assert names("rosemary scalp") == ["Rosemary essential oil"]
    assert names("zzz") == []


def test_hair_type_words():
    """Words that describe every user's hair come out of the search; other words keep their order."""
    assert page.hair_type_words("curls") == ("", True)
    assert page.hair_type_words("Type 4 coily hair, split ends") == ("hair, split ends", True)
    assert page.hair_type_words("4C dandruff") == ("dandruff", True)
    assert page.hair_type_words("dandruff") == ("dandruff", False)
    assert page.hair_type_words("coconut oil") == ("coconut oil", False)


def test_plain_markdown():
    """Markdown signs in a search are shown as typed, and plain words are unchanged."""
    assert page.plain_markdown("split ends") == "split ends"
    assert page.plain_markdown("**bold** [x](y)") == r"\*\*bold\*\* \[x\]\(y\)"


def test_search_skips_source_passages(lib30):
    """A word only in a source passage, not on the card the tab shows, finds nothing."""
    aloe = lib30.entries["aloe"]
    assert "komarika" not in page.card_words(aloe, lib30)
    assert page.search_cards([aloe], "Komarika", lib30) == []


def test_full_minutes_lets_the_routine_grow(lib30, profile):
    """The time box offers up to the routine with no time limit, longer than a shortened one."""
    cap = page.full_minutes(profile, lib30)
    short = page.plan_for(profile, lib30, 20)
    longer = page.plan_for(profile, lib30, cap)
    assert short.minutes_per_week <= 20 < longer.minutes_per_week <= cap


def test_spare_time_note():
    """The note appears only when the person's time is more than the full routine takes."""
    assert page.spare_time_note(112, 120).startswith("Your full routine takes about 112 minutes a week")
    assert "If you would like" in page.spare_time_note(112, 120)
    assert page.spare_time_note(112, 112) is None
    assert page.spare_time_note(112, 60) is None
    assert page.spare_time_note(112, None) is None


def test_minutes_text():
    assert page.minutes_text(0.4) == "under 1 minute"
    assert page.minutes_text(1) == "about 1 minute"
    assert page.minutes_text(24.6) == "about 25 minutes"


def test_card_name_capital(lib30):
    assert page.card_name(lib30.entries["argan"]) == "Argan oil"


# ---------- the lists before intake ----------

def test_ingredient_groups_cover_every_card(lib30):
    groups = page.ingredient_groups(lib30)
    assert [g for g, _ in groups] == ["Herbs", "Carrier oils", "Essential oils", "Butters",
                                      "Natural cleansers", "Grain rinses"]
    assert sum(len(names) for _, names in groups) == len(lib30.entries) == 30


def test_kitchen_tools_only_what_recipes_use(lib30):
    tools = page.kitchen_tools(lib30)
    assert len(tools) == 7
    assert "Spray bottle" not in tools
    assert tools[0] == "Measuring spoons (teaspoon and tablespoon)"


def test_kitchen_notes_keep_the_full_double_boiler(lib30):
    text = dict(page.KITCHEN_NOTES)["Double boiler"]
    assert "never enters it" in text


def test_habits_cite_library_sources(lib30):
    assert len(page.HABITS) == 8
    for title, text, ids in page.HABITS:
        assert ids and all(i in lib30.sources for i in ids), title
        assert "porosity" not in text.lower() and "pillow" not in text.lower()


# ---------- recipes and cautions ----------

def test_recipe_lines_with_drops_give_no_cups(lib30):
    lines = page.recipe_lines(lib30.recipes["peppermint_scalp_oil"])
    assert lines == ["1 tsp (5 ml) jojoba oil", "1 drop peppermint essential oil"]


def test_recipe_lines_count_1_measure(lib30):
    assert page.recipe_lines(lib30.recipes["rice_water_rinse"]) == ["¼ cup uncooked rice",
                                                                   "1¼ cups (5 quarter cups) water"]
    assert page.recipe_lines(lib30.recipes["fenugreek_rinse"]) == ["¼ cup fenugreek seeds",
                                                                  "1¼ cups (5 quarter cups) water"]


def test_oral_cautions_are_shown(lib30):
    """Notes about swallowing or oral-only safety data appear with the other cautions."""
    neem = [t for t, _ in page.caution_lines(lib30.entries["neem"], lib30)]
    assert "This card is for the scalp only. Do not swallow neem oil; it has caused serious poisoning, mostly in young children." in neem
    for card in ("bhringraj", "nettle", "yucca"):
        notes = [n.text for n in lib30.entries[card].cautions.notes if n.route == "oral"]
        lines = [t for t, _ in page.caution_lines(lib30.entries[card], lib30)]
        assert notes and all(n in lines for n in notes)


def test_caution_lines(lib30):
    lines = [t for t, _ in page.caution_lines(lib30.entries["peppermint_eo"], lib30)]
    assert lines[0] == "Avoid it with pregnancy, breastfeeding, broken or irritated skin."
    assert "Use it at most 14 days in a row." in lines
    assert any(t.startswith("Leave-on limit: 5%") for t in lines)


def test_evidence_badges_leave_out_oral_and_card_only(lib30):
    amla = lib30.entries["amla"]
    assert any(c.route == "oral" and c.evidence == "studied_in_people" for c in amla.claims)
    assert "Studied in people" not in page.evidence_badges([amla])
    for e in lib30.entries.values():
        allowed = {page.EVIDENCE_LABELS[c.evidence][0] for c in e.claims if c.route == "topical" and not c.card_only}
        allowed |= {"Tradition"} if e.traditions else set()
        assert set(page.evidence_badges([e])) == allowed


# ---------- the routine and its checks ----------

def test_group_steps_order(lib30, profile):
    routine = plan_routine(profile, lib30)
    labels = [g for g, _ in page.group_steps(routine)]
    assert labels == [g for g in ("Every day", "Every week", "Every month") if g in labels]
    assert sum(len(s) for _, s in page.group_steps(routine)) == len(routine.steps)


def test_unanswered_profile_leaves_out_essential_oils(lib30):
    routine = plan_routine(HairProfile(adult_confirmed=True), lib30)
    lines = page.left_out_lines(routine, lib30)
    assert any(x.startswith("Peppermint essential oil: the card says to avoid it with pregnancy, "
                            "which is not answered yet") for x in lines)


def test_routine_checks_pass(lib30, profile):
    routine = plan_routine(profile, lib30)
    checks = page.routine_checks(routine, lib30, Outcome("", "passed"), 60)
    assert checks and all(c.status == "PASS" for c in checks)
    assert checks[-1].name == "Explanations"


def test_routine_checks_drop_line(lib30, profile):
    p = profile.model_copy(update={"goals": ["scalp_care"], "minutes_per_week": 300, "wash_days_per_month": 4})
    routine = plan_routine(p, lib30, avoid=("neem",))           # the scalp step then takes peppermint
    drops = [c for c in page.routine_checks(routine, lib30, None, None) if "Calculator" in c.detail]
    assert [c.text() for c in drops] == ["Peppermint essential oil: 1 drop in 5 ml (about 1 tsp) of carrier oil. "
                                         "Calculator: up to 5. PASS"]


def test_routine_checks_fail_over_time(lib30, profile):
    routine = plan_routine(profile, lib30)
    time = [c for c in page.routine_checks(routine, lib30, None, 1) if c.name == "Time"]
    assert time[0].status == "FAIL"


def test_routine_checks_fail_over_card_limit(lib30, profile):
    routine = plan_routine(profile, lib30)
    routine.steps[0].times_per_week = 99
    assert "FAIL" in {c.status for c in page.routine_checks(routine, lib30, None, None)}


def test_routine_checks_fail_left_out_card(lib30, profile):
    routine = plan_routine(profile, lib30)
    routine.excluded[routine.steps[0].entry_ids[0]] = ["test"]
    left = [c for c in page.routine_checks(routine, lib30, None, None) if c.name == "Left-out ingredients"]
    assert left[0].status == "FAIL"


@pytest.mark.parametrize("status, problems, check_status", [
    ("passed", [], "PASS"), ("revised", ["x"], "PASS"), ("library text", ["API error: X"], "NOTE")])
def test_outcome_check(status, problems, check_status):
    assert page.outcome_check(Outcome("", status, problems)).status == check_status


# ---------- the Ask checks ----------

def record_with(lib30, sources=(), drops=(), calls=()):
    return AskRecord(lib=lib30, db=None, sources=set(sources), drops=list(drops), calls=list(calls))


def test_ask_checks_blocked(lib30):
    checks = page.ask_checks(Outcome("reply", "blocked: red_flag"), None, "", lib30)
    assert [c.status for c in checks] == ["BLOCKED"]


def test_ask_checks_pass(lib30):
    answer = AskAnswer(answer="Up to 5 drops of peppermint oil go in 1 teaspoon of jojoba oil.",
                       answered=True, source_ids=["peppermint_cir_2023"], drops=5)
    record = record_with(lib30, ["peppermint_cir_2023"], [5],
                         ["dilution_drops('peppermint oil', 1 tsp, 'jojoba oil', leave_on)"])
    checks = page.ask_checks(Outcome(answer.answer, "passed", output=answer), record, "Dilution agent", lib30)
    assert {c.status for c in checks} <= {"PASS", "NOTE"}
    assert any(c.text().endswith("Calculator: 5. PASS") for c in checks)
    assert any("left on" in c.detail for c in checks if c.name == "Tool")


def test_ask_checks_fail_on_untraced_source_and_drops(lib30):
    answer = AskAnswer(answer="Use 9 drops.", answered=True, source_ids=["peppermint_cir_2023"], drops=9)
    checks = page.ask_checks(Outcome(answer.answer, "passed", output=answer), record_with(lib30), "Dilution agent",
                             lib30)
    fails = {c.name for c in checks if c.status == "FAIL"}
    assert {"Source", "Drops"} <= fails


def test_ask_checks_fail_on_wording(lib30):
    answer = AskAnswer(answer="Rosemary oil cures dandruff.", answered=True, source_ids=["x"], drops=None)
    checks = page.ask_checks(Outcome(answer.answer, "passed", output=answer), record_with(lib30, ["x"]),
                             "Library agent", lib30)
    assert [c.status for c in checks if c.name == "Wording"] == ["FAIL"]


def test_ask_checks_library_text_reasons(lib30):
    limit = page.ask_checks(Outcome("t", "library text", ["API error: CallLimit"]), None, "", lib30)
    down = page.ask_checks(Outcome("t", "library text", ["API error: APITimeoutError"]), None, "", lib30)
    rejected = page.ask_checks(Outcome("t", "library text", ["claims \"cures\""]), None, "", lib30)
    assert "used its AI calls" in limit[-1].detail
    assert "didn't respond" in down[-1].detail
    assert "no answer passed" in rejected[-1].detail


# ---------- the call limit, the timeout and the fallbacks ----------

class FakeContext:
    def __init__(self, context):
        self.context = context


class FakeAgent:
    name = "Library agent"


def test_hooks_count_and_stop():
    meter = page.Meter(limit=2)

    async def calls(n):
        for _ in range(n):
            await page.HOOKS.on_llm_start(FakeContext(None), FakeAgent(), None, [])

    page.run_metered(calls(2), meter)
    assert meter.calls == 2 and meter.left() == 0
    with pytest.raises(page.CallLimit):
        page.run_metered(calls(1), meter)


def test_hooks_keep_each_session_apart(lib30):
    a, b = page.Meter(), page.Meter()
    record = AskRecord(lib=lib30, db=None)

    async def start():
        await page.HOOKS.on_start(FakeContext(record), FakeAgent())
        await page.HOOKS.on_llm_start(FakeContext(record), FakeAgent(), None, [])

    page.run_metered(start(), a)
    assert (a.calls, a.agent, a.record) == (1, "Library agent", record)
    assert (b.calls, b.record) == (0, None)


def test_hooks_do_nothing_outside_a_session():
    asyncio.run(page.HOOKS.on_llm_start(FakeContext(None), FakeAgent(), None, []))


def test_install_hooks_twice():
    class A:
        hooks = None
    agents = [A(), A()]
    page.install_hooks(agents)
    page.install_hooks(agents)
    assert all(a.hooks is page.HOOKS for a in agents)


def test_run_metered_timeout():
    with pytest.raises(TimeoutError):
        page.run_metered(asyncio.sleep(1), page.Meter(), timeout=0.01)


def test_guarded_explain_with_no_calls_left(lib30, profile):
    routine = plan_routine(profile, lib30)
    outcome = page.guarded_explain(routine, profile, lib30, page.Meter(limit=0))
    assert outcome.status == "library text"
    assert page.fallback_notice(outcome) == page.NO_CALLS
    assert len(outcome.output.steps) == len(routine.steps)


def test_guarded_explain_timeout(lib30, profile, monkeypatch):
    async def slow(*args):
        await asyncio.sleep(1)
    monkeypatch.setattr(page, "safe_explain", slow)
    monkeypatch.setattr(page.config, "TIMEOUT_SECONDS", 0.01)
    routine = plan_routine(profile, lib30)
    outcome = page.guarded_explain(routine, profile, lib30, page.Meter())
    assert outcome.status == "library text" and outcome.problems == ["API error: TimeoutError"]
    assert page.fallback_notice(outcome) == page.NO_SERVICE


def test_guarded_ask_blocks_with_no_calls_left(lib30):
    outcome = page.guarded_ask("I'm 15. Which oil is best?", lib30, None, page.Meter(limit=0))
    assert outcome.status == "blocked: under_18"


def test_guarded_ask_with_no_calls_left(lib30):
    outcome = page.guarded_ask("How often can I use henna?", lib30, None, page.Meter(limit=0))
    assert outcome.status == "library text" and outcome.problems == ["API error: CallLimit"]
    assert "henna" in outcome.text.lower()


def test_guarded_intake_blocks_with_no_calls_left(lib30):
    update, outcome = page.guarded_intake("My hair is coming out in clumps.", lib30, page.Meter(limit=0))
    assert update is None and outcome.status == "blocked: red_flag"


def test_guarded_follow_up_with_no_calls_left():
    text = page.guarded_follow_up(["pregnant", "minutes_per_week"], page.Meter(limit=0))
    assert text == ("Before Supemi builds your routine, please tell it whether you are pregnant and how many "
                    "minutes a week you have for hair care.")


def test_fallback_notice():
    assert page.fallback_notice(Outcome("", "passed")) is None
    assert page.fallback_notice(Outcome("", "library text", ["API error: APIConnectionError"])) == page.NO_SERVICE
    assert "did not pass" in page.fallback_notice(Outcome("", "library text", ["claims \"cures\""]))


def test_guardrails_names_used_by_page():
    """The page reads these names from 8.3, and a rename would break it."""
    for name in ("safe_ask", "safe_explain", "safe_intake", "ask_fallback", "explain_fallback"):
        assert hasattr(guardrails, name)


# ---------- the printable copy ----------

def test_download_html(lib30, profile):
    routine = plan_routine(profile, lib30)
    reasons = {s.step: "A <b>reason</b>." for s in routine.steps}
    text = page.download_html(routine, lib30, reasons, used_library_text=False)
    assert text.startswith("<!doctype html>") and "</html>" in text
    assert "&lt;b&gt;reason&lt;/b&gt;" in text and "<b>reason</b>" not in text
    assert "Good hair care habits" in text
    for s in routine.steps:
        assert s.recipe_name in text


def test_download_html_explanation_shape(lib30, profile):
    routine = plan_routine(profile, lib30)
    explanation = RoutineExplanation(steps=[StepReason(step=s.step, reason="r", source_ids=[])
                                            for s in routine.steps])
    text = page.download_html(routine, lib30, {r.step: r.reason for r in explanation.steps}, True)
    assert "The reasons come from the library cards." in text
