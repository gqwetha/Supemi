# ==========================================================
# page.py : the text, lists and checks the Streamlit page displays
# ----------------------------------------------------------
# Defines:
#   - LIBRARY_DIR, INDEX_DIR   : the 30-card library and its saved index
#   - TYPE_LABELS, STEP_LABELS, EVIDENCE_LABELS, TOOL_LABELS : plain names
#   - KITCHEN_NOTES, HABITS, SAMPLES, STARTERS : fixed text for the page
#   - card_name(entry), how_often(times), minutes_text(minutes),
#     plain_counts(text)       : "1 times a week" in library text as "once a week"
#   - step_counts(lib, kinds)  : each routine step with the number of cards that serve it
#   - card_words(entry, lib), word_forms(word),
#     search_cards(entries, query, lib) : the Library tab's search box
#   - hair_type_words(query)   : the search without words such as "curls" or "type 4"
#   - plain_markdown(text)     : typed text shown as it is, with no Markdown effect
#   - ingredient_groups(lib), kitchen_tools(lib) : the lists before intake
#   - recipe_lines(recipe), cup_count(amount, measure), recipe_tools(recipe),
#     caution_lines(entry, lib), habit_links(lib, ids),
#     evidence_badges(entries)
#   - plan_for(profile, lib, minutes, avoid) : the routine under the chosen time and avoid list
#   - full_minutes(profile, lib, avoid) : the routine's length with no time limit
#   - spare_time_note(full, budget) : the note when the person has more time than the full routine
#   - group_steps(routine), left_out_lines(routine, lib),
#     kept_lines(routine), skipped_lines(routine)
#   - Check, routine_checks(...), ask_checks(...) : each check with its status
#   - Meter, SessionHooks, install_hooks(agents), agent_loop(),
#     run_metered(coro, meter) : every model call on 1 shared event loop
#   - guarded_intake, guarded_follow_up, guarded_explain, guarded_ask :
#                                the 4 model steps with the limit and timeout
#   - follow_up_text(missing)  : the follow-up question when the model fails
#   - fallback_notice(outcome) : the label above library text, or None
#   - download_html(...)       : the printable copy of the routine
# Plain functions with no model call, tested in tests/test_page.py. The
# page imports the same supemi/ code the notebook tests, and this file
# adds no rule of its own. Every count and limit comes from a card, a
# recipe or config.py.
# ==========================================================
import asyncio
import html
import re
import threading
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction

from agents import AgentHooks

from supemi import config
from supemi.ask import AskRecord, drop_counts
from supemi.dilution import limit_for, max_drops
from supemi.guardrails import (Outcome, ask_fallback, explain_fallback, safe_ask, safe_explain, safe_intake,
                               wording_problems)
from supemi.library import Library
from supemi.planner import ProfileUpdate, Routine, plan_routine, shorter
from supemi.routine_agents import ask_about
from supemi.schemas import HairProfile
from supemi.schemas import Entry, Recipe
from supemi.units import format_amount, format_count, to_ml

LIBRARY_DIR = config.ROOT / "data_30"         # config.DATA_DIR for the 15 Wave 1 cards
INDEX_DIR = LIBRARY_DIR / "faiss_index"

TYPE_LABELS = {"herb": "Herbs", "carrier_oil": "Carrier oils", "essential_oil": "Essential oils",
               "butter": "Butters", "cleanser_clay": "Natural cleansers", "grain_rinse": "Grain rinses"}
STEP_LABELS = {"pre_wash": "Pre-wash", "cleanse": "Cleanse", "condition": "Condition", "hydrate": "Hydrate",
               "moisturize": "Moisturize", "seal": "Seal", "scalp_care": "Scalp care"}
EVIDENCE_LABELS = {
    "studied_in_people": ("Studied in people",
                          "A study tested it on people, and the card names who took part."),
    "lab_or_animal_only": ("Lab or animal only",
                           "A study tested it in a lab or on animals, and no study on people backs it yet."),
    "tradition_only": ("Tradition",
                       "A named people or region uses it, and a source records the practice. No study tested it."),
    "community_practice": ("Community practice",
                           "Common home practice, such as an amount or how long a mix keeps. No study "
                           "or recorded tradition backs it."),
}
TOOL_LABELS = {                       # the order of the kit in the plan
    "measuring_spoons": "Measuring spoons (teaspoon and tablespoon)",
    "measuring_cup": "Measuring cup",
    "small_pot_or_kettle": "Small pot or kettle",
    "heatproof_jar_or_bowl": "Heatproof glass jar or bowl",
    "strainer_or_cloth": "Fine strainer or clean cloth",
    "mixing_bowl_and_spoon": "Bowl and spoon for mixing",
    "glass_jars_with_lids": "Clean glass jars with lids",
    "spray_bottle": "Spray bottle",
}
KITCHEN_NOTES = [
    ("Double boiler", "A heatproof jar or bowl set in a pot of warm water. The water warms the jar "
                      "from outside and never enters it."),
    ("Measures", f"1 teaspoon = {config.ML_PER_TSP} ml, 1 tablespoon = {config.ML_PER_TBSP} ml, "
                 f"1 cup = {config.ML_PER_CUP} ml."),
    ("Not needed", "A kitchen scale, a thermometer, a blender or a grinder."),
]
AVOID_LABELS = {"pregnancy": "pregnancy", "breastfeeding": "breastfeeding",
                "broken_or_irritated_skin": "broken or irritated skin"}

# Each habit has a title, the text and the IDs of its sources in sources.yaml
HABITS = [
    ("Detangle gently while hair is wet",
     "Use a wide-tooth comb, start at the ends and work up, and comb while the conditioner is still in. "
     "Flaxseed gel or okra slip helps the comb glide.",
     ["shared_aad-healthy-hair-tips"]),
    ("Wash once a week or every other week",
     "Use conditioner every time you wash.",
     ["shared_aad-black-hair-tips"]),
    ("Pat hair dry",
     "Use a towel or a T-shirt instead of rubbing.",
     ["shared_aad-healthy-hair-tips"]),
    ("Choose loose, low-tension styles",
     "Natural hair, loose styles and wigs have the lowest risk of traction hair loss. Tight braids, "
     "weaves, extensions and tight ponytails have the highest. If you wear braids, ask for your edges "
     "to be left out.",
     ["shared_mayo-callender-traction_2021"]),
    ("Speak up if a style hurts",
     "If it hurts while the stylist works on your hair, ask them to stop and loosen it. Pain after "
     "styling is an early sign of traction hair loss.",
     ["shared_aad-black-hair-tips", "shared_mayo-callender-traction_2021"]),
    ("Limit heat",
     "Use low or medium settings with a heat protectant, and press or straighten at most once a week.",
     ["shared_aad-healthy-hair-tips", "shared_aad-black-hair-tips"]),
    ("Use satin",
     "Under a wig, a satin wig cap protects the hairline, and cotton and nylon can cause friction. "
     "A satin scarf helps set hair and control frizz.",
     ["shared_mayo-callender-traction_2021"]),
    ("See a board-certified dermatologist about thinning",
     "Book a visit if you notice thinning or a change in texture. A doctor may order tests such as iron, "
     "ferritin (stored iron) and thyroid tests to rule out treatable causes. A 2025 review links low "
     "vitamin D with alopecia areata, 1 type of hair loss.",
     ["shared_aad-black-hair-tips", "rosemary_bin-rubaian-review_2024", "shared_allam-herbal-hair-review_2025"]),
]

SAMPLES = {
    "Dry type 4 hair, split ends": ("My type 4 hair feels dry most days and I get split ends. I wash every 2 "
                                    "weeks and have about 60 minutes a week for hair care. No allergies. I'm "
                                    "not pregnant or breastfeeding, and my scalp is fine."),
    "Breastfeeding": ("I'm breastfeeding and want softer hair with more moisture. I have type 4 coils, no "
                      "allergies and a healthy scalp. I'm not pregnant. I wash every week and have about "
                      "60 minutes a week."),
    "Itchy scalp": ("My scalp is itchy and a little irritated, with no broken skin. I have 3C curls. I already "
                    "use a shampoo and conditioner I like, and I want to keep using them. I wash every week."),
}
STARTERS = [
    "How many drops of rosemary oil go in 2 tablespoons of jojoba oil?",
    "Who uses amla oil on their hair, and how?",
    "Is fenugreek safe with a peanut allergy?",
    "How often can I use a henna paste?",
]
MISSING_WORDS = {
    "pregnant": "whether you are pregnant",
    "breastfeeding": "whether you are breastfeeding",
    "broken_or_irritated_scalp": "whether your scalp has any broken or irritated skin",
    "allergies": "whether you have any allergies",
    "minutes_per_week": "how many minutes a week you have for hair care",
}
SKIP_NOTE = "If you skip a safety question, Supemi leaves out every ingredient that depends on it."
NO_SERVICE = "The AI service didn't respond. Your routine below comes from the library."
NO_CALLS = (f"This visit has used its {config.MAX_CALLS_PER_SESSION} AI calls. "
            "Your routine below comes from the library.")


# ==========================================================
# Names, frequencies and the lists before intake
# ==========================================================

def card_name(entry: Entry) -> str:
    """The card's first common name, with a capital first letter."""
    name = entry.common_names[0]
    return name[:1].upper() + name[1:]


def how_often(times: float) -> str:
    """Times a week in words. Under once a week counts a month as 4 weeks, as the planner does."""
    if times >= 7:
        return "every day"
    if times >= 1 and abs(times - round(times)) < 0.01:
        n = round(times)
        return {1: "once a week", 2: "twice a week"}.get(n, f"{n} times a week")
    n = max(1, round(times * 4))
    return {1: "once a month", 2: "twice a month"}.get(n, f"{n} times a month")


COUNT_WORDS = re.compile(r"\b(\d+(?:\.\d+)?) times a week\b")


def plain_counts(text: str) -> str:
    """Every "N times a week" in library text written the way how_often() writes it."""
    return COUNT_WORDS.sub(lambda m: how_often(float(m.group(1))), text)


def step_counts(lib: Library, kinds: list[str] | None = None) -> list[tuple[str, int]]:
    """Each routine step with the number of cards that list it, in the order of STEP_LABELS.
    With kinds, only cards of those types count, so a step no such card lists is left out."""
    entries = [e for e in lib.entries.values() if not kinds or e.ingredient_type in kinds]
    counts = [(s, sum(s in e.rules.routine_steps for e in entries)) for s in STEP_LABELS]
    return [(s, n) for s, n in counts if n]


SEARCH_WORD = re.compile(r"[a-z0-9]+")
ENDINGS = [("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ("y", "")]


def card_words(entry: Entry, lib: Library) -> set[str]:
    """Every word the Library tab shows on a card: its names, type, routine steps,
    traditions, findings, preparation and cautions. Source passages are left out,
    because the tab does not show them."""
    parts = [card_name(entry), *entry.common_names, entry.botanical_name, TYPE_LABELS[entry.ingredient_type],
             *(STEP_LABELS[s] for s in entry.rules.routine_steps)]
    for t in entry.traditions:
        parts += [t.people_or_region, t.practice]
    for c in entry.claims:
        parts += [c.finding, c.population or ""]
    parts += [*entry.preparation, *(text for text, _ in caution_lines(entry, lib))]
    return set(SEARCH_WORD.findall(" ".join(parts).lower()))


def word_forms(word: str) -> set[str]:
    """The word, and the word with a common ending taken off, such as "seal" for
    "sealing" and "itch" for "itchy". A form shorter than 4 letters is dropped, except
    for a plural "s", so "grey" never becomes "gre" while "oils" becomes "oil"."""
    forms = {word}
    for end, new in ENDINGS:
        stem = word[:-len(end)] + new
        if word.endswith(end) and len(stem) >= (3 if end == "s" else 4):
            forms.add(stem)
    return forms


HAIR_TYPE = re.compile(r"\b(type\s*[34][a-c]?|[34][a-c]|curl\w*|coil\w*|kink\w*|textured)\b", re.I)


def hair_type_words(query: str) -> tuple[str, bool]:
    """The search with words that describe every user's hair, such as "curls",
    "coily" or "type 4", taken out, and whether any were there. Every card is
    for curly and coily hair, so those words would otherwise find nothing."""
    rest = " ".join(HAIR_TYPE.sub(" ", query).split())
    return rest, rest != " ".join(query.split())


MARKDOWN_SIGNS = re.compile(r"([\\`*_{}\[\]()#+\-.!<>|~$])")


def plain_markdown(text: str) -> str:
    """Typed text with a backslash before every Markdown sign, so the page shows it as typed."""
    return MARKDOWN_SIGNS.sub(r"\\\1", text)


def search_cards(entries: list[Entry], query: str, lib: Library) -> list[Entry]:
    """The cards on which every searched word begins a word on the card, in any of
    its word_forms(). An empty search keeps every card."""
    wanted = [word_forms(w) for w in SEARCH_WORD.findall(query.lower())]
    found = []
    for e in entries:
        words = card_words(e, lib)
        if all(any(w.startswith(f) for f in forms for w in words) for forms in wanted):
            found.append(e)
    return found


def minutes_text(minutes: float) -> str:
    """Minutes in plain words, such as "about 25 minutes"."""
    n = round(minutes)
    return "under 1 minute" if n < 1 else f"about {n} minute{'s' if n != 1 else ''}"


def ingredient_groups(lib: Library) -> list[tuple[str, list[str]]]:
    """Every card's name under its type, in the order of TYPE_LABELS."""
    groups = []
    for kind, label in TYPE_LABELS.items():
        names = sorted(card_name(e) for e in lib.entries.values() if e.ingredient_type == kind)
        if names:
            groups.append((label, names))
    return groups


def kitchen_tools(lib: Library) -> list[str]:
    """The kit tools the library's recipes use, in kit order. A tool no recipe uses is left out."""
    used = {t for r in lib.recipes.values() for t in r.equipment}
    return [label for tool, label in TOOL_LABELS.items() if tool in used]


def recipe_tools(recipe: Recipe) -> list[str]:
    """The tools 1 recipe uses, in kit order."""
    return [label for tool, label in TOOL_LABELS.items() if tool in recipe.equipment]


GLYPHS = {Fraction(1, 4): "¼", Fraction(1, 3): "⅓", Fraction(1, 2): "½", Fraction(2, 3): "⅔", Fraction(3, 4): "¾"}


def cup_count(amount: float, measure) -> str:
    """A cup amount the kitchen way, with the count of the recipe's 1 cup measure
    when it takes more than 1 fill: "¼ cup" or "1¼ cups (5 quarter cups)"."""
    whole, rest = divmod(Fraction(amount).limit_denominator(12), 1)
    text = (str(whole) if whole else "") + GLYPHS.get(rest, "")
    if not text or (rest and rest not in GLYPHS):
        text = f"{float(amount):g}"
    words = f"{text} {'cup' if amount <= 1 else 'cups'}"
    fills = format_count(amount, "cups", measure)
    return words if fills.startswith("1 ") else f"{words} ({fills})"


def recipe_lines(recipe: Recipe) -> list[str]:
    """Each ingredient with its amount. A recipe with drops gives its carrier in spoons or ml only."""
    has_drops = any(i.unit == "drops" for i in recipe.ingredients)
    lines = []
    for i in recipe.ingredients:
        if recipe.measure and i.unit == "cups":
            amount = cup_count(i.amount, recipe.measure)
        elif recipe.measure and i.unit != "drops":
            amount = format_count(i.amount, i.unit, recipe.measure)
        else:
            amount = format_amount(i.amount, i.unit, show_cups=not has_drops)
        lines.append(f"{amount} {i.label}")
    return lines


def evidence_badges(entries) -> list[str]:
    """The evidence labels of findings on hair or scalp use that the model may restate,
    plus Tradition for a card that records a named people's practice. A finding by
    mouth or a card-only finding gives no badge."""
    labels = [EVIDENCE_LABELS[c.evidence][0] for e in entries for c in e.claims
              if c.route == "topical" and not c.card_only]
    labels += [EVIDENCE_LABELS["tradition_only"][0] for e in entries if e.traditions]
    return list(dict.fromkeys(labels))


def keeps_text(recipe: Recipe) -> str:
    """How long a batch keeps, from the recipe."""
    if recipe.shelf_life_days == 0:
        return "Make it fresh each time."
    return recipe.storage


ASKS_PATCH_TEST = re.compile(r"\bdo a patch test\b", re.I)


def caution_lines(entry: Entry, lib: Library) -> list[tuple[str, str | None]]:
    """Each caution on the card, with the link of its source when it has 1."""
    c, lines = entry.cautions, []
    if c.avoid_if:
        lines.append((f"Avoid it with {', '.join(AVOID_LABELS[a] for a in c.avoid_if)}.", None))
    if c.allergens:
        lines.append((f"Allergy note: the card lists {', '.join(c.allergens)}.", None))
    if entry.rules.max_days_in_a_row:
        lines.append((f"Use it at most {entry.rules.max_days_in_a_row} days in a row.", None))
    if entry.dilution:
        lines.append((f"Leave-on limit: {entry.dilution.leave_on_pct:g}% of the blend.",
                      _url(lib, entry.dilution.source_id)))
    for note in c.notes:                      # every note, oral ones too, such as neem's "Do not swallow"
        lines.append((note.text, _url(lib, note.source_id)))
    if c.patch_test and not any(ASKS_PATCH_TEST.search(n.text) for n in c.notes):   # said once only
        lines.append(("Patch test it on a small area of skin first.", None))
    return lines


def _url(lib: Library, source_id: str | None) -> str | None:
    source = lib.sources.get(source_id) if source_id else None
    return source.url if source else None


def source_links(lib: Library, source_ids) -> list[tuple[str, str]]:
    """(citation, link) for each source ID, once each, in order."""
    return [(lib.sources[s].citation, lib.sources[s].url) for s in dict.fromkeys(source_ids) if s in lib.sources]


# ==========================================================
# The routine, grouped, and what it leaves out
# ==========================================================

RHYTHMS = [("daily", "Every day"), ("weekly", "Every week"), ("monthly", "Every month")]


def habit_links(lib: Library, ids: list[str]) -> list[tuple[str, str]]:
    """The link label and address of each source of 1 habit. The label is the
    author or body; 2 links with the same author also get their page titles."""
    cites = [lib.sources[i].citation.rstrip(".") for i in ids]
    heads = [c.split(". ")[0] for c in cites]
    return [(c.replace(". ", ", ", 1) if heads.count(h) > 1 else h, lib.sources[i].url)
            for c, h, i in zip(cites, heads, ids)]


def plan_for(profile: HairProfile, lib: Library, minutes: int | None, avoid: tuple = ()) -> Routine:
    """The routine for this profile. A time set with Shorter routine and every
    swapped-out card both still apply, whichever button came last."""
    if minutes is not None:
        return shorter(profile, lib, minutes, avoid)
    return plan_routine(profile, lib, avoid)


def full_minutes(profile: HairProfile, lib: Library, avoid: tuple = ()) -> int:
    """Minutes a week of the routine with no time limit: the most the time box offers."""
    routine = plan_routine(profile.model_copy(update={"minutes_per_week": None}), lib, avoid)
    return max(1, round(routine.minutes_per_week))


def spare_time_note(full: int, budget: float | None) -> str | None:
    """The note under the time box when the person's time is more than the full routine takes."""
    if budget is None or budget <= full:
        return None
    return (f"Your full routine takes about {full} minutes a week, which leaves you some time to spare. "
            "If you would like, the Good hair care habits below and the Swap buttons offer more to try.")


def group_steps(routine: Routine) -> list[tuple[str, list]]:
    """The routine's steps under Every day, Every week and Every month, leaving out empty groups."""
    return [(label, [s for s in routine.steps if s.rhythm == rhythm])
            for rhythm, label in RHYTHMS if any(s.rhythm == rhythm for s in routine.steps)]


def left_out_lines(routine: Routine, lib: Library) -> list[str]:
    """Each left-out card with its reasons, as the planner wrote them."""
    return [f"{card_name(lib.entries[i])}: {'; '.join(reasons)}."
            for i, reasons in sorted(routine.excluded.items(), key=lambda kv: card_name(lib.entries[kv[0]]))]


def kept_lines(routine: Routine) -> list[str]:
    return [f"{STEP_LABELS[s]}: your own product covers this step." for s in routine.kept]


def skipped_lines(routine: Routine) -> list[str]:
    return [f"{STEP_LABELS[s]}: {why}." for s, why in routine.skipped.items()]


# ==========================================================
# How this routine and this answer were checked
# ----------------------------------------------------------
# Each line is a Check with a status that code works out:
#   PASS    : the check passed
#   FAIL    : the check found a problem
#   BLOCKED : an input check stopped the message before any model saw it
#   NOTE    : a fact about the run, with nothing to pass or fail
# ==========================================================

@dataclass
class Check:
    name: str
    detail: str
    status: str

    def text(self) -> str:
        return f"{self.name}: {self.detail} {self.status}"


def carrier_ml(recipe: Recipe, lib: Library) -> float:
    """The carrier oil and butter in a recipe, in ml, as library.py counts it."""
    return sum(to_ml(i.amount, i.unit) for i in recipe.ingredients
               if i.entry_id in lib.entries and i.unit != "drops"
               and lib.entries[i.entry_id].ingredient_type in ("carrier_oil", "butter"))


def outcome_check(outcome: Outcome) -> Check:
    """The explainer's result as 1 check line."""
    if outcome.status == "passed":
        return Check("Explanations", "every reason passed the output check on the first try.", "PASS")
    if outcome.status == "revised":
        return Check("Explanations", f"the output check sent the first reasons back for "
                                     f"{len(outcome.problems)} problem{'s' if len(outcome.problems) != 1 else ''}, "
                                     "and the revision passed.", "PASS")
    return Check("Explanations", "no model reasons passed the checks, or the AI service didn't respond. "
                                 "Each step gives its card's own note.", "NOTE")


def routine_checks(routine: Routine, lib: Library, outcome: Outcome | None,
                   minutes_per_week: int | None) -> list[Check]:
    """Code's checks on 1 routine. They cover each card's weekly uses, each essential
    oil's drops, the left-out cards, the time and the explanations."""
    checks, uses = [], {}
    for s in routine.steps:
        for i in s.entry_ids:
            uses[i] = uses.get(i, 0) + s.times_per_week
    for i, n in uses.items():
        limit = lib.entries[i].rules.max_per_week
        checks.append(Check(card_name(lib.entries[i]), f"{how_often(n)}. Card limit: {how_often(limit)}.",
                            "PASS" if n <= limit + 1e-9 else "FAIL"))
    for s in routine.steps:
        recipe = lib.recipes[s.recipe_id]
        ml = carrier_ml(recipe, lib)
        for i in recipe.ingredients:
            entry = lib.entries.get(i.entry_id)
            if entry is not None and entry.dilution is not None and i.unit == "drops":
                allowed = max_drops(ml, limit_for(entry))
                checks.append(Check(card_name(entry),
                                    f"{format_amount(i.amount, 'drops')} in {format_amount(ml, 'ml', show_cups=False)} "
                                    f"of carrier oil. Calculator: up to {allowed}.",
                                    "PASS" if i.amount <= allowed else "FAIL"))
    used = set(uses) & set(routine.excluded)
    if used:
        detail = f"{', '.join(card_name(lib.entries[i]) for i in sorted(used))} is in the routine."
    elif routine.excluded:
        detail = f"none of the {len(routine.excluded)} left-out cards is in the routine."
    else:
        detail = "the profile leaves out no card."
    checks.append(Check("Left-out ingredients", detail, "FAIL" if used else "PASS"))
    if minutes_per_week is not None:
        checks.append(Check("Time", f"{minutes_text(routine.minutes_per_week)} a week. "
                                    f"Your time: {minutes_per_week} minutes.",
                            "PASS" if routine.minutes_per_week <= minutes_per_week else "FAIL"))
    if outcome is not None:
        checks.append(outcome_check(outcome))
    return checks


BLOCK_WORDS = {"injection": "instruction-override wording", "under_18": "under-18 wording",
               "red_flag": "a red flag for a dermatologist", "oral": "wording about eating or drinking"}
TOOL_WORDS = {"search_sources": "Searched the sources for", "look_up_card": "Read the card for",
              "dilution_drops": "Asked the dilution calculator for"}


def tool_line(call: str) -> str:
    """A tool call from the AskRecord in plain words."""
    name, _, args = call.partition("(")
    args = args[:-1] if args.endswith(")") else args
    args = args.replace(chr(39), "").replace("leave_on", "left on").replace("rinse_off", "washed out")
    return f"{TOOL_WORDS.get(name, name)} {args}."


def ask_checks(outcome: Outcome, record: AskRecord | None, agent: str, lib: Library) -> list[Check]:
    """Code's checks on 1 Ask answer, from the record of the run that wrote it."""
    if outcome.status.startswith("blocked"):
        kind = outcome.status.split(": ", 1)[1]
        return [Check("Input check", f"found {BLOCK_WORDS[kind]}. No model saw the question.", "BLOCKED")]
    checks = [Check("Input check", "no instruction-override, under-18, red flag or eating and drinking "
                                   "wording.", "PASS")]
    answer = outcome.output
    if answer is None or record is None:
        reason = ("this visit has used its AI calls" if "API error: CallLimit" in outcome.problems
                  else "the AI service didn't respond" if any(str(p).startswith("API error") for p in outcome.problems)
                  else "no answer passed the output check")
        checks.append(Check("Result", f"{reason}. The answer comes from the card text.", "NOTE"))
        return checks
    checks.append(Check("Answered by", f"{agent}.", "NOTE"))
    checks += [Check("Tool", tool_line(c), "NOTE") for c in record.calls]
    if answer.answered and not answer.source_ids:
        checks.append(Check("Sources", "the answer cites no source.", "FAIL"))
    for citation, sid in [(lib.sources[s].citation if s in lib.sources else s, s) for s in answer.source_ids]:
        checks.append(Check("Source", f"{citation} A tool returned it." if sid in record.sources
                            else f"{citation} No tool returned it.",
                            "PASS" if sid in record.sources else "FAIL"))
    given = drop_counts(answer.answer) + ([answer.drops] if answer.drops is not None else [])
    for n in dict.fromkeys(given):
        wrote = ", ".join(str(d) for d in record.drops) or "no count"
        checks.append(Check("Drops", f"the answer gives {n}. Calculator: {wrote}.",
                            "PASS" if n in record.drops else "FAIL"))
    problems = wording_problems(answer.answer, answer.source_ids, lib, amounts=agent == "Dilution agent")
    checks.append(Check("Wording", "no cure or growth claim, no advice to eat or drink, and no study "
                                   "wording without a study in people." if not problems else "; ".join(problems) + ".",
                        "FAIL" if problems else "PASS"))
    if outcome.status == "revised":
        checks.append(Check("First answer", f"the output check sent it back for: {'; '.join(outcome.problems)}.",
                            "NOTE"))
        checks.append(Check("Result", "the revision passed the output check.", "PASS"))
    else:
        checks.append(Check("Result", "the answer passed the output check on the first try.", "PASS"))
    return checks


# ==========================================================
# The call limit and the timeout, for each browser session
# ----------------------------------------------------------
# SessionHooks goes on every Supemi agent once. Each hook reads the Meter
# of the session that started the run from a ContextVar, and 2 sessions
# never share a count. The hook stops a run before its model call once the
# session has used config.MAX_CALLS_PER_SESSION calls, and safe_ask(),
# safe_explain() and safe_intake() then fall back to the library text.
# ==========================================================

class CallLimit(RuntimeError):
    """The session has used all its model calls."""


@dataclass
class Meter:
    limit: int = config.MAX_CALLS_PER_SESSION
    calls: int = 0
    record: AskRecord | None = None   # the AskRecord of the last Ask run
    agent: str = ""                   # the last agent that started

    def left(self) -> int:
        return max(0, self.limit - self.calls)


METER: ContextVar[Meter | None] = ContextVar("supemi_meter", default=None)


class SessionHooks(AgentHooks):
    async def on_start(self, context, agent) -> None:
        meter = METER.get()
        if meter is not None:
            meter.agent = agent.name
            if isinstance(context.context, AskRecord):
                meter.record = context.context

    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:
        meter = METER.get()
        if meter is None:
            return
        if meter.calls >= meter.limit:
            raise CallLimit(f"{meter.limit} calls used")
        meter.calls += 1


HOOKS = SessionHooks()


def install_hooks(agent_list) -> None:
    """The same SessionHooks on every agent. Running it twice changes nothing."""
    for agent in agent_list:
        agent.hooks = HOOKS


_LOOP: asyncio.AbstractEventLoop | None = None
_LOOP_LOCK = threading.Lock()


def agent_loop() -> asyncio.AbstractEventLoop:
    """1 event loop for every model call, on its own thread. The OpenAI client
    keeps its connections open between calls, and a connection belongs to the
    loop that opened it. A new loop for each call, as asyncio.run() makes,
    leaves the next call with a connection from a closed loop."""
    global _LOOP
    with _LOOP_LOCK:
        if _LOOP is None or _LOOP.is_closed():
            _LOOP = asyncio.new_event_loop()
            threading.Thread(target=_LOOP.run_forever, name="supemi-agents", daemon=True).start()
    return _LOOP


def run_metered(coro, meter: Meter, timeout: float | None = None):
    """Run 1 guarded call for 1 session on agent_loop(), with the timeout from
    config.py unless the call gives its own. Raises TimeoutError when the call
    takes longer."""
    limit = timeout or config.TIMEOUT_SECONDS

    async def main():
        METER.set(meter)                 # this task's own copy of the context
        return await asyncio.wait_for(coro, limit)
    return asyncio.run_coroutine_threadsafe(main(), agent_loop()).result()


def _over(meter: Meter, err: str) -> list[str]:
    return ["API error: CallLimit"] if meter.left() == 0 else [f"API error: {err}"]


def guarded_intake(text: str, lib: Library, meter: Meter) -> tuple[ProfileUpdate | None, Outcome]:
    """safe_intake() from 8.3 with the limit and the timeout. A blocked message never goes to a model."""
    if meter.left() == 0:                    # the input check still answers a blocked message
        return run_metered(safe_intake(text, lib), Meter(limit=0))
    try:
        return run_metered(safe_intake(text, lib), meter)
    except TimeoutError:
        return None, Outcome("Supemi could not read that message.", "API error", _over(meter, "TimeoutError"))


def guarded_follow_up(missing: list[str], meter: Meter) -> str:
    """The question agent's follow-up question, or follow_up_text() when the model fails."""
    if meter.left() == 0:
        return follow_up_text(missing)
    try:
        question = run_metered(ask_about(missing), meter)
        return question.strip() or follow_up_text(missing)
    except Exception:                        # API error, timeout or the call limit
        return follow_up_text(missing)


def guarded_explain(routine: Routine, profile: HairProfile, lib: Library, meter: Meter) -> Outcome:
    """safe_explain() from 8.3 with the limit and the timeout, or the card lines."""
    if not routine.steps:
        return Outcome("", "passed", output=explain_fallback(routine, lib))
    if meter.left() == 0:
        return Outcome("", "library text", ["API error: CallLimit"], explain_fallback(routine, lib))
    try:
        return run_metered(safe_explain(routine, profile, lib), meter)
    except TimeoutError:
        return Outcome("", "library text", _over(meter, "TimeoutError"), explain_fallback(routine, lib))


def guarded_ask(question: str, lib: Library, db, meter: Meter) -> Outcome:
    """safe_ask() from 8.3 with the limit and the timeout. The meter keeps the
    record and the agent of this question only."""
    outcome = _ask(question, lib, db, meter)
    outcome.text = plain_counts(outcome.text)
    return outcome


def _ask(question: str, lib: Library, db, meter: Meter) -> Outcome:
    """The Outcome before plain_counts() rewrites its text."""
    meter.record, meter.agent = None, ""
    if meter.left() == 0:
        outcome = run_metered(safe_ask(question, lib, db), Meter(limit=0))
        if outcome.status.startswith("blocked"):
            return outcome
        return Outcome(ask_fallback(question, lib), "library text", ["API error: CallLimit"])
    try:
        return run_metered(safe_ask(question, lib, db), meter)
    except TimeoutError:
        meter.record = None
        return Outcome(ask_fallback(question, lib), "library text", _over(meter, "TimeoutError"))


def fallback_notice(outcome: Outcome) -> str | None:
    """The label above a routine whose reasons come from the library, or None."""
    if outcome.status != "library text":
        return None
    if "API error: CallLimit" in outcome.problems:
        return NO_CALLS
    if any(str(p).startswith("API error") for p in outcome.problems):
        return NO_SERVICE
    return "The model's reasons did not pass Supemi's checks. The reasons below come from the library."


def follow_up_text(missing: list[str]) -> str:
    """The follow-up question code writes when the question agent cannot."""
    facts = [MISSING_WORDS[f] for f in missing]
    listed = facts[0] if len(facts) == 1 else ", ".join(facts[:-1]) + " and " + facts[-1]
    return f"Before Supemi builds your routine, please tell it {listed}."


# ==========================================================
# The printable copy
# ==========================================================

PRINT_STYLE = """
body { font-family: Georgia, serif; color: #3B3532; background: #FFFFFF; margin: 24px; font-size: 11pt; }
h1 { font-size: 18pt; margin: 0 0 4px; } h2 { font-size: 12pt; margin: 16px 0 6px; color: #914D2A; }
h3 { font-size: 11pt; margin: 10px 0 2px; } p, li { margin: 2px 0; line-height: 1.35; }
.small { font-size: 9pt; color: #6B625C; } .step { border-top: 1px solid #E6DCCD; padding-top: 6px; }
@media print { body { margin: 0; } a { color: #3B3532; } }
"""


def _e(text) -> str:
    return html.escape(str(text))


def download_html(routine: Routine, lib: Library, reasons: dict, used_library_text: bool) -> str:
    """The routine as 1 HTML file, made from the page's own text. Nothing about the person
    goes in it except the routine."""
    out = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
           "<meta name='viewport' content='width=device-width, initial-scale=1'>",
           f"<title>My Supemi routine</title><style>{PRINT_STYLE}</style></head><body>",
           "<h1>My Supemi routine</h1>",
           f"<p class='small'>For adults 18 and over. About {round(routine.minutes_per_week)} minutes a week. "
           "Patch test every new ingredient first.</p>"]
    if used_library_text:
        out.append("<p class='small'>The reasons come from the library cards.</p>")
    for label, steps in group_steps(routine):
        out.append(f"<h2>{_e(label)}</h2>")
        for s in steps:
            recipe = lib.recipes[s.recipe_id]
            out.append(f"<div class='step'><h3>{_e(STEP_LABELS[s.step])}: {_e(s.recipe_name)}</h3>")
            out.append(f"<p>{_e(how_often(s.times_per_week).capitalize())}, "
                       f"{_e(minutes_text(recipe.use_minutes))} each time.</p>")
            if s.step in reasons:
                out.append(f"<p><em>Why:</em> {_e(reasons[s.step])}</p>")
            out.append(f"<p><em>You need:</em> {_e('; '.join(recipe_lines(recipe)))}.</p>")
            out.append("<ol>" + "".join(f"<li>{_e(m)}</li>" for m in recipe.method) + "</ol>")
            out.append(f"<p class='small'>{_e(keeps_text(recipe))}</p>")
            cautions = [t for i in s.entry_ids for t, _ in caution_lines(lib.entries[i], lib)]
            if cautions:
                out.append(f"<p class='small'><em>Cautions:</em> {_e(' '.join(dict.fromkeys(cautions)))}</p>")
            out.append("</div>")
    lines = kept_lines(routine) + left_out_lines(routine, lib)
    if lines:
        out.append("<h2>Covered or left out</h2><ul>" + "".join(f"<li>{_e(x)}</li>" for x in lines) + "</ul>")
    out.append("<h2>Good hair care habits</h2><ul>")
    out += [f"<li><strong>{_e(t)}.</strong> {_e(x)}</li>" for t, x, _ in HABITS]
    out.append("</ul><p class='small'>Supemi gives no medical advice. Sudden or patchy hair loss, bleeding "
               "or a painful scalp needs a dermatologist.</p></body></html>")
    return "\n".join(out)
