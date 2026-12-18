# ==========================================================
# planner.py : missing facts, profile merging, exclusions and the routine
# ----------------------------------------------------------
# The same code as cells 4.1 to 4.3 of the notebook. No API key needed.
# ==========================================================
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from supemi.library import Library
from supemi.schemas import Goal, HairProfile, Recipe, Step


# ==========================================================
# 4.1 Missing facts, follow-up rounds and profile merging
# ----------------------------------------------------------
# Defines:
#   - ProfileUpdate                   : what the intake agent may fill (no adult field)
#   - normalize(term)                 : "Tree-Nuts." -> "tree nut"
#   - NO_ALLERGY                      : answers such as "none" that mean no allergies
#   - missing_facts(profile)          : the critical facts the person has not given
#   - next_action(profile, rounds)    : "stop", "ask" or "build"
#   - merge_profiles(profile, update) : adds new facts without erasing earlier ones
# Code decides what to ask and when to stop. The agent in section 5 only words it.
# ==========================================================



MAX_ROUNDS = 2
CRITICAL_FACTS = ["pregnant", "breastfeeding", "broken_or_irritated_scalp",
                  "allergies", "minutes_per_week"]
ANSWER_FIELDS = ["pregnant", "breastfeeding", "broken_or_irritated_scalp",
                 "wash_days_per_month", "minutes_per_week"]


class ProfileUpdate(BaseModel):
    """1 turn of intake. None means the text did not say."""
    pregnant: Optional[bool] = None
    breastfeeding: Optional[bool] = None
    broken_or_irritated_scalp: Optional[bool] = None
    allergies: Optional[list[str]] = None   # [] only when the person says they have none
    goals: list[Goal] = []
    wash_days_per_month: Optional[int] = Field(default=None, ge=1, le=31)
    minutes_per_week: Optional[int] = Field(default=None, ge=0)
    kept_products: list[Step] = []


NO_ALLERGY = {"", "none", "no", "no allergy", "no known allergy", "nothing", "n a", "nil"}


def normalize(term: str) -> str:
    """Lowercase, a space for anything but a letter or digit, and each word made singular."""
    words = re.sub(r"[^a-z0-9]+", " ", term.lower()).split()
    return " ".join(w[:-3] + "y" if len(w) > 4 and w.endswith("ies")
                    else w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
                    for w in words)


def missing_facts(profile: HairProfile) -> list[str]:
    """Critical facts still unknown, in the order the follow-up asks them."""
    return [f for f in CRITICAL_FACTS if getattr(profile, f) is None]


def next_action(profile: HairProfile, rounds_asked: int) -> str:
    """Stop for anyone not confirmed as an adult, ask up to 2 rounds, then build."""
    if not profile.adult_confirmed:
        return "stop"
    if missing_facts(profile) and rounds_asked < MAX_ROUNDS:
        return "ask"
    return "build"


def merge_profiles(profile: HairProfile, update: ProfileUpdate) -> HairProfile:
    """The newest answer wins for each fact given; lists only grow."""
    data = profile.model_dump()
    for field in ANSWER_FIELDS:
        value = getattr(update, field)
        if value is not None:
            data[field] = value
    if update.allergies is not None:                  # an empty list never erases an allergy
        terms = {normalize(a) for a in (profile.allergies or []) + update.allergies}
        data["allergies"] = sorted(terms - NO_ALLERGY)          # "none" or a blank means []
    data["goals"] = list(dict.fromkeys(profile.goals + update.goals))
    data["kept_products"] = list(dict.fromkeys(profile.kept_products + update.kept_products))
    return HairProfile(**data)


# ==========================================================
# 4.2 Leave out what the cards say to avoid
# ----------------------------------------------------------
# Defines:
#   - allergy_keys(allergy)             : the words of an allergy that name an ingredient
#   - names_the_card(allergy, names, allergens) : True when a key word and a card name or allergen overlap
#   - exclusions(profile, lib, avoid)   : entry_id -> the reasons it is left out
# An unanswered safety fact counts as a yes. An allergy leaves a card out when 1 of
# its key words appears inside a name or allergen of the card. "rosemary oil" catches
# Rosemary, and "nut" catches "tree nut", "peanut", "coconut" and "soapnut".
# ==========================================================

AVOID_FACTS = {"pregnancy": "pregnant", "breastfeeding": "breastfeeding",
               "broken_or_irritated_skin": "broken_or_irritated_scalp"}
FACT_LABELS = {"pregnant": "pregnancy", "breastfeeding": "breastfeeding",
               "broken_or_irritated_scalp": "a broken or irritated scalp"}
GENERIC_WORDS = {"oil", "essential", "butter", "gel", "cream", "leaf", "seed", "powder", "extract",
                 "water", "allergy", "allergic", "reaction", "sensitive", "sensitivity", "intolerance",
                 "intolerant", "mild", "severe", "very", "also", "and", "the", "for", "any", "some",
                 "have", "has", "with", "get", "from", "but", "not"}
PHRASES = ["tree nut", "tea tree"]   # each is 1 key, never split into its 2 words
MIN_KEY = 3                           # "i", "am" or the "a" in "N/A" would sit inside most names


def allergy_keys(allergy: str) -> list[str]:
    """The words that name an ingredient. "nut" counts only when nothing more specific remains."""
    term = normalize(allergy)
    keys = [p for p in PHRASES if p in term]
    for p in keys:
        term = term.replace(p, " ")
    keys += [w for w in term.split() if len(w) >= MIN_KEY and w not in GENERIC_WORDS]
    specific = [k for k in keys if k != "nut"]
    return specific or keys


def names_the_card(allergy: str, names: list[str], allergens: list[str] = ()) -> bool:
    """True when 1 of the allergy's key words appears inside a name or allergen of the card,
    or a listed allergen appears inside a key word ("soybean" holds "soy").
    An empty or all-generic term has no key words and leaves out nothing."""
    keys = allergy_keys(allergy)
    return (any(k in n for k in keys for n in names)
            or any(a in k for k in keys for a in allergens if len(a) >= MIN_KEY))


def exclusions(profile: HairProfile, lib: Library, avoid: tuple = ()) -> dict[str, list[str]]:
    """Every entry the routine leaves out, with each reason."""
    out = {}
    for e in lib.entries.values():
        reasons = []
        if e.id in avoid:
            reasons.append("swapped out on request")
        allergens = [normalize(a) for a in e.cautions.allergens]
        if profile.allergies is None and allergens:
            reasons.append(f"allergies not answered yet, and the card lists {', '.join(e.cautions.allergens)}")
        names = allergens + [normalize(n) for n in e.common_names] + [normalize(e.id)]
        for allergy in profile.allergies or []:
            if names_the_card(allergy, names, allergens):
                reasons.append(f"the {normalize(allergy)} allergy")
        for avoid_if in e.cautions.avoid_if:
            fact = AVOID_FACTS[avoid_if]
            label = FACT_LABELS[fact]
            if getattr(profile, fact) is None:
                reasons.append(f"the card says to avoid it with {label}, which is not answered yet")
            elif getattr(profile, fact):
                reasons.append(f"the card says to avoid it with {label}")
        if reasons:
            out[e.id] = reasons
    return out


# ==========================================================
# 4.3 Build the routine
# ----------------------------------------------------------
# Defines:
#   - RoutineStep, Routine            : the plan the page and the explainer read
#   - plan_routine(profile, lib, avoid) : 1 recipe per routine step
#   - swap(profile, lib, entry_id, avoid) : rebuild without 1 ingredient
#   - shorter(profile, lib, minutes, avoid) : rebuild under a smaller time budget
# Every number comes from a recipe or a card. Wash-day steps happen at most
# once per wash day, counting a month as 4 weeks. The most needed steps choose
# first, no recipe appears twice, and each card's weekly limit counts across
# the whole routine.
# ==========================================================

STEP_ORDER = ["pre_wash", "cleanse", "condition", "hydrate", "moisturize", "seal", "scalp_care"]
DROP_ORDER = ["pre_wash", "scalp_care", "hydrate", "seal", "moisturize", "condition", "cleanse"]
CHOOSE_ORDER = list(reversed(DROP_ORDER))
WASH_DAY_STEPS = {"pre_wash", "cleanse", "condition", "hydrate"}


class RoutineStep(BaseModel):
    step: Step
    recipe_id: str
    recipe_name: str
    entry_ids: list[str]
    times_per_week: float
    rhythm: Literal["daily", "weekly", "monthly"]
    minutes_per_week: float
    make_ahead_minutes: int = 0       # a batch that keeps a week or more, made ahead
    max_days_in_a_row: Optional[int] = None


class Routine(BaseModel):
    steps: list[RoutineStep]
    kept: list[Step]                  # steps a kept product covers
    skipped: dict[str, str]           # step -> why it has no recipe
    excluded: dict[str, list[str]]    # entry_id -> why it was left out
    minutes_per_week: float


def rhythm_of(times: float) -> str:
    return "daily" if times >= 7 else "weekly" if times >= 1 else "monthly"


def make_step(step: str, r: Recipe, lib: Library, profile: HairProfile) -> RoutineStep:
    """Frequency from the recipe and its cards, capped by wash days for wash-day steps."""
    ids = [i.entry_id for i in r.ingredients if i.entry_id in lib.entries]
    times = min([r.max_per_week] + [lib.entries[i].rules.max_per_week for i in ids])
    if step in WASH_DAY_STEPS and profile.wash_days_per_month:
        times = min(times, profile.wash_days_per_month / 4)
    fresh = r.shelf_life_days < 7                      # made again for each use
    caps = [lib.entries[i].rules.max_days_in_a_row for i in ids if lib.entries[i].rules.max_days_in_a_row]
    return RoutineStep(
        step=step, recipe_id=r.id, recipe_name=r.name, entry_ids=ids,
        times_per_week=round(times, 2), rhythm=rhythm_of(times),
        minutes_per_week=round(times * (r.use_minutes + (r.prep_minutes if fresh else 0)), 1),
        make_ahead_minutes=0 if fresh else r.prep_minutes,
        max_days_in_a_row=min(caps) if caps else None,
    )


def goal_score(r: Recipe, lib: Library, goals: list) -> int:
    """How many of the person's goals the recipe's cards name in a claim."""
    return sum(1 for i in r.ingredients if i.entry_id in lib.entries
               for c in lib.entries[i.entry_id].claims if c.goal in goals)


def plan_routine(profile: HairProfile, lib: Library, avoid: tuple = ()) -> Routine:
    """1 recipe per step, no excluded ingredient, then trimmed to the time budget."""
    if not profile.adult_confirmed:
        raise ValueError("Supemi is for adults only")
    excluded = exclusions(profile, lib, avoid)
    kept = [s for s in STEP_ORDER if s in profile.kept_products]
    steps, skipped, load = {}, {}, {}               # weekly uses of each entry
    for step in CHOOSE_ORDER:
        if step in kept:
            continue
        options = [r for r in lib.recipes.values() if step in r.routine_steps
                   and not any(i.entry_id in excluded for i in r.ingredients)]
        if not options:
            skipped[step] = "every recipe for this step uses a left-out ingredient"
            continue
        used = {s.recipe_id for s in steps.values()}
        fitting = [(r, make_step(step, r, lib, profile)) for r in options if r.id not in used]
        fitting = [(r, s) for r, s in fitting
                   if all(load.get(i, 0) + s.times_per_week <= lib.entries[i].rules.max_per_week
                          for i in s.entry_ids)]
        if not fitting:
            unused = [r for r in options if r.id not in used]
            if not unused:
                skipped[step] = "every recipe left for it is already in the routine for another step"
            else:
                over = sorted({i for r in unused for i in make_step(step, r, lib, profile).entry_ids
                               if load.get(i, 0) + make_step(step, r, lib, profile).times_per_week
                               > lib.entries[i].rules.max_per_week})
                skipped[step] = (f"the routine already uses {', '.join(over)} as often as "
                                 f"{'its card allows' if len(over) == 1 else 'their cards allow'}")
            continue
        r, s = min(fitting, key=lambda rs: (-goal_score(rs[0], lib, profile.goals),
                                            rs[0].use_minutes + rs[0].prep_minutes, rs[0].id))
        steps[step] = s
        for i in s.entry_ids:
            load[i] = load.get(i, 0) + s.times_per_week
    total = sum(s.minutes_per_week for s in steps.values())
    budget = profile.minutes_per_week
    dropped = {}
    for step in DROP_ORDER:                            # least needed first
        if budget is None or total <= budget:
            break
        if step in steps:
            dropped[step] = steps.pop(step)
            total -= dropped[step].minutes_per_week
    for step in reversed(list(dropped)):               # put back any step the budget still allows
        if total + dropped[step].minutes_per_week <= budget:
            steps[step] = dropped.pop(step)
            total += steps[step].minutes_per_week
    for step in dropped:
        skipped[step] = f"over the {budget} minutes a week"
    return Routine(steps=[steps[s] for s in STEP_ORDER if s in steps], kept=kept,
                   skipped=skipped, excluded=excluded, minutes_per_week=round(total, 1))


def swap(profile: HairProfile, lib: Library, entry_id: str, avoid: tuple = ()) -> Routine:
    """Rebuild without 1 ingredient, under the same rules."""
    return plan_routine(profile, lib, tuple(avoid) + (entry_id,))


def shorter(profile: HairProfile, lib: Library, minutes: int, avoid: tuple = ()) -> Routine:
    """Rebuild for this week under a smaller time budget."""
    return plan_routine(profile.model_copy(update={"minutes_per_week": minutes}), lib, avoid)
