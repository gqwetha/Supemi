# ==========================================================
# library.py : load the cards and recipes, then check them together
# ----------------------------------------------------------
# Defines:
#   - Library                  : sources, entries and recipes, keyed by ID
#   - load_library(root)       : reads data/, raises LibraryError on any problem
#   - check_library(lib)       : every problem found across files, as plain sentences
# Each file passes its own schema first (schemas.py); these checks need more than 1 file.
# ==========================================================
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import yaml

from supemi import config
from supemi.dilution import limit_for, max_drops
from supemi.schemas import WATER_BASED, Entry, Recipe, SourceInfo
from supemi.units import count_of, to_ml

MAX_FRIDGE_DAYS = 3        # water and gel recipes (owner decision Dec 17, community practice)


class LibraryError(ValueError):
    """Raised with the full list of problems, and 1 run reports them all."""


@dataclass
class Library:
    sources: dict[str, SourceInfo]
    entries: dict[str, Entry]
    recipes: dict[str, Recipe]


def _read(path: Path):
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_dir(folder: Path, model):
    items, problems = {}, []
    for path in sorted(folder.glob("*.yaml")):
        try:
            item = model(**_read(path))
        except Exception as err:            # schema errors name the field that failed
            problems.append(f"{path.name}: {err}")
            continue
        if item.id in items:
            problems.append(f"{path.name}: duplicate ID {item.id}")
        items[item.id] = item
    return items, problems


def check_library(lib: Library) -> list[str]:
    """Checks that need more than 1 file. An empty list means the library is clean."""
    problems = []
    for e in lib.entries.values():
        for s in e.sources:
            if s.source_id not in lib.sources:
                problems.append(f"{e.id}: source {s.source_id} is missing from sources.yaml")

    for r in lib.recipes.values():
        for sid in r.source_ids:
            if sid not in lib.sources:
                problems.append(f"{r.id}: source {sid} is missing from sources.yaml")
        has_water = any(i.entry_id in WATER_BASED for i in r.ingredients)
        used = [lib.entries.get(i.entry_id) for i in r.ingredients if i.entry_id != "water"]
        missing = [i.entry_id for i in r.ingredients if i.entry_id != "water" and i.entry_id not in lib.entries]
        if missing:
            problems.append(f"{r.id}: ingredients not in the library: {missing}")
            continue

        # Essential oils only in drops, and drops only on essential oils
        for i in r.ingredients:
            if i.entry_id == "water":
                if i.unit == "drops":
                    problems.append(f"{r.id}: only essential oils are measured in drops, not water")
                continue
            is_eo = lib.entries[i.entry_id].ingredient_type == "essential_oil"
            if is_eo and i.unit != "drops":
                problems.append(f"{r.id}: {i.entry_id} is an essential oil and must be measured in drops")
            if not is_eo and i.unit == "drops":
                problems.append(f"{r.id}: only essential oils are measured in drops, not {i.entry_id}")

        # No essential oil goes above its card's limit for this amount of carrier
        carrier_ml = sum(to_ml(i.amount, i.unit) for i in r.ingredients
                         if i.entry_id in lib.entries and i.unit != "drops"
                         and lib.entries[i.entry_id].ingredient_type in ("carrier_oil", "butter"))
        for i in r.ingredients:
            entry = lib.entries.get(i.entry_id)
            if entry is not None and entry.ingredient_type == "essential_oil" and i.unit == "drops":
                allowed = max_drops(carrier_ml, limit_for(entry))
                if i.amount > allowed:
                    problems.append(f"{r.id}: {i.amount:g} drops of {i.entry_id} in {carrier_ml:g} ml "
                                    f"is above the card's limit of {allowed} drops")

        # 2 or more essential oils share 1 limit: each oil's share of its own limit adds up to 1 at most
        oils = [(i, lib.entries[i.entry_id]) for i in r.ingredients
                if i.unit == "drops" and i.entry_id in lib.entries
                and lib.entries[i.entry_id].ingredient_type == "essential_oil"]
        if len(oils) > 1 and carrier_ml > 0:
            share = sum(Fraction(str(i.amount)) / (Fraction(str(carrier_ml)) * Fraction(str(limit_for(e)))
                                                    / 100 * config.DROPS_PER_ML) for i, e in oils)
            if share > 1:
                problems.append(f"{r.id}: the essential oils together use {float(share):.0%} of the limit, above 100%")

        # The recipe's steps and frequency keep within every card it uses
        steps = set().union(*(e.rules.routine_steps for e in used))
        for step in r.routine_steps:
            if step not in steps:
                problems.append(f"{r.id}: step {step} is not a routine step of any of its ingredients")
        for e in used:
            if r.max_per_week > e.rules.max_per_week:
                problems.append(f"{r.id}: {r.max_per_week:g} times a week is above {e.id}'s limit "
                                f"of {e.rules.max_per_week:g}")

        # A recipe that counts 1 measure uses whole counts only
        if r.measure:
            for i in r.ingredients:
                if i.unit != "drops" and not float(count_of(i.amount, i.unit, r.measure)).is_integer():
                    problems.append(f"{r.id}: {i.label} is not a whole number of {r.measure.unit}")

        # Up to 3 days in the fridge is community practice. A recipe with water keeps
        # no longer, and a longer shelf life needs a source
        if has_water and r.shelf_life_days > MAX_FRIDGE_DAYS:
            problems.append(f"{r.id}: a recipe with water keeps {MAX_FRIDGE_DAYS} days at most")
        if r.shelf_life_days > MAX_FRIDGE_DAYS and not r.shelf_life_source_ids:
            problems.append(f"{r.id}: a shelf life of {r.shelf_life_days} days needs a shelf life source")
        for sid in r.shelf_life_source_ids:
            if sid not in lib.sources:
                problems.append(f"{r.id}: source {sid} is missing from sources.yaml")
    return problems


def load_library(root: Path = config.DATA_DIR) -> Library:
    """Read and check the whole library; raise with every problem if any check fails."""
    sources, problems = {}, []
    for row in _read(root / "sources.yaml"):
        try:
            s = SourceInfo(**row)
            if s.source_id in sources:
                problems.append(f"sources.yaml: duplicate source_id {s.source_id}")
            sources[s.source_id] = s
        except Exception as err:
            problems.append(f"sources.yaml: {err}")
    entries, p1 = _load_dir(root / "ingredients", Entry)
    recipes, p2 = _load_dir(root / "recipes", Recipe)
    lib = Library(sources, entries, recipes)
    problems += p1 + p2 + check_library(lib)
    if problems:
        raise LibraryError("\n".join(problems))
    return lib
