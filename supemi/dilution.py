# ==========================================================
# dilution.py : essential oil drops from the card's own limit
# ----------------------------------------------------------
# Defines:
#   - max_drops(carrier_ml, limit_pct)  : floor(ml x % / 100 x DROPS_PER_ML)
#   - min_carrier(limit_pct)            : smallest spoon measure that allows 1 drop
#   - limit_for(entry, use)             : the card's leave-on or rinse-off limit
#   - dilute(entry, amount, unit, use)  : DilutionResult with drops and a plain message
# The limits come from each card; this file does the arithmetic only.
# ==========================================================
import math
from dataclasses import dataclass
from fractions import Fraction

from supemi import config
from supemi.schemas import Entry
from supemi.units import format_amount, to_ml

DROP_NOTE = "Drop size varies between bottles. Treat the count as a ceiling."
SPOON_STEPS = [(1, "tsp"), (2, "tsp"), (1, "tbsp")]   # then whole tablespoons


def max_drops(carrier_ml: float, limit_pct: float) -> int:
    """Largest whole number of drops that keeps the blend at or under the limit."""
    exact = (Fraction(str(carrier_ml)) * Fraction(str(limit_pct)) / 100
             * config.DROPS_PER_ML)
    return math.floor(exact)


def min_carrier(limit_pct: float) -> tuple[float, str]:
    """Smallest kitchen measure of carrier oil that allows at least 1 drop."""
    need_ml = 100 / (limit_pct * config.DROPS_PER_ML)
    for amount, unit in SPOON_STEPS:
        if to_ml(amount, unit) >= need_ml:
            return amount, unit
    return math.ceil(need_ml / config.ML_PER_TBSP), "tbsp"


def limit_for(entry: Entry, use: str = "leave_on") -> float:
    """Leave-on limit, or the card's rinse-off limit for a rinse-off use."""
    if entry.dilution is None:
        raise ValueError(f"{entry.id} is not an essential oil")
    if use not in ("leave_on", "rinse_off"):
        raise ValueError(f"use must be leave_on or rinse_off, not {use}")
    if use == "rinse_off" and entry.dilution.rinse_off_pct:
        return entry.dilution.rinse_off_pct
    return entry.dilution.leave_on_pct


@dataclass
class DilutionResult:
    entry_id: str
    carrier_ml: float
    limit_pct: float
    use: str
    drops: int
    message: str


def dilute(entry: Entry, amount: float, unit: str, use: str = "leave_on",
           ml_per_cup: float = config.ML_PER_CUP) -> DilutionResult:
    """Maximum drops of this oil for a given amount of carrier oil."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount <= 0:
        raise ValueError("the carrier amount must be a number greater than 0")
    limit = limit_for(entry, use)
    carrier_ml = to_ml(amount, unit, ml_per_cup)
    drops = max_drops(carrier_ml, limit)
    name = entry.common_names[0]
    carrier = (format_amount(amount, unit) if unit != "cups"
               else f"{amount:g} cup{'s' if amount != 1 else ''} ({carrier_ml:g} ml)")
    if drops == 0:
        need, need_unit = min_carrier(limit)
        message = (f"{carrier} of carrier oil is too little for even 1 drop of {name} "
                   f"at the {limit:g}% limit. Use at least {format_amount(need, need_unit)} of carrier oil.")
    else:
        message = (f"Up to {drops} drop{'s' if drops != 1 else ''} of {name} in {carrier} "
                   f"of carrier oil keeps the blend at or under the {limit:g}% limit.")
    if unit == "cups" and ml_per_cup != config.ML_PER_CUP:
        message += f" Cups counted as {ml_per_cup:g} ml for safety."
    return DilutionResult(entry.id, carrier_ml, limit, use, drops, f"{message} {DROP_NOTE}")
