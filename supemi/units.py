# ==========================================================
# units.py : kitchen measures in, everyday equivalents out
# ----------------------------------------------------------
# Defines:
#   - to_ml(amount, unit, ml_per_cup)  : tsp, tbsp, cups or ml as ml
#   - spoons(amount)                   : 0.5 -> "1/2", 0.6 -> "2/3", nearest kitchen fraction
#   - format_amount(amount, unit)      : "1/2 cup (about 8 tbsp / 120 ml)"
#   - format_count(amount, unit, m)    : 1.25 cups counted in quarter cups -> "5 quarter cups"
# Conversions come from config.py: 1 tsp = 5 ml, 1 tbsp = 15 ml, 1 cup = 240 ml.
# ==========================================================
from fractions import Fraction

from supemi import config

ML_PER_UNIT = {"tsp": config.ML_PER_TSP, "tbsp": config.ML_PER_TBSP, "ml": 1}


def to_ml(amount: float, unit: str, ml_per_cup: float = config.ML_PER_CUP) -> float:
    """Volume in ml. Drops have no fixed volume and raise an error."""
    if unit == "cups":
        return amount * ml_per_cup
    if unit in ML_PER_UNIT:
        return amount * ML_PER_UNIT[unit]
    raise ValueError(f"{unit} has no fixed volume in ml")


CUP_WORDS = {Fraction(1, 4): "quarter cup", Fraction(1, 3): "third cup",
             Fraction(1, 2): "half cup", Fraction(1): "cup"}


def count_of(amount: float, unit: str, measure) -> float:
    """How many of the recipe's 1 measure an amount takes."""
    return to_ml(amount, unit) / to_ml(measure.amount, measure.unit)


def format_count(amount: float, unit: str, measure) -> str:
    """e.g. '5 quarter cups' or '10 tbsp'."""
    n = _number(count_of(amount, unit, measure))
    if measure.unit == "cups":
        word = CUP_WORDS.get(Fraction(measure.amount).limit_denominator(4))
        if word is None:
            raise ValueError(f"{measure.amount} cup is not a standard measuring cup")
        return f"{n} {word}{'s' if n != '1' else ''}"
    return f"{_number(measure.amount * float(n))} {measure.unit}"


KITCHEN_FRACTIONS = [Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(1, 3), Fraction(1, 2),
                     Fraction(2, 3), Fraction(3, 4), Fraction(1)]


def spoons(amount: float) -> str:
    """A kitchen-style number: whole part plus the nearest spoon or cup fraction."""
    whole, rest = divmod(Fraction(amount).limit_denominator(1000), 1)
    part = min(KITCHEN_FRACTIONS, key=lambda f: abs(f - rest))   # ties go to the smaller fraction
    whole += part // 1
    part %= 1
    if part == 0:
        return str(int(whole))
    text = f"{part.numerator}/{part.denominator}"
    return f"{int(whole)} {text}" if whole else text


def _number(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")      # 5 -> "5", 2.5 -> "2.5", 1.25 -> "1.25"


def format_amount(amount: float, unit: str, show_cups: bool = True) -> str:
    """Display 1 stored amount with its everyday equivalents."""
    if unit == "drops":
        return f"{_number(amount)} drop{'s' if amount != 1 else ''}"
    ml = to_ml(amount, unit)
    if unit == "cups":
        word = "cup" if amount <= 1 else "cups"
        return f"{spoons(amount)} {word} (about {_number(ml / config.ML_PER_TBSP)} tbsp / {_number(ml)} ml)"
    if unit == "tbsp":
        return f"{spoons(amount)} tbsp ({_number(ml)} ml)"
    if unit == "tsp":
        return f"{spoons(amount)} tsp ({_number(ml)} ml)"
    tbsp = ml / config.ML_PER_TBSP
    if show_cups and ml >= config.ML_PER_CUP / 4:
        cups = ml / config.ML_PER_CUP
        word = "cup" if cups < 1 or spoons(cups) == "1" else "cups"
        return f"{_number(ml)} ml (about {spoons(cups)} {word})"
    if tbsp >= 1:
        return f"{_number(ml)} ml (about {spoons(tbsp)} tbsp)"
    return f"{_number(ml)} ml (about {spoons(ml / config.ML_PER_TSP)} tsp)"
