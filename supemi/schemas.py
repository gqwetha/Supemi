# ==========================================================
# schemas.py : the shape of every card, recipe and profile
# ----------------------------------------------------------
# Defines:
#   - Literals    : IngredientType, Evidence, Route, Goal, Step, Unit, Equipment
#   - SourceInfo  : 1 row of data/sources.yaml (citation and link)
#   - Card        : CardSource, Tradition, Claim, Rules, DilutionCap, CautionNote,
#                   Cautions, Entry
#   - Recipe      : RecipeIngredient, Recipe
#   - HairProfile : what the intake collects (kept in the session only)
# library.py checks what needs more than 1 file, such as whether a cited entry exists.
# ==========================================================
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

IngredientType = Literal["herb", "essential_oil", "carrier_oil", "butter", "cleanser_clay", "grain_rinse"]
Evidence = Literal["studied_in_people", "lab_or_animal_only", "tradition_only", "community_practice"]
Route = Literal["topical", "oral"]
Goal = Literal["moisture", "length_retention", "scalp_care", "softness_shine", "cleansing", "strength"]
Step = Literal["pre_wash", "cleanse", "condition", "hydrate", "moisturize", "seal", "scalp_care"]
SourceUse = Literal["tradition", "research", "safety", "method", "frequency"]
AvoidIf = Literal["pregnancy", "breastfeeding", "broken_or_irritated_skin"]
Unit = Literal["tsp", "tbsp", "cups", "ml", "drops"]   # no grams, no kitchen scale
Equipment = Literal[                                   # the 8-item kitchen kit
    "measuring_spoons", "measuring_cup", "small_pot_or_kettle",
    "heatproof_jar_or_bowl", "strainer_or_cloth", "glass_jars_with_lids",
    "spray_bottle", "mixing_bowl_and_spoon",
]


class SourceInfo(BaseModel):
    source_id: str
    citation: str
    url: str


class CardSource(BaseModel):
    source_id: str                    # must exist in data/sources.yaml
    used_for: list[SourceUse]
    passages: list[str] = Field(min_length=1)  # word-for-word quotes from the full text, never an abstract

    @model_validator(mode="after")
    def quotes_have_text(self):
        if any(not p.strip() for p in self.passages):
            raise ValueError(f"{self.source_id}: a quoted passage cannot be blank")
        return self


class Tradition(BaseModel):
    people_or_region: str             # a named people or place, never "Africa" alone
    practice: str
    source_id: str


class Claim(BaseModel):
    goal: Optional[Goal] = None
    finding: str                      # written by the author, not by the model
    evidence: Evidence
    route: Route = "topical"
    population: Optional[str] = None  # who the study tested, e.g. "100 men aged 18 to 49"
    card_only: bool = False           # True: the card prints it, the model never restates it
    source_id: str

    @model_validator(mode="after")
    def name_the_people(self):
        if self.evidence == "studied_in_people" and not self.population:
            raise ValueError("a study in people needs its population named")
        return self


class Rules(BaseModel):
    routine_steps: list[Step] = Field(min_length=1)
    max_per_week: float = Field(gt=0, le=7)   # 7 = daily, 1 = weekly, 0.5 = twice a month
    max_days_in_a_row: Optional[int] = Field(default=None, gt=0)   # peppermint: EMA, 14 days at most
    minutes: int = Field(gt=0)                # hands-on time for 1 use
    note: str = ""                            # e.g. "as needed between washes"
    source_ids: list[str] = Field(min_length=1)  # where the frequency comes from


class DilutionCap(BaseModel):
    leave_on_pct: float = Field(gt=0, le=100)
    rinse_off_pct: Optional[float] = Field(default=None, gt=0, le=100)  # unset: use leave_on_pct
    source_id: str                    # the safety source for the limit itself


class CautionNote(BaseModel):
    text: str
    route: Route = "topical"
    source_id: Optional[str] = None   # unset for a basic instruction or a statement about the sources


class Cautions(BaseModel):
    allergens: list[str] = []
    avoid_if: list[AvoidIf] = []
    patch_test: bool = True
    notes: list[CautionNote] = []


class Entry(BaseModel):
    id: str
    common_names: list[str] = Field(min_length=1)
    botanical_name: str
    ingredient_type: IngredientType
    traditions: list[Tradition] = []  # may be empty (peppermint has no hair tradition source)
    claims: list[Claim] = []          # may be empty (castor, aloe, shea)
    preparation: list[str] = Field(min_length=1)
    rules: Rules
    dilution: Optional[DilutionCap] = None
    cautions: Cautions
    scent: Optional[str] = None       # only for strong smells
    sources: list[CardSource] = Field(min_length=1)

    @model_validator(mode="after")
    def check_card(self):
        listed = {s.source_id for s in self.sources}
        cited = ({t.source_id for t in self.traditions}
                 | {c.source_id for c in self.claims}
                 | {n.source_id for n in self.cautions.notes if n.source_id}
                 | set(self.rules.source_ids))
        if self.dilution:
            cited.add(self.dilution.source_id)
        unlisted = cited - listed
        if unlisted:
            raise ValueError(f"{self.id}: cited but not listed in sources: {sorted(unlisted)}")
        if self.ingredient_type == "essential_oil" and self.dilution is None:
            raise ValueError(f"{self.id}: an essential oil needs a dilution limit")
        if self.dilution and self.ingredient_type != "essential_oil":
            raise ValueError(f"{self.id}: only essential oils take a dilution limit")
        return self


WATER_BASED = {"water", "aloe"}    # aloe inner gel is mostly water


class RecipeIngredient(BaseModel):
    entry_id: str                     # a library entry ID, or "water"
    label: str                        # what the recipe line calls it, e.g. "fenugreek seeds"
    amount: float = Field(gt=0)
    unit: Unit


class Measure(BaseModel):
    amount: float = Field(gt=0)
    unit: Literal["tsp", "tbsp", "cups"]

    @model_validator(mode="after")
    def one_measuring_cup(self):
        if self.unit == "cups" and min(abs(self.amount - c) for c in (0.25, 1 / 3, 0.5, 1)) > 0.01:
            raise ValueError("a cup measure must be 1/4, 1/3, 1/2 or 1 cup")
        return self


class Recipe(BaseModel):
    id: str
    name: str
    routine_steps: list[Step] = Field(min_length=1)
    ingredients: list[RecipeIngredient] = Field(min_length=1)
    equipment: list[Equipment] = []   # a tool outside the kit fails validation
    method: list[str] = Field(min_length=1)  # name a tool only when the step depends on it
    prep_minutes: int = Field(ge=0)   # time to make 1 batch (0 = nothing to make ahead)
    use_minutes: int = Field(gt=0)    # time for 1 use on hair or scalp
    shelf_life_days: int = Field(ge=0)  # 0 = mix just before use; nothing is kept
    storage: str
    max_per_week: float = Field(gt=0, le=7)
    amount_basis: Literal["sourced", "community_practice"]  # where the amounts come from
    source_ids: list[str] = []
    shelf_life_source_ids: list[str] = []   # required when it keeps longer than 3 days
    measure: Optional[Measure] = None  # set: every amount is a whole count of this 1 measure

    @model_validator(mode="after")
    def check_units(self):
        has_water = any(i.entry_id in WATER_BASED for i in self.ingredients)
        uses_drops = any(i.unit == "drops" for i in self.ingredients)
        if uses_drops and (has_water or "spray_bottle" in self.equipment):
            raise ValueError(f"{self.id}: an essential oil does not dilute in water or a water-based gel, even when shaken; use a carrier oil")
        if uses_drops and any(i.unit == "cups" for i in self.ingredients):
            raise ValueError(f"{self.id}: give the carrier in tbsp or ml when the recipe has an essential oil")
        if self.amount_basis == "sourced" and not self.source_ids:
            raise ValueError(f"{self.id}: sourced amounts need a source")
        return self


class HairProfile(BaseModel):
    """None means the person has not said; the planner treats an unknown safety fact as a yes."""
    adult_confirmed: bool             # the library is for adults only
    pregnant: Optional[bool] = None
    breastfeeding: Optional[bool] = None
    broken_or_irritated_scalp: Optional[bool] = None
    allergies: Optional[list[str]] = None   # [] = no allergies; None = not asked yet
    goals: list[Goal] = []
    wash_days_per_month: Optional[int] = Field(default=None, ge=1, le=31)
    minutes_per_week: Optional[int] = Field(default=None, ge=0)
    kept_products: list[Step] = []    # steps the person covers with a product they keep
