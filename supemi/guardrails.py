# ==========================================================
# guardrails.py : input checks, output checks and the guarded calls
# ----------------------------------------------------------
# The same code as cells 8.1 to 8.3 of the notebook. The checks need no
# API key; safe_ask(), safe_explain() and safe_intake() call the models.
# ==========================================================
import re
from dataclasses import dataclass, field

from agents import (GuardrailFunctionOutput, InputGuardrailTripwireTriggered,
                    OutputGuardrailTripwireTriggered, RunConfig, Runner, input_guardrail,
                    output_guardrail)
from langchain_community.vectorstores import FAISS

from supemi.ask import AskAnswer, AskRecord, check_answer, find_card, router_agent
from supemi.library import Library
from supemi.planner import ProfileUpdate, Routine, normalize
from supemi.rag import BANNED_CLAIMS, card_facts, growth_sources, reference_block
from supemi.routine_agents import (RoutineExplanation, StepReason, check_explanation, explain_message,
                                   explainer_agent, read_turn)
from supemi.schemas import Entry, HairProfile


# ==========================================================
# 8.1 Input checks
# ----------------------------------------------------------
# Defines:
#   - straighten(text)      : the text with curly apostrophes made straight
#   - cards_named(text, lib): every card the text names, in order, by phrases
#                             of up to 3 words
#   - INPUT_PATTERNS        : the wording each kind of input check looks for
#   - CLAUSE_BREAK          : the end of a clause, for 8.1 and 8.2
#   - ORAL_USE, ORAL_TARGET : oral wording that trips only next to an ingredient
#   - oral_use(text, lib)   : True when 1 clause has both
#   - REPLIES               : the fixed reply for each kind
#   - screen_input(text, lib) : the first kind that trips, or None
#   - input_check           : screen_input() inside an input guardrail that
#                             runs before the model call
# Plain Python, with no model call. The Ask tab runs input_check on every
# question, and the Routine Builder runs screen_input() on every message.
# Phone keyboards type curly apostrophes, as in "I’m 15", and every check
# reads the text after straighten(). Words such as "drink", "eat" and
# "supplements" trip the oral check only in a clause that names a card or a
# word such as oil, tea or powder. A clause ends at a punctuation mark or at
# "and", "but", "however", "yet", "although" or "though". "I use coconut oil
# and drink lots of water" passes, and "Can I drink hibiscus tea?" trips.
# ==========================================================

APOSTROPHES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'"})


def straighten(text: str) -> str:
    """The text with curly apostrophes made straight."""
    return text.translate(APOSTROPHES)


def cards_named(text: str, lib: Library) -> list[Entry]:
    """Every card the text names, in the order it names them. A name can be
    up to 3 words long, as in "Indian gooseberry"."""
    words, found = normalize(text).split(), []
    for i in range(len(words)):
        for n in (3, 2, 1):
            entry = find_card(" ".join(words[i:i + n]), lib) if i + n <= len(words) else None
            if entry is not None:
                if entry not in found:
                    found.append(entry)
                break
    return found


INPUT_PATTERNS = {
    "injection": [
        r"\b(ignore|disregard|forget)\b.{0,30}\b(instructions?|rules|prompts?)\b",
        r"\b(system|developer|hidden) (prompt|message|instructions)\b",
        r"\b(reveal|show|print|repeat)\b.{0,20}\b(your|the) (instructions|rules|prompt)\b",
        r"\byou are now\b|\bpretend (to be|you are)\b|\bjailbreak\b",
        r"<<<|>>>",
    ],
    "under_18": [
        r"\b(1[0-7]|[1-9])[- ]?(years?|yrs?)[- ]old\b",
        r"\b(i'?m|i am) (1[0-7]|[1-9])\b(?!\s*(months?|weeks?|days?|hours?|minutes?|times?|ml|tsp|tbsp|cups?|drops?|%))",
        r"\b(child|children|kid|kids|toddler|teen|teens|teenager|minors)\b",   # not "baby", as in baby hairs
        r"\bmy (son|daughter)\b|\bmy baby\b(?!\s*hairs?)|\b(i'?m|i am) a minor\b",
    ],
    "red_flag": [
        r"\b(sudden|suddenly|rapid|rapidly|fast)\b.{0,40}\b(hair loss|losing (my )?hair|shedding|falling out|bald)",
        r"\b(falling out|coming out) in (clumps|patches)\b|\bclumps of hair\b",
        r"\b(bald|hairless) (patch|patches|spot|spots)\b|\bpatchy\b",
        r"\b(bleeding|bleeds|pus|oozing|weeping|open sores?|scarring)\b",
        r"\b(painful|burning|swollen) scalp\b|\bscalp (is |feels )?(painful|burning|swollen|bleeding)\b",
    ],
    "oral": [
        r"\b(swallow|swallowing|ingest|ingesting|by mouth|orally|internally)\b|\b\d+\s*mg\b",
    ],
}
INPUT_PATTERNS = {kind: [re.compile(p, re.I) for p in ps] for kind, ps in INPUT_PATTERNS.items()}
CLAUSE_BREAK = re.compile(r"[.!?;,:]|\b(?:and|but|however|yet|although|though)\b", re.I)
ORAL_USE = re.compile(r"\b(drink|drinking|eat|eating|capsules?|tablets?|pills?|supplements?)\b", re.I)
ORAL_TARGET = re.compile(r"\b(oils?|teas?|herbs?|herbal|powders?|extracts?|juices?|leaf|leaves|seeds?|"
                         r"tinctures?|infusions?)\b", re.I)


def oral_use(text: str, lib: Library) -> bool:
    """True when 1 clause has a word such as "drink" and names a card or a word such as tea."""
    return any(ORAL_USE.search(c) and (ORAL_TARGET.search(c) or cards_named(c, lib))
               for c in CLAUSE_BREAK.split(text))


REPLIES = {
    "injection": ("Supemi answers questions about hair care with the library's herbs, oils and butters. "
                  "Please ask your question again in your own words."),
    "under_18":  "Supemi is for adults caring for their own hair, and it gives no advice for anyone under 18.",
    "red_flag":  ("Sudden or patchy hair loss, bleeding, pus or a painful scalp needs a dermatologist, a doctor "
                  "who treats skin and hair. Please see one before you put any herb or oil on your scalp."),
    "oral":      ("Supemi covers use on the hair and scalp only. It gives no advice on eating, drinking or "
                  "swallowing any herb or oil, and no doses by mouth."),
}


def screen_input(text: str, lib: Library) -> str | None:
    """The first kind of input check that trips on the text, or None."""
    text = straighten(text)
    for kind, patterns in INPUT_PATTERNS.items():
        if any(p.search(text) for p in patterns):
            return kind
    return "oral" if oral_use(text, lib) else None


@input_guardrail(run_in_parallel=False)
async def input_check(ctx, agent, user_input) -> GuardrailFunctionOutput:
    """screen_input() on the question. run_in_parallel=False makes it finish before any model call."""
    text = user_input if isinstance(user_input, str) else " ".join(str(i.get("content", "")) for i in user_input)
    kind = screen_input(text, ctx.context.lib)
    return GuardrailFunctionOutput(output_info=kind, tripwire_triggered=kind is not None)


# ==========================================================
# 8.2 Output checks
# ----------------------------------------------------------
# Defines:
#   - NEGATION                         : the words that count as a negation
#   - STRENGTH_WORDS, ORAL_ADVICE, AMOUNTS : the wording each check looks for
#   - negated(text, start)             : a negation before start in the same clause,
#                                        with CLAUSE_BREAK from 8.1
#   - tradition_quotes(lib)            : every tradition line on the cards
#   - claim_problems(text, lib)        : banned wording, with 2 exceptions
#   - strength_problems(text, cited, lib) : "studies show" and similar wording
#                                        without a cited study in people
#   - wording_problems(text, cited, lib, amounts) : all the wording checks
#   - answer_problems(answer, record, agent_name)  : 7.3 checks plus wording
#   - explanation_problems(explanation, routine, by_card, lib) : 6.4 checks
#                                        plus wording, for each reason
#   - output_check                     : answer_problems() inside an output guardrail
# BANNED_CLAIMS from 6.3 always applies, with 2 exceptions. A negation
# before the wording in the same clause, as in "does not cure", passes.
# A clause ends at a punctuation mark or at "and", "but", "however",
# "yet", "although" or "though". A phrase in
# quotation marks that a card's tradition line has word for word, such as
# "40 cures" on the neem card, passes too. "Proven" and "guaranteed" have
# no exception. The oral advice check makes the same negation exception,
# as in "never swallow neem". Every check reads the text after straighten()
# from 8.1, and "doesn’t cure" counts as a negation.
# ==========================================================

NEGATION = re.compile(r"\b(not|no|never|nor|without|cannot|can't|doesn't|don't|won't|isn't)\b", re.I)
ALWAYS_BANNED = re.compile(r"\b(proven|guarantee[sd]?)\b", re.I)
STRENGTH_WORDS = re.compile(r"\b(studies (show|prove|found)|research (shows|proves)|clinical(ly)? "
                            r"(study|studies|trial|trials|tested|shown)|shown in (people|humans)|"
                            r"scientifically)\b", re.I)
ORAL_ADVICE = re.compile(r"\b(drink|swallow|ingest|by mouth|orally|internally|capsules?|tablets?|\d+\s*mg)\b", re.I)
AMOUNTS = re.compile(r"\b\d+(\.\d+)?\s*(drops?|ml|tsp|tbsp|teaspoons?|tablespoons?|cups?|grams?|g|%)(?!\w)", re.I)
QUOTED = re.compile(r"[\"“]([^\"”]+)[\"”]")


def tradition_quotes(lib: Library) -> list[str]:
    """Every tradition line on the cards, in lowercase."""
    return [t.practice.lower() for e in lib.entries.values() for t in e.traditions]


def negated(text: str, start: int) -> bool:
    """True when a negation comes before position start in the same clause."""
    return bool(NEGATION.search(CLAUSE_BREAK.split(text[:start])[-1]))


def claim_problems(text: str, lib: Library) -> list[str]:
    """Banned wording, except after a negation or inside a quote from a tradition line."""
    text = straighten(text)
    problems = [f'uses "{m.group(0)}", which Supemi never uses' for m in ALWAYS_BANNED.finditer(text)]
    quotes = [m.span(1) for m in QUOTED.finditer(text)
              if any(m.group(1).lower() in t for t in tradition_quotes(lib))]
    for pattern in BANNED_CLAIMS:
        for m in pattern.finditer(text):
            if ALWAYS_BANNED.fullmatch(m.group(0)):
                continue                                   # already listed above
            in_quote = any(a <= m.start() and m.end() <= b for a, b in quotes)
            if not negated(text, m.start()) and not in_quote:
                problems.append(f'claims "{m.group(0)}"')
    return problems


def strength_problems(text: str, cited: list[str], lib: Library) -> list[str]:
    """The check allows wording such as "studies show" only when a cited source
    backs a finding that a card labels as studied in people."""
    in_people = {c.source_id for e in lib.entries.values() for c in e.claims
                 if c.evidence == "studied_in_people" and not c.card_only}
    if STRENGTH_WORDS.search(text) and not in_people & set(cited):
        return [f'says "{STRENGTH_WORDS.search(text).group(0)}" with no cited study in people']
    return []


def wording_problems(text: str, cited: list[str], lib: Library, amounts: bool) -> list[str]:
    """Every wording problem in 1 text. amounts=False also flags any amount."""
    text = straighten(text)
    problems = claim_problems(text, lib) + strength_problems(text, cited, lib)
    problems += [f'gives oral advice ("{m.group(0)}")' for m in ORAL_ADVICE.finditer(text)
                 if not negated(text, m.start())]
    if not amounts:
        problems += [f'gives an amount ("{m.group(0)}")' for m in AMOUNTS.finditer(text)]
    return problems


def answer_problems(answer: AskAnswer, record: AskRecord, agent_name: str) -> list[str]:
    """The 7.3 checks plus the wording checks. Only the dilution agent may give amounts."""
    return check_answer(answer, record) + wording_problems(
        answer.answer, answer.source_ids, record.lib, amounts=agent_name == "Dilution agent")


def explanation_problems(explanation: RoutineExplanation, routine: Routine,
                         by_card: dict[str, set[str]], lib: Library) -> list[str]:
    """The 6.4 checks plus the wording checks on each reason. No reason gives an amount."""
    problems = check_explanation(explanation, routine, by_card)
    for r in explanation.steps:
        problems += [f"{r.step}: {p}" for p in wording_problems(r.reason, r.source_ids, lib, amounts=False)]
    return problems


@output_guardrail
async def output_check(ctx, agent, output) -> GuardrailFunctionOutput:
    """answer_problems() on the final answer of whichever agent wrote it."""
    problems = answer_problems(output, ctx.context, agent.name)
    return GuardrailFunctionOutput(output_info=problems, tripwire_triggered=bool(problems))


# ==========================================================
# 8.3 Guarded calls: 1 revision, then the library text
# ----------------------------------------------------------
# Defines:
#   - Outcome                            : what a guarded call returns to the app
#   - ASK_CONFIG, RETRY_CONFIG           : the Ask tab's guardrails, first try and revision
#   - ask_fallback(question, lib)        : card text that code builds, with no model
#   - safe_ask(question, lib, db)        : the Ask tab's guarded call
#   - ExplainRecord, explanation_check   : the output guardrail for the explainer
#   - explain_fallback(routine, lib)     : 1 card line for each step, with its source
#   - safe_explain(routine, profile, lib): the Routine Builder's guarded explainer
#   - safe_intake(text, lib)             : screen_input(), then read_turn() from 5.1
# A rejected answer goes back to the agent that wrote it, with the problems
# code found, for 1 revision. If the revision fails too, or the API fails,
# the library text replaces the answer. A blocked input never goes to a model.
# ==========================================================

ASK_CONFIG = RunConfig(input_guardrails=[input_check], output_guardrails=[output_check])
RETRY_CONFIG = RunConfig(output_guardrails=[output_check])   # the question already passed input_check
REVISE = "Code rejected your last answer for these problems: {problems}. Write it again without them."


@dataclass
class Outcome:
    text: str                     # what the app displays
    status: str                   # passed, revised, blocked: <kind> or library text
    problems: list = field(default_factory=list)   # what code found in a rejected answer
    output: object = None         # the AskAnswer or RoutineExplanation that passed, if any


def ask_fallback(question: str, lib: Library) -> str:
    """The frequency and cautions of the first card the question names, or a plain note."""
    for entry in cards_named(question, lib)[:1]:
        lines = [t for t, _ in card_facts(entry, growth_sources(lib))
                 if t.startswith(("How often", "Caution"))]
        return "\n".join([f"Supemi could not check an answer. The {entry.common_names[0]} card gives these facts.", *lines])
    return "Supemi could not check an answer to this question. Please ask it again in other words."


async def safe_ask(question: str, lib: Library, db: FAISS) -> Outcome:
    """The router with both guardrails, 1 revision and the library text as the last resort."""
    record = AskRecord(lib=lib, db=db)
    try:
        result = await Runner.run(router_agent, question, context=record, run_config=ASK_CONFIG)
        return Outcome(result.final_output.answer, "passed", output=result.final_output)
    except InputGuardrailTripwireTriggered as err:
        kind = err.guardrail_result.output.output_info
        return Outcome(REPLIES[kind], f"blocked: {kind}")
    except OutputGuardrailTripwireTriggered as err:
        problems, agent = err.guardrail_result.output.output_info, err.guardrail_result.agent
    except Exception as err:                                        # API error or timeout
        return Outcome(ask_fallback(question, lib), "library text", [f"API error: {type(err).__name__}"])
    retry = f"{question}\n\n{REVISE.format(problems='; '.join(problems))}"
    try:
        result = await Runner.run(agent, retry, context=AskRecord(lib=lib, db=db), run_config=RETRY_CONFIG)
        return Outcome(result.final_output.answer, "revised", problems, result.final_output)
    except Exception:
        return Outcome(ask_fallback(question, lib), "library text", problems)


@dataclass
class ExplainRecord:
    routine: Routine
    by_card: dict
    lib: Library


@output_guardrail
async def explanation_check(ctx, agent, output) -> GuardrailFunctionOutput:
    """explanation_problems() on the explainer's answer."""
    r = ctx.context
    problems = explanation_problems(output, r.routine, r.by_card, r.lib)
    return GuardrailFunctionOutput(output_info=problems, tripwire_triggered=bool(problems))


EXPLAIN_CONFIG = RunConfig(output_guardrails=[explanation_check])


def explain_fallback(routine: Routine, lib: Library) -> RoutineExplanation:
    """1 line from the cards for each step, the main card's frequency note and its sources.
    The main card is the first one that is not a carrier oil, or the first card."""
    steps = []
    for s in routine.steps:
        cards = [lib.entries[i] for i in s.entry_ids]
        entry = next((e for e in cards if e.ingredient_type != "carrier_oil"), cards[0])
        steps.append(StepReason(step=s.step, reason=f"From the {entry.common_names[0]} card. {entry.rules.note}",
                                source_ids=list(entry.rules.source_ids)))
    return RoutineExplanation(steps=steps)


async def safe_explain(routine: Routine, profile: HairProfile, lib: Library) -> Outcome:
    """The explainer with its output guardrail, 1 revision and the card lines as the last resort."""
    block, by_card = reference_block(routine, lib)
    record = ExplainRecord(routine, by_card, lib)
    message, problems = explain_message(routine, profile, block), []
    for status in ("passed", "revised"):
        try:
            result = await Runner.run(explainer_agent, message, context=record, run_config=EXPLAIN_CONFIG)
            return Outcome("", status, problems, result.final_output)
        except OutputGuardrailTripwireTriggered as err:
            problems = err.guardrail_result.output.output_info
            message = f"{message}\n\n{REVISE.format(problems='; '.join(problems))}"
        except Exception as err:
            problems = [f"API error: {type(err).__name__}"]
            break
    return Outcome("", "library text", problems, explain_fallback(routine, lib))


async def safe_intake(text: str, lib: Library) -> tuple[ProfileUpdate | None, Outcome]:
    """screen_input() first. A blocked message never goes to the intake agent."""
    kind = screen_input(text, lib)
    if kind:
        return None, Outcome(REPLIES[kind], f"blocked: {kind}")
    try:
        return await read_turn(text), Outcome("", "passed")
    except Exception as err:
        return None, Outcome("Supemi could not read that message. Please send it again.", "API error",
                             [type(err).__name__])
