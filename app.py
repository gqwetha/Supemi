# ==========================================================
# app.py : the Supemi Streamlit page
# ----------------------------------------------------------
# Defines:
#   - load_lib(), load_db()        : the 30-card library and its saved index, loaded once
#   - state()                      : this browser session's values
#   - start(text), answer(text), build() : the Routine Builder steps
#   - routine_view(), ask_tab(), library_tab(), sidebar() : the page parts
# Every request follows the 7 steps of the notebook, from the input checks
# to the page.
# The page calls supemi/ code only and adds no rule of its own. The key
# comes from .streamlit/secrets.toml or the host's secrets, never from code.
# ==========================================================
import os

import streamlit as st
from agents import set_tracing_disabled

from supemi import config, page
from supemi.ask import dilution_agent, library_agent, router_agent
from supemi.guardrails import cards_named
from supemi.library import load_library
from supemi.planner import merge_profiles, missing_facts, next_action
from supemi.rag import load_index
from supemi.routine_agents import explainer_agent, intake_agent, question_agent
from supemi.schemas import HairProfile

st.set_page_config(page_title="Supemi", page_icon=":material/spa:", layout="centered")

KEY = config.get_api_key()
if KEY:
    os.environ["OPENAI_API_KEY"] = KEY            # the agents and the embeddings read the key from the environment
set_tracing_disabled(True)                        # no run data goes to the trace service
page.install_hooks([intake_agent, question_agent, explainer_agent, router_agent, library_agent, dilution_agent])

st.html("""<style>
[data-testid="stMainBlockContainer"] { max-width: 1100px; padding-top: 3rem; }
/* The 3 tabs share the full width, in capitals, each a brown box; the open tab is darker and underlined */
[data-testid="stTabs"] [role="tablist"] { gap: 0.6rem; border-bottom: none; box-shadow: none; }
[data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }
[data-testid="stTab"] {
    flex: 1 1 0; justify-content: center; text-align: center; padding: 0.85rem 0.5rem; border-radius: 0.75rem;
    background: #914D2A; border: none; margin: 0; }
[data-testid="stTab"] p {
    font-size: 1rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; color: #F3EADC;
    white-space: nowrap; }
[data-testid="stTab"]:hover { background: #7A3F21; }
[data-testid="stTab"][aria-selected="true"] { background: #5A2E17; box-shadow: inset 0 -4px 0 #E8B48F; }
[data-testid="stTab"][aria-selected="true"] p { color: #FFFFFF; }
[data-testid="stTabs"] [role="tabpanel"] { padding-top: 1.5rem; }
/* Narrow screens: smaller tab text; on phones a label may take 2 lines */
@media (max-width: 900px) { [data-testid="stTab"] p { font-size: 0.85rem; letter-spacing: 0.06em; } }
@media (max-width: 640px) {
    html { font-size: 17px !important; }
    [data-testid="stTabs"] [role="tablist"] { gap: 0.35rem; }
    [data-testid="stTab"] { padding: 0.7rem 0.25rem; }
    [data-testid="stTab"] p { font-size: 0.75rem; letter-spacing: 0.04em; white-space: normal; }
}
.eyebrow { font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: #914D2A;
           font-weight: 600; margin-bottom: -0.4rem; }
.status { font-weight: 600; font-size: 0.8rem; }
</style>""")


@st.cache_resource
def load_lib():
    return load_library(page.LIBRARY_DIR)


@st.cache_resource
def load_db():
    """The saved index, or None with no key or no index."""
    if not KEY:
        return None
    try:
        return load_index(page.INDEX_DIR)
    except Exception:
        return None


LIB = load_lib()
STATUS_COLORS = {"PASS": "green", "FAIL": "red", "BLOCKED": "orange", "NOTE": "gray"}


def state():
    s = st.session_state
    defaults = {"meter": page.Meter(), "stage": "describe", "profile": None, "rounds": 0, "question": "",
                "reply": None, "avoid": (), "minutes": None, "routine": None, "outcome": None,
                "notice": None, "ask_result": None, "ask_round": 0}
    for k, v in defaults.items():
        if k not in s:
            s[k] = v
    return s


S = state()


def eyebrow(text: str) -> None:
    st.html(f"<div class='eyebrow'>{text}</div>")


def check_list(checks) -> None:
    for c in checks:
        st.markdown(f":{STATUS_COLORS[c.status]}-badge[{c.status}] **{c.name}:** {c.detail}")


def links(pairs) -> None:
    for citation, url in pairs:
        st.markdown(f"- [{citation}]({url})")


# ==========================================================
# Routine Builder steps
# ==========================================================

def reset_routine() -> None:
    for k in ("profile", "routine", "outcome", "notice", "reply"):
        S[k] = None
    S.stage, S.rounds, S.question, S.avoid, S.minutes = "describe", 0, "", (), None


def start(text: str) -> None:
    reset_routine()
    update, outcome = page.guarded_intake(text, LIB, S.meter)
    if outcome.status.startswith("blocked"):
        S.reply = outcome.text
        return
    S.profile = HairProfile(adult_confirmed=True)
    if update is None:                            # the model failed, and the routine comes from the library alone
        S.notice = page.NO_CALLS if S.meter.left() == 0 else page.NO_SERVICE
        build()
        return
    S.profile = merge_profiles(S.profile, update)
    after_turn()


def answer(text: str) -> None:
    S.reply = None
    update, outcome = page.guarded_intake(text, LIB, S.meter)
    if outcome.status.startswith("blocked"):
        S.reply = outcome.text
        return
    S.rounds += 1
    if update is not None:
        S.profile = merge_profiles(S.profile, update)
    after_turn()


def after_turn() -> None:
    if next_action(S.profile, S.rounds) == "ask":
        S.question = page.guarded_follow_up(missing_facts(S.profile), S.meter)
        S.stage = "follow_up"
    else:
        build()


def build() -> None:
    """Code builds the routine, then the explainer writes a reason for each step."""
    S.routine = page.plan_for(S.profile, LIB, S.minutes, S.avoid)
    S.outcome = page.guarded_explain(S.routine, S.profile, LIB, S.meter)
    S.notice = page.fallback_notice(S.outcome) or S.notice
    S.stage = "routine"


def swap_out(entry_id: str) -> None:
    """Rebuild without 1 card, under the same time budget as before."""
    S.avoid = tuple(S.avoid) + (entry_id,)
    S.notice = None
    build()


# ==========================================================
# Page parts
# ==========================================================

def what_supemi_works_with() -> None:
    eyebrow("Before you start")
    left, right = st.columns(2)
    with left.expander(f"Ingredients in Supemi ({len(LIB.entries)})"):
        for label, names in page.ingredient_groups(LIB):
            st.markdown(f"**{label}**  \n{', '.join(names)}")
        st.caption("The Ingredient library tab has every card in full.")
    tools = page.kitchen_tools(LIB)
    with right.expander(f"Suggested kitchen tools ({len(tools)})"):
        st.markdown("\n".join(f"- {t}" for t in tools))
        for title, text in page.KITCHEN_NOTES:
            st.caption(f"**{title}.** {text}")


def step_card(s, reasons) -> None:
    recipe = LIB.recipes[s.recipe_id]
    cards = [LIB.entries[i] for i in s.entry_ids]
    with st.container(border=True):
        eyebrow(page.STEP_LABELS[s.step])
        st.markdown(f"#### {s.recipe_name}")
        timing = f"{page.how_often(s.times_per_week).capitalize()}, {page.minutes_text(recipe.use_minutes)} each time"
        if s.make_ahead_minutes:
            timing += f". Make a batch ahead in {page.minutes_text(s.make_ahead_minutes)}"
        st.markdown(timing + ".")
        labels = page.evidence_badges(cards)
        if labels:
            st.markdown(" ".join(f":gray-badge[{label}]" for label in labels))
        reason = reasons.get(s.step)
        with st.expander("Why this?"):
            if reason is not None:
                st.markdown(reason.reason)
                links(page.source_links(LIB, reason.source_ids))
            for e in cards:
                for t in e.traditions:
                    st.markdown(f"- **{page.card_name(e)}**, tradition of {t.people_or_region}: {t.practice}")
                for c in e.claims:
                    if c.route == "topical" and not c.card_only:
                        st.markdown(f"- **{page.card_name(e)}**, {page.EVIDENCE_LABELS[c.evidence][0].lower()}: "
                                    f"{c.finding}")
        with st.expander("How to make it"):
            tools = page.recipe_tools(recipe)
            if tools:
                st.markdown("**What you need:** " + ", ".join(t.lower() for t in tools) + ".")
            st.markdown("\n".join(f"- {line}" for line in page.recipe_lines(recipe)))
            st.markdown("\n".join(f"{n}. {m}" for n, m in enumerate(recipe.method, 1)))
            st.caption(page.keeps_text(recipe))
        with st.expander("Cautions"):
            for e in cards:
                st.markdown(f"**{page.card_name(e)}**")
                for text, url in page.caution_lines(e, LIB):
                    st.markdown(f"- {text}" + (f" [Source]({url})" if url else ""))
        cols = st.columns(len(cards))
        for col, e in zip(cols, cards):
            col.button(f"Swap out {page.card_name(e)}", key=f"swap_{s.step}_{e.id}",
                       on_click=swap_out, args=(e.id,), use_container_width=True)


def routine_view() -> None:
    routine, outcome = S.routine, S.outcome
    if S.notice:
        st.warning(S.notice)
    st.markdown("### Your routine")
    if not routine.steps:
        st.info("No recipe in the library suits this profile. The reasons are under Left out for you.")
    st.caption(f"{page.minutes_text(routine.minutes_per_week).capitalize()} a week.")
    reasons = {r.step: r for r in outcome.output.steps} if outcome and outcome.output else {}
    for label, steps in page.group_steps(routine):
        st.markdown(f"#### {label}")
        for s in steps:
            step_card(s, reasons)

    lines = page.kept_lines(routine) + page.left_out_lines(routine, LIB) + page.skipped_lines(routine)
    with st.expander("Left out for you", expanded=bool(routine.excluded)):
        if any("not answered yet" in r for rs in routine.excluded.values() for r in rs):
            st.caption(page.SKIP_NOTE)
        st.markdown("\n".join(f"- {x}" for x in lines) if lines else "Nothing is left out.")

    with st.container(border=True):
        eyebrow("Change your time")
        budget = S.minutes if S.minutes is not None else S.profile.minutes_per_week
        now = int(budget) if budget is not None else int(round(routine.minutes_per_week))
        minutes = st.number_input("Minutes you have this week", min_value=0, value=now, step=5)
        note = page.spare_time_note(page.full_minutes(S.profile, LIB, S.avoid), budget)
        if note:
            st.caption(note)
        if st.button("Update my routine"):
            S.minutes = int(minutes)
            S.notice = None
            build()
            st.rerun()

    text = page.download_html(routine, LIB, {k: v.reason for k, v in reasons.items()},
                              outcome is not None and outcome.status == "library text")
    st.download_button("Download a printable copy", text, file_name="supemi-routine.html",
                       mime="text/html", type="primary")
    with st.expander("How this routine was checked"):
        budget = S.minutes if S.minutes is not None else S.profile.minutes_per_week
        check_list(page.routine_checks(routine, LIB, outcome, budget))
    habits()
    st.button("Start over", on_click=reset_routine)


def habits() -> None:
    with st.expander("Good hair care habits"):
        for title, text, ids in page.HABITS:
            sources = ", ".join(f"[{label}]({url})" for label, url in page.habit_links(LIB, ids))
            st.markdown(f"**{title}.** {text} {sources}")


def use_sample() -> None:
    choice = S.get("sample")
    if choice:
        S.describe = page.SAMPLES[choice]


def builder_tab() -> None:
    what_supemi_works_with()
    adult = st.checkbox("I am 18 or over, and this routine is for my own hair.", key="adult")
    if S.stage == "routine":
        routine_view()
        return
    if S.stage == "follow_up":
        with st.container(border=True):
            eyebrow("1 more question")
            st.markdown(S.question)
            reply = st.text_area("Your answer", key="reply_text", height=90)
            left, right = st.columns(2)
            if left.button("Send", type="primary", disabled=not adult) and reply.strip():
                answer(reply)
                st.rerun()
            if right.button("Build my routine anyway", disabled=not adult):
                build()
                st.rerun()
            st.caption(page.SKIP_NOTE)
    else:
        st.pills("Try a sample", list(page.SAMPLES), key="sample", on_change=use_sample)
        text = st.text_area("Tell us about your hair and your life", key="describe", height=150,
                            placeholder="Your hair, what you want from it, how often you wash, the time you "
                                        "have, any allergies, and whether you are pregnant or breastfeeding.")
        if st.button("Build my routine", type="primary", disabled=not adult) and (text or "").strip():
            if not KEY:
                S.profile = HairProfile(adult_confirmed=True)
                S.notice = page.NO_SERVICE
                build()
            else:
                start(text)
            st.rerun()
    if S.reply:
        st.warning(S.reply)


def clear_ask() -> None:
    """Empty the question box and the answer, as Start over does for the routine."""
    S.ask_result = None
    S.ask_round += 1                       # a new key gives a new, empty question box
    if "starter" in S:
        del S["starter"]


def ask_tab() -> None:
    st.markdown("Ask about any herb, oil or butter in the library, or how many drops of an essential "
                "oil go into a carrier oil.")
    starter = st.pills("Try a question", page.STARTERS, key="starter")
    question = st.text_input("Your question", value=starter or "", key=f"q_{S.ask_round}_{starter}")
    if st.button("Ask", type="primary") and question.strip():
        db = load_db()
        if db is None:
            S.ask_result = None
            st.warning("The Ask tab needs the AI service, and this copy of Supemi has no key for it.")
            return
        outcome = page.guarded_ask(question, LIB, db, S.meter)
        S.ask_result = (question, outcome, page.ask_checks(outcome, S.meter.record, S.meter.agent, LIB))
    if S.ask_result:
        q, outcome, checks = S.ask_result
        with st.container(border=True):
            eyebrow("Answer")
            st.caption(q)
            st.markdown(outcome.text.replace("\n", "  \n"))
            if outcome.output is not None:
                for e in cards_named(outcome.text, LIB):
                    labels = page.evidence_badges([e])
                    if labels:
                        st.markdown(f"**{page.card_name(e)}** " + " ".join(f":gray-badge[{x}]" for x in labels))
                links(page.source_links(LIB, outcome.output.source_ids))
        with st.expander("How this answer was checked"):
            check_list(checks)
        st.button("Ask another question", on_click=clear_ask)


def library_tab() -> None:
    entries = sorted(LIB.entries.values(), key=page.card_name)
    query = st.text_input("Search the cards",
                          placeholder='A word on any card, such as "dandruff", "Palestine" or "seal"')
    left, right = st.columns(2)
    kinds = left.multiselect("Type", list(page.TYPE_LABELS), format_func=page.TYPE_LABELS.get)
    steps = dict(page.step_counts(LIB, kinds))      # only the steps the chosen types serve
    step = right.selectbox("Routine step", [None, *steps],
                           format_func=lambda s: f"{page.STEP_LABELS[s]} ({steps[s]})" if s else "Any step")
    shown = [e for e in entries
             if (not kinds or e.ingredient_type in kinds)
             and (step is None or step in e.rules.routine_steps)]
    words, hair_type = page.hair_type_words(query)
    found = page.search_cards(shown, words, LIB)
    typed = page.plain_markdown(words)             # the search as typed, never read as Markdown
    if hair_type:
        st.caption("Every card is for curly and coily hair.")
    if not found and page.search_cards(entries, words, LIB):
        st.markdown(f"**No card of the type or step you chose mentions {typed}.** "
                    "Clear a filter to see the cards that do.")
        return
    if not found:
        st.markdown(f"**No card mentions {typed}.** Each card describes 1 ingredient and what its sources "
                    "found. The Routine Builder takes your hair and your goals and builds a routine from "
                    "these cards.")
        return
    st.caption(f"{len(found)} of {len(entries)} cards. Every card comes from the library files, with no AI call.")
    for e in found:
        with st.expander(f"{page.card_name(e)} ({e.botanical_name})", key=f"card_{e.id}"):   # stays open when filters change
            step_names = ", ".join(page.STEP_LABELS[s] for s in e.rules.routine_steps)
            st.markdown(f"**{page.TYPE_LABELS[e.ingredient_type][:-1]}.** Routine step: {step_names}. "
                        f"At most {page.how_often(e.rules.max_per_week)}.")
            for t in e.traditions:
                st.markdown(f"- **Tradition, {t.people_or_region}:** {t.practice}")
            for c in e.claims:
                who = f" ({c.population})" if c.population else ""
                st.markdown(f"- **{page.EVIDENCE_LABELS[c.evidence][0]}{who}:** {c.finding}")
            st.markdown("**Preparation**\n" + "\n".join(f"- {p}" for p in e.preparation))
            st.markdown("**Cautions**\n" + "\n".join(f"- {t}" + (f" [Source]({u})" if u else "")
                                                     for t, u in page.caution_lines(e, LIB)))
            st.markdown("**Sources**")
            links(page.source_links(LIB, [s.source_id for s in e.sources]))


def sidebar() -> None:
    with st.sidebar:
        st.markdown("### About and safety")
        st.markdown("Supemi builds a hair care routine from a library of herbs, oils and butters, each on a card "
                    "with its sources. Code picks the ingredients, checks every limit and works out every drop "
                    "count. AI models read your description, word the follow-up question, explain each step and "
                    "answer questions in the Ask tab.")
        st.markdown("**What Supemi does not do.** It gives no medical advice, no advice for anyone under 18 and "
                    "no advice on eating or drinking any herb or oil. It never promises hair growth or a cure.")
        st.markdown("**Evidence labels**")
        for label, meaning in page.EVIDENCE_LABELS.values():
            st.markdown(f"- **{label}.** {meaning}")
        st.markdown("**Your privacy.** Your description, your answers and your questions go to OpenAI's API "
                    "to be read. Supemi saves none of them, and the page forgets them when you close it. "
                    "Please leave your name out.")
        st.markdown("**When to see a dermatologist.** Sudden or patchy hair loss, bleeding, pus or a painful "
                    "scalp needs a dermatologist, a doctor who treats skin and hair, before any herb or oil.")
        st.caption(f"AI calls left in this visit: {S.meter.left()} of {config.MAX_CALLS_PER_SESSION}.")


# ==========================================================
# The page
# ==========================================================

st.title("Supemi")
st.markdown("A guide to herbs, oils and butters for curls and coils")
st.caption("For adults 18 and over. Supemi gives no medical advice.")
build_tab, ask_part, library_part = st.tabs(["Routine Builder", "Ask", "Ingredient library"])
with build_tab:
    builder_tab()
with ask_part:
    ask_tab()
with library_part:
    library_tab()
sidebar()                     # drawn last, so the calls count includes this run's Ask call
