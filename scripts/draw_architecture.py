# ==========================================================
# draw_architecture.py : the Supemi architecture diagram
# ----------------------------------------------------------
# Defines:
#   - box(), arrow(), lane(), retry_note(), chain() : drawing helpers
#   - main() : draws both rows, saves images/architecture.png
# The top row is the live path in each of the 3 tabs, and the bottom
# row is what is built offline. Brown boxes are AI model steps, cream
# boxes are Python code. Run it from the repo folder with
# python scripts/draw_architecture.py
# ==========================================================
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"   # ships with matplotlib, same on every computer
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "images" / "architecture.png"
AI, CODE, DATA = "#93492A", "#F3E6D8", "#FFFFFF"
INK, MUTED, LINE = "#2B211C", "#5E4E44", "#5A4A40"
W, H = 2.8, 1.0                      # box size in plot units


def box(ax, x, y, title, tag="", kind="code", w=W, h=H):
    """One step, brown for an AI model, cream for code, white for data."""
    fill = {"ai": AI, "code": CODE, "data": DATA}[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fill, ec=LINE if kind != "ai" else AI, lw=1.2,
                                ls="--" if kind == "data" else "-"))
    color = "white" if kind == "ai" else INK
    ax.text(x, y + (0.13 if tag else 0), title, ha="center", va="center", fontsize=9.2,
            color=color, weight="bold", wrap=True)
    if tag:
        ax.text(x, y - 0.27, tag, ha="center", va="center", fontsize=7.9,
                color="#F6E3D6" if kind == "ai" else MUTED, style="italic")


def arrow(ax, a, b, rad=0.0):
    """An arrow from point a to point b, bent when rad is not 0."""
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=LINE,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def lane(ax, y, label):
    """The brown name above each row of boxes."""
    ax.text(0.6, y, label, ha="left", va="center", fontsize=10.5, color=AI, weight="bold")


def retry_note(ax, x, y):
    """The line under an output check box that names its fallback."""
    ax.text(x, y - H / 2 - 0.25, "if it fails, 1 retry, then library text", ha="center", va="center",
            fontsize=8.2, color=MUTED, style="italic")


def chain(ax, y, steps, x0=3.3, step=2.6):
    """Boxes left to right with arrows between them; returns their x positions."""
    xs = [x0 + i * step for i in range(len(steps))]
    for x, (title, tag, kind) in zip(xs, steps):
        box(ax, x, y, title, tag, kind)
    for xa, xb in zip(xs, xs[1:]):
        arrow(ax, (xa + W / 2, y), (xb - W / 2, y))
    return xs


def main():
    fig, ax = plt.subplots(figsize=(18.8, 10), dpi=150)
    ax.set_xlim(0, 27.8)
    ax.set_ylim(0, 14.1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    g = 3.4                                          # distance between box centers

    ax.text(0.6, 13.6, "How Supemi works", fontsize=17, weight="bold", color=INK)
    for i, (kind, label) in enumerate([("ai", "AI model step"), ("code", "Python code step"),
                                       ("data", "Input, output or data")]):
        x = 17.2 + i * 3.6
        box(ax, x, 13.65, "", kind=kind, w=0.55, h=0.38)
        ax.text(x + 0.42, 13.65, label, va="center", fontsize=9.5, color=INK)

    # ---------- top row, the live path ----------
    ax.add_patch(FancyBboxPatch((0.05, 5.25), 27.7, 7.75, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#FCF8F3", ec="#E4D5C6", lw=1))
    ax.text(0.6, 12.65, "LIVE PATH, IN THE APP", fontsize=9, color=MUTED, weight="bold")

    y = 11.2
    lane(ax, y + 0.85, "Routine Builder")
    xs = chain(ax, y, [("Description", "the user's words", "data"),
                       ("Input check", "guardrail", "code"),
                       ("Intake agent", "structured output", "ai"),
                       ("Missing facts?", "code decides", "code"),
                       ("Planner", "rules from the cards", "code"),
                       ("Explainer agent", "1 reason per step", "ai"),
                       ("Output check", "guardrail", "code"),
                       ("Routine", "with its checks", "data")], x0=2.0, step=g)
    box(ax, xs[3], y - 1.45, "Follow-up agent", "1 question, up to 2 rounds", "ai", w=3.1)
    arrow(ax, (xs[3], y - H / 2), (xs[3], y - 1.45 + H / 2))
    ax.text(xs[3] + 0.15, y - 0.78, "a fact is missing", va="center", fontsize=8.2, color=MUTED)
    arrow(ax, (xs[3] - 1.55, y - 1.45), (xs[2], y - H / 2), rad=-0.3)
    retry_note(ax, xs[6], y)
    ax.text(xs[2] - 0.15, y - 0.85, "user's answer", ha="right", va="center", fontsize=8.2, color=MUTED)

    y = 7.8
    lane(ax, y + 1.25, "Ask")
    xs = chain(ax, y, [("Question", "the user's words", "data"), ("Input check", "guardrail", "code"),
                       ("Router agent", "hands off", "ai")], x0=2.0, step=g)
    ag, top, bot = xs[2] + 3.85, y + 0.72, y - 0.72
    box(ax, ag, top, "Library agent", "handoff", "ai", h=0.95)
    box(ax, ag, bot, "Dilution agent", "handoff", "ai", h=0.95)
    arrow(ax, (xs[2] + W / 2, y + 0.15), (ag - W / 2, top))
    arrow(ax, (xs[2] + W / 2, y - 0.15), (ag - W / 2, bot))
    tx = ag + 3.75
    box(ax, tx, top, "search_sources", "function tool, RAG", "code", w=3.0, h=0.95)
    box(ax, tx, bot, "dilution_drops", "function tool, calculator", "code", w=3.0, h=0.95)
    arrow(ax, (ag + W / 2, top), (tx - 1.5, top))
    arrow(ax, (ag + W / 2, bot), (tx - 1.5, bot))
    ax.text(tx, y, "both agents also call look_up_card", ha="center", va="center", fontsize=7.9,
            color=MUTED, style="italic")
    ox = tx + 3.75
    box(ax, ox, y, "Output check", "guardrail", "code")
    retry_note(ax, ox, y)
    box(ax, ox + g, y, "Answer", "with its sources", "data")
    arrow(ax, (tx + 1.5, top), (ox - W / 2, y + 0.2))
    arrow(ax, (tx + 1.5, bot), (ox - W / 2, y - 0.2))
    arrow(ax, (ox + W / 2, y), (ox + g - W / 2, y))

    y = 5.95
    lane(ax, y + 0.85, "Ingredient Library")
    chain(ax, y, [("Cards", "card data", "data"), ("Search and filters", "no model", "code"),
                  ("Page", "every card in full", "data")], x0=2.0, step=g)

    # ---------- bottom row, built offline ----------
    ax.add_patch(FancyBboxPatch((0.05, 0.05), 27.7, 4.85, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#F7F7F5", ec="#DDDDD8", lw=1))
    ax.text(0.6, 4.55, "BUILT AND TESTED OFFLINE, OUTSIDE THE APP", fontsize=9, color=MUTED, weight="bold")

    y = 3.15
    lane(ax, y + 0.8, "The library")
    chain(ax, y, [("Cards and recipes", "30 YAML cards", "data"),
                  ("Library checks", "Pydantic schemas", "code"),
                  ("Card data", "read by every tab", "data")], x0=2.0, step=g)
    ax.text(11.6, y + 0.8, "The source index", ha="left", va="center", fontsize=10.5, color=AI, weight="bold")
    chain(ax, y, [("Source texts", "studies and reviews", "data"), ("Chunks", "text splitter", "code"),
                  ("Embeddings", "OpenAI model", "ai"),
                  ("FAISS index", "for search_sources", "data")], x0=13.0, step=g)

    y = 1.05
    lane(ax, y + 0.8, "The evaluation, section 9")
    chain(ax, y, [("Scenarios", "2 sets", "data"),
                  ("Supemi vs baseline", "same scenarios", "ai"),
                  ("Python checks", "limits, sources, claims", "code"),
                  ("AI judge", "right call, with reasons", "ai")], x0=2.0, step=g)

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()