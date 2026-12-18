# ==========================================================
# rag.py : the source texts, the FAISS index and the exact lookup
# ----------------------------------------------------------
# The same code as cells 6.1 to 6.3 of the notebook. Only build_index()
# and a search on the index need an API key.
# ==========================================================
import re
from pathlib import Path

import yaml
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from supemi import config
from supemi.library import Library
from supemi.planner import Routine
from supemi.schemas import Entry


# ==========================================================
# 6.1 Load the source texts and split them into chunks
# ----------------------------------------------------------
# Defines:
#   - CORPUS_DIR         : data/corpus, 1 text file per source, plus manifest.yaml
#   - load_corpus()      : 1 Document per source with a stored text
#   - split_corpus(docs) : Documents -> chunks of about 1000 characters
# Each chunk keeps the source ID, the IDs of the cards and recipes that cite
# the source, and the kind of text, which is a full text, an abstract or the
# card quotes. manifest.yaml lists those IDs, and new cards and sources need
# no code change.
# ==========================================================

CORPUS_DIR = config.DATA_DIR / "corpus"


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Document]:
    """1 Document per source in manifest.yaml that has a stored text."""
    rows = yaml.safe_load((corpus_dir / "manifest.yaml").read_text(encoding="utf-8"))
    docs = []
    for row in rows:
        if row["kind"] == "link_only":          # a link with no stored text
            continue
        text = (corpus_dir / f"{row['source_id']}.txt").read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={
            "source_id":      row["source_id"],
            "ingredient_ids": row["ingredient_ids"],
            "recipe_ids":     row["recipe_ids"],
            "kind":           row["kind"],
        }))
    return docs


def split_corpus(docs: list[Document]) -> list[Document]:
    """Chunks of about 1000 characters. Each chunk copies its document's metadata."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,                        # about 1000 characters per chunk
        chunk_overlap=200,                      # 200 characters repeat across each boundary
        length_function=len,                    # size by character count
        separators=["\n\n", "\n", " ", ""],     # paragraphs first, then lines, then spaces
    )
    return text_splitter.split_documents(docs)


# ==========================================================
# 6.2 Embed the chunks into a FAISS index, saved to disk
# ----------------------------------------------------------
# Defines:
#   - INDEX_DIR           : data/faiss_index
#   - embeddings()        : the embedding model, the same for chunks and questions
#   - build_index(chunks) : embeds every chunk, then saves the index
#   - load_index()        : reads the saved index, with no embedding call
# The app loads the saved index and embeds only the person's question.
# Importing langchain_community prints a notice that the package is being
# sunset. Its FAISS store works.
# ==========================================================

INDEX_DIR = config.DATA_DIR / "faiss_index"


def embeddings() -> OpenAIEmbeddings:
    """The embedding model. Code creates it on use, and defining it needs no API key."""
    return OpenAIEmbeddings(model=config.EMBED_MODEL)


def build_index(chunks: list[Document], index_dir: Path = INDEX_DIR) -> FAISS:
    """Embeds every chunk, saves the index to index_dir and returns it."""
    vector_db = FAISS.from_documents(chunks, embeddings())
    vector_db.save_local(str(index_dir))
    return vector_db


def load_index(index_dir: Path = INDEX_DIR) -> FAISS:
    """The saved index. FAISS stores it in pickle files, which can run code when
    loaded. Loading is safe only because Supemi built the index itself and loads
    no index from anyone else."""
    return FAISS.load_local(str(index_dir), embeddings(), allow_dangerous_deserialization=True)


# ==========================================================
# 6.3 Exact lookup of the chosen cards' facts, in 1 reference block
# ----------------------------------------------------------
# Defines:
#   - START, END                    : the markers around the reference block
#   - BANNED_CLAIMS                 : wording Supemi never uses, such as "cures"
#   - growth_sources(lib)           : every source a card_only claim cites
#   - clean(text)                   : text with any <<< or >>> removed
#   - card_facts(entry, skip)       : 1 card's facts as (text, source IDs) pairs
#   - reference_block(routine, lib) : the chosen cards' facts inside the
#                                     markers, and each card's source IDs
# The planner already knows which cards it chose, and this lookup reads them
# by ID with no search. clean() stops a passage from closing the block early.
# A card_only claim never enters the block, and neither does any quote
# from a source that a card_only claim cites, on any card. Neither does a
# quote with banned wording, such as a survey line on hair growth. A line
# written for the card, such as a tradition, goes in and names its source.
# ==========================================================

START, END = "<<<SOURCES>>>", "<<<END_SOURCES>>>"

BANNED_CLAIMS = [re.compile(p, re.I) for p in [
    r"\bcures?\b",
    r"\bheals?\b",
    r"\bproven\b",
    r"\bguarantee[sd]?\b",
    r"\bre-?grows?\b",
    r"\bgrows? (your |more |longer |thicker )?hair\b",
    r"\bhair growth\b",
    r"\bstops? (hair loss|shedding|balding)\b",
    r"\btreats? (alopecia|hair loss|balding)\b",
]]


def growth_sources(lib: Library) -> set[str]:
    """Source IDs that a card_only claim on any card cites."""
    return {c.source_id for e in lib.entries.values() for c in e.claims if c.card_only}


def clean(text: str) -> str:
    """Text with any <<< or >>> removed. A passage then cannot open or close the block."""
    return re.sub(r"<<<|>>>", "", text).strip()


def card_facts(entry: Entry, skip: set[str]) -> list[tuple[str, list[str]]]:
    """1 card's facts as (text, source IDs) pairs. A card_only claim, every
    quote from a source in skip and every quote with banned wording are left out."""
    facts = [(f"Tradition, {t.people_or_region}: {t.practice}", [t.source_id]) for t in entry.traditions]
    facts += [(f"Finding, {c.evidence.replace('_', ' ')}: {c.finding}", [c.source_id])
              for c in entry.claims if not c.card_only]
    facts += [(f"Preparation: {p}", []) for p in entry.preparation]
    facts += [(f"How often: at most {entry.rules.max_per_week:g} times a week. {entry.rules.note}",
               entry.rules.source_ids)]
    facts += [(f"Caution: {n.text}", [n.source_id] if n.source_id else []) for n in entry.cautions.notes]
    facts += [(f'Quote: "{p}"', [s.source_id]) for s in entry.sources if s.source_id not in skip
              for p in s.passages if not any(b.search(p) for b in BANNED_CLAIMS)]
    return facts


def reference_block(routine: Routine, lib: Library) -> tuple[str, dict[str, set[str]]]:
    """The facts of every card in the routine, inside START and END, and the
    source IDs the block lists for each card."""
    skip = growth_sources(lib)
    lines, by_card = [START], {}
    for entry_id in dict.fromkeys(i for s in routine.steps for i in s.entry_ids):
        entry = lib.entries[entry_id]
        lines.append(f"Card {entry.id}: {clean(entry.common_names[0])}")
        by_card[entry_id] = set()
        for text, ids in card_facts(entry, skip):
            lines.append(f"- {clean(text)}" + (f" [{', '.join(ids)}]" if ids else ""))
            by_card[entry_id].update(ids)
    lines.append(END)
    return "\n".join(lines), by_card
