# ==========================================================
# fetch_corpus.py : download the frozen source texts for the Ask tab
# ----------------------------------------------------------
# Defines:
#   - fetch_pmc(source)      : open-access full text from PMC, or the abstract when the paper is not open access
#   - fetch_pubmed(pmid)     : a PubMed abstract
#   - fetch_pdf(url)         : the text of an EMA monograph PDF
#   - card_quotes(source_id) : the passages the cards quote, for sources with no open text
#   - main()                 : writes data/corpus/<source_id>.txt and data/corpus/manifest.yaml,
#                              with the IDs of every card and recipe that cites each source
# Run once from the repo root: python scripts/fetch_corpus.py
# The corpus is then frozen. The app and the notebook never fetch anything live.
# Only open text is stored in full. A source with no open license gives its
# abstract, or only the short passages the cards already quote.
# ==========================================================
import io
import re
import sys
import time
from datetime import date
from pathlib import Path

import requests
import yaml
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from supemi.library import load_library  # noqa: E402

CORPUS = ROOT / "data" / "corpus"
HEADERS = {"User-Agent": "supemi-corpus-builder/1.0"}
NCBI = {"tool": "supemi-corpus"}
BIOC = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{}/unicode"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
KEEP_SECTIONS = {"TITLE", "ABSTRACT", "INTRO", "METHODS", "RESULTS", "DISCUSS", "CONCL", "CASE", "TABLE"}

# EMA pages that link to a monograph: the PDF the card cites
EMA_PDF = {
    "fenugreek_ema_monograph": "https://www.ema.europa.eu/en/documents/herbal-monograph/"
                               "european-union-herbal-monograph-trigonella-foenum-graecum-l-semen-revision-1_en.pdf",
    "flaxseed_ema_monograph":  "https://www.ema.europa.eu/en/documents/herbal-monograph/"
                               "final-community-herbal-monograph-linum-usitatissimum-l-semen_en.pdf",
}
# Cosmetic Ingredient Review reports outside PubMed links: found by DOI or title
CIR_SEARCH = {
    "almond_cir_2017":     "10.1177/1091581817740569[doi]",
    "peppermint_cir_2023": "10.1177/10915818231205837[doi]",
    "shea_cir_2024":       "Butyrospermum parkii shea derived ingredients[title] AND safety assessment[title]",
}
EMA_LICENSE = "EMA: reproduction authorised provided the source is acknowledged"


def get(url: str, **params) -> requests.Response:
    """1 polite GET with a pause, as NCBI asks, and up to 4 tries when the server says to slow down."""
    for attempt in range(4):
        time.sleep(0.5 * 2 ** attempt)
        r = requests.get(url, params=params or None, headers=HEADERS, timeout=60)
        if r.status_code != 429:
            break
    r.raise_for_status()
    return r


def fetch_pubmed(pmid: str) -> str:
    """Title and abstract of 1 PubMed record, as plain text."""
    return get(EUTILS + "efetch.fcgi", db="pubmed", id=pmid, rettype="abstract",
               retmode="text", **NCBI).text.strip()


def pmid_for(term: str) -> str | None:
    ids = get(EUTILS + "esearch.fcgi", db="pubmed", term=term, retmode="json",
              **NCBI).json()["esearchresult"]["idlist"]
    return ids[0] if len(ids) == 1 else None


def fetch_pmc(pmcid: str) -> tuple[str, str, str]:
    """(text, kind, license). Full text from the open-access subset, else the abstract."""
    try:
        doc = get(BIOC.format(pmcid)).json()[0]["documents"][0]
    except Exception:
        doc = None
    if doc is not None:
        parts = []
        for p in doc["passages"]:
            section = p["infons"].get("section_type", "")
            if section in KEEP_SECTIONS and p.get("text", "").strip():
                is_heading = p["infons"].get("type", "").startswith("title")
                parts.append(("## " if is_heading else "") + p["text"].strip())
        text = "\n\n".join(parts)
        kind = "full_text" if len(text) >= 3000 else "abstract"   # some scanned papers give only title and abstract
        return text, kind, doc["infons"].get("license", "PMC open access")
    records = get(IDCONV, ids=pmcid, format="json", **NCBI).json()["records"]
    pmid = records[0].get("pmid")
    if not pmid:
        raise RuntimeError(f"{pmcid}: not open access and no PubMed record")
    return fetch_pubmed(pmid), "abstract", "abstract only; publisher copyright"


def fetch_pdf(url: str) -> str:
    reader = PdfReader(io.BytesIO(get(url).content))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def card_quotes(lib, source_id: str) -> list[str]:
    """Every passage a card quotes from this source, word for word, each once."""
    return list(dict.fromkeys(p for e in lib.entries.values() for s in e.sources
                              if s.source_id == source_id for p in s.passages))


def fetch_one(lib, source) -> tuple[str, str, str, str]:
    """(text, kind, license, retrieved_from) for 1 source."""
    sid, url = source.source_id, source.url
    if "pmc.ncbi.nlm.nih.gov/articles/" in url:
        pmcid = re.search(r"PMC\d+", url).group(0)
        text, kind, license_ = fetch_pmc(pmcid)
        return text, kind, license_, f"PMC {pmcid}"
    if "pubmed.ncbi.nlm.nih.gov/" in url:
        pmid = re.search(r"/(\d+)/?$", url).group(1)
        return fetch_pubmed(pmid), "abstract", "abstract only; publisher copyright", f"PubMed {pmid}"
    if sid in CIR_SEARCH:
        pmid = pmid_for(CIR_SEARCH[sid])
        if pmid:
            return fetch_pubmed(pmid), "abstract", "abstract only; publisher copyright", f"PubMed {pmid}"
    if url.endswith(".pdf") and "ema.europa.eu" in url:
        return fetch_pdf(url), "full_text", EMA_LICENSE, url
    if sid in EMA_PDF:
        return fetch_pdf(EMA_PDF[sid]), "full_text", EMA_LICENSE, EMA_PDF[sid]
    return "", "card_quotes", "no open license; only the card's own short quotes", "the library cards"


def main():
    lib = load_library()
    CORPUS.mkdir(parents=True, exist_ok=True)
    manifest, failed = [], []
    for source in lib.sources.values():
        try:
            text, kind, license_, origin = fetch_one(lib, source)
        except Exception as err:
            failed.append(f"{source.source_id}: {err}")
            text, kind, license_, origin = "", "card_quotes", "download failed; card quotes only", "the library cards"
        quotes = card_quotes(lib, source.source_id)
        if kind != "full_text" and quotes:
            text = (text + "\n\n## Passages quoted on the Supemi cards\n\n" + "\n\n".join(quotes)).strip()
        cards = sorted(e.id for e in lib.entries.values() if any(s.source_id == source.source_id for s in e.sources))
        recipes = sorted(r.id for r in lib.recipes.values()
                         if source.source_id in set(r.source_ids) | set(r.shelf_life_source_ids))
        if not text:                    # e.g. the drop-size page, cited only for the drops-per-ml setting
            manifest.append({"source_id": source.source_id, "ingredient_ids": cards, "recipe_ids": recipes,
                             "citation": source.citation, "url": source.url, "retrieved_from": "nothing stored",
                             "kind": "link_only", "license": "no open license and no card quote",
                             "characters": 0, "retrieved": date.today().isoformat()})
            print(f"{'link_only':12} {0:>7} chars  {source.source_id}")
            continue
        header = f"Source: {source.citation}\nLink: {source.url}\n\n"
        (CORPUS / f"{source.source_id}.txt").write_text(header + text + "\n", encoding="utf-8")
        manifest.append({"source_id": source.source_id, "ingredient_ids": cards, "recipe_ids": recipes,
                         "citation": source.citation, "url": source.url,
                         "retrieved_from": origin, "kind": kind, "license": license_,
                         "characters": len(text), "retrieved": date.today().isoformat()})
        print(f"{kind:12} {len(text):>7} chars  {source.source_id}")
    with open(CORPUS / "manifest.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True, width=120)
    print(f"\n{len(manifest)} sources written, {len(failed)} failed")
    for line in failed:
        print("  FAILED", line)


if __name__ == "__main__":
    main()
