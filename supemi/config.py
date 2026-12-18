# ==========================================================
# config.py : every setting and fixed number in 1 place
# ----------------------------------------------------------
# Defines:
#   - model names, call cap, timeout and retry limit
#   - unit conversions and DROPS_PER_ML for the dilution math
#   - get_api_key() : environment first, then st.secrets, then .streamlit/secrets.toml
# Each ingredient card sets its own limits; this file sets none.
# ==========================================================
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # the notebook uses Path("data") next to the notebook

# Models (same names as the course labs)
CHAT_MODEL = "gpt-5.4-mini"
EMBED_MODEL = "text-embedding-3-small"

# Cost and failure limits
MAX_CALLS_PER_SESSION = 40      # agent calls allowed in 1 browser session
TIMEOUT_SECONDS = 30
MAX_RETRIES = 1                 # 1 retry, then the library-text fallback

# Kitchen measures (US)
ML_PER_TSP = 5
ML_PER_TBSP = 15
ML_PER_CUP = 240

# Tisserand Institute, "How big is a drop?": 20 to 40 drops per ml.
# The low end counts each drop as more oil, which keeps blends weaker.
DROPS_PER_ML = 20

# Paths
INGREDIENTS_DIR = ROOT / "data" / "ingredients"
RECIPES_DIR = ROOT / "data" / "recipes"


def get_api_key() -> str | None:
    """Return the OpenAI key from the environment or secrets.toml, or None."""
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    if "streamlit" in sys.modules:              # Streamlit Cloud keeps its secrets in st.secrets
        try:
            return sys.modules["streamlit"].secrets["OPENAI_API_KEY"]
        except Exception:                       # no secrets file or no key in it
            pass
    secrets = ROOT / ".streamlit" / "secrets.toml"
    if secrets.exists():
        with secrets.open("rb") as f:
            return tomllib.load(f).get("OPENAI_API_KEY")
    return None
