# Supemi

A guide to herbs, oils and butters for curls and coils, for adults 18 and over.
DADS 5250 final project. The full README (problem, architecture, evaluation, AI disclosure) comes with Phase 6.

## Run locally

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste the key into secrets.toml
streamlit run app.py
```

## Tests

```bash
python -m pytest -q
```

## Before every push

```bash
python scripts/scan_secrets.py
```
