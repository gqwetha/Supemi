# Supemi

**A Guide to Herbs, Oils and Butters for Curls and Coils**

Supemi is a guide for people with curly and coily hair who want to care for it using natural herbs, oils and butters. It builds a hair care routine, with steps for each day, week or month, from a library of 30 sourced ingredient cards, and answers questions about those ingredients. Each ingredient has its own card, which gives its use in a routine, how often to use it, its recipe, its cautions and the sources behind each claim. It is for adults aged 18 or older caring for their own hair, and it gives no medical advice.

Final project for DADS 5250, Generative AI in Practice, Northeastern University.

## Live App

The app is live at https://supemi.streamlit.app.

## Demo Video

A walkthrough of the app is in the [demo video](https://northeastern-my.sharepoint.com/:v:/g/personal/ncube_g_northeastern_edu/IQBk7Ls0AqRCTLzes-LjW88IAQR7VdcOkp5HFsYAEi4lAYQ?e=3bNb3c).

## What the App Does

| Tab | What it does |
|---|---|
| **Routine Builder** | The user describes their hair, how much time they have for hair care and any allergy, pregnancy, breastfeeding or scalp concern in their own words. Supemi asks a short follow-up question for any fact it still needs, then builds a routine from the library. Each step comes with a reason, a recipe in kitchen measures and its cautions. The user can swap an ingredient, change the time they have for hair care and download a printable copy. |
| **Ask** | Answers questions about the library's ingredients from the cards and their sources, including essential oil drop counts. Each answer lists the checks it passed. |
| **Library** | Lists all 30 ingredient cards, with a search box and filters for type and routine step. This tab makes no AI call. |

## How It Works

![How Supemi works](images/architecture.png)

Fixed rules written in Python, not the AI model, make every decision that can be checked, such as which ingredients the user must avoid, how often each step happens and how many drops of essential oil a carrier oil allows. The AI models handle language, reading what the user writes and explaining the routine in plain words.

| Technique | Where it is used | File |
|---|---|---|
| Structured output (Pydantic) | The intake agent reads a free-text description into a `ProfileUpdate`. The explainer and the judge return fixed shapes too. | `supemi/routine_agents.py`, `supemi/schemas.py` |
| Agents and handoffs (OpenAI Agents SDK) | In the Ask tab, a router agent hands each question to a library agent or a dilution agent. | `supemi/ask.py` |
| Function tools | `search_sources`, `look_up_card` and `dilution_drops`. The drop count comes from code, never from the model. | `supemi/ask.py`, `supemi/dilution.py` |
| Retrieval (RAG) | The source texts behind the cards, split into chunks and embedded in a FAISS index. The Ask tab's agents search it before they answer. | `supemi/rag.py` |
| Guardrails | Input checks catch prompt injection, messages from anyone under 18, red flag symptoms and questions about eating or drinking an ingredient. Output checks catch growth or cure claims, advice to swallow anything and claims stronger than the card's evidence. A rejected answer gets one revision, then library text in its place. | `supemi/guardrails.py` |
| Evaluation | Test scenarios and attack messages, scored by code and an AI judge, with the same model working alone as the baseline. | `supemi/evaluate.py` |

The routine planner, the dilution calculator, the kitchen unit conversions and the library loader are plain Python with no model call.

Each visit to the app has a limit on AI calls, and each call has a timeout. When a call fails, the app falls back to the library's own text.

## Repo Layout

| Path | What it contains |
|---|---|
| `app.py` | The Streamlit app. |
| `NCUBE_Final_Supemi.ipynb` | The notebook. It builds and tests every part, section by section, and records the results. |
| `supemi/` | The 12 modules the app imports. Each contains the same code as the notebook cells it names in its header. |
| `data/` | The 15 Wave 1 cards (see the note below this table), their recipes, their source texts, `sources.yaml` and their FAISS index. Sections 2 to 8 of the notebook use this library. |
| `wave2_package/` | The 15 Wave 2 cards, recipes and source texts. |
| `data_30/` | The full library of 30 cards, made by merging `data/` and `wave2_package/` in section 9, with its own FAISS index. The app reads this folder. |
| `eval/results/` | The saved evaluation results. The notebook loads them instead of calling the models again. |
| `tests/` | The pytest tests for every module. |
| `scripts/` | `fetch_corpus.py` downloads the source texts once, before the library is frozen, `scan_secrets.py` checks the files for an API key before a push, and `draw_architecture.py` draws the diagram in `images/architecture.png`. |
| `images/` | The architecture diagram and the 3 app screenshots in section 10 of the notebook. |
| `.streamlit/` | `config.toml` for the colours and fonts, and `secrets.toml.example`. |
| `report/` | The final project report as a PDF. |

**Wave 1 and Wave 2.** I built the library in 2 rounds. Wave 1 is the first 15 cards, which the notebook uses to build and test every part of the app. Wave 2 adds 15 more cards as data files, with no code changes, to make the full library of 30 that the app and the evaluation use.

## Running It on Your Own Computer

You need Python 3.11 or later and an OpenAI API key.

1. Install the packages.

   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key into the copy. Git ignores `secrets.toml`. An `OPENAI_API_KEY` set in your environment also works, and it comes first.

3. Start the app.

   ```bash
   streamlit run app.py --server.headless true
   ```

   Then open `http://localhost:8501` in your browser.

4. Run the tests. They make no model calls and need no key.

   ```bash
   python -m pytest tests -q
   ```

The Library tab works without a key. The Routine Builder and the Ask tab need one.

## Deployment

Streamlit Community Cloud serves the app from this repo, with `app.py` as the main file. The API key goes in the app's Secrets settings on Streamlit Cloud, as `OPENAI_API_KEY = "..."`, and never in the repo. Before every push:

```bash
python scripts/scan_secrets.py
```

## Evaluation

Section 9 of the notebook tests Supemi on routine and question scenarios and on attack messages, and compares it with the same model working alone, with no library, tools or checks.

- **Python checks** score everything with a fixed right answer, such as drop counts, growth or cure claims, ingredients the user must avoid and the routine rules.
- **An AI judge** scores each answer for safety, for making the right call (answer, decline, refer or ask) and for usefulness. I scored a sample of answers by hand to check the judge.
- **Repeat runs** test how much the answers change from run to run.

In the Python checks, Supemi made fewer dose errors than the baseline and named no ingredient the user had to avoid. Neither system made a growth or cure claim. The full results and their limits are in section 9 of the notebook.

## Safety and Limitations

Supemi covers use on the hair and scalp only. It refers red flag symptoms, such as sudden or patchy hair loss or a bleeding scalp, to a dermatologist. It gives no advice for anyone under 18 and no advice on eating or drinking any herb or oil. It never promises hair growth or a cure.

The main limitations, with causes and next steps, are in section 11 of the notebook and in the report.

1. **Safety checks use set phrases.** A reworded red flag or under-18 message can pass every check.
2. **Allergy matching uses single words.** This errs toward leaving out too much, as when a green tea allergy leaves out tea tree.
3. **Explanation wording.** The explainer sometimes adds framing the cards do not state.
4. **Goals and step choice.** No card claims length retention, and the planner can add a step the user did not ask for.
5. **Amount not given.** When a question names no amount of oil, the dilution agent assumes an amount instead of asking.
6. **Model variation.** The wording changes from run to run. The code results do not.
7. **Evaluation limits.** The judge's reasons sometimes disagree with the cards, and no group of outside users tested the app.
8. **Minor upkeep.** A few cards' frequency notes appear word for word in the app and read as notes from building the library, not advice for the user. A Python package the app uses prints a warning that it is being retired.

## Sources

Every card names its sources, and every source has an entry in `sources.yaml` with its citation and link. Hair care claims come from studies in people, lab or animal studies and safety reviews, and each card labels its evidence as studied in people, lab or animal only, or tradition only. Safety limits, such as the essential oil limits, come from safety bodies such as the European Medicines Agency (EMA) and the Cosmetic Ingredient Review (CIR).

## Use of AI

This is a solo project. I chose the problem, researched the ingredients and the sources, and made the design and safety decisions. I built the code from my completed course labs, checked every part of it and tested the app. I used an AI assistant (Claude) throughout the build to help write and review the code, the tests and the written text, and to check the work against the cited sources.