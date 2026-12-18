# Supemi Wave 2 package

Content files for 15 more ingredient cards and 15 recipes, plus 2 small edits to tests/test_library.py. No other code changes.

## Folders and files

| Path | What it holds | Where it goes in the repo |
|---|---|---|
| ingredients/ | 15 cards: argan, avocado, baobab, bhringraj, ginseng, green_tea, henna, horsetail, marula, nettle, okra, olive, sesame, tea_tree_eo, yucca | data/ingredients/ |
| recipes/ | 15 recipes | data/recipes/ |
| sources_wave2.yaml | 16 NEW source rows (source_id, citation, url) | append to the end of data/sources.yaml |
| corpus_licences_wave2.yaml | licence for each new source | for data/corpus/manifest.yaml |
| tests/test_library.py | replaces tests/test_library.py (2 lines changed, listed below) | tests/ |
| corpus/*.txt | 11 frozen source texts, 1 per open-licence source, named by source_id | data/corpus/ |
| corpus/manifest_wave2.yaml | 11 manifest rows: source_id, file, citation, url, licence, licence_url, used_for, downloaded, sha256 | append to data/corpus/manifest.yaml |

## Sources already in Wave 1

The cards also cite 10 sources that production data/sources.yaml already lists. They are not repeated, and their Wave 1 rows and URLs stay as they are:

almond_cir_2017, shared_aad-black-hair-tips, shared_allam-herbal-hair-review_2025, shared_gamage-sri-lanka-survey_2021, shared_mayo-callender-traction_2021, shared_mysore-arghya_2022, shared_tisserand-safety-guidelines, reetha_merget-occupational-allergy_2021, infused-oil_olive-herbs-6-months_2023, infused-oil_flaxseed-herbs-6-months_2021.

shared_ajao-sadgrove_2024 is not in production Wave 1, so it is the 16th new row (used by avocado and avocado_prewash_oil).

The tea tree recipe uses the Wave 1 card `jojoba` as its carrier.

## Test file changes

1. `test_wave1_loads_clean`: (15, 15) becomes (30, 30).
2. `test_unknown_ingredient`: used "argan" as its example of an ingredient missing from the library. Wave 2 adds an argan card, so the test failed. It now uses "no_such_entry".

## Recipe fields

- Every recipe has `prep_minutes` (making it), `use_minutes` (time on the hair or scalp) and `amount_basis: community_practice`.
- `bhringraj_infused_oil` keeps `shelf_life_source_ids`, which production library.py reads for shelf life over 3 days. It uses the same 2 IDs as Wave 1's amla_oil.
- Water and gel recipes are made fresh and used the same day (shelf_life_days 0).

## Test run (12/17/2026)

Run on the production files (supemi-library-for-review.zip) with Wave 2 added:
- load_library(): 30 cards, 30 recipes, 54 sources, no duplicate source IDs, no problems.
- pytest tests/test_library.py: 14 passed.
- Production Wave 1 alone, before adding Wave 2: 14 passed.

Passages: 87 in total. 74 are verbatim quotes checked against the downloaded full texts; 13 are table rows, marked "Table row".

## Corpus

- 11 texts: 9 open-access papers (7 CC BY 4.0, 1 CC BY-NC 4.0, 1 CC BY-NC-SA 3.0) and 2 EMA monographs ("Reproduction is authorised provided the source is acknowledged"). Each licence was read inside the downloaded file.
- Each .txt opens with source_id, citation, url and licence lines, then the title, abstract, sections and tables (cells split by |). Wording is unchanged; figure images and reference lists are left out.
- The 5 copyright sources (horsetail_cir_2026, ginseng_cir_2015, greentea_cir_2019, teatree_cir_2026, shared_aad-coloring-tips) are cited by link only and have no corpus file, as in Wave 1.
- Check run: all 26 verbatim card quotes taken from these 11 sources appear in their own .txt file, and every sha256 in the manifest matches its file.
- The manifest field names follow the build plan. The production manifest.yaml was not in the review files, so rename fields to match it if they differ.

## Still to do in the repo

- Rebuild the search index once the corpus files are in.
