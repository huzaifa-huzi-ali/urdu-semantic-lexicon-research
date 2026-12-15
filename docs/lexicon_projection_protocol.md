# Preliminary English-to-Urdu Semantic Lexicon Projection

## Active inputs

The active pipeline reads only:

- `data/raw/english_semantic_lexicon.txt`
- `docs/resources/claws7_tagset.html`
- `docs/resources/urdu_pos_tagset_0.3.pdf`
- `.hf_models/facebook/nllb-200-distilled-600M`

Each English source record is processed independently. The pipeline does not reconstruct sentences, translate documents, align words, or run contextual Urdu POS tagging.

## Candidate generation

Local NLLB translates each English lemma alone with `eng_Latn` → `urd_Arab`, local files only, deterministic generation (`do_sample=false`, `num_beams=1`), and `max_new_tokens=32`. The untouched model text and a conservative normalized form are both retained. Normalization is NFC, whitespace collapse, tatweel removal, and Arabic kaf/yeh variant normalization only.

## Projected POS mapping

`config/english_c7_to_projected_cle_pos.json` maps C7 evidence to an English broad category, a representative projected CLE code, and a projected Urdu broad category. Example: `NN*` → `NOUN` → `NN` → `NOUN`; `VV*` → `VERB` → `VBI` → `VERB`.

The CLE code and broad category are projected from English C7 evidence. They are not independently observed Urdu POS. `DET`, `NUM`, and `OTHER` are unsafe categories without a one-to-one projected CLE code; they receive `REVIEW_REQUIRED` and never enter the final lexicon.

## Semantic-label projection

English USAS tags are copied only for usable Urdu-script, single-word candidates in eligible lexical categories: `NOUN`, `PROPN`, `VERB`, `ADJ`, and `ADV`. Each transfer is labelled: **English-origin projected labels; not independently confirmed Urdu semantic annotations.**

Grammar-dependent categories, unsafe categories, multiword candidates, and unusable outputs remain in the review queue. The final output contains only eligible lexical candidates and exactly six presentation columns.

## Outputs

- `data/experiments/projected_bilingual_lexicon_audit.tsv`
- `data/experiments/grammar_dependent_review_queue.tsv`
- `outputs/projected_urdu_semantic_lexicon.txt`
- `outputs/reports/lexicon_projection_report.md`
- `outputs/reports/pos_crosswalk_report.md`

## Run

```powershell
python -m pip install -r requirements.txt
python -m src.lexicon_projection
python -m src.phase2_pos_crosswalk_assessment
python -m pytest -q
```
