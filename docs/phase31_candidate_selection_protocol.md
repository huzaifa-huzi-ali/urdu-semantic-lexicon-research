# Phase 3.1 candidate-selection protocol

## Scope

Phase 3.1 reads only `data/experiments/phase3_model_benchmark.tsv`. It combines the NLLB and IndicTrans2 rows into one evidence record for each original English token. It does not import model providers, run translation, consult the Urdu semantic lexicon, or alter Phase 1, Phase 2, or Phase 3 files.

## Evidence outcomes

Only `NOUN`, `PROPN`, `VERB`, `ADJ`, and `ADV` are content categories for projected one-word output.

- `AGREED_SINGLE_WORD_CANDIDATE`: both providers supplied the same normalized Urdu-script projected one-word candidate.
- `NLLB_PREFERRED_PROJECTED_CANDIDATE`: NLLB alone supplied a projected one-word candidate while IndicTrans2 was multiword or non-Urdu-script.
- `INDICTRANS_PREFERRED_PROJECTED_CANDIDATE`: IndicTrans2 alone supplied a projected one-word candidate while NLLB was multiword, non-Urdu-script, or empty.
- `MULTIWORD_LEXICAL_EXPRESSION_REVIEW`: a content token has an Urdu-script multiword expression but no one-word outcome takes precedence. These rows are exported for a separate dictionary section and remain outside one-word lexical output.
- `MODEL_DISAGREEMENT_REVIEW`: both providers supplied different projected one-word candidates.
- `GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW`: grammar-dependent, non-content, unsafe, or otherwise unselected rows remain outside lexical output.

These outcomes compare model output and English-origin projected metadata only. They do not make semantic or lexical assertions beyond the recorded evidence.

## Outputs

- `data/experiments/phase31_candidate_selection.tsv`: one comparison record for every original English token.
- `outputs/phase31_multiword_urdu_lexical_expressions.txt`: review-only multiword proposals for a separate dictionary section.
- `outputs/reports/phase31_candidate_selection_report.md`: separate sections for one-word projected candidates, multiword expressions, model disagreements, and grammar/unsafe review rows.

## Run

```powershell
python -m src.phase31_candidate_selection
python -m pytest -q
```
