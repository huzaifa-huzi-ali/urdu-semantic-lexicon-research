# Projected English-to-Urdu Semantic Lexicon

This repository creates a preliminary bilingual lexicon from isolated English token records. Local NLLB translates each English lemma separately; English CLAWS C7 evidence is mapped to a representative projected CLE Urdu POS code and a projected Urdu broad category.

The Urdu POS and USAS semantic tags in the output are English-derived projected labels. They are not independently observed Urdu annotations.

## Scope

The active pipeline uses English token records, the local NLLB model, and the locally retained CLAWS C7/CLE POS reference documents. It does not reconstruct sentences, translate documents, perform alignment, tag contextual Urdu text, compare models, or use external lexical lookup.

`DET`, `NUM`, and `OTHER` have no safe one-to-one projected CLE code; they remain review-required. Grammar-dependent and multiword candidates also remain outside the final lexicon.

## Run

From the repository root, install the dependencies and download the NLLB model once. The translation pipeline loads the model from the local directory.

```powershell
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/nllb-200-distilled-600M', local_dir='.hf_models/facebook/nllb-200-distilled-600M', allow_patterns=['*.json', '*.model', 'pytorch_model.bin'])"
python -m src.lexicon_projection
python -m src.phase2_pos_crosswalk_assessment
python -m pytest -q
```

For experiments that use the external taggers, run `git submodule update --init --recursive`. The English context experiments also use `python -m nltk.downloader -d .nltk_data averaged_perceptron_tagger_eng` after installing NLTK. Optional model directories follow the same layout under `.hf_models/` for `ai4bharat/indictrans2-en-indic-dist-200M` and `Qwen/Qwen2.5-3B-Instruct`. Virtual environments, downloaded weights, and partial UDPipe downloads stay local.

## Outputs

- `data/experiments/projected_bilingual_lexicon_audit.tsv` — one audit row for each English input record.
- `data/experiments/grammar_dependent_review_queue.tsv` — non-final grammar-dependent, unsafe, multiword, and unusable cases.
- `outputs/projected_urdu_semantic_lexicon.txt` — six-column final projected lexicon, with projected CLE codes in the Urdu POS column.
- `outputs/reports/lexicon_projection_report.md` — pipeline status counts.
- `outputs/reports/pos_crosswalk_report.md` — projected C7-to-CLE crosswalk summary.

See [the projection protocol](docs/lexicon_projection_protocol.md) and [crosswalk method](docs/pos_crosswalk_method.md).
