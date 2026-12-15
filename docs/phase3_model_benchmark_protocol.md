# Phase 3 Model-Benchmark Protocol

## Objective

Phase 3 compares two configured, local English-to-Urdu translation providers for producing isolated Urdu lexical candidates from the 48 English token records. It assesses candidate form, not automatic semantic validation.

## Inputs and boundaries

- Active input: `data/raw/english_semantic_lexicon.txt`.
- Read-only projected metadata: `config/english_c7_to_projected_cle_pos.json`.
- Providers and local paths: `config/phase3_model_benchmark_config.json`.
- Each lemma is sent independently to each provider exactly once. No sentence, paragraph, or document context is created.
- The separate Urdu vocabulary resource is outside this phase and is not read or queried.

## Providers

The registry config contains the existing local NLLB-200 provider and the configurable local IndicTrans2 provider (`ai4bharat/indictrans2-en-indic-dist-200M`), both with `eng_Latn` input and `urd_Arab` output. Loading always uses local files only. The IndicTrans2 implementation follows its official direct-model example: `AutoTokenizer` and `AutoModelForSeq2SeqLM` load with `trust_remote_code=True`; `IndicProcessor(inference=True)` preprocesses each one-item batch and postprocesses the decoded result with `lang="urd_Arab"`. It must run in the dedicated environment below because its remote model configuration imports `transformers.onnx`, which is available in Transformers 4.46.3 but absent in Transformers 5. The benchmark never downloads a model.

If the configured local directory or `IndicTransToolkit` is absent, Phase 3 writes one `MODEL_UNAVAILABLE` benchmark row per English record for that provider. If a locally available provider cannot initialize, Phase 3 writes `PROVIDER_INITIALIZATION_ERROR` rows instead of misclassifying the failure as per-lemma translation errors.

## Recorded checks

For every provider-result pair, the benchmark preserves raw model output and a conservative normalized candidate. It records Urdu-script detection, single-word detection, Latin/untranslated output, empty/error output, provider initialization errors, and the projected C7-to-CLE metadata. The CLE code and broad category are English-derived projected metadata, not observed Urdu POS. The report also records the Python, Transformers, Torch, and IndicTransToolkit versions used for the run.

`LEXICAL_CANDIDATE` means only that the output is Urdu-script, single-word, and falls in a safely projected lexical category. It does not add an entry to the Phase 1 final lexicon. Grammar-dependent categories, unsafe mappings, and unsuitable output forms remain review material.

English USAS tags appear in `projected_usas_tags` only for `LEXICAL_CANDIDATE` rows and carry the statement: “English-origin projected labels; not independently confirmed Urdu semantic annotations.”

## Outputs

- `data/experiments/phase3_model_benchmark.tsv`: two result rows per English record when both providers are configured.
- `data/experiments/phase3_human_review_template.tsv`: a blank review row for each benchmark result.
- `outputs/reports/phase3_model_benchmark_report.md`: provider rates and all source-token disagreements.

## Run

```powershell
uv venv --python 3.12 .venv-indictrans
uv pip install --python .\.venv-indictrans\Scripts\python.exe -r requirements-phase3-indictrans.txt
.\.venv-indictrans\Scripts\python.exe -m src.phase3_model_benchmark
.\.venv-indictrans\Scripts\python.exe -m pytest -q
```

The pins in `requirements-phase3-indictrans.txt` are Python 3.12, `transformers==4.46.3`, `tokenizers==0.20.3`, `IndicTransToolkit`, `torch`, and `sentencepiece`. Do not install them into the project's existing `.venv`.
