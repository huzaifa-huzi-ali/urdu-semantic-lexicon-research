# Phase 6.1 protocol: English-context retrieval and SimAlign POS evaluation

Phase 6.1 is additive and read-only with respect to all Phase 1–6 evidence. The Phase 6.1 audit/review/report, retrieval-and-alignment manifest, Phase 6.1 HTML page, and the two navigation pages are Phase 6.1 derivatives. Existing Phase 6 audits, retrieval files, report, page, configuration, and code remain immutable inputs/reference.

## Candidate scope and evidence precedence

The 33 single-token records are selected by source identity from the Phase 5.4 unified evidence audit. Phase 5.5 is joined only to include its source-specific resolution status. Phase 6 is read to retain historical direct-pair fields where the selected English sentence ID is identical. Phase 6 pair evidence does not affect candidate selection. Duplicate records remain separate; MWEs are excluded. The original isolated NLLB candidate is copied to `original_nllb_urdu_candidate` and is never overwritten.

## English context selection

The retriever calls only the public Tatoeba `/v1/sentences` JSON API with `lang=eng`, the English source surface, a bounded result limit, `sort=words`, and `showtrans=none`. An Urdu translation is not requested or required. All bounded returned sentences are saved in `data/external/tatoeba_phase61/english_context_retrieval.tsv`, along with their IDs, license/owner metadata, tokenization, raw NLTK POS output, target count, POS category, and selection/rejection reason. The shortest usable sentence among exact-once target tokens whose Penn Treebank-derived broad POS matches the existing English C7 broad POS is selected. Unicode NFC and case-folding are used only for English token comparison; no stemming or morphological matching is done.

Tatoeba's stable public API and sentence search parameters are described in its [OpenAPI specification](https://api.tatoeba.org/openapi.json). The English contextual tagger is the project-local NLTK 3.10.3 `averaged_perceptron_tagger_eng` resource; broad POS is derived from the documented Penn Treebank mapping in the source.

## NLLB, SimAlign, and HMM

The selected complete English sentence is translated with the existing local NLLB model, `eng_Latn → urd_Arab`, local-files-only and deterministic settings. The paired Tatoeba Urdu sentence, if present in the Phase 6 historical row for the same English Tatoeba ID, is retained only as a historical reference. It is not fed to NLLB or used for alignment.

SimAlign is configured as `cisnlp/simalign` 0.4 with the `bert` preset (`bert-base-multilingual-cased`), BPE token handling, `mai` methods, and `itermax` target extraction. The official model alias resolves to `google-bert/bert-base-multilingual-cased`, commit `3f076fdb1ab68d5b2880cb87a0886f315b8146f8`; model-card license metadata is `apache-2.0`. Download completed at `2026-10-14T22:22:14Z` into `C:/Users/LENOVO/.cache/huggingface/hub/models--google-bert--bert-base-multilingual-cased/snapshots/3f076fdb1ab68d5b2880cb87a0886f315b8146f8`. The model weight `model.safetensors` is 714,290,682 bytes with SHA-256 `876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc`. Required tokenizer/config files were present and the run retained `local_files_only=true` plus Hugging Face/Transformers offline mode.

An offline smoke call used the configured `SentenceAligner.get_word_aligns(source_tokens, target_tokens)` API and returned raw `inter`, `mwmf`, and `itermax` links; `itermax` remained the selected target extraction method. The raw smoke input/output is also in the retrieval/alignment manifest and report. The library returns word-index links, not calibrated confidence scores, so the audit stores raw method links and does not fabricate a score. Target links must be present and contiguous. One-to-many links are retained as multiword spans; no single POS is assigned to them. Non-contiguous or absent links remain alignment review. The original candidate is compared only after alignment, never used as a substitute for alignment.

The existing `peermohtaram_urdu_pos_tagger` HMM adapter tags only the complete NLLB sentence. HMM POS is extracted only from SimAlign token indices. The existing Phase 5.2 HMM-to-broad-POS crosswalk is imported read-only. English USAS tags populate the projected field only when the aligned one-token candidate is unchanged and broad POS is compatible.

## Statuses and limitations

Allowed statuses are `CONTEXTUAL_NLLB_POS_SUPPORTED`, `CONTEXTUAL_NLLB_POS_MISMATCH`, `CONTEXTUAL_NLLB_MULTIWORD_TARGET`, `CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT`, `TATOEBA_ENGLISH_CONTEXT_NOT_FOUND`, `TATOEBA_ENGLISH_CONTEXT_REVIEW`, `CONTEXTUAL_NLLB_ALIGNMENT_REVIEW`, `CONTEXTUAL_NLLB_HMM_TAGSET_REVIEW`, and `CONTEXTUAL_NLLB_HMM_RUNTIME_ERROR`.

Phase 6.1 uses external English corpus context; it does not reconstruct the source English document's original sentences. NLLB output is a contextual machine translation of a selected Tatoeba English sentence, not a human Urdu Tatoeba translation. No Qwen call, semantic-sense filtering, or claim of verified Urdu semantics is made. POS compatibility does not establish English–Urdu semantic equivalence.

SimAlign's official usage interface is `SentenceAligner(...).get_word_aligns(source_tokens, target_tokens)`; see the [official SimAlign README](https://github.com/cisnlp/simalign/blob/master/README.md). The selected English contexts and stored NLLB translations were reused for the alignment rerun; neither Tatoeba retrieval nor NLLB translation was repeated. No Qwen or semantic-sense filtering was used. The legacy isolated candidate remains historical comparison only. Alignment failures, ambiguous/non-contiguous spans, HMM failures, and changed candidate surfaces remain review cases, not automatic translation errors.
