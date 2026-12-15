# Phase 6 protocol: Tatoeba POS-context validation

Phase 6 reads the 33 content/function one-token source records from the Phase 5.4 unified audit and attaches the Phase 5.5 resolution status for reference. It preserves `(document_id, token_id)` identity, duplicate lemmas, and the existing isolated NLLB-selected Urdu candidate. Multiword resources are not inputs.

## External context retrieval

The implementation calls only Tatoeba's official, read-only `/v1/sentences` JSON API at `https://api.tatoeba.org/v1/sentences`. Each query is an English source surface with `lang=eng`, `trans:lang=urd`, `trans:is_direct=yes`, and a bounded result limit. Returned records must be direct English-to-Urdu linked pairs. No website HTML is scraped and no full corpus is downloaded. The selected sentence and its paired translation, IDs, attribution owner, and license are retained in the audit and `data/external/tatoeba_phase6/selected_pairs.tsv`; query summaries and rejected candidate POS diagnostics are in the retrieval manifest.

The public Tatoeba API documents stable `/v1` endpoints and direct-translation filters in its [OpenAPI specification](https://api.tatoeba.org/openapi.json). Tatoeba sentence text and translations remain user-contributed corpus material; attribution/license metadata returned by the API is retained record-by-record.

## Contextual English POS

English POS tagging uses NLTK 3.10.3's `averaged_perceptron_tagger_eng` with `TreebankWordTokenizer` and Penn Treebank tags. The specific POS model resource is stored under project-local `.nltk_data/taggers/averaged_perceptron_tagger_eng`; it is not Tatoeba data. The Penn-to-broad map is recorded in `src/phase6_tatoeba_pos_context.py`. A Tatoeba context is selectable only if the exact source surface occurs exactly once as a token, has a mapped broad POS, matches the stored English C7 broad POS, and the direct Urdu translation is present. Case is compared case-insensitively to allow sentence-initial capitalization; inflection or stemming is not used.

## Contextual Urdu translation and POS

The existing local `facebook/nllb-200-distilled-600M` model is configured `local_files_only=true`, deterministic decoding (`do_sample=false`, `num_beams=1`), and `eng_Latn → urd_Arab`. It receives the entire selected Tatoeba English sentence. Qwen is not loaded or called. The generated sentence is tagged with the existing `peermohtaram_urdu_pos_tagger` HMM adapter, loaded once per run, using its existing training data and tag inventory. The existing Phase 5.2 HMM-to-broad-POS mapping is reused in this read-only phase.

Alignment is deliberately conservative: the adapter records exact original-candidate surface occurrences in the contextual NLLB sentence and only extracts POS when exactly one such occurrence is also exactly one HMM token. This is a surface alignment heuristic, not a learned bilingual word aligner. If the original candidate is absent or ambiguous, the row remains an alignment review; the original candidate is never replaced. Multiword alignments are not squeezed into one token. The alignment method and raw evidence are disclosed per row.

## Status and semantic-label boundary

Only `CONTEXTUAL_NLLB_POS_SUPPORTED` rows receive a copy in `projected_english_usas_tags`. This field is English-origin projected evidence, never an Urdu semantic annotation. POS compatibility does not prove translation correctness, semantic equivalence, or the intended sense of the isolated source record. Phase 6 does not use Qwen, perform semantic-sense filtering, or alter prior evidence.

Allowed status values are `CONTEXTUAL_NLLB_POS_SUPPORTED`, `CONTEXTUAL_NLLB_POS_MISMATCH`, `CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT`, `CONTEXTUAL_NLLB_MULTIWORD_TARGET`, `TATOEBA_ENGLISH_POS_CONTEXT_NOT_FOUND`, `TATOEBA_ENGLISH_POS_CONTEXT_REVIEW`, `CONTEXTUAL_NLLB_ALIGNMENT_REVIEW`, `CONTEXTUAL_NLLB_HMM_TAGSET_REVIEW`, and `CONTEXTUAL_NLLB_HMM_RUNTIME_ERROR`.

Phase 1–5.5 artifacts are inputs/history and are not written by Phase 6.
