# Phase 6 Tatoeba POS-Context Validation

Retrieval run: 2026-10-14T21:41:44Z

English USAS semantic labels are projected to Urdu translation candidates after POS compatibility checking. Phase 6 uses Tatoeba to provide external English POS-matching sentence context and uses NLLB for contextual Urdu translation.

| Measure | Count |
| --- | ---: |
| Candidates | 33 |
| Tatoeba English POS-context coverage | 13 |
| NLLB contextual translation coverage | 13 |
| Exact original-candidate surface matches | 6 |
| Changed candidate/span count | 0 |
| POS-supported | 4 |
| POS mismatches | 2 |
| Review/unavailable | 27 |

## Status counts

- `CONTEXTUAL_NLLB_ALIGNMENT_REVIEW`: 7
- `CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT`: 0
- `CONTEXTUAL_NLLB_HMM_RUNTIME_ERROR`: 0
- `CONTEXTUAL_NLLB_HMM_TAGSET_REVIEW`: 0
- `CONTEXTUAL_NLLB_MULTIWORD_TARGET`: 0
- `CONTEXTUAL_NLLB_POS_MISMATCH`: 2
- `CONTEXTUAL_NLLB_POS_SUPPORTED`: 4
- `TATOEBA_ENGLISH_POS_CONTEXT_NOT_FOUND`: 14
- `TATOEBA_ENGLISH_POS_CONTEXT_REVIEW`: 6

## Six-record smoke run

Targets: standards, Jain, will, like, release, browsing. Context matches: 2; NLLB sentences: 2.

## Evidence boundaries

Tatoeba sentences are naturally occurring corpus examples with direct paired Urdu translations. The contextual Urdu sentence in this audit is an NLLB translation of the selected Tatoeba English sentence, not the paired human Urdu sentence. No Qwen generation or semantic-sense filtering was used. Projected English USAS tags are not verified Urdu semantic tags.

English POS tagger: NLTK averaged_perceptron_tagger_eng; resource installed project-locally under `.nltk_data`.

NLLB load blocker (if any): `none`
HMM load blocker (if any): `none`
