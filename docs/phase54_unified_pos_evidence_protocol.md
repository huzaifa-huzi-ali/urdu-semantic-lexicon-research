# Phase 5.4 Unified Urdu POS Evidence Pipeline

Phase 5.4 is a read-only evidence consolidation over the 33 Phase 5.3 source records. It joins Phase 5.3 curated lookup evidence and Phase 5.2 synthetic-context/HMM evidence using the exact (document_id, token_id) source identity, while retaining duplicate lemmas as separate records. It excludes MWEs.

No NLLB, Qwen, HMM, curated lookup, or other model/tagger is run. Phase 5.3 is the preferred evidence level. Phase 5.2 is consulted only when Phase 5.3 says CURATED_UNLT_LEXICON_NOT_FOUND and the Phase 5.2 source identity and NLLB candidate match exactly. A Phase 5.2 result never overrides a direct curated match, mismatch, ambiguity, or tagset review. Curated ambiguity is not resolved with synthetic context.

## Status mapping

| Phase 5.3 status | Phase 5.2 status | Unified status |
| --- | --- | --- |
| CURATED_UNLT_LEXICON_POS_SUPPORTED | Any | CURATED_DIRECT_POS_SUPPORTED |
| CURATED_UNLT_LEXICON_POS_MISMATCH | Any | CURATED_DIRECT_POS_MISMATCH |
| CURATED_UNLT_LEXICON_POS_AMBIGUOUS | Any | CURATED_POS_AMBIGUOUS |
| CURATED_UNLT_LEXICON_TAGSET_REVIEW | Any | CURATED_POS_TAGSET_REVIEW |
| CURATED_UNLT_LEXICON_NOT_FOUND | SYNTHETIC_CONTEXT_POS_SUPPORTED | SYNTHETIC_FALLBACK_POS_SUPPORTED |
| CURATED_UNLT_LEXICON_NOT_FOUND | SYNTHETIC_CONTEXT_POS_MISMATCH | SYNTHETIC_FALLBACK_POS_MISMATCH |
| CURATED_UNLT_LEXICON_NOT_FOUND | HMM_TAGSET_REVIEW | SYNTHETIC_FALLBACK_TAGSET_REVIEW |
| CURATED_UNLT_LEXICON_NOT_FOUND | Invalid, runtime error, unmatched, or otherwise unusable | SYNTHETIC_FALLBACK_UNRESOLVED |

The Phase 5.2 sentence, raw model response, raw HMM output, and observed HMM POS are copied into this audit only for eligible not-found fallback rows. Direct curated rows have no HMM fallback fields in Phase 5.4, preventing evidence-level conflation.

## Interpretation

Direct curated POS evidence originates from the manually prepared UNLT lemma-POS dataset. Synthetic fallback POS evidence originates from the existing Phase 5.2 Qwen-generated Urdu context and free HMM tagger. English USAS labels remain projected from English evidence and are not independently verified Urdu semantic annotations.

Direct curated evidence is preferred; Qwen/HMM is used only when curated exact lookup is not found; ambiguous curated entries are not automatically resolved. Broad POS compatibility does not prove translation or semantic equivalence. This phase does not change any Phase 1–5.3 evidence.
