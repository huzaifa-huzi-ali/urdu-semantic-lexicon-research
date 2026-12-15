# Phase 6.2 Contextual Candidate Reconciliation

Contextual POS support validates broad POS compatibility in external English context and an NLLB-translated Urdu sentence. English USAS labels remain projected English semantic labels, not independently verified Urdu semantic annotations.

Phase 6.2 is a read-only interpretation layer over stored Phase 6.1 evidence. It reruns no retrieval, translation, alignment, tagging, Qwen generation, or curated lookup.

## Summary

| Measure | Count |
| --- | ---: |
| Source records | 33 |
| Phase 6.1 changed-surface cases | 13 |
| Phase 6.1 POS mismatches | 3 |
| Final contextual POS-supported projected-label rows | 10 |
| Review queue rows | 23 |

## Changed-surface classifications

- `CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW`: 8
- `CONTEXTUAL_DIFFERENT_URDU_CANDIDATE`: 1
- `CONTEXTUAL_INFLECTION_OF_CANDIDATE`: 1
- `CONTEXTUAL_MULTIWORD_EXPRESSION`: 0
- `SAME_LEMMA_SURFACE_VARIANT`: 2
- `UNRESOLVED_REQUIRES_HUMAN_REVIEW`: 1

## POS-mismatch classifications

- `CONTEXTUAL_POS_SHIFT_CANDIDATE`: 1
- `CONTEXTUAL_TAGGER_OR_ALIGNMENT_REVIEW`: 2
- `UNRESOLVED_REQUIRES_HUMAN_REVIEW`: 0

## Changed-surface review

| Source ID | English | Original candidate | Contextual span | Relation | HMM POS | POS result | Final status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0000003 | will | ہونگے | گا. | CONTEXTUAL_DIFFERENT_URDU_CANDIDATE | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000007 | like | جیسے | - | CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000003 | release | رہائی | مجھے | CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW | PRP | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000003 | new | نیا | نہیں. | CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000003 | Astra | آسٹر | آسٹرا، | UNRESOLVED_REQUIRES_HUMAN_REVIEW | FF | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000007 | tasks | کام | کاموں | CONTEXTUAL_INFLECTION_OF_CANDIDATE | NN | COMPATIBLE | CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS |
| 0000007 | quite | بہت | نہیں. | CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000007 | meet | ملنا | ہیں. | CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000007 | head | سر | سر! | SAME_LEMMA_SURFACE_VARIANT | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000007 | said | کہا | کہا! | SAME_LEMMA_SURFACE_VARIANT | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000007 | of | کے | - | CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000007 | of | کے | - | CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW | PU | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |
| 0000007 | at | میں | آرام | CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW | NN | MISMATCH | CONTEXTUAL_CANDIDATE_RELATION_REVIEW |

## Contextual POS mismatches

| Source ID | English | Original candidate | Contextual span | Relation | HMM POS | POS result | Final status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0000007 | standards | معیارات | معیارات |  | NNP | MISMATCH | CONTEXTUAL_POS_MISMATCH_REVIEW |
| 0000007 | browsing | براؤزنگ | براؤزنگ |  | NN | MISMATCH | CONTEXTUAL_POS_MISMATCH_REVIEW |
| 0000007 | and | اور | اور |  | JJ | MISMATCH | CONTEXTUAL_POS_MISMATCH_REVIEW |

## Method boundaries

Distinct Urdu words are never silently merged. Only explicit recorded form evidence can link a surface variant or inflection. Multiword spans retain token-level evidence and receive no phrase-wide POS. A POS mismatch is not automatically an NLLB translation error.
