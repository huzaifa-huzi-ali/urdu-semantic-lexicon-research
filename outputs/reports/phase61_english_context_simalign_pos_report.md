# Phase 6.1 Final Contextual POS Validation Pipeline

The contextual Urdu surface may differ from the earlier isolated NLLB candidate. Surface difference alone is not treated as a translation error or a POS-validation failure.

Phase 6.1 is the authoritative POS-validation architecture. Phase 5.2–5.5 evidence is preserved as historical/auxiliary evidence and does not gate acceptance.

The operational Urdu candidate is the contextual NLLB-selected Urdu surface aligned by SimAlign in the stored full-sentence NLLB translation. It is called a surface/candidate, not a lemma. No Tatoeba retrieval, NLLB translation, SimAlign alignment, HMM tagging, Qwen generation, curated lookup, manual adjudication, or semantic similarity was rerun or used as an acceptance gate.

English USAS labels remain projected English labels, not verified Urdu semantic labels.

## Accounting

| Measure | Count |
| --- | ---: |
| Fixed source universe | 33 |
| Contextual POS evaluations attempted | 25 |
| Supported | 10 |
| POS mismatches | 15 |
| Same contextual surface | 12 |
| Different contextual surface | 15 |
| Different contextual surface among evaluated rows | 13 |
| English context unavailable/review | 4 |
| Alignment unavailable/ambiguous | 2 |
| HMM runtime failure | 2 |
| Multiword-span review | 0 |

## Final status counts

- `ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS`: 2
- `CONTEXTUAL_POS_MISMATCH`: 15
- `CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS`: 10
- `ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW`: 4
- `HMM_RUNTIME_FAILURE`: 2
- `MULTIWORD_SPAN_REVIEW`: 0

## Interpretation

`DIFFERENT_CONTEXTUAL_SURFACE` is descriptive metadata only. It does not claim lemma identity and does not block broad-POS comparison. Multiword aligned spans remain separate and receive no single phrase-level POS. A POS mismatch remains review evidence and is not automatically an incorrect NLLB translation.
