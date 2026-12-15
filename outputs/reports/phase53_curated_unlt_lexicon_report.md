# Phase 5.3 Curated UNLT Urdu Lemma-POS Lookup

This is an exact single-token lexical lookup over Phase 5.2 NLLB-selected content-word and one-token function-word candidates. Multiword expressions are excluded. The dataset contains lemma/POS records, not sentence sequences; it was not used to train, fine-tune, or evaluate an HMM, and no Qwen sentence was generated for this phase.

## Curated dataset inspection

- Filename: `UNLT-POS-Train-Dataset.txt`
- SHA-256: `32a576ff6a4d0f7a467ec2248a82ce9c42b7744b4219c8871b4656fdd71d397d`
- Rows: 181863
- Unique lemma strings: 17064
- Lemmas occurring in more than one row: 8501
- Repeated rows beyond first occurrence: 164799
- Observed raw POS labels: `<empty>`, `APNA`, `AUXA`, `AUXM`, `AUXP`, `AUXT`, `AUXT `, `CC`, `CD`, `FF`, `FR`, `INJ`, `JJ`, `NEG`, `NN`, `NNP`, `OD`, `PDM`, `PRD`, `PRE`, `PRF`, `PRP`, `PRR`, `PRS`, `PRT`, `PSP`, `PSP `, `PU`, `Q`, `QM`, `RB`, `SC`, `SCK`, `SCP`, `SYM`, `VALA`, `VBF`, `VBF `, `VBI`, `index`, `pjak_uk`, `tests`, `trackr`
- Format/encoding: UTF-8 with BOM, tab-separated lemma and POS columns; no header row.
- Provenance/licence: supplied in `docs/resources/`; the accompanying `POS_SOURCES.md` does not list this file or its licence. The requested attribution to Dr. Jawad Shafi is retained; no licence terms are inferred.

## Summary

| Measure | Count |
| --- | ---: |
| Input single-token candidates | 33 |
| Exact NFC lemma matches | 28 |
| Supported | 14 |
| Mismatches | 5 |
| Ambiguous (multiple distinct POS labels) | 9 |
| Rows with unknown/unmapped curated POS tags | 0 |
| Tagset-review rows (unknown/unmapped label) | 0 |
| Not found | 5 |

## Matching and broad-POS mapping

Candidates are compared to raw dataset lemma strings using NFC normalization only. Original candidate and dataset surface strings are preserved. Repeated rows with the same exact POS label are collapsed to one distinct label for the lookup; multiple distinct labels yield an ambiguous status. No spelling variants, transliteration, roots, semantic similarity, or manual corrections are applied.

English C7 uses the established Phase 2 crosswalk (`src/lexicon_projection.py`). Curated tags use the documented broad map: NN→NOUN; NNP→PROPN; VBI/VBF→VERB; AUXA/AUXP/AUXT/AUXM→AUX; JJ→ADJ; RB→ADV; PRP/PDM/PRS/PRD/PRR/PRF/APNA→PRON; PRE/PSP→ADP; CC/SC/SCK/SCP→CONJ; NEG/PRT/VALA→PART; Q/CD/OD/FR/QM→NUM; FF→OTHER. Unlisted observed tags remain `CURATED_UNLT_LEXICON_TAGSET_REVIEW`; no category is guessed.

## Supported exact matches

| document_id | token_id | english_lemma | english_c7_pos | nllb_selected_urdu_candidate | curated_raw_pos | curated_broad_pos | phase53_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0000003 | 060 | new | JJ | نیا | JJ | ADJ | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000003 | 080 | model | NN1 | ماڈل | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000003 | 130 | safety | NN1 | حفاظت | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000003 | 140 | concerns | NN2 | خدشات | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000003 | 190 | Tuesday | NPD1 | منگل | NNP | PROPN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000007 | 030 | system | NN1 | نظام | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000007 | 060 | tasks | NN2 | کام | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000007 | 100 | web | NN1 | ویب | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000007 | 230 | company | NN1 | کمپنی | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000007 | 290 | safety | NN1 | حفاظت | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000007 | 300 | systems | NN2 | نظام | NN | NOUN | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000007 | 330 | said | VVD | کہا | VBF | VERB | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000003 | 030 | not | XX | نہیں | NEG | PART | CURATED_UNLT_LEXICON_POS_SUPPORTED |
| 0000007 | 161 | n't | XX | نہیں | NEG | PART | CURATED_UNLT_LEXICON_POS_SUPPORTED |

## POS mismatches

| document_id | token_id | english_lemma | english_broad_pos | nllb_selected_urdu_candidate | curated_raw_pos | curated_broad_pos | phase53_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0000003 | 040 | release | VERB | رہائی | NN | NOUN | CURATED_UNLT_LEXICON_POS_MISMATCH |
| 0000007 | 080 | browsing | VERB | براؤزنگ | NN | NOUN | CURATED_UNLT_LEXICON_POS_MISMATCH |
| 0000007 | 260 | Jain | PROPN | جین | NN | NOUN | CURATED_UNLT_LEXICON_POS_MISMATCH |
| 0000003 | 020 | will | AUX | ہونگے | NN | NOUN | CURATED_UNLT_LEXICON_POS_MISMATCH |
| 0000007 | 070 | like | ADP | جیسے | PRR | PRON | CURATED_UNLT_LEXICON_POS_MISMATCH |

## Ambiguous lemmas

| document_id | token_id | english_lemma | nllb_selected_urdu_candidate | curated_raw_urdu_lemma | curated_all_pos_labels | phase53_status |
| --- | --- | --- | --- | --- | --- | --- |
| 0000007 | 170 | quite | بہت | بہت | Q \| PU | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |
| 0000007 | 200 | bar | بار | بار | NN \| RB | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |
| 0000007 | 270 | head | سر | سر | NN \| NNP | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |
| 0000003 | 180 | on | پر | پر | PSP \| JJ \| NN \| SC | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |
| 0000007 | 110 | and | اور | اور | CC \| JJ \| SCP \| AUXT | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |
| 0000007 | 150 | itself | خود | خود | PRF \| NN | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |
| 0000007 | 210 | of | کے | کے | PSP \| SCK \| CD \| NN | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |
| 0000007 | 280 | of | کے | کے | PSP \| SCK \| CD \| NN | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |
| 0000007 | 310 | at | میں | میں | PSP \| PRP \| PRT | CURATED_UNLT_LEXICON_POS_AMBIGUOUS |

## Not found

| document_id | token_id | english_lemma | nllb_selected_urdu_candidate | phase52_status | phase52_observed_hmm_pos | evidence_source | phase53_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0000003 | 100 | Astra | آسٹر | TARGET_OCCURRENCE_INVALID |  | PHASE52_FALLBACK_REFERENCE | CURATED_UNLT_LEXICON_NOT_FOUND |
| 0000007 | 180 | meet | ملنا | SYNTHETIC_CONTEXT_POS_SUPPORTED | VBF | PHASE52_FALLBACK_REFERENCE | CURATED_UNLT_LEXICON_NOT_FOUND |
| 0000007 | 240 | standards | معیارات | SYNTHETIC_CONTEXT_POS_MISMATCH | NNP | PHASE52_FALLBACK_REFERENCE | CURATED_UNLT_LEXICON_NOT_FOUND |
| 0000007 | 250 | Saachi | ساچی | SYNTHETIC_CONTEXT_POS_SUPPORTED | NNP | PHASE52_FALLBACK_REFERENCE | CURATED_UNLT_LEXICON_NOT_FOUND |
| 0000003 | 110 | due | ادائگی | TARGET_OCCURRENCE_INVALID |  | PHASE52_FALLBACK_REFERENCE | CURATED_UNLT_LEXICON_NOT_FOUND |

## Unknown-tag review

_No records._

## Interpretation and fallback hierarchy

Curated Urdu POS labels originate from the manually prepared UNLT lemma-POS dataset. They provide direct lexical POS evidence for exact lemma matches, but do not independently verify English-to-Urdu translation equivalence or projected English USAS semantic labels.

Curated exact matches are the strongest POS evidence in this phase. Existing Phase 5.2 Qwen/HMM evidence is displayed only as a fallback/reference for candidates absent from the curated dataset; it is never converted into curated evidence. Qwen/HMM therefore remains only a synthetic-context fallback for candidates absent from this dataset. A compatible broad POS supports POS-category agreement only, not translation correctness or semantic equivalence.
