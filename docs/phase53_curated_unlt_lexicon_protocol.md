# Phase 5.3 Curated UNLT Urdu Lemma-POS Lookup

Phase 5.3 performs a direct lexical lookup. It consumes the 22 Phase 5.2 content candidates and 11 one-token function candidates. Multiword expressions are outside this phase. The dataset is lemma/POS pairs, not sentence sequences; it must not train, fine-tune, or evaluate an HMM. No Qwen sentence is generated, and Phase 5.3 never invokes Qwen or a tagger.

## Source inspection and provenance

Dataset: `docs/resources/UNLT-POS-Train-Dataset.txt`. It has a UTF-8 BOM, 181,863 tab-delimited rows, no header, and two columns: Urdu lemma and POS label. It contains 17,064 unique exact lemma strings; 8,501 lemma strings occur in more than one row (164,799 repeated rows beyond the first). Repeated identical labels are collapsed for distinct-label lookup; different labels are all retained and yield an ambiguous result. SHA-256: `32a576ff6a4d0f7a467ec2248a82ce9c42b7744b4219c8871b4656fdd71d397d`.

The observed raw label inventory is: `APNA`, `AUXA`, `AUXM`, `AUXP`, `AUXT`, `AUXT `, `CC`, `CD`, `FF`, `FR`, `INJ`, `JJ`, `NEG`, `NN`, `NNP`, `OD`, `PDM`, `PRD`, `PRE`, `PRF`, `PRP`, `PRR`, `PRS`, `PRT`, `PSP`, `PSP `, `PU`, `Q`, `QM`, `RB`, `SC`, `SCK`, `SCP`, `SYM`, `VALA`, `VBF`, `VBF `, `VBI`, `index`, `pjak_uk`, `tests`, `trackr`, and an empty label. Trailing-space and non-tag-looking values are retained as observed and are not silently cleaned.

The dataset was supplied in `docs/resources/` and is described in this task as manually prepared and verified by Dr. Jawad Shafi. Existing `POS_SOURCES.md` does not identify this file or provide license information. Accordingly, the report makes no license or redistribution claim. The original file is never written.

## Exact matching and status rules

Only Unicode NFC normalization is applied to lookup keys. The NLLB candidate and raw dataset lemma are preserved verbatim. No spelling correction/variant mapping, transliteration, stemming, root matching, semantic similarity, or manual correction is performed. Candidates remain separate source records keyed by `(document_id, token_id)`; duplicates are not deduplicated.

One distinct curated POS label is mapped and compared to English C7 broad POS using the existing crosswalk logic in `src/lexicon_projection.py`. More than one distinct curated label is `CURATED_UNLT_LEXICON_POS_AMBIGUOUS`, with every distinct label preserved; repeated instances of the same label alone do not create ambiguity. An observed label not in the documented map is `CURATED_UNLT_LEXICON_TAGSET_REVIEW`. A single mapped category produces `CURATED_UNLT_LEXICON_POS_SUPPORTED` or `CURATED_UNLT_LEXICON_POS_MISMATCH` according to broad-category comparison. An absent exact lemma is `CURATED_UNLT_LEXICON_NOT_FOUND`.

The documented Urdu broad map is: NN→NOUN; NNP→PROPN; VBI/VBF→VERB; AUXA/AUXP/AUXT/AUXM→AUX; JJ→ADJ; RB→ADV; PRP/PDM/PRS/PRD/PRR/PRF/APNA→PRON; PRE/PSP→ADP; CC/SC/SCK/SCP→CONJ; NEG/PRT/VALA→PART; Q/CD/OD/FR/QM→NUM; FF→OTHER. Other inventory members are unmapped and require review. English C7 broad mapping is the already documented Phase 2 mapping.

## Evidence hierarchy and limitations

An exact curated lookup is direct lexical POS evidence and takes precedence. For `CURATED_UNLT_LEXICON_NOT_FOUND` rows only, Phase 5.2 status and observed HMM tag are included as fallback/reference fields if the source identity and unchanged candidate match. These do not change the Phase 5.3 status or evidence source. The Phase 5.2 synthetic Urdu sentence is not regenerated or used for curated lookup.

Curated Urdu POS labels originate from the manually prepared UNLT lemma-POS dataset. They provide direct lexical POS evidence for exact lemma matches, but do not independently verify English-to-Urdu translation equivalence or projected English USAS semantic labels.

English USAS tags remain English-origin projected semantic labels. A broad POS match is not semantic validation, translation validation, or an official Urdu semantic annotation. The source dataset is not treated as a sentence corpus and is not used for sequence tagging.
