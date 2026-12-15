# Phase 5.5 Reviewed POS Resolution and POS-Shift Handling

Phase 5.5 is a new resolution layer over Phase 5.4. It reads the unified audit and the explicit four-row manual-adjudication file, preserves all Phase 5.4 statuses and source evidence, and creates a separate review queue. It does not modify Phase 1–5.4 artifacts, the curated UNLT dataset, NLLB candidates, Qwen/HMM outputs, or prior statuses.

## Evidence types and status handling

The 16 Phase 5.4 strict POS-supported rows remain strict evidence (14 direct curated and 2 existing synthetic-HMM fallback). Four seeded manual contextual decisions apply only to the exact (document_id, token_id) plus matching English lemma, Urdu candidate, and Phase 5.4 status. They are shown as MANUAL_CONTEXTUAL_POS_SUPPORTED and never replace underlying curated labels, HMM tags, or Phase 5.4 status.

Two documented candidate cases, release → رہائی and browsing → براؤزنگ, are labeled SEMANTIC_CANDIDATE_POS_SHIFT: the candidate is retained while English and observed Urdu broad POS differ (VERB versus NOUN). They are not POS-supported matches and are excluded from the strict supported set.

All nine Phase 5.4 curated ambiguity records stay awaiting review. Compatible labels may be suggested from the documented curated-tag broad map, but suggestions never resolve ambiguity. In particular, quite → بہت remains pending: curated Q maps to NUM, not ADV, and is not guessed as ADV.

Astra → آسٹر remains a named-entity review case; due → ادائگی remains a context/translation-form review case. Neither is promoted to POS-supported status. Reviewers may make future decisions in a later adjudication file, but this phase does not infer them.

## Required notice

Manual contextual POS decisions are source-specific linguistic adjudications. They do not modify the underlying curated UNLT dataset or Phase 5.2 HMM output. POS-shift entries retain semantic-candidate status but are excluded from strict cross-lingual POS-compatible results.

Manual decisions are not curated UNLT labels, HMM observations, gold annotations, or semantic verification. Broad POS compatibility does not demonstrate translation equivalence or semantic equivalence. Phase 5.5 runs no translation model, sentence generator, HMM, or curated lookup.
