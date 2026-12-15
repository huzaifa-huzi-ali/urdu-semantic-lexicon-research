# Active pipeline

The active research pipeline is retained as a sequence of immutable inputs and additive derivatives:

- Phases 1–2: English isolated-token parsing and C7-to-CLE broad POS crosswalk.
- Phase 3: local translation-model benchmark evidence.
- Phase 3.1: candidate selection.
- Phase 4: consensus consolidation.
- Phase 4.1: exact-key English semantic-tag enrichment.
- Phase 5: optional synthetic-context Urdu POS support prototype, using only the 16 Phase 4.1 one-word consensus rows.

Important retained inputs and references include `data/raw/english_semantic_lexicon.txt`, `docs/resources/claws7_tagset.html`, `docs/resources/urdu_pos_tagset_0.3.pdf`, Phase 3 benchmark outputs, Phase 3.1 selection outputs, Phase 4 consolidation outputs, and Phase 4.1 semantic-enrichment outputs.

Older experimental artifacts are retained history. They are not automatically deleted, renamed, regenerated, or overwritten. Any deletion requires later explicit approval.

Phase 5 does not read `data/raw/urdu_semantic_lexicon.txt`, process multiword expressions, or create authentic-context evidence. Its semantic labels remain English-origin projections.
