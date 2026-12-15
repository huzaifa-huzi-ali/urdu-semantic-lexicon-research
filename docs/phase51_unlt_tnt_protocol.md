# Phase 5.1 UNLT + TnT protocol

Phase 5.1 reads only eligible rows from the latest Phase 5 audit; it does not generate or alter sentences. Eligibility requires `CLE_TAGGER_UNAVAILABLE`, one target occurrence, an exact Phase 3.1 trace, and a non-empty stored synthetic sentence.

The official public UCREL/UNLT repository is retained at `tools/UNLT`. Its README identifies the Urdu POS implementation in `UNLT/src/com/unlptk/postagger/Main.java` and `UrduPOSTagger.java` (the repository has no `driver/Main.java` or `driver/UrduPOSTagger.java`; the driver package provides `POSDriver`). The Java code invokes `tnt-para 1train.tt` then `tnt 1train <input> > <output>` in `UNLT/Library_Projects/TNTTagger`; it expects token-per-line `tokens.tt` input and produces a tabular token/tag output such as `pos_of_tokens.tt`. The checkout supplies training material but no `tnt` executable. The source does not declare a required Java version; Java is also unavailable on this host. No TnT binary is downloaded, substituted, or retrained.

If an official TnT executable is explicitly configured, a one-sentence smoke test (`یہ ماڈل مفید ہے۔`) may run first. Raw output, stderr, command/version fields, token/tag data, and target extraction evidence are retained. UNLT tags are compared against the CLE 0.3 inventory only after observation; non-CLE output is review-only and cannot produce a support status.
