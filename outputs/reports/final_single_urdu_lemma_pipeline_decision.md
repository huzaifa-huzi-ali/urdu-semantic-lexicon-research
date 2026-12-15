# Final single-Urdu-lemma pipeline: feasibility and resource decision

**Audit date:** 2026-10-15  
**Scope:** read-only feasibility audit of the fixed 33-record Phase 5.2/6.1 single-token source universe. No Tatoeba retrieval, NLLB translation, SimAlign alignment, Qwen generation, HMM tagging, model installation, model download, training, or final-lexicon generation was performed.

## Decision summary

The proposed final architecture is feasible, but **Phase 6.1 is not yet a lemma pipeline**. Its aligned Urdu value is a contextual surface token or span. A separate contextual Urdu lemmatizer is required after alignment, and the current HMM POS tagger cannot fill that role.

The recommended component for a controlled next-stage trial is **ÚFAL UDPipe 2 with the official `urdu-udtb-ud-2.17-251125` model**. It is the best fit found in this audit because one sentence-level component emits tokenization, contextual UPOS/XPOS/morphological features, and a true lemma field; it can run locally after a separately approved model acquisition; its published raw-text Urdu UDTB results are 94.13 UPOS and 97.35 lemma accuracy; and its official hosted instance passed the two requested feasibility probes. This recommendation is conditional on acceptance of the model/treebank's **CC BY-NC-SA 4.0** terms and on a later frozen-revision local evaluation. The software is MPL 2.0. [UDPipe 2 Urdu models and scores](https://ufal.mff.cuni.cz/udpipe/2/models), [UDPipe licensing](https://ufal.mff.cuni.cz/udpipe/1), [UD Urdu UDTB provenance and licence](https://universaldependencies.org/treebanks/ur_udtb/index.html)

The existing `peermohtaram/Urdu-POS-Tagger` HMM should remain a **diagnostic historical baseline only**. It should not gate the final result and must never be used as a lemmatizer. For the operational POS and lemma observations, evaluate UDPipe 2 first and benchmark it against Stanza and Trankit on a manually adjudicated Urdu sentence set before freezing the implementation.

There are **16 records with unresolved lexical or constructional usage** and **4 additional records whose expected Urdu realization may be multiword**. Those 20 records cannot honestly be forced to one Urdu lemma automatically: a human must select the intended English usage and, for an Urdu MWE, explicitly select whether a lexical head lemma is an acceptable representation. The remaining 13 are reasonable candidates for automatic single-lemma processing, but their output still requires contextual alignment and lemma validation.

## Required architectural distinction

1. **NLLB translates a complete English sentence into a complete Urdu sentence.** Its output is contextual translation, not a lemma lookup.
2. **SimAlign links the English target token to one or more Urdu surface tokens.** An aligned form such as `چھوڑا`, `چھوڑتے`, or `دیکھی` is still a surface form; alignment does not canonicalize it.
3. **A separate Urdu lemmatization or morphological-analysis component converts the aligned contextual form to a canonical lemma**, for example `چھوڑا` → `چھوڑنا` and `دیکھی` → `دیکھنا`.
4. **The HMM POS tagger is not a lemmatizer.** A POS label such as `VBF` or `NN` provides a grammatical category, not a canonical dictionary form. No suffix rule or manual substitution should be disguised as HMM output.
5. If SimAlign returns a multi-token Urdu span, each token must retain its own POS and lemma. A separate, documented head-selection decision is required before representing the whole English source record by one Urdu lemma.

This separation also preserves the research boundary: the English source artifact contains isolated token records, not original English sentences. Phase 6.1's retrieved English sentences are external POS-matching test contexts; they must not be described as reconstructed source sentences or as proof of the original author's intended sense.

## Source-side intent sheet

`intended_english_usage` below is a **pre-translation specification**, not an Urdu answer. Where it mentions a selected context, that is the stored external Phase 6.1 context and not original source context. No final Urdu lemma is proposed in this sheet.

| source_id | english_lemma | english_c7_pos | english_usas_tags | intended_english_usage | required_urdu_broad_pos | single_urdu_lemma_required | translation_shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0000007:240 | standards | NN2 | A5.1 G2.2 Q1.1 O2@ | Plural common noun; quality/norm/legal/textual senses remain unresolved by “I have standards.” | NOUN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:260 | Jain | NP1 | Z1mf[i3.2.2 Z3c[i3.2.2 | Proper name identifying Jain in the stored religion-related external context. | PROPN | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000003:020 | will | VM | T1.1.3 | Modal auxiliary expressing future/intention; “I will.” is elliptical and Urdu realization depends on an understood predicate. | AUX | true | POSSIBLE_URDU_MWE |
| 0000007:070 | like | II | Z5 | Adposition/comparative source category, but “Like hell!” is idiomatic and does not establish the isolated source usage. | ADP | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000003:040 | release | VVI | A1.7- A9- | Unresolved verb sense: free/let go versus publish/launch; these can require different Urdu lexical choices. | VERB | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:080 | browsing | VVG | X2.4 | Verbal activity of browsing; Urdu commonly permits a noun/light-verb construction rather than one simple verb token. | VERB | true | POSSIBLE_URDU_MWE |
| 0000003:060 | new | JJ | T3- | Attributive/predicative adjective meaning not old or recently introduced. | ADJ | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000003:080 | model | NN1 | O2/A5.4- A4.1 X4.2 A5.1+++ C1/S2mf B5/I3.2/S2mf | Common noun, but person, representation, design/type, and exemplar senses remain unresolved by “I'm a model.” | NOUN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000003:100 | Astra | NP1 | Z3 | Proper-name/Latin-form record; the stored quotation does not establish whether a name, title element, or Latin lexical item is intended. | PROPN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000003:130 | safety | NN1 | A15+ | Abstract common noun denoting safety/security. | NOUN | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000003:140 | concerns | NN2 | E6- I2.1 | Plural noun; worries and business/interests are both licensed by source semantic metadata. | NOUN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000003:190 | Tuesday | NPD1 | T1.3 | Proper temporal name for the weekday. | PROPN | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000007:030 | system | NN1 | X4.2 O3 M3 M4 Q1.3 Y2 B1 N2 G1.1c | Singular common noun denoting an organized system; one generic lexical head is expected despite broad domain alternatives. | NOUN | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000007:060 | tasks | NN2 | A1.1.1 P1 | Plural common noun meaning assigned pieces of work. | NOUN | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000007:100 | web | NN1 | Y2 L2 O2 | Common noun, but internet, spider web, and material/network senses are all present; “surfed the web” is only an external test context. | NOUN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:170 | quite | RR@ | A13.5 A13.6 A13.2 | Degree adverb, but scalar readings such as completely, fairly, or exactly are not resolved by the isolated record. | ADV | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:180 | meet | VVI | S3.1 M6 A1.1.1 X9.2+ A6.1+ | Verb, but encounter, assemble, satisfy, and conform senses remain possible in the source metadata. | VERB | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:200 | bar | NN1 | F2/H1c F2/H2 F2/H5 O2 O4.4 S8- G2.1c K2 | Highly polysemous common noun; “At the bar.” does not distinguish venue, counter, barrier, unit, or legal/professional senses. | NOUN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:230 | company | NN1 | I2.1/S5+c S5+c G3/S5+c S3.1 K4/S5+c | Common noun; business organization, companions, group, and related senses remain unresolved. | NOUN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:250 | Saachi | NP1 | Z1mf[i3.2.1 Z3c[i3.2.1 | Ungrounded proper name with no selected external context; identity and intended Urdu orthography require review. | PROPN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:270 | head | NN1 | B1 S7.1+/S2mf P1/S2mf X1 M6 A4.1 S2mf F2 H5/M4% | Highly polysemous noun; body part, leader, top/front, and other senses are licensed by the source metadata. | NOUN | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:290 | safety | NN1 | A15+ | Abstract common noun denoting safety/security; retained as a distinct source record. | NOUN | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000007:300 | systems | NN2 | X4.2 O3 M3 M4 Q1.3 Y2 B1 N2 | Plural common noun denoting organized systems; one singular canonical lexical head is expected. | NOUN | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000007:330 | said | VVD | Q2.1 | Past-tense speech verb; canonical verb lemma is required. | VERB | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000003:030 | not | XX | Z6 | Clause negation particle. | PART | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000003:110 | due | II21 | A2.2[i1.2.1 | Composite prepositional/adpositional source tag with no selected context; causal, scheduled, and payment-related uses must be distinguished. | ADP | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000003:180 | on | II | Z5 | Adposition source category, but “Go on!” is a phrasal/idiomatic external context and cannot determine the isolated source use. | ADP | true | HUMAN_USAGE_DECISION_REQUIRED |
| 0000007:110 | and | CC | Z5 | Coordinating conjunction. | CONJ | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000007:150 | itself | PPX1 | S5-[i2.2.2 Z8 | Reflexive/emphatic third-person neuter pronoun. | PRON | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000007:161 | n't | XX | Z6 | Contracted clause negation particle. | PART | true | SINGLE_URDU_LEMMA_EXPECTED |
| 0000007:210 | of | IO | Z5 | Genitive/relational adposition, but the selected “Of course.” context is an idiom with no independent one-token Urdu counterpart. | ADP | true | POSSIBLE_URDU_MWE |
| 0000007:280 | of | IO | Z5 | Genitive/relational adposition, retained as a distinct source record; selected context is the same idiom “Of course.” | ADP | true | POSSIBLE_URDU_MWE |
| 0000007:310 | at | II | Z5 | Locative/state adposition, but “At ease.” is construction-specific and does not identify the isolated source sense. | ADP | true | HUMAN_USAGE_DECISION_REQUIRED |

### Intent-sheet accounting

| translation_shape | count |
| --- | ---: |
| SINGLE_URDU_LEMMA_EXPECTED | 13 |
| POSSIBLE_URDU_MWE | 4 |
| HUMAN_USAGE_DECISION_REQUIRED | 16 |
| **Total** | **33** |

## Urdu lemmatization and morphology resource audit

No package or model was installed or downloaded into the project. The only executed feasibility probe was a stateless call to the official ÚFAL UDPipe hosted service; it did not alter pipeline artifacts and is not pipeline evidence.

| Candidate | Provider / repository or model | Licence | Urdu script | Lemmas, not only stems? | Local/offline? | Handles verbs? | Requested-form smoke result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **UDPipe 2 — recommended** | ÚFAL; model `urdu-udtb-ud-2.17-251125`, trained on UD Urdu UDTB | Software MPL 2.0; model/treebank CC BY-NC-SA 4.0 | Yes | Yes; CoNLL-U `LEMMA` is produced with UPOS/XPOS/features | Yes, after an explicitly approved model download | Yes, including `VerbForm`, aspect, gender, number and voice features | **PASS on official hosted service:** `چھوڑا` → `چھوڑنا` (`VERB/VM`); `دیکھی` → `دیکھنا` (`VERB/VM`). Exact raw probe is below. |
| Stanza Urdu UDTB | Stanford NLP `stanza`, Urdu package `ur_udtb` | Code Apache 2.0; Stanford language packs ODC Attribution 1.0 to the extent Stanford holds rights; underlying UDTB CC BY-NC-SA 4.0 | Yes | Yes; the lemma processor outputs `Word.lemma` using token text and UPOS | Yes after prefetch; `download_method=None` prevents later network use | Yes | Not executed: Stanza/model absent locally and this audit forbids installation/download. Official published Urdu UDTB lemma score is 95.58; the exact two-form acceptance probe remains mandatory. |
| Trankit Urdu | University of Oregon `nlp-uoregon/trankit`, language package `urdu` / UD Urdu UDTB | Code Apache 2.0; Urdu data package identifies UDTB CC BY-NC-SA 4.0 | Yes | Yes; structured token output includes `lemma`, UPOS, XPOS and features | Yes after cache population, but initialization auto-downloads if cache is missing | Yes | Not executed: package/model absent locally. The project currently warns of model-server/installation issues; the two-form probe and pinned-cache reproducibility must be tested before selection. |
| USCorpus / USCTools lemmatizer | Muhammad Humayoun et al., `humsha/USCorpus` | MIT repository licence | Yes | Yes; distinct `lemmatize`, `stemming`, and `morph_analysis` commands | Yes; Java command-line tool | Claimed morphology covers nouns, verbs and adjectives; table lookup is coverage-limited | Not executed: tool not installed. The paper reports a roughly 5,000-word lexicon covering about 140,000 forms, so OOV behavior must be tested explicitly. |
| MT-DMA | Saurav Jha et al., `srvCodes/morph_analyzer` | **No licence file identified in the public repository; do not operationalize until clarified** | Urdu mode is explicit | Yes; predicts lemma jointly with POS and six morphological features | Potentially, with its legacy Keras stack/models | Yes | Not executed: would require acquiring and validating legacy model/runtime assets. Repository terminology alternates between “roots” and lemma, so output semantics need audit. |
| CLE Urdu finite-state morphological analyzer | Center for Language Engineering / CRULP | Free-of-charge proprietary terms; redistribution/modification/package use restricted without written permission | Yes | **Not established from the public two-page setup note**; it describes derivation/inflection analysis but no machine-readable lemma contract | Legacy Windows/VC++6 environment only as documented | Morphological intent includes inflection, but verb lemma behavior was not demonstrated | Not executed. The official documentation lists legacy debug DLL dependencies; output format and the two requested transformations must be confirmed before use. |

Primary documentation: [Stanza pipeline and lemma contract](https://stanfordnlp.github.io/stanza/pipeline.html), [Stanza offline loading](https://stanfordnlp.github.io/stanza/getting_started.html), [Stanza Urdu benchmark](https://stanfordnlp.github.io/stanza/performance.html), [Trankit supported Urdu package](https://trankit.readthedocs.io/en/latest/pkgnames.html), [Trankit pipeline/output contract](https://github.com/nlp-uoregon/trankit/blob/master/docs/source/overview.md), [USCorpus tools](https://github.com/humsha/USCorpus), [MT-DMA repository](https://github.com/srvCodes/morph_analyzer), [CLE analyzer](https://cle.org.pk/software/langproc/MorphologicalAnalyzer.htm), [CLE licence](https://cle.org.pk/software/license/License02.html).

### UDPipe 2 feasibility smoke output

The input was two complete Urdu sentences so the forms were evaluated contextually. This was a remote, read-only feasibility call to ÚFAL's official endpoint, not a local installation and not evidence for any of the 33 records.

```conllu
# udpipe_model = urdu-udtb-ud-2.17-251125
# udpipe_model_licence = CC BY-NC-SA
# text = اس نے اسے چھوڑا۔
1	اس	وہ	PRON	PRP	Case=Acc|Number=Sing|Person=3|PronType=Prs
2	نے	نے	ADP	PSP	AdpType=Post
3	اسے	یہ	PRON	PRP	Case=Acc,Dat|Number=Sing|Person=3|PronType=Prs
4	چھوڑا	چھوڑنا	VERB	VM	Aspect=Perf|Gender=Masc|Number=Sing|Person=3|VerbForm=Part|Voice=Act
5	۔	۔	PUNCT	SYM	_

# text = اس نے فلم دیکھی۔
1	اس	یہ	PRON	PRP	Case=Acc|Number=Sing|Person=3|PronType=Prs
2	نے	نے	ADP	PSP	AdpType=Post
3	فلم	فلم	NOUN	NN	Case=Nom|Gender=Fem|Number=Sing|Person=3
4	دیکھی	دیکھنا	VERB	VM	Aspect=Perf|Gender=Fem|Number=Sing|Person=3|VerbForm=Part|Voice=Act
5	۔	۔	PUNCT	SYM	_
```

This probe demonstrates capability on two known forms only. It is not an accuracy evaluation, and it does not justify accepting unseen outputs without review.

## Stronger sentence-level Urdu POS options

| Option | Sentence-context evidence | Published Urdu evidence | Local/offline feasibility | Decision |
| --- | --- | --- | --- | --- |
| **UDPipe 2 Urdu UDTB** | Joint contextual tokenization, lemmatization, UPOS/XPOS/features and parsing | Current official model page reports 94.13 raw-text UPOS on UD 2.17 Urdu UDTB and 97.35 lemma accuracy | Yes after approved model acquisition | **Preferred operational candidate**, because POS and lemma remain token-aligned in one output. Benchmark in-domain before adoption. |
| **Stanza Urdu UDTB** | Neural sentence pipeline; POS consumes token/MWT context and feeds its lemma processor | Official Stanza UD 2.12 table reports Urdu UPOS 94.78 and lemma 95.58 | Yes after approved model acquisition; explicit offline mode exists | **Primary comparator**. Its reported numbers use a different release/setup and are not directly comparable to UDPipe 2. |
| **Trankit Urdu UDTB** | Transformer-based sentence pipeline with token-level UPOS/XPOS/features/lemma | Official package list includes Urdu/UDTB; toolkit paper reports strong multilingual contextual tagging, but this audit found no current Urdu-specific score table suitable for direct comparison | Yes after pinning and pre-populating cache; current repository notes download-server caveats | **Secondary comparator**, subject to reproducible package/model loading and exact licence capture. |
| Current free HMM | Sequence POS baseline, no lemma output | Already validated in Phase 5.2, but no common held-out comparison against the candidates above exists in this project | Already local | Retain for diagnostics and disagreement analysis only; do not use as final lemma or acceptance authority. |

The manually prepared Dr. Jawad Shafi UNLT lemma→POS dataset is a lexical table, not sentence/token sequences. It cannot provide transition statistics or contextual supervision and **must not be used to retrain an HMM sequence tagger**.

If no suitable pretrained local Urdu POS model can be accepted, the required additional resource is a sentence-level corpus with:

- authentic Urdu sentences and preserved sentence boundaries;
- token boundaries and stable token IDs/offsets;
- a canonical lemma for every syntactic word;
- contextual UPOS and, if the project needs CLE compatibility, a separately documented native XPOS/CLE tag with an adjudicated crosswalk;
- morphological features for verbs and auxiliaries (at minimum verb form, aspect, tense/mood where applicable, gender, number, person, and voice);
- explicit multiword-token and compound/light-verb annotation;
- train/dev/test splits with no sentence leakage, an annotation guide, double annotation/adjudication, provenance, domain labels, and a licence permitting the intended research use.

UD Urdu UDTB already has sentence structure, manually sourced POS information, lemmas, morphology, and dependencies, but it is news-domain data and is CC BY-NC-SA 4.0. The official treebank page reports roughly 138K tokens and notes that lemmas/UPOS/features were manually annotated in a non-UD scheme and automatically converted. An in-domain evaluation set covering this project's constructions is still required. [UD Urdu UDTB](https://universaldependencies.org/treebanks/ur_udtb/index.html)

## Records requiring explicit human usage or representation decisions

### Lexical/constructional intent unresolved (16)

`0000007:240 standards`, `0000007:070 like`, `0000003:040 release`, `0000003:080 model`, `0000003:100 Astra`, `0000003:140 concerns`, `0000007:100 web`, `0000007:170 quite`, `0000007:180 meet`, `0000007:200 bar`, `0000007:230 company`, `0000007:250 Saachi`, `0000007:270 head`, `0000003:110 due`, `0000003:180 on`, and `0000007:310 at`.

For these records, a reviewer must select an intended English usage before a single Urdu lemma can be claimed. In particular, `release` must remain unresolved until the reviewer chooses among at least free/let go, publish, or launch; the pipeline must not preselect `چھوڑنا`, `رہا کرنا`, or `جاری کرنا`.

### Structurally possible Urdu MWEs (4)

`0000003:020 will`, `0000007:080 browsing`, `0000007:210 of`, and `0000007:280 of`.

Even with a chosen sense, Urdu may express these with an inflected auxiliary, a light-verb construction, or a phrase whose tokens have different lemmas. If the final schema insists on exactly one Urdu lemma, an explicit policy and source-specific human decision must identify a lexical head; the system must not collapse the entire aligned span or assign one POS to it automatically.

## Recommended acceptance protocol for the next implementation task

1. Freeze the 33-row intent sheet and obtain explicit usage decisions for all `HUMAN_USAGE_DECISION_REQUIRED` records.
2. Obtain separate approval before downloading any lemmatizer/POS model. Pin model ID, revision/hash, licence, source URL, and cache path.
3. Run NLLB only on a complete, approved English context; use SimAlign only to locate Urdu surface token(s).
4. Run the selected Urdu sentence processor on the complete Urdu sentence and preserve raw token, lemma, UPOS, XPOS, features, and offsets.
5. Join alignment and morphology by exact token index/offset, not by substring. For a one-token alignment, accept only one non-empty lemma in Urdu script with a mapped POS compatible with the required broad category.
6. For a multi-token alignment, preserve every token's POS and lemma and route it to MWE/head-selection review. Do not silently choose the first or verbal token.
7. Route unknown lemmas, model disagreement, POS mismatch, name transliteration, or lemma normalization differences to review. Never generate a lemma manually inside the adapter.
8. Evaluate the frozen processor on a small manually adjudicated set that includes regular verbs, light verbs, compounds, names, particles, and both requested smoke forms before it gates any final lexicon.

## Preservation statement

This audit created only `outputs/reports/final_single_urdu_lemma_pipeline_decision.md`. It did not regenerate or edit any Phase 1–6.1 artifact, model, raw resource, count, status, context, translation, alignment, or HMM output. An aggregate SHA-256 over the 488 pre-existing files under `config/`, `data/`, `docs/`, `src/`, `tests/`, `tools/`, and `outputs/` (excluding this new report) was `f84dae51601679821f365382ccc9fe4acbe02b13e30f8e7861beb2616603d291` both before and after report creation.

## Final recommendation

Adopt **UDPipe 2 `urdu-udtb-ud-2.17-251125` as the first lemmatizer/POS candidate for a separately approved, local-only evaluation**, not yet as unquestioned gold. Keep the current HMM as a diagnostic baseline. Compare UDPipe with Stanza on a frozen in-domain adjudication set, and select the final component on exact lemma accuracy, aligned-token accuracy, POS accuracy, Urdu-script preservation, MWE behavior, reproducible offline loading, and licence fit—not on two smoke examples alone.

No model acquisition or Phase 6.1 rerun should occur until the usage decisions and MWE head policy are approved.
