# Projected C7-to-CLE POS Crosswalk

## Purpose

The active pipeline maps the CLAWS C7 category retained on each English token to a representative CLE code and compatible Urdu broad category. It documents a preliminary projection, not an independently observed annotation of the generated Urdu candidate.

## Mapping

| English broad POS | Projected CLE code | Projected Urdu broad POS |
| --- | --- | --- |
| NOUN | NN | NOUN |
| PROPN | NNP | PROPN |
| VERB | VBI | VERB |
| AUX | AUXM | AUX |
| ADJ | JJ | ADJ |
| ADV | RB | ADV |
| PRON | PRP | PRON |
| ADP | PSP | ADP |
| CONJ | CC | CONJ |
| PART | PRT | PART |

`DET`, `NUM`, and `OTHER` are `REVIEW_REQUIRED`, with no projected CLE code. The mapping is configured in `config/english_c7_to_projected_cle_pos.json`; compatibility statuses are in `config/c7_cle_compatibility_rules.json`.

## Limits

The source records are isolated English tokens, and the model translates isolated lemmas. No source sentence is reconstructed. Consequently, projected CLE codes and USAS tags are English-derived preliminary labels, not independently observed Urdu annotations. Grammar-dependent, unsafe-category, and multiword candidates remain outside the final six-column lexicon.

## Run

```powershell
python -m src.lexicon_projection
python -m src.phase2_pos_crosswalk_assessment
```
