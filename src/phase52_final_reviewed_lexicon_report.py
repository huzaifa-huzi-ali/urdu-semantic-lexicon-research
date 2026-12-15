"""Read-only final reporting consolidation for Phase 5.2."""
from __future__ import annotations
import csv
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/"data/experiments/phase52_hmm_pos_audit.tsv"; MWE=ROOT/"data/experiments/phase52_nllb_multiword_expressions.tsv"
REPORT=ROOT/"outputs/reports/phase52_final_reviewed_lexicon_report.md"; TSV=ROOT/"outputs/phase52_final_reviewed_supported_lexicon.tsv"; TEXT=ROOT/"outputs/phase52_final_reviewed_supported_lexicon.txt"
SUPPORTED="SYNTHETIC_CONTEXT_POS_SUPPORTED"; MISMATCH="SYNTHETIC_CONTEXT_POS_MISMATCH"; REVIEW="HMM_TAGSET_REVIEW"; INVALID="TARGET_OCCURRENCE_INVALID"
COLUMNS=["document_id","token_id","english_lemma","english_c7_pos","english_broad_pos","english_usas_tags","urdu_candidate","synthetic_urdu_sentence","observed_hmm_pos","observed_broad_pos","POS comparison","status","evidence note"]
NOTE="Synthetic-context POS-supported projected label; broad POS compatibility only, not independent Urdu semantic validation."
def read(path):
    with path.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f,delimiter="\t"))
def supported_row(r):return {"document_id":r["document_id"],"token_id":r["token_id"],"english_lemma":r["english_lemma"],"english_c7_pos":r["english_c7_pos"],"english_broad_pos":r["english_broad_pos"],"english_usas_tags":r["english_usas_tags"],"urdu_candidate":r["nllb_urdu_candidate"],"synthetic_urdu_sentence":r["synthetic_urdu_sentence"],"observed_hmm_pos":r["observed_hmm_pos"],"observed_broad_pos":r["observed_broad_pos"],"POS comparison":r["broad_pos_comparison"],"status":r["phase52_status"],"evidence note":NOTE}
def table(headers,rows):return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |",*("| "+" | ".join(str(r.get(h," ")).replace("|","\\|").replace("\n","<br>") for h in headers)+" |" for r in rows)])
def run(audit_path=AUDIT,mwe_path=MWE,report_path=REPORT,tsv_path=TSV,text_path=TEXT):
    rows=read(audit_path); mwes=read(mwe_path); counts=Counter(r["phase52_status"] for r in rows); selected=[supported_row(r) for r in rows if r["phase52_status"]==SUPPORTED]
    tsv_path.parent.mkdir(parents=True,exist_ok=True)
    with tsv_path.open("w",encoding="utf-8",newline="") as f:w=csv.DictWriter(f,fieldnames=COLUMNS,delimiter="\t",lineterminator="\n");w.writeheader();w.writerows(selected)
    text_path.write_text("\n\n".join(f"{r['document_id']}:{r['token_id']} | {r['english_lemma']} ({r['english_c7_pos']}) | {r['english_usas_tags']} | {r['urdu_candidate']} | {r['observed_hmm_pos']} / {r['observed_broad_pos']} | {r['status']}" for r in selected)+"\n",encoding="utf-8")
    mismatches=[r for r in rows if r["phase52_status"]==MISMATCH]; reviews=[r for r in rows if r["phase52_status"]==REVIEW]; invalid=[r for r in rows if r["phase52_status"]==INVALID]
    content=sum(r["source_group"]=="CONTENT" for r in rows if r["phase52_status"]==SUPPORTED); function=sum(r["source_group"]=="FUNCTION" for r in rows if r["phase52_status"]==SUPPORTED)
    report=f"""# Phase 5.2 Final Reviewed Urdu Semantic Lexicon

## 1. Title and scope

This is an NLLB-only candidate pipeline with Qwen-generated synthetic Urdu context and POS evidence from the configured free HMM tagger.

## 2. Method summary

```text
English token + English C7 POS + English USAS tags
    ↓
NLLB-selected Urdu candidate
    ↓
Qwen synthetic Urdu sentence
    ↓
Free HMM Urdu POS observation
    ↓
Broad POS comparison
    ↓
Synthetic-context POS-supported projected label
```

## 3. Final summary

| Measure | Count |
| --- | ---: |
| SYNTHETIC_CONTEXT_POS_SUPPORTED | {counts[SUPPORTED]} |
| SYNTHETIC_CONTEXT_POS_MISMATCH | {counts[MISMATCH]} |
| HMM_TAGSET_REVIEW | {counts[REVIEW]} |
| TARGET_OCCURRENCE_INVALID | {counts[INVALID]} |
| Supported content-word entries | {content} |
| Supported function-word entries | {function} |
| Multiword expressions | {len(mwes)} |

## 4. Main reviewed lexicon

{table(COLUMNS,selected)}

## 5. Interpretation note

Urdu POS is observed from a free HMM tagger in Qwen-generated synthetic Urdu context. English USAS labels are projected from English evidence and are not independently verified Urdu semantic annotations.

`SYNTHETIC_CONTEXT_POS_SUPPORTED` validates broad POS compatibility only; it does not independently validate Urdu semantic equivalence.

## Appendix A — POS mismatches

These entries are excluded from the supported lexicon because the observed Urdu broad POS differs from the English broad POS.

{table(["document_id","token_id","english_lemma","english_c7_pos","urdu_candidate","observed_hmm_pos","observed_broad_pos","synthetic_urdu_sentence"],mismatches)}

## Appendix B — HMM tagset review

The observed HMM tag was not mapped automatically, so this entry is excluded from the supported lexicon.

{table(["document_id","token_id","english_lemma","urdu_candidate","observed_hmm_pos","hmm_tagset","raw_hmm_output","synthetic_urdu_sentence"],reviews)}

## Appendix C — invalid synthetic contexts

These are unresolved synthetic-context generation/alignment cases, not confirmed translation errors.

{table(["document_id","token_id","english_lemma","nllb_urdu_candidate","qwen_raw_response","qwen_generation_attempts","target_validation_reason","notes"],invalid)}

## Appendix D — multiword expressions

MWEs are excluded from single-token POS comparison because each Urdu token may receive a separate POS tag.

{table(["document_id","token_id","english_lemma","nllb_urdu_candidate","english_c7_pos","english_broad_pos","english_usas_tags","exclusion_reason"],[{**r,"exclusion_reason":r.get("exclusion_reason","")} for r in mwes])}

## Appendix E — provenance and limitations

- NLLB-only translation policy.
- Qwen context is synthetic.
- Free HMM provider: `peermohtaram/Urdu-POS-Tagger`, commit `24748db9aa377cbda16e0889000b5c5480606d92`.
- No semantic merging or normalization of distinct Urdu lemmas.
- No official Urdu semantic annotation claim.
- Phase 1–5.1 and Phase 5.2 evidence artifacts remain unchanged.
"""
    report_path.parent.mkdir(parents=True,exist_ok=True);report_path.write_text(report,encoding="utf-8",newline="\n");return selected,rows,mwes
if __name__=="__main__":run()
