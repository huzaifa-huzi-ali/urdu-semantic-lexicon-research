"""Phase 6.2: read-only reconciliation of stored Phase 6.1 contextual evidence."""
from __future__ import annotations

import csv
import html
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PHASE61_AUDIT = ROOT / "data/experiments/phase61_english_context_simalign_pos_audit.tsv"
PHASE54_AUDIT = ROOT / "data/experiments/phase54_unified_pos_evidence_audit.tsv"
PHASE55_AUDIT = ROOT / "data/experiments/phase55_reviewed_pos_resolution_audit.tsv"
AUDIT_OUT = ROOT / "data/experiments/phase62_contextual_candidate_reconciliation_audit.tsv"
REVIEW_OUT = ROOT / "data/experiments/phase62_contextual_candidate_reconciliation_review_queue.tsv"
REPORT_OUT = ROOT / "outputs/reports/phase62_contextual_candidate_reconciliation_report.md"
HTML_OUT = ROOT / "outputs/phase_documentation/phase_06_2.html"

RELATION_CLASSES = {
    "SAME_LEMMA_SURFACE_VARIANT",
    "CONTEXTUAL_INFLECTION_OF_CANDIDATE",
    "CONTEXTUAL_MULTIWORD_EXPRESSION",
    "CONTEXTUAL_DIFFERENT_URDU_CANDIDATE",
    "CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW",
    "UNRESOLVED_REQUIRES_HUMAN_REVIEW",
}
MISMATCH_CLASSES = {
    "CONTEXTUAL_POS_SHIFT_CANDIDATE",
    "CONTEXTUAL_TAGGER_OR_ALIGNMENT_REVIEW",
    "UNRESOLVED_REQUIRES_HUMAN_REVIEW",
}
SUPPORTED = "CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS"
NOTICE = (
    "Contextual POS support validates broad POS compatibility in external English context and an NLLB-translated "
    "Urdu sentence. English USAS labels remain projected English semantic labels, not independently verified Urdu "
    "semantic annotations."
)

AUDIT_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos", "english_usas_tags",
    "original_isolated_nllb_urdu_candidate", "external_english_pos_matching_context",
    "contextual_nllb_urdu_sentence", "simalign_urdu_target_span", "aligned_urdu_token_indices",
    "observed_hmm_pos", "observed_urdu_broad_pos", "contextual_pos_comparison", "phase61_status",
    "relation_classification", "relation_evidence", "pos_mismatch_classification", "phase54_status",
    "phase55_resolution_status", "projected_english_usas_label_status", "projected_english_usas_tags",
    "final_evidence_status", "raw_simalign_alignment_links", "raw_hmm_output", "notes",
]

# Source-specific decisions are deliberately narrow. They are not propagated to
# duplicate lemmas or candidate surfaces.
RELATION_OVERRIDES = {
    ("0000003", "020"): ("CONTEXTUAL_DIFFERENT_URDU_CANDIDATE", "Stored surfaces differ; no lexical-equivalence claim is made."),
    ("0000007", "070"): ("CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW", "Aligned span is punctuation, not a lexical Urdu target."),
    ("0000003", "040"): ("CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW", "SimAlign selected a pronoun while the translated predicate occurs elsewhere."),
    ("0000003", "060"): ("CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW", "Aligned token is sentence-final negation with attached punctuation."),
    ("0000003", "100"): ("UNRESOLVED_REQUIRES_HUMAN_REVIEW", "Surfaces differ beyond punctuation; no spelling or transliteration merge is permitted."),
    ("0000007", "060"): ("CONTEXTUAL_INFLECTION_OF_CANDIDATE", "Exact recorded form relation: کاموں is کام plus the visible Urdu suffix وں."),
    ("0000007", "170"): ("CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW", "Aligned token is sentence-final negation with attached punctuation."),
    ("0000007", "180"): ("CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW", "Aligned token is the sentence-final auxiliary/punctuation token, not the translated lexical verb."),
    ("0000007", "270"): ("SAME_LEMMA_SURFACE_VARIANT", "Contextual span equals the candidate after removal of attached exclamation punctuation only."),
    ("0000007", "330"): ("SAME_LEMMA_SURFACE_VARIANT", "Contextual span equals the candidate after removal of attached exclamation punctuation only."),
    ("0000007", "210"): ("CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW", "Aligned span is punctuation, not a lexical Urdu target."),
    ("0000007", "280"): ("CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW", "Aligned span is punctuation, not a lexical Urdu target."),
    ("0000007", "310"): ("CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW", "Aligned noun belongs to the idiomatic phrase; it is not the isolated adposition candidate."),
}
MISMATCH_OVERRIDES = {
    ("0000007", "240"): ("CONTEXTUAL_TAGGER_OR_ALIGNMENT_REVIEW", "Exact candidate aligned, but HMM NNP conflicts with English NOUN and the source-specific Phase 5.5 NOUN adjudication."),
    ("0000007", "080"): ("CONTEXTUAL_POS_SHIFT_CANDIDATE", "Phase 5.5 already records this source candidate as a retained VERB→NOUN POS shift."),
    ("0000007", "110"): ("CONTEXTUAL_TAGGER_OR_ALIGNMENT_REVIEW", "Exact conjunction surface aligned, but the contextual HMM returned JJ."),
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _indices(row: dict[str, str]) -> list[int]:
    try:
        return [int(i) for i in json.loads(row.get("aligned_urdu_token_indices") or "[]")]
    except (ValueError, TypeError, json.JSONDecodeError):
        return []


def classify_relation(row: dict[str, str]) -> tuple[str, str]:
    """Classify changed surfaces using only explicit stored/form evidence."""
    indices = _indices(row)
    span = row.get("aligned_urdu_span", "")
    if len(indices) > 1 or len(span.split()) > 1:
        return "CONTEXTUAL_MULTIWORD_EXPRESSION", "Stored SimAlign evidence links more than one Urdu token; token-level POS is retained without assigning one phrase POS."
    key = (row["document_id"], row["token_id"])
    if key in RELATION_OVERRIDES:
        return RELATION_OVERRIDES[key]
    return "UNRESOLVED_REQUIRES_HUMAN_REVIEW", "No explicit form relation is documented; no semantic, spelling, stemming, or synonym inference was applied."


def reconcile_row(row: dict[str, str], p54: dict[str, str], p55: dict[str, str]) -> dict[str, str]:
    out = {column: "" for column in AUDIT_COLUMNS}
    out.update({
        "document_id": row["document_id"], "token_id": row["token_id"],
        "english_lemma": row["english_lemma"], "english_c7_pos": row["english_c7_pos"],
        "english_broad_pos": row["english_broad_pos"], "english_usas_tags": row["english_usas_tags"],
        "original_isolated_nllb_urdu_candidate": row["original_nllb_urdu_candidate"],
        "external_english_pos_matching_context": row["tatoeba_english_sentence"],
        "contextual_nllb_urdu_sentence": row["nllb_contextual_urdu_sentence"],
        "simalign_urdu_target_span": row["aligned_urdu_span"],
        "aligned_urdu_token_indices": row["aligned_urdu_token_indices"],
        "observed_hmm_pos": row["aligned_urdu_hmm_pos"],
        "observed_urdu_broad_pos": row["aligned_urdu_broad_pos"],
        "contextual_pos_comparison": row["broad_pos_comparison"], "phase61_status": row["phase61_status"],
        "phase54_status": p54.get("unified_final_status", ""),
        "phase55_resolution_status": p55.get("phase55_resolution_status", ""),
        "raw_simalign_alignment_links": row["raw_simalign_alignment_links"],
        "raw_hmm_output": row["raw_hmm_output"],
    })
    status = row["phase61_status"]
    if status == "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT":
        relation, evidence = classify_relation(row)
        out["relation_classification"], out["relation_evidence"] = relation, evidence
    elif status == "CONTEXTUAL_NLLB_POS_MISMATCH":
        mismatch, note = MISMATCH_OVERRIDES.get(
            (row["document_id"], row["token_id"]),
            ("UNRESOLVED_REQUIRES_HUMAN_REVIEW", "No automatic explanation of the POS mismatch is supported."),
        )
        out["pos_mismatch_classification"], out["relation_evidence"] = mismatch, note

    indices = _indices(row)
    multiword = len(indices) > 1 or len(row.get("aligned_urdu_span", "").split()) > 1
    eligible_changed = (
        status == "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT"
        and out["relation_classification"] in {"SAME_LEMMA_SURFACE_VARIANT", "CONTEXTUAL_INFLECTION_OF_CANDIDATE"}
        and row["broad_pos_comparison"] == "COMPATIBLE"
        and not multiword
    )
    if status == "CONTEXTUAL_NLLB_POS_SUPPORTED" or eligible_changed:
        out["projected_english_usas_label_status"] = SUPPORTED
        out["projected_english_usas_tags"] = row["english_usas_tags"]
        out["final_evidence_status"] = SUPPORTED
        out["notes"] = "Broad POS compatible; projected tags remain English-origin labels."
    elif multiword:
        out["final_evidence_status"] = "CONTEXTUAL_MULTIWORD_REVIEW"
        out["notes"] = "Token-level HMM tags are retained; no single POS is assigned to the full expression."
    elif status == "CONTEXTUAL_NLLB_POS_MISMATCH":
        out["final_evidence_status"] = "CONTEXTUAL_POS_MISMATCH_REVIEW"
        out["notes"] = "POS mismatch retained for review; it is not classified as an incorrect translation."
    elif status == "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT":
        out["final_evidence_status"] = "CONTEXTUAL_CANDIDATE_RELATION_REVIEW"
        out["notes"] = "Original and contextual surfaces remain separate and unchanged."
    else:
        out["final_evidence_status"] = "PHASE61_UNAVAILABLE_OR_REVIEW"
        out["notes"] = "Phase 6.1 did not provide eligible contextual POS-supported evidence."
    return out


def _md(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def _table(rows: list[dict[str, str]], columns: list[tuple[str, str]]) -> list[str]:
    if not rows:
        return ["No records."]
    return [
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(_md(row[key]) for _, key in columns) + " |" for row in rows),
    ]


def render_report(rows: list[dict[str, str]]) -> str:
    phase61 = Counter(r["phase61_status"] for r in rows)
    relations = Counter(r["relation_classification"] for r in rows if r["relation_classification"])
    mismatches = Counter(r["pos_mismatch_classification"] for r in rows if r["pos_mismatch_classification"])
    final = Counter(r["final_evidence_status"] for r in rows)
    changed = [r for r in rows if r["phase61_status"] == "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT"]
    mismatch_rows = [r for r in rows if r["phase61_status"] == "CONTEXTUAL_NLLB_POS_MISMATCH"]
    lines = ["# Phase 6.2 Contextual Candidate Reconciliation", "", NOTICE, "",
             "Phase 6.2 is a read-only interpretation layer over stored Phase 6.1 evidence. It reruns no retrieval, translation, alignment, tagging, Qwen generation, or curated lookup.", "",
             "## Summary", "", "| Measure | Count |", "| --- | ---: |", f"| Source records | {len(rows)} |",
             f"| Phase 6.1 changed-surface cases | {phase61['CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT']} |",
             f"| Phase 6.1 POS mismatches | {phase61['CONTEXTUAL_NLLB_POS_MISMATCH']} |",
             f"| Final contextual POS-supported projected-label rows | {final[SUPPORTED]} |",
             f"| Review queue rows | {sum(r['final_evidence_status'] != SUPPORTED for r in rows)} |", "",
             "## Changed-surface classifications", ""]
    lines.extend(f"- `{key}`: {relations[key]}" for key in sorted(RELATION_CLASSES))
    lines.extend(["", "## POS-mismatch classifications", ""])
    lines.extend(f"- `{key}`: {mismatches[key]}" for key in sorted(MISMATCH_CLASSES))
    columns = [("Source ID", "document_id"), ("English", "english_lemma"), ("Original candidate", "original_isolated_nllb_urdu_candidate"),
               ("Contextual span", "simalign_urdu_target_span"), ("Relation", "relation_classification"),
               ("HMM POS", "observed_hmm_pos"), ("POS result", "contextual_pos_comparison"), ("Final status", "final_evidence_status")]
    lines.extend(["", "## Changed-surface review", "", *_table(changed, columns), "", "## Contextual POS mismatches", "",
                  *_table(mismatch_rows, columns), "", "## Method boundaries", "",
                  "Distinct Urdu words are never silently merged. Only explicit recorded form evidence can link a surface variant or inflection. Multiword spans retain token-level evidence and receive no phrase-wide POS. A POS mismatch is not automatically an NLLB translation error.", ""])
    return "\n".join(lines)


def _esc(value: Any) -> str:
    return html.escape(str(value or ""))


def render_html(rows: list[dict[str, str]]) -> str:
    groups = [
        ("Contextual POS-supported projected labels", lambda r: r["final_evidence_status"] == SUPPORTED),
        ("Changed contextual candidate review", lambda r: r["phase61_status"] == "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT" and r["final_evidence_status"] != SUPPORTED),
        ("Contextual POS mismatch review", lambda r: r["phase61_status"] == "CONTEXTUAL_NLLB_POS_MISMATCH"),
        ("Other unavailable or review evidence", lambda r: r["final_evidence_status"] == "PHASE61_UNAVAILABLE_OR_REVIEW"),
    ]
    sections = []
    for title, predicate in groups:
        group = [r for r in rows if predicate(r)]
        body = []
        for row in group:
            relation = row["relation_classification"] or row["pos_mismatch_classification"] or "UNCHANGED_OR_NOT_APPLICABLE"
            details = ("<details><summary>Full stored evidence</summary>"
                       f"<p><strong>English context:</strong> {_esc(row['external_english_pos_matching_context'])}</p>"
                       f"<p><strong>Urdu sentence:</strong> {_esc(row['contextual_nllb_urdu_sentence'])}</p>"
                       f"<p><strong>Raw alignment links:</strong></p><pre>{_esc(row['raw_simalign_alignment_links'])}</pre>"
                       f"<p><strong>Raw HMM output:</strong></p><pre>{_esc(row['raw_hmm_output'])}</pre></details>")
            values = [f"{row['document_id']}:{row['token_id']}", row["english_lemma"], row["original_isolated_nllb_urdu_candidate"],
                      row["simalign_urdu_target_span"], relation, row["observed_hmm_pos"], row["contextual_pos_comparison"], row["final_evidence_status"]]
            body.append("<tr>" + "".join(f"<td>{_esc(v)}</td>" for v in values) + f"<td>{details}</td></tr>")
        table = ("<p>No records.</p>" if not body else
                 "<div class='table-wrap'><table><thead><tr><th>Source ID</th><th>English</th>"
                 "<th>Original NLLB Candidate</th><th>Contextual Aligned Urdu Span</th><th>Relation Classification</th>"
                 "<th>HMM POS</th><th>POS Result</th><th>Final Evidence Status</th><th>Details</th></tr></thead>"
                 f"<tbody>{''.join(body)}</tbody></table></div>")
        sections.append(f"<section><h2>{_esc(title)} ({len(group)})</h2>{table}</section>")
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>Phase 6.2 Contextual Candidate Reconciliation</title><link rel='stylesheet' href='assets/styles.css'></head><body>"
            "<header class='site-header'><div class='header-inner'><a class='brand' href='index.html'>Urdu Semantic Lexicon Research</a>"
            "<nav class='topnav'><a href='pipeline_architecture.html'>Architecture</a><a href='phase_06_1.html'>Phase 6.1</a></nav></div></header>"
            "<main class='page'><h1>Phase 6.2: Contextual Candidate Reconciliation</h1>"
            f"<div class='notice'>{_esc(NOTICE)}</div><p>This page reconciles stored Phase 6.1 surfaces without rerunning any model or lookup.</p>{''.join(sections)}"
            "</main><footer class='site-footer'>Phase 6.2 preserves original isolated candidates and all upstream evidence.</footer></body></html>")


def run() -> list[dict[str, str]]:
    p61 = read_tsv(PHASE61_AUDIT)
    p54 = {(r["document_id"], r["token_id"]): r for r in read_tsv(PHASE54_AUDIT)}
    p55 = {(r["document_id"], r["token_id"]): r for r in read_tsv(PHASE55_AUDIT)} if PHASE55_AUDIT.exists() else {}
    rows = [reconcile_row(r, p54.get((r["document_id"], r["token_id"]), {}), p55.get((r["document_id"], r["token_id"]), {})) for r in p61]
    if len(rows) != len(p61) or len({(r["document_id"], r["token_id"]) for r in rows}) != len(rows):
        raise ValueError("Phase 6.2 must preserve every Phase 6.1 source record exactly once")
    write_tsv(AUDIT_OUT, rows)
    write_tsv(REVIEW_OUT, [r for r in rows if r["final_evidence_status"] != SUPPORTED])
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(render_report(rows), encoding="utf-8")
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(render_html(rows), encoding="utf-8")
    return rows


if __name__ == "__main__":
    result = run()
    print(json.dumps(dict(Counter(r["final_evidence_status"] for r in result)), ensure_ascii=False, sort_keys=True))
