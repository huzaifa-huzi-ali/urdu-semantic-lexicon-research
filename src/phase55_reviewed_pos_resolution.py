"""Read-only Phase 5.5 manual POS adjudication and POS-shift layer."""
from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path

from src.phase53_curated_unlt_lexicon_pos import URDU_BROAD
from src.phase54_unified_pos_evidence import ROOT, read_tsv

CONFIG_PATH = ROOT / "config/phase55_reviewed_pos_resolution_config.json"
MANUAL_COLUMNS = [
    "document_id", "token_id", "english_lemma", "nllb_selected_urdu_candidate",
    "phase54_status", "reviewer", "review_basis", "manually_resolved_broad_pos",
    "decision", "notes",
]
RESOLUTION_COLUMNS = [
    "phase55_resolution_status", "evidence_type", "review_case_type",
    "suggested_compatible_curated_tags", "manual_reviewer", "manual_review_basis",
    "manual_resolved_broad_pos", "manual_decision", "manual_notes", "resolution_note",
    "phase52_original_status", "phase52_original_observed_hmm_pos",
    "phase52_original_observed_broad_pos", "phase52_original_tagset",
    "phase52_original_raw_hmm_output", "phase52_original_synthetic_sentence",
]
STRICT = {"CURATED_DIRECT_POS_SUPPORTED", "SYNTHETIC_FALLBACK_POS_SUPPORTED"}
AMBIGUOUS = "CURATED_POS_AMBIGUOUS"
UNRESOLVED_PHASE54 = {"SYNTHETIC_FALLBACK_UNRESOLVED", "SYNTHETIC_FALLBACK_TAGSET_REVIEW", "CURATED_POS_TAGSET_REVIEW"}
MANUAL_SUPPORTED = "MANUAL_CONTEXTUAL_POS_SUPPORTED"
POS_SHIFT = "SEMANTIC_CANDIDATE_POS_SHIFT"
AMBIGUITY_REVIEW = "CURATED_POS_AMBIGUOUS_AWAITING_REVIEW"
UNRESOLVED_REVIEW = "UNRESOLVED_CANDIDATE_REVIEW"
MANDATORY_NOTICE = (
    "Manual contextual POS decisions are source-specific linguistic adjudications. They do not modify the underlying curated UNLT dataset or Phase 5.2 HMM output. POS-shift entries retain semantic-candidate status but are excluded from strict cross-lingual POS-compatible results."
)
SHIFT_EXPLANATIONS = {
    ("0000003", "040"): "English release is VERB while the retained Urdu candidate رہائی is a NOUN; semantic candidate retained, POS shift excluded from strict support.",
    ("0000007", "080"): "English browsing is VERB while the retained Urdu candidate براؤزنگ is a NOUN; semantic candidate retained, POS shift excluded from strict support.",
}
UNRESOLVED_EXPLANATIONS = {
    ("0000003", "100"): "Named-entity review: Astra → آسٹر. Keep unresolved; do not force POS support.",
    ("0000003", "110"): "Context/translation-form review: due → ادائگی. Keep unresolved; do not force POS support.",
}
DEFAULT_SHIFT_RECORDS = [
    {"document_id": "0000003", "token_id": "040", "english_lemma": "release", "urdu_candidate": "رہائی", "english_broad_pos": "VERB", "observed_urdu_broad_pos": "NOUN"},
    {"document_id": "0000007", "token_id": "080", "english_lemma": "browsing", "urdu_candidate": "براؤزنگ", "english_broad_pos": "VERB", "observed_urdu_broad_pos": "NOUN"},
]


def read_manual(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if rows and list(rows[0]) != MANUAL_COLUMNS:
        raise ValueError("Manual adjudication TSV columns do not match the Phase 5.5 schema")
    return rows


def write_tsv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compatible_curated_tags(row: dict[str, str]) -> str:
    """Suggest mapped labels matching English broad POS; never resolve ambiguity."""
    broad = row.get("english_broad_pos", "")
    labels = [item.strip() for item in row.get("curated_all_pos_labels", "").split("|") if item.strip()]
    compatible = list(dict.fromkeys(tag for tag in labels if URDU_BROAD.get(tag) == broad))
    return " | ".join(compatible)


def resolve(
    phase54_rows: list[dict[str, str]],
    manual_rows: list[dict[str, str]],
    phase52_rows: list[dict[str, str]] | None = None,
    shift_records: list[dict[str, str]] | None = None,
    expected_count: int = 33,
) -> list[dict[str, str]]:
    manual_by_id: dict[tuple[str, str], dict[str, str]] = {}
    for m in manual_rows:
        key = (m["document_id"], m["token_id"])
        if key in manual_by_id:
            raise ValueError(f"Duplicate manual adjudication identity: {key}")
        manual_by_id[key] = m
    p52_by_id: dict[tuple[str, str], dict[str, str]] = {}
    for p52 in phase52_rows or []:
        key = (p52["document_id"], p52["token_id"])
        if key in p52_by_id:
            raise ValueError(f"Duplicate Phase 5.2 source identity: {key}")
        p52_by_id[key] = p52
    shifts = {
        (item["document_id"], item["token_id"]): item
        for item in (shift_records if shift_records is not None else DEFAULT_SHIFT_RECORDS)
    }
    source_ids: set[tuple[str, str]] = set()
    result: list[dict[str, str]] = []
    for source in phase54_rows:
        key = (source["document_id"], source["token_id"])
        if key in source_ids:
            raise ValueError(f"Duplicate Phase 5.4 source identity: {key}")
        source_ids.add(key)
        row = dict(source)
        row.update({name: "" for name in RESOLUTION_COLUMNS})
        manual = manual_by_id.pop(key, None)
        if manual:
            expected = {
                "english_lemma": source["english_lemma"],
                "nllb_selected_urdu_candidate": source["nllb_selected_urdu_candidate"],
                "phase54_status": source["unified_final_status"],
            }
            for field, value in expected.items():
                if manual[field] != value:
                    raise ValueError(f"Manual decision identity mismatch for {key}: {field}")
            if manual["decision"] != MANUAL_SUPPORTED:
                raise ValueError(f"Unsupported manual decision for {key}: {manual['decision']}")
            row["phase55_resolution_status"] = MANUAL_SUPPORTED
            row["evidence_type"] = "MANUAL_CONTEXTUAL_ADJUDICATION"
            row["review_case_type"] = "SOURCE_SPECIFIC_MANUAL_POS_RESOLUTION"
            row["manual_reviewer"] = manual["reviewer"]
            row["manual_review_basis"] = manual["review_basis"]
            row["manual_resolved_broad_pos"] = manual["manually_resolved_broad_pos"]
            row["manual_decision"] = manual["decision"]
            row["manual_notes"] = manual["notes"]
            row["resolution_note"] = "Manual decision applies only to this exact source record; Phase 5.4 and raw POS evidence remain unchanged."
            source_p52 = p52_by_id.get(key, {})
            if source_p52 and source_p52.get("nllb_urdu_candidate") == source["nllb_selected_urdu_candidate"]:
                row["phase52_original_status"] = source_p52.get("phase52_status", "")
                row["phase52_original_observed_hmm_pos"] = source_p52.get("observed_hmm_pos", "")
                row["phase52_original_observed_broad_pos"] = source_p52.get("observed_broad_pos", "")
                row["phase52_original_tagset"] = source_p52.get("hmm_tagset", "")
                row["phase52_original_raw_hmm_output"] = source_p52.get("raw_hmm_output", "")
                row["phase52_original_synthetic_sentence"] = source_p52.get("synthetic_urdu_sentence", "")
        elif key in shifts:
            shift = shifts[key]
            observed_broad = source["phase52_observed_broad_pos"] or source["curated_broad_pos"]
            if (
                source["english_lemma"] != shift["english_lemma"]
                or source["nllb_selected_urdu_candidate"] != shift["urdu_candidate"]
                or source["english_broad_pos"] != shift["english_broad_pos"]
                or observed_broad != shift["observed_urdu_broad_pos"]
            ):
                raise ValueError(f"POS-shift source evidence changed at {key}")
            row["phase55_resolution_status"] = POS_SHIFT
            row["evidence_type"] = "SEMANTIC_CANDIDATE_POS_SHIFT"
            row["review_case_type"] = "RETAINED_CANDIDATE_WITH_BROAD_POS_SHIFT"
            row["resolution_note"] = (
                f"English {shift['english_lemma']} is {shift['english_broad_pos']} while the retained Urdu candidate "
                f"{shift['urdu_candidate']} is a {shift['observed_urdu_broad_pos']}; semantic candidate retained, "
                "POS shift excluded from strict support."
            )
        elif source["unified_final_status"] == AMBIGUOUS:
            row["phase55_resolution_status"] = AMBIGUITY_REVIEW
            row["evidence_type"] = "CURATED_LEXICAL_POS_AMBIGUITY"
            row["review_case_type"] = "AWAITING_EXPLICIT_MANUAL_DECISION"
            row["suggested_compatible_curated_tags"] = compatible_curated_tags(source)
            if key == ("0000007", "170"):
                row["resolution_note"] = "quite → بہت remains pending; curated Q is not guessed as ADV without a documented tagset decision."
            else:
                row["resolution_note"] = "All curated POS labels remain visible; a compatible-tag suggestion is not a resolution."
        elif source["unified_final_status"] in STRICT:
            row["phase55_resolution_status"] = "STRICT_POS_SUPPORTED"
            row["evidence_type"] = source["evidence_level"]
            row["review_case_type"] = "NONE"
            row["resolution_note"] = "Existing Phase 5.4 strict broad-POS-supported result retained unchanged."
        else:
            row["phase55_resolution_status"] = UNRESOLVED_REVIEW
            row["evidence_type"] = source["evidence_level"]
            row["review_case_type"] = "UNRESOLVED_CANDIDATE_REVIEW"
            row["resolution_note"] = UNRESOLVED_EXPLANATIONS.get(
                key, "No Phase 5.5 decision; retain the source row for review."
            )
        result.append(row)
    if manual_by_id:
        raise ValueError(f"Manual adjudications do not match source IDs: {sorted(manual_by_id)}")
    if len(result) != expected_count:
        raise ValueError(f"Expected {expected_count} Phase 5.4 records; found {len(result)}")
    return result


def _esc(value: str) -> str:
    return html.escape(str(value or "—"))


def _details(row: dict[str, str]) -> str:
    entries = []
    for key, label in (
        ("phase52_original_synthetic_sentence", "Phase 5.2 source synthetic Urdu sentence"),
        ("phase52_original_raw_hmm_output", "Phase 5.2 source raw HMM output"),
        ("synthetic_urdu_sentence", "Existing Qwen synthetic Urdu sentence"),
        ("qwen_raw_response", "Raw Qwen response"),
        ("raw_hmm_output", "Raw HMM output"),
    ):
        if row.get(key):
            entries.append(f"<details><summary>{label}</summary><pre>{html.escape(row[key])}</pre></details>")
    return " ".join(entries) or "—"


def table(rows: list[dict[str, str]]) -> str:
    headings = ["Source ID", "English lemma / C7", "English broad POS", "Projected English USAS",
                "NLLB-selected Urdu candidate", "Phase 5.4 status", "Curated POS labels",
                "HMM POS (source evidence)", "Manual POS decision", "Suggested compatible tags",
                "Phase 5.5 evidence type / status", "Review note", "Raw/context evidence"]
    trs = []
    for r in rows:
        values = [
            f"{r['document_id']}:{r['token_id']}", f"{r['english_lemma']} / {r['english_c7_pos']}",
            r["english_broad_pos"], r["projected_english_usas_tags"], r["nllb_selected_urdu_candidate"],
            r["unified_final_status"], r["curated_all_pos_labels"],
            r["phase52_observed_hmm_pos"] or r["phase52_original_observed_hmm_pos"],
            r["manual_resolved_broad_pos"], r["suggested_compatible_curated_tags"],
            f"{r['evidence_type']} / {r['phase55_resolution_status']}", r["resolution_note"], _details(r),
        ]
        trs.append("<tr>" + "".join(
            f"<td>{v if i == 12 else _esc(v)}</td>" for i, v in enumerate(values)
        ) + "</tr>")
    if not trs:
        return "<p>No records.</p>"
    return "<div class=\"table-wrap\"><table><thead><tr>" + "".join(f"<th>{_esc(h)}</th>" for h in headings) + "</tr></thead><tbody>" + "".join(trs) + "</tbody></table></div>"


def render_html(rows: list[dict[str, str]]) -> str:
    groups = [
        ("Strict curated/HMM POS-supported evidence from Phase 5.4",
         [r for r in rows if r["phase55_resolution_status"] == "STRICT_POS_SUPPORTED"]),
        ("Manual contextual POS-supported entries",
         [r for r in rows if r["phase55_resolution_status"] == MANUAL_SUPPORTED]),
        ("Semantic candidates with POS shifts",
         [r for r in rows if r["phase55_resolution_status"] == POS_SHIFT]),
        ("Curated POS ambiguities awaiting review",
         [r for r in rows if r["phase55_resolution_status"] == AMBIGUITY_REVIEW]),
        ("Unresolved candidate cases",
         [r for r in rows if r["phase55_resolution_status"] == UNRESOLVED_REVIEW]),
    ]
    sections = "".join(
        f"<section class=\"section\"><h2>{html.escape(title)} <small>({len(items)})</small></h2>{table(items)}</section>"
        for title, items in groups
    )
    cards = [
        ("16", "Strict supported"), ("4", "Manual contextual support"),
        ("2", "POS shifts"), ("9", "Ambiguities awaiting review"),
        ("2", "Unresolved candidate cases"),
    ]
    card_html = "".join(f"<div class=\"panel stat-card\"><strong>{n}</strong><span>{html.escape(label)}</span></div>" for n, label in cards)
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Reviewed POS resolution and source-specific manual adjudication for Phase 5.5."><title>Phase 5.5 — Reviewed POS Resolution</title><link rel="stylesheet" href="assets/styles.css"><link rel="stylesheet" href="assets/flow.css"></head>
<body><header class="site-header"><div class="header-inner"><a class="brand" href="index.html">Urdu Semantic Lexicon Research</a><nav class="topnav"><a href="index.html">Overview</a><a href="pipeline_architecture.html">Architecture</a><a href="phase_05_4.html">Phase 5.4 unified evidence</a></nav></div></header>
<main class="page"><section class="hero"><div class="eyebrow">Read-only review layer · 33 source records</div><h1>Phase 5.5 — Reviewed POS Resolution and POS-Shift Handling</h1><p class="lede">Phase 5.5 preserves every Phase 5.4 decision and raw evidence field, then adds source-specific manual contextual adjudications, separate POS-shift cases, and explicit review queues.</p><div class="notice"><strong>Required notice.</strong> {html.escape(MANDATORY_NOTICE)}</div></section>
<section class="section"><h2>Evidence-type summary</h2><div class="grid grid-3">{card_html}</div><p class="section-intro">Strict support remains distinct from manual contextual support. POS-shift candidates are excluded from strict POS-compatible results.</p></section>
{sections}
<section class="section"><h2>Decision boundaries</h2><p>Manual decisions apply only to the exact source ID and matching English lemma, Urdu candidate, and Phase 5.4 status. Raw curated labels, HMM tags, and Phase 5.4 status remain unchanged. Curated ambiguity is not automatically resolved by selecting a compatible label. In particular, quite → بہت remains pending because Q is not guessed as ADV. Astra → آسٹر remains a named-entity review case; due → ادائگی remains a context/translation-form review case.</p><p>Manual contextual decisions are not curated UNLT or HMM evidence, and broad POS agreement does not prove translation or semantic equivalence.</p></section>
<a class="back" href="index.html">← Back to pipeline overview</a></main><footer class="site-footer">Phase 5.5 is a read-only adjudication layer; original Phase 1–5.4 evidence remains unchanged.</footer></body></html>'''


def run(config_path: Path = CONFIG_PATH) -> list[dict[str, str]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    p54_path = ROOT / config["phase54_audit_path"]
    manual_path = ROOT / config["manual_adjudications_path"]
    sources = read_tsv(p54_path)
    phase52_rows = read_tsv(ROOT / config["phase52_audit_path"])
    manual = read_manual(manual_path)
    rows = resolve(sources, manual, phase52_rows, config.get("pos_shift_source_ids"))
    columns = list(sources[0]) + RESOLUTION_COLUMNS
    write_tsv(ROOT / config["audit_output_path"], rows, columns)
    write_tsv(ROOT / config["review_queue_path"], [r for r in rows if r["phase55_resolution_status"] != "STRICT_POS_SUPPORTED"], columns)
    page_path = ROOT / config["documentation_page_path"]
    page_path.parent.mkdir(parents=True, exist_ok=True)
    page_path.write_text(render_html(rows), encoding="utf-8")
    return rows


if __name__ == "__main__":
    rows = run()
    print(json.dumps(dict(Counter(r["phase55_resolution_status"] for r in rows)), ensure_ascii=False, sort_keys=True))
