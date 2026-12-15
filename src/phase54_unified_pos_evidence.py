"""Read-only Phase 5.2/5.3 unified POS evidence consolidation."""
from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/phase54_unified_pos_evidence_config.json"
AUDIT_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos",
    "projected_english_usas_tags", "nllb_selected_urdu_candidate", "phase53_status",
    "curated_raw_urdu_lemma", "curated_all_pos_labels", "curated_broad_pos",
    "phase52_status", "phase52_observed_hmm_pos", "phase52_observed_broad_pos",
    "synthetic_urdu_sentence", "qwen_raw_response", "raw_hmm_output",
    "hmm_tagset", "evidence_level", "broad_pos_comparison", "unified_final_status",
    "evidence_note", "source_group",
]
DIRECT_MAP = {
    "CURATED_UNLT_LEXICON_POS_SUPPORTED": "CURATED_DIRECT_POS_SUPPORTED",
    "CURATED_UNLT_LEXICON_POS_MISMATCH": "CURATED_DIRECT_POS_MISMATCH",
    "CURATED_UNLT_LEXICON_POS_AMBIGUOUS": "CURATED_POS_AMBIGUOUS",
    "CURATED_UNLT_LEXICON_TAGSET_REVIEW": "CURATED_POS_TAGSET_REVIEW",
}
FALLBACK_MAP = {
    "SYNTHETIC_CONTEXT_POS_SUPPORTED": "SYNTHETIC_FALLBACK_POS_SUPPORTED",
    "SYNTHETIC_CONTEXT_POS_MISMATCH": "SYNTHETIC_FALLBACK_POS_MISMATCH",
    "HMM_TAGSET_REVIEW": "SYNTHETIC_FALLBACK_TAGSET_REVIEW",
}
PROVENANCE = (
    "Direct curated POS evidence originates from the manually prepared UNLT lemma-POS dataset. "
    "Synthetic fallback POS evidence originates from the existing Phase 5.2 Qwen-generated Urdu context "
    "and free HMM tagger. English USAS labels remain projected from English evidence and are not "
    "independently verified Urdu semantic annotations."
)
SUPPORTED = {"CURATED_DIRECT_POS_SUPPORTED", "SYNTHETIC_FALLBACK_POS_SUPPORTED"}
MISMATCHED = {"CURATED_DIRECT_POS_MISMATCH", "SYNTHETIC_FALLBACK_POS_MISMATCH"}
AMBIGUOUS = {"CURATED_POS_AMBIGUOUS"}
UNRESOLVED = {"SYNTHETIC_FALLBACK_UNRESOLVED", "SYNTHETIC_FALLBACK_TAGSET_REVIEW", "CURATED_POS_TAGSET_REVIEW"}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _unique_by_identity(rows: list[dict[str, str]], label: str) -> dict[tuple[str, str], dict[str, str]]:
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (row["document_id"], row["token_id"])
        if key in indexed:
            raise ValueError(f"Duplicate {label} source identity: {key}")
        indexed[key] = row
    return indexed


def consolidate(phase53_rows: list[dict[str, str]], phase52_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Join audits by identity; Phase 5.2 can affect only exact not-found rows."""
    p52_by_id = _unique_by_identity(phase52_rows, "Phase 5.2")
    seen: set[tuple[str, str]] = set()
    output: list[dict[str, str]] = []
    for p53 in phase53_rows:
        identity = (p53["document_id"], p53["token_id"])
        if identity in seen:
            raise ValueError(f"Duplicate Phase 5.3 source identity: {identity}")
        seen.add(identity)
        row = {column: "" for column in AUDIT_COLUMNS}
        copied = {
            "document_id": "document_id", "token_id": "token_id",
            "english_lemma": "english_lemma", "english_c7_pos": "english_c7_pos",
            "english_broad_pos": "english_broad_pos", "projected_english_usas_tags": "english_usas_tags",
            "nllb_selected_urdu_candidate": "nllb_selected_urdu_candidate", "phase53_status": "phase53_status",
            "curated_raw_urdu_lemma": "curated_raw_urdu_lemma",
            "curated_all_pos_labels": "curated_all_pos_labels", "curated_broad_pos": "curated_broad_pos",
            "broad_pos_comparison": "broad_pos_comparison", "source_group": "source_group",
        }
        for out, source in copied.items():
            row[out] = p53.get(source, "")
        p53_status = p53["phase53_status"]
        if p53_status in DIRECT_MAP:
            row["unified_final_status"] = DIRECT_MAP[p53_status]
            row["evidence_level"] = "LEVEL_1_CURATED_DIRECT"
            row["evidence_note"] = "Curated exact lemma-POS evidence takes precedence; Phase 5.2 was not used."
        elif p53_status == "CURATED_UNLT_LEXICON_NOT_FOUND":
            p52 = p52_by_id.get(identity, {})
            if not p52 or p52.get("nllb_urdu_candidate", "") != p53.get("nllb_selected_urdu_candidate", ""):
                p52 = {}
            p52_status = p52.get("phase52_status", "")
            row["phase52_status"] = p52_status
            row["evidence_level"] = "LEVEL_2_SYNTHETIC_FALLBACK" if p52 else "LEVEL_2_SYNTHETIC_FALLBACK_UNAVAILABLE"
            row["phase52_observed_hmm_pos"] = p52.get("observed_hmm_pos", "")
            row["phase52_observed_broad_pos"] = p52.get("observed_broad_pos", "")
            row["broad_pos_comparison"] = p52.get("broad_pos_comparison", "")
            row["synthetic_urdu_sentence"] = p52.get("synthetic_urdu_sentence", "")
            row["qwen_raw_response"] = p52.get("qwen_raw_response", "")
            row["raw_hmm_output"] = p52.get("raw_hmm_output", "")
            row["hmm_tagset"] = p52.get("hmm_tagset", "")
            row["unified_final_status"] = FALLBACK_MAP.get(p52_status, "SYNTHETIC_FALLBACK_UNRESOLVED")
            row["evidence_note"] = (
                "Phase 5.2 HMM evidence is fallback only because no exact curated lemma was found."
                if p52_status in FALLBACK_MAP else
                "No usable linked Phase 5.2 result; candidate remains unresolved at fallback level."
            )
        else:
            raise ValueError(f"Unsupported Phase 5.3 status {p53_status!r} for source {identity}")
        output.append(row)
    if set(p52_by_id) != seen:
        raise ValueError("Phase 5.2 and Phase 5.3 source identities differ")
    return output


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _evidence_details(row: dict[str, str]) -> str:
    chunks: list[str] = []
    if row["synthetic_urdu_sentence"]:
        chunks.append(f"<details><summary>Existing Phase 5.2 Qwen sentence</summary><pre>{html.escape(row['synthetic_urdu_sentence'])}</pre></details>")
    if row["qwen_raw_response"]:
        chunks.append(f"<details><summary>Raw Qwen response</summary><pre>{html.escape(row['qwen_raw_response'])}</pre></details>")
    if row["raw_hmm_output"]:
        chunks.append(f"<details><summary>Raw Phase 5.2 HMM output</summary><pre>{html.escape(row['raw_hmm_output'])}</pre></details>")
    return " ".join(chunks) or "—"


def _display_table(rows: list[dict[str, str]]) -> str:
    headers = ["Source ID", "English lemma / C7", "Projected English USAS", "NLLB-selected Urdu candidate",
               "Evidence level", "Curated POS", "Fallback HMM POS", "Broad POS comparison",
               "Unified status", "Evidence note", "Expandable evidence"]
    body = []
    for r in rows:
        vals = [f"{r['document_id']}:{r['token_id']}", f"{r['english_lemma']} / {r['english_c7_pos']}",
                r["projected_english_usas_tags"], r["nllb_selected_urdu_candidate"], r["evidence_level"],
                r["curated_all_pos_labels"] or "—", r["phase52_observed_hmm_pos"] or "—",
                r["broad_pos_comparison"] or "—", r["unified_final_status"], r["evidence_note"], _evidence_details(r)]
        body.append("<tr>" + "".join(f"<td>{v if i == 10 else html.escape(v)}</td>" for i, v in enumerate(vals)) + "</tr>")
    return "<div class=\"table-wrap\"><table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"


def render_html(rows: list[dict[str, str]]) -> str:
    counts = Counter(r["unified_final_status"] for r in rows)
    groups = [
        ("Final POS-supported records", [r for r in rows if r["unified_final_status"] in SUPPORTED]),
        ("Final POS mismatches", [r for r in rows if r["unified_final_status"] in MISMATCHED]),
        ("Curated POS ambiguities", [r for r in rows if r["unified_final_status"] in AMBIGUOUS]),
        ("Unresolved synthetic fallbacks", [r for r in rows if r["unified_final_status"] == "SYNTHETIC_FALLBACK_UNRESOLVED"]),
    ]
    cards = [("16", "Final POS-supported"), ("14", "Direct curated supports"), ("2", "Synthetic fallback supports"),
             ("6", "Final mismatches"), ("9", "Curated ambiguities"), ("2", "Unresolved fallbacks")]
    card_html = "".join(f"<div class=\"panel stat-card\"><strong>{n}</strong><span>{html.escape(label)}</span></div>" for n, label in cards)
    sections = "".join(
        f"<section class=\"section\"><h2>{html.escape(title)} <small>({len(items)})</small></h2>"
        + (_display_table(items) if items else "<p>No records.</p>") + "</section>"
        for title, items in groups
    )
    # Guard the cards against drifting away from the source audit counts.
    assert counts["CURATED_DIRECT_POS_SUPPORTED"] == 14
    assert counts["SYNTHETIC_FALLBACK_POS_SUPPORTED"] == 2
    assert counts["CURATED_DIRECT_POS_MISMATCH"] + counts["SYNTHETIC_FALLBACK_POS_MISMATCH"] == 6
    assert counts["CURATED_POS_AMBIGUOUS"] == 9
    assert counts["SYNTHETIC_FALLBACK_UNRESOLVED"] == 2
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Unified source-record-preserving Urdu POS evidence precedence for Phase 5.2 and Phase 5.3."><title>Phase 5.4 — Unified Urdu POS Evidence Pipeline</title><link rel="stylesheet" href="assets/styles.css"><link rel="stylesheet" href="assets/flow.css"></head>
<body><header class="site-header"><div class="header-inner"><a class="brand" href="index.html">Urdu Semantic Lexicon Research</a><nav class="topnav"><a href="index.html">Overview</a><a href="pipeline_architecture.html">Architecture</a><a href="phase_05_2.html">Phase 5.2 results</a></nav></div></header>
<main class="page"><section class="hero"><div class="eyebrow">Read-only evidence consolidation · 33 source records</div><h1>Phase 5.4 — Unified Urdu POS Evidence Pipeline</h1><p class="lede">A final evidence-precedence layer joining exact curated Urdu lemma-POS evidence with Phase 5.2 synthetic-context HMM evidence only when curated lookup is not found.</p>
<div class="notice"><strong>Provenance.</strong> {html.escape(PROVENANCE)}</div></section>
<section class="section"><h2>Two-level evidence architecture</h2><div class="table-wrap flow-scroll"><div class="flow-row"><div class="flow-node">English lemma + C7 POS + projected English USAS</div><div class="flow-node">NLLB-selected Urdu candidate</div><div class="flow-node">Level 1: curated UNLT lemma-POS lookup</div><div class="flow-node">Exact match? direct POS evidence</div><div class="flow-node">Not found only? Phase 5.2 Qwen + HMM fallback</div><div class="flow-node">Broad POS comparison</div><div class="flow-node">Unified final evidence status</div></div></div><div class="notice">Direct curated evidence is preferred. Qwen/HMM is used only when curated exact lookup is not found. Ambiguous curated entries are not automatically resolved. Broad POS compatibility does not prove translation or semantic equivalence.</div></section>
<section class="section"><h2>Summary</h2><div class="grid grid-3">{card_html}</div><p class="section-intro">Rows preserve document/token source identity, including repeated lemmas. Multiword expressions are excluded.</p></section>
{sections}
<section class="section"><h2>Scope and interpretation</h2><p>Phase 5.4 only reads and consolidates Phase 5.2 and Phase 5.3 audit evidence. It did not rerun NLLB, Qwen, HMM, or curated lookup. Synthetic fallback is not converted into curated evidence. USAS tags remain English-origin projected labels.</p></section>
<a class="back" href="index.html">← Back to pipeline overview</a></main><footer class="site-footer">Unified POS evidence is a precedence summary, not a claim of translation equivalence or Urdu semantic annotation.</footer></body></html>'''


def run(config_path: Path = CONFIG_PATH) -> list[dict[str, str]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    p53 = read_tsv(ROOT / config["phase53_audit_path"])
    p52 = read_tsv(ROOT / config["phase52_audit_path"])
    rows = consolidate(p53, p52)
    write_tsv(ROOT / config["audit_output_path"], rows)
    write_tsv(ROOT / config["review_queue_path"], [r for r in rows if r["unified_final_status"] not in SUPPORTED])
    page_path = ROOT / config["documentation_site_path"]
    page_path.parent.mkdir(parents=True, exist_ok=True)
    page_path.write_text(render_html(rows), encoding="utf-8")
    return rows


if __name__ == "__main__":
    result = run()
    print(json.dumps(dict(Counter(r["unified_final_status"] for r in result)), ensure_ascii=False, sort_keys=True))
