"""Resolve the sole v2.1 pending record without rerunning any other record.

This is a versioned correction to the final operational pipeline, not a new
research phase. All prior v2.1 rows are copied, and only 0000007:080 is sent
through the existing NLLB -> SimAlign -> hosted UDPipe path.
"""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src import final_contextual_single_urdu_lemma_pipeline as base
from src import final_contextual_single_urdu_lemma_pipeline_v2 as v2
from src import final_contextual_single_urdu_lemma_pipeline_v2_1 as v21

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/final_contextual_single_urdu_lemma_config_v2_2.json"
SUPPORTED = base.SUPPORTED

V22_COLUMNS = [
    "approved_decision", "v22_resolution_class", "canonicalization_basis",
    "pos_support_reporting_class",
]
AUDIT_COLUMNS = v21.AUDIT_COLUMNS + V22_COLUMNS
LEXICON_COLUMNS = [
    "source_id", "document_id", "token_id", "english_lemma", "english_c7_pos",
    "english_broad_pos", "english_usas_tags", "approved_intended_english_usage",
    "selected_external_english_sentence", "nllb_urdu_sentence",
    "urdu_contextual_surface", "udpipe_raw_lemma", "canonical_urdu_lemma",
    "canonicalization_basis", "udpipe_upos", "urdu_broad_pos",
    "projected_english_usas_tags", "evidence_type", "evidence_status",
    "pos_support_reporting_class", "alignment_origin", "compatibility_class",
    "support_class", "classification_correction",
]


def load_configs(path: Path = CONFIG) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    correction = json.loads(path.read_text(encoding="utf-8"))
    base_config = json.loads((ROOT / correction["base_config"]).read_text(encoding="utf-8"))
    v2_config = json.loads((ROOT / correction["v2_config"]).read_text(encoding="utf-8"))
    return base_config, v2_config, correction


def _attempt_snapshot(row: dict[str, Any], context: dict[str, Any], classification: str) -> dict[str, Any]:
    return {
        "context": context,
        "attempt_classification": classification,
        "raw_nllb_urdu_sentence": row.get("raw_nllb_urdu_sentence", ""),
        "udpipe_input_sentence": row.get("udpipe_input_sentence", ""),
        "raw_simalign_links": row.get("raw_simalign_links", ""),
        "aligned_urdu_token_indices": row.get("aligned_urdu_token_indices", ""),
        "contextual_aligned_urdu_surface": row.get("contextual_aligned_urdu_surface", ""),
        "recorded_alignment_link": row.get("recorded_alignment_link", ""),
        "selected_urdu_target_surface": row.get("selected_urdu_target_surface", ""),
        "alignment_surface_integrity": row.get("alignment_surface_integrity", ""),
        "udpipe_raw_response_json": row.get("udpipe_raw_response_json", ""),
        "udpipe_raw_conllu": row.get("udpipe_raw_conllu", ""),
        "udpipe_tokens_json": row.get("udpipe_tokens_json", ""),
        "observed_udpipe_lemma": row.get("observed_udpipe_lemma", ""),
        "observed_udpipe_upos": row.get("observed_udpipe_upos", ""),
        "pipeline_status": row.get("final_status", ""),
        "notes": row.get("notes", ""),
    }


def _contains_browsing_mwe(row: dict[str, Any]) -> bool:
    try:
        tokens = json.loads(row.get("udpipe_tokens_json") or "[]")
    except json.JSONDecodeError:
        tokens = []
    has_borrowing = any(str(token.get("form", "")).startswith(("براؤز", "براوز")) for token in tokens)
    has_karna = any(token.get("lemma") == "کرنا" for token in tokens)
    return bool(has_borrowing and has_karna)


def evaluate_browsing(
    source: dict[str, str], translator: Any, aligner: Any, udpipe: Any,
    base_config: dict[str, Any], v2_config: dict[str, Any], correction: dict[str, Any], timestamp: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    control = correction["browsing_control"]
    evaluated: list[tuple[dict[str, Any], str]] = []
    attempts: list[dict[str, Any]] = []
    for context in control["candidates"]:
        row = v2.evaluate_context(
            source, None, context, translator, aligner, udpipe,
            base_config, v2_config, timestamp,
            english_target_surface=context["english_target_surface"],
        )
        accepted = (
            row.get("alignment_surface_integrity") == "PASS"
            and row.get("observed_udpipe_upos") == "VERB"
            and row.get("observed_urdu_broad_pos") == "VERB"
            and row.get("observed_udpipe_lemma") == control["controlled_canonical_urdu_lemma"]
        )
        if accepted:
            classification = "ACCEPTED_SINGLE_VERB_LEMMA"
        elif row.get("final_status") == "CONTEXTUAL_URDU_MWE_REVIEW" or _contains_browsing_mwe(row):
            classification = "URDU_MWE_REVIEW"
        else:
            classification = "FAILED_CONTROLLED_ATTEMPT"
        evaluated.append((row, classification))
        attempts.append(_attempt_snapshot(row, context, classification))

    accepted_rows = [row for row, classification in evaluated if classification == "ACCEPTED_SINGLE_VERB_LEMMA"]
    mwe_rows = [row for row, classification in evaluated if classification == "URDU_MWE_REVIEW"]
    selected = accepted_rows[0] if accepted_rows else (mwe_rows[0] if mwe_rows else evaluated[0][0])
    selected.update({
        "partition": "CONTROLLED_SINGLE_LEMMA_CONTEXTUAL_PIPELINE",
        "review_decision": control["decision"],
        "approved_decision": control["decision"],
        "approved_intended_english_usage": control["approved_intended_english_usage"],
        "expected_urdu_broad_pos": control["expected_urdu_broad_pos"],
        "user_controlled_canonical_urdu_lemma": control["controlled_canonical_urdu_lemma"],
        "controlled_required_urdu_lemma": control["controlled_canonical_urdu_lemma"],
        "controlled_required_urdu_upos": "VERB",
        "classification_correction": "RESOLVED_V2_1_HUMAN_USAGE_DECISION_REQUIRED",
        "controlled_context_attempts_json": json.dumps(attempts, ensure_ascii=False),
    })
    if accepted_rows:
        selected.update({
            "v22_resolution_class": "CONTROLLED_BROWSING_SINGLE_LEMMA_SUPPORTED",
            "canonicalization_basis": "UDPipe returned the approved canonical lemma دیکھنا for the aligned single Urdu VERB.",
            "pos_support_reporting_class": "CONTROLLED_CANONICAL_LEMMA_POS_SUPPORTED",
            "compatibility_class": "APPROVED_BROWSING_SINGLE_VERB_LEMMA_AND_POS",
            "support_class": "CONTROLLED_BROWSING_CANONICAL_LEMMA_SUPPORT",
            "broad_pos_comparison": "COMPATIBLE",
            "projected_english_usas_tags": source["english_usas_tags"],
            "final_status": SUPPORTED,
            "notes": (
                f"{base.HOSTED_EVIDENCE}; UDPipe returned canonical lemma دیکھنا and UPOS VERB "
                f"for one aligned Urdu token; all {len(attempts)} controlled attempts are retained."
            ),
        })
    elif mwe_rows:
        selected.update({
            "v22_resolution_class": "CONTROLLED_BROWSING_URDU_MWE_REVIEW",
            "pos_support_reporting_class": "",
            "projected_english_usas_tags": "",
            "final_status": "CONTEXTUAL_URDU_MWE_REVIEW",
            "notes": "NLLB produced a browsing construction involving a borrowing plus کرنا; it was retained as an Urdu MWE and not collapsed.",
        })
    else:
        selected.update({
            "v22_resolution_class": "CONTROLLED_BROWSING_CONTEXT_REVIEW",
            "pos_support_reporting_class": "",
            "projected_english_usas_tags": "",
            "final_status": "CONTROLLED_BROWSING_CONTEXT_REVIEW",
            "notes": "No controlled context produced one aligned Urdu VERB with UDPipe lemma دیکھنا; no Urdu lemma was substituted.",
        })
    return selected, attempts


def _lexicon_row(row: dict[str, Any]) -> dict[str, Any]:
    controlled = row["source_id"] in {"0000003:020", "0000007:080"}
    if row["source_id"] == "0000003:020":
        basis = "UDPipe lemma is invalid for the observed future auxiliary surface; user-approved canonical auxiliary lemma retained."
        canonical = "ہونا"
    elif row["source_id"] == "0000007:080":
        basis = row["canonicalization_basis"]
        canonical = "دیکھنا"
    else:
        basis = "UDPIPE_RAW_LEMMA_RETAINED"
        canonical = row["observed_udpipe_lemma"]
    return {
        "source_id": row["source_id"], "document_id": row["document_id"], "token_id": row["token_id"],
        "english_lemma": row["english_lemma"], "english_c7_pos": row["english_c7_pos"],
        "english_broad_pos": row["english_broad_pos"], "english_usas_tags": row["english_usas_tags"],
        "approved_intended_english_usage": row["approved_intended_english_usage"],
        "selected_external_english_sentence": row["selected_external_english_sentence"],
        "nllb_urdu_sentence": row["raw_nllb_urdu_sentence"],
        "urdu_contextual_surface": row["selected_urdu_target_surface"],
        "udpipe_raw_lemma": row["observed_udpipe_lemma"], "canonical_urdu_lemma": canonical,
        "canonicalization_basis": basis, "udpipe_upos": row["observed_udpipe_upos"],
        "urdu_broad_pos": row["observed_urdu_broad_pos"],
        "projected_english_usas_tags": row["projected_english_usas_tags"],
        "evidence_type": row["udpipe_evidence_type"], "evidence_status": row["final_status"],
        "pos_support_reporting_class": "CONTROLLED_CANONICAL_LEMMA_POS_SUPPORTED" if controlled else "AUTOMATIC_CONTEXTUAL_POS_SUPPORTED",
        "alignment_origin": row["alignment_origin"], "compatibility_class": row["compatibility_class"],
        "support_class": row["support_class"], "classification_correction": row["classification_correction"],
    }


def _attempts_table(attempts: list[dict[str, Any]]) -> str:
    parts = []
    for number, attempt in enumerate(attempts, 1):
        context = attempt["context"]
        raw = json.dumps(attempt, ensure_ascii=False, indent=2)
        parts.append(
            "<tr>" +
            f"<td>{number}</td><td>{html.escape(context['provider'])}</td><td>{html.escape(context['id'])}</td>" +
            f"<td>{html.escape(context['sentence'])}</td><td dir=rtl>{html.escape(attempt['raw_nllb_urdu_sentence'])}</td>" +
            f"<td dir=rtl>{html.escape(attempt['selected_urdu_target_surface'])}</td>" +
            f"<td dir=rtl>{html.escape(attempt['observed_udpipe_lemma'])}</td><td>{html.escape(attempt['observed_udpipe_upos'])}</td>" +
            f"<td>{html.escape(attempt['attempt_classification'])}</td>" +
            f"<td><details><summary>Raw evidence</summary><pre>{html.escape(raw)}</pre></details></td></tr>"
        )
    return "".join(parts)


def write_html(path: Path, selected: dict[str, Any], attempts: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    note = "English USAS labels are projected from English evidence after contextual POS compatibility checking. They are not independently verified Urdu semantic annotations."
    content = f"""<!doctype html><html lang=en><head><meta charset=utf-8><title>Final browsing resolution v2.2</title>
<style>body{{font:14px/1.45 system-ui;margin:2rem;color:#17202a}}.notice{{background:#eef6fb;padding:1rem;border-left:4px solid #2878a5}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}th,td{{border:1px solid #ccd6dd;padding:.4rem;vertical-align:top}}th{{background:#eaf0f4}}pre{{white-space:pre-wrap;max-width:80rem}}</style></head><body>
<h1>Final Contextual Single-Urdu-Lemma Pipeline — Browsing Resolution v2.2</h1>
<p class=notice>{html.escape(note)}</p>
<p>This is a versioned correction to v2.1, not another phase. Only source <code>0000007:080</code> was processed. Earlier evidence remains preserved.</p>
<h2>Counts</h2><pre>{html.escape(json.dumps(manifest['support_reporting_counts'], ensure_ascii=False, indent=2))}</pre>
<h2>Selected result</h2><table><thead><tr><th>Source</th><th>English</th><th>Context</th><th>Urdu sentence</th><th>Surface</th><th>Raw UDPipe lemma</th><th>Canonical lemma</th><th>UPOS</th><th>Status</th></tr></thead><tbody>
<tr><td>{selected['source_id']}</td><td>browsing</td><td>{html.escape(selected['selected_external_english_sentence'])}</td><td dir=rtl>{html.escape(selected['raw_nllb_urdu_sentence'])}</td><td dir=rtl>{html.escape(selected['selected_urdu_target_surface'])}</td><td dir=rtl>{html.escape(selected['observed_udpipe_lemma'])}</td><td dir=rtl>{html.escape(selected['user_controlled_canonical_urdu_lemma'])}</td><td>{html.escape(selected['observed_udpipe_upos'])}</td><td>{html.escape(selected['final_status'])}</td></tr>
</tbody></table>
<h2>All controlled attempts</h2><table><thead><tr><th>#</th><th>Provider</th><th>ID</th><th>English context</th><th>NLLB Urdu sentence</th><th>Aligned surface</th><th>UDPipe lemma</th><th>UPOS</th><th>Outcome</th><th>Evidence</th></tr></thead><tbody>{_attempts_table(attempts)}</tbody></table>
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run(
    config_path: Path = CONFIG, *, translator: Any | None = None,
    aligner: Any | None = None, udpipe: Any | None = None,
    timestamp: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_config, v2_config, correction = load_configs(config_path)
    prior_audit_path = ROOT / correction["prior_v2_1_audit"]
    prior_rows = base.read_tsv(prior_audit_path)
    indexed = {row["source_id"]: row for row in prior_rows}
    source_id = correction["browsing_control"]["source_id"]
    source = dict(indexed[source_id])
    translator = translator or base.NllbTranslator(base_config["nllb"])
    aligner = aligner or base.SimAlignAdapter(base_config["simalign"])
    udpipe = udpipe or v2.UDPipeHostedParserClient(base_config["udpipe"])
    now = timestamp or base.utc_now()
    selected, attempts = evaluate_browsing(source, translator, aligner, udpipe, base_config, v2_config, correction, now)

    rows: list[dict[str, Any]] = []
    for prior in prior_rows:
        row = selected if prior["source_id"] == source_id else dict(prior)
        rows.append({column: row.get(column, "") for column in AUDIT_COLUMNS})
    if len(rows) != 33 or len({row["source_id"] for row in rows}) != 33:
        raise AssertionError("v2.2 must contain 33 unique source records")
    outputs = {key: ROOT / value for key, value in correction["outputs"].items()}
    review_rows = [row for row in rows if row["final_status"] != SUPPORTED]
    base.write_tsv(outputs["audit"], rows, AUDIT_COLUMNS)
    base.write_tsv(outputs["review_queue"], review_rows, AUDIT_COLUMNS)
    supported = [row for row in rows if row["final_status"] == SUPPORTED]
    lexicon = [_lexicon_row(row) for row in supported]
    base.write_tsv(outputs["strict_lexicon"], lexicon, LEXICON_COLUMNS)

    prior_mwes = base.read_tsv(ROOT / "outputs/final_contextual_urdu_mwe_resource_v2_1.tsv")
    if selected["final_status"] == "CONTEXTUAL_URDU_MWE_REVIEW":
        prior_mwes.append({
            "source_id": source_id, "document_id": selected["document_id"], "token_id": selected["token_id"],
            "english_lemma": "browsing", "english_c7_pos": selected["english_c7_pos"],
            "english_broad_pos": selected["english_broad_pos"], "english_usas_tags": selected["english_usas_tags"],
            "review_decision": "APPROVE_SINGLE_LEMMA", "approved_intended_english_usage": selected["approved_intended_english_usage"],
            "mwe_basis": "NLLB_NATURALLY_PRODUCED_BROWSING_CONSTRUCTION", "contextual_urdu_mwe": selected["contextual_aligned_urdu_surface"],
            "udpipe_token_level_analysis": selected["udpipe_tokens_json"], "status": selected["final_status"],
            "notes": selected["notes"], "expected_urdu_mwe": "",
        })
    base.write_tsv(outputs["mwe_resource"], prior_mwes, v21.MWE_COLUMNS)

    controlled_count = sum(row["source_id"] in {"0000003:020", "0000007:080"} for row in supported)
    counts = {
        "AUTOMATIC_CONTEXTUAL_POS_SUPPORTED": len(supported) - controlled_count,
        "CONTROLLED_CANONICAL_LEMMA_POS_SUPPORTED": controlled_count,
        "TOTAL_POS_SUPPORTED": len(supported),
        "URDU_MWE_RECORDS": len(prior_mwes),
        "REVIEW_ROWS": len(review_rows),
    }
    manifest = {
        "schema": correction["schema"], "run_timestamp_utc": now,
        "source_count": len(rows), "status_counts": dict(sorted(Counter(row["final_status"] for row in rows).items())),
        "support_reporting_counts": counts, "browsing_attempt_count": len(attempts),
        "browsing_selected_status": selected["final_status"],
        "browsing_selected_context_id": selected["external_context_id"],
        "prior_v2_1_audit": correction["prior_v2_1_audit"],
        "prior_v2_1_audit_sha256": base.sha256(prior_audit_path),
        "prior_v2_1_lexicon_sha256": base.sha256(ROOT / correction["prior_v2_1_lexicon"]),
        "rerun_source_ids": [source_id], "hmm_used_as_final_authority": False,
    }
    write_html(outputs["html_report"], selected, attempts, manifest)
    outputs["run_manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["run_manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows, manifest


def main() -> int:
    base_config, _, _ = load_configs()
    client = v2.UDPipeHostedParserClient(base_config["udpipe"])
    inventory = client.verify_model()
    if not inventory["model_available"]:
        raise RuntimeError(f"Hosted UDPipe model unavailable: {base_config['udpipe']['model_id']}")
    rows, manifest = run(udpipe=client)
    print(json.dumps({"source_count": len(rows), **manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
