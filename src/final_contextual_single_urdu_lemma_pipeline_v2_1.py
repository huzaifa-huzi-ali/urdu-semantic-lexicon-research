"""Targeted MWE-classification correction for the final operational pipeline.

This is a versioned correction, not a new research phase. It reuses every
unaffected v2 audit row byte-for-byte at the field level, runs controlled
contextual attempts only for the three records returned to processing, and
preserves the complete earlier v2 row as JSON beside each corrected record.
"""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src import final_contextual_single_urdu_lemma_pipeline as base
from src import final_contextual_single_urdu_lemma_pipeline_v2 as v2

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/final_contextual_single_urdu_lemma_config_v2_1.json"
SUPPORTED = base.SUPPORTED

CORRECTION_COLUMNS = [
    "classification_correction",
    "expected_urdu_broad_pos",
    "user_controlled_canonical_urdu_lemma",
    "expected_urdu_mwe",
    "prior_v2_row_json",
    "historical_phase61_evidence_json",
]
AUDIT_COLUMNS = v2.AUDIT_COLUMNS + CORRECTION_COLUMNS
LEXICON_COLUMNS = v2.LEXICON_COLUMNS + [
    "udpipe_observed_lemma",
    "final_canonical_urdu_lemma",
    "classification_correction",
]
MWE_COLUMNS = base.MWE_COLUMNS + ["expected_urdu_mwe"]


def load_configs(path: Path = CONFIG) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    correction = json.loads(path.read_text(encoding="utf-8"))
    base_config = json.loads((ROOT / correction["base_config"]).read_text(encoding="utf-8"))
    v2_config = json.loads((ROOT / correction["v2_config"]).read_text(encoding="utf-8"))
    return base_config, v2_config, correction


def _index(path: Path) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in base.read_tsv(path):
        source_id = row.get("source_id") or f"{row['document_id']}:{row['token_id']}"
        indexed[source_id] = row
    return indexed


def _complete(row: dict[str, Any]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in AUDIT_COLUMNS}


def _attempt_evidence(row: dict[str, Any], context: dict[str, Any]) -> str:
    evidence = {
        "context": context,
        "raw_nllb_urdu_sentence": row.get("raw_nllb_urdu_sentence", ""),
        "raw_simalign_links": row.get("raw_simalign_links", ""),
        "recorded_alignment_link": row.get("recorded_alignment_link", ""),
        "selected_urdu_target_surface": row.get("selected_urdu_target_surface", ""),
        "udpipe_input_sentence": row.get("udpipe_input_sentence", ""),
        "udpipe_raw_response_json": row.get("udpipe_raw_response_json", ""),
        "udpipe_raw_conllu": row.get("udpipe_raw_conllu", ""),
        "observed_udpipe_lemma": row.get("observed_udpipe_lemma", ""),
        "observed_udpipe_upos": row.get("observed_udpipe_upos", ""),
        "status_before_record_specific_rule": row.get("final_status", ""),
    }
    return json.dumps([evidence], ensure_ascii=False)


def evaluate_will(
    source: dict[str, str], translator: Any, aligner: Any, udpipe: Any,
    base_config: dict[str, Any], v2_config: dict[str, Any], correction: dict[str, Any], timestamp: str,
) -> dict[str, Any]:
    control = correction["will_control"]
    context = control["candidates"][0]
    row = v2.evaluate_context(
        source, None, context, translator, aligner, udpipe,
        base_config, v2_config, timestamp,
        english_target_surface=context["english_target_surface"],
    )
    row.update({
        "partition": "CONTROLLED_SINGLE_LEMMA_CONTEXTUAL_PIPELINE",
        "classification_correction": "REMOVED_PRECLASSIFIED_POSSIBLE_URDU_MWE",
        "expected_urdu_broad_pos": control["expected_urdu_broad_pos"],
        "user_controlled_canonical_urdu_lemma": control["canonical_urdu_lemma"],
        "controlled_required_urdu_lemma": control["canonical_urdu_lemma"],
        "controlled_required_urdu_upos": "AUX",
        "controlled_context_attempts_json": _attempt_evidence(row, context),
    })
    compatible = (
        row.get("alignment_surface_integrity") == "PASS"
        and row.get("observed_udpipe_upos") == "AUX"
        and row.get("observed_urdu_broad_pos") == "AUX"
    )
    if compatible:
        row.update({
            "broad_pos_comparison": "COMPATIBLE",
            "compatibility_class": "ENGLISH_VM_TO_CONTEXTUAL_URDU_AUX",
            "support_class": "USER_CONTROLLED_WILL_AUX_SUPPORT",
            "projected_english_usas_tags": source["english_usas_tags"],
            "final_status": SUPPORTED,
            "notes": (
                f"{base.HOSTED_EVIDENCE}; contextual surface and UDPipe-observed lemma are retained separately; "
                "canonical ہونا is the user-controlled lexical target; acceptance is based on UDPipe UPOS AUX."
            ),
        })
    elif row.get("final_status") == SUPPORTED:
        row.update({
            "projected_english_usas_tags": "",
            "final_status": "CONTEXTUAL_UDPIPE_POS_MISMATCH",
            "broad_pos_comparison": "MISMATCH",
            "notes": "Controlled will attempt did not produce an aligned UDPipe AUX token; no single-lemma support was emitted.",
        })
    return row


def evaluate_of(
    source: dict[str, str], translator: Any, aligner: Any, udpipe: Any,
    base_config: dict[str, Any], v2_config: dict[str, Any], correction: dict[str, Any], timestamp: str,
) -> dict[str, Any]:
    sid = source["source_id"]
    control = correction["of_controls"][sid]
    context = control["context"]
    row = v2.evaluate_context(
        source, None, context, translator, aligner, udpipe,
        base_config, v2_config, timestamp,
        english_target_surface=context["english_target_surface"],
    )
    row.update({
        "partition": "CONTROLLED_SINGLE_TOKEN_FUNCTION_WORD_PIPELINE",
        "approved_intended_english_usage": control["approved_intended_english_usage"],
        "classification_correction": "REMOVED_PRECLASSIFIED_POSSIBLE_URDU_MWE",
        "expected_urdu_broad_pos": control["expected_urdu_broad_pos"],
        "controlled_required_urdu_upos": "ADP",
        "controlled_context_attempts_json": _attempt_evidence(row, context),
    })
    compatible = (
        row.get("alignment_surface_integrity") == "PASS"
        and row.get("observed_udpipe_upos") == "ADP"
        and row.get("observed_urdu_broad_pos") == "ADP"
        and row.get("alignment_origin") in {"SIMALIGN_DIRECT", "FUNCTION_WORD_CONSTRAINED_ALIGNMENT"}
    )
    if compatible:
        row.update({
            "broad_pos_comparison": "COMPATIBLE",
            "compatibility_class": "ENGLISH_OF_GENITIVE_TO_SINGLE_URDU_ADP",
            "support_class": "GENITIVE_FUNCTION_WORD_SUPPORT",
            "projected_english_usas_tags": source["english_usas_tags"],
            "final_status": SUPPORTED,
            "notes": f"{base.HOSTED_EVIDENCE}; independent source record; one aligned Urdu ADP/postposition token accepted.",
        })
    elif row.get("final_status") == SUPPORTED:
        row.update({
            "projected_english_usas_tags": "",
            "final_status": "CONTEXTUAL_UDPIPE_POS_MISMATCH",
            "broad_pos_comparison": "MISMATCH",
            "notes": "Controlled possessive/genitive context did not yield one admissible Urdu ADP token.",
        })
    return row


def _details(row: dict[str, Any]) -> str:
    payload = {
        "classification correction": row.get("classification_correction", ""),
        "expected Urdu category": row.get("expected_urdu_broad_pos", ""),
        "controlled canonical lemma": row.get("user_controlled_canonical_urdu_lemma", ""),
        "expected Urdu MWE": row.get("expected_urdu_mwe", ""),
        "English context": row.get("selected_external_english_sentence", ""),
        "raw NLLB Urdu": row.get("raw_nllb_urdu_sentence", ""),
        "alignment": row.get("recorded_alignment_link", ""),
        "raw hosted UDPipe response": row.get("udpipe_raw_response_json", ""),
        "controlled attempt": row.get("controlled_context_attempts_json", ""),
        "historical Phase 6.1 evidence": row.get("historical_phase61_evidence_json", ""),
        "preserved prior v2 row": row.get("prior_v2_row_json", ""),
    }
    return "<details><summary>Evidence</summary><pre>" + html.escape(json.dumps(payload, ensure_ascii=False, indent=2)) + "</pre></details>"


def _html_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "<p>None.</p>"
    cells: list[str] = []
    for row in rows:
        cells.append("<tr>" + "".join([
            f"<td>{html.escape(row['source_id'])}</td>",
            f"<td>{html.escape(row['english_lemma'])}</td>",
            f"<td>{html.escape(row.get('partition', ''))}</td>",
            f"<td dir=rtl>{html.escape(row.get('selected_urdu_target_surface', ''))}</td>",
            f"<td dir=rtl>{html.escape(row.get('observed_udpipe_lemma', ''))}</td>",
            f"<td dir=rtl>{html.escape(row.get('user_controlled_canonical_urdu_lemma', ''))}</td>",
            f"<td>{html.escape(row.get('observed_udpipe_upos', ''))}</td>",
            f"<td>{html.escape(row.get('support_class', ''))}</td>",
            f"<td>{html.escape(row.get('final_status', ''))}</td>",
            f"<td>{_details(row)}</td>",
        ]) + "</tr>")
    return (
        "<table><thead><tr><th>Source</th><th>English</th><th>Classification</th><th>Contextual surface</th>"
        "<th>UDPipe lemma</th><th>Controlled canonical lemma</th><th>UPOS</th><th>Evidence class</th>"
        "<th>Status</th><th>Raw evidence</th></tr></thead><tbody>" + "".join(cells) + "</tbody></table>"
    )


def write_html(path: Path, rows: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    supported = [row for row in rows if row["final_status"] == SUPPORTED]
    pending = [row for row in rows if row["final_status"] == "HUMAN_USAGE_DECISION_REQUIRED"]
    mwes = [row for row in rows if row["final_status"] == "REVIEWER_MARKED_URDU_MWE"]
    other_review = [row for row in rows if row not in supported and row not in pending and row not in mwes]
    notice = "English USAS labels are projected from English evidence after contextual POS compatibility checking. They are not independently verified Urdu semantic annotations."
    content = f"""<!doctype html><html lang=en><head><meta charset=utf-8><title>Final pipeline MWE-classification correction</title>
<style>body{{font:14px/1.45 system-ui;margin:2rem;color:#17202a}}.notice{{background:#eef6fb;padding:1rem;border-left:4px solid #2878a5}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}th,td{{border:1px solid #ccd6dd;padding:.4rem;vertical-align:top}}th{{background:#eaf0f4}}pre{{white-space:pre-wrap;max-width:80rem}}details{{min-width:8rem}}</style></head><body>
<h1>Final Contextual Single-Urdu-Lemma Pipeline — MWE Classification Correction</h1>
<p class=notice>{html.escape(notice)}</p>
<p>This is a versioned correction to the final operational pipeline, not another research phase. All v2 raw evidence remains unchanged. Only <code>will</code> and the two independent <code>of</code> records were returned to controlled processing; <code>browsing</code> now awaits a human usage decision.</p>
<h2>Counts</h2><pre>{html.escape(json.dumps(manifest['evidence_type_counts'], ensure_ascii=False, indent=2))}</pre>
<h2>POS-supported single Urdu lemmas</h2>{_html_table(supported)}
<h2>Human usage decision required</h2>{_html_table(pending)}
<h2>Retained Urdu MWEs</h2>{_html_table(mwes)}
<h2>Other technical/POS review</h2>{_html_table(other_review)}
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run(
    config_path: Path = CONFIG, *, translator: Any | None = None,
    aligner: Any | None = None, udpipe: Any | None = None,
    timestamp: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_config, v2_config, correction = load_configs(config_path)
    sources = base.read_tsv(ROOT / base_config["source_audit"])
    prior_path = ROOT / correction["prior_v2_audit"]
    prior = _index(prior_path)
    phase61 = _index(ROOT / correction["phase61_audit"])
    translator = translator or base.NllbTranslator(base_config["nllb"])
    aligner = aligner or base.SimAlignAdapter(base_config["simalign"])
    udpipe = udpipe or v2.UDPipeHostedParserClient(base_config["udpipe"])
    now = timestamp or base.utc_now()
    returned_ids = {correction["will_control"]["source_id"], *correction["of_controls"].keys()}
    rows: list[dict[str, Any]] = []
    for item in sources:
        sid = f"{item['document_id']}:{item['token_id']}"
        source = dict(item, source_id=sid)
        if sid == correction["will_control"]["source_id"]:
            row = evaluate_will(source, translator, aligner, udpipe, base_config, v2_config, correction, now)
        elif sid in correction["of_controls"]:
            row = evaluate_of(source, translator, aligner, udpipe, base_config, v2_config, correction, now)
        else:
            row = dict(prior[sid])
        row["prior_v2_row_json"] = json.dumps(prior[sid], ensure_ascii=False)
        if sid in returned_ids:
            row["historical_phase61_evidence_json"] = json.dumps(phase61[sid], ensure_ascii=False)
        if sid == correction["browsing_review"]["source_id"]:
            row.update({
                "partition": "HUMAN_USAGE_DECISION_REQUIRED",
                "final_status": "HUMAN_USAGE_DECISION_REQUIRED",
                "classification_correction": "REMOVED_PRECLASSIFIED_POSSIBLE_URDU_MWE",
                "historical_phase61_evidence_json": json.dumps(phase61[sid], ensure_ascii=False),
                "controlled_context_attempts_json": json.dumps({
                    "state": "PENDING_HUMAN_USAGE_DECISION",
                    "rule": correction["browsing_review"]["rule"],
                    "historical_phase61_evidence": phase61[sid],
                }, ensure_ascii=False),
                "notes": correction["browsing_review"]["rule"],
            })
        if sid in correction["retained_mwes"]:
            spec = correction["retained_mwes"][sid]
            row.update({
                "partition": "REVIEWER_MARKED_URDU_MWE",
                "final_status": "REVIEWER_MARKED_URDU_MWE",
                "expected_urdu_mwe": spec["expected_urdu_mwe"],
                "classification_correction": "RETAINED_AS_APPROVED_URDU_MWE",
                "notes": spec["reason"],
            })
        rows.append(_complete(row))
    if len(rows) != 33 or len({row["source_id"] for row in rows}) != 33:
        raise AssertionError("Corrected final-run accounting must contain 33 unique source records")
    for sid in returned_ids:
        row = next(item for item in rows if item["source_id"] == sid)
        if not row["controlled_context_attempts_json"]:
            raise AssertionError(f"Returned record {sid} has a blank controlled evidence object")

    supported = [row for row in rows if row["final_status"] == SUPPORTED]
    review_rows = [row for row in rows if row["final_status"] != SUPPORTED]
    mwe_rows = [row for row in rows if row["final_status"] == "REVIEWER_MARKED_URDU_MWE"]
    outputs = {key: ROOT / value for key, value in correction["outputs"].items()}
    base.write_tsv(outputs["audit"], rows, AUDIT_COLUMNS)
    base.write_tsv(outputs["review_queue"], review_rows, AUDIT_COLUMNS)

    lexicon: list[dict[str, Any]] = []
    for row in supported:
        final_canonical = row["user_controlled_canonical_urdu_lemma"] or row["observed_udpipe_lemma"]
        lexicon.append({
            "source_id": row["source_id"], "document_id": row["document_id"], "token_id": row["token_id"],
            "english_lemma": row["english_lemma"], "english_c7_pos": row["english_c7_pos"],
            "english_broad_pos": row["english_broad_pos"], "english_usas_tags": row["english_usas_tags"],
            "approved_intended_english_usage": row["approved_intended_english_usage"],
            "selected_external_english_sentence": row["selected_external_english_sentence"],
            "nllb_urdu_sentence": row["raw_nllb_urdu_sentence"],
            "contextual_aligned_urdu_surface": row["selected_urdu_target_surface"],
            "udpipe_urdu_lemma": row["observed_udpipe_lemma"], "udpipe_upos": row["observed_udpipe_upos"],
            "urdu_broad_pos": row["observed_urdu_broad_pos"],
            "projected_english_usas_tags": row["projected_english_usas_tags"],
            "evidence_type": row["udpipe_evidence_type"], "evidence_status": row["final_status"],
            "alignment_origin": row["alignment_origin"], "compatibility_class": row["compatibility_class"],
            "support_class": row["support_class"], "udpipe_observed_lemma": row["observed_udpipe_lemma"],
            "final_canonical_urdu_lemma": final_canonical,
            "classification_correction": row["classification_correction"],
        })
    base.write_tsv(outputs["strict_lexicon"], lexicon, LEXICON_COLUMNS)
    mwe_export = []
    for row in mwe_rows:
        exported = {column: row.get(column, "") for column in MWE_COLUMNS}
        exported.update({
            "mwe_basis": row["partition"], "status": row["final_status"],
            "notes": row["notes"], "expected_urdu_mwe": row["expected_urdu_mwe"],
        })
        mwe_export.append(exported)
    base.write_tsv(outputs["mwe_resource"], mwe_export, MWE_COLUMNS)

    counts = {
        "strict_single_lemma_pos_supported": len(supported),
        "user_controlled_will_aux_support": sum(row["support_class"] == "USER_CONTROLLED_WILL_AUX_SUPPORT" for row in rows),
        "genitive_function_word_support": sum(row["support_class"] == "GENITIVE_FUNCTION_WORD_SUPPORT" for row in rows),
        "human_usage_decision_required": sum(row["final_status"] == "HUMAN_USAGE_DECISION_REQUIRED" for row in rows),
        "mwe": len(mwe_rows),
        "true_pos_mismatch": sum(row["final_status"] == "CONTEXTUAL_UDPIPE_POS_MISMATCH" for row in rows),
        "tagger_review": sum(row["final_status"] in {"UDPIPE_RUNTIME_ERROR", "UDPIPE_LEMMA_UNAVAILABLE"} for row in rows),
        "alignment_review": sum(row["final_status"] in {"SIMALIGN_UNAVAILABLE_OR_AMBIGUOUS", v2.ALIGNMENT_INTEGRITY_ERROR} for row in rows),
    }
    manifest = {
        "schema": correction["schema"], "run_timestamp_utc": now,
        "source_count": len(rows), "supported_count": len(supported),
        "status_counts": dict(sorted(Counter(row["final_status"] for row in rows).items())),
        "evidence_type_counts": counts,
        "prior_v2_audit_preserved_at": correction["prior_v2_audit"],
        "prior_v2_audit_sha256": base.sha256(prior_path),
        "controlled_records_rerun": sorted(returned_ids),
        "browsing_human_review_record": correction["browsing_review"]["source_id"],
        "retained_mwe_records": sorted(correction["retained_mwes"]),
        "hmm_used_as_final_authority": False,
    }
    write_html(outputs["html_report"], rows, manifest)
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
    print(json.dumps({
        "source_count": len(rows),
        "status_counts": manifest["status_counts"],
        "evidence_type_counts": manifest["evidence_type_counts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
