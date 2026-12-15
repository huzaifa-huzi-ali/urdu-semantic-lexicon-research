"""Versioned corrections for the final contextual single-Urdu-lemma pipeline.

This is not a new research phase. It preserves the prior final-run artifacts and
writes a second, corrected artifact set using the official hosted UDPipe 2
parser as the Urdu lemma/POS authority.
"""
from __future__ import annotations

import csv
import html
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import requests

from src import final_contextual_single_urdu_lemma_pipeline as base
from src.phase6_tatoeba_pos_context import tag_english_context
from src.phase61_english_context_simalign_pos import target_alignment

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/final_contextual_single_urdu_lemma_config_v2.json"

SUPPORTED = base.SUPPORTED
HOSTED_EVIDENCE = base.HOSTED_EVIDENCE
ALIGNMENT_INTEGRITY_ERROR = "ALIGNMENT_SURFACE_INTEGRITY_ERROR"

EXTRA_AUDIT_COLUMNS = [
    "raw_nllb_urdu_sentence", "udpipe_input_sentence", "udpipe_parser_requested",
    "alignment_english_tokens", "alignment_origin", "recorded_alignment_link",
    "selected_urdu_target_token_index", "selected_urdu_target_surface",
    "alignment_surface_integrity", "compatibility_class", "support_class",
    "controlled_required_urdu_lemma", "controlled_required_urdu_upos",
    "controlled_context_attempts_json", "historical_prior_row_json",
]
AUDIT_COLUMNS = base.AUDIT_COLUMNS + EXTRA_AUDIT_COLUMNS
LEXICON_COLUMNS = base.LEXICON_COLUMNS + [
    "alignment_origin", "compatibility_class", "support_class",
]


def load_configs(path: Path = CONFIG) -> tuple[dict[str, Any], dict[str, Any]]:
    correction = json.loads(path.read_text(encoding="utf-8"))
    base_config = json.loads((ROOT / correction["base_config"]).read_text(encoding="utf-8"))
    return base_config, correction


def prepare_udpipe_input(sentence: str, punctuation: list[str]) -> dict[str, Any]:
    """Separate only configured punctuation; preserve every Urdu word exactly."""
    punctuation_set = set(punctuation)
    pattern = "([" + re.escape("".join(punctuation)) + "])"
    prepared: list[str] = []
    original_to_prepared: dict[int, list[int]] = {}
    for original_index, chunk in enumerate(sentence.split()):
        indices: list[int] = []
        for piece in (part for part in re.split(pattern, chunk) if part):
            prepared.append(piece)
            if piece not in punctuation_set:
                indices.append(len(prepared) - 1)
        original_to_prepared[original_index] = indices
    return {
        "sentence": " ".join(prepared),
        "tokens": prepared,
        "original_to_prepared": original_to_prepared,
    }


class UDPipeHostedParserClient(base.UDPipeHostedClient):
    """Official hosted adapter with tokenizer, tagger, and parser enabled."""

    def tag(self, sentence: str) -> dict[str, Any]:
        timestamp = base.utc_now()
        response = self.session.post(
            self.endpoint,
            data={
                "data": sentence,
                "model": self.config["model_id"],
                "tokenizer": "",
                "tagger": "",
                "parser": "",
                "output": "conllu",
            },
            timeout=self.config.get("timeout_seconds", 300),
        )
        response.raise_for_status()
        payload = response.json()
        raw = payload.get("result", "")
        tokens = base.parse_conllu(raw)
        if not tokens:
            raise RuntimeError("Hosted UDPipe 2 returned no CoNLL-U lexical tokens")
        returned_model = str(payload.get("model", ""))
        if any(token["head"] == "_" or token["deprel"] == "_" for token in tokens):
            parser_result = "PARSER_FIELDS_INCOMPLETE"
        else:
            parser_result = "SUCCESS"
        return {
            "raw": raw,
            "tokens": tokens,
            "raw_response": payload,
            "request_timestamp_utc": timestamp,
            "endpoint_url": self.endpoint,
            "requested_model_id": self.config["model_id"],
            "returned_model_id": returned_model,
            "service_result": parser_result if returned_model == self.config["model_id"] else "RETURNED_MODEL_REVIEW",
        }


def _normal(value: str, punctuation: list[str]) -> str:
    return unicodedata.normalize("NFC", value).strip(" \t\r\n" + "".join(punctuation))


def english_target_for_context(
    sentence: str,
    source: dict[str, str],
    target_surface: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    target_surface = target_surface or source["english_lemma"]
    records = tag_english_context(sentence)
    key = unicodedata.normalize("NFC", target_surface).casefold()
    hits = [r for r in records if unicodedata.normalize("NFC", r["token"]).casefold() == key]
    if len(hits) != 1:
        raise ValueError(f"English target {target_surface!r} occurs {len(hits)} times")
    target = dict(hits[0])
    if source["english_lemma"].casefold() in {"not", "n't"} and target["tag"] == "RB":
        target["broad_pos"] = "PART"
    if target["broad_pos"] != source["english_broad_pos"]:
        raise ValueError(
            f"English target broad POS {target['broad_pos']!r} does not match {source['english_broad_pos']!r}"
        )
    alignment_tokens = [r["token"] for r in records]
    if source["english_lemma"] == "n't":
        alignment_tokens[int(target["token_index"])] = "not"
    return records, target, alignment_tokens


def _integrity_direct(
    aligned: dict[str, Any],
    raw_urdu_tokens: list[str],
    prepared: dict[str, Any],
    udp_tokens: list[dict[str, Any]],
    punctuation: list[str],
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    indices = aligned.get("indices", [])
    if len(indices) != 1:
        return None, "NOT_SINGLE_TOKEN", {}
    raw_index = int(indices[0])
    prepared_indices = prepared["original_to_prepared"].get(raw_index, [])
    evidence = {
        "origin": "SIMALIGN_DIRECT",
        "simalign_urdu_token_index": raw_index,
        "prepared_udpipe_token_indices": prepared_indices,
        "aligned_surface": aligned.get("span", ""),
    }
    if len(prepared_indices) != 1:
        return None, "RAW_TOKEN_DOES_NOT_MAP_TO_ONE_LEXICAL_UDPIPE_INPUT_TOKEN", evidence
    prepared_index = prepared_indices[0]
    if prepared_index >= len(udp_tokens):
        return None, "RECORDED_TOKEN_INDEX_OUTSIDE_UDPIPE_OUTPUT", evidence
    token = udp_tokens[prepared_index]
    linked_raw = raw_urdu_tokens[raw_index]
    expected = prepared["tokens"][prepared_index]
    values = [_normal(linked_raw, punctuation), _normal(aligned.get("span", ""), punctuation), _normal(expected, punctuation), _normal(token["form"], punctuation)]
    evidence.update({"selected_udpipe_token_index": prepared_index, "selected_udpipe_surface": token["form"], "compared_surfaces": values})
    if not values[0] or len(set(values)) != 1:
        return None, "RECORDED_ALIGNMENT_SURFACE_AND_TOKEN_INDEX_DISAGREE", evidence
    return token, "PASS", evidence


def _constrained_adposition(
    target: dict[str, Any],
    english_records: list[dict[str, Any]],
    links: dict[str, Any],
    method: str,
    prepared: dict[str, Any],
    udp_tokens: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    target_index = int(target["token_index"])
    complement = next(
        (r for r in english_records[target_index + 1:] if r["broad_pos"] in {"NOUN", "PROPN"}),
        None,
    )
    if complement is None:
        return None, "NO_ENGLISH_COMPLEMENT_NOUN", {}
    complement_links = sorted({
        int(pair[1]) for pair in links.get(method, [])
        if len(pair) == 2 and int(pair[0]) == int(complement["token_index"])
    })
    if len(complement_links) != 1:
        return None, "COMPLEMENT_ALIGNMENT_NOT_UNIQUE", {"complement_links": complement_links}
    prepared_indices = prepared["original_to_prepared"].get(complement_links[0], [])
    if len(prepared_indices) != 1 or prepared_indices[0] >= len(udp_tokens):
        return None, "COMPLEMENT_TOKEN_MAPPING_REVIEW", {"complement_links": complement_links}
    complement_token = udp_tokens[prepared_indices[0]]
    if complement_token["upos"] not in {"NOUN", "PROPN"}:
        return None, "ALIGNED_COMPLEMENT_IS_NOT_NOMINAL", {"complement_token": complement_token}
    attached = [
        token for token in udp_tokens
        if token["upos"] == "ADP" and token["deprel"] == "case" and token["head"] == complement_token["id"]
    ]
    if len(attached) != 1:
        return None, "EXACTLY_ONE_COMPLEMENT_ADP_NOT_FOUND", {
            "complement_token": complement_token,
            "attached_adpositions": attached,
        }
    token = attached[0]
    evidence = {
        "origin": "FUNCTION_WORD_CONSTRAINED_ALIGNMENT",
        "not_simalign_target_alignment": True,
        "english_complement_index": complement["token_index"],
        "simalign_complement_urdu_index": complement_links[0],
        "complement_udpipe_token": complement_token,
        "selected_udpipe_token_index": token["index"],
        "selected_udpipe_surface": token["form"],
        "dependency": {"deprel": token["deprel"], "head": token["head"]},
    }
    if udp_tokens[int(token["index"])]["form"] != token["form"]:
        return None, "RECORDED_ALIGNMENT_SURFACE_AND_TOKEN_INDEX_DISAGREE", evidence
    return token, "PASS", evidence


def evaluate_context(
    source: dict[str, str],
    review: dict[str, str] | None,
    context: dict[str, str],
    translator: Any,
    aligner: Any,
    udpipe: Any,
    config: dict[str, Any],
    correction: dict[str, Any],
    timestamp: str,
    *,
    english_target_surface: str | None = None,
    controlled_release: bool = False,
) -> dict[str, Any]:
    row = base.base_row(source, review, "ELIGIBLE_SINGLE_LEMMA")
    for column in EXTRA_AUDIT_COLUMNS:
        row[column] = ""
    row.update({
        "external_context_provider": context.get("provider", ""),
        "external_context_id": context.get("id", ""),
        "external_context_url": context.get("url", ""),
        "external_context_license": context.get("license", ""),
        "external_context_owner": context.get("owner", ""),
        "external_context_retrieved_at_utc": timestamp,
        "selected_external_english_sentence": context["sentence"],
        "approved_usage_match_reason": context.get("usage_match_reason", ""),
    })
    if controlled_release:
        row["approved_intended_english_usage"] = correction["release_control"]["approved_intended_english_usage"]
        row["controlled_required_urdu_lemma"] = correction["release_control"]["required_urdu_lemma"]
        row["controlled_required_urdu_upos"] = correction["release_control"]["required_urdu_upos"]
    try:
        english_records, target, alignment_english_tokens = english_target_for_context(
            context["sentence"], source, english_target_surface
        )
        row.update({
            "english_context_tokens": json.dumps([r["token"] for r in english_records], ensure_ascii=False),
            "alignment_english_tokens": json.dumps(alignment_english_tokens, ensure_ascii=False),
            "english_context_pos_raw": json.dumps(english_records, ensure_ascii=False),
            "english_target_token_index": target["token_index"],
            "english_target_pos": target["tag"],
            "english_target_broad_pos": target["broad_pos"],
        })
    except Exception as exc:
        row.update(final_status="EXTERNAL_ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW", notes=f"Context validation failed: {type(exc).__name__}: {exc}")
        return row
    try:
        translated = translator.translate(context["sentence"])
        urdu_sentence = translated["text"]
        row.update({
            "nllb_model": config["nllb"]["model_name"],
            "nllb_model_revision": translated.get("model_version", ""),
            "nllb_decoding_settings": translated.get("settings", ""),
            "nllb_urdu_sentence": urdu_sentence,
            "raw_nllb_urdu_sentence": urdu_sentence,
        })
    except Exception as exc:
        row.update(final_status="NLLB_RUNTIME_ERROR", notes=f"NLLB failed: {type(exc).__name__}: {exc}")
        return row
    raw_urdu_tokens = urdu_sentence.split()
    links: dict[str, Any] = {}
    aligned = {"indices": [], "span": "", "reason": ""}
    alignment_error = ""
    try:
        links = aligner.align(alignment_english_tokens, raw_urdu_tokens)
        method = config["simalign"]["selected_method"]
        aligned = target_alignment(links, method, int(target["token_index"]), raw_urdu_tokens)
        row.update({
            "simalign_provider": config["simalign"]["provider"],
            "simalign_model": config["simalign"]["model_id"],
            "simalign_method": method,
            "raw_simalign_links": json.dumps(links, ensure_ascii=False, sort_keys=True),
            "aligned_urdu_token_indices": json.dumps(aligned["indices"]),
            "contextual_aligned_urdu_surface": aligned["span"],
        })
        if not aligned["span"]:
            alignment_error = aligned["reason"]
    except Exception as exc:
        alignment_error = f"SimAlign failed: {type(exc).__name__}: {exc}"
    prepared = prepare_udpipe_input(urdu_sentence, correction["special_rules"]["punctuation_to_separate"])
    row.update(udpipe_input_sentence=prepared["sentence"], udpipe_parser_requested="true")
    try:
        result = udpipe.tag(prepared["sentence"])
        udp_tokens = result["tokens"]
        row.update({
            "udpipe_provider": config["udpipe"]["provider"],
            "udpipe_endpoint_url": result["endpoint_url"],
            "udpipe_request_timestamp_utc": result["request_timestamp_utc"],
            "udpipe_requested_model_id": result["requested_model_id"],
            "udpipe_returned_model_id": result["returned_model_id"],
            "udpipe_service_result": result["service_result"],
            "udpipe_evidence_type": config["udpipe"]["evidence_type"],
            "udpipe_raw_response_json": json.dumps(result["raw_response"], ensure_ascii=False),
            "udpipe_raw_conllu": result["raw"],
            "udpipe_tokens_json": json.dumps(udp_tokens, ensure_ascii=False),
        })
        if result["service_result"] != "SUCCESS":
            row.update(final_status="UDPIPE_RUNTIME_ERROR", notes=result["service_result"])
            return row
    except Exception as exc:
        row.update(final_status="UDPIPE_RUNTIME_ERROR", notes=f"Hosted UDPipe parser failed: {type(exc).__name__}: {exc}")
        return row
    punctuation = correction["special_rules"]["punctuation_to_separate"]
    token: dict[str, Any] | None = None
    integrity = ""
    evidence: dict[str, Any] = {}
    if aligned["span"]:
        if len(aligned["indices"]) != 1:
            row.update(
                final_status="CONTEXTUAL_URDU_MWE_REVIEW",
                alignment_origin="SIMALIGN_MULTIWORD",
                recorded_alignment_link=json.dumps({"indices": aligned["indices"], "span": aligned["span"]}, ensure_ascii=False),
                notes="SimAlign returned a multiword Urdu span; it was not collapsed or assigned one phrase-level POS.",
            )
            return row
        token, integrity, evidence = _integrity_direct(aligned, raw_urdu_tokens, prepared, udp_tokens, punctuation)
        row["alignment_origin"] = "SIMALIGN_DIRECT"
    if token is None and not aligned["span"] and source["english_broad_pos"] == "ADP":
        token, integrity, evidence = _constrained_adposition(
            target, english_records, links, config["simalign"]["selected_method"], prepared, udp_tokens
        )
        if token is not None:
            row["alignment_origin"] = "FUNCTION_WORD_CONSTRAINED_ALIGNMENT"
            alignment_error = ""
    if token is None:
        if integrity and integrity not in {"NOT_SINGLE_TOKEN"}:
            row.update(
                final_status=ALIGNMENT_INTEGRITY_ERROR,
                alignment_surface_integrity=integrity,
                recorded_alignment_link=json.dumps(evidence, ensure_ascii=False),
                notes="Recorded alignment surface did not match its actual indexed Urdu token; POS comparison was prohibited.",
            )
        else:
            row.update(
                final_status="SIMALIGN_UNAVAILABLE_OR_AMBIGUOUS",
                recorded_alignment_link=json.dumps(evidence, ensure_ascii=False),
                notes=alignment_error or integrity or "No admissible alignment was available.",
            )
        return row
    row.update({
        "recorded_alignment_link": json.dumps(evidence, ensure_ascii=False),
        "selected_urdu_target_token_index": token["index"],
        "selected_urdu_target_surface": token["form"],
        "alignment_surface_integrity": "PASS",
        "aligned_udpipe_token_indices": json.dumps([token["index"]]),
        "observed_udpipe_surface": token["form"],
        "observed_udpipe_lemma": token["lemma"],
        "observed_udpipe_upos": token["upos"],
        "observed_urdu_broad_pos": base.UD_BROAD.get(token["upos"], ""),
    })
    if not token["lemma"] or token["lemma"] == "_" or not row["observed_urdu_broad_pos"]:
        row.update(final_status="UDPIPE_LEMMA_UNAVAILABLE", notes="Hosted UDPipe lemma or mapped UPOS is unavailable.")
        return row
    sid = f"{source['document_id']}:{source['token_id']}"
    compatible = False
    if controlled_release:
        row["compatibility_class"] = "APPROVED_RELEASE_TARGET_LEMMA_AND_VERB"
        compatible = token["lemma"] == correction["release_control"]["required_urdu_lemma"] and token["upos"] == "VERB"
        if compatible:
            row["support_class"] = "APPROVED_TARGET_CONTROLLED_SUPPORT"
    elif sid == correction["special_rules"]["temporal_name_source_id"]:
        row["compatibility_class"] = "ENGLISH_NPD1_TEMPORAL_NAME_TO_URDU_PROPN_OR_NOUN"
        compatible = source["english_c7_pos"] == "NPD1" and token["upos"] in {"PROPN", "NOUN"}
        if compatible:
            row["support_class"] = "TEMPORAL_NAME_COMPATIBILITY_SUPPORT"
    elif sid == correction["special_rules"]["negative_contraction_source_id"]:
        row["compatibility_class"] = "ENGLISH_NEGATIVE_CONTRACTION_TO_URDU_NEGATIVE_PARTICLE"
        compatible = token["form"] == "نہیں" and token["upos"] == "PART" and token["xpos"] == "NEG"
        if compatible:
            row["support_class"] = "NEGATIVE_CONTRACTION_SUPPORT"
    else:
        row["compatibility_class"] = "BROAD_POS_EQUALITY"
        compatible = row["observed_urdu_broad_pos"] == source["english_broad_pos"]
        if compatible:
            row["support_class"] = (
                "FUNCTION_WORD_CONSTRAINED_ALIGNMENT_SUPPORT"
                if row["alignment_origin"] == "FUNCTION_WORD_CONSTRAINED_ALIGNMENT"
                else "STRICT_SINGLE_LEMMA_POS_SUPPORTED"
            )
    row["broad_pos_comparison"] = "COMPATIBLE" if compatible else "MISMATCH"
    if compatible:
        row.update(
            projected_english_usas_tags=source.get("english_usas_tags", ""),
            final_status=SUPPORTED,
            notes=f"{HOSTED_EVIDENCE}; {row['support_class']}",
        )
    else:
        row.update(
            final_status="CONTEXTUAL_UDPIPE_POS_MISMATCH",
            notes="Contextual hosted UDPipe evidence did not satisfy the applicable compatibility rule; no translation-error claim is made.",
        )
    return row


def evaluate_release(
    source: dict[str, str], review: dict[str, str] | None, translator: Any, aligner: Any,
    udpipe: Any, config: dict[str, Any], correction: dict[str, Any], timestamp: str,
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    control = correction["release_control"]
    for context in control["candidates"]:
        row = evaluate_context(
            source, review, context, translator, aligner, udpipe, config, correction, timestamp,
            english_target_surface=context["english_target_surface"], controlled_release=True,
        )
        rows.append(row)
        attempts.append({
            "context": context,
            "raw_nllb_urdu_sentence": row.get("raw_nllb_urdu_sentence", ""),
            "raw_simalign_links": row.get("raw_simalign_links", ""),
            "aligned_surface": row.get("contextual_aligned_urdu_surface", ""),
            "selected_surface": row.get("selected_urdu_target_surface", ""),
            "udpipe_input_sentence": row.get("udpipe_input_sentence", ""),
            "udpipe_raw_response_json": row.get("udpipe_raw_response_json", ""),
            "udpipe_raw_conllu": row.get("udpipe_raw_conllu", ""),
            "observed_lemma": row.get("observed_udpipe_lemma", ""),
            "observed_upos": row.get("observed_udpipe_upos", ""),
            "alignment_surface_integrity": row.get("alignment_surface_integrity", ""),
            "status": row.get("final_status", ""),
        })
    supported = [r for r in rows if r.get("support_class") == "APPROVED_TARGET_CONTROLLED_SUPPORT"]
    preferred = next((r for r in supported if r["external_context_id"] == control["preferred_candidate_id"]), None)
    selected = preferred or (supported[0] if supported else rows[0])
    selected["controlled_context_attempts_json"] = json.dumps(attempts, ensure_ascii=False)
    if not supported:
        selected.update(
            final_status="APPROVED_TARGET_CONTROLLED_REVIEW",
            projected_english_usas_tags="",
            notes="No retrieved approved-usage context produced an aligned single Urdu VERB with canonical lemma چھوڑنا.",
        )
    else:
        selected["notes"] += f"; selected after evaluating {len(attempts)} external contexts; retired prior آزاد کرنا context."
    return selected


def _historical_index(path: Path) -> dict[str, dict[str, str]]:
    return {row["source_id"]: row for row in base.read_tsv(path)}


def _html_table(rows: list[dict[str, Any]]) -> str:
    body: list[str] = []
    for row in rows:
        details = {
            "raw NLLB Urdu": row.get("raw_nllb_urdu_sentence", ""),
            "UDPipe input": row.get("udpipe_input_sentence", ""),
            "alignment": row.get("recorded_alignment_link", ""),
            "raw hosted UDPipe response": row.get("udpipe_raw_response_json", ""),
            "controlled attempts": row.get("controlled_context_attempts_json", ""),
            "historical prior evidence": row.get("historical_prior_row_json", ""),
        }
        body.append(
            "<tr>" + "".join([
                f"<td>{html.escape(str(row.get('source_id', '')))}</td>",
                f"<td>{html.escape(str(row.get('english_lemma', '')))}</td>",
                f"<td dir=rtl>{html.escape(str(row.get('selected_urdu_target_surface', '')))}</td>",
                f"<td dir=rtl>{html.escape(str(row.get('observed_udpipe_lemma', '')))}</td>",
                f"<td>{html.escape(str(row.get('observed_udpipe_upos', '')))}</td>",
                f"<td>{html.escape(str(row.get('alignment_origin', '')))}</td>",
                f"<td>{html.escape(str(row.get('support_class', '')))}</td>",
                f"<td>{html.escape(str(row.get('final_status', '')))}</td>",
                "<td><details><summary>Raw evidence</summary><pre>" + html.escape(json.dumps(details, ensure_ascii=False, indent=2)) + "</pre></details></td>",
            ]) + "</tr>"
        )
    return "<table><thead><tr><th>Source</th><th>English</th><th>Surface</th><th>Lemma</th><th>UPOS</th><th>Alignment</th><th>Support class</th><th>Status</th><th>Evidence</th></tr></thead><tbody>" + "".join(body) + "</tbody></table>"


def write_html(path: Path, rows: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    supported = [r for r in rows if r["final_status"] == SUPPORTED]
    review = [r for r in rows if r["final_status"] not in {SUPPORTED, "PRECLASSIFIED_POSSIBLE_URDU_MWE", "REVIEWER_MARKED_URDU_MWE"}]
    mwe = [r for r in rows if "MWE" in r["final_status"]]
    notice = "English USAS labels are projected from English evidence after contextual POS compatibility checking. They are not independently verified Urdu semantic annotations."
    content = f"""<!doctype html><html lang=en><head><meta charset=utf-8><title>Corrected final single-Urdu-lemma run v2</title>
<style>body{{font:14px/1.45 system-ui;margin:2rem;color:#17202a}}.notice{{background:#eef6fb;padding:1rem;border-left:4px solid #2878a5}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}th,td{{border:1px solid #ccd6dd;padding:.4rem;vertical-align:top}}th{{background:#eaf0f4}}pre{{white-space:pre-wrap;max-width:80rem}}details{{min-width:8rem}}</style></head><body>
<h1>Corrected Final Contextual Single-Urdu-Lemma Run — v2</h1><p class=notice>{html.escape(notice)}</p>
<p>This version preserves the earlier final run as historical evidence. Urdu lemma/POS evidence comes from the official ÚFAL/LINDAT-hosted UDPipe 2 parser, not offline-local inference and not the historical HMM.</p>
<p>Counts: {html.escape(json.dumps(manifest['evidence_type_counts'], sort_keys=True))}</p>
<h2>POS-supported single Urdu lemmas</h2>{_html_table(supported)}
<h2>POS, tagger, or alignment review</h2>{_html_table(review)}
<h2>Urdu MWE records</h2>{_html_table(mwe)}
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run(
    config_path: Path = CONFIG,
    *, translator: Any | None = None, aligner: Any | None = None,
    udpipe: Any | None = None, timestamp: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config, correction = load_configs(config_path)
    sources = base.read_tsv(ROOT / config["source_audit"])
    reviews = base.validate_review_tsv(base.read_tsv(Path(config["review_tsv"])))
    partitions = base.partition_sources(sources, reviews, config)
    prior_path = ROOT / correction["prior_final_audit"]
    historical = _historical_index(prior_path)
    contexts = {key: dict(value) for key, value in config["contexts"].items()}
    contexts.update({key: dict(value) for key, value in correction["context_overrides"].items()})
    translator = translator or base.NllbTranslator(config["nllb"])
    aligner = aligner or base.SimAlignAdapter(config["simalign"])
    udpipe = udpipe or UDPipeHostedParserClient(config["udpipe"])
    now = timestamp or base.utc_now()
    rows: list[dict[str, Any]] = []
    historical_ids = {
        correction["release_control"]["source_id"],
        correction["special_rules"]["temporal_name_source_id"],
        correction["special_rules"]["negative_contraction_source_id"],
        *correction["special_rules"]["function_word_source_ids"],
    }
    for source in sources:
        sid = f"{source['document_id']}:{source['token_id']}"
        source = dict(source, source_id=sid)
        review = reviews.get(sid)
        partition = partitions[sid]
        if partition == "ELIGIBLE_SINGLE_LEMMA":
            if sid == correction["release_control"]["source_id"]:
                row = evaluate_release(source, review, translator, aligner, udpipe, config, correction, now)
            else:
                row = evaluate_context(source, review, contexts[sid], translator, aligner, udpipe, config, correction, now)
            if sid in historical_ids:
                row["historical_prior_row_json"] = json.dumps(historical[sid], ensure_ascii=False)
            rows.append(row)
            continue
        row = base.base_row(source, review, partition)
        for column in EXTRA_AUDIT_COLUMNS:
            row[column] = ""
        row["final_status"] = partition
        row["notes"] = {
            "REVIEWER_MARKED_URDU_MWE": "Reviewer explicitly marked this usage as an Urdu MWE; no single lemma was forced.",
            "PRECLASSIFIED_POSSIBLE_URDU_MWE": "Prior intent audit classified this record as a possible Urdu MWE; no single lemma was forced.",
            "EXCLUDED_BY_REVIEWER": "Excluded by reviewer decision.",
            "NEEDS_FURTHER_REVIEW": "Reviewer decision requires further review.",
        }[partition]
        rows.append(row)
    if len(rows) != 33 or len({r["source_id"] for r in rows}) != 33:
        raise AssertionError("Corrected final-run accounting failed")
    supported = [r for r in rows if r["final_status"] == SUPPORTED]
    review_rows = [r for r in rows if r["final_status"] != SUPPORTED]
    mwe_rows = [r for r in rows if "MWE" in r["final_status"]]
    outputs = {key: ROOT / value for key, value in correction["outputs"].items()}
    base.write_tsv(outputs["audit"], rows, AUDIT_COLUMNS)
    base.write_tsv(outputs["review_queue"], review_rows, AUDIT_COLUMNS)
    lexicon = [{
        "source_id": r["source_id"], "document_id": r["document_id"], "token_id": r["token_id"],
        "english_lemma": r["english_lemma"], "english_c7_pos": r["english_c7_pos"],
        "english_broad_pos": r["english_broad_pos"], "english_usas_tags": r["english_usas_tags"],
        "approved_intended_english_usage": r["approved_intended_english_usage"],
        "selected_external_english_sentence": r["selected_external_english_sentence"],
        "nllb_urdu_sentence": r["raw_nllb_urdu_sentence"],
        "contextual_aligned_urdu_surface": r["selected_urdu_target_surface"],
        "udpipe_urdu_lemma": r["observed_udpipe_lemma"], "udpipe_upos": r["observed_udpipe_upos"],
        "urdu_broad_pos": r["observed_urdu_broad_pos"],
        "projected_english_usas_tags": r["projected_english_usas_tags"],
        "evidence_type": r["udpipe_evidence_type"], "evidence_status": r["final_status"],
        "alignment_origin": r["alignment_origin"], "compatibility_class": r["compatibility_class"],
        "support_class": r["support_class"],
    } for r in supported]
    base.write_tsv(outputs["strict_lexicon"], lexicon, LEXICON_COLUMNS)
    mwe_export = [{column: row.get(column, "") for column in base.MWE_COLUMNS} for row in mwe_rows]
    for target, row in zip(mwe_export, mwe_rows):
        target.update({
            "mwe_basis": row["partition"], "contextual_urdu_mwe": row["contextual_aligned_urdu_surface"],
            "udpipe_token_level_analysis": row["udpipe_tokens_json"], "status": row["final_status"], "notes": row["notes"],
        })
    base.write_tsv(outputs["mwe_resource"], mwe_export, base.MWE_COLUMNS)
    evidence_counts = {
        "strict_single_lemma_pos_supported": sum(r["support_class"] == "STRICT_SINGLE_LEMMA_POS_SUPPORTED" for r in rows),
        "approved_target_controlled_support": sum(r["support_class"] == "APPROVED_TARGET_CONTROLLED_SUPPORT" for r in rows),
        "temporal_name_compatibility_support": sum(r["support_class"] == "TEMPORAL_NAME_COMPATIBILITY_SUPPORT" for r in rows),
        "negative_contraction_support": sum(r["support_class"] == "NEGATIVE_CONTRACTION_SUPPORT" for r in rows),
        "function_word_constrained_alignment_support": sum(r["support_class"] == "FUNCTION_WORD_CONSTRAINED_ALIGNMENT_SUPPORT" for r in rows),
        "mwe": len(mwe_rows),
        "true_pos_mismatch": sum(r["final_status"] == "CONTEXTUAL_UDPIPE_POS_MISMATCH" for r in rows),
        "tagger_review": sum(r["final_status"] in {"UDPIPE_RUNTIME_ERROR", "UDPIPE_LEMMA_UNAVAILABLE"} for r in rows),
        "alignment_review": sum(r["final_status"] in {"SIMALIGN_UNAVAILABLE_OR_AMBIGUOUS", "UDPIPE_TARGET_NOT_ALIGNED", ALIGNMENT_INTEGRITY_ERROR} for r in rows),
    }
    manifest = {
        "schema": correction["schema"], "run_timestamp_utc": now,
        "source_count": len(rows), "supported_count": len(supported),
        "status_counts": dict(sorted(Counter(r["final_status"] for r in rows).items())),
        "evidence_type_counts": evidence_counts,
        "prior_final_audit_preserved_at": correction["prior_final_audit"],
        "prior_final_audit_sha256": base.sha256(prior_path),
        "udpipe_endpoint": config["udpipe"]["process_endpoint"],
        "udpipe_model_id": config["udpipe"]["model_id"],
        "udpipe_parser_requested": True,
        "evidence_type": HOSTED_EVIDENCE,
        "hmm_used_as_final_authority": False,
    }
    write_html(outputs["html_report"], rows, manifest)
    outputs["run_manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["run_manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows, manifest


def main() -> int:
    config, _ = load_configs()
    client = UDPipeHostedParserClient(config["udpipe"])
    inventory = client.verify_model()
    if not inventory["model_available"]:
        raise RuntimeError(f"Hosted model unavailable: {config['udpipe']['model_id']}")
    rows, manifest = run(udpipe=client)
    print(json.dumps({"source_count": len(rows), "status_counts": manifest["status_counts"], "evidence_type_counts": manifest["evidence_type_counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
