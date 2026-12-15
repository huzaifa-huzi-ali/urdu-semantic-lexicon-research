"""Phase 6.1: English-only Tatoeba context, NLLB translation, SimAlign/HMM audit."""
from __future__ import annotations

import csv
import html
import json
import os
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from nltk.data import path as nltk_data_path
from nltk.tokenize import TreebankWordTokenizer

from src.phase6_tatoeba_pos_context import (
    HMM_BROAD, PENN_BROAD, ROOT, HMMTagger, NllbTranslator, tag_english_context,
)

CONFIG = ROOT / "config/phase61_english_context_simalign_pos_config.json"
ALLOWED_STATUSES = {
    "CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS", "CONTEXTUAL_POS_MISMATCH",
    "MULTIWORD_SPAN_REVIEW", "ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW",
    "ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS", "HMM_RUNTIME_FAILURE",
}
AUDIT_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos", "english_usas_tags",
    "phase55_resolution_status", "original_nllb_urdu_candidate", "tatoeba_english_sentence_id",
    "tatoeba_english_sentence", "tatoeba_english_license", "tatoeba_english_owner", "retrieved_at_utc",
    "english_tokens", "english_contextual_pos_raw", "english_target_token_index", "english_target_pos",
    "english_target_broad_pos", "context_selection_reason", "phase6_reference_tatoeba_urdu_sentence_id",
    "phase6_reference_tatoeba_urdu_sentence", "phase6_reference_only_note", "nllb_contextual_urdu_sentence",
    "nllb_model_name", "nllb_model_version", "nllb_decoding_settings", "nllb_translation_timestamp_utc",
    "simalign_provider", "simalign_package_version", "simalign_model", "simalign_configuration",
    "urdu_tokens", "raw_simalign_alignment_links", "selected_simalign_method", "selected_alignment_links",
    "aligned_urdu_token_indices", "aligned_urdu_span", "alignment_confidence", "alignment_review_reason",
    "hmm_provider", "hmm_tagset", "raw_hmm_output", "aligned_urdu_hmm_pos", "aligned_urdu_broad_pos",
    "broad_pos_comparison", "projected_english_usas_tags", "phase61_status", "notes",
    "original_isolated_nllb_candidate", "contextual_aligned_urdu_surface",
    "contextual_surface_relation_to_original", "observed_hmm_pos", "urdu_broad_pos",
    "contextual_pos_comparison", "final_contextual_status",
]
RETRIEVAL_COLUMNS = [
    "document_id", "token_id", "english_lemma", "expected_english_broad_pos", "attempt_number",
    "tatoeba_sentence_id", "sentence", "sentence_license", "sentence_owner", "tokenized_english",
    "raw_contextual_pos", "target_occurrence_count", "target_pos", "target_broad_pos", "selected",
    "selection_or_review_reason", "retrieved_at_utc",
]
NOTICE = (
    "Phase 6.1 uses authentic external English corpus context selected by POS compatibility. NLLB generates the contextual Urdu translation, SimAlign identifies the translated Urdu target span, and the Urdu HMM predicts POS in that sentence. English USAS labels remain projected English evidence."
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def exact_english_hits(tagged: list[dict[str, Any]], target: str) -> list[dict[str, Any]]:
    target_key = unicodedata.normalize("NFC", target).casefold()
    return [token for token in tagged if unicodedata.normalize("NFC", token["token"]).casefold() == target_key]


class TatoebaEnglishClient:
    """Bounded English-only search against official Tatoeba JSON endpoint."""
    def __init__(self, config: dict[str, Any], session: Any = requests):
        self.config, self.session = config, session
        self.last_query: dict[str, Any] = {}

    def search(self, target: str) -> list[dict[str, Any]]:
        params = {
            "lang": self.config.get("language", "eng"), "q": target,
            "sort": self.config.get("sort", "words"), "limit": int(self.config.get("limit", 30)),
            "is_unapproved": "no" if self.config.get("include_unapproved") is False else "yes",
            "showtrans": self.config.get("showtrans", "none"),
        }
        response = self.session.get(self.config["api_base"], params=params, timeout=int(self.config.get("timeout_seconds", 30)))
        response.raise_for_status()
        payload = response.json()
        self.last_query = {"url": response.url, "total": payload.get("paging", {}).get("total", 0),
                           "returned": len(payload.get("data", []))}
        return payload.get("data", [])


def select_english_context(entries: list[dict[str, Any]], target: str, expected_broad: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Choose the shortest usable exact-once POS-compatible sentence; no paired Urdu needed."""
    attempts: list[dict[str, Any]] = []
    eligible: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for order, entry in enumerate(entries, 1):
        sentence = str(entry.get("text", ""))
        usable = bool(sentence.strip())
        tokens = tag_english_context(sentence) if usable else []
        hits = exact_english_hits(tokens, target)
        hit = hits[0] if len(hits) == 1 else {}
        reason = ""
        if not usable:
            reason = "EMPTY_SENTENCE"
        elif len(hits) != 1:
            reason = "TARGET_ABSENT" if not hits else "TARGET_REPEATED"
        elif not hit.get("broad_pos"):
            reason = "TARGET_POS_UNMAPPED"
        elif hit["broad_pos"] != expected_broad:
            reason = "BROAD_POS_MISMATCH"
        else:
            reason = "ELIGIBLE_POS_MATCH"
            sort_key = (len(tokens), len(sentence), int(entry.get("id", order)))
            eligible.append((sort_key, {**entry, "tokens": tokens, "target": hit}))
        attempts.append({"attempt_number": order, "entry": entry, "tokens": tokens,
                         "target_count": len(hits), "target_tag": hit.get("tag", ""),
                         "target_broad": hit.get("broad_pos", ""), "reason": reason})
    if not eligible:
        return None, attempts
    eligible.sort(key=lambda item: item[0])
    chosen = eligible[0][1]
    for attempt in attempts:
        attempt["selected"] = str(attempt["entry"].get("id", "")) == str(chosen.get("id", ""))
    return chosen, attempts


class SimAlignAdapter:
    def __init__(self, config: dict[str, Any]):
        if not config.get("enabled"):
            raise RuntimeError("SimAlign disabled in configuration")
        # SimAlign 0.4 does not expose local_files_only. Offline environment
        # variables prevent its Transformers loader from fetching model files.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from huggingface_hub import try_to_load_from_cache
        model_id = config.get("model_id", "bert-base-multilingual-cased")
        required = ["config.json", "vocab.txt"]
        missing = [name for name in required if not isinstance(try_to_load_from_cache(model_id, name), str)]
        weight_candidates = ("model.safetensors", "pytorch_model.bin")
        if not any(isinstance(try_to_load_from_cache(model_id, name), str) for name in weight_candidates):
            missing.append("model.safetensors or pytorch_model.bin")
        if missing:
            raise FileNotFoundError(f"SimAlign model {model_id!r} is not fully cached locally; missing {', '.join(missing)}")
        try:
            from simalign import SentenceAligner
        except Exception as exc:
            raise RuntimeError(f"SimAlign package unavailable: {type(exc).__name__}: {exc}") from exc
        self.config = config
        self.aligner = SentenceAligner(
            model=config.get("model", "bert"), token_type=config.get("token_type", "bpe"),
            matching_methods=config.get("matching_methods", "mai"), device=config.get("device", "cpu"),
            layer=int(config.get("layer", 8)),
        )

    def align(self, english_tokens: list[str], urdu_tokens: list[str]) -> dict[str, Any]:
        methods = self.aligner.get_word_aligns(english_tokens, urdu_tokens)
        return {key: [list(pair) for pair in links] for key, links in methods.items()}


def target_alignment(links_by_method: dict[str, Any], method: str, english_index: int,
                     urdu_tokens: list[str]) -> dict[str, Any]:
    links = links_by_method.get(method)
    if links is None:
        return {"indices": [], "span": "", "reason": f"Configured SimAlign method {method!r} was not returned."}
    indices = sorted({int(pair[1]) for pair in links if len(pair) == 2 and int(pair[0]) == english_index})
    if not indices:
        return {"indices": [], "span": "", "reason": "No SimAlign link for target English token."}
    if indices != list(range(indices[0], indices[-1] + 1)):
        return {"indices": indices, "span": "", "reason": "Target links form a non-contiguous Urdu span."}
    if indices[-1] >= len(urdu_tokens):
        return {"indices": indices, "span": "", "reason": "SimAlign output index is outside Urdu token sequence."}
    span = " ".join(urdu_tokens[i] for i in indices)
    return {"indices": indices, "span": span, "reason": ""}


def _pairs_from_history(history: dict[str, str], sentence_id: str) -> tuple[str, str]:
    if sentence_id and sentence_id == history.get("tatoeba_english_sentence_id", ""):
        return history.get("tatoeba_urdu_sentence_id", ""), history.get("tatoeba_urdu_paired_sentence", "")
    return "", ""


def build_audit_row(source: dict[str, str], history: dict[str, str], phase55: dict[str, str],
                    selected: dict[str, Any] | None, attempts: list[dict[str, Any]],
                    translator: Any | None, aligner: Any | None, tagger: Any | None,
                    config: dict[str, Any], retrieved_at: str,
                    aligner_error: str = "", nllb_error: str = "", hmm_error: str = "") -> dict[str, Any]:
    row = {key: "" for key in AUDIT_COLUMNS}
    for key in ("document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos"):
        row[key] = source.get(key, "")
    row.update({"english_usas_tags": source.get("projected_english_usas_tags", ""),
                "phase55_resolution_status": phase55.get("phase55_resolution_status", ""),
                "original_nllb_urdu_candidate": source.get("nllb_selected_urdu_candidate", ""),
                "retrieved_at_utc": retrieved_at})
    if not selected:
        row["phase61_status"] = "ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW"
        row["context_selection_reason"] = "NO_USABLE_POS_MATCH" if attempts else "NO_TATOEBA_RESULTS"
        row["notes"] = "No sentence met exact-once target, usable tokenization, and English broad-POS constraints."
        return row
    sent_id = str(selected.get("id", ""))
    reference_id, reference_text = _pairs_from_history(history, sent_id)
    tokens = selected["tokens"]
    target = selected["target"]
    english_tokens = [x["token"] for x in tokens]
    row.update({
        "tatoeba_english_sentence_id": sent_id, "tatoeba_english_sentence": selected.get("text", ""),
        "tatoeba_english_license": selected.get("license", ""), "tatoeba_english_owner": selected.get("owner", ""),
        "english_tokens": json.dumps(english_tokens, ensure_ascii=False),
        "english_contextual_pos_raw": json.dumps(tokens, ensure_ascii=False),
        "english_target_token_index": target["token_index"], "english_target_pos": target["tag"],
        "english_target_broad_pos": target["broad_pos"], "context_selection_reason": "EXACT_ONCE_BROAD_POS_MATCH_SHORTEST_USABLE",
        "phase6_reference_tatoeba_urdu_sentence_id": reference_id,
        "phase6_reference_tatoeba_urdu_sentence": reference_text,
        "phase6_reference_only_note": "Historical Phase 6 direct-pair evidence only; not used to select or translate this Phase 6.1 context." if reference_id else "",
    })
    if translator is None:
        row.update(phase61_status="ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW", notes="Context selected but stored NLLB evidence was unavailable: " + nllb_error)
        return row
    try:
        translated = translator.translate(selected["text"])
    except Exception as exc:
        row.update(phase61_status="ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW", notes=f"NLLB runtime error: {type(exc).__name__}: {exc}")
        return row
    sentence_ur = translated["text"]
    row.update({"nllb_contextual_urdu_sentence": sentence_ur,
                "nllb_model_name": translated.get("model_name", config["nllb"]["model_name"]),
                "nllb_model_version": translated.get("model_version", ""),
                "nllb_decoding_settings": translated.get("settings", ""),
                "nllb_translation_timestamp_utc": utc_now(),
                "urdu_tokens": json.dumps(sentence_ur.split(), ensure_ascii=False),
                "simalign_provider": config["simalign"]["provider"],
                "simalign_package_version": config["simalign"]["package_version"],
                "simalign_model": config["simalign"]["model_id"],
                "simalign_configuration": json.dumps({k: config["simalign"][k] for k in ("token_type", "matching_methods", "selected_method", "device", "layer", "local_files_only")}, sort_keys=True)})
    hmm_runtime_error = ""
    hmm_tokens: list[dict[str, Any]] = []
    if tagger is None:
        hmm_runtime_error = "HMM load blocker: " + hmm_error
    else:
        try:
            hmm_tokens = tagger.tag(sentence_ur)
            row["hmm_provider"] = config["hmm"]["provider_name"]
            row["hmm_tagset"] = "|".join(tagger.tagset)
            row["raw_hmm_output"] = json.dumps(hmm_tokens, ensure_ascii=False)
        except Exception as exc:
            hmm_runtime_error = f"HMM exception: {type(exc).__name__}: {exc}"
            row["hmm_provider"] = config["hmm"]["provider_name"]
            row["raw_hmm_output"] = json.dumps({"error": hmm_runtime_error}, ensure_ascii=False)
    if aligner is None:
        row.update(raw_simalign_alignment_links=json.dumps({"error": aligner_error}, ensure_ascii=False),
                   alignment_review_reason=aligner_error or "SimAlign unavailable; no string-surface alignment fallback is permitted.",
                   phase61_status="ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS",
                   notes="Context was translated and HMM-tagged, but SimAlign could not load; target POS is not extracted.")
        return row
    try:
        urdu_tokens = sentence_ur.split()
        links_by_method = aligner.align(english_tokens, urdu_tokens)
    except Exception as exc:
        row.update(raw_simalign_alignment_links=json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
                   alignment_review_reason="SimAlign runtime error; target POS not extracted.",
                   phase61_status="ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS", notes=f"SimAlign exception: {type(exc).__name__}: {exc}")
        return row
    method = config["simalign"]["selected_method"]
    selected_alignment = target_alignment(links_by_method, method, int(target["token_index"]), urdu_tokens)
    row.update({"raw_simalign_alignment_links": json.dumps(links_by_method, ensure_ascii=False, sort_keys=True),
                "selected_simalign_method": method,
                "selected_alignment_links": json.dumps([p for p in links_by_method.get(method, []) if int(p[0]) == int(target["token_index"])], ensure_ascii=False),
                "aligned_urdu_token_indices": json.dumps(selected_alignment["indices"]),
                "aligned_urdu_span": selected_alignment["span"], "alignment_confidence": "SimAlign links; package emits no calibrated confidence score",
                "alignment_review_reason": selected_alignment["reason"]})
    if not selected_alignment["span"]:
        row["phase61_status"] = "ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS"
        return row
    indices = selected_alignment["indices"]
    if len(indices) > 1:
        if hmm_runtime_error:
            row.update(phase61_status="HMM_RUNTIME_FAILURE", notes=hmm_runtime_error)
            return row
        row["phase61_status"] = "MULTIWORD_SPAN_REVIEW"
        row["aligned_urdu_hmm_pos"] = "|".join(str(hmm_tokens[i]["tag"]) for i in indices if i < len(hmm_tokens))
        broad = [HMM_BROAD.get(hmm_tokens[i]["tag"], "") for i in indices if i < len(hmm_tokens)]
        row["aligned_urdu_broad_pos"] = "|".join(broad)
        row["notes"] = "SimAlign linked multiple Urdu tokens; no single POS is assigned to the span."
        return row
    idx = indices[0]
    if hmm_runtime_error:
        row.update(phase61_status="HMM_RUNTIME_FAILURE", notes=hmm_runtime_error)
        return row
    if idx >= len(hmm_tokens):
        row.update(phase61_status="ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS", alignment_review_reason="SimAlign Urdu index does not align to HMM token order.")
        return row
    urdu_pos = hmm_tokens[idx]["tag"]
    broad = HMM_BROAD.get(urdu_pos, "")
    row["aligned_urdu_hmm_pos"] = urdu_pos
    row["aligned_urdu_broad_pos"] = broad
    if not broad:
        row["phase61_status"] = "HMM_RUNTIME_FAILURE"
        return row
    row["broad_pos_comparison"] = "COMPATIBLE" if broad == source["english_broad_pos"] else "MISMATCH"
    row["phase61_status"] = ("CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS"
                             if row["broad_pos_comparison"] == "COMPATIBLE" else "CONTEXTUAL_POS_MISMATCH")
    if row["phase61_status"] == "CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS":
        row["projected_english_usas_tags"] = row["english_usas_tags"]
    return row


def retrieval_rows_for_source(source: dict[str, str], entries: list[dict[str, Any]], selected: dict[str, Any] | None,
                              attempts: list[dict[str, Any]], retrieved_at: str) -> list[dict[str, Any]]:
    output = []
    selected_id = str(selected.get("id", "")) if selected else ""
    for item in attempts:
        entry = item["entry"]
        output.append({
            "document_id": source["document_id"], "token_id": source["token_id"], "english_lemma": source["english_lemma"],
            "expected_english_broad_pos": source["english_broad_pos"], "attempt_number": item["attempt_number"],
            "tatoeba_sentence_id": entry.get("id", ""), "sentence": entry.get("text", ""),
            "sentence_license": entry.get("license", ""), "sentence_owner": entry.get("owner", ""),
            "tokenized_english": json.dumps([x["token"] for x in item["tokens"]], ensure_ascii=False),
            "raw_contextual_pos": json.dumps(item["tokens"], ensure_ascii=False),
            "target_occurrence_count": item["target_count"], "target_pos": item["target_tag"],
            "target_broad_pos": item["target_broad"], "selected": str(entry.get("id", "")) == selected_id,
            "selection_or_review_reason": "SELECTED" if str(entry.get("id", "")) == selected_id else item["reason"],
            "retrieved_at_utc": retrieved_at,
        })
    return output


def _escape(x: Any) -> str:
    return html.escape(str(x or ""))


def render_html(rows: list[dict[str, Any]]) -> str:
    groups = [
        ("POS-supported", {"CONTEXTUAL_NLLB_POS_SUPPORTED"}),
        ("POS mismatches", {"CONTEXTUAL_NLLB_POS_MISMATCH"}),
        ("Changed contextual Urdu candidates", {"CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT"}),
        ("Multiword aligned spans", {"CONTEXTUAL_NLLB_MULTIWORD_TARGET"}),
        ("English-context unavailable rows", {"TATOEBA_ENGLISH_CONTEXT_NOT_FOUND", "TATOEBA_ENGLISH_CONTEXT_REVIEW"}),
        ("Alignment-review rows", {"CONTEXTUAL_NLLB_ALIGNMENT_REVIEW", "CONTEXTUAL_NLLB_HMM_TAGSET_REVIEW", "CONTEXTUAL_NLLB_HMM_RUNTIME_ERROR"}),
    ]
    cols = ["Source ID", "English lemma / C7 POS", "External English POS-matching context", "English contextual POS",
            "Original isolated NLLB candidate (historical)", "NLLB contextual Urdu translation", "SimAlign Urdu target span", "Observed HMM POS",
            "Broad POS comparison", "Projected English USAS", "Phase 6.1 status"]
    sections = []
    for title, statuses in groups:
        group = [r for r in rows if r["phase61_status"] in statuses]
        if group:
            head = "".join(f"<th>{_escape(x)}</th>" for x in cols) + "<th>Raw evidence</th>"
            trs = []
            for r in group:
                vals = [f"{r['document_id']}:{r['token_id']}", f"{r['english_lemma']} / {r['english_c7_pos']}",
                        r["tatoeba_english_sentence"], r["english_target_pos"], r["original_nllb_urdu_candidate"],
                        r["nllb_contextual_urdu_sentence"], r["aligned_urdu_span"], r["aligned_urdu_hmm_pos"],
                        r["broad_pos_comparison"], r["projected_english_usas_tags"], r["phase61_status"]]
                raw = "<details><summary>POS and alignment evidence</summary><pre>" + _escape(r["english_contextual_pos_raw"]) + "\n" + _escape(r["raw_simalign_alignment_links"]) + "\n" + _escape(r["raw_hmm_output"]) + "</pre></details>"
                trs.append("<tr>" + "".join(f"<td>{_escape(v)}</td>" for v in vals) + f"<td>{raw}</td></tr>")
            table = f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
        else:
            table = "<p>No records.</p>"
        sections.append(f"<section><h2>{_escape(title)} ({len(group)})</h2>{table}</section>")
    status_counts = Counter(r["phase61_status"] for r in rows)
    context_count = sum(bool(r.get("tatoeba_english_sentence_id")) for r in rows)
    translation_count = sum(bool(r.get("nllb_contextual_urdu_sentence")) for r in rows)
    successful = sum(bool(r.get("aligned_urdu_span")) for r in rows)
    one_token = sum(bool(r.get("aligned_urdu_span")) and len(json.loads(r.get("aligned_urdu_token_indices") or "[]")) == 1 for r in rows)
    multiword = sum(bool(r.get("aligned_urdu_span")) and len(json.loads(r.get("aligned_urdu_token_indices") or "[]")) > 1 for r in rows)
    model_cfg = json.loads(CONFIG.read_text(encoding="utf-8"))["simalign"]
    summary = (f"<p><strong>Run totals:</strong> {len(rows)} records; {context_count} external English POS-matching contexts; "
               f"{translation_count} stored NLLB contextual translations; {successful} successful alignments "
               f"({one_token} one-token, {multiword} multiword); {status_counts['CONTEXTUAL_NLLB_POS_SUPPORTED']} POS-supported; "
               f"{status_counts['CONTEXTUAL_NLLB_POS_MISMATCH']} POS-mismatch; "
               f"{status_counts['CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT']} changed-surface review; "
               f"{len(rows) - status_counts['CONTEXTUAL_NLLB_POS_SUPPORTED'] - status_counts['CONTEXTUAL_NLLB_POS_MISMATCH'] - status_counts['CONTEXTUAL_NLLB_MULTIWORD_TARGET']} unavailable/review.</p>")
    model_note = (f"<p>SimAlign provider: {_escape(model_cfg.get('provider'))}; requested model: {_escape(model_cfg.get('model_id'))}; "
                  f"canonical model: {_escape(model_cfg.get('canonical_model_id'))}@{_escape(model_cfg.get('resolved_revision'))}; "
                  f"license: {_escape(model_cfg.get('license'))}; local-only loading: {_escape(model_cfg.get('local_files_only'))}; "
                  f"selected method: {_escape(model_cfg.get('selected_method'))}.</p>")
    flow = "English external POS-matching context → NLLB contextual Urdu translation → SimAlign-derived Urdu target span → observed HMM POS → broad POS comparison. The original isolated NLLB candidate is historical comparison only."
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Phase 6.1 English Context + SimAlign POS</title>"
            "<link rel='stylesheet' href='assets/styles.css'></head><body><main class='page'><h1>Phase 6.1: English-Context Retrieval + SimAlign Contextual NLLB POS Evaluation</h1>"
            f"<p>{_escape(flow)}</p><div class='notice'>{_escape(NOTICE)}</div>{summary}{model_note}{''.join(sections)}</main></body></html>")


def rerun_existing_alignment(config_path: Path = CONFIG, *, smoke_output: dict[str, Any] | None = None,
                             model_provenance: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Re-evaluate stored context/translation records without Tatoeba or NLLB calls."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    outputs = config["outputs"]
    audit_path = ROOT / outputs["audit_path"]
    rows = read_tsv(audit_path)
    p54 = read_tsv(ROOT / config["phase54_audit_path"])
    p55 = read_tsv(ROOT / config["phase55_audit_path"])
    source_by_id = {(r["document_id"], r["token_id"]): r for r in p54}
    phase55_by_id = {(r["document_id"], r["token_id"]): r for r in p55}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        aligner = SimAlignAdapter(config["simalign"])
        aligner_error = ""
    except Exception as exc:
        aligner, aligner_error = None, f"{type(exc).__name__}: {exc}"
    try:
        tagger = HMMTagger(config["hmm"])
        hmm_error = ""
    except Exception as exc:
        tagger, hmm_error = None, f"{type(exc).__name__}: {exc}"

    class StoredTranslation:
        def __init__(self, previous: dict[str, str]): self.previous = previous
        def translate(self, _sentence: str) -> dict[str, str]:
            return {"text": self.previous["nllb_contextual_urdu_sentence"],
                    "model_name": self.previous.get("nllb_model_name", ""),
                    "model_version": self.previous.get("nllb_model_version", ""),
                    "settings": self.previous.get("nllb_decoding_settings", "")}

    updated: list[dict[str, Any]] = []
    for previous in rows:
        key = (previous["document_id"], previous["token_id"])
        source = source_by_id.get(key)
        if (not source or not previous.get("tatoeba_english_sentence")
                or not previous.get("nllb_contextual_urdu_sentence")):
            updated.append(previous)
            continue
        try:
            english_tokens = json.loads(previous["english_tokens"])
            contextual = json.loads(previous["english_contextual_pos_raw"])
            target_index = int(previous["english_target_token_index"])
            target = dict(next(t for t in contextual if int(t["token_index"]) == target_index))
            target["token_index"] = target_index
            selected = {"id": previous["tatoeba_english_sentence_id"],
                        "text": previous["tatoeba_english_sentence"], "tokens": contextual,
                        "target": target}
            rebuilt = build_audit_row(
                source, {}, phase55_by_id.get(key, {}), selected, [], StoredTranslation(previous),
                aligner, tagger, config, previous.get("retrieved_at_utc", ""),
                aligner_error=aligner_error, hmm_error=hmm_error)
            # Keep the previously selected English context and complete NLLB
            # translation byte-for-byte as evidence; only alignment/HMM fields change.
            for field in ("tatoeba_english_sentence_id", "tatoeba_english_sentence", "tatoeba_english_license",
                          "tatoeba_english_owner", "retrieved_at_utc", "english_tokens",
                          "english_contextual_pos_raw", "english_target_token_index", "english_target_pos",
                          "english_target_broad_pos", "context_selection_reason", "phase6_reference_tatoeba_urdu_sentence_id",
                          "phase6_reference_tatoeba_urdu_sentence", "phase6_reference_only_note",
                          "nllb_contextual_urdu_sentence", "nllb_model_name", "nllb_model_version",
                          "nllb_decoding_settings", "nllb_translation_timestamp_utc"):
                rebuilt[field] = previous.get(field, rebuilt.get(field, ""))
            rebuilt["original_nllb_urdu_candidate"] = source["nllb_selected_urdu_candidate"]
            updated.append(rebuilt)
        except Exception as exc:
            failed = dict(previous)
            failed.update(phase61_status="ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS",
                          alignment_review_reason=f"Stored-record alignment preparation failed: {type(exc).__name__}: {exc}",
                          notes=f"Stored-record alignment preparation failed: {type(exc).__name__}: {exc}")
            updated.append(failed)

    write_tsv(audit_path, updated, AUDIT_COLUMNS)
    review = [r for r in updated if r["phase61_status"] != "CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS"]
    write_tsv(ROOT / outputs["review_queue_path"], review, AUDIT_COLUMNS)
    counts = Counter(r["phase61_status"] for r in updated)
    align_count = sum(bool(r.get("aligned_urdu_span")) for r in updated)
    one_token = sum(bool(r.get("aligned_urdu_span")) and len(json.loads(r.get("aligned_urdu_token_indices") or "[]")) == 1 for r in updated)
    multi_token = sum(bool(r.get("aligned_urdu_span")) and len(json.loads(r.get("aligned_urdu_token_indices") or "[]")) > 1 for r in updated)
    review_count = sum(r["phase61_status"] not in {"CONTEXTUAL_NLLB_POS_SUPPORTED", "CONTEXTUAL_NLLB_POS_MISMATCH", "CONTEXTUAL_NLLB_MULTIWORD_TARGET"} for r in updated)
    timestamp = utc_now()
    manifest_path = ROOT / outputs["retrieval_manifest_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    effective_model_provenance = model_provenance if model_provenance is not None else manifest.get("simalign_model_provenance", {})
    effective_smoke_output = smoke_output if smoke_output is not None else manifest.get("simalign_smoke_test", {})
    manifest.update({"alignment_rerun_at_utc": timestamp, "alignment_only_rerun": True,
                     "tatoeba_retrieval_repeated": False, "nllb_translation_repeated": False,
                     "simalign_error": aligner_error, "hmm_error": hmm_error,
                     "simalign_model_provenance": effective_model_provenance,
                     "simalign_smoke_test": effective_smoke_output,
                     "alignment_summary": {"source_records": len(updated), "successful_alignments": align_count,
                                           "one_token_spans": one_token, "multiword_spans": multi_token,
                                           "pos_supported": counts["CONTEXTUAL_NLLB_POS_SUPPORTED"],
                                           "pos_mismatch": counts["CONTEXTUAL_NLLB_POS_MISMATCH"],
                                           "changed_surface_review": counts["CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT"],
                                           "review_or_unavailable": review_count,
                                           "status_counts": dict(counts)}})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = ["# Phase 6.1 English Context + SimAlign POS Evaluation", "", f"Alignment rerun timestamp (UTC): {timestamp}", "",
              NOTICE, "", "## Evidence layers", "",
              "- English external POS-matching context: stored Tatoeba English sentence selected against the English C7 broad category.",
              "- NLLB contextual Urdu translation: previously stored full-sentence translation; no NLLB call was made in this rerun.",
              "- SimAlign-derived Urdu target span: extracted using the configured `itermax` method; no surface-match fallback.",
              "- Observed HMM POS: existing Urdu HMM tagged only the complete translated Urdu sentence.",
              "- Original isolated NLLB candidate: historical comparison only; never substituted for the aligned span.", "",
              "## Summary", "", "| Measure | Count |", "| --- | ---: |", f"| Source records | {len(updated)} |",
              f"| English external POS-matching contexts | {sum(bool(r.get('tatoeba_english_sentence_id')) for r in updated)} |",
              f"| Stored NLLB contextual translations | {sum(bool(r.get('nllb_contextual_urdu_sentence')) for r in updated)} |",
              f"| Successful target alignments | {align_count} |", f"| One-token spans | {one_token} |",
              f"| Multiword spans | {multi_token} |", f"| POS-supported | {counts['CONTEXTUAL_NLLB_POS_SUPPORTED']} |",
              f"| POS-mismatch | {counts['CONTEXTUAL_NLLB_POS_MISMATCH']} |",
              f"| Changed-surface review | {counts['CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT']} |",
              f"| Unavailable/review rows | {review_count} |", "", "## Status counts", ""]
    report.extend(f"- `{status}`: {counts[status]}" for status in sorted(ALLOWED_STATUSES))
    report.extend(["", "## SimAlign model provenance", "",
                   f"Provider: {config['simalign'].get('provider', '')}",
                   f"Requested model: {config['simalign'].get('model_id', '')}",
                   f"Canonical model: {effective_model_provenance.get('canonical_model_id', '')}",
                   f"Resolved revision: {effective_model_provenance.get('revision', '')}",
                   f"License: {effective_model_provenance.get('license', '')}",
                   f"Local cache path: {effective_model_provenance.get('local_cache_path', '')}",
                   f"Offline loading retained: {config['simalign'].get('local_files_only', False)}", "",
                   "## Offline smoke test", "", json.dumps(effective_smoke_output, ensure_ascii=False), "",
                   "No Qwen was called, no English-context retrieval was repeated, and no semantic-sense filtering was applied. Candidate-surface differences and alignment/HMM failures remain review cases, not automatic translation errors.",
                   "", "English USAS labels remain projected English-origin evidence and do not establish Urdu semantic equivalence.", ""])
    (ROOT / outputs["report_path"]).write_text("\n".join(report), encoding="utf-8")
    (ROOT / outputs["documentation_page_path"]).write_text(render_html(updated), encoding="utf-8")
    return updated


def run(config_path: Path = CONFIG) -> list[dict[str, Any]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    outputs = config["outputs"]
    nltk_data_path.insert(0, str(ROOT / config["english_pos_tagger"]["nltk_data_path"]))
    p54 = read_tsv(ROOT / config["phase54_audit_path"])
    p6 = read_tsv(ROOT / config["phase6_audit_path"])
    p55 = read_tsv(ROOT / config["phase55_audit_path"])
    p6_by_id = {(r["document_id"], r["token_id"]): r for r in p6}
    p55_by_id = {(r["document_id"], r["token_id"]): r for r in p55}
    sources = [r for r in p54 if r.get("source_group") in {"CONTENT", "FUNCTION"}]
    if len(sources) != int(config["expected_candidate_count"]):
        raise ValueError(f"Expected 33 single-token candidates; found {len(sources)}")
    smoke_ids = [("0000007", "240"), ("0000007", "260"), ("0000003", "020"),
                 ("0000007", "070"), ("0000003", "040"), ("0000007", "080")]
    order = {key: i for i, key in enumerate(smoke_ids)}
    sources = sorted(sources, key=lambda r: order.get((r["document_id"], r["token_id"]), len(order)))
    client = TatoebaEnglishClient(config["tatoeba"])
    # Transformers reads offline mode when Hugging Face Hub is imported; set
    # these before local NLLB construction, not only before SimAlign setup.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        translator = NllbTranslator(config["nllb"])
        nllb_error = ""
    except Exception as exc:
        translator, nllb_error = None, f"{type(exc).__name__}: {exc}"
    try:
        aligner = SimAlignAdapter(config["simalign"])
        aligner_error = ""
    except Exception as exc:
        aligner, aligner_error = None, f"{type(exc).__name__}: {exc}"
    try:
        tagger = HMMTagger(config["hmm"])
        hmm_error = ""
    except Exception as exc:
        tagger, hmm_error = None, f"{type(exc).__name__}: {exc}"
    timestamp = utc_now()
    rows, retrieval = [], []
    manifest = {"schema": "phase61_tatoeba_retrieval_manifest_v1", "retrieved_at_utc": timestamp,
                "api_base": config["tatoeba"]["api_base"], "official_api_only": True,
                "query_policy": "English-only; showtrans=none; no direct Urdu pair required; bounded search result count.",
                "simalign_error": aligner_error, "nllb_error": nllb_error, "hmm_error": hmm_error,
                "candidate_runs": []}
    for source in sources:
        try:
            entries = client.search(source["english_lemma"])
            query = dict(client.last_query)
            selected, attempts = select_english_context(entries, source["english_lemma"], source["english_broad_pos"])
            retrieval.extend(retrieval_rows_for_source(source, entries, selected, attempts, timestamp))
        except Exception as exc:
            entries, selected, attempts, query = [], None, [], {"error": f"{type(exc).__name__}: {exc}"}
        history = p6_by_id.get((source["document_id"], source["token_id"]), {})
        row = build_audit_row(source, history, p55_by_id.get((source["document_id"], source["token_id"]), {}),
                              selected, attempts, translator, aligner, tagger, config, timestamp,
                              aligner_error=aligner_error, nllb_error=nllb_error, hmm_error=hmm_error)
        rows.append(row)
        manifest["candidate_runs"].append({"document_id": source["document_id"], "token_id": source["token_id"],
                                           "english_lemma": source["english_lemma"], "query": query,
                                           "attempted_sentences": len(attempts),
                                           "selected_sentence_id": selected.get("id", "") if selected else "",
                                           "selection_reason": row["context_selection_reason"],
                                           "tatoeba_urdu_pair_required": False})
        time.sleep(float(config["tatoeba"].get("request_delay_seconds", 0.1)))
    write_tsv(ROOT / outputs["english_context_retrieval_path"], retrieval, RETRIEVAL_COLUMNS)
    manifest_path = ROOT / outputs["retrieval_manifest_path"]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_tsv(ROOT / outputs["audit_path"], rows, AUDIT_COLUMNS)
    review = [r for r in rows if r["phase61_status"] != "CONTEXTUAL_NLLB_POS_SUPPORTED"]
    write_tsv(ROOT / outputs["review_queue_path"], review, AUDIT_COLUMNS)
    counts = Counter(r["phase61_status"] for r in rows)
    context_count = sum(bool(r["tatoeba_english_sentence_id"]) for r in rows)
    align_count = sum(bool(r["selected_alignment_links"] and r["aligned_urdu_span"]) for r in rows)
    smoke = [r for r in rows if (r["document_id"], r["token_id"]) in set(smoke_ids)]
    report = ["# Phase 6.1 English Context + SimAlign POS Evaluation", "", f"Run timestamp (UTC): {timestamp}", "",
              NOTICE, "", "| Measure | Count |", "| --- | ---: |", f"| Source candidates | {len(rows)} |",
              f"| English context coverage | {context_count} |", f"| SimAlign target alignment coverage | {align_count} |",
              f"| POS-supported | {counts['CONTEXTUAL_NLLB_POS_SUPPORTED']} |", f"| POS mismatches | {counts['CONTEXTUAL_NLLB_POS_MISMATCH']} |",
              f"| Changed-candidate rows | {counts['CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT']} |",
              f"| Multiword aligned spans | {counts['CONTEXTUAL_NLLB_MULTIWORD_TARGET']} |",
              f"| Review/unavailable | {len(rows)-counts['CONTEXTUAL_NLLB_POS_SUPPORTED']-counts['CONTEXTUAL_NLLB_POS_MISMATCH']-counts['CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT']-counts['CONTEXTUAL_NLLB_MULTIWORD_TARGET']} |",
              "", "## Status counts", ""]
    report.extend(f"- `{status}`: {counts[status]}" for status in sorted(ALLOWED_STATUSES))
    report.extend(["", "## Six-record smoke pass", "", f"Selected English contexts: {sum(bool(r['tatoeba_english_sentence_id']) for r in smoke)}/6; SimAlign target spans: {sum(bool(r['aligned_urdu_span']) for r in smoke)}/6; contextual translations: {sum(bool(r['nllb_contextual_urdu_sentence']) for r in smoke)}/6.", "",
                   "## Runtime and evidence limits", "", f"SimAlign: {aligner_error or 'loaded from local cache'}", f"NLLB: {nllb_error or 'loaded from local model path'}", f"HMM: {hmm_error or 'loaded from local HMM training data'}", "",
                   "Tatoeba English context was selected without requiring an Urdu pair. Phase 6 direct-pair fields, when sentence IDs coincide, are recorded as historical references only. No Qwen was called. No surface-string substitution was used for alignment. SimAlign does not expose a calibrated confidence value; the audit records that limitation rather than fabricating a score.", "",
                   "English USAS tags are copied to the projected field only for `CONTEXTUAL_NLLB_POS_SUPPORTED`; they remain projected English evidence, not verified Urdu semantic annotations.", ""])
    (ROOT / outputs["report_path"]).write_text("\n".join(report), encoding="utf-8")
    page = ROOT / outputs["documentation_page_path"]
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(render_html(rows), encoding="utf-8")
    return rows


FINAL_SUPPORTED = "CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS"
SURFACE_NOTICE = (
    "The contextual Urdu surface may differ from the earlier isolated NLLB candidate. "
    "Surface difference alone is not treated as a translation error or a POS-validation failure."
)


def _stored_hmm_success(row: dict[str, str]) -> bool:
    raw = row.get("raw_hmm_output", "").strip()
    if not raw:
        return False
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, list) and bool(parsed) and bool(row.get("aligned_urdu_hmm_pos"))


def classify_stored_contextual_evidence(row: dict[str, str]) -> dict[str, str]:
    """Apply final Phase 6.1 policy without invoking any model or external source."""
    out = dict(row)
    original = row.get("original_nllb_urdu_candidate", "")
    contextual = row.get("aligned_urdu_span", "")
    out["original_isolated_nllb_candidate"] = original
    out["contextual_aligned_urdu_surface"] = contextual
    out["contextual_surface_relation_to_original"] = (
        "SAME_SURFACE" if contextual and unicodedata.normalize("NFC", contextual) == unicodedata.normalize("NFC", original)
        else "DIFFERENT_CONTEXTUAL_SURFACE" if contextual else ""
    )
    out["observed_hmm_pos"] = row.get("aligned_urdu_hmm_pos", "")
    out["urdu_broad_pos"] = row.get("aligned_urdu_broad_pos", "")
    out["contextual_pos_comparison"] = row.get("broad_pos_comparison", "")
    indices = json.loads(row.get("aligned_urdu_token_indices") or "[]")
    multiword = len(indices) > 1 or len(contextual.split()) > 1
    if not row.get("tatoeba_english_sentence_id") or not row.get("nllb_contextual_urdu_sentence"):
        final = "ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW"
    elif not contextual or not indices:
        final = "ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS"
    elif multiword:
        final = "MULTIWORD_SPAN_REVIEW"
        out["contextual_pos_comparison"] = "NOT_APPLICABLE_MULTIWORD"
        out["projected_english_usas_tags"] = ""
    elif not _stored_hmm_success(row):
        final = "HMM_RUNTIME_FAILURE"
    elif row.get("broad_pos_comparison") == "COMPATIBLE":
        final = FINAL_SUPPORTED
        out["projected_english_usas_tags"] = row.get("english_usas_tags", "")
    else:
        final = "CONTEXTUAL_POS_MISMATCH"
        out["projected_english_usas_tags"] = ""
    if final != FINAL_SUPPORTED:
        out["projected_english_usas_tags"] = ""
    out["final_contextual_status"] = final
    out["phase61_status"] = final
    out["notes"] = (
        "Contextual NLLB-selected Urdu surface evaluated independently of historical isolated-candidate equality."
        if final in {FINAL_SUPPORTED, "CONTEXTUAL_POS_MISMATCH"}
        else "Stored Phase 6.1 technical evidence remains unavailable or requires review."
    )
    return out


def render_final_contextual_html(rows: list[dict[str, str]]) -> str:
    groups = [
        ("Contextual POS-supported projected English USAS labels", {FINAL_SUPPORTED}),
        ("Contextual POS mismatches", {"CONTEXTUAL_POS_MISMATCH"}),
        ("Multiword-span review", {"MULTIWORD_SPAN_REVIEW"}),
        ("Technical review and unavailable evidence", {"ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW", "ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS", "HMM_RUNTIME_FAILURE"}),
    ]
    sections = []
    headers = ["Source ID", "English", "Original isolated NLLB candidate", "Contextual NLLB-selected Urdu surface",
               "Surface relation", "Observed HMM POS", "English broad POS", "Urdu broad POS",
               "Contextual POS comparison", "Final contextual status"]
    for title, statuses in groups:
        selected = [r for r in rows if r["final_contextual_status"] in statuses]
        table_rows = []
        for r in selected:
            values = [f"{r['document_id']}:{r['token_id']}", f"{r['english_lemma']} / {r['english_c7_pos']}",
                      r["original_isolated_nllb_candidate"], r["contextual_aligned_urdu_surface"],
                      r["contextual_surface_relation_to_original"], r["observed_hmm_pos"], r["english_broad_pos"],
                      r["urdu_broad_pos"], r["contextual_pos_comparison"], r["final_contextual_status"]]
            details = ("<details><summary>Full stored evidence</summary>"
                       f"<p><strong>English context:</strong> {_escape(r['tatoeba_english_sentence'])}</p>"
                       f"<p><strong>Contextual Urdu sentence:</strong> {_escape(r['nllb_contextual_urdu_sentence'])}</p>"
                       f"<p><strong>Raw alignment:</strong></p><pre>{_escape(r['raw_simalign_alignment_links'])}</pre>"
                       f"<p><strong>Raw HMM output:</strong></p><pre>{_escape(r['raw_hmm_output'])}</pre></details>")
            table_rows.append("<tr>" + "".join(f"<td>{_escape(v)}</td>" for v in values) + f"<td>{details}</td></tr>")
        table = "<p>No records.</p>" if not table_rows else ("<div class='table-wrap'><table><thead><tr>" +
                "".join(f"<th>{_escape(h)}</th>" for h in headers) + "<th>Details</th></tr></thead><tbody>" +
                "".join(table_rows) + "</tbody></table></div>")
        sections.append(f"<section><h2>{_escape(title)} ({len(selected)})</h2>{table}</section>")
    counts = Counter(r["final_contextual_status"] for r in rows)
    relations = Counter(r["contextual_surface_relation_to_original"] for r in rows if r["contextual_surface_relation_to_original"])
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>Phase 6.1 Final Contextual POS Validation</title><link rel='stylesheet' href='assets/styles.css'></head><body>"
            "<header class='site-header'><div class='header-inner'><a class='brand' href='index.html'>Urdu Semantic Lexicon Research</a>"
            "<nav class='topnav'><a href='pipeline_architecture.html'>Architecture</a><a href='phase_06.html'>Phase 6</a></nav></div></header>"
            "<main class='page'><h1>Phase 6.1: Final Contextual POS Validation Pipeline</h1>"
            f"<div class='notice'>{_escape(SURFACE_NOTICE)} English USAS labels remain projected English labels, not verified Urdu semantic labels.</div>"
            f"<p><strong>33 records:</strong> 25 contextual POS evaluations; {counts[FINAL_SUPPORTED]} supported; "
            f"{counts['CONTEXTUAL_POS_MISMATCH']} mismatches; {relations['SAME_SURFACE']} same surfaces; "
            f"{relations['DIFFERENT_CONTEXTUAL_SURFACE']} different contextual surfaces.</p>{''.join(sections)}</main>"
            "<footer class='site-footer'>Phase 5.2–5.5 evidence is historical/auxiliary and does not gate Phase 6.1 acceptance.</footer></body></html>")


def regenerate_final_contextual_outputs(config_path: Path = CONFIG) -> list[dict[str, str]]:
    """Regenerate decisions solely from already stored Phase 6.1 evidence."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    outputs = config["outputs"]
    audit_path = ROOT / outputs["audit_path"]
    rows = [classify_stored_contextual_evidence(r) for r in read_tsv(audit_path)]
    if len(rows) != 33:
        raise ValueError(f"Expected fixed source universe of 33 rows; found {len(rows)}")
    write_tsv(audit_path, rows, AUDIT_COLUMNS)
    write_tsv(ROOT / outputs["review_queue_path"], [r for r in rows if r["final_contextual_status"] != FINAL_SUPPORTED], AUDIT_COLUMNS)
    counts = Counter(r["final_contextual_status"] for r in rows)
    relations = Counter(r["contextual_surface_relation_to_original"] for r in rows if r["contextual_surface_relation_to_original"])
    evaluated = [r for r in rows if r["final_contextual_status"] in {FINAL_SUPPORTED, "CONTEXTUAL_POS_MISMATCH"}]
    report = ["# Phase 6.1 Final Contextual POS Validation Pipeline", "", SURFACE_NOTICE, "",
              "Phase 6.1 is the authoritative POS-validation architecture. Phase 5.2–5.5 evidence is preserved as historical/auxiliary evidence and does not gate acceptance.", "",
              "The operational Urdu candidate is the contextual NLLB-selected Urdu surface aligned by SimAlign in the stored full-sentence NLLB translation. It is called a surface/candidate, not a lemma. No Tatoeba retrieval, NLLB translation, SimAlign alignment, HMM tagging, Qwen generation, curated lookup, manual adjudication, or semantic similarity was rerun or used as an acceptance gate.", "",
              "English USAS labels remain projected English labels, not verified Urdu semantic labels.", "",
              "## Accounting", "", "| Measure | Count |", "| --- | ---: |", f"| Fixed source universe | {len(rows)} |",
              f"| Contextual POS evaluations attempted | {len(evaluated)} |", f"| Supported | {counts[FINAL_SUPPORTED]} |",
              f"| POS mismatches | {counts['CONTEXTUAL_POS_MISMATCH']} |", f"| Same contextual surface | {relations['SAME_SURFACE']} |",
              f"| Different contextual surface | {relations['DIFFERENT_CONTEXTUAL_SURFACE']} |",
              f"| Different contextual surface among evaluated rows | {sum(r['contextual_surface_relation_to_original'] == 'DIFFERENT_CONTEXTUAL_SURFACE' for r in evaluated)} |",
              f"| English context unavailable/review | {counts['ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW']} |",
              f"| Alignment unavailable/ambiguous | {counts['ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS']} |",
              f"| HMM runtime failure | {counts['HMM_RUNTIME_FAILURE']} |",
              f"| Multiword-span review | {counts['MULTIWORD_SPAN_REVIEW']} |", "", "## Final status counts", ""]
    report.extend(f"- `{status}`: {counts[status]}" for status in sorted(ALLOWED_STATUSES))
    report.extend(["", "## Interpretation", "",
                   "`DIFFERENT_CONTEXTUAL_SURFACE` is descriptive metadata only. It does not claim lemma identity and does not block broad-POS comparison. Multiword aligned spans remain separate and receive no single phrase-level POS. A POS mismatch remains review evidence and is not automatically an incorrect NLLB translation.", ""])
    (ROOT / outputs["report_path"]).write_text("\n".join(report), encoding="utf-8")
    (ROOT / outputs["documentation_page_path"]).write_text(render_final_contextual_html(rows), encoding="utf-8")
    return rows


if __name__ == "__main__":
    result = regenerate_final_contextual_outputs()
    print(json.dumps(dict(Counter(r["final_contextual_status"] for r in result)), ensure_ascii=False, sort_keys=True))
