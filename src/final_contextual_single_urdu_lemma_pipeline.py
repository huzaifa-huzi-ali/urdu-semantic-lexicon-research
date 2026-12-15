"""Final contextual single-Urdu-lemma pipeline.

This is a new derivative layer.  Phase 1--6.1 artifacts are read-only inputs.
The approved review TSV controls intended English usage; Urdu lemmas and POS
are accepted only from contextual UDPipe 2 output.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.phase6_tatoeba_pos_context import NllbTranslator, tag_english_context
from src.phase61_english_context_simalign_pos import SimAlignAdapter, target_alignment

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/final_contextual_single_urdu_lemma_config.json"

EXPECTED_REVIEW_IDS = {
    "0000007:240", "0000007:070", "0000003:040", "0000003:080",
    "0000003:100", "0000003:140", "0000007:100", "0000007:170",
    "0000007:180", "0000007:200", "0000007:230", "0000007:250",
    "0000007:270", "0000003:110", "0000003:180", "0000007:310",
}
DECISIONS = {
    "APPROVE_SINGLE_LEMMA", "MARK_AS_URDU_MWE",
    "EXCLUDE_FROM_SINGLE_LEMMA_LEXICON", "NEEDS_FURTHER_REVIEW",
}
SUPPORTED = "CONTEXTUAL_UDPIPE_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS"
HOSTED_EVIDENCE = "OFFICIAL_UDPIPE2_HOSTED_CONTEXTUAL_POS_LEMMA_EVIDENCE"
REVIEW_STATUSES = {
    "CONTEXTUAL_UDPIPE_POS_MISMATCH", "CONTEXTUAL_URDU_MWE_REVIEW",
    "REVIEWER_MARKED_URDU_MWE", "PRECLASSIFIED_POSSIBLE_URDU_MWE",
    "EXCLUDED_BY_REVIEWER", "NEEDS_FURTHER_REVIEW",
    "EXTERNAL_ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW", "NLLB_RUNTIME_ERROR",
    "SIMALIGN_UNAVAILABLE_OR_AMBIGUOUS", "UDPIPE_RUNTIME_ERROR",
    "UDPIPE_TARGET_NOT_ALIGNED", "UDPIPE_LEMMA_UNAVAILABLE",
}
UD_BROAD = {
    "NOUN": "NOUN", "PROPN": "PROPN", "VERB": "VERB", "AUX": "AUX",
    "ADJ": "ADJ", "ADV": "ADV", "PRON": "PRON", "ADP": "ADP",
    "CCONJ": "CONJ", "SCONJ": "CONJ", "PART": "PART", "NUM": "NUM",
    "DET": "DET", "INTJ": "INTJ", "PUNCT": "OTHER", "SYM": "OTHER",
    "X": "OTHER",
}

AUDIT_COLUMNS = [
    "source_id", "document_id", "token_id", "english_lemma", "english_c7_pos",
    "english_broad_pos", "english_usas_tags", "review_decision",
    "approved_intended_english_usage", "reviewer_name", "review_date",
    "partition", "external_context_provider", "external_context_id",
    "external_context_url", "external_context_license", "external_context_owner",
    "external_context_retrieved_at_utc", "selected_external_english_sentence",
    "approved_usage_match_reason", "english_context_tokens",
    "english_context_pos_raw", "english_target_token_index", "english_target_pos",
    "english_target_broad_pos", "nllb_model", "nllb_model_revision",
    "nllb_decoding_settings", "nllb_urdu_sentence", "simalign_provider",
    "simalign_model", "simalign_method", "raw_simalign_links",
    "aligned_urdu_token_indices", "contextual_aligned_urdu_surface",
    "udpipe_provider", "udpipe_endpoint_url", "udpipe_request_timestamp_utc",
    "udpipe_requested_model_id", "udpipe_returned_model_id", "udpipe_service_result",
    "udpipe_evidence_type", "udpipe_raw_response_json", "udpipe_raw_conllu", "udpipe_tokens_json",
    "aligned_udpipe_token_indices", "observed_udpipe_surface",
    "observed_udpipe_lemma", "observed_udpipe_upos", "observed_urdu_broad_pos",
    "broad_pos_comparison", "projected_english_usas_tags", "final_status", "notes",
]
LEXICON_COLUMNS = [
    "source_id", "document_id", "token_id", "english_lemma", "english_c7_pos",
    "english_broad_pos", "english_usas_tags", "approved_intended_english_usage",
    "selected_external_english_sentence", "nllb_urdu_sentence",
    "contextual_aligned_urdu_surface", "udpipe_urdu_lemma", "udpipe_upos",
    "urdu_broad_pos", "projected_english_usas_tags", "evidence_type", "evidence_status",
]
MWE_COLUMNS = [
    "source_id", "document_id", "token_id", "english_lemma", "english_c7_pos",
    "english_broad_pos", "english_usas_tags", "review_decision",
    "approved_intended_english_usage", "mwe_basis", "contextual_urdu_mwe",
    "udpipe_token_level_analysis", "status", "notes",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_review_tsv(rows: list[dict[str, str]], expected_ids: set[str] = EXPECTED_REVIEW_IDS) -> dict[str, dict[str, str]]:
    required = {
        "source_id", "english_lemma", "english_c7_pos", "expected_english_broad_pos",
        "english_usas_tags", "approved_intended_english_usage", "approved_single_urdu_lemma",
        "approved_urdu_broad_pos", "reviewer_name", "review_date", "decision",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Completed review TSV is missing required columns")
    ids = [row["source_id"].strip() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Completed review TSV contains duplicate source IDs")
    if set(ids) != expected_ids:
        raise ValueError(f"Completed review source IDs differ from expected 16: missing={sorted(expected_ids-set(ids))}, extra={sorted(set(ids)-expected_ids)}")
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        sid = row["source_id"].strip()
        decision = row["decision"].strip()
        if decision not in DECISIONS:
            raise ValueError(f"Invalid or blank reviewer decision for {sid}: {decision!r}")
        if row.get("approved_single_urdu_lemma", "").strip() or row.get("approved_urdu_broad_pos", "").strip():
            raise ValueError(f"Reviewer must not supply Urdu lemma/POS for {sid}")
        if decision in {"APPROVE_SINGLE_LEMMA", "MARK_AS_URDU_MWE"} and not row["approved_intended_english_usage"].strip():
            raise ValueError(f"Approved intended English usage is blank for {sid}")
        if not row["reviewer_name"].strip() or not row["review_date"].strip():
            raise ValueError(f"Reviewer identity/date is blank for {sid}")
        indexed[sid] = row
    return indexed


def partition_sources(sources: list[dict[str, str]], reviews: dict[str, dict[str, str]], config: dict[str, Any]) -> dict[str, str]:
    source_ids = {f"{r['document_id']}:{r['token_id']}" for r in sources}
    if len(sources) != 33 or len(source_ids) != 33:
        raise ValueError("The fixed source universe must contain exactly 33 unique records")
    prior_single = set(config["previous_single_lemma_expected_source_ids"])
    prior_mwe = set(config["previous_possible_mwe_source_ids"])
    partitions: dict[str, str] = {}
    for sid in source_ids:
        if sid in reviews:
            decision = reviews[sid]["decision"].strip()
            partitions[sid] = {
                "APPROVE_SINGLE_LEMMA": "ELIGIBLE_SINGLE_LEMMA",
                "MARK_AS_URDU_MWE": "REVIEWER_MARKED_URDU_MWE",
                "EXCLUDE_FROM_SINGLE_LEMMA_LEXICON": "EXCLUDED_BY_REVIEWER",
                "NEEDS_FURTHER_REVIEW": "NEEDS_FURTHER_REVIEW",
            }[decision]
        elif sid in prior_single:
            partitions[sid] = "ELIGIBLE_SINGLE_LEMMA"
        elif sid in prior_mwe:
            partitions[sid] = "PRECLASSIFIED_POSSIBLE_URDU_MWE"
        else:
            raise ValueError(f"No approved partition for source record {sid}")
    return partitions


def english_target(sentence: str, lemma: str, expected_broad: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tagged = tag_english_context(sentence)
    key = unicodedata.normalize("NFC", lemma).casefold()
    hits = [record for record in tagged if unicodedata.normalize("NFC", record["token"]).casefold() == key]
    if len(hits) != 1:
        raise ValueError(f"English target {lemma!r} occurs {len(hits)} times after tokenization")
    hit = dict(hits[0])
    # Penn tags negative particles as RB; C7 XX and UD treat these tokens as PART.
    if lemma.casefold() in {"not", "n't"} and expected_broad == "PART" and hit["tag"] == "RB":
        hit["broad_pos"] = "PART"
    if hit["broad_pos"] != expected_broad:
        raise ValueError(f"English target broad POS {hit['broad_pos']!r} does not match required {expected_broad!r}")
    return tagged, hit


def parse_conllu(raw: str) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 10 or "-" in fields[0] or "." in fields[0]:
            continue
        tokens.append({
            "index": len(tokens), "id": fields[0], "form": fields[1], "lemma": fields[2],
            "upos": fields[3], "xpos": fields[4], "feats": fields[5],
            "head": fields[6], "deprel": fields[7], "deps": fields[8], "misc": fields[9],
        })
    return tokens


class UDPipeHostedClient:
    """Adapter for the official ÚFAL/LINDAT-hosted UDPipe 2 REST service."""

    def __init__(self, config: dict[str, Any], session: Any = requests):
        self.config, self.session = config, session
        self.models_endpoint = config["models_endpoint"]
        self.endpoint = config["process_endpoint"]

    def inventory(self) -> dict[str, Any]:
        timestamp = utc_now()
        response = self.session.get(self.models_endpoint, timeout=self.config.get("timeout_seconds", 300))
        response.raise_for_status()
        payload = response.json()
        models = payload.get("models", {})
        model_id = self.config["model_id"]
        return {
            "endpoint_url": self.models_endpoint,
            "queried_at_utc": timestamp,
            "requested_model_id": model_id,
            "model_available": model_id in models,
            "model_capabilities": models.get(model_id, []),
            "inventory_model_count": len(models),
        }

    def verify_model(self) -> dict[str, Any]:
        evidence = self.inventory()
        if not evidence["model_available"]:
            raise RuntimeError(f"Official hosted service does not list {self.config['model_id']}")
        return evidence

    def tag(self, sentence: str) -> dict[str, Any]:
        timestamp = utc_now()
        response = self.session.post(
            self.endpoint,
            data={"data": sentence, "model": self.config["model_id"], "tokenizer": "", "tagger": "", "output": "conllu"},
            timeout=self.config.get("timeout_seconds", 300),
        )
        response.raise_for_status()
        payload = response.json()
        raw = payload.get("result", "")
        tokens = parse_conllu(raw)
        if not tokens:
            raise RuntimeError("UDPipe returned no CoNLL-U lexical tokens")
        returned_model = str(payload.get("model", ""))
        return {
            "raw": raw,
            "tokens": tokens,
            "raw_response": payload,
            "request_timestamp_utc": timestamp,
            "endpoint_url": self.endpoint,
            "requested_model_id": self.config["model_id"],
            "returned_model_id": returned_model,
            "service_result": "SUCCESS" if returned_model == self.config["model_id"] else "RETURNED_MODEL_REVIEW",
        }

    def smoke_test(self) -> dict[str, Any]:
        sentence = self.config["smoke_sentence"]
        result = self.tag(sentence)
        return {
            "sentence": sentence,
            "endpoint_url": result["endpoint_url"],
            "request_timestamp_utc": result["request_timestamp_utc"],
            "requested_model_id": result["requested_model_id"],
            "returned_model_id": result["returned_model_id"],
            "service_result": result["service_result"],
            "raw_response": result["raw_response"],
            "parsed_tokens": result["tokens"],
        }


def normalized_lexical_surface(value: str) -> str:
    return unicodedata.normalize("NFC", value).strip(" \t\r\n۔،؛:!?\"'()[]{}")


def align_udpipe_token(aligned_surface: str, tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    key = normalized_lexical_surface(aligned_surface)
    if not key or any(ch.isspace() for ch in key):
        return []
    return [token for token in tokens if normalized_lexical_surface(str(token["form"])) == key]


def base_row(source: dict[str, str], review: dict[str, str] | None, partition: str) -> dict[str, Any]:
    row = {column: "" for column in AUDIT_COLUMNS}
    sid = f"{source['document_id']}:{source['token_id']}"
    row.update({
        "source_id": sid, "document_id": source["document_id"], "token_id": source["token_id"],
        "english_lemma": source["english_lemma"], "english_c7_pos": source["english_c7_pos"],
        "english_broad_pos": source["english_broad_pos"],
        "english_usas_tags": source.get("english_usas_tags", ""), "partition": partition,
    })
    if review:
        row.update({
            "review_decision": review["decision"].strip(),
            "approved_intended_english_usage": review["approved_intended_english_usage"].strip(),
            "reviewer_name": review["reviewer_name"].strip(), "review_date": review["review_date"].strip(),
        })
    return row


def evaluate_single(source: dict[str, str], review: dict[str, str] | None, context: dict[str, str] | None,
                    translator: Any, aligner: Any, udpipe: Any, config: dict[str, Any], retrieved_at: str) -> dict[str, Any]:
    row = base_row(source, review, "ELIGIBLE_SINGLE_LEMMA")
    if not context:
        row.update(final_status="EXTERNAL_ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW", notes="No selected external English context was configured.")
        return row
    row.update({
        "external_context_provider": context.get("provider", ""), "external_context_id": context.get("id", ""),
        "external_context_url": context.get("url", ""), "external_context_license": context.get("license", ""),
        "external_context_owner": context.get("owner", ""), "external_context_retrieved_at_utc": retrieved_at,
        "selected_external_english_sentence": context.get("sentence", ""),
        "approved_usage_match_reason": context.get("usage_match_reason", ""),
    })
    try:
        tagged, target = english_target(context["sentence"], source["english_lemma"], source["english_broad_pos"])
        english_tokens = [token["token"] for token in tagged]
        row.update({
            "english_context_tokens": json.dumps(english_tokens, ensure_ascii=False),
            "english_context_pos_raw": json.dumps(tagged, ensure_ascii=False),
            "english_target_token_index": target["token_index"], "english_target_pos": target["tag"],
            "english_target_broad_pos": target["broad_pos"],
        })
    except Exception as exc:
        row.update(final_status="EXTERNAL_ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW", notes=f"Context validation failed: {type(exc).__name__}: {exc}")
        return row
    try:
        translated = translator.translate(context["sentence"])
        urdu_sentence = translated["text"]
        row.update({
            "nllb_model": config["nllb"]["model_name"], "nllb_model_revision": translated.get("model_version", ""),
            "nllb_decoding_settings": translated.get("settings", ""), "nllb_urdu_sentence": urdu_sentence,
        })
    except Exception as exc:
        row.update(final_status="NLLB_RUNTIME_ERROR", notes=f"NLLB failed: {type(exc).__name__}: {exc}")
        return row
    urdu_tokens = urdu_sentence.split()
    alignment_failure_reason = ""
    aligned: dict[str, Any] = {"indices": [], "span": "", "reason": ""}
    try:
        links = aligner.align(english_tokens, urdu_tokens)
        method = config["simalign"]["selected_method"]
        aligned = target_alignment(links, method, int(target["token_index"]), urdu_tokens)
        row.update({
            "simalign_provider": config["simalign"]["provider"], "simalign_model": config["simalign"]["model_id"],
            "simalign_method": method, "raw_simalign_links": json.dumps(links, ensure_ascii=False, sort_keys=True),
            "aligned_urdu_token_indices": json.dumps(aligned["indices"]),
            "contextual_aligned_urdu_surface": aligned["span"],
        })
        if not aligned["span"]:
            alignment_failure_reason = aligned["reason"]
    except Exception as exc:
        alignment_failure_reason = f"SimAlign failed: {type(exc).__name__}: {exc}"
    try:
        result = udpipe.tag(urdu_sentence)
        udp_tokens = result["tokens"]
        row.update({
            "udpipe_provider": config["udpipe"]["provider"],
            "udpipe_endpoint_url": result.get("endpoint_url", config["udpipe"]["process_endpoint"]),
            "udpipe_request_timestamp_utc": result.get("request_timestamp_utc", ""),
            "udpipe_requested_model_id": result.get("requested_model_id", config["udpipe"]["model_id"]),
            "udpipe_returned_model_id": result.get("returned_model_id", config["udpipe"]["model_id"]),
            "udpipe_service_result": result.get("service_result", "SUCCESS"),
            "udpipe_evidence_type": config["udpipe"]["evidence_type"],
            "udpipe_raw_response_json": json.dumps(result.get("raw_response", {"model": config["udpipe"]["model_id"], "result": result["raw"]}), ensure_ascii=False),
            "udpipe_raw_conllu": result["raw"], "udpipe_tokens_json": json.dumps(udp_tokens, ensure_ascii=False),
        })
    except Exception as exc:
        row.update(final_status="UDPIPE_RUNTIME_ERROR", notes=f"UDPipe failed: {type(exc).__name__}: {exc}")
        return row
    if alignment_failure_reason:
        row.update(
            final_status="SIMALIGN_UNAVAILABLE_OR_AMBIGUOUS",
            notes=alignment_failure_reason + " Full-sentence official hosted UDPipe output is retained; no target lemma/POS was guessed.",
        )
        return row
    if len(aligned["indices"]) != 1:
        row.update(final_status="CONTEXTUAL_URDU_MWE_REVIEW", notes="SimAlign returned a multiword Urdu span; token-level UDPipe evidence is retained without collapsing the phrase.")
        return row
    udp_matches = align_udpipe_token(aligned["span"], udp_tokens)
    if len(udp_matches) != 1:
        row.update(final_status="UDPIPE_TARGET_NOT_ALIGNED", notes=f"Aligned surface matched {len(udp_matches)} UDPipe tokens; no guess was made.")
        return row
    token = udp_matches[0]
    lemma, upos = str(token.get("lemma", "")), str(token.get("upos", ""))
    broad = UD_BROAD.get(upos, "")
    row.update({
        "aligned_udpipe_token_indices": json.dumps([token["index"]]), "observed_udpipe_surface": token["form"],
        "observed_udpipe_lemma": lemma, "observed_udpipe_upos": upos, "observed_urdu_broad_pos": broad,
    })
    if not lemma or lemma == "_" or not upos or upos == "_" or not broad:
        row.update(final_status="UDPIPE_LEMMA_UNAVAILABLE", notes="UDPipe lemma, UPOS, or broad-POS mapping is unavailable.")
        return row
    compatible = broad == source["english_broad_pos"]
    row["broad_pos_comparison"] = "COMPATIBLE" if compatible else "MISMATCH"
    if compatible:
        row.update(projected_english_usas_tags=source.get("english_usas_tags", ""), final_status=SUPPORTED,
                   notes=f"{HOSTED_EVIDENCE}: UDPipe lemma retained after contextual one-token alignment and broad-POS compatibility checking.")
    else:
        row.update(final_status="CONTEXTUAL_UDPIPE_POS_MISMATCH",
                   notes="Observed contextual UDPipe broad POS differs from English C7 broad POS; this is review evidence, not an automatic translation-error claim.")
    return row


def _details(row: dict[str, Any]) -> str:
    payload = {
        "approved English usage": row.get("approved_intended_english_usage", ""),
        "selected external sentence": row.get("selected_external_english_sentence", ""),
        "NLLB Urdu sentence": row.get("nllb_urdu_sentence", ""),
        "SimAlign links": row.get("raw_simalign_links", ""),
        "UDPipe hosted endpoint": row.get("udpipe_endpoint_url", ""),
        "UDPipe raw JSON response": row.get("udpipe_raw_response_json", ""),
        "UDPipe CoNLL-U": row.get("udpipe_raw_conllu", ""),
        "comparison": row.get("broad_pos_comparison", ""),
    }
    return "<details><summary>Raw evidence</summary><pre>" + html.escape(json.dumps(payload, ensure_ascii=False, indent=2)) + "</pre></details>"


def _table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns) + "<th>Evidence</th>"
    body = []
    for row in rows:
        cells = "".join(f"<td{' dir=rtl' if 'urdu' in key or key in {'contextual_aligned_urdu_surface','observed_udpipe_lemma'} else ''}>{html.escape(str(row.get(key, '')))}</td>" for key, _ in columns)
        body.append(f"<tr>{cells}<td>{_details(row)}</td></tr>")
    return f"<div class=table-wrap><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def write_html(path: Path, rows: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    supported = [r for r in rows if r["final_status"] == SUPPORTED]
    review = [r for r in rows if r["final_status"] not in {SUPPORTED, "REVIEWER_MARKED_URDU_MWE", "PRECLASSIFIED_POSSIBLE_URDU_MWE", "EXCLUDED_BY_REVIEWER"}]
    mwe = [r for r in rows if r["final_status"] in {"CONTEXTUAL_URDU_MWE_REVIEW", "REVIEWER_MARKED_URDU_MWE", "PRECLASSIFIED_POSSIBLE_URDU_MWE", "EXCLUDED_BY_REVIEWER"}]
    columns = [("source_id", "Source ID"), ("english_lemma", "English"), ("observed_udpipe_lemma", "UDPipe Urdu lemma"),
               ("observed_udpipe_upos", "UD POS"), ("observed_urdu_broad_pos", "Urdu broad POS"), ("final_status", "Status")]
    notice = "English USAS labels are projected from English evidence after contextual POS compatibility checking. They are not independently verified Urdu semantic annotations."
    content = f"""<!doctype html><html lang=en><head><meta charset=utf-8><title>Final contextual single-Urdu-lemma report</title>
<style>body{{font:15px/1.45 system-ui;margin:2rem;color:#17202a}}h1,h2{{color:#153b5b}}.notice{{padding:1rem;background:#eef6fb;border-left:4px solid #2878a5}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}th,td{{border:1px solid #ccd6dd;padding:.45rem;vertical-align:top}}th{{background:#eaf0f4;white-space:nowrap}}pre{{white-space:pre-wrap;max-width:80rem}}details{{min-width:9rem}}</style></head><body>
<h1>Final Contextual Single-Urdu-Lemma Pipeline</h1><p class=notice>{html.escape(notice)}</p>
<p>Source universe: 33 records. Approved source-side usage is taken verbatim from the completed review TSV. External sentences are not original source sentences. NLLB translates complete sentences; SimAlign identifies contextual Urdu surfaces; the official ÚFAL/LINDAT-hosted UDPipe 2 Urdu model supplies lemmas and UD POS. This is hosted-service evidence, not offline-local inference. The historical HMM and isolated NLLB candidate are not acceptance authorities.</p>
<p><strong>Evidence type:</strong> {HOSTED_EVIDENCE}</p>
<p>Run timestamp: {html.escape(str(manifest['run_timestamp_utc']))}. Status counts: {html.escape(json.dumps(manifest['status_counts'], sort_keys=True))}</p>
<h2>1. POS-supported single Urdu lemmas</h2>{_table(supported, columns)}
<h2>2. POS mismatch or technical review</h2>{_table(review, columns)}
<h2>3. Urdu MWE/excluded records</h2>{_table(mwe, columns)}
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run(config_path: Path = CONFIG, *, translator: Any | None = None, aligner: Any | None = None,
        udpipe: Any | None = None, timestamp: str | None = None,
        hosted_service_metadata: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_path = ROOT / config["source_audit"]
    review_path = Path(config["review_tsv"])
    sources = read_tsv(source_path)
    reviews = validate_review_tsv(read_tsv(review_path))
    partitions = partition_sources(sources, reviews, config)
    if translator is None:
        translator = NllbTranslator(config["nllb"])
    if aligner is None:
        aligner = SimAlignAdapter(config["simalign"])
    if udpipe is None:
        udpipe = UDPipeHostedClient(config["udpipe"])
    now = timestamp or utc_now()
    rows: list[dict[str, Any]] = []
    contexts = config["contexts"]
    for source in sources:
        sid = f"{source['document_id']}:{source['token_id']}"
        review = reviews.get(sid)
        partition = partitions[sid]
        if partition == "ELIGIBLE_SINGLE_LEMMA":
            rows.append(evaluate_single(source, review, contexts.get(sid), translator, aligner, udpipe, config, now))
            continue
        row = base_row(source, review, partition)
        row["final_status"] = partition
        row["notes"] = {
            "REVIEWER_MARKED_URDU_MWE": "Reviewer explicitly marked this approved usage as an Urdu MWE; it was not translated or collapsed into one lemma.",
            "PRECLASSIFIED_POSSIBLE_URDU_MWE": "Prior intent audit classified this record as a possible Urdu MWE; it was not translated or collapsed into one lemma.",
            "EXCLUDED_BY_REVIEWER": "Excluded by the completed reviewer decision.",
            "NEEDS_FURTHER_REVIEW": "Completed reviewer decision requires further review.",
        }[partition]
        rows.append(row)
    if len(rows) != 33 or len({r["source_id"] for r in rows}) != 33:
        raise AssertionError("Final audit accounting failed")
    outputs = {key: ROOT / value for key, value in config["outputs"].items()}
    review_rows = [row for row in rows if row["final_status"] != SUPPORTED]
    lexicon = [{
        "source_id": r["source_id"], "document_id": r["document_id"], "token_id": r["token_id"],
        "english_lemma": r["english_lemma"], "english_c7_pos": r["english_c7_pos"],
        "english_broad_pos": r["english_broad_pos"], "english_usas_tags": r["english_usas_tags"],
        "approved_intended_english_usage": r["approved_intended_english_usage"],
        "selected_external_english_sentence": r["selected_external_english_sentence"],
        "nllb_urdu_sentence": r["nllb_urdu_sentence"], "contextual_aligned_urdu_surface": r["contextual_aligned_urdu_surface"],
        "udpipe_urdu_lemma": r["observed_udpipe_lemma"], "udpipe_upos": r["observed_udpipe_upos"],
        "urdu_broad_pos": r["observed_urdu_broad_pos"], "projected_english_usas_tags": r["projected_english_usas_tags"],
        "evidence_type": r["udpipe_evidence_type"],
        "evidence_status": r["final_status"],
    } for r in rows if r["final_status"] == SUPPORTED]
    mwe_rows = [{
        "source_id": r["source_id"], "document_id": r["document_id"], "token_id": r["token_id"],
        "english_lemma": r["english_lemma"], "english_c7_pos": r["english_c7_pos"],
        "english_broad_pos": r["english_broad_pos"], "english_usas_tags": r["english_usas_tags"],
        "review_decision": r["review_decision"], "approved_intended_english_usage": r["approved_intended_english_usage"],
        "mwe_basis": r["partition"], "contextual_urdu_mwe": r["contextual_aligned_urdu_surface"],
        "udpipe_token_level_analysis": r["udpipe_tokens_json"], "status": r["final_status"], "notes": r["notes"],
    } for r in rows if r["final_status"] in {"CONTEXTUAL_URDU_MWE_REVIEW", "REVIEWER_MARKED_URDU_MWE", "PRECLASSIFIED_POSSIBLE_URDU_MWE"}]
    manifest = {
        "schema": config["schema"], "run_timestamp_utc": now, "source_count": len(rows),
        "review_tsv": str(review_path), "review_tsv_sha256": sha256(review_path),
        "status_counts": dict(sorted(Counter(r["final_status"] for r in rows).items())),
        "supported_count": len(lexicon), "review_queue_count": len(review_rows), "mwe_count": len(mwe_rows),
        "hmm_used_as_final_authority": False, "qwen_used": False,
        "inference_location": "OFFICIAL_UFAL_LINDAT_HOSTED_SERVICE",
        "evidence_type": HOSTED_EVIDENCE,
        "hosted_service_verification": hosted_service_metadata or {},
        "udpipe": config["udpipe"], "nllb": config["nllb"], "simalign": config["simalign"],
    }
    write_tsv(outputs["audit"], rows, AUDIT_COLUMNS)
    write_tsv(outputs["review_queue"], review_rows, AUDIT_COLUMNS)
    write_tsv(outputs["strict_lexicon"], lexicon, LEXICON_COLUMNS)
    write_tsv(outputs["mwe_resource"], mwe_rows, MWE_COLUMNS)
    write_html(outputs["html_report"], rows, manifest)
    outputs["run_manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["run_manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows, manifest


def main() -> int:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    client = UDPipeHostedClient(config["udpipe"])
    inventory = client.verify_model()
    smoke = client.smoke_test()
    if smoke["service_result"] != "SUCCESS":
        raise RuntimeError(f"Hosted UDPipe smoke test returned unexpected model: {smoke['returned_model_id']}")
    rows, manifest = run(
        udpipe=client,
        hosted_service_metadata={"inventory": inventory, "smoke_test": smoke},
    )
    print(json.dumps({"status_counts": manifest["status_counts"], "source_count": len(rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
