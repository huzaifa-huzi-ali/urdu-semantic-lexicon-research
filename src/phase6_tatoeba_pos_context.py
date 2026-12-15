"""Phase 6: Tatoeba English POS contexts and contextual NLLB Urdu evidence.

Earlier phase artifacts are inputs only.  Retrieval is limited to the official
Tatoeba JSON API; no Tatoeba HTML or corpus dump is used.
"""
from __future__ import annotations

import csv
import html
import json
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests
from nltk import pos_tag
from nltk.data import path as nltk_data_path
from nltk.tokenize import TreebankWordTokenizer
from src.phase52_nllb_hmm_pos import CLE as HMM_BROAD

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/phase6_tatoeba_pos_context_config.json"
P54 = ROOT / "data/experiments/phase54_unified_pos_evidence_audit.tsv"
P55 = ROOT / "data/experiments/phase55_reviewed_pos_resolution_audit.tsv"
STATUSES = {
    "CONTEXTUAL_NLLB_POS_SUPPORTED", "CONTEXTUAL_NLLB_POS_MISMATCH",
    "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT", "CONTEXTUAL_NLLB_MULTIWORD_TARGET",
    "TATOEBA_ENGLISH_POS_CONTEXT_NOT_FOUND", "TATOEBA_ENGLISH_POS_CONTEXT_REVIEW",
    "CONTEXTUAL_NLLB_ALIGNMENT_REVIEW", "CONTEXTUAL_NLLB_HMM_TAGSET_REVIEW",
    "CONTEXTUAL_NLLB_HMM_RUNTIME_ERROR",
}
PENN_BROAD = {
    "NN": "NOUN", "NNS": "NOUN", "NNP": "PROPN", "NNPS": "PROPN",
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV", "WRB": "ADV",
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB", "VBP": "VERB", "VBZ": "VERB",
    "MD": "AUX", "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON",
    "IN": "ADP", "TO": "ADP", "CC": "CONJ", "CD": "NUM", "DT": "DET",
    "PDT": "DET", "WDT": "DET", "UH": "INTJ", "RP": "PART", "POS": "PART",
    "EX": "PRON", "FW": "OTHER", "SYM": "OTHER",
}
AUDIT_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos",
    "english_usas_tags", "phase55_resolution_status", "nllb_selected_urdu_candidate",
    "tatoeba_english_sentence_id", "tatoeba_urdu_sentence_id", "tatoeba_retrieval_date_utc",
    "tatoeba_english_sentence", "tatoeba_urdu_paired_sentence", "tatoeba_english_license",
    "tatoeba_english_owner", "tatoeba_urdu_license", "tatoeba_urdu_owner",
    "english_contextual_pos_tagset", "english_contextual_pos_raw_output", "english_target_token_index",
    "english_contextual_pos", "english_contextual_broad_pos", "selection_reason",
    "nllb_contextual_urdu_sentence", "nllb_model_name", "nllb_model_version",
    "nllb_decoding_settings", "nllb_translation_timestamp_utc", "alignment_method",
    "raw_alignment_output", "aligned_urdu_span", "alignment_confidence", "alignment_review_reason",
    "hmm_provider", "hmm_tagset", "raw_urdu_hmm_output", "aligned_urdu_hmm_pos",
    "aligned_urdu_broad_pos", "broad_pos_comparison", "projected_english_usas_tags",
    "phase6_status", "notes",
]
PAIR_COLUMNS = [
    "document_id", "token_id", "english_lemma", "tatoeba_english_sentence_id",
    "tatoeba_urdu_sentence_id", "english_sentence", "urdu_sentence", "english_license",
    "english_owner", "urdu_license", "urdu_owner", "english_pos_raw", "retrieved_at_utc",
]


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def token_spans(text: str) -> list[tuple[str, int, int]]:
    tokenizer = TreebankWordTokenizer()
    return [(text[a:b], a, b) for a, b in tokenizer.span_tokenize(text)]


def broad_for_penn(tag: str) -> str:
    return PENN_BROAD.get(tag, "")


def tag_english_context(sentence: str) -> list[dict[str, Any]]:
    spans = token_spans(sentence)
    tagged = pos_tag([x[0] for x in spans], tagset=None, lang="eng")
    return [{"token": token, "tag": tag, "broad_pos": broad_for_penn(tag), "token_index": i,
             "start": spans[i][1], "end": spans[i][2]}
            for i, (token, tag) in enumerate(tagged)]


def target_pos_in_sentence(sentence: str, target: str) -> tuple[int, str, str, list[dict[str, Any]]]:
    records = tag_english_context(sentence)
    hits = [r for r in records if unicodedata.normalize("NFC", r["token"]).casefold() == unicodedata.normalize("NFC", target).casefold()]
    if len(hits) != 1:
        return len(hits), "", "", records
    return 1, hits[0]["tag"], hits[0]["broad_pos"], records


class TatoebaClient:
    def __init__(self, config: dict[str, Any], session: Any = requests):
        self.base = config.get("api_base", "https://api.tatoeba.org/v1/sentences")
        self.limit = int(config.get("results_per_candidate", 30))
        self.timeout = int(config.get("timeout_seconds", 30))
        self.session = session
        self.last_query: dict[str, Any] = {}

    def search(self, target: str) -> list[dict[str, Any]]:
        params = {"lang": "eng", "q": target, "trans:lang": "urd", "trans:is_direct": "yes",
                  "showtrans": "matching", "sort": "relevance", "limit": self.limit}
        response = self.session.get(self.base, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        self.last_query = {"url": response.url, "total": payload.get("paging", {}).get("total", 0),
                           "retrieved": len(payload.get("data", []))}
        return payload.get("data", [])


def choose_context(candidates: list[dict[str, Any]], target: str, expected_broad: str) -> tuple[dict[str, Any] | None, str, list[dict[str, Any]]]:
    review_records: list[dict[str, Any]] = []
    saw_any_exactly_once = False
    for entry in candidates:
        sentence = str(entry.get("text", ""))
        count, tag, broad, records = target_pos_in_sentence(sentence, target)
        translations = [t for t in entry.get("translations", []) if t.get("lang") == "urd" and t.get("is_direct") is True]
        if count == 1:
            saw_any_exactly_once = True
        if count == 1 and broad == expected_broad and translations:
            selected = dict(entry)
            selected["selected_translation"] = translations[0]
            selected["tag_records"] = records
            selected["target_tag"] = tag
            selected["target_broad"] = broad
            return selected, "TATOEBA_DIRECT_PAIR_TARGET_ONCE_CONTEXTUAL_BROAD_POS_MATCH", review_records
        review_records.append({"sentence_id": entry.get("id", ""), "target_count": count,
                               "target_pos": tag, "target_broad_pos": broad,
                               "expected_broad_pos": expected_broad, "paired_urdu_count": len(translations),
                               "tag_records": records})
    if not candidates:
        return None, "NO_TATOEBA_DIRECT_URDU_PAIR_RETURNED", review_records
    return None, "TARGET_OR_POS_CONTEXT_REVIEW" if saw_any_exactly_once else "TARGET_ABSENT_OR_REPEATED_IN_SEARCH_RESULTS", review_records


class NllbTranslator:
    def __init__(self, config: dict[str, Any]):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import torch
        self.torch = torch
        model_path = ROOT / config["local_model_path"]
        if not config.get("local_files_only", True) or not model_path.is_dir():
            raise RuntimeError("Configured local NLLB model unavailable or local_files_only is false")
        self.model_name = config["model_name"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, use_fast=True)
        self.tokenizer.src_lang = config.get("source_language", "eng_Latn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path), local_files_only=True)
        self.model.eval()
        self.target_lang_id = self.tokenizer.convert_tokens_to_ids(config.get("target_language", "urd_Arab"))
        self.settings = {"do_sample": False, "num_beams": 1, "max_new_tokens": int(config.get("max_new_tokens", 128))}

    def translate(self, sentence: str) -> dict[str, Any]:
        encoded = self.tokenizer(sentence, return_tensors="pt")
        with self.torch.no_grad():
            output = self.model.generate(**encoded, forced_bos_token_id=self.target_lang_id, **self.settings)
        return {"text": self.tokenizer.batch_decode(output, skip_special_tokens=True)[0],
                "model_version": str(getattr(self.model.config, "_commit_hash", "local-cache")),
                "settings": json.dumps(self.settings, ensure_ascii=False, sort_keys=True)}


def find_urdu_candidate_span(sentence: str, candidate: str) -> list[tuple[str, int, int]]:
    """Conservative whitespace-token span lookup; does not infer translations."""
    candidate_nfc = unicodedata.normalize("NFC", candidate)
    chunks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", sentence)]
    return [chunk for chunk in chunks if unicodedata.normalize("NFC", chunk[0]).strip("،۔؛:!?\"'()[]{}") == candidate_nfc]


class HMMTagger:
    def __init__(self, config: dict[str, Any]):
        from src.phase52_open_hmm_adapter import UrduHmmAdapter
        self.adapter = UrduHmmAdapter(ROOT / config["training_data_path"]).load_once()
        self.tagset = sorted(self.adapter.tagset)

    def tag(self, sentence: str) -> list[dict[str, Any]]:
        return self.adapter.tag(sentence)


def evaluate_row(source: dict[str, str], context: dict[str, Any] | None,
                 selection_reason: str, english_records: list[dict[str, Any]],
                 translator: Any | None, tagger: Any | None, config: dict[str, Any],
                 retrieval_date: str, query_summary: dict[str, Any] | None = None,
                 aligner: Callable[[str, str, str], dict[str, Any]] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {k: "" for k in AUDIT_COLUMNS}
    for k in ("document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos", "nllb_selected_urdu_candidate"):
        row[k] = source.get(k, "")
    row["english_usas_tags"] = source.get("projected_english_usas_tags", "")
    row["phase55_resolution_status"] = source.get("phase55_resolution_status", "")
    row["tatoeba_retrieval_date_utc"] = retrieval_date
    row["english_contextual_pos_tagset"] = "NLTK averaged_perceptron_tagger_eng / Penn Treebank"
    if not context:
        row["phase6_status"] = "TATOEBA_ENGLISH_POS_CONTEXT_NOT_FOUND" if selection_reason == "NO_TATOEBA_DIRECT_URDU_PAIR_RETURNED" else "TATOEBA_ENGLISH_POS_CONTEXT_REVIEW"
        row["notes"] = selection_reason + ("; " + json.dumps(query_summary, ensure_ascii=False) if query_summary else "")
        return row
    tr = context["selected_translation"]
    row.update({
        "tatoeba_english_sentence_id": str(context.get("id", "")),
        "tatoeba_urdu_sentence_id": str(tr.get("id", "")),
        "tatoeba_english_sentence": context.get("text", ""),
        "tatoeba_urdu_paired_sentence": tr.get("text", ""),
        "tatoeba_english_license": context.get("license", ""), "tatoeba_english_owner": context.get("owner", ""),
        "tatoeba_urdu_license": tr.get("license", ""), "tatoeba_urdu_owner": tr.get("owner", ""),
        "english_contextual_pos_raw_output": json.dumps(context["tag_records"], ensure_ascii=False),
        "english_target_token_index": next((r["token_index"] for r in context["tag_records"] if r["token"].casefold() == source["english_lemma"].casefold()), ""),
        "english_contextual_pos": context["target_tag"], "english_contextual_broad_pos": context["target_broad"],
        "selection_reason": selection_reason,
    })
    if translator is None:
        row["phase6_status"] = "TATOEBA_ENGLISH_POS_CONTEXT_REVIEW"
        row["notes"] = "Context selected, but local NLLB translator is unavailable."
        return row
    translated = translator.translate(context["text"])
    row.update({"nllb_contextual_urdu_sentence": translated["text"], "nllb_model_name": translated.get("model_name", config["nllb"]["model_name"]),
                "nllb_model_version": translated.get("model_version", ""), "nllb_decoding_settings": translated.get("settings", ""),
                "nllb_translation_timestamp_utc": utc_now()})
    candidate = source["nllb_selected_urdu_candidate"]
    if aligner is not None:
        alignment = aligner(context["text"], translated["text"], candidate)
        row["alignment_method"] = alignment.get("method", "configured_external_aligner")
        row["raw_alignment_output"] = json.dumps(alignment.get("raw", alignment), ensure_ascii=False)
        row["aligned_urdu_span"] = alignment.get("span", "")
        row["alignment_confidence"] = alignment.get("confidence", "")
        row["alignment_review_reason"] = alignment.get("review_reason", "")
        if alignment.get("multiword"):
            row["phase6_status"] = "CONTEXTUAL_NLLB_MULTIWORD_TARGET"
    else:
        spans = find_urdu_candidate_span(translated["text"], candidate)
        row["alignment_method"] = "exact_NLLB_candidate_surface_scan_no_external_word_aligner"
        row["raw_alignment_output"] = json.dumps({"candidate": candidate, "matching_spans": spans,
                                                    "method": row["alignment_method"]}, ensure_ascii=False)
        row["alignment_confidence"] = "surface-exact-only"
        if len(spans) == 1:
            row["aligned_urdu_span"] = spans[0][0].strip("،۔؛:!?\"'()[]{}")
        elif not spans:
            row["alignment_review_reason"] = "Original isolated NLLB candidate absent; no configured word aligner to identify changed contextual span."
        else:
            row["alignment_review_reason"] = "Original isolated candidate appears multiple times; target alignment is ambiguous."
    spans = find_urdu_candidate_span(translated["text"], candidate)
    if tagger is None:
        row["phase6_status"] = "CONTEXTUAL_NLLB_HMM_RUNTIME_ERROR"
        row["notes"] = "Local Urdu HMM unavailable; full translated sentence could not be tagged."
        return row
    try:
        tagged = tagger.tag(translated["text"])
    except Exception as exc:
        row["phase6_status"] = "CONTEXTUAL_NLLB_HMM_RUNTIME_ERROR"
        row["notes"] = f"HMM exception: {type(exc).__name__}: {exc}"
        return row
    row["hmm_provider"] = config["hmm"]["provider_name"]
    row["hmm_tagset"] = "|".join(tagger.tagset)
    row["raw_urdu_hmm_output"] = json.dumps(tagged, ensure_ascii=False)
    if spans:
        aligned = row["aligned_urdu_span"]
        hit = [tok for tok in tagged if unicodedata.normalize("NFC", str(tok.get("surface", ""))).strip("،۔؛:!?\"'()[]{}") == unicodedata.normalize("NFC", aligned)]
        if len(hit) == 1:
            tag = hit[0]["tag"]
            row["aligned_urdu_hmm_pos"] = tag
            row["aligned_urdu_broad_pos"] = HMM_BROAD.get(tag, "")
    if row["phase6_status"] == "CONTEXTUAL_NLLB_MULTIWORD_TARGET":
        pass
    elif aligner is not None and row["aligned_urdu_span"] and row["aligned_urdu_span"] != candidate:
        row["phase6_status"] = "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT"
    elif not row["aligned_urdu_span"] or not row["aligned_urdu_hmm_pos"]:
        row["phase6_status"] = "CONTEXTUAL_NLLB_ALIGNMENT_REVIEW"
        if not row["alignment_review_reason"]:
            row["alignment_review_reason"] = "Exact candidate surface did not align to exactly one HMM token."
    elif row["aligned_urdu_broad_pos"] == "":
        row["phase6_status"] = "CONTEXTUAL_NLLB_HMM_TAGSET_REVIEW"
    elif row["aligned_urdu_span"].split():
        row["broad_pos_comparison"] = "COMPATIBLE" if row["aligned_urdu_broad_pos"] == source["english_broad_pos"] else "MISMATCH"
        # This phase accepts only exact isolated candidate match; the surface scan
        # is deliberately disclosed as low-confidence alignment evidence.
        row["phase6_status"] = "CONTEXTUAL_NLLB_POS_SUPPORTED" if row["broad_pos_comparison"] == "COMPATIBLE" else "CONTEXTUAL_NLLB_POS_MISMATCH"
        if row["phase6_status"] == "CONTEXTUAL_NLLB_POS_SUPPORTED":
            row["projected_english_usas_tags"] = source.get("projected_english_usas_tags", "")
    row["notes"] = "Tatoeba provides paired corpus context; NLLB output is contextual machine translation. Exact surface scan is not a semantic-equivalence claim."
    return row


def render_html(rows: list[dict[str, Any]]) -> str:
    groups = [
        ("Contextual NLLB POS-supported candidates", "CONTEXTUAL_NLLB_POS_SUPPORTED"),
        ("Contextual NLLB POS mismatches", "CONTEXTUAL_NLLB_POS_MISMATCH"),
        ("Changed Urdu candidate/span cases", "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT"),
        ("Multiword targets", "CONTEXTUAL_NLLB_MULTIWORD_TARGET"),
        ("Unavailable/review cases", "OTHER"),
    ]
    keys = ["Source ID", "English lemma / C7 POS", "Tatoeba English sentence", "English contextual POS",
            "Original NLLB Urdu candidate", "Contextual NLLB Urdu sentence", "Aligned Urdu span", "Urdu HMM POS",
            "Broad POS comparison", "Projected English USAS tags", "Phase 6 status"]
    def table(items: list[dict[str, Any]]) -> str:
        if not items: return "<p>No records.</p>"
        head = "".join(f"<th>{html.escape(k)}</th>" for k in keys)
        body = []
        for r in items:
            vals = [f"{r['document_id']}:{r['token_id']}", f"{r['english_lemma']} / {r['english_c7_pos']}", r["tatoeba_english_sentence"], r["english_contextual_pos"], r["nllb_selected_urdu_candidate"], r["nllb_contextual_urdu_sentence"], r["aligned_urdu_span"], r["aligned_urdu_hmm_pos"], r["broad_pos_comparison"], r["projected_english_usas_tags"], r["phase6_status"]]
            details = f"<details><summary>Raw POS and alignment output</summary><pre>{html.escape(r['english_contextual_pos_raw_output'])}\n{html.escape(r['raw_alignment_output'])}\n{html.escape(r['raw_urdu_hmm_output'])}</pre></details>"
            body.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in vals) + f"<td>{details}</td></tr>")
        return f"<div class='table-wrap'><table><thead><tr>{head}<th>Raw evidence</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    sections = []
    for title, status in groups:
        items = [r for r in rows if r["phase6_status"] == status] if status != "OTHER" else [r for r in rows if r["phase6_status"] not in {s for _, s in groups[:-1]}]
        sections.append(f"<section><h2>{html.escape(title)} ({len(items)})</h2>{table(items)}</section>")
    flow = "English C7 POS → Tatoeba English POS-matching sentence → NLLB full-sentence Urdu translation → English–Urdu alignment → Urdu HMM POS tagging → broad POS comparison → projected English USAS tags"
    return "<!doctype html><html lang='en'><meta charset='utf-8'><title>Phase 6 Tatoeba POS Context</title><link rel='stylesheet' href='assets/styles.css'><body><main class='page'><h1>Phase 6: Tatoeba POS-Context Validation</h1><p>" + html.escape(flow) + "</p><p>English USAS semantic labels are projected to Urdu translation candidates after POS compatibility checking. Phase 6 uses Tatoeba to provide external English POS-matching sentence context and uses NLLB for contextual Urdu translation.</p>" + "".join(sections) + "</main></body></html>"


def run(config_path: Path = CONFIG) -> list[dict[str, Any]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_rows = read_tsv(ROOT / config["phase54_audit_path"])
    phase55 = {(r["document_id"], r["token_id"]): r for r in read_tsv(ROOT / config["phase55_audit_path"])}
    sources = []
    for src in source_rows:
        if src.get("source_group") not in {"CONTENT", "FUNCTION"}:
            continue
        row = dict(src)
        p55 = phase55.get((src["document_id"], src["token_id"]), {})
        row["phase55_resolution_status"] = p55.get("phase55_resolution_status", "")
        sources.append(row)
    if len(sources) != int(config.get("expected_candidate_count", 33)):
        raise ValueError(f"Expected 33 single-token candidates, found {len(sources)}")
    nltk_data_path.insert(0, str(ROOT / config["english_pos_tagger"]["nltk_data_path"]))
    client = TatoebaClient(config["tatoeba"])
    try:
        translator = NllbTranslator(config["nllb"])
    except Exception as exc:
        translator = None
        nllb_error = f"{type(exc).__name__}: {exc}"
    else:
        nllb_error = ""
    try:
        tagger = HMMTagger(config["hmm"])
    except Exception as exc:
        tagger = None
        hmm_error = f"{type(exc).__name__}: {exc}"
    else:
        hmm_error = ""
    timestamp = utc_now()
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {"phase": "6", "retrieved_at_utc": timestamp, "api": client.base,
                                "policy": "Official Tatoeba API only; only matching API records cached; no full corpus.",
                                "english_pos_tagger": "NLTK 3.10 averaged_perceptron_tagger_eng / Penn Treebank",
                                "nllb_error": nllb_error, "hmm_error": hmm_error, "candidate_searches": []}
    smoke_ids = [("0000007", "240"), ("0000007", "260"), ("0000003", "020"),
                 ("0000007", "070"), ("0000003", "040"), ("0000007", "080")]
    order = {key: i for i, key in enumerate(smoke_ids)}
    sources.sort(key=lambda r: order.get((r["document_id"], r["token_id"]), len(order)))
    query_cache: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    for source in sources:
        target = source["english_lemma"]
        try:
            if target in query_cache:
                results, query_info = query_cache[target]
            else:
                results = client.search(target)
                query_info = dict(client.last_query)
                query_cache[target] = (results, query_info)
            context, reason, review_details = choose_context(results, target, source["english_broad_pos"])
        except Exception as exc:
            results, context, reason, review_details, query_info = [], None, f"TATOEBA_API_ERROR:{type(exc).__name__}:{exc}", [], {}
        row = evaluate_row(source, context, reason, [], translator, tagger, config, timestamp, query_info)
        if translator is None and context:
            row["notes"] += " NLLB blocker: " + nllb_error
        if tagger is None and context and translator:
            row["notes"] += " HMM blocker: " + hmm_error
        rows.append(row)
        manifest["candidate_searches"].append({"document_id": source["document_id"], "token_id": source["token_id"],
                                                "english_lemma": target, "query": query_info,
                                                "selection_reason": reason, "review_candidates": review_details})
        if context:
            pairs.append({"document_id": source["document_id"], "token_id": source["token_id"], "english_lemma": target,
                          "tatoeba_english_sentence_id": context.get("id", ""),
                          "tatoeba_urdu_sentence_id": context["selected_translation"].get("id", ""),
                          "english_sentence": context.get("text", ""), "urdu_sentence": context["selected_translation"].get("text", ""),
                          "english_license": context.get("license", ""), "english_owner": context.get("owner", ""),
                          "urdu_license": context["selected_translation"].get("license", ""),
                          "urdu_owner": context["selected_translation"].get("owner", ""),
                          "english_pos_raw": row["english_contextual_pos_raw_output"], "retrieved_at_utc": timestamp})
        time.sleep(float(config["tatoeba"].get("request_delay_seconds", 0.1)))
    outputs = config["outputs"]
    write_tsv(ROOT / outputs["selected_pairs_path"], pairs, PAIR_COLUMNS)
    p = ROOT / outputs["retrieval_manifest_path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_tsv(ROOT / outputs["audit_path"], rows, AUDIT_COLUMNS)
    write_tsv(ROOT / outputs["review_queue_path"], [r for r in rows if r["phase6_status"] != "CONTEXTUAL_NLLB_POS_SUPPORTED"], AUDIT_COLUMNS)
    counts = Counter(r["phase6_status"] for r in rows)
    report = ["# Phase 6 Tatoeba POS-Context Validation", "", f"Retrieval run: {timestamp}", "", 
              "English USAS semantic labels are projected to Urdu translation candidates after POS compatibility checking. Phase 6 uses Tatoeba to provide external English POS-matching sentence context and uses NLLB for contextual Urdu translation.", "",
              "| Measure | Count |", "| --- | ---: |", f"| Candidates | {len(rows)} |",
              f"| Tatoeba English POS-context coverage | {sum(bool(r['tatoeba_english_sentence_id']) for r in rows)} |",
              f"| NLLB contextual translation coverage | {sum(bool(r['nllb_contextual_urdu_sentence']) for r in rows)} |",
              f"| Exact original-candidate surface matches | {sum(r['aligned_urdu_span'] == r['nllb_selected_urdu_candidate'] for r in rows if r['aligned_urdu_span'])} |",
              f"| Changed candidate/span count | {counts['CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT']} |",
              f"| POS-supported | {counts['CONTEXTUAL_NLLB_POS_SUPPORTED']} |", f"| POS mismatches | {counts['CONTEXTUAL_NLLB_POS_MISMATCH']} |",
              f"| Review/unavailable | {len(rows)-counts['CONTEXTUAL_NLLB_POS_SUPPORTED']-counts['CONTEXTUAL_NLLB_POS_MISMATCH']} |", "", "## Status counts", ""]
    report += [f"- `{s}`: {counts[s]}" for s in sorted(STATUSES)]
    smoke_rows = [r for r in rows if (r["document_id"], r["token_id"]) in set(smoke_ids)]
    report += ["", "## Six-record smoke run", "", f"Targets: standards, Jain, will, like, release, browsing. Context matches: {sum(bool(r['tatoeba_english_sentence_id']) for r in smoke_rows)}; NLLB sentences: {sum(bool(r['nllb_contextual_urdu_sentence']) for r in smoke_rows)}.", "", "## Evidence boundaries", "", "Tatoeba sentences are naturally occurring corpus examples with direct paired Urdu translations. The contextual Urdu sentence in this audit is an NLLB translation of the selected Tatoeba English sentence, not the paired human Urdu sentence. No Qwen generation or semantic-sense filtering was used. Projected English USAS tags are not verified Urdu semantic tags.", "", f"English POS tagger: NLTK averaged_perceptron_tagger_eng; resource installed project-locally under `{config['english_pos_tagger']['nltk_data_path']}`.", "", f"NLLB load blocker (if any): `{nllb_error or 'none'}`", f"HMM load blocker (if any): `{hmm_error or 'none'}`", ""]
    (ROOT / outputs["report_path"]).write_text("\n".join(report), encoding="utf-8")
    page = ROOT / outputs["documentation_page_path"]
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(render_html(rows), encoding="utf-8")
    return rows


if __name__ == "__main__":
    results = run()
    print(json.dumps(dict(Counter(r["phase6_status"] for r in results)), ensure_ascii=False, sort_keys=True))
