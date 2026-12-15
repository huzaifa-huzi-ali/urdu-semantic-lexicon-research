"""Apply the existing final contextual engine to the remaining 15 source records.

This is a versioned expansion of the final engine, not a new research phase.
The previous 33 evidence rows are copied byte-for-byte at field level into the
combined audit; only the 15 records absent from that run are model-processed.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.lexicon_projection import broad_pos, read_english_records
from src import final_contextual_single_urdu_lemma_pipeline as base
from src import final_contextual_single_urdu_lemma_pipeline_v2 as v2

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/final_contextual_single_urdu_lemma_all48_config.json"
SUPPORTED = base.SUPPORTED
MWE_RETAINED = "CONTEXTUAL_URDU_MWE_RETAINED"
EXPANSION_COLUMNS = [
    "run_scope", "source_input_policy", "c7_broad_mapping_basis",
    "mwe_token_level_analysis", "final_partition", "final_partition_reason",
    "pre_reconciliation_status", "reconciliation_rule", "supported_subcategory",
    "operational_urdu_surface", "operational_udpipe_token_indices",
    "operational_udpipe_lemma", "operational_udpipe_upos", "operational_urdu_broad_pos",
    "operational_token_level_analysis", "urdu_zero_realisation",
]
ZERO_REALISATION = "URDU_ZERO_REALISATION_FUNCTION_WORD"
THE_SOURCE_IDS = {"0000003:150", "0000007:010", "0000007:090", "0000007:190", "0000007:220"}


def read_tsv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader), list(reader.fieldnames or [])


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def source_rows(path: Path, c7_extension: dict[str, str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for record in read_english_records(path):
        mapped = c7_extension.get(record.c7_pos, broad_pos(record.c7_pos))
        rows.append({
            "source_id": f"{record.document_id}:{record.token_id}",
            "document_id": record.document_id,
            "token_id": record.token_id,
            "english_lemma": record.lemma,
            "english_c7_pos": record.c7_pos,
            "english_broad_pos": mapped,
            "english_usas_tags": " ".join(record.usas_tags),
        })
    return rows


def validate_scope(all_sources: list[dict[str, str]], prior: list[dict[str, str]], contexts: dict[str, Any]) -> list[dict[str, str]]:
    if len(all_sources) != 48 or len({r["source_id"] for r in all_sources}) != 48:
        raise ValueError("Original English source must contain exactly 48 unique source records")
    prior_ids = {r["source_id"] for r in prior}
    missing = [r for r in all_sources if r["source_id"] not in prior_ids]
    missing_ids = {r["source_id"] for r in missing}
    if len(prior_ids) != 33 or len(missing) != 15:
        raise ValueError(f"Expected 33 prior and 15 remaining records; found {len(prior_ids)} and {len(missing)}")
    if missing_ids != set(contexts):
        raise ValueError(f"Context/source mismatch: missing={sorted(missing_ids ^ set(contexts))}")
    return missing


def token_level_for_span(row: dict[str, Any]) -> list[dict[str, Any]]:
    tokens = json.loads(row.get("udpipe_tokens_json") or "[]")
    aligned = {int(i) for i in json.loads(row.get("aligned_urdu_token_indices") or "[]")}
    return [token for token in tokens if int(token.get("index", -1)) in aligned]


def _alignment_has_overlap(row: dict[str, Any]) -> bool:
    links = json.loads(row.get("raw_simalign_links") or "{}")
    method = row.get("simalign_method", "mwmf")
    target_index = int(row.get("english_target_token_index") or -1)
    target_urdu = {int(pair[1]) for pair in links.get(method, []) if int(pair[0]) == target_index}
    return any(int(pair[1]) in target_urdu and int(pair[0]) != target_index for pair in links.get(method, []))


def _promote_constrained_adposition(row: dict[str, Any]) -> bool:
    """Use the documented case-marker fallback when direct alignment hit its noun."""
    if row.get("english_broad_pos") != "ADP" or row.get("observed_udpipe_upos") in {"ADP", ""}:
        return False
    tokens = json.loads(row.get("udpipe_tokens_json") or "[]")
    selected_index = int(row.get("selected_urdu_target_token_index") or -1)
    if selected_index < 0 or selected_index >= len(tokens) or tokens[selected_index].get("upos") not in {"NOUN", "PROPN"}:
        return False
    complement = tokens[selected_index]
    attached = [t for t in tokens if t.get("upos") == "ADP" and t.get("deprel") == "case" and t.get("head") == complement.get("id")]
    if len(attached) != 1:
        return False
    token = attached[0]
    row.update({
        "alignment_origin": "FUNCTION_WORD_CONSTRAINED_ALIGNMENT",
        "recorded_alignment_link": json.dumps({
            "origin": "FUNCTION_WORD_CONSTRAINED_ALIGNMENT",
            "not_simalign_target_alignment": True,
            "raw_simalign_target_surface": row.get("contextual_aligned_urdu_surface", ""),
            "aligned_complement_token": complement,
            "dependency_selected_adposition": token,
        }, ensure_ascii=False),
        "selected_urdu_target_token_index": token["index"],
        "selected_urdu_target_surface": token["form"],
        "aligned_udpipe_token_indices": json.dumps([token["index"]]),
        "observed_udpipe_surface": token["form"],
        "observed_udpipe_lemma": token["lemma"],
        "observed_udpipe_upos": token["upos"],
        "observed_urdu_broad_pos": base.UD_BROAD.get(token["upos"], ""),
        "broad_pos_comparison": "COMPATIBLE",
        "projected_english_usas_tags": row.get("english_usas_tags", ""),
        "final_status": SUPPORTED,
        "compatibility_class": "ENGLISH_ADPOSITION_TO_DEPENDENCY_LINKED_URDU_ADP",
        "support_class": "FUNCTION_WORD_CONSTRAINED_ALIGNMENT_SUPPORT",
        "notes": f"{base.HOSTED_EVIDENCE}; FUNCTION_WORD_CONSTRAINED_ALIGNMENT_SUPPORT",
    })
    return True


def _promote_dependency_compound_mwe(row: dict[str, Any]) -> bool:
    """Retain an aligned lexical noun plus its dependency-bound Urdu light verb."""
    if row.get("english_broad_pos") != "VERB":
        return False
    tokens = json.loads(row.get("udpipe_tokens_json") or "[]")
    selected_index = int(row.get("selected_urdu_target_token_index") or -1)
    if selected_index < 0 or selected_index >= len(tokens):
        return False
    lexical = tokens[selected_index]
    if lexical.get("upos") != "NOUN" or lexical.get("deprel") != "compound":
        return False
    try:
        head_index = int(lexical.get("head", "0")) - 1
    except ValueError:
        return False
    if head_index < 0 or head_index >= len(tokens) or tokens[head_index].get("upos") != "VERB":
        return False
    lo, hi = sorted((selected_index, head_index))
    if hi - lo != 1:
        return False
    analysis = tokens[lo:hi + 1]
    row.update({
        "contextual_aligned_urdu_surface": " ".join(t["form"] for t in analysis),
        "aligned_urdu_token_indices": json.dumps([lo, hi]),
        "alignment_origin": "SIMALIGN_LEXICAL_TOKEN_PLUS_UDPIPE_COMPOUND",
        "final_status": MWE_RETAINED,
        "mwe_token_level_analysis": json.dumps(analysis, ensure_ascii=False),
        "notes": "SimAlign selected the lexical nominal component; UDPipe dependency analysis links it to the adjacent Urdu light verb. The phrase is retained without a phrase-level POS.",
    })
    return True


def finalize_new_row(row: dict[str, Any]) -> dict[str, Any]:
    row.update({
        "run_scope": "REMAINING_15_ORIGINAL_SOURCE_RECORDS",
        "source_input_policy": "ORIGINAL_ENGLISH_SOURCE_FIELDS_ONLY",
        "c7_broad_mapping_basis": "VDD_TO_VERB_EXTENSION" if row["english_c7_pos"] == "VDD" else "EXISTING_C7_BROAD_RULE",
        "mwe_token_level_analysis": "",
    })
    if row.get("alignment_origin") == "SIMALIGN_LEXICAL_TOKEN_PLUS_UDPIPE_COMPOUND" and row.get("english_broad_pos") != "VERB":
        row.update({
            "contextual_aligned_urdu_surface": row.get("selected_urdu_target_surface", ""),
            "aligned_urdu_token_indices": json.dumps([int(row["selected_urdu_target_token_index"])]),
            "alignment_origin": "SIMALIGN_DIRECT",
            "final_status": "CONTEXTUAL_UDPIPE_POS_MISMATCH",
            "notes": "The aligned Urdu token is not broad-POS compatible; no MWE was inferred from an unrelated dependency construction.",
        })
    if row.get("alignment_origin") == "SIMALIGN_MULTIWORD" and _alignment_has_overlap(row):
        row["final_status"] = "SIMALIGN_UNAVAILABLE_OR_AMBIGUOUS"
        row["final_partition"] = "FINAL_CONTEXTUAL_REVIEW_INVALID"
        row["final_partition_reason"] = "The multi-token target alignment overlaps an Urdu token also linked to another English source token; it is alignment review evidence, not an accepted Urdu MWE."
        return row
    _promote_constrained_adposition(row)
    _promote_dependency_compound_mwe(row)
    if row.get("final_status") == "CONTEXTUAL_URDU_MWE_REVIEW":
        if _alignment_has_overlap(row):
            row["final_status"] = "SIMALIGN_UNAVAILABLE_OR_AMBIGUOUS"
            row["final_partition"] = "FINAL_CONTEXTUAL_REVIEW_INVALID"
            row["final_partition_reason"] = "The multi-token target alignment overlaps an Urdu token also linked to another English source token; it is alignment review evidence, not an accepted Urdu MWE."
            return row
        analysis = token_level_for_span(row)
        lexical = [t for t in analysis if t.get("upos") not in {"PUNCT", "SYM", "X"}]
        if len(lexical) >= 2:
            row["final_status"] = MWE_RETAINED
            row["mwe_token_level_analysis"] = json.dumps(analysis, ensure_ascii=False)
            row["final_partition"] = "RETAINED_URDU_MWE_RESOURCE"
            row["final_partition_reason"] = "SimAlign linked the English target to two or more lexical Urdu tokens in the contextual NLLB sentence; token-level UDPipe analysis is preserved and no phrase-level POS was assigned."
            return row
    if row.get("final_status") == MWE_RETAINED:
        row["final_partition"] = "RETAINED_URDU_MWE_RESOURCE"
        row["final_partition_reason"] = row.get("notes", "")
        return row
    if row.get("final_status") == SUPPORTED:
        row["final_partition"] = "SUPPORTED_SINGLE_TOKEN_URDU_LEXICON"
        row["final_partition_reason"] = "One integrity-checked aligned Urdu token has a UDPipe lemma and broad POS compatible with the English C7 broad category."
    else:
        row["final_partition"] = "FINAL_CONTEXTUAL_REVIEW_INVALID"
        row["final_partition_reason"] = row.get("notes", "") or row.get("final_status", "")
    return row


def _token_by_form(tokens: list[dict[str, Any]], form: str, *, lemma: str = "", upos: str = "") -> dict[str, Any] | None:
    matches = [t for t in tokens if t.get("form") == form and (not lemma or t.get("lemma") == lemma) and (not upos or t.get("upos") == upos)]
    return matches[0] if len(matches) == 1 else None


def apply_final_reconciliation(row: dict[str, Any]) -> dict[str, Any]:
    """Apply the user-approved evidence rules without changing stored raw fields."""
    row.setdefault("pre_reconciliation_status", row.get("final_status", ""))
    row.setdefault("reconciliation_rule", "")
    row.setdefault("supported_subcategory", "")
    row.setdefault("operational_urdu_surface", row.get("observed_udpipe_surface", ""))
    row.setdefault("operational_udpipe_token_indices", row.get("aligned_udpipe_token_indices", ""))
    row.setdefault("operational_udpipe_lemma", row.get("observed_udpipe_lemma", ""))
    row.setdefault("operational_udpipe_upos", row.get("observed_udpipe_upos", ""))
    row.setdefault("operational_urdu_broad_pos", row.get("observed_urdu_broad_pos", ""))
    row.setdefault("operational_token_level_analysis", "")
    row.setdefault("urdu_zero_realisation", "")
    sid = row["source_id"]
    tokens = json.loads(row.get("udpipe_tokens_json") or "[]")

    if sid in {"0000003:070", "0000007:020"}:
        selected = _token_by_form(tokens, row["english_lemma"])
        if not selected or selected.get("upos") not in {"NOUN", "PROPN"} or selected.get("deprel") not in {"nsubj", "obj", "iobj", "obl"}:
            raise ValueError(f"{sid}: acronym nominal compatibility prerequisites are not proven")
        row.update({
            "reconciliation_rule": "ACRONYM_NOMINAL_COMPATIBILITY",
            "supported_subcategory": "ACRONYM_NOMINAL_COMPATIBILITY",
            "operational_urdu_surface": selected["form"],
            "operational_udpipe_token_indices": json.dumps([selected["index"]]),
            "operational_udpipe_lemma": selected["lemma"],
            "operational_udpipe_upos": selected["upos"],
            "operational_urdu_broad_pos": base.UD_BROAD.get(selected["upos"], ""),
            "broad_pos_comparison": "COMPATIBLE_BY_ACRONYM_NOMINAL_RULE",
            "projected_english_usas_tags": row["english_usas_tags"],
            "final_status": SUPPORTED,
            "final_partition": "SUPPORTED_SINGLE_TOKEN_URDU_LEXICON",
            "final_partition_reason": "The exact technical acronym AI is retained as a nominal nsubj/obj and UDPipe assigns NOUN or PROPN. This source-specific acronym rule is not generalized to ordinary nouns or names.",
            "compatibility_class": "ACRONYM_NOMINAL_COMPATIBILITY",
            "support_class": "ACRONYM_NOMINAL_COMPATIBILITY",
        })
        return row

    if sid in THE_SOURCE_IDS:
        row.update({
            "reconciliation_rule": ZERO_REALISATION,
            "urdu_zero_realisation": "∅",
            "operational_urdu_surface": "∅",
            "operational_udpipe_token_indices": "[]",
            "operational_udpipe_lemma": "",
            "operational_udpipe_upos": "",
            "operational_urdu_broad_pos": "",
            "broad_pos_comparison": "NOT_APPLICABLE_ZERO_REALISATION",
            "projected_english_usas_tags": "",
            "final_status": ZERO_REALISATION,
            "final_partition": "URDU_ZERO_REALISATION_FUNCTION_WORDS",
            "final_partition_reason": "The contextual Urdu translation expresses definiteness without a standalone definite-article token. The nearby SimAlign-linked noun is preserved as raw alignment evidence but is not accepted as the Urdu target.",
        })
        return row

    if sid == "0000003:170":
        noun = _token_by_form(tokens, "تصدیق", upos="NOUN")
        verb = _token_by_form(tokens, "کی", lemma="کرنا", upos="VERB")
        if not noun or not verb or noun.get("deprel") != "compound" or noun.get("head") != verb.get("id"):
            raise ValueError(f"{sid}: تصدیق کرنا compound predicate is not proven by stored UDPipe evidence")
        analysis = [noun, verb]
        row.update({
            "reconciliation_rule": "UDPIPE_COMPOUND_PREDICATE_REEXTRACTION",
            "operational_urdu_surface": "تصدیق کی",
            "operational_udpipe_token_indices": json.dumps([noun["index"], verb["index"]]),
            "operational_udpipe_lemma": "تصدیق کرنا",
            "operational_udpipe_upos": "",
            "operational_urdu_broad_pos": "",
            "operational_token_level_analysis": json.dumps(analysis, ensure_ascii=False),
            "mwe_token_level_analysis": json.dumps(analysis, ensure_ascii=False),
            "broad_pos_comparison": "NOT_APPLICABLE_MWE_TOKEN_LEVEL_ANALYSIS",
            "projected_english_usas_tags": row["english_usas_tags"],
            "final_status": MWE_RETAINED,
            "final_partition": "RETAINED_URDU_MWE_RESOURCE",
            "final_partition_reason": "Stored UDPipe dependencies prove تصدیق as a nominal compound of finite VERB کی (lemma کرنا). The canonical MWE is تصدیق کرنا; no phrase-level POS is assigned.",
        })
        return row

    if sid == "0000007:040":
        first = _token_by_form(tokens, "کون")
        second = _token_by_form(tokens, "سی")
        if not first or not second or int(second["index"]) != int(first["index"]) + 1:
            raise ValueError(f"{sid}: کون سی is not proven as a contiguous stored phrase")
        analysis = [first, second]
        row.update({
            "reconciliation_rule": "FUNCTION_EXPRESSION_MWE_WITH_ALIGNMENT_LIMITATION",
            "operational_urdu_surface": "کون سی",
            "operational_udpipe_token_indices": json.dumps([first["index"], second["index"]]),
            "operational_udpipe_lemma": "کون سی",
            "operational_udpipe_upos": "",
            "operational_urdu_broad_pos": "",
            "operational_token_level_analysis": json.dumps(analysis, ensure_ascii=False),
            "mwe_token_level_analysis": json.dumps(analysis, ensure_ascii=False),
            "broad_pos_comparison": "NOT_APPLICABLE_MWE_TOKEN_LEVEL_ANALYSIS",
            "projected_english_usas_tags": row["english_usas_tags"],
            "final_status": MWE_RETAINED,
            "final_partition": "RETAINED_URDU_MWE_RESOURCE",
            "final_partition_reason": "The contextual function expression کون سی is retained as an MWE. Raw SimAlign links remain preserved and show that the broader alignment overlaps the English noun complement; no phrase-level POS is assigned.",
        })
        return row

    if sid == "0000007:160":
        verb = _token_by_form(tokens, "کیں", lemma="کرنا", upos="VERB")
        roots = [t for t in tokens if t.get("upos") == "VERB" and t.get("deprel") == "root"]
        if verb and roots == [verb]:
            row.update({
                "reconciliation_rule": "TARGETED_FINITE_PREDICATE_REEXTRACTION",
                "supported_subcategory": "TARGETED_FINITE_PREDICATE_REEXTRACTION",
                "operational_urdu_surface": verb["form"],
                "operational_udpipe_token_indices": json.dumps([verb["index"]]),
                "operational_udpipe_lemma": verb["lemma"],
                "operational_udpipe_upos": verb["upos"],
                "operational_urdu_broad_pos": "VERB",
                "broad_pos_comparison": "COMPATIBLE_AFTER_TARGETED_PREDICATE_REEXTRACTION",
                "projected_english_usas_tags": row["english_usas_tags"],
                "final_status": SUPPORTED,
                "final_partition": "SUPPORTED_SINGLE_TOKEN_URDU_LEXICON",
                "final_partition_reason": "The stored UDPipe parse contains exactly one finite root VERB, کیں, with canonical lemma کرنا. The erroneous raw SimAlign target نے remains preserved but is not used operationally.",
                "compatibility_class": "TARGETED_FINITE_PREDICATE_REEXTRACTION",
                "support_class": "TARGETED_FINITE_PREDICATE_REEXTRACTION",
            })
        else:
            row.update({
                "reconciliation_rule": "TARGETED_FINITE_PREDICATE_REEXTRACTION_NOT_PROVEN",
                "final_status": "SIMALIGN_UNAVAILABLE_OR_AMBIGUOUS",
                "final_partition": "FINAL_CONTEXTUAL_REVIEW_INVALID",
                "final_partition_reason": "A unique finite Urdu predicate with lemma کرنا could not be proven from stored evidence.",
            })
        return row
    if row.get("final_partition") == "RETAINED_URDU_MWE_RESOURCE":
        row.update({
            "operational_urdu_surface": row.get("contextual_aligned_urdu_surface", ""),
            "operational_udpipe_token_indices": row.get("aligned_urdu_token_indices", ""),
            "operational_udpipe_lemma": "",
            "operational_udpipe_upos": "",
            "operational_urdu_broad_pos": "",
            "operational_token_level_analysis": row.get("mwe_token_level_analysis", ""),
        })
    return row


def strict_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": row["source_id"], "document_id": row["document_id"], "token_id": row["token_id"],
        "english_lemma": row["english_lemma"], "english_c7_pos": row["english_c7_pos"],
        "english_broad_pos": row["english_broad_pos"], "english_usas_tags": row["english_usas_tags"],
        "selected_external_english_sentence": row.get("selected_external_english_sentence", ""),
        "nllb_urdu_sentence": row.get("nllb_urdu_sentence", ""),
        "urdu_contextual_surface": row.get("operational_urdu_surface") or row.get("observed_udpipe_surface", ""),
        "udpipe_raw_lemma": row.get("operational_udpipe_lemma") or row.get("observed_udpipe_lemma", ""),
        "canonical_urdu_lemma": row.get("operational_udpipe_lemma") or row.get("observed_udpipe_lemma", ""),
        "canonicalization_basis": row.get("reconciliation_rule") or "UDPIPE_RAW_LEMMA_UNCHANGED",
        "udpipe_upos": row.get("operational_udpipe_upos") or row.get("observed_udpipe_upos", ""),
        "urdu_broad_pos": row.get("operational_urdu_broad_pos") or row.get("observed_urdu_broad_pos", ""),
        "projected_english_usas_tags": row.get("projected_english_usas_tags", ""),
        "evidence_type": row.get("udpipe_evidence_type", ""), "evidence_status": row.get("final_status", ""),
        "alignment_origin": row.get("alignment_origin", ""), "compatibility_class": row.get("compatibility_class", ""),
        "support_class": row.get("support_class", ""),
        "supported_subcategory": row.get("supported_subcategory", ""),
    }


def mwe_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": row["source_id"], "document_id": row["document_id"], "token_id": row["token_id"],
        "english_lemma": row["english_lemma"], "english_c7_pos": row["english_c7_pos"],
        "english_broad_pos": row["english_broad_pos"], "english_usas_tags": row["english_usas_tags"],
        "selected_external_english_sentence": row.get("selected_external_english_sentence", ""),
        "nllb_urdu_sentence": row.get("nllb_urdu_sentence", ""),
        "contextual_urdu_mwe": row.get("operational_urdu_surface") or row.get("contextual_aligned_urdu_surface", ""),
        "udpipe_token_level_analysis": row.get("operational_token_level_analysis") or row.get("mwe_token_level_analysis", ""),
        "status": row.get("final_status", ""), "notes": row.get("final_partition_reason", ""),
    }


def zero_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": row["source_id"], "document_id": row["document_id"], "token_id": row["token_id"],
        "english_lemma": row["english_lemma"], "english_c7_pos": row["english_c7_pos"],
        "english_broad_pos": row["english_broad_pos"], "english_usas_tags": row["english_usas_tags"],
        "selected_external_english_sentence": row.get("selected_external_english_sentence", ""),
        "nllb_urdu_sentence": row.get("nllb_urdu_sentence", ""),
        "urdu_realisation": "∅", "status": ZERO_REALISATION,
        "reason": row.get("final_partition_reason", ""),
        "raw_simalign_links": row.get("raw_simalign_links", ""),
        "raw_udpipe_conllu": row.get("udpipe_raw_conllu", ""),
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    config_path: Path = CONFIG, *, translator: Any = None, aligner: Any = None,
    udpipe: Any = None, reuse_existing_expansion: bool = False,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base_config = json.loads((ROOT / config["base_config"]).read_text(encoding="utf-8"))
    correction = json.loads((ROOT / config["correction_config"]).read_text(encoding="utf-8"))
    prior_path = ROOT / config["prior_33_audit"]
    prior_rows, prior_columns = read_tsv(prior_path)
    sources = source_rows(ROOT / config["original_english_source"], config["c7_broad_pos_extension"])
    remaining = validate_scope(sources, prior_rows, config["contexts"])
    timestamp = base.utc_now()
    expansion_path = ROOT / config["outputs"]["expansion_audit"]
    if reuse_existing_expansion:
        new_rows, _ = read_tsv(expansion_path)
        if {r["source_id"] for r in new_rows} != {r["source_id"] for r in remaining}:
            raise ValueError("Existing expansion audit does not contain the exact remaining-15 source universe")
        new_rows = [apply_final_reconciliation(finalize_new_row(row)) for row in new_rows]
        timestamp = new_rows[0].get("external_context_retrieved_at_utc", timestamp)
    else:
        translator = translator or base.NllbTranslator(base_config["nllb"])
        aligner = aligner or base.SimAlignAdapter(base_config["simalign"])
        udpipe = udpipe or v2.UDPipeHostedParserClient(base_config["udpipe"])
        new_rows = []
        for source in remaining:
            context = config["contexts"][source["source_id"]]
            row = v2.evaluate_context(source, None, context, translator, aligner, udpipe, base_config, correction, timestamp)
            new_rows.append(apply_final_reconciliation(finalize_new_row(row)))
    columns = prior_columns + [c for c in EXPANSION_COLUMNS if c not in prior_columns]
    for row in new_rows:
        for column in columns:
            row.setdefault(column, "")
    old_rows = [dict(r) for r in prior_rows]
    for row in old_rows:
        row.setdefault("run_scope", "PRIOR_COMPLETED_33_PRESERVED")
        row.setdefault("source_input_policy", "PRESERVED_PRIOR_FINAL_ENGINE_EVIDENCE")
        row.setdefault("c7_broad_mapping_basis", "")
        row.setdefault("mwe_token_level_analysis", "")
        if row.get("final_status") == SUPPORTED:
            row["final_partition"] = "SUPPORTED_SINGLE_TOKEN_URDU_LEXICON"
        elif row.get("source_id") in {"0000007:080", "0000007:070", "0000003:110"}:
            row["final_partition"] = "RETAINED_URDU_MWE_RESOURCE"
        else:
            row["final_partition"] = "FINAL_CONTEXTUAL_REVIEW_INVALID"
        row.setdefault("final_partition_reason", "Preserved prior final-engine partition.")
    combined = old_rows + new_rows
    if len(combined) != 48 or len({r["source_id"] for r in combined}) != 48:
        raise AssertionError("Combined all-48 audit must account for each source exactly once")
    outputs = {k: ROOT / v for k, v in config["outputs"].items() if k != "html_report"}
    write_tsv(outputs["expansion_audit"], new_rows, columns)
    write_tsv(outputs["all48_audit"], combined, columns)
    review = [r for r in combined if r["final_partition"] == "FINAL_CONTEXTUAL_REVIEW_INVALID"]
    write_tsv(outputs["review_queue"], review, columns)
    old_lexicon, lex_cols = read_tsv(ROOT / config["prior_33_lexicon"])
    new_lexicon = [strict_row(r) for r in new_rows if r["final_partition"] == "SUPPORTED_SINGLE_TOKEN_URDU_LEXICON"]
    all_lex_cols = lex_cols + [c for c in (list(new_lexicon[0]) if new_lexicon else []) if c not in lex_cols]
    write_tsv(outputs["strict_lexicon"], old_lexicon + new_lexicon, all_lex_cols)
    old_mwes, mwe_cols = read_tsv(ROOT / config["prior_33_mwe_resource"])
    new_mwes = [mwe_row(r) for r in new_rows if r["final_partition"] == "RETAINED_URDU_MWE_RESOURCE"]
    all_mwe_cols = mwe_cols + [c for c in (list(new_mwes[0]) if new_mwes else []) if c not in mwe_cols]
    write_tsv(outputs["mwe_resource"], old_mwes + new_mwes, all_mwe_cols)
    zero_rows = [zero_row(r) for r in new_rows if r["final_partition"] == "URDU_ZERO_REALISATION_FUNCTION_WORDS"]
    zero_columns = list(zero_rows[0]) if zero_rows else [
        "source_id", "document_id", "token_id", "english_lemma", "english_c7_pos",
        "english_broad_pos", "english_usas_tags", "selected_external_english_sentence",
        "nllb_urdu_sentence", "urdu_realisation", "status", "reason",
        "raw_simalign_links", "raw_udpipe_conllu",
    ]
    write_tsv(outputs["zero_realisation_resource"], zero_rows, zero_columns)
    counts = Counter(r["final_partition"] for r in combined)
    manifest = {
        "schema": config["schema"], "run_timestamp_utc": timestamp,
        "original_source_records": 48, "preserved_prior_records": 33, "newly_processed_records": 15,
        "partition_counts": dict(sorted(counts.items())),
        "remaining_source_ids": [r["source_id"] for r in remaining],
        "input_policy": "Only original English source identity, lemma, C7 POS, and USAS tags were supplied to the 15-record run.",
        "prior_33_audit_sha256_before_run": sha256(prior_path),
        "models": {"nllb": base_config["nllb"], "simalign": base_config["simalign"], "udpipe": base_config["udpipe"]},
    }
    outputs["run_manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["run_manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"new_rows": new_rows, "combined": combined, "counts": dict(counts), "manifest": manifest}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconcile-existing", action="store_true", help="Repartition the stored 15-row evidence without rerunning models")
    args = parser.parse_args()
    result = run(reuse_existing_expansion=args.reconcile_existing)
    print(json.dumps({"processed": len(result["new_rows"]), "all_records": len(result["combined"]), "partition_counts": result["counts"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
