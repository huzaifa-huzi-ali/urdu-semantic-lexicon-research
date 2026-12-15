from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from src.final_contextual_single_urdu_lemma_all48 import validate_scope, source_rows

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/final_contextual_single_urdu_lemma_all48_config.json"
EXPANSION = ROOT / "data/experiments/final_contextual_single_urdu_lemma_remaining15_audit.tsv"
ALL48 = ROOT / "data/experiments/final_contextual_single_urdu_lemma_all48_audit.tsv"
PRIOR = ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_2_audit.tsv"
HTML = ROOT / "outputs/reports/final_contextual_single_urdu_lemma_report_v2_1.html"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_remaining_source_universe_is_derived_from_original_48() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    sources = source_rows(ROOT / config["original_english_source"], config["c7_broad_pos_extension"])
    remaining = validate_scope(sources, read_tsv(PRIOR), config["contexts"])
    assert len(remaining) == 15
    assert {r["source_id"] for r in remaining} == set(config["contexts"])
    assert all(r["english_lemma"] and r["english_c7_pos"] and r["english_usas_tags"] for r in remaining)


def test_every_new_record_has_complete_new_engine_evidence_and_one_partition() -> None:
    rows = read_tsv(EXPANSION)
    assert len(rows) == len({r["source_id"] for r in rows}) == 15
    required = (
        "selected_external_english_sentence", "external_context_id", "english_target_pos",
        "nllb_urdu_sentence", "raw_simalign_links", "udpipe_raw_conllu",
        "udpipe_tokens_json", "final_partition", "final_partition_reason",
    )
    assert all(all(row[field] for field in required) for row in rows)
    assert all(row["source_input_policy"] == "ORIGINAL_ENGLISH_SOURCE_FIELDS_ONLY" for row in rows)
    assert all(not row.get("historical_prior_row_json") and not row.get("historical_phase61_evidence_json") for row in rows)
    assert Counter(r["final_partition"] for r in rows) == {
        "SUPPORTED_SINGLE_TOKEN_URDU_LEXICON": 7,
        "RETAINED_URDU_MWE_RESOURCE": 3,
        "URDU_ZERO_REALISATION_FUNCTION_WORDS": 5,
    }


def test_all48_is_mutually_exclusive_and_preserves_prior_33_fields() -> None:
    prior = read_tsv(PRIOR)
    combined = read_tsv(ALL48)
    assert len(combined) == len({r["source_id"] for r in combined}) == 48
    assert Counter(r["final_partition"] for r in combined) == {
        "SUPPORTED_SINGLE_TOKEN_URDU_LEXICON": 37,
        "RETAINED_URDU_MWE_RESOURCE": 6,
        "URDU_ZERO_REALISATION_FUNCTION_WORDS": 5,
    }
    by_id = {r["source_id"]: r for r in combined}
    for old in prior:
        assert all(by_id[old["source_id"]][column] == value for column, value in old.items())


def test_mwes_are_token_level_and_not_assigned_one_phrase_pos() -> None:
    rows = read_tsv(EXPANSION)
    by_id = {r["source_id"]: r for r in rows}
    expected = {
        "0000007:120": ("استعمال کر", ["NOUN", "VERB"]),
        "0000003:170": ("تصدیق کی", ["NOUN", "VERB"]),
        "0000007:040": ("کون سی", ["PRON", "PART"]),
    }
    for source_id, (surface, upos) in expected.items():
        row = by_id[source_id]
        assert row["final_partition"] == "RETAINED_URDU_MWE_RESOURCE"
        assert row["operational_urdu_surface"] == surface
        tokens = json.loads(row["operational_token_level_analysis"] or row["mwe_token_level_analysis"])
        assert [token["upos"] for token in tokens] == upos
        assert "phrase-level POS" in row["final_partition_reason"]


def test_acronym_zero_realisation_and_did_rules_are_evidence_constrained() -> None:
    rows = {r["source_id"]: r for r in read_tsv(EXPANSION)}
    for source_id in ("0000003:070", "0000007:020"):
        row = rows[source_id]
        assert row["supported_subcategory"] == "ACRONYM_NOMINAL_COMPATIBILITY"
        assert row["operational_urdu_surface"] == row["english_lemma"] == "AI"
        assert row["operational_udpipe_upos"] == "PROPN"
        token = json.loads(row["udpipe_tokens_json"])[0]
        assert token["deprel"] in {"nsubj", "obj"}
    zero_ids = {"0000003:150", "0000007:010", "0000007:090", "0000007:190", "0000007:220"}
    for source_id in zero_ids:
        row = rows[source_id]
        assert row["final_partition"] == "URDU_ZERO_REALISATION_FUNCTION_WORDS"
        assert row["operational_urdu_surface"] == "∅"
        assert row["observed_udpipe_surface"] != "∅"  # wrong nearby raw alignment is preserved, not accepted
    did = rows["0000007:160"]
    assert did["operational_urdu_surface"] == "کیں"
    assert did["operational_udpipe_lemma"] == "کرنا"
    assert did["operational_udpipe_upos"] == "VERB"
    assert did["observed_udpipe_surface"] == "نے"  # raw SimAlign selection remains auditable


def test_html_accounts_for_each_source_once_in_three_visible_tables() -> None:
    page = HTML.read_text(encoding="utf-8")
    ids: list[str] = []
    for table_id in ("supported-lexicon", "retained-mwes", "zero-realisation", "contextual-review"):
        table = page[page.index(f'<table id="{table_id}"'):]
        table = table[:table.index("</table>")]
        ids.extend(re.findall(r'<tr[^>]*><td>(\d{7}:\d{3})</td>', table))
    assert len(ids) == len(set(ids)) == 48
    assert "37</strong>Supported single-token Urdu lemmas" in page
    assert "6</strong>Retained Urdu MWEs" in page
    assert "5</strong>Zero-realisation function words" in page
    assert "0</strong>Contextual review / invalid" in page
    assert "48 / 48" in page
    assert "Remaining source records" not in page
    assert "Future update contract" not in page
    assert page.count("New final-engine evidence —") == 15
    assert "ACRONYM_NOMINAL_COMPATIBILITY" in page
    assert "URDU_ZERO_REALISATION_FUNCTION_WORD" in page


def test_reconciliation_does_not_import_historical_phase52_evidence() -> None:
    source = (ROOT / "src/final_contextual_single_urdu_lemma_all48.py").read_text(encoding="utf-8")
    assert "phase52" not in source.casefold()


def test_preserved_v22_evidence_files_keep_known_hashes() -> None:
    expected = {
        "data/experiments/final_contextual_single_urdu_lemma_v2_2_audit.tsv": "1964b695134e6962e19f3cdab6946f032f0ab67537dfe377f8da05d810245199",
        "outputs/final_contextual_single_urdu_lemma_lexicon_v2_2.tsv": "69103e57ac00c87c934305c02857865aa509e6b1d540e87a97401c0c2ca1c491",
        "outputs/final_contextual_urdu_mwe_resource_v2_2.tsv": "1e86d461604618b480c70232fad0d5cfeb4287001f89e36a099bc4ed741c5b5d",
    }
    for relative, digest in expected.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
