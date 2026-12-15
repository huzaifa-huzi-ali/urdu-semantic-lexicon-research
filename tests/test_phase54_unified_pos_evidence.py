from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path

from src import phase54_unified_pos_evidence as p

ROOT = Path(__file__).resolve().parents[1]
P53_PATH = ROOT / "data/experiments/phase53_curated_unlt_lexicon_pos_audit.tsv"
P52_PATH = ROOT / "data/experiments/phase52_hmm_pos_audit.tsv"
EXPECTED_COUNTS = {
    "CURATED_DIRECT_POS_SUPPORTED": 14,
    "CURATED_DIRECT_POS_MISMATCH": 5,
    "CURATED_POS_AMBIGUOUS": 9,
    "SYNTHETIC_FALLBACK_POS_SUPPORTED": 2,
    "SYNTHETIC_FALLBACK_POS_MISMATCH": 1,
    "SYNTHETIC_FALLBACK_UNRESOLVED": 2,
}
UNCHANGED_SITE_PAGE_HASHES = {
    "phase_01.html": "40072aa767c19399bf49162a3d6d16d6dbe51bc5d58556f4ffdc56b167b52396",
    "phase_02.html": "6f990bc2cdf81af5fa54ac21763e6d1620983d5a04a25e7f9621e79abc1f1508",
    "phase_02_refinement.html": "d4393fa4fbc279031f5958539ea097dcf6511b9e1904cdf0e2c19d873ba4e97c",
    "phase_03.html": "f9a03dcfbbbd642d8b5f3a9d5464a7bb5a70923285586b142c850bb76751eb01",
    "phase_03_1.html": "04b4ae21081379ca7a8113bb1e9da73591ad3fabd5a8a16c8276ce80c6c1e2be",
    "phase_03_5.html": "312dcb1904181d64a182e4bf6abd314a1d9b522b978c9b6346f3afcdd6b7fb16",
    "phase_04.html": "5c41e142403cf4c3bcfa0ece55b75d3c9ff43b0240f7bbbd20aa113182a0fccf",
    "phase_04_1.html": "05b208147b9c882c5d9fea7590e03fdac7ad90a6916014583284b01bcdcbaf0b",
    "phase_05.html": "b40376174835db88eb6b7bf1d98f8b8eaad32e5e4729a4dddb72972bf56a9e87",
    "phase_05_1.html": "41b263e4e311b07008a3bd139af23db483737fe41202945002890b28a67b170c",
    "phase_05_2.html": "b366c30238844eb5fa790ae1d9e487ce98d7925d2ffc222901a77a7ce812e20e",
}
UNCHANGED_PHASE53_OUTPUT_HASHES = {
    "outputs/phase53_curated_unlt_pos_supported_lexicon.tsv": "1d2d1eecc57e66e093e41f05b46b0eb059a7ab3d058e7650a4d146c88950bea1",
    "outputs/reports/phase53_curated_unlt_lexicon_report.md": "40ea8e9c12a47bf899f1b8e7aae188e3ca114402d4f74e4bb9347f1e49140f81",
}


def fixture_p53(status: str, urdu: str = "candidate") -> dict[str, str]:
    return {
        "document_id": "d", "token_id": "t", "english_lemma": "lemma",
        "english_c7_pos": "NN1", "english_broad_pos": "NOUN", "english_usas_tags": "Q1.2",
        "nllb_selected_urdu_candidate": urdu, "phase53_status": status,
        "curated_raw_urdu_lemma": urdu if status != "CURATED_UNLT_LEXICON_NOT_FOUND" else "",
        "curated_all_pos_labels": "NN" if status != "CURATED_UNLT_LEXICON_NOT_FOUND" else "",
        "curated_broad_pos": "NOUN" if status == "CURATED_UNLT_LEXICON_POS_SUPPORTED" else "",
        "broad_pos_comparison": "COMPATIBLE", "source_group": "CONTENT",
    }


def fixture_p52(status: str = "SYNTHETIC_CONTEXT_POS_SUPPORTED", urdu: str = "candidate") -> dict[str, str]:
    return {
        "document_id": "d", "token_id": "t", "nllb_urdu_candidate": urdu,
        "phase52_status": status, "observed_hmm_pos": "NN", "observed_broad_pos": "NOUN",
        "broad_pos_comparison": "COMPATIBLE", "synthetic_urdu_sentence": "sentence with candidate",
        "qwen_raw_response": "raw model response", "raw_hmm_output": "candidate\tNN",
        "hmm_tagset": "free_hmm",
    }


def test_actual_sources_have_33_records_and_expected_unified_counts():
    p53 = p.read_tsv(P53_PATH)
    p52 = p.read_tsv(P52_PATH)
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (P53_PATH, P52_PATH)}
    rows = p.consolidate(p53, p52)
    assert len(rows) == 33
    assert len({(r["document_id"], r["token_id"]) for r in rows}) == 33
    assert all(r["unified_final_status"] for r in rows)
    assert Counter(r["unified_final_status"] for r in rows) == EXPECTED_COUNTS
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (P53_PATH, P52_PATH)}


def test_phase52_fallback_is_used_only_for_curated_not_found():
    p53 = [
        fixture_p53("CURATED_UNLT_LEXICON_POS_SUPPORTED"),
        fixture_p53("CURATED_UNLT_LEXICON_POS_MISMATCH"),
        fixture_p53("CURATED_UNLT_LEXICON_POS_AMBIGUOUS"),
        fixture_p53("CURATED_UNLT_LEXICON_TAGSET_REVIEW"),
        fixture_p53("CURATED_UNLT_LEXICON_NOT_FOUND"),
    ]
    p52 = [fixture_p52("SYNTHETIC_CONTEXT_POS_SUPPORTED") for _ in p53]
    # Identity must remain unique for this precedence fixture.
    for i, (a, b) in enumerate(zip(p53, p52)):
        a["token_id"] = str(i)
        b["token_id"] = str(i)
    results = p.consolidate(p53, p52)
    assert [r["unified_final_status"] for r in results] == [
        "CURATED_DIRECT_POS_SUPPORTED", "CURATED_DIRECT_POS_MISMATCH",
        "CURATED_POS_AMBIGUOUS", "CURATED_POS_TAGSET_REVIEW",
        "SYNTHETIC_FALLBACK_POS_SUPPORTED",
    ]
    assert all(not r["phase52_status"] and not r["phase52_observed_hmm_pos"] for r in results[:4])
    assert results[4]["phase52_status"] == "SYNTHETIC_CONTEXT_POS_SUPPORTED"
    assert results[4]["evidence_level"] == "LEVEL_2_SYNTHETIC_FALLBACK"


def test_fallback_status_mapping_and_exact_candidate_link():
    statuses = [
        ("SYNTHETIC_CONTEXT_POS_SUPPORTED", "SYNTHETIC_FALLBACK_POS_SUPPORTED"),
        ("SYNTHETIC_CONTEXT_POS_MISMATCH", "SYNTHETIC_FALLBACK_POS_MISMATCH"),
        ("HMM_TAGSET_REVIEW", "SYNTHETIC_FALLBACK_TAGSET_REVIEW"),
        ("TARGET_OCCURRENCE_INVALID", "SYNTHETIC_FALLBACK_UNRESOLVED"),
        ("HMM_RUNTIME_ERROR", "SYNTHETIC_FALLBACK_UNRESOLVED"),
    ]
    for p52_status, expected in statuses:
        row = p.consolidate([fixture_p53("CURATED_UNLT_LEXICON_NOT_FOUND")], [fixture_p52(p52_status)])[0]
        assert row["unified_final_status"] == expected
    unmatched = p.consolidate(
        [fixture_p53("CURATED_UNLT_LEXICON_NOT_FOUND", "candidate")],
        [fixture_p52("SYNTHETIC_CONTEXT_POS_SUPPORTED", "different")],
    )[0]
    assert unmatched["unified_final_status"] == "SYNTHETIC_FALLBACK_UNRESOLVED"
    assert unmatched["phase52_status"] == ""
    assert unmatched["raw_hmm_output"] == ""


def test_duplicate_lemmas_are_preserved_by_source_identity():
    p53 = [fixture_p53("CURATED_UNLT_LEXICON_POS_SUPPORTED") for _ in range(2)]
    p52 = [fixture_p52() for _ in range(2)]
    p53[0]["token_id"], p53[1]["token_id"] = "first", "second"
    p52[0]["token_id"], p52[1]["token_id"] = "first", "second"
    rows = p.consolidate(p53, p52)
    assert len(rows) == 2
    assert rows[0]["english_lemma"] == rows[1]["english_lemma"]
    assert rows[0]["document_id"] == rows[1]["document_id"]
    assert rows[0]["token_id"] != rows[1]["token_id"]


def test_generated_page_has_required_provenance_tables_and_expandable_fallback_evidence():
    p53 = p.read_tsv(P53_PATH)
    p52 = p.read_tsv(P52_PATH)
    page = p.render_html(p.consolidate(p53, p52))
    assert "<title>Phase 5.4 — Unified Urdu POS Evidence Pipeline</title>" in page
    assert p.PROVENANCE in page
    assert page.count("<details>") >= 2
    for heading in ("Final POS-supported records", "Final POS mismatches", "Curated POS ambiguities", "Unresolved synthetic fallbacks"):
        assert heading in page
    assert "14" in page and "16" in page and "2" in page and "9" in page and "6" in page


def test_documentation_site_links_phase54_and_prior_phase_pages_remain_present():
    site = ROOT / "outputs/phase_documentation"
    for page in ("phase_05_4.html", "phase_05_2.html", "phase_05_1.html", "phase_05.html", "index.html", "pipeline_architecture.html"):
        assert (site / page).is_file()
    assert "phase_05_4.html" in (site / "index.html").read_text(encoding="utf-8")
    assert "phase_05_4.html" in (site / "pipeline_architecture.html").read_text(encoding="utf-8")
    assert p.PROVENANCE in (site / "phase_05_4.html").read_text(encoding="utf-8")


def test_existing_phase_html_and_phase53_output_bytes_are_preserved():
    for name, digest in UNCHANGED_SITE_PAGE_HASHES.items():
        assert hashlib.sha256((ROOT / "outputs/phase_documentation" / name).read_bytes()).hexdigest() == digest
    for name, digest in UNCHANGED_PHASE53_OUTPUT_HASHES.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest

