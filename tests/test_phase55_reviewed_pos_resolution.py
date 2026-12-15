from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path

from src import phase55_reviewed_pos_resolution as p

ROOT = Path(__file__).resolve().parents[1]
PHASE54 = ROOT / "data/experiments/phase54_unified_pos_evidence_audit.tsv"
MANUAL = ROOT / "data/experiments/phase55_manual_pos_adjudications.tsv"
EXPECTED_COUNTS = {
    "STRICT_POS_SUPPORTED": 16,
    "MANUAL_CONTEXTUAL_POS_SUPPORTED": 4,
    "SEMANTIC_CANDIDATE_POS_SHIFT": 2,
    "CURATED_POS_AMBIGUOUS_AWAITING_REVIEW": 9,
    "UNRESOLVED_CANDIDATE_REVIEW": 2,
}
PHASE54_HASHES = {
    "src/phase54_unified_pos_evidence.py": "aebe29ba00009048f9cb1b7b8b723e5e572f0bd2f92b5dcb84bce4834f18bb33",
    "config/phase54_unified_pos_evidence_config.json": "f0fd05591a9b07d2ea637bd52cc71979531bd763bdb47351c0624911b27ed4a7",
    "docs/phase54_unified_pos_evidence_protocol.md": "0a117fa1b8fb5db46a4a290a2a559dd38260f1b7fda9506f7b0e9f4cc7d01f2d",
    "data/experiments/phase54_unified_pos_evidence_audit.tsv": "e08731dcd0ee3b25e2011bfb105de43be6c73f9118db732f217dbe2b89e6ab2d",
    "data/experiments/phase54_unified_pos_evidence_review_queue.tsv": "4a68490ce30b6570b1c4548d9ddbc5c602e93af9794a77581a914add50e81405",
    "outputs/phase_documentation/phase_05_4.html": "ebaa16bb323be8d951cf4d8f0bf859f6343eecd555825e728716928f11738da6",
}
PHASE53_HASHES = {
    "src/phase53_curated_unlt_lexicon_pos.py": "c1fd93396aa46e8eb2e911abb643bcfe70d300808294c886bb8cb7ab2e4e7ddb",
    "config/phase53_curated_unlt_lexicon_config.json": "cffbefc11229ae19411e67b62dd14b69f67f5e1a71534a2440ec4c8e3815069a",
    "docs/phase53_curated_unlt_lexicon_protocol.md": "7691775cde32e2456318707212049969f0a938c8f64a99666d26c16807777f4c",
    "data/experiments/phase53_curated_unlt_lexicon_pos_audit.tsv": "546884916f025f135e71563e64dc4d677410b211e28962dea2321e5178ee2aad",
    "data/experiments/phase53_curated_unlt_lexicon_review_queue.tsv": "0653c5ae67942303fd2d24140bed72fae4f7d98f167b0ae6f1640e8206eae16d",
    "outputs/phase53_curated_unlt_pos_supported_lexicon.tsv": "1d2d1eecc57e66e093e41f05b46b0eb059a7ab3d058e7650a4d146c88950bea1",
    "outputs/reports/phase53_curated_unlt_lexicon_report.md": "40ea8e9c12a47bf899f1b8e7aae188e3ca114402d4f74e4bb9347f1e49140f81",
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


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    return p.read_tsv(PHASE54), p.read_manual(MANUAL)


def test_four_seeded_manual_decisions_apply_only_to_exact_source_identity():
    phase54, manual = inputs()
    assert len(manual) == 4
    assert [r["decision"] for r in manual] == [p.MANUAL_SUPPORTED] * 4
    resolved = p.resolve(phase54, manual)
    manual_rows = [r for r in resolved if r["phase55_resolution_status"] == p.MANUAL_SUPPORTED]
    assert {(r["document_id"], r["token_id"]) for r in manual_rows} == {
        ("0000007", "240"), ("0000007", "260"), ("0000003", "020"), ("0000007", "070")
    }
    assert all(r["manual_reviewer"] == "User" for r in manual_rows)
    for row in manual_rows:
        original = next(r for r in phase54 if (r["document_id"], r["token_id"]) == (row["document_id"], row["token_id"]))
        assert original["unified_final_status"] == row["unified_final_status"]


def test_source_identity_only_no_propagation_to_same_candidate_surface():
    phase54, manual = inputs()
    original = next(r for r in phase54 if (r["document_id"], r["token_id"]) == ("0000003", "020"))
    duplicate = dict(original)
    duplicate["token_id"] = "999"
    duplicate["english_lemma"] = "another-source"
    resolved = p.resolve(phase54 + [duplicate], manual, expected_count=34)
    duplicate_result = next(r for r in resolved if r["token_id"] == "999")
    assert duplicate_result["nllb_selected_urdu_candidate"] == original["nllb_selected_urdu_candidate"]
    assert duplicate_result["phase55_resolution_status"] != p.MANUAL_SUPPORTED
    assert duplicate_result["phase55_resolution_status"] == p.UNRESOLVED_REVIEW


def test_raw_phase54_curated_and_hmm_evidence_is_preserved_alongside_manual_decisions():
    phase54, manual = inputs()
    phase52_path = ROOT / "data/experiments/phase52_hmm_pos_audit.tsv"
    before = {path: digest(path) for path in (PHASE54, ROOT / "data/experiments/phase53_curated_unlt_lexicon_pos_audit.tsv",
                                               phase52_path)}
    phase52 = p.read_tsv(phase52_path)
    resolved = p.resolve(phase54, manual, phase52)
    for source, result in zip(phase54, resolved):
        for key in ("phase53_status", "curated_all_pos_labels", "phase52_status", "phase52_observed_hmm_pos",
                    "raw_hmm_output", "unified_final_status"):
            assert result[key] == source[key]
    assert before == {path: digest(path) for path in before}
    standards = next(r for r in resolved if r["token_id"] == "240")
    assert standards["phase52_observed_hmm_pos"] == "NNP"
    assert standards["manual_resolved_broad_pos"] == "NOUN"
    jain = next(r for r in resolved if r["token_id"] == "260")
    assert jain["phase52_original_observed_hmm_pos"] == "NN"
    assert jain["phase52_original_raw_hmm_output"].startswith("جین")
    like = next(r for r in resolved if r["token_id"] == "070")
    assert like["phase52_original_status"] == "TARGET_OCCURRENCE_INVALID"


def test_shift_rows_remain_separate_and_not_strict_supported():
    phase54, manual = inputs()
    resolved = p.resolve(phase54, manual)
    shifts = [r for r in resolved if r["phase55_resolution_status"] == p.POS_SHIFT]
    assert {(r["english_lemma"], r["nllb_selected_urdu_candidate"]) for r in shifts} == {
        ("release", "رہائی"), ("browsing", "براؤزنگ")
    }
    assert all(r["english_broad_pos"] == "VERB" and r["curated_broad_pos"] == "NOUN" for r in shifts)
    assert not any(r["phase55_resolution_status"] == "STRICT_POS_SUPPORTED" for r in shifts)


def test_ambiguities_remain_pending_and_quite_is_not_guessed_as_adverb():
    phase54, manual = inputs()
    resolved = p.resolve(phase54, manual)
    ambiguous = [r for r in resolved if r["phase55_resolution_status"] == p.AMBIGUITY_REVIEW]
    assert len(ambiguous) == 9
    quite = next(r for r in ambiguous if r["english_lemma"] == "quite")
    assert quite["curated_all_pos_labels"] == "Q | PU"
    assert quite["suggested_compatible_curated_tags"] == ""
    assert "not guessed as ADV" in quite["resolution_note"]
    assert all(r["curated_all_pos_labels"] for r in ambiguous)


def test_unresolved_named_entity_and_context_cases_are_not_supported():
    phase54, manual = inputs()
    resolved = p.resolve(phase54, manual)
    unresolved = [r for r in resolved if r["phase55_resolution_status"] == p.UNRESOLVED_REVIEW]
    assert {(r["english_lemma"], r["nllb_selected_urdu_candidate"]) for r in unresolved} == {
        ("Astra", "آسٹر"), ("due", "ادائگی")
    }
    assert any("Named-entity" in r["resolution_note"] for r in unresolved)
    assert any("Context/translation-form" in r["resolution_note"] for r in unresolved)


def test_audit_status_counts_and_review_queue_partition():
    phase54, manual = inputs()
    resolved = p.resolve(phase54, manual)
    assert len(resolved) == 33
    assert Counter(r["phase55_resolution_status"] for r in resolved) == EXPECTED_COUNTS
    queue = [r for r in resolved if r["phase55_resolution_status"] != "STRICT_POS_SUPPORTED"]
    assert len(queue) == 17


def test_mandatory_notice_and_five_html_evidence_tables_exist():
    phase54, manual = inputs()
    page = p.render_html(p.resolve(phase54, manual))
    assert p.MANDATORY_NOTICE in page
    for section in (
        "Strict curated/HMM POS-supported evidence from Phase 5.4",
        "Manual contextual POS-supported entries",
        "Semantic candidates with POS shifts",
        "Curated POS ambiguities awaiting review",
        "Unresolved candidate cases",
    ):
        assert section in page
    assert "Existing Qwen synthetic Urdu sentence" in page
    assert "Raw HMM output" in page
    assert "<details>" in page


def test_phase54_artifacts_and_prior_site_pages_are_byte_identical():
    for rel, expected in PHASE54_HASHES.items():
        assert digest(ROOT / rel) == expected
    for rel, expected in PHASE53_HASHES.items():
        assert digest(ROOT / rel) == expected
    # The only pre-existing site files intentionally edited in this phase are index and architecture.
    for name, expected in UNCHANGED_SITE_PAGE_HASHES.items():
        assert digest(ROOT / "outputs/phase_documentation" / name) == expected
