from __future__ import annotations

import hashlib
from pathlib import Path

from src import phase62_contextual_candidate_reconciliation as p

ROOT = Path(__file__).resolve().parents[1]

PHASE62_HISTORICAL_IMMUTABLE = {
    "src/phase62_contextual_candidate_reconciliation.py": "cda3752a96091afefcd25df30573e57e4592f2400266d46be659e332c6cc41da",
    "data/experiments/phase62_contextual_candidate_reconciliation_audit.tsv": "463a8b9c19089f2104d2798af73eb58fd36e047e0f1e8ce0f983470d7bb380a9",
    "data/experiments/phase62_contextual_candidate_reconciliation_review_queue.tsv": "6b18279bbc73bb1f880182f51d55aba8a784ec60b2d0d9ad611d1cccb2a88337",
    "outputs/reports/phase62_contextual_candidate_reconciliation_report.md": "a379844a7cc1783b35afb7ec1692a1debd14094520a73a6896747587efd54d66",
    "outputs/phase_documentation/phase_06_2.html": "964aca70bdf60fcaa1dc9e0e5bffd60cca813115c431f1ebb640d9a4e87fc5c7",
}


def audit_rows():
    return p.read_tsv(ROOT / "data/experiments/phase62_contextual_candidate_reconciliation_audit.tsv")


def test_source_ids_and_original_candidates_are_preserved_exactly():
    upstream = p.read_tsv(ROOT / "data/experiments/phase61_english_context_simalign_pos_audit.tsv")
    output = audit_rows()
    assert len(upstream) == len(output) == 33
    before = {(r["document_id"], r["token_id"]): r for r in upstream}
    after = {(r["document_id"], r["token_id"]): r for r in output}
    assert before.keys() == after.keys()
    for key, row in after.items():
        assert row["original_isolated_nllb_urdu_candidate"] == before[key]["original_nllb_urdu_candidate"]
        assert row["contextual_nllb_urdu_sentence"] == before[key]["nllb_contextual_urdu_sentence"]
        assert row["simalign_urdu_target_span"] == before[key]["aligned_urdu_span"]


def test_classification_coverage_for_all_changed_and_mismatch_rows():
    rows = audit_rows()
    changed = [r for r in rows if r["phase61_status"] == "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT"]
    mismatches = [r for r in rows if r["phase61_status"] == "CONTEXTUAL_NLLB_POS_MISMATCH"]
    assert len(changed) == 13 and all(r["relation_classification"] in p.RELATION_CLASSES for r in changed)
    assert len(mismatches) == 3 and all(r["pos_mismatch_classification"] in p.MISMATCH_CLASSES for r in mismatches)
    assert all(not r["pos_mismatch_classification"] for r in changed)
    assert all(not r["relation_classification"] for r in mismatches)


def test_explicit_form_links_are_narrow_and_source_specific():
    rows = {(r["document_id"], r["token_id"]): r for r in audit_rows()}
    assert rows[("0000007", "060")]["relation_classification"] == "CONTEXTUAL_INFLECTION_OF_CANDIDATE"
    assert rows[("0000007", "270")]["relation_classification"] == "SAME_LEMMA_SURFACE_VARIANT"
    assert rows[("0000007", "330")]["relation_classification"] == "SAME_LEMMA_SURFACE_VARIANT"
    assert rows[("0000003", "100")]["relation_classification"] == "UNRESOLVED_REQUIRES_HUMAN_REVIEW"
    # Duplicate 'of' rows remain distinct source records and each stays review-only.
    assert rows[("0000007", "210")]["relation_classification"] == "CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW"
    assert rows[("0000007", "280")]["relation_classification"] == "CONTEXTUAL_ALIGNMENT_OR_TOKENIZATION_REVIEW"


def test_mwe_handling_uses_token_level_evidence_and_never_supports_phrase():
    row = {
        "document_id": "x", "token_id": "1", "english_lemma": "target",
        "original_nllb_urdu_candidate": "لفظ", "aligned_urdu_span": "دو لفظ",
        "aligned_urdu_token_indices": "[1, 2]",
    }
    relation, note = p.classify_relation(row)
    assert relation == "CONTEXTUAL_MULTIWORD_EXPRESSION"
    assert "token-level POS" in note


def test_projected_labels_are_emitted_only_for_eligible_broad_pos_support():
    rows = audit_rows()
    supported = [r for r in rows if r["final_evidence_status"] == p.SUPPORTED]
    assert len(supported) == 10
    assert all(r["contextual_pos_comparison"] == "COMPATIBLE" for r in supported)
    assert all(r["projected_english_usas_tags"] == r["english_usas_tags"] for r in supported)
    assert all(not r["projected_english_usas_tags"] for r in rows if r["final_evidence_status"] != p.SUPPORTED)


def test_html_has_compact_columns_details_and_provenance_notice():
    page = (ROOT / "outputs/phase_documentation/phase_06_2.html").read_text(encoding="utf-8")
    for label in ("Original NLLB Candidate", "Contextual Aligned Urdu Span", "Relation Classification",
                  "HMM POS", "POS Result", "Final Evidence Status"):
        assert label in page
    assert "<details>" in page and "Raw alignment links" in page and "Raw HMM output" in page
    assert p.NOTICE in page


def test_no_model_or_lookup_rerun_path_exists():
    source = (ROOT / "src/phase62_contextual_candidate_reconciliation.py").read_text(encoding="utf-8")
    forbidden = ("TatoebaEnglishClient(", "NllbTranslator(", "SimAlignAdapter(", "HMMTagger(",
                 "AutoModelForCausalLM", "curated_dataset")
    assert not any(token in source for token in forbidden)


def test_phase62_historical_artifacts_remain_byte_identical():
    for relative, expected in PHASE62_HISTORICAL_IMMUTABLE.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    # Earlier phase protection is also exercised by the existing regression suite.
    assert (ROOT / "data/experiments/phase55_reviewed_pos_resolution_audit.tsv").is_file()
    assert (ROOT / "data/experiments/phase6_tatoeba_pos_context_audit.tsv").is_file()


def test_architecture_identifies_phase61_as_final_operational_pipeline():
    architecture = (ROOT / "outputs/phase_documentation/pipeline_architecture.html").read_text(encoding="utf-8")
    assert "Authoritative Phase 6.1 flow" in architecture
    assert "phase_06_2.html" not in architecture
