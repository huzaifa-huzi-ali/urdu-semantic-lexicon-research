import csv
import hashlib
import json
from pathlib import Path

from src import final_contextual_single_urdu_lemma_pipeline as base

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_2_audit.tsv"

PRESERVED_V21_HASHES = {
    "src/final_contextual_single_urdu_lemma_pipeline_v2_1.py": "7934caefcb5b516831d2e903660eb6f77cb0f363bf75d2f4fc66219cd008baff",
    "config/final_contextual_single_urdu_lemma_config_v2_1.json": "1e7d4ca0944221ec4de0a7d9e1668fea47aaa066fd4aebebd16189b88445ad87",
    "tests/test_final_contextual_single_urdu_lemma_pipeline_v2_1.py": "6f0454939869fda37f1f03e3f1bfd25c93735ba3af7e5123049cdd46973a3b96",
    "data/experiments/final_contextual_single_urdu_lemma_v2_1_audit.tsv": "48d7d82cd27a1d26bafc10d71b2471df0910b48e7e5347a9c5994833f70e36b5",
    "data/experiments/final_contextual_single_urdu_lemma_v2_1_review_queue.tsv": "05f3f58614e266b4d7c1fb73991cd6b69669f52179c00173b408d00770d10f44",
    "data/experiments/final_contextual_single_urdu_lemma_v2_1_run_manifest.json": "7e5de57938df680eca321e3f89597304985247b9dcebe75cb5d37c603c8a5c50",
    "outputs/final_contextual_single_urdu_lemma_lexicon_v2_1.tsv": "03ddcff93d79653d4b5e14742bda0a447f4e6782821357f7fc79138e5159e914",
    "outputs/final_contextual_urdu_mwe_resource_v2_1.tsv": "0e0d1fe4b2ba70cc24942f15e7ebb539b858cf8f70152156449292af9bb5b1cf",
    "outputs/reports/final_contextual_single_urdu_lemma_report_v2_1.html": "9239d96d0bd162b4e97ef40193b57f6f33940c73df2c22e3a0f4a0bc4d6c2430",
}


def read_tsv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def browsing_row():
    return next(row for row in read_tsv(AUDIT) if row["source_id"] == "0000007:080")


def test_all_v21_artifacts_are_byte_identical():
    for relative, expected in PRESERVED_V21_HASHES.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative


def test_v22_accounts_for_all_sources_once_and_reruns_only_browsing():
    rows = read_tsv(AUDIT)
    assert len(rows) == 33
    assert len({row["source_id"] for row in rows}) == 33
    manifest = json.loads((ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_2_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["rerun_source_ids"] == ["0000007:080"]
    assert manifest["raw_audit_status_counts"] == {
        base.SUPPORTED: 30,
        "CONTEXTUAL_URDU_MWE_REVIEW": 1,
        "REVIEWER_MARKED_URDU_MWE": 2,
    }


def test_human_approval_is_preserved_but_no_lemma_is_forced():
    row = browsing_row()
    assert row["approved_decision"] == "APPROVE_SINGLE_LEMMA"
    assert row["review_decision"] == "APPROVE_SINGLE_LEMMA"
    assert row["approved_intended_english_usage"] == "casually looking through a shop or collection without buying or selecting anything"
    assert row["controlled_required_urdu_lemma"] == "دیکھنا"
    assert row["expected_urdu_broad_pos"] == "VERB"
    assert row["final_status"] == "CONTEXTUAL_URDU_MWE_REVIEW"
    assert row["v22_resolution_class"] == "CONTROLLED_BROWSING_URDU_MWE_REVIEW"
    lexicon = read_tsv(ROOT / "outputs/final_contextual_single_urdu_lemma_lexicon_v2_2.tsv")
    assert "0000007:080" not in {item["source_id"] for item in lexicon}


def test_all_five_attempts_preserve_raw_translation_alignment_and_udpipe_output():
    attempts = json.loads(browsing_row()["controlled_context_attempts_json"])
    assert len(attempts) == 5
    assert {attempt["context"]["id"] for attempt in attempts} == {
        "2674975", "12028230", "USER_BROWSING_SHOP_001",
        "USER_BROWSING_BOOKS_001", "USER_BROWSING_MARKET_001",
    }
    assert all(attempt["raw_nllb_urdu_sentence"] for attempt in attempts)
    assert all(attempt["raw_simalign_links"] for attempt in attempts)
    assert all(attempt["udpipe_raw_response_json"] for attempt in attempts)
    assert all(attempt["udpipe_raw_conllu"] for attempt in attempts)
    assert all(attempt["udpipe_tokens_json"] for attempt in attempts)
    assert all(attempt["attempt_classification"] == "URDU_MWE_REVIEW" for attempt in attempts)
    assert not any(
        attempt["observed_udpipe_upos"] == "VERB" and attempt["observed_udpipe_lemma"] == "دیکھنا"
        for attempt in attempts
    )


def test_browsing_is_retained_as_token_level_mwe_not_collapsed():
    mwe_rows = read_tsv(ROOT / "outputs/final_contextual_urdu_mwe_resource_v2_2.tsv")
    assert len(mwe_rows) == 3
    row = next(item for item in mwe_rows if item["source_id"] == "0000007:080")
    assert row["status"] == "CONTEXTUAL_URDU_MWE_RETAINED"
    assert row["reporting_status"] == "CONTEXTUAL_URDU_MWE_RETAINED"
    assert row["urdu_mwe"] == "براؤز کرنا"
    assert row["token_level_analysis"] == "براؤز = borrowed lexical element; کرنا = VERB/light verb"
    assert row["notes"] == "NLLB did not produce a supported one-token verb lemma دیکھنا in five controlled attempts."
    assert "براؤز" in row["contextual_urdu_mwe"]
    tokens = json.loads(row["udpipe_token_level_analysis"])
    assert any(token["lemma"] == "کرنا" for token in tokens)
    assert row["contextual_urdu_mwe"] != "دیکھنا"


def test_counts_and_html_disclose_the_actual_review_outcome():
    manifest = json.loads((ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_2_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["support_reporting_counts"] == {
        "AUTOMATIC_CONTEXTUAL_POS_SUPPORTED": 29,
        "CONTROLLED_CANONICAL_LEMMA_POS_SUPPORTED": 1,
        "TOTAL_SUPPORTED_SINGLE_TOKEN_RECORDS": 30,
        "RETAINED_URDU_MWE_RECORDS": 3,
        "UNRESOLVED_REVIEW_RECORDS": 0,
        "SOURCE_RECORD_TOTAL": 33,
    }
    assert manifest["browsing_attempt_count"] == 5
    report = (ROOT / "outputs/reports/final_contextual_single_urdu_lemma_report_v2_2.html").read_text(encoding="utf-8")
    assert "Browsing Resolution v2.2" in report
    assert report.count("<summary>Raw evidence</summary>") == 5
    assert "CONTEXTUAL_URDU_MWE_RETAINED" in report
    assert "NON_ACTIONABLE_RETAINED_MWE_LOG" in report
    assert "دیکھنا" in report
    rows = read_tsv(ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_2_review_queue.tsv")
    assert len(rows) == 3
    assert all(row["displayed_category"] == "NON_ACTIONABLE_RETAINED_MWE_LOG" for row in rows)
    assert all("not an unresolved review" in row["actionability_note"] for row in rows)


def test_hmm_is_not_final_authority():
    source = (ROOT / "src/final_contextual_single_urdu_lemma_pipeline_v2_2.py").read_text(encoding="utf-8")
    assert "phase52_open_hmm_adapter" not in source
    manifest = json.loads((ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_2_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["hmm_used_as_final_authority"] is False
