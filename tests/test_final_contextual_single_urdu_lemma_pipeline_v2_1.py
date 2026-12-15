import csv
import hashlib
import json
from pathlib import Path

from src import final_contextual_single_urdu_lemma_pipeline as base
from src import final_contextual_single_urdu_lemma_pipeline_v2_1 as correction

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_1_audit.tsv"

PRESERVED_V2_HASHES = {
    "src/final_contextual_single_urdu_lemma_pipeline_v2.py": "3e81878a1dcfdf4caad615c1e2b93fa2845426778e7e90309525b9f0f4b2973c",
    "config/final_contextual_single_urdu_lemma_config_v2.json": "923be148f492d46de5eaecbb705b9ceda4b22e12f748687d31686fb4f81b2a9a",
    "data/experiments/final_contextual_single_urdu_lemma_v2_audit.tsv": "4873349665e1d0f2d153d52d73d35f08c7b09e686f95324a01406368f413a6fd",
    "data/experiments/final_contextual_single_urdu_lemma_v2_review_queue.tsv": "4741ae0429c623eb0b3ab51846a413b87c515d43e5bee0734f8971b1f7b348ea",
    "data/experiments/final_contextual_single_urdu_lemma_v2_run_manifest.json": "d86d0006e0eac09633391bbadeb03f91ed151a77149a38acb32d916b028b68f3",
    "outputs/final_contextual_single_urdu_lemma_lexicon_v2.tsv": "022840ade11aec3b114e91abb36766605c4db8416872ea622daca145c33a242f",
    "outputs/final_contextual_urdu_mwe_resource_v2.tsv": "27d1038865349adbc3310b332622f1ba14f7f2fe9e3ccf4e656f6386759d8112",
    "outputs/reports/final_contextual_single_urdu_lemma_report_v2.html": "318981c1066e121d8e919ca10619f88c3a2a8d27d36824cfa9cd91af4679d94e",
    "tests/test_final_contextual_single_urdu_lemma_pipeline_v2.py": "1f81ed8626b6bd3c74f2a49de796d0f292383a43f86fe93bec33f713d3a4fffd",
}


def read_tsv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def rows_by_id():
    return {row["source_id"]: row for row in read_tsv(AUDIT)}


def test_v2_and_all_earlier_artifacts_are_unchanged():
    for relative, expected in PRESERVED_V2_HASHES.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected, relative


def test_all_33_sources_are_accounted_for_once():
    rows = read_tsv(AUDIT)
    assert len(rows) == 33
    assert len({row["source_id"] for row in rows}) == 33


def test_will_is_controlled_single_lemma_aux_with_separate_surfaces():
    row = rows_by_id()["0000003:020"]
    assert row["partition"] == "CONTROLLED_SINGLE_LEMMA_CONTEXTUAL_PIPELINE"
    assert row["final_status"] == base.SUPPORTED
    assert row["observed_udpipe_upos"] == "AUX"
    assert row["user_controlled_canonical_urdu_lemma"] == "ہونا"
    assert row["selected_urdu_target_surface"]
    assert row["observed_udpipe_lemma"]
    assert row["support_class"] == "USER_CONTROLLED_WILL_AUX_SUPPORT"
    assert row["controlled_context_attempts_json"]
    assert row["prior_v2_row_json"]


def test_browsing_requires_usage_decision_and_has_historical_evidence():
    row = rows_by_id()["0000007:080"]
    assert row["partition"] == "HUMAN_USAGE_DECISION_REQUIRED"
    assert row["final_status"] == "HUMAN_USAGE_DECISION_REQUIRED"
    evidence = json.loads(row["controlled_context_attempts_json"])
    assert evidence["state"] == "PENDING_HUMAN_USAGE_DECISION"
    assert evidence["historical_phase61_evidence"]
    assert not row["user_controlled_canonical_urdu_lemma"]


def test_two_of_records_remain_independent_supported_adpositions():
    rows = rows_by_id()
    selected = [rows["0000007:210"], rows["0000007:280"]]
    assert [row["source_id"] for row in selected] == ["0000007:210", "0000007:280"]
    assert all(row["partition"] == "CONTROLLED_SINGLE_TOKEN_FUNCTION_WORD_PIPELINE" for row in selected)
    assert all(row["final_status"] == base.SUPPORTED for row in selected)
    assert all(row["observed_udpipe_upos"] == "ADP" for row in selected)
    assert all(row["support_class"] == "GENITIVE_FUNCTION_WORD_SUPPORT" for row in selected)
    assert all(row["controlled_context_attempts_json"] for row in selected)


def test_only_like_and_due_are_retained_mwes():
    rows = rows_by_id()
    assert rows["0000007:070"]["expected_urdu_mwe"] == "کی طرح"
    assert rows["0000003:110"]["expected_urdu_mwe"] == "کی وجہ سے"
    mwe_rows = read_tsv(ROOT / "outputs/final_contextual_urdu_mwe_resource_v2_1.tsv")
    assert {row["source_id"] for row in mwe_rows} == {"0000007:070", "0000003:110"}


def test_strict_lexicon_and_report_counts_match_audit():
    audit = read_tsv(AUDIT)
    lexicon = read_tsv(ROOT / "outputs/final_contextual_single_urdu_lemma_lexicon_v2_1.tsv")
    manifest = json.loads((ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_1_run_manifest.json").read_text(encoding="utf-8"))
    assert len(lexicon) == 30
    assert len([row for row in audit if row["final_status"] == base.SUPPORTED]) == 30
    assert manifest["status_counts"] == {
        base.SUPPORTED: 30,
        "HUMAN_USAGE_DECISION_REQUIRED": 1,
        "REVIEWER_MARKED_URDU_MWE": 2,
    }
    assert manifest["support_reporting_counts"] == {
        "AUTOMATIC_CONTEXTUAL_POS_SUPPORTED": 29,
        "CONTROLLED_CANONICAL_LEMMA_POS_SUPPORTED": 1,
        "TOTAL_POS_SUPPORTED": 30,
    }
    assert set(lexicon[0]) >= {
        "urdu_contextual_surface", "udpipe_raw_lemma", "canonical_urdu_lemma",
        "canonicalization_basis", "pos_support_reporting_class",
    }
    will = next(row for row in lexicon if row["source_id"] == "0000003:020")
    assert will["urdu_contextual_surface"] == "گا"
    assert will["udpipe_raw_lemma"] == "گانا"
    assert will["canonical_urdu_lemma"] == "ہونا"
    assert will["pos_support_reporting_class"] == "CONTROLLED_CANONICAL_LEMMA_POS_SUPPORTED"
    assert "user-approved canonical auxiliary lemma retained" in will["canonicalization_basis"]
    assert sum(row["pos_support_reporting_class"] == "AUTOMATIC_CONTEXTUAL_POS_SUPPORTED" for row in lexicon) == 29
    report = (ROOT / "outputs/reports/final_contextual_single_urdu_lemma_report_v2_1.html").read_text(encoding="utf-8")
    assert "All-48 Final-Engine Accounting" in report
    assert "37</strong>Supported single-token Urdu lemmas" in report
    assert "6</strong>Retained Urdu MWEs" in report
    assert "5</strong>Zero-realisation function words" in report
    assert "0</strong>Contextual review / invalid" in report
    assert "CONTROLLED_CANONICAL_LEMMA_POS_SUPPORTED" in report
    assert "The record will → ہونا is POS-supported by contextual UDPipe AUX tagging. Its canonical lemma is a documented controlled normalization, not the raw UDPipe lemma." in report


def test_no_hmm_is_used_as_final_authority():
    source = (ROOT / "src/final_contextual_single_urdu_lemma_pipeline_v2_1.py").read_text(encoding="utf-8")
    assert "phase52_open_hmm_adapter" not in source
    assert "UrduHMMAdapter" not in source
    manifest = json.loads((ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_1_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["hmm_used_as_final_authority"] is False
