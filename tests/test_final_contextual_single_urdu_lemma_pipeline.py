from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from src import final_contextual_single_urdu_lemma_pipeline as final

ROOT = Path(__file__).resolve().parents[1]
# The aggregate excludes the deliberately revised documentation-site test;
# tests are not historical research evidence. Historical final-run outputs
# are protected separately by exact per-file hashes in the v2/v2.1 tests.
PROTECTED_AGGREGATE_SHA256 = "66faf1d18f9acbe01c2aa7713eac87d79d71904605050e33708c43d0977cdc6f"


def protected_digest() -> tuple[int, str]:
    roots = ["src", "config", "data", "docs", "outputs", "tests", "tools/UNLT", "tools/Urdu-POS-Tagger"]
    digest = hashlib.sha256()
    count = 0
    for base in roots:
        for path in sorted((ROOT / base).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            relative = path.relative_to(ROOT).as_posix()
            if "final_contextual_single_urdu_lemma" in relative or "final_contextual_urdu_" in relative:
                continue
            if relative in {
                "tests/test_final_contextual_single_urdu_lemma_pipeline.py",
                "tests/test_phase_documentation_site.py",
            }:
                continue
            digest.update(relative.encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            count += 1
    return count, digest.hexdigest()


def test_completed_review_tsv_is_exact_and_has_no_manual_urdu_answers():
    config = json.loads(final.CONFIG.read_text(encoding="utf-8"))
    rows = final.read_tsv(Path(config["review_tsv"]))
    indexed = final.validate_review_tsv(rows)
    assert set(indexed) == final.EXPECTED_REVIEW_IDS
    assert len(indexed) == 16
    assert all(not row["approved_single_urdu_lemma"] for row in rows)
    assert all(not row["approved_urdu_broad_pos"] for row in rows)


def test_invalid_or_blank_review_is_not_approved():
    config = json.loads(final.CONFIG.read_text(encoding="utf-8"))
    rows = final.read_tsv(Path(config["review_tsv"]))
    rows[0] = dict(rows[0], decision="")
    with pytest.raises(ValueError, match="Invalid or blank"):
        final.validate_review_tsv(rows)


def test_partition_accounts_for_all_33_and_respects_mwe_decisions():
    config = json.loads(final.CONFIG.read_text(encoding="utf-8"))
    sources = final.read_tsv(ROOT / config["source_audit"])
    reviews = final.validate_review_tsv(final.read_tsv(Path(config["review_tsv"])))
    partitions = final.partition_sources(sources, reviews, config)
    assert len(partitions) == 33
    assert sum(v == "ELIGIBLE_SINGLE_LEMMA" for v in partitions.values()) == 27
    assert partitions["0000007:070"] == "REVIEWER_MARKED_URDU_MWE"
    assert partitions["0000003:110"] == "REVIEWER_MARKED_URDU_MWE"
    assert sum("MWE" in v for v in partitions.values()) == 6


def test_udpipe_raw_lemma_pos_preserved_and_compatible_row_supported():
    source = {"document_id":"x", "token_id":"1", "english_lemma":"model", "english_c7_pos":"NN1",
              "english_broad_pos":"NOUN", "english_usas_tags":"X4.2"}
    context = {"provider":"fixture", "id":"1", "url":"", "license":"", "owner":"",
               "sentence":"This model works.", "usage_match_reason":"model is a noun"}
    class Translator:
        def translate(self, _): return {"text":"یہ ماڈل کام کرتا ہے۔", "model_version":"fixture", "settings":"{}"}
    class Aligner:
        def align(self, _en, _ur): return {"mwmf":[[1,1]]}
    raw = "# text = یہ ماڈل کام کرتا ہے۔\n1\tیہ\tیہ\tPRON\t_\t_\t0\troot\t_\t_\n2\tماڈل\tماڈل\tNOUN\t_\t_\t1\tdep\t_\t_\n"
    class UDPipe:
        def tag(self, _): return {"raw":raw, "tokens":final.parse_conllu(raw)}
    config = json.loads(final.CONFIG.read_text(encoding="utf-8"))
    row = final.evaluate_single(source, None, context, Translator(), Aligner(), UDPipe(), config, "2026-10-15T00:00:00Z")
    assert row["final_status"] == final.SUPPORTED
    assert row["observed_udpipe_lemma"] == "ماڈل"
    assert row["observed_udpipe_upos"] == "NOUN"
    assert row["udpipe_raw_conllu"] == raw
    assert row["projected_english_usas_tags"] == "X4.2"
    assert row["udpipe_evidence_type"] == final.HOSTED_EVIDENCE


def test_multiword_alignment_is_never_collapsed_to_one_lemma():
    source = {"document_id":"x", "token_id":"2", "english_lemma":"release", "english_c7_pos":"VVI",
              "english_broad_pos":"VERB", "english_usas_tags":"A1.7-"}
    context = {"provider":"fixture", "id":"2", "url":"", "license":"", "owner":"",
               "sentence":"They release him.", "usage_match_reason":"free him"}
    class Translator:
        def translate(self, _): return {"text":"اسے رہا کرو۔", "model_version":"fixture", "settings":"{}"}
    class Aligner:
        def align(self, _en, _ur): return {"mwmf":[[1,1],[1,2]]}
    raw = "1\tاسے\tوہ\tPRON\t_\t_\t0\troot\t_\t_\n2\tرہا\tرہا\tADJ\t_\t_\t1\tdep\t_\t_\n3\tکرو\tکرنا\tVERB\t_\t_\t1\tdep\t_\t_\n"
    class UDPipe:
        def tag(self, _): return {"raw":raw, "tokens":final.parse_conllu(raw)}
    config = json.loads(final.CONFIG.read_text(encoding="utf-8"))
    row = final.evaluate_single(source, None, context, Translator(), Aligner(), UDPipe(), config, "2026-10-15T00:00:00Z")
    assert row["final_status"] == "CONTEXTUAL_URDU_MWE_REVIEW"
    assert not row["observed_udpipe_lemma"]
    assert "کرنا" in row["udpipe_tokens_json"]


def test_no_hmm_is_used_as_final_authority():
    source = (ROOT / "src/final_contextual_single_urdu_lemma_pipeline.py").read_text(encoding="utf-8")
    assert "HMMTagger" not in source
    assert "phase52_open_hmm_adapter" not in source
    assert '"hmm_used_as_final_authority": False' in source


def test_official_hosted_inventory_and_smoke_metadata_are_preserved():
    raw = "# udpipe_model = urdu-udtb-ud-2.17-251125\n1\tیہ\tیہ\tDET\tDEM\t_\t0\troot\t_\t_\n"

    class Response:
        def __init__(self, payload): self.payload = payload
        def raise_for_status(self): return None
        def json(self): return self.payload

    class Session:
        def get(self, *_args, **_kwargs):
            return Response({"models": {"urdu-udtb-ud-2.17-251125": ["tokenizer", "tagger", "parser"]}})
        def post(self, *_args, **_kwargs):
            return Response({"model": "urdu-udtb-ud-2.17-251125", "result": raw})

    config = json.loads(final.CONFIG.read_text(encoding="utf-8"))["udpipe"]
    client = final.UDPipeHostedClient(config, Session())
    inventory = client.verify_model()
    smoke = client.smoke_test()
    assert inventory["model_available"] is True
    assert smoke["returned_model_id"] == config["model_id"]
    assert smoke["raw_response"]["result"] == raw
    assert smoke["parsed_tokens"][0]["lemma"] == "یہ"
    assert smoke["parsed_tokens"][0]["upos"] == "DET"


def test_final_pipeline_uses_hosted_service_not_local_udpipe_server():
    source = (ROOT / "src/final_contextual_single_urdu_lemma_pipeline.py").read_text(encoding="utf-8")
    config = json.loads(final.CONFIG.read_text(encoding="utf-8"))["udpipe"]
    assert config["hosted_service_only"] is True
    assert config["process_endpoint"].startswith("https://lindat.mff.cuni.cz/services/udpipe/")
    assert "UDPipeServerProcess" not in source
    assert "UDPipeLocalClient" not in source
    assert final.HOSTED_EVIDENCE in source


def test_final_audit_accounts_for_each_source_once_when_outputs_exist():
    path = ROOT / "data/experiments/final_contextual_single_urdu_lemma_audit.tsv"
    if not path.exists():
        pytest.skip("Final operational run has not been written yet")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 33
    assert len({row["source_id"] for row in rows}) == 33


def test_phase_1_through_6_1_and_other_prior_artifacts_are_byte_identical():
    count, digest = protected_digest()
    assert count == 421
    assert digest == PROTECTED_AGGREGATE_SHA256
