from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from src import phase41_semantic_tag_enrichment as phase41


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prior_artifact_hashes() -> dict[str, str]:
    candidates = [
        phase41.ROOT / "src", phase41.ROOT / "config", phase41.ROOT / "docs",
        phase41.ROOT / "data", phase41.ROOT / "outputs", phase41.ROOT / "tests",
        phase41.ROOT / "README.md", phase41.ROOT / "requirements.txt",
        phase41.ROOT / "Urdu_Lexicon_Projection_Research_Specification.md",
    ]
    paths: list[Path] = []
    for candidate in candidates:
        paths.extend(candidate.rglob("*") if candidate.is_dir() else [candidate])
    return {
        str(path.relative_to(phase41.ROOT)): digest(path)
        for path in paths
        if path.is_file() and "phase41" not in path.name.lower() and "__pycache__" not in path.parts
    }


def pipe_data_rows(path: Path) -> list[list[str]]:
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#") and "---" not in line
    ]
    return [line.split(" | ") for line in lines[1:]]


def test_all_phase31_rows_join_exactly_once_and_prior_artifacts_are_unchanged(tmp_path: Path) -> None:
    before = prior_artifact_hashes()
    records = phase41.run(
        consensus_path=tmp_path / "consensus.txt",
        multiword_path=tmp_path / "multiword.txt",
        audit_path=tmp_path / "audit.tsv",
        report_path=tmp_path / "report.md",
    )
    assert len(records) == 48
    assert {record["join_status"] for record in records} == {phase41.JOINED}
    with (tmp_path / "audit.tsv").open(encoding="utf-8", newline="") as handle:
        audit = list(csv.DictReader(handle, delimiter="\t"))
    assert len(audit) == 48
    assert {row["join_status"] for row in audit} == {phase41.JOINED}
    assert prior_artifact_hashes() == before


def test_join_uses_document_and_token_not_lemma() -> None:
    selection = [{
        "document_id": "0000007", "token_id": "020", "english_lemma": "AI",
        "english_c7_pos": "NN1", "selection_outcome": "AGREED_SINGLE_WORD_CANDIDATE",
    }]
    source = {
        ("0000003", "070"): [{"english_lemma": "AI", "english_c7_pos": "NN1", "english_usas_tags": "B3 Y2"}],
        ("0000007", "020"): [{"english_lemma": "AI", "english_c7_pos": "NN1", "english_usas_tags": "X4.2"}],
    }
    enriched = phase41.enrich_records(selection, source)
    assert enriched[0]["join_status"] == phase41.JOINED
    assert enriched[0]["source_english_usas_tags"] == "X4.2"


def test_consensus_and_multiword_outputs_have_expected_counts_and_usas_tags(tmp_path: Path) -> None:
    records = phase41.enrich_records(phase41.read_phase31_records(), phase41.read_english_source())
    consensus_path = tmp_path / "consensus.txt"
    multiword_path = tmp_path / "multiword.txt"
    phase41.write_consensus(records, consensus_path)
    phase41.write_multiword(records, multiword_path)

    consensus_rows = pipe_data_rows(consensus_path)
    multiword_rows = pipe_data_rows(multiword_path)
    assert len(consensus_rows) == 16
    assert len(multiword_rows) == 5
    assert all(row[2] and row[5] for row in consensus_rows)
    assert all(row[3] and row[7] for row in multiword_rows)


def test_phase41_never_uses_the_urdu_semantic_lexicon() -> None:
    source = Path(phase41.__file__).read_text(encoding="utf-8").lower()
    assert "urdu_semantic_lexicon" not in source
