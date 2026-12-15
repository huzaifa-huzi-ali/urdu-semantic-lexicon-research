from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from src import phase4_consolidation as phase4


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prior_artifact_hashes() -> dict[str, str]:
    candidates = [
        phase4.ROOT / "src", phase4.ROOT / "config", phase4.ROOT / "docs",
        phase4.ROOT / "data", phase4.ROOT / "outputs", phase4.ROOT / "tests",
        phase4.ROOT / "README.md", phase4.ROOT / "requirements.txt",
        phase4.ROOT / "Urdu_Lexicon_Projection_Research_Specification.md",
    ]
    paths: list[Path] = []
    for candidate in candidates:
        paths.extend(candidate.rglob("*") if candidate.is_dir() else [candidate])
    return {
        str(path.relative_to(phase4.ROOT)): digest(path)
        for path in paths
        if path.is_file() and "phase4" not in path.name.lower() and "__pycache__" not in path.parts
    }


def pipe_data_rows(path: Path) -> list[str]:
    return [
        line for line in path.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#") and "---" not in line
    ][1:]


def test_phase4_accounts_for_every_phase31_record_once_and_preserves_prior_artifacts(tmp_path: Path) -> None:
    before = prior_artifact_hashes()
    records = phase4.run(
        consensus_path=tmp_path / "consensus.txt",
        multiword_path=tmp_path / "multiword.txt",
        queue_path=tmp_path / "queue.tsv",
        report_path=tmp_path / "report.md",
    )
    assert len(records) == 48
    assert sum(
        row["selection_outcome"] in phase4.OUTCOMES for row in records
    ) == 48
    assert prior_artifact_hashes() == before


def test_phase4_output_counts_and_queue_columns(tmp_path: Path) -> None:
    consensus = tmp_path / "consensus.txt"
    multiword = tmp_path / "multiword.txt"
    queue = tmp_path / "queue.tsv"
    report = tmp_path / "report.md"
    phase4.run(consensus_path=consensus, multiword_path=multiword, queue_path=queue, report_path=report)

    assert len(pipe_data_rows(consensus)) == 16
    assert len(pipe_data_rows(multiword)) == 5
    with queue.open(encoding="utf-8", newline="") as handle:
        queue_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(queue_rows) == 6
    assert list(queue_rows[0]) == phase4.QUEUE_COLUMNS
    assert all(not row[column] for row in queue_rows for column in (
        "third_model_candidate", "external_dictionary_candidate", "selected_candidate",
        "selection_reason", "reviewer_status",
    ))
    report_text = report.read_text(encoding="utf-8")
    assert "| AGREED_SINGLE_WORD_CANDIDATE | 16 |" in report_text
    assert "| MULTIWORD_LEXICAL_EXPRESSION_REVIEW | 5 |" in report_text
    assert "| MODEL_DISAGREEMENT_REVIEW | 6 |" in report_text
    assert "| GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW | 21 |" in report_text


def test_phase4_uses_only_phase31_input_and_no_urdu_semantic_lexicon() -> None:
    source = Path(phase4.__file__).read_text(encoding="utf-8").lower()
    assert "phase31_candidate_selection.tsv" in source
    assert "urdu_semantic_lexicon" not in source
