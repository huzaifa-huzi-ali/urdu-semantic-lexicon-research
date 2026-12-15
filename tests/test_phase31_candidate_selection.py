from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from src import phase31_candidate_selection as phase31


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def earlier_artifact_hashes() -> dict[str, str]:
    """Hash all files outside Phase 3.1 to protect prior phases and outputs."""
    candidates = [
        phase31.ROOT / "src", phase31.ROOT / "config", phase31.ROOT / "docs",
        phase31.ROOT / "data", phase31.ROOT / "outputs", phase31.ROOT / "tests",
        phase31.ROOT / "README.md", phase31.ROOT / "requirements.txt",
        phase31.ROOT / "Urdu_Lexicon_Projection_Research_Specification.md",
    ]
    paths: list[Path] = []
    for candidate in candidates:
        paths.extend(candidate.rglob("*") if candidate.is_dir() else [candidate])
    return {
        str(path.relative_to(phase31.ROOT)): digest(path)
        for path in paths
        if "phase31" not in path.name.lower() and "__pycache__" not in path.parts
        and path.is_file()
    }


def test_phase31_builds_one_record_per_original_token_and_preserves_phase3(tmp_path: Path) -> None:
    phase3_before = digest(phase31.PHASE3_BENCHMARK_PATH)
    earlier_before = earlier_artifact_hashes()
    records = phase31.run(
        selection_path=tmp_path / "selection.tsv",
        multiword_path=tmp_path / "multiword.txt",
        report_path=tmp_path / "report.md",
    )

    with (tmp_path / "selection.tsv").open(encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle, delimiter="\t"))
    assert len(records) == len(written) == 48
    assert len({(row["document_id"], row["token_id"]) for row in records}) == 48
    assert phase3_before == digest(phase31.PHASE3_BENCHMARK_PATH)
    assert earlier_artifact_hashes() == earlier_before


def test_phase31_assigns_only_the_documented_evidence_outcomes() -> None:
    records = phase31.build_selection_records()
    allowed = {
        "AGREED_SINGLE_WORD_CANDIDATE",
        "NLLB_PREFERRED_PROJECTED_CANDIDATE",
        "INDICTRANS_PREFERRED_PROJECTED_CANDIDATE",
        "MULTIWORD_LEXICAL_EXPRESSION_REVIEW",
        "MODEL_DISAGREEMENT_REVIEW",
        "GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW",
    }
    assert {row["selection_outcome"] for row in records}.issubset(allowed)
    assert all(
        row["english_broad_pos"] in phase31.CONTENT_CATEGORIES
        for row in records
        if row["selection_outcome"] != "GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW"
    )


def test_phase31_exports_multiword_rows_separately_and_report_sections(tmp_path: Path) -> None:
    records = phase31.build_selection_records()
    multiword_path = tmp_path / "multiword.txt"
    report_path = tmp_path / "report.md"
    phase31.write_multiword_expressions(records, multiword_path)
    phase31.write_report(records, report_path)

    multiword_text = multiword_path.read_text(encoding="utf-8")
    report = report_path.read_text(encoding="utf-8")
    assert "separate dictionary section" in multiword_text
    assert "## One-word projected candidates" in report
    assert "## Multiword lexical expressions for a separate dictionary section" in report
    assert "## Unresolved model disagreements" in report
    assert "## Permanent grammar or unsafe-category review rows" in report


def test_phase31_does_not_use_the_urdu_semantic_lexicon_or_banned_labels() -> None:
    source = Path(phase31.__file__).read_text(encoding="utf-8").lower()
    assert "urdu_semantic_lexicon" not in source
    banned = {"verified", "confirmed", "gold", "correct", "pos-matched"}
    assert all(label not in source for label in banned)
