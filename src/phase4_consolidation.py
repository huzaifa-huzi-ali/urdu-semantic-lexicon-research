"""Phase 4 read-only consolidation of Phase 3.1 comparison records."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PHASE31_PATH = ROOT / "data" / "experiments" / "phase31_candidate_selection.tsv"
CONSENSUS_PATH = ROOT / "outputs" / "phase4_consensus_one_word_lexicon.txt"
MULTIWORD_PATH = ROOT / "outputs" / "phase4_multiword_lexical_expressions.txt"
QUEUE_PATH = ROOT / "data" / "experiments" / "phase4_disagreement_evaluation_queue.tsv"
REPORT_PATH = ROOT / "outputs" / "reports" / "phase4_consolidation_report.md"

OUTCOMES = (
    "AGREED_SINGLE_WORD_CANDIDATE",
    "NLLB_PREFERRED_PROJECTED_CANDIDATE",
    "INDICTRANS_PREFERRED_PROJECTED_CANDIDATE",
    "MULTIWORD_LEXICAL_EXPRESSION_REVIEW",
    "MODEL_DISAGREEMENT_REVIEW",
    "GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW",
)
QUEUE_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos",
    "nllb_normalized_urdu_candidate", "indictrans_normalized_urdu_candidate",
    "projected_cle_urdu_pos", "projected_urdu_broad_pos",
    "third_model_candidate", "external_dictionary_candidate", "selected_candidate",
    "selection_reason", "reviewer_status",
]


def read_phase31_records(path: Path = PHASE31_PATH) -> list[dict[str, str]]:
    """Read the Phase 3.1 TSV without modifying it or earlier artifacts."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _pipe_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [" | ".join(headers), " | ".join("---" for _ in headers)]
    lines.extend(" | ".join(row) for row in rows)
    return "\n".join(lines)


def write_consensus(records: list[dict[str, str]], path: Path = CONSENSUS_PATH) -> Path:
    """Write only the Phase 3.1 consensus one-word rows."""
    selected = [r for r in records if r["selection_outcome"] == "AGREED_SINGLE_WORD_CANDIDATE"]
    headers = [
        "English Lemma", "English C7 POS", "English USAS Tags", "Urdu Candidate",
        "Projected CLE Urdu POS", "Projected Urdu USAS Tags",
    ]
    rows = [
        [
            r["english_lemma"], r["english_c7_pos"], "", r["selected_urdu_candidate"],
            r["projected_cle_urdu_pos"], "",
        ]
        for r in selected
    ]
    text = (
        "# Phase 4 consensus one-word lexicon\n"
        "# POS and USAS tags are English-origin projected labels, not independently verified Urdu annotations.\n"
        "# USAS fields are blank because Phase 3.1 does not carry USAS-tag columns.\n\n"
        + _pipe_table(headers, rows) + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_multiword(records: list[dict[str, str]], path: Path = MULTIWORD_PATH) -> Path:
    """Write review-only Phase 3.1 multiword proposals with both model outputs."""
    selected = [r for r in records if r["selection_outcome"] == "MULTIWORD_LEXICAL_EXPRESSION_REVIEW"]
    headers = ["Document ID", "Token ID", "English Lemma", "NLLB Output", "IndicTrans2 Output", "Projected CLE Urdu POS"]
    rows = [
        [
            r["document_id"], r["token_id"], r["english_lemma"],
            r["nllb_normalized_urdu_candidate"], r["indictrans_normalized_urdu_candidate"],
            r["projected_cle_urdu_pos"],
        ]
        for r in selected
    ]
    text = (
        "# Phase 4 multiword lexical expressions\n"
        "# Review-only multiword lexical-expression proposals; excluded from one-word lexical output.\n\n"
        + _pipe_table(headers, rows) + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_disagreement_queue(records: list[dict[str, str]], path: Path = QUEUE_PATH) -> Path:
    """Create blank evaluation fields for unresolved Phase 3.1 disagreements."""
    selected = [r for r in records if r["selection_outcome"] == "MODEL_DISAGREEMENT_REVIEW"]
    queue_rows = [{
        "document_id": r["document_id"],
        "token_id": r["token_id"],
        "english_lemma": r["english_lemma"],
        "english_c7_pos": r["english_c7_pos"],
        "english_broad_pos": r["english_broad_pos"],
        "nllb_normalized_urdu_candidate": r["nllb_normalized_urdu_candidate"],
        "indictrans_normalized_urdu_candidate": r["indictrans_normalized_urdu_candidate"],
        "projected_cle_urdu_pos": r["projected_cle_urdu_pos"],
        "projected_urdu_broad_pos": r["projected_urdu_broad_pos"],
        "third_model_candidate": "",
        "external_dictionary_candidate": "",
        "selected_candidate": "",
        "selection_reason": "",
        "reviewer_status": "",
    } for r in selected]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUEUE_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(queue_rows)
    return path


def write_report(records: list[dict[str, str]], path: Path = REPORT_PATH) -> Path:
    """Report Phase 3.1 outcome counts without changing the source selection file."""
    counts = Counter(record["selection_outcome"] for record in records)
    outcome_rows = "\n".join(f"| {outcome} | {counts[outcome]} |" for outcome in OUTCOMES)
    report = f"""# Phase 4 consolidation report

Phase 4 reads `data/experiments/phase31_candidate_selection.tsv` only. It is a read-only derivative and does not alter preceding phases.

| Phase 3.1 outcome | Count |
| --- | ---: |
{outcome_rows}

The {counts['AGREED_SINGLE_WORD_CANDIDATE']} consensus rows are separate from {counts['MULTIWORD_LEXICAL_EXPRESSION_REVIEW']} multiword lexical-expression proposals, {counts['MODEL_DISAGREEMENT_REVIEW']} disagreement rows, and {counts['GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW']} grammar/unsafe rows. One-word consensus output, multiword proposals, and the disagreement evaluation queue are separate deliverables.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8", newline="\n")
    return path


def run(
    phase31_path: Path = PHASE31_PATH,
    consensus_path: Path = CONSENSUS_PATH,
    multiword_path: Path = MULTIWORD_PATH,
    queue_path: Path = QUEUE_PATH,
    report_path: Path = REPORT_PATH,
) -> list[dict[str, str]]:
    records = read_phase31_records(phase31_path)
    write_consensus(records, consensus_path)
    write_multiword(records, multiword_path)
    write_disagreement_queue(records, queue_path)
    write_report(records, report_path)
    return records


def main() -> int:
    records = run()
    counts = Counter(record["selection_outcome"] for record in records)
    for outcome in OUTCOMES:
        print(f"{outcome}: {counts[outcome]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
