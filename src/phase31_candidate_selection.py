"""Phase 3.1 read-only comparison of Phase 3 model-output evidence."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PHASE3_BENCHMARK_PATH = ROOT / "data" / "experiments" / "phase3_model_benchmark.tsv"
SELECTION_PATH = ROOT / "data" / "experiments" / "phase31_candidate_selection.tsv"
MULTIWORD_PATH = ROOT / "outputs" / "phase31_multiword_urdu_lexical_expressions.txt"
REPORT_PATH = ROOT / "outputs" / "reports" / "phase31_candidate_selection_report.md"

CONTENT_CATEGORIES = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV"})
NLLB_PROVIDER = "nllb_200_local"
INDICTRANS_PROVIDER = "indictrans2_200m_local"

SELECTION_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos",
    "projected_cle_urdu_pos", "projected_urdu_broad_pos",
    "nllb_normalized_urdu_candidate", "nllb_eligibility_status",
    "indictrans_normalized_urdu_candidate", "indictrans_eligibility_status",
    "selection_outcome", "selected_provider", "selected_urdu_candidate", "evidence_note",
]


def read_phase3_rows(path: Path = PHASE3_BENCHMARK_PATH) -> list[dict[str, str]]:
    """Read Phase 3 TSV rows without altering the source benchmark."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _is_projected_one_word_candidate(row: dict[str, str]) -> bool:
    return (
        row["english_broad_pos"] in CONTENT_CATEGORIES
        and row["urdu_script_output"] == "YES"
        and row["single_word_candidate"] == "YES"
        and row["eligibility_status"] == "LEXICAL_CANDIDATE"
    )


def _is_urdu_multiword(row: dict[str, str]) -> bool:
    return row["urdu_script_output"] == "YES" and row["single_word_candidate"] == "NO"


def _record_from_pair(rows: list[dict[str, str]]) -> dict[str, str]:
    """Classify one source token from its NLLB and IndicTrans2 evidence rows."""
    by_provider = {row["provider_id"]: row for row in rows}
    if set(by_provider) != {NLLB_PROVIDER, INDICTRANS_PROVIDER}:
        raise ValueError(f"Expected one row from each provider, got {sorted(by_provider)}")
    nllb = by_provider[NLLB_PROVIDER]
    indic = by_provider[INDICTRANS_PROVIDER]
    if any(row[key] != nllb[key] for row in rows for key in (
        "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos",
        "projected_cle_urdu_pos", "projected_urdu_broad_pos",
    )):
        raise ValueError(f"Provider rows disagree on source metadata for {nllb['document_id']}:{nllb['token_id']}")

    nllb_one_word = _is_projected_one_word_candidate(nllb)
    indic_one_word = _is_projected_one_word_candidate(indic)
    nllb_multiword = _is_urdu_multiword(nllb)
    indic_multiword = _is_urdu_multiword(indic)
    category = nllb["english_broad_pos"]
    selected_provider = ""
    selected_candidate = ""

    if category not in CONTENT_CATEGORIES:
        outcome = "GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW"
        note = "Outside the content-category projected lexical output."
    elif nllb_one_word and indic_one_word and (
        nllb["normalized_urdu_candidate"] == indic["normalized_urdu_candidate"]
    ):
        outcome = "AGREED_SINGLE_WORD_CANDIDATE"
        selected_provider = "BOTH"
        selected_candidate = nllb["normalized_urdu_candidate"]
        note = "Both providers supplied the same Urdu-script projected one-word candidate."
    elif nllb_one_word and not indic_one_word and (
        indic_multiword or indic["urdu_script_output"] == "NO"
    ):
        outcome = "NLLB_PREFERRED_PROJECTED_CANDIDATE"
        selected_provider = "NLLB"
        selected_candidate = nllb["normalized_urdu_candidate"]
        note = "NLLB supplied the only projected one-word candidate; IndicTrans2 was multiword or non-Urdu-script."
    elif indic_one_word and not nllb_one_word and (
        nllb_multiword or nllb["urdu_script_output"] == "NO" or not nllb["normalized_urdu_candidate"]
    ):
        outcome = "INDICTRANS_PREFERRED_PROJECTED_CANDIDATE"
        selected_provider = "INDICTRANS2"
        selected_candidate = indic["normalized_urdu_candidate"]
        note = "IndicTrans2 supplied the only projected one-word candidate; NLLB was multiword, non-Urdu-script, or empty."
    elif nllb_multiword or indic_multiword:
        outcome = "MULTIWORD_LEXICAL_EXPRESSION_REVIEW"
        note = "Urdu-script multiword expression retained for the separate dictionary section."
    elif nllb_one_word and indic_one_word:
        outcome = "MODEL_DISAGREEMENT_REVIEW"
        note = "Both providers supplied different projected one-word candidates."
    else:
        outcome = "GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW"
        note = "No projected one-word candidate was selected from the model evidence."

    return {
        "document_id": nllb["document_id"],
        "token_id": nllb["token_id"],
        "english_lemma": nllb["english_lemma"],
        "english_c7_pos": nllb["english_c7_pos"],
        "english_broad_pos": category,
        "projected_cle_urdu_pos": nllb["projected_cle_urdu_pos"],
        "projected_urdu_broad_pos": nllb["projected_urdu_broad_pos"],
        "nllb_normalized_urdu_candidate": nllb["normalized_urdu_candidate"],
        "nllb_eligibility_status": nllb["eligibility_status"],
        "indictrans_normalized_urdu_candidate": indic["normalized_urdu_candidate"],
        "indictrans_eligibility_status": indic["eligibility_status"],
        "selection_outcome": outcome,
        "selected_provider": selected_provider,
        "selected_urdu_candidate": selected_candidate,
        "evidence_note": note,
    }


def build_selection_records(path: Path = PHASE3_BENCHMARK_PATH) -> list[dict[str, str]]:
    """Combine exactly two Phase 3 provider rows into one record per English token."""
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in read_phase3_rows(path):
        grouped[(row["document_id"], row["token_id"])].append(row)
    return [_record_from_pair(rows) for _, rows in sorted(grouped.items())]


def write_tsv(records: list[dict[str, str]], path: Path = SELECTION_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SELECTION_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return path


def write_multiword_expressions(records: list[dict[str, str]], path: Path = MULTIWORD_PATH) -> Path:
    """Export review-only Urdu multiword expressions outside the one-word lexicon."""
    rows = [record for record in records if record["selection_outcome"] == "MULTIWORD_LEXICAL_EXPRESSION_REVIEW"]
    lines = [
        "# Phase 3.1 Urdu multiword lexical expressions",
        "# Review-only proposals for a separate dictionary section; not one-word lexical output.",
        "document_id\ttoken_id\tenglish_lemma\tnllb_candidate\tindictrans_candidate",
    ]
    lines.extend(
        "\t".join((
            row["document_id"], row["token_id"], row["english_lemma"],
            row["nllb_normalized_urdu_candidate"], row["indictrans_normalized_urdu_candidate"],
        ))
        for row in rows
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def write_report(records: list[dict[str, str]], path: Path = REPORT_PATH) -> Path:
    """Describe evidence-only candidate outcomes without changing prior phases."""
    counts = Counter(record["selection_outcome"] for record in records)
    one_word = [r for r in records if r["selection_outcome"] in {
        "AGREED_SINGLE_WORD_CANDIDATE", "NLLB_PREFERRED_PROJECTED_CANDIDATE", "INDICTRANS_PREFERRED_PROJECTED_CANDIDATE",
    }]
    multiword = [r for r in records if r["selection_outcome"] == "MULTIWORD_LEXICAL_EXPRESSION_REVIEW"]
    disagreements = [r for r in records if r["selection_outcome"] == "MODEL_DISAGREEMENT_REVIEW"]
    permanent_review = [r for r in records if r["selection_outcome"] == "GRAMMAR_OR_UNSAFE_CATEGORY_REVIEW"]

    def rows_for(items: list[dict[str, str]]) -> str:
        return "\n".join(
            f"| {r['document_id']} | {r['token_id']} | {r['english_lemma']} | {r['nllb_normalized_urdu_candidate'] or '—'} | {r['indictrans_normalized_urdu_candidate'] or '—'} | {r['selection_outcome']} |"
            for r in items
        ) or "| — | — | None | — | — | — |"

    report = f"""# Phase 3.1: Model-output comparison and candidate-selection report

Phase 3.1 reads `data/experiments/phase3_model_benchmark.tsv` only. Outcomes are evidence-only comparisons of local model output and projected English-origin categories; they do not alter earlier phases.

| Outcome | Count |
| --- | ---: |
{chr(10).join(f"| {outcome} | {count} |" for outcome, count in sorted(counts.items()))}

## One-word projected candidates

These are projected one-word candidates only; they are not inserted into an existing lexicon by this phase.

| Document ID | Token ID | English lemma | NLLB | IndicTrans2 | Outcome |
| --- | --- | --- | --- | --- | --- |
{rows_for(one_word)}

## Multiword lexical expressions for a separate dictionary section

These Urdu-script multiword expressions are exported to `outputs/phase31_multiword_urdu_lexical_expressions.txt`. They are kept outside the one-word lexical output.

| Document ID | Token ID | English lemma | NLLB | IndicTrans2 | Outcome |
| --- | --- | --- | --- | --- | --- |
{rows_for(multiword)}

## Unresolved model disagreements

| Document ID | Token ID | English lemma | NLLB | IndicTrans2 | Outcome |
| --- | --- | --- | --- | --- | --- |
{rows_for(disagreements)}

## Permanent grammar or unsafe-category review rows

| Document ID | Token ID | English lemma | NLLB | IndicTrans2 | Outcome |
| --- | --- | --- | --- | --- | --- |
{rows_for(permanent_review)}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8", newline="\n")
    return path


def run(
    benchmark_path: Path = PHASE3_BENCHMARK_PATH,
    selection_path: Path = SELECTION_PATH,
    multiword_path: Path = MULTIWORD_PATH,
    report_path: Path = REPORT_PATH,
) -> list[dict[str, str]]:
    records = build_selection_records(benchmark_path)
    write_tsv(records, selection_path)
    write_multiword_expressions(records, multiword_path)
    write_report(records, report_path)
    return records


def main() -> int:
    records = run()
    for outcome, count in sorted(Counter(r["selection_outcome"] for r in records).items()):
        print(f"{outcome}: {count}")
    print(f"Comparison records: {len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
