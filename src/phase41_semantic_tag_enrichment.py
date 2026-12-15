"""Phase 4.1 exact-key semantic-tag enrichment from English source evidence."""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PHASE31_PATH = ROOT / "data" / "experiments" / "phase31_candidate_selection.tsv"
ENGLISH_SOURCE_PATH = ROOT / "data" / "raw" / "english_semantic_lexicon.txt"
CONSENSUS_PATH = ROOT / "outputs" / "phase41_consensus_projected_semantic_lexicon.txt"
MULTIWORD_PATH = ROOT / "outputs" / "phase41_multiword_projected_semantic_expressions.txt"
AUDIT_PATH = ROOT / "data" / "experiments" / "phase41_semantic_tag_join_audit.tsv"
REPORT_PATH = ROOT / "outputs" / "reports" / "phase41_semantic_tag_enrichment_report.md"

SOURCE_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(.+?)\s*$")
JOINED = "JOINED_EXACTLY_ON_DOCUMENT_AND_TOKEN"
NOT_FOUND = "SOURCE_RECORD_NOT_FOUND"
DUPLICATE = "DUPLICATE_SOURCE_KEY_ERROR"
AUDIT_COLUMNS = [
    "document_id", "token_id", "english_lemma", "source_english_usas_tags",
    "selection_outcome", "join_status",
]


def read_phase31_records(path: Path = PHASE31_PATH) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_english_source(path: Path = ENGLISH_SOURCE_PATH) -> dict[tuple[str, str], list[dict[str, str]]]:
    """Parse independent English token rows, keyed only by document and token."""
    source: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if "semantic tags" in line.lower() or set(line.strip()) == {"-"}:
            continue
        match = SOURCE_ROW.match(line)
        if match:
            document_id, token_id, c7_pos, lemma, tags = match.groups()
            source[(document_id, token_id)].append({
                "english_lemma": lemma,
                "english_c7_pos": c7_pos,
                "english_usas_tags": " ".join(tags.split()),
            })
    return source


def enrich_records(
    selection_records: list[dict[str, str]],
    source_records: dict[tuple[str, str], list[dict[str, str]]],
) -> list[dict[str, str]]:
    """Attach tags only when exactly one matching document/token source row exists."""
    enriched = []
    for record in selection_records:
        source_matches = source_records.get((record["document_id"], record["token_id"]), [])
        if len(source_matches) == 1:
            source = source_matches[0]
            join_status = JOINED
            tags = source["english_usas_tags"]
        elif not source_matches:
            join_status = NOT_FOUND
            tags = ""
        else:
            join_status = DUPLICATE
            tags = ""
        enriched.append({
            **record,
            "source_english_usas_tags": tags,
            "projected_urdu_usas_tags": tags,
            "join_status": join_status,
        })
    return enriched


def _pipe_table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join([
        " | ".join(headers),
        " | ".join("---" for _ in headers),
        *(" | ".join(row) for row in rows),
    ])


def write_consensus(records: list[dict[str, str]], path: Path = CONSENSUS_PATH) -> Path:
    selected = [r for r in records if r["selection_outcome"] == "AGREED_SINGLE_WORD_CANDIDATE" and r["join_status"] == JOINED]
    headers = [
        "English Lemma", "English C7 POS", "English USAS Tags", "Urdu Candidate",
        "Projected CLE Urdu POS", "Projected Urdu USAS Tags",
    ]
    rows = [[
        r["english_lemma"], r["english_c7_pos"], r["source_english_usas_tags"],
        r["selected_urdu_candidate"], r["projected_cle_urdu_pos"], r["projected_urdu_usas_tags"],
    ] for r in selected]
    text = (
        "# Phase 4.1 consensus projected semantic lexicon\n"
        "# Urdu POS and semantic tags are English-origin projected labels; they are not independently observed Urdu annotations.\n\n"
        + _pipe_table(headers, rows) + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_multiword(records: list[dict[str, str]], path: Path = MULTIWORD_PATH) -> Path:
    selected = [r for r in records if r["selection_outcome"] == "MULTIWORD_LEXICAL_EXPRESSION_REVIEW" and r["join_status"] == JOINED]
    headers = [
        "Document ID", "Token ID", "English Lemma", "English USAS Tags", "NLLB Output",
        "IndicTrans2 Output", "Projected CLE Urdu POS", "Projected Urdu USAS Tags",
    ]
    rows = [[
        r["document_id"], r["token_id"], r["english_lemma"], r["source_english_usas_tags"],
        r["nllb_normalized_urdu_candidate"], r["indictrans_normalized_urdu_candidate"],
        r["projected_cle_urdu_pos"], r["projected_urdu_usas_tags"],
    ] for r in selected]
    text = (
        "# Phase 4.1 multiword projected semantic expressions\n"
        "# Review-only multiword-expression output; excluded from one-word lexical output.\n\n"
        + _pipe_table(headers, rows) + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_audit(records: list[dict[str, str]], path: Path = AUDIT_PATH) -> Path:
    audit_rows = [{column: record.get(column, "") for column in AUDIT_COLUMNS} for record in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit_rows)
    return path


def write_report(records: list[dict[str, str]], path: Path = REPORT_PATH) -> Path:
    joins = Counter(record["join_status"] for record in records)
    consensus = sum(record["selection_outcome"] == "AGREED_SINGLE_WORD_CANDIDATE" and record["join_status"] == JOINED for record in records)
    multiword = sum(record["selection_outcome"] == "MULTIWORD_LEXICAL_EXPRESSION_REVIEW" and record["join_status"] == JOINED for record in records)
    failures = len(records) - joins[JOINED]
    report = f"""# Phase 4.1 semantic-tag enrichment report

Phase 4.1 joins Phase 3.1 records to English source records only by exact `document_id` and `token_id`. It does not reconstruct sentences or use Urdu lexical resources.

| Measure | Count |
| --- | ---: |
| Total Phase 3.1 rows | {len(records)} |
| Exact joins | {joins[JOINED]} |
| Failures | {failures} |
| Consensus semantic entries | {consensus} |
| Multiword semantic-expression proposals | {multiword} |

Semantic tags are copied projections from the matching English source record, not Urdu ground truth.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8", newline="\n")
    return path


def run(
    phase31_path: Path = PHASE31_PATH,
    english_source_path: Path = ENGLISH_SOURCE_PATH,
    consensus_path: Path = CONSENSUS_PATH,
    multiword_path: Path = MULTIWORD_PATH,
    audit_path: Path = AUDIT_PATH,
    report_path: Path = REPORT_PATH,
) -> list[dict[str, str]]:
    records = enrich_records(read_phase31_records(phase31_path), read_english_source(english_source_path))
    write_consensus(records, consensus_path)
    write_multiword(records, multiword_path)
    write_audit(records, audit_path)
    write_report(records, report_path)
    return records


def main() -> int:
    records = run()
    joins = Counter(record["join_status"] for record in records)
    print(f"Phase 3.1 rows: {len(records)}")
    print(f"Exact joins: {joins[JOINED]}")
    print(f"Failures: {len(records) - joins[JOINED]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
