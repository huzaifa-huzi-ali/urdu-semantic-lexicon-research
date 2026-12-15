"""Summarize the projected C7-to-CLE crosswalk used by the active pipeline."""
from __future__ import annotations

import csv
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "data" / "experiments" / "projected_bilingual_lexicon_audit.tsv"
CROSSWALK_PATH = ROOT / "config" / "english_c7_to_projected_cle_pos.json"
COMPATIBILITY_PATH = ROOT / "config" / "c7_cle_compatibility_rules.json"
REPORT_PATH = ROOT / "outputs" / "reports" / "pos_crosswalk_report.md"


def read_audit(path: Path = AUDIT_PATH) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_crosswalk(path: Path = CROSSWALK_PATH) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_compatibility(path: Path = COMPATIBILITY_PATH) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))["rules"]


def crosswalk_summary(rows: list[dict[str, str]]) -> dict[str, object]:
    compatibility = load_compatibility()
    by_broad = Counter(row["english_broad_pos"] for row in rows)
    return {
        "records": len(rows),
        "broad_counts": dict(sorted(by_broad.items())),
        "compatible_rows": sum(count for broad, count in by_broad.items() if compatibility.get(broad) == "COMPATIBLE"),
        "review_required_rows": sum(count for broad, count in by_broad.items() if compatibility.get(broad) == "REVIEW_REQUIRED"),
    }


def write_report(summary: dict[str, object], path: Path = REPORT_PATH) -> Path:
    crosswalk = load_crosswalk()["broad_projection"]
    rows = "\n".join(
        f"| {broad} | {entry['projected_cle_urdu_pos'] or '—'} | {entry['projected_urdu_broad_pos'] or '—'} | {entry['mapping_status']} |"
        for broad, entry in crosswalk.items()
    )
    report = f"""# C7-to-CLE Projected POS Crosswalk Report

This report documents the broad-category projection used in the active isolated-token pipeline. It does not establish an independently observed POS for any generated Urdu candidate.

- Audit rows summarized: {summary['records']}
- Broad-category compatible rows: {summary['compatible_rows']}
- Review-required rows: {summary['review_required_rows']}

| English broad POS | Projected CLE Urdu POS | Projected Urdu broad POS | Mapping status |
| --- | --- | --- | --- |
{rows}

The representative CLE code is projected from English C7 evidence. Detailed CLAWS C7 and CLE codes are not asserted to be identical. `DET`, `NUM`, and `OTHER` have no safe one-to-one projected CLE code and remain review-required.

This pipeline translates isolated lemmas only. Actual Urdu POS observation requires authentic Urdu sentences and a contextual Urdu POS tagger or expert annotation in a future study. No external lexical lookup is performed.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8", newline="\n")
    return path


def run() -> dict[str, object]:
    summary = crosswalk_summary(read_audit())
    write_report(summary)
    return summary


def main() -> int:
    summary = run()
    print(
        f"Audit rows summarized: {summary['records']}\n"
        f"Broad-category compatible rows: {summary['compatible_rows']}\n"
        f"Review-required rows: {summary['review_required_rows']}\n"
        f"Report: {REPORT_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
