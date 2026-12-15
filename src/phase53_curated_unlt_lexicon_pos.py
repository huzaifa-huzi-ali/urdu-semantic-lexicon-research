"""Direct exact-lemma lookup against the supplied UNLT Urdu POS lexicon.

This module intentionally does not import or invoke the Phase 5.2 HMM adapter
or Qwen. Phase 5.2 is read only to provide fallback/reference fields on misses.
"""
from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from src.lexicon_projection import broad_pos as c7_broad_pos

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/phase53_curated_unlt_lexicon_config.json"
AUDIT_PATH = ROOT / "data/experiments/phase53_curated_unlt_lexicon_pos_audit.tsv"
REVIEW_PATH = ROOT / "data/experiments/phase53_curated_unlt_lexicon_review_queue.tsv"
SUPPORTED_PATH = ROOT / "outputs/phase53_curated_unlt_pos_supported_lexicon.tsv"
REPORT_PATH = ROOT / "outputs/reports/phase53_curated_unlt_lexicon_report.md"
AUDIT_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos",
    "english_usas_tags", "nllb_selected_urdu_candidate", "curated_raw_urdu_lemma",
    "curated_raw_pos", "curated_all_pos_labels", "curated_broad_pos",
    "broad_pos_comparison", "phase53_status", "phase52_status",
    "phase52_observed_hmm_pos", "evidence_source", "notes", "source_group",
]
SUPPORTED_STATUS = "CURATED_UNLT_LEXICON_POS_SUPPORTED"
MISMATCH_STATUS = "CURATED_UNLT_LEXICON_POS_MISMATCH"
AMBIGUOUS_STATUS = "CURATED_UNLT_LEXICON_POS_AMBIGUOUS"
NOT_FOUND_STATUS = "CURATED_UNLT_LEXICON_NOT_FOUND"
TAGSET_REVIEW_STATUS = "CURATED_UNLT_LEXICON_TAGSET_REVIEW"
STATUSES = (SUPPORTED_STATUS, MISMATCH_STATUS, AMBIGUOUS_STATUS, NOT_FOUND_STATUS, TAGSET_REVIEW_STATUS)

# Direct lexical mapping for the tag labels actually documented by the
# referenced CLE Urdu POS 0.3 inventory. Labels not listed remain review-only.
URDU_BROAD = {
    "NN": "NOUN", "NNP": "PROPN", "VBI": "VERB", "VBF": "VERB",
    "AUXA": "AUX", "AUXP": "AUX", "AUXT": "AUX", "AUXM": "AUX",
    "JJ": "ADJ", "RB": "ADV",
    "PRP": "PRON", "PDM": "PRON", "PRS": "PRON", "PRD": "PRON",
    "PRR": "PRON", "PRF": "PRON", "APNA": "PRON",
    "PRE": "ADP", "PSP": "ADP",
    "CC": "CONJ", "SC": "CONJ", "SCK": "CONJ", "SCP": "CONJ",
    "NEG": "PART", "PRT": "PART", "VALA": "PART",
    "Q": "NUM", "CD": "NUM", "OD": "NUM", "FR": "NUM", "QM": "NUM",
    "FF": "OTHER",
}


def nfc(value: str) -> str:
    """Comparison-only Unicode NFC; no spelling or surface normalization."""
    return unicodedata.normalize("NFC", value)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_curated(path: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Read raw lemma/POS pairs; retain first-seen distinct raw label order."""
    lookup: dict[str, list[str]] = defaultdict(list)
    raw_spelling: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row_num, fields in enumerate(csv.reader(handle, delimiter="\t"), 1):
            if len(fields) != 2:
                raise ValueError(f"Expected 2 tab-separated columns at row {row_num}")
            lemma, pos = fields
            key = nfc(lemma)
            raw_spelling.setdefault(key, lemma)
            if pos not in lookup[key]:
                lookup[key].append(pos)
    return dict(lookup), raw_spelling


def candidate_rows(content_path: Path, function_path: Path) -> list[dict[str, str]]:
    rows = read_tsv(content_path) + read_tsv(function_path)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row["document_id"], row["token_id"])
        if key in seen:
            raise ValueError(f"Duplicate Phase 5.2 source identity: {key}")
        seen.add(key)
        row["english_broad_pos"] = c7_broad_pos(row["english_c7_pos"])
    return rows


def build_audit(candidates: list[dict[str, str]], curated: dict[str, list[str]],
                raw_spelling: dict[str, str], phase52_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    phase52 = {(r["document_id"], r["token_id"]): r for r in phase52_rows}
    output: list[dict[str, str]] = []
    for source in candidates:
        candidate = source["nllb_urdu_candidate"]
        key = nfc(candidate)
        tags = curated.get(key, [])
        fallback = phase52.get((source["document_id"], source["token_id"]), {})
        # A Phase 5.2 row is referenceable only if its unchanged source candidate agrees.
        fallback_matches = fallback.get("nllb_urdu_candidate", "") == candidate
        row = {column: "" for column in AUDIT_COLUMNS}
        for name in ("document_id", "token_id", "english_lemma", "english_c7_pos", "english_usas_tags", "nllb_urdu_candidate", "source_group"):
            if name != "nllb_urdu_candidate":
                row[name] = source.get(name, "")
        row["nllb_selected_urdu_candidate"] = candidate
        row["english_broad_pos"] = c7_broad_pos(source["english_c7_pos"])
        tags = list(dict.fromkeys(tags))
        row["curated_all_pos_labels"] = " | ".join(tags)
        if tags:
            row["curated_raw_urdu_lemma"] = raw_spelling[key]
            row["curated_raw_pos"] = tags[0] if len(tags) == 1 else ""
            row["curated_broad_pos"] = URDU_BROAD.get(tags[0], "") if len(tags) == 1 else ""
            if len(tags) > 1:
                row["phase53_status"] = AMBIGUOUS_STATUS
                row["broad_pos_comparison"] = "AMBIGUOUS_MULTIPLE_CURATED_LABELS"
                row["notes"] = "Multiple distinct curated POS labels retained; no single broad category assigned."
            elif tags[0] not in URDU_BROAD:
                row["phase53_status"] = TAGSET_REVIEW_STATUS
                row["broad_pos_comparison"] = "TAG_NOT_MAPPED"
                row["notes"] = f"Unmapped curated POS label retained verbatim: {tags[0]!r}."
            else:
                compatible = row["curated_broad_pos"] == row["english_broad_pos"]
                row["broad_pos_comparison"] = "COMPATIBLE" if compatible else "MISMATCH"
                row["phase53_status"] = SUPPORTED_STATUS if compatible else MISMATCH_STATUS
                row["notes"] = "Exact NFC lemma lookup; comparison is broad POS only. USAS remains English-origin projection."
            row["evidence_source"] = "CURATED_UNLT_LEMMA_POS_DATASET"
        else:
            row["phase53_status"] = NOT_FOUND_STATUS
            row["broad_pos_comparison"] = "NOT_COMPARABLE_NO_EXACT_LEMMA"
            row["evidence_source"] = "PHASE52_FALLBACK_REFERENCE" if fallback_matches else "CURATED_LOOKUP_ONLY"
            row["notes"] = "No exact NFC lemma match; Phase 5.2 fields are reference-only and do not become curated evidence." \
                if not fallback_matches else "No exact NFC lemma match; Phase 5.2 synthetic HMM evidence shown as fallback/reference only."
        if fallback_matches and not tags:
            row["phase52_status"] = fallback.get("phase52_status", "")
            row["phase52_observed_hmm_pos"] = fallback.get("observed_hmm_pos", "")
        output.append(row)
    return output


def write_tsv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, str]], columns: list[str]) -> str:
    if not rows:
        return "_No records._"
    safe = lambda value: str(value or "").replace("|", "\\|").replace("\n", " ")
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(safe(r.get(c, "")) for c in columns) + " |" for r in rows),
    ])


def dataset_metadata(path: Path) -> dict[str, object]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    counts: Counter[str] = Counter()
    row_counts: Counter[str] = Counter()
    for fields in rows:
        if len(fields) != 2:
            continue
        lemma, tag = fields
        row_counts[lemma] += 1
        counts[tag] += 1
    return {"sha256": digest, "row_count": len(rows), "unique_lemma_count": len(row_counts),
            "duplicate_lemma_count": sum(n > 1 for n in row_counts.values()),
            "duplicate_rows_extra": sum(n - 1 for n in row_counts.values() if n > 1), "pos_inventory": sorted(counts),
            "pos_row_counts": counts}


def build_report(rows: list[dict[str, str]], metadata: dict[str, object], dataset_name: str) -> str:
    counts = Counter(r["phase53_status"] for r in rows)
    matched = len(rows) - counts[NOT_FOUND_STATUS]
    ambiguous = [r for r in rows if r["phase53_status"] == AMBIGUOUS_STATUS]
    unknown = [r for r in rows if r["phase53_status"] == TAGSET_REVIEW_STATUS]
    blocks = [
        "# Phase 5.3 Curated UNLT Urdu Lemma-POS Lookup",
        "",
        "This is an exact single-token lexical lookup over Phase 5.2 NLLB-selected content-word and one-token function-word candidates. Multiword expressions are excluded. The dataset contains lemma/POS records, not sentence sequences; it was not used to train, fine-tune, or evaluate an HMM, and no Qwen sentence was generated for this phase.",
        "",
        "## Curated dataset inspection",
        "",
        f"- Filename: `{dataset_name}`",
        f"- SHA-256: `{metadata['sha256']}`",
        f"- Rows: {metadata['row_count']}",
        f"- Unique lemma strings: {metadata['unique_lemma_count']}",
        f"- Lemmas occurring in more than one row: {metadata['duplicate_lemma_count']}",
        f"- Repeated rows beyond first occurrence: {metadata['duplicate_rows_extra']}",
        f"- Observed raw POS labels: {', '.join('`'+str(t)+'`' if t else '`<empty>`' for t in metadata['pos_inventory'])}",
        "- Format/encoding: UTF-8 with BOM, tab-separated lemma and POS columns; no header row.",
        "- Provenance/licence: supplied in `docs/resources/`; the accompanying `POS_SOURCES.md` does not list this file or its licence. The requested attribution to Dr. Jawad Shafi is retained; no licence terms are inferred.",
        "",
        "## Summary",
        "",
        "| Measure | Count |", "| --- | ---: |",
        f"| Input single-token candidates | {len(rows)} |",
        f"| Exact NFC lemma matches | {matched} |",
        f"| Supported | {counts[SUPPORTED_STATUS]} |",
        f"| Mismatches | {counts[MISMATCH_STATUS]} |",
        f"| Ambiguous (multiple distinct POS labels) | {counts[AMBIGUOUS_STATUS]} |",
        f"| Rows with unknown/unmapped curated POS tags | {len(unknown)} |",
        f"| Tagset-review rows (unknown/unmapped label) | {counts[TAGSET_REVIEW_STATUS]} |",
        f"| Not found | {counts[NOT_FOUND_STATUS]} |",
        "",
        "## Matching and broad-POS mapping",
        "",
        "Candidates are compared to raw dataset lemma strings using NFC normalization only. Original candidate and dataset surface strings are preserved. Repeated rows with the same exact POS label are collapsed to one distinct label for the lookup; multiple distinct labels yield an ambiguous status. No spelling variants, transliteration, roots, semantic similarity, or manual corrections are applied.",
        "",
        "English C7 uses the established Phase 2 crosswalk (`src/lexicon_projection.py`). Curated tags use the documented broad map: NN→NOUN; NNP→PROPN; VBI/VBF→VERB; AUXA/AUXP/AUXT/AUXM→AUX; JJ→ADJ; RB→ADV; PRP/PDM/PRS/PRD/PRR/PRF/APNA→PRON; PRE/PSP→ADP; CC/SC/SCK/SCP→CONJ; NEG/PRT/VALA→PART; Q/CD/OD/FR/QM→NUM; FF→OTHER. Unlisted observed tags remain `CURATED_UNLT_LEXICON_TAGSET_REVIEW`; no category is guessed.",
        "",
        "## Supported exact matches", "",
        markdown_table([r for r in rows if r['phase53_status']==SUPPORTED_STATUS], ["document_id","token_id","english_lemma","english_c7_pos","nllb_selected_urdu_candidate","curated_raw_pos","curated_broad_pos","phase53_status"]),
        "",
        "## POS mismatches", "",
        markdown_table([r for r in rows if r['phase53_status']==MISMATCH_STATUS], ["document_id","token_id","english_lemma","english_broad_pos","nllb_selected_urdu_candidate","curated_raw_pos","curated_broad_pos","phase53_status"]),
        "",
        "## Ambiguous lemmas", "",
        markdown_table(ambiguous, ["document_id","token_id","english_lemma","nllb_selected_urdu_candidate","curated_raw_urdu_lemma","curated_all_pos_labels","phase53_status"]),
        "",
        "## Not found", "",
        markdown_table([r for r in rows if r['phase53_status']==NOT_FOUND_STATUS], ["document_id","token_id","english_lemma","nllb_selected_urdu_candidate","phase52_status","phase52_observed_hmm_pos","evidence_source","phase53_status"]),
        "",
        "## Unknown-tag review", "",
        markdown_table(unknown, ["document_id","token_id","english_lemma","nllb_selected_urdu_candidate","curated_raw_pos","phase53_status","notes"]),
        "",
        "## Interpretation and fallback hierarchy", "",
        "Curated Urdu POS labels originate from the manually prepared UNLT lemma-POS dataset. They provide direct lexical POS evidence for exact lemma matches, but do not independently verify English-to-Urdu translation equivalence or projected English USAS semantic labels.",
        "",
        "Curated exact matches are the strongest POS evidence in this phase. Existing Phase 5.2 Qwen/HMM evidence is displayed only as a fallback/reference for candidates absent from the curated dataset; it is never converted into curated evidence. Qwen/HMM therefore remains only a synthetic-context fallback for candidates absent from this dataset. A compatible broad POS supports POS-category agreement only, not translation correctness or semantic equivalence.",
        "",
    ]
    return "\n".join(blocks)


def run(config_path: Path = CONFIG_PATH) -> list[dict[str, str]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset = ROOT / config["curated_dataset_path"]
    candidates = candidate_rows(ROOT / config["content_candidates_path"], ROOT / config["function_candidates_path"])
    phase52 = read_tsv(ROOT / config["phase52_audit_path"])
    lookup, spellings = load_curated(dataset)
    rows = build_audit(candidates, lookup, spellings, phase52)
    write_tsv(AUDIT_PATH, rows, AUDIT_COLUMNS)
    write_tsv(REVIEW_PATH, [r for r in rows if r["phase53_status"] != SUPPORTED_STATUS], AUDIT_COLUMNS)
    write_tsv(SUPPORTED_PATH, [r for r in rows if r["phase53_status"] == SUPPORTED_STATUS], AUDIT_COLUMNS)
    metadata = dataset_metadata(dataset)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report(rows, metadata, dataset.name), encoding="utf-8")
    return rows


if __name__ == "__main__":
    results = run()
    print(json.dumps(dict(Counter(r["phase53_status"] for r in results)), ensure_ascii=False, sort_keys=True))
