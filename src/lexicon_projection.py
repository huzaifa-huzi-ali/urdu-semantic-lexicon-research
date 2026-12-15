"""Preliminary isolated-token English-to-Urdu semantic lexicon projection.

The active pipeline uses English token records, official tagset references, and
local NLLB only. Urdu POS codes and USAS tags in its outputs are projected
from English C7/USAS evidence; they are not independently observed Urdu data.
"""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Callable
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
ENGLISH_SOURCE = ROOT / "data" / "raw" / "english_semantic_lexicon.txt"
MODEL_PATH = ROOT / ".hf_models" / "facebook" / "nllb-200-distilled-600M"
CROSSWALK_PATH = ROOT / "config" / "english_c7_to_projected_cle_pos.json"
AUDIT_PATH = ROOT / "data" / "experiments" / "projected_bilingual_lexicon_audit.tsv"
REVIEW_PATH = ROOT / "data" / "experiments" / "grammar_dependent_review_queue.tsv"
FINAL_PATH = ROOT / "outputs" / "projected_urdu_semantic_lexicon.txt"
REVIEW_FINAL_PATH = ROOT / "outputs" / "projected_urdu_semantic_lexicon_review_queue.txt"
REPORT_PATH = ROOT / "outputs" / "reports" / "lexicon_projection_report.md"
MODEL_NAME = "facebook/nllb-200-distilled-600M"
PROJECTED_LABEL_DISCLAIMER = "English-origin projected labels; not independently confirmed Urdu semantic annotations."
AUDIT_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos",
    "english_usas_tags", "urdu_surface_candidate", "normalized_urdu_candidate",
    "projected_cle_urdu_pos", "projected_urdu_broad_pos", "projection_status",
    "projected_usas_tags", "notes",
]
FINAL_COLUMNS = [
    "English Lemma", "English POS", "English Semantic Tags", "Urdu Lemma", "Urdu POS", "Urdu Semantic Tags",
]
REVIEW_FINAL_COLUMNS = [
    "English Lemma", "English POS", "English Semantic Tags", "Urdu Candidate",
    "Projected Urdu POS", "Projected Urdu Semantic Tags", "Why Excluded",
]
EXCLUSION_REASONS = {
    "GRAMMAR_DEPENDENT_REVIEW": "Grammar-dependent, multiword, or context-sensitive Urdu form; not safe as a single-word lexical entry.",
    "REVIEW_REQUIRED": "No safe one-to-one C7-to-CLE POS projection for this category.",
    "LATIN_OR_UNTRANSLATED_OUTPUT": "NLLB returned Latin or non-Urdu-script output; usable Urdu lemma unavailable.",
    "EMPTY_MODEL_OUTPUT": "NLLB returned no usable output.",
}
_SOURCE_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(.+?)\s*$")
_SPACE = re.compile(r"\s+")
_URDU_SCRIPT = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_URDU_VARIANTS = str.maketrans({"ك": "ک", "ي": "ی", "ى": "ی", "ة": "ہ", "ۀ": "ہ", "ـ": ""})


@dataclass(frozen=True)
class EnglishTokenRecord:
    document_id: str
    token_id: str
    lemma: str
    c7_pos: str
    usas_tags: tuple[str, ...]


def read_english_records(path: Path = ENGLISH_SOURCE) -> list[EnglishTokenRecord]:
    """Read each supplied English token independently; never reconstruct text."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "semantic tags" in line.lower() or set(line.strip()) == {"-"}:
            continue
        match = _SOURCE_ROW.match(line)
        if match:
            records.append(EnglishTokenRecord(match.group(1), match.group(2), match.group(4), match.group(3), tuple(match.group(5).split())))
    return records


def load_crosswalk(path: Path = CROSSWALK_PATH) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def broad_pos(c7_pos: str) -> str:
    """Map C7 POS to the documented broad English category."""
    if c7_pos.startswith("NN"):
        return "NOUN"
    if c7_pos.startswith("NP"):
        return "PROPN"
    if c7_pos.startswith("VV"):
        return "VERB"
    if c7_pos == "VM":
        return "AUX"
    if c7_pos.startswith("JJ"):
        return "ADJ"
    if c7_pos.startswith("RR"):
        return "ADV"
    if c7_pos.startswith(("PP", "APP")):
        return "PRON"
    if c7_pos.startswith(("AT", "DD")):
        return "DET"
    if c7_pos.startswith("II") or c7_pos == "IO":
        return "ADP"
    if c7_pos.startswith("CC"):
        return "CONJ"
    if c7_pos == "XX":
        return "PART"
    return "OTHER"


def projected_cle_mapping(english_broad_pos: str, crosswalk: dict[str, object] | None = None) -> dict[str, object]:
    mapping = (crosswalk or load_crosswalk())["broad_projection"]
    return mapping.get(english_broad_pos, mapping["OTHER"])


def normalize_urdu_candidate(value: str) -> str:
    """Perform only NFC, whitespace, tatweel, and Arabic variant normalization."""
    return _SPACE.sub(" ", unicodedata.normalize("NFC", value).translate(_URDU_VARIANTS)).strip()


def has_urdu_script(value: str) -> bool:
    return bool(_URDU_SCRIPT.search(value))


def is_single_word(value: str) -> bool:
    return len(value.split()) == 1


class LocalNLLBTranslator:
    """Local-only deterministic translation of an isolated English lemma."""
    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._load_error: str | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        if self._load_error:
            raise RuntimeError(self._load_error)
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import sentencepiece  # noqa: F401
            import torch  # noqa: F401
            self._tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_PATH), local_files_only=True)
            self._model.eval()
        except ImportError as exc:
            self._load_error = f"Missing local-NLLB dependency: {exc}. Run: python -m pip install -r requirements.txt"
            raise RuntimeError(self._load_error) from exc
        except Exception as exc:
            self._load_error = f"Unable to load local NLLB model at {MODEL_PATH}: {type(exc).__name__}: {exc}"
            raise RuntimeError(self._load_error) from exc

    def translate_lemma(self, lemma: str) -> str:
        self._load()
        self._tokenizer.src_lang = "eng_Latn"
        encoded = self._tokenizer(lemma, return_tensors="pt")
        generated = self._model.generate(
            **encoded,
            forced_bos_token_id=self._tokenizer.convert_tokens_to_ids("urd_Arab"),
            max_new_tokens=32,
            do_sample=False,
            num_beams=1,
        )
        return self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


def projection_status(surface: str, normalized: str, mapping: dict[str, object], generation_error: str = "") -> str:
    """Decide from model-output form and safe projected-CLE mapping only."""
    if generation_error or not surface.strip():
        return "EMPTY_MODEL_OUTPUT"
    if not has_urdu_script(normalized):
        return "LATIN_OR_UNTRANSLATED_OUTPUT"
    if mapping["mapping_status"] == "REVIEW_REQUIRED":
        return "REVIEW_REQUIRED"
    if not is_single_word(normalized) or not mapping["final_eligible"]:
        return "GRAMMAR_DEPENDENT_REVIEW"
    return "PROJECTED_LEXICAL_CANDIDATE"


def build_audit_records(
    translator: Callable[[str], str] | None = None,
    english_path: Path = ENGLISH_SOURCE,
    crosswalk: dict[str, object] | None = None,
) -> list[dict[str, str]]:
    """Translate every English source record once, without contextual input."""
    translate = translator or LocalNLLBTranslator().translate_lemma
    crosswalk = crosswalk or load_crosswalk()
    audit = []
    for source in read_english_records(english_path):
        surface, error = "", ""
        try:
            surface = translate(source.lemma)
        except Exception as exc:
            error = f"generation_failure: {type(exc).__name__}: {exc}"
        normalized = normalize_urdu_candidate(surface)
        english_category = broad_pos(source.c7_pos)
        mapping = projected_cle_mapping(english_category, crosswalk)
        status = projection_status(surface, normalized, mapping, error)
        tags = " ".join(source.usas_tags) if status == "PROJECTED_LEXICAL_CANDIDATE" else ""
        note = PROJECTED_LABEL_DISCLAIMER if tags else (error or "Retained for grammar-dependent, unsafe-category, multiword, or output-quality review.")
        audit.append({
            "document_id": source.document_id,
            "token_id": source.token_id,
            "english_lemma": source.lemma,
            "english_c7_pos": source.c7_pos,
            "english_broad_pos": english_category,
            "english_usas_tags": " ".join(source.usas_tags),
            "urdu_surface_candidate": surface,
            "normalized_urdu_candidate": normalized,
            "projected_cle_urdu_pos": str(mapping["projected_cle_urdu_pos"]),
            "projected_urdu_broad_pos": str(mapping["projected_urdu_broad_pos"]),
            "projection_status": status,
            "projected_usas_tags": tags,
            "notes": note,
        })
    return audit


def write_tsv(records: list[dict[str, str]], path: Path, columns: list[str] = AUDIT_COLUMNS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return path


def write_final_lexicon(records: list[dict[str, str]], path: Path = FINAL_PATH) -> Path:
    rows = [record for record in records if record["projection_status"] == "PROJECTED_LEXICAL_CANDIDATE"]
    values = [
        [row["english_lemma"], row["english_c7_pos"], row["english_usas_tags"], row["normalized_urdu_candidate"], row["projected_cle_urdu_pos"], row["projected_usas_tags"]]
        for row in rows
    ]
    widths = [len(title) for title in FINAL_COLUMNS]
    for row in values:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    render = lambda row: " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)).rstrip()
    output = [
        "Projected English-to-Urdu Semantic Lexicon",
        "Urdu POS and semantic tags are projected from English C7/USAS evidence.",
        "They are not independently confirmed Urdu corpus annotations.",
        "",
        render(FINAL_COLUMNS),
        "-+-".join("-" * width for width in widths),
        *(render(row) for row in values),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(output), encoding="utf-8", newline="\n")
    return path


def write_review_queue_lexicon(records: list[dict[str, str]], path: Path = REVIEW_FINAL_PATH) -> Path:
    """Write all non-final records in a presentation-only seven-column queue."""
    rows = [record for record in records if record["projection_status"] != "PROJECTED_LEXICAL_CANDIDATE"]
    values = [
        [
            row["english_lemma"], row["english_c7_pos"], row["english_usas_tags"],
            row["normalized_urdu_candidate"], row["projected_cle_urdu_pos"], "",
            EXCLUSION_REASONS[row["projection_status"]],
        ]
        for row in rows
    ]
    widths = [len(title) for title in REVIEW_FINAL_COLUMNS]
    for row in values:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    # Deliberate outer borders and fixed-width cells keep every separator in
    # the same visual column, including the intentionally blank tag field.
    render = lambda row: "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
    output = [
        "Projected English-to-Urdu Semantic Lexicon — Review Queue",
        "These records are excluded from the preliminary final lexicon because",
        "their Urdu form or projected POS is not safe for a one-word lexical entry.",
        "No Urdu semantic tags are transferred in this review queue.",
        "",
        render(REVIEW_FINAL_COLUMNS),
        "|-" + "-|-".join("-" * width for width in widths) + "-|",
        *(render(row) for row in values),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(output), encoding="utf-8", newline="\n")
    return path


def write_report(records: list[dict[str, str]], path: Path = REPORT_PATH) -> Path:
    counts = Counter(record["projection_status"] for record in records)
    report = f"""# Projected English-to-Urdu Semantic Lexicon Report

Each English token record was translated as an isolated lemma with local NLLB. No sentences were reconstructed and no contextual Urdu POS tagging was performed.

- English records processed: {len(records)}
- Projected lexical candidates: {counts['PROJECTED_LEXICAL_CANDIDATE']}
- Grammar-dependent review rows: {counts['GRAMMAR_DEPENDENT_REVIEW']}
- Unsafe-category review rows: {counts['REVIEW_REQUIRED']}
- Latin/untranslated outputs: {counts['LATIN_OR_UNTRANSLATED_OUTPUT']}
- Empty model outputs: {counts['EMPTY_MODEL_OUTPUT']}
- Model: `{MODEL_NAME}` (`eng_Latn` → `urd_Arab`, local files only, deterministic, 32 new tokens)

## Projection policy

`projected_cle_urdu_pos` is a representative CLE code projected from the English C7 broad category. `projected_urdu_broad_pos` is its corresponding broad category. Neither is an independently observed Urdu POS annotation. English USAS tags are copied only for eligible lexical candidates and are English-origin projected labels, not independently confirmed Urdu semantic annotations.

The inactive Urdu semantic lexicon is not read, queried, compared, or used by this pipeline.

## Outputs

- Audit: `data/experiments/projected_bilingual_lexicon_audit.tsv`
- Review queue: `data/experiments/grammar_dependent_review_queue.tsv`
- Final six-column lexicon: `outputs/projected_urdu_semantic_lexicon.txt`
- Seven-column review lexicon: `outputs/projected_urdu_semantic_lexicon_review_queue.txt`
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8", newline="\n")
    return path


def run() -> list[dict[str, str]]:
    records = build_audit_records()
    write_tsv(records, AUDIT_PATH)
    write_tsv([record for record in records if record["projection_status"] != "PROJECTED_LEXICAL_CANDIDATE"], REVIEW_PATH)
    write_review_queue_lexicon(records, REVIEW_FINAL_PATH)
    write_report(records, REPORT_PATH)
    return records


def main() -> int:
    records = run()
    counts = Counter(record["projection_status"] for record in records)
    print(
        f"English records processed: {len(records)}\n"
        f"Projected lexical candidates: {counts['PROJECTED_LEXICAL_CANDIDATE']}\n"
        f"Grammar-dependent review rows: {counts['GRAMMAR_DEPENDENT_REVIEW']}\n"
        f"Unsafe-category review rows: {counts['REVIEW_REQUIRED']}\n"
        f"Latin/untranslated outputs: {counts['LATIN_OR_UNTRANSLATED_OUTPUT']}\n"
        f"Empty model outputs: {counts['EMPTY_MODEL_OUTPUT']}\n"
        f"Final file: {FINAL_PATH}\nAudit file: {AUDIT_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
