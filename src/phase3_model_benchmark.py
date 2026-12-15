"""Phase 3 local-only benchmark of isolated English-to-Urdu candidates.

This module does not alter the Phase 1/2 pipeline.  It translates each English
lemma independently and records model-output properties for later human review.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from typing import Callable, Protocol

from src.lexicon_projection import (
    ENGLISH_SOURCE,
    broad_pos,
    has_urdu_script,
    is_single_word,
    load_crosswalk,
    normalize_urdu_candidate,
    projected_cle_mapping,
    read_english_records,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "phase3_model_benchmark_config.json"
BENCHMARK_PATH = ROOT / "data" / "experiments" / "phase3_model_benchmark.tsv"
HUMAN_REVIEW_PATH = ROOT / "data" / "experiments" / "phase3_human_review_template.tsv"
REPORT_PATH = ROOT / "outputs" / "reports" / "phase3_model_benchmark_report.md"
PROJECTED_LABEL_DISCLAIMER = (
    "English-origin projected labels; not independently confirmed Urdu semantic annotations."
)

BENCHMARK_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos",
    "english_broad_pos", "english_usas_tags", "provider_id", "model_name",
    "urdu_surface_candidate", "normalized_urdu_candidate", "urdu_script_output",
    "single_word_candidate", "projected_cle_urdu_pos", "projected_urdu_broad_pos",
    "eligibility_status", "projected_usas_tags", "notes",
]
HUMAN_REVIEW_COLUMNS = [
    "document_id", "token_id", "english_lemma", "english_c7_pos",
    "english_usas_tags", "provider_id", "normalized_urdu_candidate",
    "reviewer_correct_urdu_lemma", "reviewer_correct_lexical_pos", "accept_for_final",
    "reviewer_notes",
]


@dataclass(frozen=True)
class ProviderSpec:
    provider_id: str
    model_name: str
    local_model_path: Path
    provider_kind: str
    source_language: str
    target_language: str
    local_files_only: bool
    trust_remote_code: bool
    generation: dict[str, object]


class TranslationProvider(Protocol):
    available: bool
    unavailable_reason: str

    def initialize(self) -> None: ...

    def translate_lemma(self, lemma: str) -> str: ...


def load_provider_specs(path: Path = CONFIG_PATH) -> list[ProviderSpec]:
    """Load all model identity, path, language, and generation settings from JSON."""
    config = json.loads(path.read_text(encoding="utf-8"))
    specs = []
    for entry in config["providers"]:
        specs.append(ProviderSpec(
            provider_id=str(entry["provider_id"]),
            model_name=str(entry["model_name"]),
            local_model_path=ROOT / str(entry["local_model_path"]),
            provider_kind=str(entry["provider_kind"]),
            source_language=str(entry["source_language"]),
            target_language=str(entry["target_language"]),
            local_files_only=bool(entry["local_files_only"]),
            trust_remote_code=bool(entry["trust_remote_code"]),
            generation=dict(entry["generation"]),
        ))
    return specs


class LocalTransformerProvider:
    """The unchanged local-only NLLB loading and deterministic generation flow."""

    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec
        self.available = spec.local_model_path.is_dir()
        self.unavailable_reason = "" if self.available else f"Local model directory not found: {spec.local_model_path}"
        self._model = None
        self._tokenizer = None
        self._load_error = ""

    def _load(self) -> None:
        if self._model is not None:
            return
        if self._load_error:
            raise RuntimeError(self._load_error)
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(self.spec.local_model_path),
                local_files_only=self.spec.local_files_only,
                trust_remote_code=self.spec.trust_remote_code,
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                str(self.spec.local_model_path),
                local_files_only=self.spec.local_files_only,
                trust_remote_code=self.spec.trust_remote_code,
            )
            self._model.eval()
        except Exception as exc:
            self._load_error = f"provider_load_failure: {type(exc).__name__}: {exc}"
            raise RuntimeError(self._load_error) from exc

    def initialize(self) -> None:
        """Load the configured local model before benchmark rows are emitted."""
        self._load()

    def translate_lemma(self, lemma: str) -> str:
        self._load()
        if hasattr(self._tokenizer, "src_lang"):
            self._tokenizer.src_lang = self.spec.source_language
        encoded = self._tokenizer(lemma, return_tensors="pt")
        target_id = self._tokenizer.convert_tokens_to_ids(self.spec.target_language)
        generated = self._model.generate(
            **encoded,
            forced_bos_token_id=target_id,
            do_sample=bool(self.spec.generation["do_sample"]),
            num_beams=int(self.spec.generation["num_beams"]),
            # ``max_new_tokens`` already controls the limit. Explicitly clear
            # a model-provided ``max_length`` to avoid the duplicate-limit
            # warning without changing the generated sequence length.
            max_length=None,
            max_new_tokens=int(self.spec.generation["max_new_tokens"]),
        )
        return self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


class LocalIndicTrans2Provider:
    """Official IndicTrans2 direct-model flow for one isolated English lemma."""

    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec
        self._model = None
        self._tokenizer = None
        self._processor = None
        self._device = None
        self._load_error = ""
        missing = []
        if not spec.local_model_path.is_dir():
            missing.append(f"Local model directory not found: {spec.local_model_path}")
        if importlib.util.find_spec("IndicTransToolkit") is None:
            missing.append("IndicTransToolkit is not installed in this environment")
        self.available = not missing
        self.unavailable_reason = "; ".join(missing)

    def _load(self) -> None:
        if self._model is not None:
            return
        if self._load_error:
            raise RuntimeError(self._load_error)
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            from IndicTransToolkit.processor import IndicProcessor

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(self.spec.local_model_path),
                trust_remote_code=self.spec.trust_remote_code,
                local_files_only=self.spec.local_files_only,
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                str(self.spec.local_model_path),
                trust_remote_code=self.spec.trust_remote_code,
                local_files_only=self.spec.local_files_only,
            ).to(self._device)
            self._model.eval()
            self._processor = IndicProcessor(inference=True)
        except Exception as exc:
            self._load_error = f"provider_load_failure: {type(exc).__name__}: {exc}"
            raise RuntimeError(self._load_error) from exc

    def initialize(self) -> None:
        """Load the configured local model before benchmark rows are emitted."""
        self._load()

    def translate_lemma(self, lemma: str) -> str:
        """Preprocess, generate, decode, and postprocess exactly one lemma."""
        self._load()
        import torch

        batch = self._processor.preprocess_batch(
            [lemma], src_lang=self.spec.source_language, tgt_lang=self.spec.target_language
        )
        inputs = self._tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        ).to(self._device)
        with torch.no_grad():
            generated = self._model.generate(
                **inputs,
                use_cache=True,
                do_sample=bool(self.spec.generation["do_sample"]),
                num_beams=int(self.spec.generation["num_beams"]),
                max_new_tokens=int(self.spec.generation["max_new_tokens"]),
                num_return_sequences=1,
            )
        decoded = self._tokenizer.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        return self._processor.postprocess_batch(decoded, lang=self.spec.target_language)[0]


def create_local_provider(spec: ProviderSpec) -> TranslationProvider:
    """Choose the configured provider implementation without altering NLLB."""
    if spec.provider_kind == "indictrans2":
        return LocalIndicTrans2Provider(spec)
    if spec.provider_kind == "nllb":
        return LocalTransformerProvider(spec)
    raise ValueError(f"Unsupported configured provider kind: {spec.provider_kind}")


def eligibility_status(
    surface: str,
    normalized: str,
    mapping: dict[str, object],
    error: str = "",
    unavailable: bool = False,
    provider_initialization_error: bool = False,
) -> str:
    """Classify output quality and safe projected-category eligibility only."""
    if unavailable:
        return "MODEL_UNAVAILABLE"
    if provider_initialization_error:
        return "PROVIDER_INITIALIZATION_ERROR"
    if error or not surface.strip():
        return "EMPTY_OR_ERROR_OUTPUT"
    if not has_urdu_script(normalized):
        return "LATIN_OR_UNTRANSLATED_OUTPUT"
    if mapping["mapping_status"] == "REVIEW_REQUIRED":
        return "REVIEW_REQUIRED"
    if not is_single_word(normalized) or not mapping["final_eligible"]:
        return "GRAMMAR_DEPENDENT_REVIEW"
    return "LEXICAL_CANDIDATE"


def build_benchmark_records(
    provider_specs: list[ProviderSpec] | None = None,
    provider_factory: Callable[[ProviderSpec], TranslationProvider] = create_local_provider,
    english_path: Path = ENGLISH_SOURCE,
) -> list[dict[str, str]]:
    """Translate every source lemma once for every provider, without sentence context."""
    specs = provider_specs or load_provider_specs()
    crosswalk = load_crosswalk()
    records: list[dict[str, str]] = []
    for spec in specs:
        provider = provider_factory(spec)
        initialization_error = ""
        if provider.available:
            try:
                provider.initialize()
            except Exception as exc:
                initialization_error = f"provider_initialization_failure: {type(exc).__name__}: {exc}"
        for source in read_english_records(english_path):
            surface, error = "", ""
            if initialization_error:
                error = initialization_error
            elif provider.available:
                try:
                    surface = provider.translate_lemma(source.lemma)
                except Exception as exc:
                    error = f"generation_failure: {type(exc).__name__}: {exc}"
            else:
                error = provider.unavailable_reason
            normalized = normalize_urdu_candidate(surface)
            english_category = broad_pos(source.c7_pos)
            mapping = projected_cle_mapping(english_category, crosswalk)
            status = eligibility_status(
                surface,
                normalized,
                mapping,
                error,
                unavailable=not provider.available,
                provider_initialization_error=bool(initialization_error),
            )
            projected_tags = " ".join(source.usas_tags) if status == "LEXICAL_CANDIDATE" else ""
            if projected_tags:
                notes = PROJECTED_LABEL_DISCLAIMER
            elif status == "MODEL_UNAVAILABLE":
                notes = error
            elif error:
                notes = error
            else:
                notes = "Retained for model-output, grammar-dependent, or projected-category review."
            records.append({
                "document_id": source.document_id,
                "token_id": source.token_id,
                "english_lemma": source.lemma,
                "english_c7_pos": source.c7_pos,
                "english_broad_pos": english_category,
                "english_usas_tags": " ".join(source.usas_tags),
                "provider_id": spec.provider_id,
                "model_name": spec.model_name,
                "urdu_surface_candidate": surface,
                "normalized_urdu_candidate": normalized,
                "urdu_script_output": "YES" if has_urdu_script(normalized) else "NO",
                "single_word_candidate": "YES" if is_single_word(normalized) and bool(normalized) else "NO",
                "projected_cle_urdu_pos": str(mapping["projected_cle_urdu_pos"]),
                "projected_urdu_broad_pos": str(mapping["projected_urdu_broad_pos"]),
                "eligibility_status": status,
                "projected_usas_tags": projected_tags,
                "notes": notes,
            })
    return records


def write_tsv(records: list[dict[str, str]], path: Path, columns: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return path


def write_human_review_template(records: list[dict[str, str]], path: Path = HUMAN_REVIEW_PATH) -> Path:
    """Create one blank review form row for every benchmark result."""
    review_rows = [{
        "document_id": row["document_id"],
        "token_id": row["token_id"],
        "english_lemma": row["english_lemma"],
        "english_c7_pos": row["english_c7_pos"],
        "english_usas_tags": row["english_usas_tags"],
        "provider_id": row["provider_id"],
        "normalized_urdu_candidate": row["normalized_urdu_candidate"],
        "reviewer_correct_urdu_lemma": "",
        "reviewer_correct_lexical_pos": "",
        "accept_for_final": "",
        "reviewer_notes": "",
    } for row in records]
    return write_tsv(review_rows, path, HUMAN_REVIEW_COLUMNS)


def _metrics(rows: list[dict[str, str]]) -> dict[str, int]:
    return {
        "total": len(rows),
        "urdu_script": sum(row["urdu_script_output"] == "YES" for row in rows),
        "single_word": sum(row["single_word_candidate"] == "YES" for row in rows),
        "lexical_candidate": sum(row["eligibility_status"] == "LEXICAL_CANDIDATE" for row in rows),
        "multiword": sum(bool(row["normalized_urdu_candidate"]) and row["single_word_candidate"] == "NO" and row["urdu_script_output"] == "YES" for row in rows),
        "latin": sum(row["eligibility_status"] == "LATIN_OR_UNTRANSLATED_OUTPUT" for row in rows),
        "empty_error": sum(row["eligibility_status"] == "EMPTY_OR_ERROR_OUTPUT" for row in rows),
        "model_unavailable": sum(row["eligibility_status"] == "MODEL_UNAVAILABLE" for row in rows),
        "provider_initialization_error": sum(
            row["eligibility_status"] == "PROVIDER_INITIALIZATION_ERROR" for row in rows
        ),
    }


def _rate(count: int, total: int, unavailable: int) -> str:
    if total == unavailable:
        return "N/A"
    return f"{count / total:.1%} ({count}/{total})"


def runtime_versions() -> dict[str, str]:
    """Return the active runtime versions without requiring optional packages."""
    packages = {
        "Transformers": "transformers",
        "Torch": "torch",
        "IndicTransToolkit": "IndicTransToolkit",
    }
    versions = {"Python": platform.python_version()}
    for label, package in packages.items():
        try:
            versions[label] = version(package)
        except PackageNotFoundError:
            versions[label] = "not installed"
    return versions


def _disagreements(records: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in records:
        grouped[(row["document_id"], row["token_id"])].append(row)
    disagreements = []
    for rows in grouped.values():
        if len(rows) < 2 or any(
            row["eligibility_status"] in {"MODEL_UNAVAILABLE", "EMPTY_OR_ERROR_OUTPUT"}
            for row in rows
        ):
            continue
        candidates = {(row["normalized_urdu_candidate"], row["eligibility_status"]) for row in rows}
        if len(candidates) > 1:
            disagreements.extend(rows)
    return disagreements


def write_report(records: list[dict[str, str]], path: Path = REPORT_PATH) -> Path:
    by_provider: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records:
        by_provider[row["provider_id"]].append(row)
    metric_rows = []
    for provider_id, rows in by_provider.items():
        counts = _metrics(rows)
        metric_rows.append(
            "| {provider} | {script} | {single} | {lexical} | {multiword} | {latin} | {empty} | {unavailable} | {initialization} |".format(
                provider=provider_id,
                script=_rate(counts["urdu_script"], counts["total"], counts["model_unavailable"]),
                single=_rate(counts["single_word"], counts["total"], counts["model_unavailable"]),
                lexical=_rate(counts["lexical_candidate"], counts["total"], counts["model_unavailable"]),
                multiword=_rate(counts["multiword"], counts["total"], counts["model_unavailable"]),
                latin=_rate(counts["latin"], counts["total"], counts["model_unavailable"]),
                empty=_rate(counts["empty_error"], counts["total"], counts["model_unavailable"]),
                unavailable=f"{counts['model_unavailable']}/{counts['total']}",
                initialization=f"{counts['provider_initialization_error']}/{counts['total']}",
            )
        )
    disagreements = _disagreements(records)
    disagreement_rows = "\n".join(
        f"| {row['document_id']} | {row['token_id']} | {row['english_lemma']} | {row['provider_id']} | {row['normalized_urdu_candidate'] or '—'} | {row['eligibility_status']} |"
        for row in disagreements
    ) or "| — | — | No provider disagreement recorded. | — | — | — |"
    versions = runtime_versions()
    report = f"""# Phase 3: English-to-Urdu Lexical-Candidate Model Benchmark

This benchmark compares local model outputs for the same 48 isolated English token records. Each input is one lemma; no sentence or document context is constructed.

## Runtime

| Component | Version |
| --- | --- |
| Python | {versions['Python']} |
| Transformers | {versions['Transformers']} |
| Torch | {versions['Torch']} |
| IndicTransToolkit | {versions['IndicTransToolkit']} |

| Provider | Urdu-script rate | Single-word rate | Lexical-candidate rate | Multiword rate | Latin rate | Empty/error rate | Model unavailable | Provider initialization error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(metric_rows)}

`MODEL_UNAVAILABLE` means the configured local model directory or required package was not available and was not downloaded. `PROVIDER_INITIALIZATION_ERROR` means the local provider could not load before translation began; it is reported separately from per-lemma generation errors. Rates are `N/A` when every row for a provider is unavailable.

## Provider disagreements

Only comparable provider outputs are listed below. A disagreement means the providers returned different normalized candidates or different eligibility statuses; unavailable or error-only comparisons are omitted.

| Document ID | Token ID | English lemma | Provider | Normalized Urdu candidate | Eligibility status |
| --- | --- | --- | --- | --- | --- |
{disagreement_rows}

## Interpretation

This is a model comparison, not automatic semantic validation. Projected CLE metadata is inherited from the English C7 crosswalk and is not observed Urdu POS. English USAS tags are copied only for `LEXICAL_CANDIDATE` rows as: “{PROJECTED_LABEL_DISCLAIMER}”

Grammar-dependent forms, multiword outputs, Latin/untranslated outputs, and C7 categories without a safe projected CLE counterpart remain outside the Phase 1 final lexicon. This benchmark does not edit or replace any Phase 1 entry. Human decisions belong in `data/experiments/phase3_human_review_template.tsv`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8", newline="\n")
    return path


def run(
    provider_specs: list[ProviderSpec] | None = None,
    provider_factory: Callable[[ProviderSpec], TranslationProvider] = create_local_provider,
    benchmark_path: Path = BENCHMARK_PATH,
    human_review_path: Path = HUMAN_REVIEW_PATH,
    report_path: Path = REPORT_PATH,
) -> list[dict[str, str]]:
    records = build_benchmark_records(provider_specs, provider_factory)
    write_tsv(records, benchmark_path, BENCHMARK_COLUMNS)
    write_human_review_template(records, human_review_path)
    write_report(records, report_path)
    return records


def main() -> int:
    records = run()
    status_counts = Counter(row["eligibility_status"] for row in records)
    print(f"Benchmark rows: {len(records)}")
    for status, count in sorted(status_counts.items()):
        print(f"{status}: {count}")
    print(f"Benchmark TSV: {BENCHMARK_PATH}")
    print(f"Human-review template: {HUMAN_REVIEW_PATH}")
    print(f"Report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
