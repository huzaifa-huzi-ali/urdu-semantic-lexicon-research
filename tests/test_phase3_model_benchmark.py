from __future__ import annotations

import csv
import hashlib
import importlib.util
import inspect
from collections import Counter
from pathlib import Path

import pytest

from src import phase3_model_benchmark as phase3
from src.lexicon_projection import FINAL_PATH, has_urdu_script, read_english_records


class FakeProvider:
    def __init__(self, provider_id: str, calls: dict[str, list[str]]) -> None:
        self.provider_id = provider_id
        self.calls = calls
        self.available = True
        self.unavailable_reason = ""

    def translate_lemma(self, lemma: str) -> str:
        self.calls[self.provider_id].append(lemma)
        return "کتاب" if self.provider_id == "nllb_200_local" else "لفظ"

    def initialize(self) -> None:
        pass


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prior_artifact_hashes() -> dict[str, str]:
    """Hash all pre-Phase-3 project artifacts, excluding bytecode and Phase 3 files."""
    candidates = [
        phase3.ROOT / "src", phase3.ROOT / "config", phase3.ROOT / "docs",
        phase3.ROOT / "data", phase3.ROOT / "outputs", phase3.ROOT / "tests",
        phase3.ROOT / "README.md", phase3.ROOT / "requirements.txt",
        phase3.ROOT / "Urdu_Lexicon_Projection_Research_Specification.md",
    ]
    paths: list[Path] = []
    for candidate in candidates:
        paths.extend(candidate.rglob("*") if candidate.is_dir() else [candidate])
    return {
        str(path.relative_to(phase3.ROOT)): digest(path)
        for path in paths
        if path.is_file() and "phase3" not in path.name.lower() and "__pycache__" not in path.parts
    }


def fake_factory(calls: dict[str, list[str]]):
    return lambda spec: FakeProvider(spec.provider_id, calls)


def test_registry_contains_two_local_providers_without_hard_coded_model_paths() -> None:
    specs = phase3.load_provider_specs()
    assert [spec.provider_id for spec in specs] == ["nllb_200_local", "indictrans2_200m_local"]
    source = inspect.getsource(phase3)
    assert ".hf_models/facebook" not in source
    assert "ai4bharat/indictrans2-en-indic-dist-200M" not in source


def test_indictrans2_provider_uses_the_official_direct_model_flow() -> None:
    indic = next(spec for spec in phase3.load_provider_specs() if spec.provider_id == "indictrans2_200m_local")
    source = inspect.getsource(phase3.LocalIndicTrans2Provider)
    assert indic.trust_remote_code is True and indic.local_files_only is True
    assert "AutoTokenizer" in source and "AutoModelForSeq2SeqLM" in source
    assert "IndicProcessor" in source
    assert "preprocess_batch" in source and "postprocess_batch" in source
    assert "trust_remote_code=self.spec.trust_remote_code" in source
    assert "local_files_only=self.spec.local_files_only" in source
    assert "transformers.onnx" not in source
    assert "pipeline(" not in source


def test_phase3_indictrans_environment_is_pinned_and_documented() -> None:
    requirements = (phase3.ROOT / "requirements-phase3-indictrans.txt").read_text(encoding="utf-8")
    protocol = (phase3.ROOT / "docs" / "phase3_model_benchmark_protocol.md").read_text(encoding="utf-8")

    assert "transformers==4.46.3" in requirements
    assert "tokenizers==0.20.3" in requirements
    assert "IndicTransToolkit" in requirements and "torch" in requirements and "sentencepiece" in requirements
    assert "Python 3.12" in protocol
    assert ".venv-indictrans" in protocol


def test_each_provider_receives_each_lemma_independently_without_sentence_reconstruction() -> None:
    calls = {spec.provider_id: [] for spec in phase3.load_provider_specs()}
    records = phase3.build_benchmark_records(provider_factory=fake_factory(calls))
    lemmas = [record.lemma for record in read_english_records()]
    assert len(lemmas) == 48
    assert all(calls[provider_id] == lemmas for provider_id in calls)
    assert len(records) == len(lemmas) * len(calls)
    assert all(" " not in lemma for provider_calls in calls.values() for lemma in provider_calls)


def test_unavailable_local_indictrans2_is_recorded_for_every_source_row() -> None:
    indic = next(spec for spec in phase3.load_provider_specs() if spec.provider_id == "indictrans2_200m_local")
    if phase3.create_local_provider(indic).available:
        pytest.skip("The local IndicTrans2 provider is available; its smoke test exercises it instead.")
    records = phase3.build_benchmark_records(provider_specs=[indic])
    assert len(records) == 48
    assert {row["eligibility_status"] for row in records} == {"MODEL_UNAVAILABLE"}


def test_provider_initialization_failure_is_not_recorded_as_translation_errors() -> None:
    class FailingProvider(FakeProvider):
        def initialize(self) -> None:
            raise RuntimeError("local provider load failed")

    indic = next(spec for spec in phase3.load_provider_specs() if spec.provider_id == "indictrans2_200m_local")
    records = phase3.build_benchmark_records(
        provider_specs=[indic],
        provider_factory=lambda spec: FailingProvider(spec.provider_id, {spec.provider_id: []}),
    )

    assert len(records) == 48
    assert {row["eligibility_status"] for row in records} == {"PROVIDER_INITIALIZATION_ERROR"}
    assert all("provider_initialization_failure" in row["notes"] for row in records)


_INDIC_SPEC = next(spec for spec in phase3.load_provider_specs() if spec.provider_id == "indictrans2_200m_local")
_INDIC_PROVIDER = phase3.create_local_provider(_INDIC_SPEC)
_INDIC_SMOKE_READY = _INDIC_PROVIDER.available and importlib.util.find_spec("transformers.onnx") is not None


@pytest.mark.skipif(
    not _INDIC_SMOKE_READY,
    reason=(
        "Local IndicTrans2 model, IndicTransToolkit, and the dedicated "
        "Transformers 4.46.3 runtime are required for the offline smoke test."
    ),
)
def test_indictrans2_smoke_word_produces_nonempty_urdu_script_output() -> None:
    output = _INDIC_PROVIDER.translate_lemma("book")
    assert output.strip()
    assert has_urdu_script(output)


def test_outputs_are_per_provider_and_human_review_covers_every_candidate(tmp_path: Path) -> None:
    calls = {spec.provider_id: [] for spec in phase3.load_provider_specs()}
    records = phase3.run(
        provider_factory=fake_factory(calls),
        benchmark_path=tmp_path / "benchmark.tsv",
        human_review_path=tmp_path / "review.tsv",
        report_path=tmp_path / "report.md",
    )
    with (tmp_path / "benchmark.tsv").open(encoding="utf-8", newline="") as handle:
        benchmark_rows = list(csv.DictReader(handle, delimiter="\t"))
    with (tmp_path / "review.tsv").open(encoding="utf-8", newline="") as handle:
        review_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(records) == len(benchmark_rows) == len(review_rows) == 96
    assert list(benchmark_rows[0]) == phase3.BENCHMARK_COLUMNS
    assert list(review_rows[0]) == phase3.HUMAN_REVIEW_COLUMNS
    assert Counter(row["provider_id"] for row in benchmark_rows) == {
        "nllb_200_local": 48, "indictrans2_200m_local": 48,
    }
    assert {(row["document_id"], row["token_id"], row["provider_id"]) for row in review_rows} == {
        (row["document_id"], row["token_id"], row["provider_id"]) for row in benchmark_rows
    }
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    for component in ("Python", "Transformers", "Torch", "IndicTransToolkit"):
        assert f"| {component} |" in report
    assert "Provider initialization error" in report


def test_phase3_does_not_change_preexisting_artifacts_or_phase1_final(tmp_path: Path) -> None:
    before = prior_artifact_hashes()
    site_index = phase3.ROOT / "outputs" / "phase_documentation" / "index.html"
    site_before = digest(site_index)
    calls = {spec.provider_id: [] for spec in phase3.load_provider_specs()}
    phase3.run(
        provider_factory=fake_factory(calls),
        benchmark_path=tmp_path / "benchmark.tsv",
        human_review_path=tmp_path / "review.tsv",
        report_path=tmp_path / "report.md",
    )
    assert prior_artifact_hashes() == before
    assert not FINAL_PATH.exists()
    assert digest(site_index) == site_before


def test_phase3_does_not_reference_the_separate_urdu_vocabulary_resource_or_banned_labels() -> None:
    source = inspect.getsource(phase3).lower()
    assert "urdu_semantic_lexicon" not in source
    statuses = {
        row["eligibility_status"]
        for row in phase3.build_benchmark_records(
            provider_factory=fake_factory({spec.provider_id: [] for spec in phase3.load_provider_specs()})
        )
    }
    assert statuses.isdisjoint({"POS_MATCH", "VERIFIED", "GOLD", "CONFIRMED"})
