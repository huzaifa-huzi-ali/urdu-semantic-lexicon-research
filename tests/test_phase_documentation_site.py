from __future__ import annotations

import csv
import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "outputs" / "phase_documentation"
HISTORICAL_FINAL_OUTPUT_HASHES = {
    "data/experiments/final_contextual_single_urdu_lemma_audit.tsv": "34a7628e191f373313a6178a1d0f5826590dff639070bca011ec7554956cfeec",
    "data/experiments/final_contextual_single_urdu_lemma_review_queue.tsv": "a4f3d3723741a07fcb2ea763ad3b1bdaf91e1176195e68b74dc6642ea8d65b07",
    "data/experiments/final_contextual_single_urdu_lemma_run_manifest.json": "00ab459b8a2f2ddab169a1e0797eece59d5313cc5b30c528f74815a25668dc4f",
    "outputs/final_contextual_single_urdu_lemma_lexicon.tsv": "7b95916d42e91e46ef8ae1156f735b70d3a593165eebf5a7fb7d857dd8944b7f",
    "outputs/final_contextual_urdu_mwe_resource.tsv": "dbb5f9aefeb980c8d4e7ea7a239f0d2313c41594896cee7be41e4fca301786d2",
    "outputs/reports/final_contextual_single_urdu_lemma_report.html": "be60a07e18b78827cdb42a534350bedbed062a3a4e52db7359daa617de73be01",
    "data/experiments/final_contextual_single_urdu_lemma_v2_audit.tsv": "4873349665e1d0f2d153d52d73d35f08c7b09e686f95324a01406368f413a6fd",
    "data/experiments/final_contextual_single_urdu_lemma_v2_review_queue.tsv": "4741ae0429c623eb0b3ab51846a413b87c515d43e5bee0734f8971b1f7b348ea",
    "data/experiments/final_contextual_single_urdu_lemma_v2_run_manifest.json": "d86d0006e0eac09633391bbadeb03f91ed151a77149a38acb32d916b028b68f3",
    "outputs/final_contextual_single_urdu_lemma_lexicon_v2.tsv": "022840ade11aec3b114e91abb36766605c4db8416872ea622daca145c33a242f",
    "outputs/final_contextual_urdu_mwe_resource_v2.tsv": "27d1038865349adbc3310b332622f1ba14f7f2fe9e3ccf4e656f6386759d8112",
    "outputs/reports/final_contextual_single_urdu_lemma_report_v2.html": "318981c1066e121d8e919ca10619f88c3a2a8d27d36824cfa9cd91af4679d94e",
}
V21_VERSIONED_OUTPUTS = (
    "data/experiments/final_contextual_single_urdu_lemma_v2_1_audit.tsv",
    "data/experiments/final_contextual_single_urdu_lemma_v2_1_review_queue.tsv",
    "data/experiments/final_contextual_single_urdu_lemma_v2_1_run_manifest.json",
    "outputs/final_contextual_single_urdu_lemma_lexicon_v2_1.tsv",
    "outputs/final_contextual_urdu_mwe_resource_v2_1.tsv",
    "outputs/reports/final_contextual_single_urdu_lemma_report_v2_1.html",
)
EXPECTED_V21_OUTPUT_FINGERPRINT = "536FD4A5CFE38F07BBFE9F9F1396E911752FFAE68159ADCE600E06E87373585E"
PAGE_NAMES = {
    "index.html",
    "pipeline_architecture.html",
    "phase_01.html",
    "phase_02.html",
    "phase_02_refinement.html",
    "phase_03.html",
    "phase_03_1.html",
    "phase_03_5.html",
    "phase_04.html",
    "phase_04_1.html",
    "phase_05.html",
    "phase_05_1.html",
    "phase_05_2.html",
    "phase_05_4.html",
    "phase_05_5.html",
    "phase_06.html",
    "phase_06_1.html",
    "phase_06_2.html",
}
EXACT_PROVENANCE = (
    "Urdu POS is observed using a free HMM tagger in Qwen-generated synthetic Urdu context. "
    "Projected USAS tags originate from English evidence and are not independently verified Urdu semantic annotations."
)


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def versioned_output_fingerprint() -> str:
    paths = [ROOT / relative for relative in V21_VERSIONED_OUTPUTS]
    records = [
        f"{path.relative_to(ROOT).as_posix()}\t{hashlib.sha256(path.read_bytes()).hexdigest()}"
        for path in paths
    ]
    return hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest().upper()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_required_site_pages_and_index_links_exist() -> None:
    for name in PAGE_NAMES:
        assert (SITE / name).is_file(), name
    assert (SITE / "assets/styles.css").is_file()
    assert (SITE / "assets/flow.css").is_file()
    parser = LinkParser()
    parser.feed((SITE / "index.html").read_text(encoding="utf-8"))
    linked_pages = {href.split("#", 1)[0] for href in parser.hrefs}
    assert PAGE_NAMES - {"index.html"} <= linked_pages


def test_phase52_counts_and_supported_table_match_authoritative_audit() -> None:
    audit = read_tsv(ROOT / "data/experiments/phase52_hmm_pos_audit.tsv")
    counts: dict[str, int] = {}
    for row in audit:
        status = row["phase52_status"]
        counts[status] = counts.get(status, 0) + 1
    assert counts == {
        "SYNTHETIC_CONTEXT_POS_SUPPORTED": 16,
        "SYNTHETIC_CONTEXT_POS_MISMATCH": 7,
        "HMM_TAGSET_REVIEW": 1,
        "TARGET_OCCURRENCE_INVALID": 9,
    }
    supported = [row for row in audit if row["phase52_status"] == "SYNTHETIC_CONTEXT_POS_SUPPORTED"]
    assert sum(row["source_group"] == "CONTENT" for row in supported) == 11
    assert sum(row["source_group"] == "FUNCTION" for row in supported) == 5

    html = (SITE / "phase_05_2.html").read_text(encoding="utf-8")
    assert EXACT_PROVENANCE in html
    table = html.split("<section id=\"final-lexicon\"", 1)[1].split("</tbody>", 1)[0]
    assert table.count("<tr><td>") == 16
    assert table.count("<details>") == 16
    assert "POS mismatches" in html and "<strong>7</strong>" in html
    assert "HMM tagset review" in html and "<strong>1</strong>" in html
    assert "unresolved target contexts" in html and "<strong>9</strong>" in html
    assert "MWEs separated" in html and "<strong>7</strong>" in html
    mwe_rows = read_tsv(ROOT / "data/experiments/phase52_nllb_multiword_expressions.tsv")
    assert len(mwe_rows) == 7
    mwe_table = html.split("Multiword expressions (separate resource)", 1)[1].split("</tbody>", 1)[0]
    assert mwe_table.count("<tr><td>") == len(mwe_rows)


def test_versioned_outputs_coexist_with_preserved_historical_outputs() -> None:
    outputs = ROOT / "outputs"
    assert {"phase_documentation", "reports"} <= {p.name for p in outputs.iterdir()}
    assert all((ROOT / relative).is_file() for relative in HISTORICAL_FINAL_OUTPUT_HASHES)
    assert all((ROOT / relative).is_file() for relative in V21_VERSIONED_OUTPUTS)
    actual_files = {p.relative_to(SITE).as_posix() for p in SITE.rglob("*") if p.is_file()}
    assert PAGE_NAMES | {"assets/styles.css", "assets/flow.css"} <= actual_files


def test_historical_outputs_are_byte_identical_and_v21_fingerprint_is_current() -> None:
    for relative, expected in HISTORICAL_FINAL_OUTPUT_HASHES.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    assert versioned_output_fingerprint() == EXPECTED_V21_OUTPUT_FINGERPRINT


def test_static_site_has_no_remote_assets() -> None:
    for path in SITE.rglob("*"):
        if path.suffix not in {".html", ".css"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"<script[^>]+src=\"https?://", text, flags=re.IGNORECASE)
        assert not re.search(r"<link[^>]+href=\"https?://", text, flags=re.IGNORECASE)

