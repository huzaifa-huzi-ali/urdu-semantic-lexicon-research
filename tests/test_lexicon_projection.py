import csv
import hashlib
import inspect
from pathlib import Path

import src.lexicon_projection as projection


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_raw_inputs_are_unchanged() -> None:
    english = projection.ROOT / "data" / "raw" / "english_semantic_lexicon.txt"
    before = digest(english)
    projection.build_audit_records(translator=lambda lemma: "کتاب")
    assert digest(english) == before


def test_active_pipeline_never_references_the_inactive_urdu_lexicon() -> None:
    source = inspect.getsource(projection)
    assert "URDU_REFERENCE" not in source
    assert "lexicon_parser" not in source


def test_each_english_record_is_translated_once_without_sentence_context() -> None:
    calls: list[str] = []

    def translator(lemma: str) -> str:
        calls.append(lemma)
        return "کتاب"

    source_rows = projection.read_english_records()
    audit = projection.build_audit_records(translator=translator)
    assert len(source_rows) == 48 and len(audit) == 48
    assert calls == [row.lemma for row in source_rows]
    assert all(" " not in lemma for lemma in calls)


def test_projected_cle_mapping_and_safe_category_rules() -> None:
    assert projection.projected_cle_mapping("NOUN")["projected_cle_urdu_pos"] == "NN"
    assert projection.projected_cle_mapping("VERB")["projected_cle_urdu_pos"] == "VBI"
    for category in ("DET", "OTHER"):
        mapping = projection.projected_cle_mapping(category)
        assert mapping["mapping_status"] == "REVIEW_REQUIRED"
        assert mapping["projected_cle_urdu_pos"] == ""


def test_audit_has_only_corrected_fields_and_no_banned_result_label() -> None:
    audit = projection.build_audit_records(translator=lambda lemma: "کتاب")
    assert set(audit[0]) == set(projection.AUDIT_COLUMNS)
    assert projection.AUDIT_COLUMNS == [
        "document_id", "token_id", "english_lemma", "english_c7_pos", "english_broad_pos",
        "english_usas_tags", "urdu_surface_candidate", "normalized_urdu_candidate",
        "projected_cle_urdu_pos", "projected_urdu_broad_pos", "projection_status",
        "projected_usas_tags", "notes",
    ]
    banned = {"VERIFIED", "CONFIRMED", "GOLD", "POS_MATCH"}
    assert not (banned & {row["projection_status"] for row in audit})


def test_det_and_other_are_reviewed_and_never_enter_final_output(tmp_path: Path) -> None:
    det = {"english_lemma": "the", "english_c7_pos": "AT", "english_usas_tags": "Z5", "normalized_urdu_candidate": "یہ", "projected_cle_urdu_pos": "", "projection_status": "REVIEW_REQUIRED"}
    other = {**det, "english_lemma": "did", "english_c7_pos": "VDD"}
    lexical = {**det, "english_lemma": "tasks", "english_c7_pos": "NN2", "normalized_urdu_candidate": "کام", "projected_cle_urdu_pos": "NN", "projected_usas_tags": "Z5", "projection_status": "PROJECTED_LEXICAL_CANDIDATE"}
    output = projection.write_final_lexicon([det, other, lexical], tmp_path / "final.txt")
    text = output.read_text(encoding="utf-8")
    assert "tasks" in text and "the" not in text and "did" not in text


def test_final_has_exactly_six_columns_and_uses_cle_codes(tmp_path: Path) -> None:
    record = {
        "english_lemma": "tasks", "english_c7_pos": "NN2", "english_usas_tags": "A1.1.1 P1",
        "normalized_urdu_candidate": "کام", "projected_cle_urdu_pos": "NN",
        "projected_usas_tags": "A1.1.1 P1", "projection_status": "PROJECTED_LEXICAL_CANDIDATE",
    }
    output = projection.write_final_lexicon([record], tmp_path / "final.txt")
    lines = output.read_text(encoding="utf-8").splitlines()
    header_index = next(index for index, line in enumerate(lines) if line.startswith("English Lemma"))
    assert [part.strip() for part in lines[header_index].split("|")] == projection.FINAL_COLUMNS
    data = lines[header_index + 2]
    assert len(data.split("|")) == 6
    assert data.split("|")[4].strip() == "NN"
    assert data.split("|")[4].strip() not in {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}


def test_written_audit_uses_required_schema(tmp_path: Path) -> None:
    records = projection.build_audit_records(translator=lambda lemma: "کتاب")
    path = projection.write_tsv(records, tmp_path / "audit.tsv")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert list(rows[0]) == projection.AUDIT_COLUMNS


def test_review_queue_has_26_seven_column_rows_and_preserves_final_file(tmp_path: Path) -> None:
    with projection.AUDIT_PATH.open(encoding="utf-8", newline="") as handle:
        audit = list(csv.DictReader(handle, delimiter="\t"))
    review_input = [row for row in audit if row["projection_status"] != "PROJECTED_LEXICAL_CANDIDATE"]
    site_index = projection.ROOT / "outputs" / "phase_documentation" / "index.html"
    site_before = digest(site_index)
    review_path = projection.write_review_queue_lexicon(review_input, tmp_path / "review.txt")
    assert not projection.FINAL_PATH.exists()
    assert digest(site_index) == site_before
    lines = review_path.read_text(encoding="utf-8").splitlines()
    header_index = next(
        index
        for index, line in enumerate(lines)
        if "English Lemma" in line and "Why Excluded" in line
    )
    rows = [line for line in lines[header_index + 2:] if line]
    assert len(review_input) == 26 and len(rows) == 26
    parse_cells = lambda line: [part.strip() for part in line.strip("|").split("|")]
    assert parse_cells(lines[header_index]) == projection.REVIEW_FINAL_COLUMNS
    assert all(len(parse_cells(row)) == 7 for row in rows)
    assert all(parse_cells(row)[5] == "" and parse_cells(row)[6] for row in rows)
    assert all(row["projection_status"] != "PROJECTED_LEXICAL_CANDIDATE" for row in review_input)
