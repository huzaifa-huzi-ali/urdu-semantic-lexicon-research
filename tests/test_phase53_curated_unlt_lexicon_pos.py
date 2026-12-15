from __future__ import annotations

import csv
import hashlib
import unicodedata
from pathlib import Path

from src import phase53_curated_unlt_lexicon_pos as p

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "docs/resources/UNLT-POS-Train-Dataset.txt"
DATASET_SHA256 = "32a576ff6a4d0f7a467ec2248a82ce9c42b7744b4219c8871b4656fdd71d397d"


def source(lemma="check", urdu="کتاب", c7="NN1", doc="1", token="1", group="CONTENT"):
    return {"document_id": doc, "token_id": token, "english_lemma": lemma,
            "english_c7_pos": c7, "english_broad_pos": "WRONG_IGNORED",
            "english_usas_tags": "Q1.2", "nllb_urdu_candidate": urdu,
            "source_group": group}


def phase52(urdu="کتاب", status="SYNTHETIC_CONTEXT_POS_SUPPORTED", pos="NN"):
    return {"document_id": "1", "token_id": "1", "nllb_urdu_candidate": urdu,
            "phase52_status": status, "observed_hmm_pos": pos}


def test_dataset_hash_encoding_shape_and_metadata_are_read_only():
    before = DATASET.read_bytes()
    assert hashlib.sha256(before).hexdigest() == DATASET_SHA256
    assert before.startswith(b"\xef\xbb\xbf")
    meta = p.dataset_metadata(DATASET)
    assert (meta["row_count"], meta["unique_lemma_count"], meta["duplicate_lemma_count"]) == (181863, 17064, 8501)
    assert DATASET.read_bytes() == before


def test_exact_lookup_keeps_surfaces_and_does_not_merge_spellings_or_meanings():
    lookup = {"حفاظت": ["NN"], "تحفظ": ["NN"], "کتاب": ["NN"]}
    spellings = {word: word for word in lookup}
    exact = p.build_audit([source(urdu="حفاظت")], lookup, spellings, [])[0]
    near = p.build_audit([source(urdu="حفاظتہ")], lookup, spellings, [])[0]
    nfc = p.build_audit([source(urdu="e\u0301")], {unicodedata.normalize("NFC", "e\u0301"): ["NN"]},
                        {unicodedata.normalize("NFC", "e\u0301"): "é"}, [])[0]
    assert exact["phase53_status"] == p.SUPPORTED_STATUS
    assert near["phase53_status"] == p.NOT_FOUND_STATUS
    assert near["nllb_selected_urdu_candidate"] == "حفاظتہ"
    assert nfc["phase53_status"] == p.SUPPORTED_STATUS
    assert nfc["nllb_selected_urdu_candidate"] == "e\u0301"


def test_multiple_distinct_labels_are_preserved_as_ambiguous():
    rows = p.build_audit([source(urdu="کتاب")], {"کتاب": ["NN", "NN", "JJ"]}, {"کتاب": "کتاب"}, [])[0]
    assert rows["curated_all_pos_labels"] == "NN | JJ"
    assert rows["phase53_status"] == p.AMBIGUOUS_STATUS
    assert rows["curated_broad_pos"] == ""


def test_single_label_broad_mapping_and_english_c7_crosswalk():
    candidate = source(urdu="کتاب", c7="NN1")
    row = p.build_audit([candidate], {"کتاب": ["NN"]}, {"کتاب": "کتاب"}, [])[0]
    assert row["english_broad_pos"] == "NOUN"
    assert row["curated_broad_pos"] == "NOUN"
    assert row["phase53_status"] == p.SUPPORTED_STATUS
    mismatch = p.build_audit([source(urdu="کتاب", c7="VVD")], {"کتاب": ["NN"]}, {"کتاب": "کتاب"}, [])[0]
    assert mismatch["english_broad_pos"] == "VERB"
    assert mismatch["phase53_status"] == p.MISMATCH_STATUS
    unknown = p.build_audit([source(urdu="کتاب")], {"کتاب": ["PU"]}, {"کتاب": "کتاب"}, [])[0]
    assert unknown["phase53_status"] == p.TAGSET_REVIEW_STATUS
    assert unknown["curated_raw_pos"] == "PU"


def test_phase52_fallback_is_only_linked_for_exact_not_found_candidate():
    not_found = p.build_audit([source(urdu="ناموجود")], {}, {}, [phase52(urdu="ناموجود")])[0]
    mismatch_candidate = p.build_audit([source(urdu="ناموجود")], {}, {}, [phase52(urdu="دیگر")])[0]
    found = p.build_audit([source(urdu="کتاب")], {"کتاب": ["NN"]}, {"کتاب": "کتاب"}, [phase52()])[0]
    assert not_found["phase53_status"] == p.NOT_FOUND_STATUS
    assert not_found["phase52_status"] == "SYNTHETIC_CONTEXT_POS_SUPPORTED"
    assert not_found["evidence_source"] == "PHASE52_FALLBACK_REFERENCE"
    assert mismatch_candidate["phase52_status"] == ""
    assert mismatch_candidate["evidence_source"] == "CURATED_LOOKUP_ONLY"
    assert found["phase53_status"] == p.SUPPORTED_STATUS
    assert found["evidence_source"] == "CURATED_UNLT_LEMMA_POS_DATASET"
    assert found["phase52_status"] == ""


def test_all_phase52_candidates_are_processed_once_and_mwes_excluded():
    config = __import__("json").loads((ROOT / "config/phase53_curated_unlt_lexicon_config.json").read_text(encoding="utf-8"))
    candidates = p.candidate_rows(ROOT / config["content_candidates_path"], ROOT / config["function_candidates_path"])
    audit = p.read_tsv(ROOT / config["phase52_audit_path"])
    rows = p.build_audit(candidates, {}, {}, audit)
    assert len(rows) == 33
    assert sum(r["source_group"] == "CONTENT" for r in rows) == 22
    assert sum(r["source_group"] == "FUNCTION" for r in rows) == 11
    assert not any(" " in r["nllb_selected_urdu_candidate"] for r in rows)


def test_module_never_invokes_qwen_or_hmm():
    source_text = (ROOT / "src/phase53_curated_unlt_lexicon_pos.py").read_text(encoding="utf-8")
    assert "phase52_open_hmm_adapter" not in source_text
    assert "transformers" not in source_text.lower()
    assert "from_pretrained" not in source_text
