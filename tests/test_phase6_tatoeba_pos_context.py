from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from nltk.data import path as nltk_data_path

from src import phase6_tatoeba_pos_context as p

ROOT = Path(__file__).resolve().parents[1]
nltk_data_path.insert(0, str(ROOT / ".nltk_data"))


def fixture_pair(sentence="It looks like rain.", translation="یہ بارش جیسا لگتا ہے۔", target="like"):
    return {"id": 301, "text": sentence, "lang": "eng", "license": "CC BY 2.0 FR", "owner": "fixture",
            "translations": [{"id": 401, "text": translation, "lang": "urd", "license": "CC BY 2.0 FR",
                              "owner": "fixture-urdu", "is_direct": True}]}


def source_row():
    return {"document_id": "0000007", "token_id": "070", "english_lemma": "like",
            "english_c7_pos": "II", "english_broad_pos": "ADP", "projected_english_usas_tags": "Z5",
            "nllb_selected_urdu_candidate": "جیسے", "phase55_resolution_status": "MANUAL_CONTEXTUAL_POS_SUPPORTED"}


def test_english_context_selection_requires_exact_once_and_matching_broad_pos():
    selected, why, _ = p.choose_context([fixture_pair()], "like", "ADP")
    assert selected and selected["target_tag"] == "IN" and selected["target_broad"] == "ADP"
    assert why == "TATOEBA_DIRECT_PAIR_TARGET_ONCE_CONTEXTUAL_BROAD_POS_MATCH"
    wrong = fixture_pair("I like apples.")
    selected, _, _ = p.choose_context([wrong], "like", "ADP")
    assert selected is None
    repeated = fixture_pair("Like this, I like rain.")
    selected, _, _ = p.choose_context([repeated], "like", "ADP")
    assert selected is None


def test_only_direct_urdu_translations_are_selected():
    entry = fixture_pair()
    entry["translations"][0]["is_direct"] = False
    chosen, _, _ = p.choose_context([entry], "like", "ADP")
    assert chosen is None


def test_nllb_receives_full_sentence_and_original_candidate_is_preserved():
    class Translator:
        called = []
        def translate(self, text):
            self.called.append(text)
            return {"text": "یہ بالکل جیسے بارش ہے۔", "model_version": "fixture", "settings": '{"do_sample":false}'}
    class Tagger:
        tagset = ["PSP"]
        def tag(self, sentence):
            return [{"surface": "جیسے", "tag": "PSP", "index": 2}]
    context, why, _ = p.choose_context([fixture_pair()], "like", "ADP")
    translator = Translator()
    config = {"nllb": {"model_name": "fixture"}, "hmm": {"provider_name": "mock_hmm"}}
    row = p.evaluate_row(source_row(), context, why, [], translator, Tagger(), config, "2026-10-15T00:00:00Z")
    assert translator.called == ["It looks like rain."]
    assert row["nllb_selected_urdu_candidate"] == "جیسے"
    assert row["nllb_contextual_urdu_sentence"] == "یہ بالکل جیسے بارش ہے۔"
    assert row["phase6_status"] == "CONTEXTUAL_NLLB_POS_SUPPORTED"
    assert row["projected_english_usas_tags"] == "Z5"


def test_multitoken_aligned_target_is_not_forced_to_one_token():
    class Translator:
        def translate(self, text):
            return {"text": "یہ الفاظ درست ہیں۔", "model_version": "fixture", "settings": "{}"}
    class Tagger:
        tagset = ["NN"]
        def tag(self, sentence):
            return [{"surface": "الفاظ", "tag": "NN", "index": 1}]
    context, why, _ = p.choose_context([fixture_pair()], "like", "ADP")
    row = p.evaluate_row(source_row(), context, why, [], Translator(), Tagger(),
                         {"nllb": {"model_name": "fixture"}, "hmm": {"provider_name": "mock"}},
                         "2026-10-15T00:00:00Z", aligner=lambda *_: {"span": "نئے الفاظ", "multiword": True,
                                                                         "method": "fixture_word_aligner", "raw": {"x": 1}})
    assert row["phase6_status"] == "CONTEXTUAL_NLLB_MULTIWORD_TARGET"
    assert row["aligned_urdu_span"] == "نئے الفاظ"


def test_all_33_source_records_and_duplicates_are_preserved():
    rows = p.read_tsv(ROOT / "data/experiments/phase54_unified_pos_evidence_audit.tsv")
    selected = [r for r in rows if r["source_group"] in {"CONTENT", "FUNCTION"}]
    assert len(selected) == 33
    assert len({(r["document_id"], r["token_id"]) for r in selected}) == 33
    assert sum(r["english_lemma"] == "of" for r in selected) == 2


def test_phase6_never_uses_qwen_or_changes_prior_phase_bytes():
    prior = [
        "data/experiments/phase54_unified_pos_evidence_audit.tsv",
        "data/experiments/phase55_reviewed_pos_resolution_audit.tsv",
        "data/experiments/phase52_hmm_pos_audit.tsv",
        "outputs/phase_documentation/phase_05_5.html",
        "tools/Urdu-POS-Tagger/Training_data.txt",
    ]
    hashes = {x: hashlib.sha256((ROOT / x).read_bytes()).hexdigest() for x in prior}
    source = (ROOT / "src/phase6_tatoeba_pos_context.py").read_text(encoding="utf-8")
    assert "AutoModelForCausalLM" not in source
    assert "qwen_sentence_generator" not in source
    assert "from src.phase52_open_hmm_adapter import UrduHmmAdapter" in source
    assert "AutoModelForSeq2SeqLM.from_pretrained" in source
    assert hashes == {x: hashlib.sha256((ROOT / x).read_bytes()).hexdigest() for x in prior}


def test_required_tatoeba_phases_statuses_and_raw_evidence_fields_exist():
    assert set(p.STATUSES) == {
        "CONTEXTUAL_NLLB_POS_SUPPORTED", "CONTEXTUAL_NLLB_POS_MISMATCH", "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT",
        "CONTEXTUAL_NLLB_MULTIWORD_TARGET", "TATOEBA_ENGLISH_POS_CONTEXT_NOT_FOUND", "TATOEBA_ENGLISH_POS_CONTEXT_REVIEW",
        "CONTEXTUAL_NLLB_ALIGNMENT_REVIEW", "CONTEXTUAL_NLLB_HMM_TAGSET_REVIEW", "CONTEXTUAL_NLLB_HMM_RUNTIME_ERROR",
    }
    for col in ("tatoeba_english_sentence_id", "tatoeba_urdu_sentence_id", "english_contextual_pos_raw_output",
                "raw_alignment_output", "raw_urdu_hmm_output", "tatoeba_english_license", "tatoeba_urdu_license"):
        assert col in p.AUDIT_COLUMNS


def test_full_run_outputs_have_all_sources_statuses_html_sections_and_projection_boundary():
    audit_path = ROOT / "data/experiments/phase6_tatoeba_pos_context_audit.tsv"
    assert audit_path.is_file()
    audit = p.read_tsv(audit_path)
    assert len(audit) == 33
    source = {(r["document_id"], r["token_id"]): r for r in p.read_tsv(ROOT / "data/experiments/phase54_unified_pos_evidence_audit.tsv")}
    for row in audit:
        prior = source[(row["document_id"], row["token_id"])]
        assert row["nllb_selected_urdu_candidate"] == prior["nllb_selected_urdu_candidate"]
        if row["phase6_status"] != "CONTEXTUAL_NLLB_POS_SUPPORTED":
            assert row["projected_english_usas_tags"] == ""
    page = (ROOT / "outputs/phase_documentation/phase_06.html").read_text(encoding="utf-8")
    for heading in ("Contextual NLLB POS-supported candidates", "Contextual NLLB POS mismatches",
                    "Changed Urdu candidate/span cases", "Multiword targets", "Unavailable/review cases"):
        assert heading in page
    assert "<details>" in page and "Raw POS and alignment output" in page
    assert "English USAS semantic labels are projected to Urdu translation candidates after POS compatibility checking." in page

