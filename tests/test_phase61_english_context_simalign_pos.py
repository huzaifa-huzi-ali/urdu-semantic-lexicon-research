from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from nltk.data import path as nltk_data_path

from src import phase61_english_context_simalign_pos as p

ROOT = Path(__file__).resolve().parents[1]
nltk_data_path.insert(0, str(ROOT / ".nltk_data"))

PHASE6_IMMUTABLE = {
    "src/phase6_tatoeba_pos_context.py": "f3f0f86bfe6130c5305ff9f5631dfc62c145db156215b36c5ee3ce7eb0c57285",
    "config/phase6_tatoeba_pos_context_config.json": "065afb5b29077846b3b23ab56423c2f185b35c6b3a6853815eaeb5b773c7d9d4",
    "docs/phase6_tatoeba_pos_context_protocol.md": "a7878aec25f58932a99dde624e7be590b7b5a98ef7cde8c33a8d9af1c0a98bb4",
    "data/experiments/phase6_tatoeba_pos_context_audit.tsv": "f8031c0cabbebcff885d49c32ff875c775f429ec9d8f99ca794e5cd0f69066fc",
    "data/experiments/phase6_tatoeba_pos_context_review_queue.tsv": "47151cd85050c3bd3f262a91d06ce545a52391e8c5a306e63d9695c04eeb25b2",
    "data/external/tatoeba_phase6/selected_pairs.tsv": "89873b7604141e811b4f0d0494ff86dc53262016ebf90fc41e76ccb700c39b24",
    "data/external/tatoeba_phase6/retrieval_manifest.json": "aa3d863f390885e4c8e3309e5053b5091dcbaa8b83f6a8f5133a0a90271e07de",
    "outputs/reports/phase6_tatoeba_pos_context_report.md": "bac41a573cb1542907ef6db0dd1af472a472601850637336a42e501639817fa3",
    "outputs/phase_documentation/phase_06.html": "b8687077bbcdeff60994468c3515df604fa6c071b53fce93b4e14ddb9dc2650a",
}


def fixture(sentence: str, sentence_id: int = 1):
    return {"id": sentence_id, "text": sentence, "lang": "eng", "license": "CC BY 2.0 FR", "owner": "fixture"}


def source():
    return {"document_id": "0000007", "token_id": "070", "english_lemma": "like", "english_c7_pos": "II",
            "english_broad_pos": "ADP", "projected_english_usas_tags": "Z5", "nllb_selected_urdu_candidate": "جیسے"}


def phase6_history(sid: str = "1"):
    return {"tatoeba_english_sentence_id": sid, "tatoeba_urdu_sentence_id": "77", "tatoeba_urdu_paired_sentence": "تاریخی حوالہ"}


def mock_config():
    return {"nllb": {"model_name": "fixture-nllb"},
            "simalign": {"provider": "cisnlp/simalign", "package_version": "0.4", "model_id": "bert-base-multilingual-cased",
                         "token_type": "bpe", "matching_methods": "mai", "selected_method": "itermax", "device": "cpu", "layer": 8, "local_files_only": True},
            "hmm": {"provider_name": "fixture-hmm"}}


def test_selection_needs_only_english_sentence_and_pos_match():
    picked, attempts = p.select_english_context([fixture("It looks like rain.")], "like", "ADP")
    assert picked is not None
    assert picked["target"]["broad_pos"] == "ADP"
    assert attempts[0]["reason"] == "ELIGIBLE_POS_MATCH"
    # No translation array is present: a direct Urdu pair is not required.
    assert "translations" not in picked


def test_selection_skips_absent_repeated_and_wrong_pos_contexts():
    entries = [fixture("A new day."), fixture("I like this and like that."), fixture("I like apples.")]
    picked, attempts = p.select_english_context(entries, "like", "ADP")
    assert picked is None
    assert [a["reason"] for a in attempts] == ["TARGET_ABSENT", "TARGET_REPEATED", "BROAD_POS_MISMATCH"]


def test_tatoeba_request_is_english_only_and_does_not_require_or_return_translation_pairs():
    class Response:
        url = "https://api.tatoeba.org/v1/sentences?lang=eng"
        def raise_for_status(self): pass
        def json(self): return {"data": [fixture("It looks like rain.")], "paging": {"total": 1}}
    class Session:
        params = None
        def get(self, url, params, timeout):
            self.params = params
            return Response()
    session = Session()
    client = p.TatoebaEnglishClient({"api_base": "https://api.tatoeba.org/v1/sentences", "showtrans": "none"}, session)
    result = client.search("like")
    assert result and "translations" not in result[0]
    assert session.params["lang"] == "eng" and session.params["showtrans"] == "none"
    assert not any(k.startswith("trans:") for k in session.params)


def test_shortest_eligible_sentence_is_selected():
    entries = [fixture("The sky looks like a deep blue ocean.", 2), fixture("It looks like rain.", 1)]
    picked, _ = p.select_english_context(entries, "like", "ADP")
    assert picked["id"] == 1


def test_simalign_links_preserved_and_target_span_extracted():
    links = {"itermax": [[0, 0], [1, 1], [2, 2], [2, 3], [3, 4]], "inter": [[2, 2]]}
    aligned = p.target_alignment(links, "itermax", 2, ["یہ", "بالکل", "بار", "بار", "ہے۔"])
    assert aligned == {"indices": [2, 3], "span": "بار بار", "reason": ""}
    audit = p.target_alignment({"itermax": [[0, 0]]}, "itermax", 2, ["یہ"])
    assert audit["reason"] == "No SimAlign link for target English token."


def test_full_sentence_translation_simalign_and_hmm_alignment_are_used():
    class Translator:
        calls = []
        def translate(self, sentence):
            self.calls.append(sentence)
            return {"text": "یہ تمہیں پسند ہے؟", "model_version": "local", "settings": '{"do_sample":false}'}
    class Aligner:
        def align(self, en, ur):
            assert en == ["It", "looks", "like", "rain", "."]
            assert ur == ["یہ", "تمہیں", "پسند", "ہے؟"]
            return {"itermax": [[0, 0], [1, 1], [2, 2], [3, 3]]}
    class Tagger:
        tagset = ["NN", "PSP"]
        def tag(self, sentence):
            return [{"surface": x, "tag": "PSP" if x == "پسند" else "NN", "index": i} for i, x in enumerate(sentence.split())]
    picked, attempts = p.select_english_context([fixture("It looks like rain.")], "like", "ADP")
    translator = Translator()
    row = p.build_audit_row(source(), phase6_history(), {}, picked, attempts, translator, Aligner(), Tagger(),
                            mock_config(), "2026-10-15T00:00:00Z")
    assert translator.calls == ["It looks like rain."]
    assert row["original_nllb_urdu_candidate"] == "جیسے"
    assert row["aligned_urdu_span"] == "پسند"
    assert row["phase61_status"] == p.FINAL_SUPPORTED
    assert row["projected_english_usas_tags"] == "Z5"
    assert row["phase6_reference_tatoeba_urdu_sentence"] == "تاریخی حوالہ"
    assert json.loads(row["raw_simalign_alignment_links"])["itermax"] == [[0, 0], [1, 1], [2, 2], [3, 3]]


def test_one_to_many_is_retained_as_multiword_not_forced_to_one_pos():
    class Translator:
        def translate(self, sentence):
            return {"text": "یہ بہت زیادہ ہے۔", "model_version": "local", "settings": "{}"}
    class Aligner:
        def align(self, en, ur): return {"itermax": [[2, 1], [2, 2]]}
    class Tagger:
        tagset = ["RB", "JJ"]
        def tag(self, sentence): return [{"surface": x, "tag": "RB" if x == "بہت" else "JJ", "index": i} for i, x in enumerate(sentence.split())]
    picked, attempts = p.select_english_context([fixture("It looks like rain.")], "like", "ADP")
    row = p.build_audit_row(source(), {}, {}, picked, attempts, Translator(), Aligner(), Tagger(), mock_config(), "now")
    assert row["aligned_urdu_span"] == "بہت زیادہ"
    assert row["phase61_status"] == "MULTIWORD_SPAN_REVIEW"
    assert row["aligned_urdu_hmm_pos"] == "RB|JJ"
    assert row["projected_english_usas_tags"] == ""


def test_local_simalign_failure_does_not_fall_back_to_surface_matching():
    class Translator:
        def translate(self, sentence): return {"text": "یہ جیسے ہے۔", "model_version": "local", "settings": "{}"}
    class Tagger:
        tagset = ["JJ"]
        def tag(self, sentence): return [{"surface": "یہ", "tag": "JJ", "index": 0}, {"surface": "جیسے", "tag": "JJ", "index": 1}]
    picked, attempts = p.select_english_context([fixture("It looks like rain.")], "like", "ADP")
    row = p.build_audit_row(source(), {}, {}, picked, attempts, Translator(), None, Tagger(), mock_config(), "now",
                            aligner_error="LocalEntryNotFoundError: model unavailable")
    assert row["phase61_status"] == "ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS"
    assert row["aligned_urdu_span"] == ""
    assert "LocalEntryNotFoundError" in row["raw_simalign_alignment_links"]


def test_all_33_source_ids_and_duplicate_lemmas_are_in_scope():
    phase54 = p.read_tsv(ROOT / "data/experiments/phase54_unified_pos_evidence_audit.tsv")
    candidates = [r for r in phase54 if r["source_group"] in {"CONTENT", "FUNCTION"}]
    assert len(candidates) == 33
    assert len({(r["document_id"], r["token_id"]) for r in candidates}) == 33
    assert sum(r["english_lemma"] == "of" for r in candidates) == 2


def test_generated_phase61_audit_covers_all_33_and_preserves_candidates():
    audit_path = ROOT / "data/experiments/phase61_english_context_simalign_pos_audit.tsv"
    assert audit_path.is_file()
    audit = p.read_tsv(audit_path)
    p54 = {(r["document_id"], r["token_id"]): r for r in p.read_tsv(ROOT / "data/experiments/phase54_unified_pos_evidence_audit.tsv")}
    assert len(audit) == 33
    assert len({(r["document_id"], r["token_id"]) for r in audit}) == 33
    for row in audit:
        source_row = p54[(row["document_id"], row["token_id"])]
        assert row["original_nllb_urdu_candidate"] == source_row["nllb_selected_urdu_candidate"]
        if row["phase61_status"] != p.FINAL_SUPPORTED:
            assert row["projected_english_usas_tags"] == ""
    retrieval = p.read_tsv(ROOT / "data/external/tatoeba_phase61/english_context_retrieval.tsv")
    assert retrieval and all(r["sentence"] and r["raw_contextual_pos"] for r in retrieval)
    assert len(p.read_tsv(ROOT / "data/experiments/phase61_english_context_simalign_pos_review_queue.tsv")) >= 1


def test_phase1_to_phase6_artifacts_are_byte_identical_except_requested_site_navigation():
    for relative, expected in PHASE6_IMMUTABLE.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    for rel in ("data/experiments/phase54_unified_pos_evidence_audit.tsv", "data/experiments/phase55_reviewed_pos_resolution_audit.tsv",
                "tools/Urdu-POS-Tagger/Training_data.txt"):
        assert (ROOT / rel).is_file()


def test_phase61_has_no_qwen_or_nllb_isolated_lemma_call_path():
    text = (ROOT / "src/phase61_english_context_simalign_pos.py").read_text(encoding="utf-8")
    assert "AutoModelForCausalLM" not in text and "qwen_sentence_generator" not in text
    assert "translator.translate(selected[\"text\"])" in text
    assert "translator.translate(source[\"english_lemma\"]" not in text
    assert 'phase61_status"] = "CONTEXTUAL_NLLB_CANDIDATE_DIFFERENT"' not in text


def test_surface_difference_is_metadata_not_an_acceptance_gate():
    audit = p.read_tsv(ROOT / "data/experiments/phase61_english_context_simalign_pos_audit.tsv")
    rows = {(r["document_id"], r["token_id"]): r for r in audit}
    tasks = rows[("0000007", "060")]
    assert tasks["original_isolated_nllb_candidate"] == "کام"
    assert tasks["contextual_aligned_urdu_surface"] == "کاموں"
    assert tasks["contextual_surface_relation_to_original"] == "DIFFERENT_CONTEXTUAL_SURFACE"
    assert tasks["final_contextual_status"] == p.FINAL_SUPPORTED
    assert tasks["projected_english_usas_tags"] == tasks["english_usas_tags"]
    for row in audit:
        assert row["original_isolated_nllb_candidate"] == row["original_nllb_urdu_candidate"]
        assert row["contextual_aligned_urdu_surface"] == row["aligned_urdu_span"]


def test_required_statuses_notice_and_html_sections_exist():
    assert p.ALLOWED_STATUSES == {
        "CONTEXTUAL_POS_SUPPORTED_PROJECTED_ENGLISH_USAS_LABELS", "CONTEXTUAL_POS_MISMATCH",
        "MULTIWORD_SPAN_REVIEW", "ENGLISH_CONTEXT_UNAVAILABLE_OR_REVIEW",
        "ALIGNMENT_UNAVAILABLE_OR_AMBIGUOUS", "HMM_RUNTIME_FAILURE",
    }
    rendered = p.render_final_contextual_html([])
    assert p.SURFACE_NOTICE in rendered
    for title in ("Contextual POS-supported projected English USAS labels", "Contextual POS mismatches",
                  "Multiword-span review", "Technical review and unavailable evidence"):
        assert title in rendered


def test_realignment_uses_stored_context_translation_and_mock_simalign(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "ROOT", tmp_path)
    paths = {
        "phase54_audit_path": "phase54.tsv", "phase55_audit_path": "phase55.tsv",
        "outputs": {"audit_path": "audit.tsv", "review_queue_path": "review.tsv",
                    "retrieval_manifest_path": "manifest.json", "report_path": "report.md",
                    "documentation_page_path": "phase.html"},
        "nllb": {"model_name": "stored-model"},
        "simalign": {"provider": "cisnlp/simalign", "package_version": "0.4", "model_id": "bert-base-multilingual-cased",
                     "model": "bert", "token_type": "bpe", "matching_methods": "mai", "selected_method": "itermax",
                     "device": "cpu", "layer": 8, "local_files_only": True},
        "hmm": {"provider_name": "fixture-hmm"},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(paths), encoding="utf-8")
    p.write_tsv(tmp_path / "phase54.tsv", [{"document_id": "0000007", "token_id": "070", "source_group": "CONTENT",
        "english_lemma": "like", "english_c7_pos": "II", "english_broad_pos": "ADP", "projected_english_usas_tags": "Z5",
        "nllb_selected_urdu_candidate": "جیسے"}], list(("document_id", "token_id", "source_group", "english_lemma", "english_c7_pos",
        "english_broad_pos", "projected_english_usas_tags", "nllb_selected_urdu_candidate")))
    p.write_tsv(tmp_path / "phase55.tsv", [], ["document_id", "token_id", "phase55_resolution_status"])
    prior = {key: "" for key in p.AUDIT_COLUMNS}
    prior.update({"document_id": "0000007", "token_id": "070", "english_lemma": "like", "english_c7_pos": "II",
        "english_broad_pos": "ADP", "original_nllb_urdu_candidate": "جیسے", "tatoeba_english_sentence_id": "11",
        "tatoeba_english_sentence": "It looks like rain.", "english_tokens": json.dumps(["It", "looks", "like", "rain", "."]),
        "english_contextual_pos_raw": json.dumps([{"token": x, "tag": "IN" if x == "like" else "NN", "broad_pos": "ADP" if x == "like" else "NOUN",
                                                    "token_index": i} for i, x in enumerate(["It", "looks", "like", "rain", "."])]),
        "english_target_token_index": "2", "english_target_pos": "IN", "english_target_broad_pos": "ADP",
        "nllb_contextual_urdu_sentence": "یہ تمہیں پسند ہے؟", "nllb_model_name": "stored-model",
        "nllb_translation_timestamp_utc": "old-stamp", "phase61_status": "CONTEXTUAL_NLLB_ALIGNMENT_REVIEW"})
    p.write_tsv(tmp_path / "audit.tsv", [prior], p.AUDIT_COLUMNS)
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")

    class Aligner:
        def align(self, en, ur):
            assert en == ["It", "looks", "like", "rain", "."]
            assert ur == ["یہ", "تمہیں", "پسند", "ہے؟"]
            return {"itermax": [[2, 2]]}
    class Tagger:
        tagset = ["PSP", "NN"]
        def tag(self, sentence):
            assert sentence == "یہ تمہیں پسند ہے؟"  # full NLLB output, not the target span
            return [{"surface": token, "tag": "PSP" if token == "پسند" else "NN", "index": i}
                    for i, token in enumerate(sentence.split())]
    monkeypatch.setattr(p, "SimAlignAdapter", lambda _: Aligner())
    monkeypatch.setattr(p, "HMMTagger", lambda _: Tagger())
    rows = p.rerun_existing_alignment(config_path)
    assert len(rows) == 1
    assert rows[0]["nllb_contextual_urdu_sentence"] == "یہ تمہیں پسند ہے؟"
    assert rows[0]["nllb_translation_timestamp_utc"] == "old-stamp"
    assert rows[0]["aligned_urdu_span"] == "پسند"
    assert rows[0]["phase61_status"] == p.FINAL_SUPPORTED
    assert p.read_tsv(tmp_path / "review.tsv") == []


def test_current_final_contextual_accounting_and_model_provenance_is_preserved():
    audit = p.read_tsv(ROOT / "data/experiments/phase61_english_context_simalign_pos_audit.tsv")
    manifest = json.loads((ROOT / "data/external/tatoeba_phase61/retrieval_manifest.json").read_text(encoding="utf-8"))
    assert len(audit) == 33
    assert sum(row["final_contextual_status"] == p.FINAL_SUPPORTED for row in audit) == 10
    assert sum(row["final_contextual_status"] == "CONTEXTUAL_POS_MISMATCH" for row in audit) == 15
    assert sum(row["final_contextual_status"] in {p.FINAL_SUPPORTED, "CONTEXTUAL_POS_MISMATCH"} for row in audit) == 25
    assert sum(row["contextual_surface_relation_to_original"] == "DIFFERENT_CONTEXTUAL_SURFACE" for row in audit) == 15
    provenance = manifest["simalign_model_provenance"]
    assert provenance["canonical_model_id"] == "google-bert/bert-base-multilingual-cased"
    assert provenance["revision"] == "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
    assert provenance["weight_size_bytes"] > 0 and provenance["local_files_only"] is True
    assert manifest["simalign_smoke_test"]["selected_method"] == "itermax"
    report = (ROOT / "outputs/reports/phase61_english_context_simalign_pos_report.md").read_text(encoding="utf-8")
    assert p.SURFACE_NOTICE in report
    assert "25" in report and "Phase 5.2–5.5" in report

