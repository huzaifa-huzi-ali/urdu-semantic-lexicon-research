from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from src import final_contextual_single_urdu_lemma_pipeline_v2 as v2

ROOT = Path(__file__).resolve().parents[1]
PRIOR_FINAL_HASHES = {
    "data/experiments/final_contextual_single_urdu_lemma_audit.tsv": "34a7628e191f373313a6178a1d0f5826590dff639070bca011ec7554956cfeec",
    "data/experiments/final_contextual_single_urdu_lemma_review_queue.tsv": "a4f3d3723741a07fcb2ea763ad3b1bdaf91e1176195e68b74dc6642ea8d65b07",
    "data/experiments/final_contextual_single_urdu_lemma_run_manifest.json": "00ab459b8a2f2ddab169a1e0797eece59d5313cc5b30c528f74815a25668dc4f",
    "outputs/final_contextual_single_urdu_lemma_lexicon.tsv": "7b95916d42e91e46ef8ae1156f735b70d3a593165eebf5a7fb7d857dd8944b7f",
    "outputs/final_contextual_urdu_mwe_resource.tsv": "dbb5f9aefeb980c8d4e7ea7a239f0d2313c41594896cee7be41e4fca301786d2",
    "outputs/reports/final_contextual_single_urdu_lemma_report.html": "be60a07e18b78827cdb42a534350bedbed062a3a4e52db7359daa617de73be01",
}


def token(index, form, lemma, upos, xpos="_", head="0", deprel="root"):
    return {"index": index, "id": str(index + 1), "form": form, "lemma": lemma, "upos": upos,
            "xpos": xpos, "feats": "_", "head": head, "deprel": deprel, "deps": "_", "misc": "_"}


class Translator:
    def __init__(self, text): self.text = text
    def translate(self, _sentence): return {"text": self.text, "model_version": "fixture", "settings": "{}"}


class Aligner:
    def __init__(self, links, expected_tokens=None): self.links, self.expected_tokens = links, expected_tokens
    def align(self, english_tokens, _urdu_tokens):
        if self.expected_tokens is not None:
            assert english_tokens == self.expected_tokens
        return {"mwmf": self.links}


class UDPipe:
    def __init__(self, tokens): self.tokens = tokens
    def tag(self, sentence):
        raw = "\n".join(f"{t['id']}\t{t['form']}\t{t['lemma']}\t{t['upos']}\t{t['xpos']}\t_\t{t['head']}\t{t['deprel']}\t_\t_" for t in self.tokens) + "\n"
        return {"raw": raw, "tokens": self.tokens, "raw_response": {"model":"urdu-udtb-ud-2.17-251125","result":raw},
                "request_timestamp_utc":"2026-10-15T00:00:00Z", "endpoint_url":"https://lindat.mff.cuni.cz/services/udpipe/api/process",
                "requested_model_id":"urdu-udtb-ud-2.17-251125", "returned_model_id":"urdu-udtb-ud-2.17-251125", "service_result":"SUCCESS"}


def configs(): return v2.load_configs()


def test_punctuation_is_separated_without_changing_urdu_words():
    _, correction = configs()
    prepared = v2.prepare_udpipe_input("وہ کریں.نا، پھر جائیں؟", correction["special_rules"]["punctuation_to_separate"])
    assert prepared["sentence"] == "وہ کریں . نا ، پھر جائیں ؟"
    assert prepared["tokens"][1] == "کریں"
    assert prepared["tokens"][3] == "نا"


def test_hosted_client_requests_parser():
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"model":"urdu-udtb-ud-2.17-251125", "result":"1\tلفظ\tلفظ\tNOUN\tNN\t_\t0\troot\t_\t_\n"}
    class Session:
        posted = None
        def post(self, _endpoint, data, timeout): self.posted = data; return Response()
    config, _ = configs(); session = Session(); client = v2.UDPipeHostedParserClient(config["udpipe"], session)
    result = client.tag("لفظ .")
    assert "parser" in session.posted
    assert result["service_result"] == "SUCCESS"


def test_tuesday_temporal_name_accepts_propn_and_preserves_special_class():
    config, correction = configs()
    source = {"document_id":"0000003","token_id":"190","source_id":"0000003:190","english_lemma":"Tuesday","english_c7_pos":"NPD1","english_broad_pos":"PROPN","english_usas_tags":"T1.3"}
    context = correction["context_overrides"]["0000003:190"]
    udp = UDPipe([token(0,"میں","میں","PRON"),token(1,"منگل","منگل","PROPN","NNP"),token(2,"کو","کو","ADP","PSP"),token(3,"سفر","سفر","NOUN"),token(4,"کروں","کرنا","VERB"),token(5,"گا","گانا","AUX"),token(6,".",".","PUNCT")])
    row = v2.evaluate_context(source,None,context,Translator("میں منگل کو سفر کروں گا."),Aligner([[4,1]]),udp,config,correction,"2026-10-15T00:00:00Z")
    assert row["final_status"] == v2.SUPPORTED
    assert row["support_class"] == "TEMPORAL_NAME_COMPATIBILITY_SUPPORT"
    assert row["observed_udpipe_upos"] == "PROPN"


def test_nt_is_distinct_source_but_expanded_to_not_only_for_alignment():
    config, correction = configs()
    source = {"document_id":"0000007","token_id":"161","source_id":"0000007:161","english_lemma":"n't","english_c7_pos":"XX","english_broad_pos":"PART","english_usas_tags":"Z6"}
    context = config["contexts"]["0000007:161"]
    expected = ["She","is","not","honest","."]
    udp = UDPipe([token(0,"وہ","وہ","PRON"),token(1,"ایماندار","ایماندار","ADJ"),token(2,"نہیں","نہیں","PART","NEG"),token(3,"ہے","ہے","AUX"),token(4,"۔","۔","PUNCT")])
    row = v2.evaluate_context(source,None,context,Translator("وہ ایماندار نہیں ہے۔"),Aligner([[2,2]],expected),udp,config,correction,"2026-10-15T00:00:00Z")
    assert row["source_id"] == "0000007:161"
    assert row["selected_urdu_target_surface"] == "نہیں"
    assert row["support_class"] == "NEGATIVE_CONTRACTION_SUPPORT"


def test_at_uses_dependency_constrained_function_word_alignment_not_simalign_target():
    config, correction = configs()
    source = {"document_id":"0000007","token_id":"310","source_id":"0000007:310","english_lemma":"at","english_c7_pos":"II","english_broad_pos":"ADP","english_usas_tags":"Z5"}
    context = config["contexts"]["0000007:310"]
    tokens = [token(0,"میں","میں","PRON",head="2",deprel="nsubj"), token(1,"اسٹیشن","اسٹیشن","NOUN",head="0",deprel="root"),
              token(2,"پر","پر","ADP","PSP",head="2",deprel="case"), token(3,"تھا","تھا","AUX",head="2",deprel="cop"), token(4,".",".","PUNCT",head="2",deprel="punct")]
    row = v2.evaluate_context(source,None,context,Translator("میں اسٹیشن پر تھا."),Aligner([[4,1]]),UDPipe(tokens),config,correction,"2026-10-15T00:00:00Z")
    assert row["final_status"] == v2.SUPPORTED
    assert row["alignment_origin"] == "FUNCTION_WORD_CONSTRAINED_ALIGNMENT"
    assert row["support_class"] == "FUNCTION_WORD_CONSTRAINED_ALIGNMENT_SUPPORT"
    assert json.loads(row["recorded_alignment_link"])["not_simalign_target_alignment"] is True


def test_release_control_requires_real_chhorna_verb_output():
    config, correction = configs()
    source = {"document_id":"0000003","token_id":"040","source_id":"0000003:040","english_lemma":"release","english_c7_pos":"VVI","english_broad_pos":"VERB","english_usas_tags":"A1.7- A9-"}
    context = correction["release_control"]["candidates"][2]
    tokens = [token(0,"میں","میں","PRON"),token(1,"گھوڑوں","گھوڑا","NOUN"),token(2,"کو","کو","ADP"),token(3,"چھوڑ","چھوڑنا","VERB","VM"),token(4,"دیتا","دےنا","VERB"),token(5,"ہوں","ہے","AUX"),token(6,".",".","PUNCT")]
    row = v2.evaluate_context(source,None,context,Translator("میں گھوڑوں کو چھوڑ دیتا ہوں."),Aligner([[1,3]]),UDPipe(tokens),config,correction,"2026-10-15T00:00:00Z",english_target_surface="release",controlled_release=True)
    assert row["selected_urdu_target_surface"] == "چھوڑ"
    assert row["observed_udpipe_lemma"] == "چھوڑنا"
    assert row["observed_udpipe_upos"] == "VERB"
    assert row["support_class"] == "APPROVED_TARGET_CONTROLLED_SUPPORT"


def test_alignment_surface_integrity_error_blocks_pos_comparison():
    config, correction = configs()
    source = {"document_id":"x","token_id":"1","source_id":"x:1","english_lemma":"model","english_c7_pos":"NN1","english_broad_pos":"NOUN","english_usas_tags":"X4.2"}
    context = {"sentence":"This model works.","provider":"fixture"}
    tokens = [token(0,"غلط","غلط","NOUN"),token(1,"ماڈل","ماڈل","NOUN"),token(2,".",".","PUNCT")]
    row = v2.evaluate_context(source,None,context,Translator("یہ ماڈل."),Aligner([[1,0]]),UDPipe(tokens),config,correction,"2026-10-15T00:00:00Z")
    assert row["final_status"] == v2.ALIGNMENT_INTEGRITY_ERROR
    assert row["broad_pos_comparison"] == ""


def test_prior_final_artifacts_remain_byte_identical():
    for relative, expected in PRIOR_FINAL_HASHES.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected


def test_versioned_outputs_account_for_33_when_present():
    path = ROOT / "data/experiments/final_contextual_single_urdu_lemma_v2_audit.tsv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"))
    assert len(rows) == 33
    assert len({r["source_id"] for r in rows}) == 33
    assert all(r["alignment_surface_integrity"] == "PASS" for r in rows if r["final_status"] == v2.SUPPORTED)
