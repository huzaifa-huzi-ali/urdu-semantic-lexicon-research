from __future__ import annotations
import csv, hashlib
from pathlib import Path
from src import phase51_unlt_tnt_evaluation as p

def record(c7="NN1"):
    return {"document_id":"1","token_id":"2","english_lemma":"model","english_c7_pos":c7,"english_broad_pos":"NOUN" if c7=="NN1" else "VERB","urdu_candidate":"ماڈل","synthetic_urdu_sentence":"یہ ماڈل مفید ہے۔","target_occurrence_count":"1","phase31_trace_join_status":"EXACT_PHASE31_CONSENSUS_MATCH","synthetic_context_status":"CLE_TAGGER_UNAVAILABLE"}
def config(): return {"enabled":True,"tnt_executable":str(Path(p.__file__)),"tnt_working_directory":"tools/UNLT/UNLT/Library_Projects/TNTTagger"}
def cle(_,__): return {"tagset":"CLE_URDU_POS_0.3","raw_output":"ماڈل\tNN","raw_stderr":"","tokens":[{"surface":"ماڈل","tag":"NN","index":0}]}
def test_tnt_absence_is_unavailable(): assert p.evaluate(record(),{"enabled":False,"tnt_executable":""})["phase51_status"]==p.UNAVAILABLE
def test_non_cle_cannot_support():
    def other(_,__): return {"tagset":"UNLT_OTHER","tokens":[{"surface":"ماڈل","tag":"NOUN","index":0}],"raw_output":"x","raw_stderr":""}
    assert p.evaluate(record(),config(),other)["phase51_status"]==p.TAGSET_REVIEW
def test_cle_nn_and_english_nn1_supports_and_retains_raw_output():
    row=p.evaluate(record(),config(),cle); assert row["phase51_status"]==p.SUPPORTED and row["unlt_raw_output"] and row["unlt_tagset"]
def test_cle_nn_and_english_vvd_mismatches(): assert p.evaluate(record("VVD"),config(),cle)["phase51_status"]==p.MISMATCH
def test_phase51_reads_stored_sentences_and_preserves_prior_phases(tmp_path:Path):
    files=[p.ROOT/"data/experiments/phase5_synthetic_context_pos_audit.tsv",p.ROOT/"data/experiments/phase41_semantic_tag_join_audit.tsv",p.ROOT/"outputs/phase_documentation/index.html"]
    before={x:hashlib.sha256(x.read_bytes()).hexdigest() for x in files}; rows=p.run(audit_path=tmp_path/"a",review_path=tmp_path/"r",report_path=tmp_path/"report",supported_path=tmp_path/"s")
    assert all(r["synthetic_urdu_sentence"] for r in rows) and before=={x:hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
