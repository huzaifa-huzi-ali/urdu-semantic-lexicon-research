from __future__ import annotations
import hashlib
from pathlib import Path
from src import phase52_nllb_hmm_pos as p
def candidate(pos="NOUN"):
    return {"document_id":"1","token_id":"2","english_lemma":"model","english_c7_pos":"NN1" if pos=="NOUN" else "VVD","english_broad_pos":pos,"english_usas_tags":"X4.2","nllb_urdu_candidate":"ماڈل","projected_cle_urdu_pos":"NN","source_group":"CONTENT","exclusion_reason":""}
class Mock:
    tagset={"NN"}
    def tag(self,_):return [{"surface":"ماڈل","tag":"NN","index":0}]
def test_partition_keeps_22_content_and_separates_mwes():
    content,function,mwe,invalid=p.partition(p.read_tsv(p.P3));assert len(content)==22 and all(len(x["nllb_urdu_candidate"].split())==1 for x in content) and all(len(x["nllb_urdu_candidate"].split())>1 for x in mwe)
def test_target_occurrence_and_extraction_and_raw_output():
    s={("1","2"):{"synthetic_urdu_sentence":"یہ ماڈل مفید ہے۔","target_occurrence_count":"1"}};row=p.evaluate(candidate(),s,Mock(),{"NN"});assert row["phase52_status"]=="SYNTHETIC_CONTEXT_POS_SUPPORTED" and "ماڈل\tNN" in row["raw_hmm_output"]
def test_broad_pos_mismatch_and_invalid_target():
    s={("1","2"):{"synthetic_urdu_sentence":"یہ ماڈل ہے۔","target_occurrence_count":"1"}};assert p.evaluate(candidate("VERB"),s,Mock(),{"NN"})["phase52_status"]=="SYNTHETIC_CONTEXT_POS_MISMATCH";s[("1","2")]["synthetic_urdu_sentence"]="ماڈل ماڈل ہے۔";assert p.evaluate(candidate(),s,Mock(),{"NN"})["phase52_status"]=="TARGET_OCCURRENCE_INVALID"
def test_prior_artifacts_unchanged(tmp_path:Path):
    files=[]
    for directory in (p.ROOT/"src",p.ROOT/"config",p.ROOT/"docs",p.ROOT/"data",p.ROOT/"outputs",p.ROOT/"tests"):
        files.extend(x for x in directory.rglob("*") if x.is_file() and "phase52" not in x.name.lower() and "__pycache__" not in x.parts)
    before={x:hashlib.sha256(x.read_bytes()).hexdigest() for x in files};p.partition(p.read_tsv(p.P3));assert before=={x:hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
