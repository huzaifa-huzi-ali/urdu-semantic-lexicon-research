from __future__ import annotations
import csv
from pathlib import Path
import hashlib
import json
from src import phase5_synthetic_context_pos as p
def cfg(g=False,t=False): return {"sentence_generator":{"enabled":g,"provider_id":"local_qwen25_instruction","model_path":".","local_files_only":True},"cle_pos_tagger":{"enabled":t,"provider_id":"cle_external_adapter","expected_tagset":"CLE_URDU_POS_0.3","command":"fixture"}}
def disabled_config(tmp_path:Path):
    path=tmp_path/"disabled.json"; path.write_text(json.dumps(cfg()),encoding="utf-8"); return path
def rec(c7="NN1",join=p.TRACE_EXACT): return {"document_id":"1","token_id":"2","source_selection_outcome":"AGREED_SINGLE_WORD_CANDIDATE","phase31_trace_join_status":join,"english_lemma":"book","english_c7_pos":c7,"english_broad_pos":p.english_broad_pos(c7),"english_usas_tags":"Q1.2","urdu_candidate":"کتاب","projected_cle_urdu_pos":"NN","projected_urdu_usas_tags":"Q1.2"}
def gen(_,target,__): return {"parsed":{"sentence":f"یہ {target} اچھی ہے۔","target_surface":target},"raw_response":"fixture"}
def cle(_,__): return {"parsed":{"tagset":"CLE_URDU_POS_0.3","tokens":[{"surface":"کتاب","tag":"NN","index":1}]},"raw_stdout":"fixture"}
def consensus_fixture(tmp_path:Path)->Path:
    with (p.ROOT/"data/experiments/phase31_candidate_selection.tsv").open(encoding="utf-8-sig",newline="") as f: selected=list(csv.DictReader(f,delimiter="\t"))
    with (p.ROOT/"data/experiments/phase41_semantic_tag_join_audit.tsv").open(encoding="utf-8-sig",newline="") as f: tags=list(csv.DictReader(f,delimiter="\t"))
    usas={(r["document_id"],r["token_id"]):r["source_english_usas_tags"] for r in tags}
    rows=[r for r in selected if r["selection_outcome"]=="AGREED_SINGLE_WORD_CANDIDATE"]
    path=tmp_path/"phase41_consensus_fixture.md"
    columns=["English Lemma","English C7 POS","English USAS Tags","Urdu Candidate","Projected CLE Urdu POS","Projected Urdu USAS Tags"]
    lines=["| "+" | ".join(columns)+" |","| --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        values=[row["english_lemma"],row["english_c7_pos"],usas[(row["document_id"],row["token_id"])],row["selected_urdu_candidate"],row["projected_cle_urdu_pos"],usas[(row["document_id"],row["token_id"])]]
        lines.append("| "+" | ".join(values)+" |")
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return path
def test_all_16_join_once_with_ids(tmp_path:Path):
    rows=p.resolve_lineage(p.read_consensus_records(consensus_fixture(tmp_path))); assert len(rows)==16 and all(r["phase31_trace_join_status"]==p.TRACE_EXACT and r["document_id"] and r["token_id"] for r in rows)
def test_prior_phase_artifacts_stay_byte_identical(tmp_path:Path):
    paths=[p.ROOT/"data/raw/english_semantic_lexicon.txt",p.ROOT/"docs/resources/claws7_tagset.html",p.ROOT/"docs/resources/urdu_pos_tagset_0.3.pdf",p.ROOT/"data/experiments/phase31_candidate_selection.tsv",p.ROOT/"data/experiments/phase41_semantic_tag_join_audit.tsv",p.ROOT/"outputs/phase_documentation/index.html"]
    before={x:hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}; p.run(input_path=consensus_fixture(tmp_path),config_path=disabled_config(tmp_path),audit_path=tmp_path/"a",review_path=tmp_path/"r",supported_path=tmp_path/"s",report_path=tmp_path/"x",snapshot_audit_dir=tmp_path/"run_audits",snapshot_report_dir=tmp_path/"run_reports"); assert before=={x:hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
def test_disabled_generator_audits_all_16(tmp_path:Path):
    rows=p.run(input_path=consensus_fixture(tmp_path),config_path=disabled_config(tmp_path),audit_path=tmp_path/"a",review_path=tmp_path/"r",supported_path=tmp_path/"s",report_path=tmp_path/"x",snapshot_audit_dir=tmp_path/"run_audits",snapshot_report_dir=tmp_path/"run_reports"); assert len(rows)==16 and all(r["synthetic_context_status"]==p.GENERATOR_UNAVAILABLE and r["document_id"] for r in rows)
def test_generator_loader_called_once_for_multiple_records(tmp_path:Path):
    config=cfg(True,False); config_path=tmp_path/"config.json"; config_path.write_text(json.dumps(config),encoding="utf-8")
    calls=[]
    def loader(_):
        calls.append("loaded")
        return gen
    rows=p.run(input_path=consensus_fixture(tmp_path),config_path=config_path,audit_path=tmp_path/"a",review_path=tmp_path/"r",supported_path=tmp_path/"s",report_path=tmp_path/"x",generator_loader=loader,snapshot_audit_dir=tmp_path/"run_audits",snapshot_report_dir=tmp_path/"run_reports")
    assert calls==["loaded"] and len(rows)==16 and all(r["synthetic_context_status"]==p.TAGGER_UNAVAILABLE for r in rows)
def test_disabled_run_cannot_erase_earlier_snapshot(tmp_path:Path):
    snapshots=tmp_path/"runs"; reports=tmp_path/"reports"
    config_path=disabled_config(tmp_path); input_path=consensus_fixture(tmp_path); first=p.run(input_path=input_path,config_path=config_path,audit_path=tmp_path/"latest_a",review_path=tmp_path/"latest_r",supported_path=tmp_path/"supported",report_path=tmp_path/"latest_report",snapshot_audit_dir=snapshots,snapshot_report_dir=reports,run_id="first")
    earlier=(snapshots/"first_audit.tsv").read_bytes()
    second=p.run(input_path=input_path,config_path=config_path,audit_path=tmp_path/"latest_a",review_path=tmp_path/"latest_r",supported_path=tmp_path/"supported",report_path=tmp_path/"latest_report",snapshot_audit_dir=snapshots,snapshot_report_dir=reports,run_id="second")
    assert len(first)==len(second)==16 and (snapshots/"first_audit.tsv").read_bytes()==earlier and (snapshots/"second_audit.tsv").exists()
def test_repeated_target_is_target_not_exactly_once():
    r=rec(); r["urdu_candidate"]="بار"
    def repeated(_,target,__): return {"parsed":{"sentence":f"{target} {target} ہے۔","target_surface":target},"raw_response":"repeat"}
    assert p.process_record(r,cfg(True,True),repeated,cle)["synthetic_context_status"]==p.TARGET_NOT_EXACTLY_ONCE
def test_failed_trace_cannot_support(): assert p.process_record(rec(join=p.TRACE_FAILED),cfg(True,True),gen,cle)["synthetic_context_status"]==p.TRACE_FAILED
def test_disabled_tagger(): assert p.process_record(rec(),cfg(True),gen,cle)["synthetic_context_status"]==p.TAGGER_UNAVAILABLE
def test_noun_support(): assert p.process_record(rec(),cfg(True,True),gen,cle)["synthetic_context_status"]==p.SUPPORTED
def test_verb_mismatch(): assert p.process_record(rec("VVD"),cfg(True,True),gen,cle)["synthetic_context_status"]==p.MISMATCH
def test_non_cle():
    assert p.process_record(rec(),cfg(True,True),gen,lambda *_:{"parsed":{"tagset":"OTHER","tokens":[]}})["synthetic_context_status"]==p.NON_CLE_REVIEW
def test_no_urdu_semantic_lexicon(): assert "data/raw/urdu_semantic_lexicon.txt" not in Path(p.__file__).read_text(encoding="utf-8")
