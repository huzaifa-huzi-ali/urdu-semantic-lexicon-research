"""Phase 5 synthetic-context POS prototype with exact Phase 3.1 lineage."""
from __future__ import annotations
import csv, json, subprocess, unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT=Path(__file__).resolve().parents[1]
CONFIG_PATH=ROOT/"config/phase5_synthetic_context_pos_config.json"
INPUT_PATH=ROOT/"outputs/phase41_consensus_projected_semantic_lexicon.txt"
TRACE_PATH=ROOT/"data/experiments/phase31_candidate_selection.tsv"
AUDIT_PATH=ROOT/"data/experiments/phase5_synthetic_context_pos_audit.tsv"
REVIEW_PATH=ROOT/"data/experiments/phase5_synthetic_context_pos_review_queue.tsv"
SUPPORTED_PATH=ROOT/"outputs/phase5_synthetic_context_pos_supported_lexicon.txt"
REPORT_PATH=ROOT/"outputs/reports/phase5_synthetic_context_pos_report.md"
RUNS_AUDIT_DIR=ROOT/"data/experiments/phase5_runs"
RUNS_REPORT_DIR=ROOT/"outputs/reports/phase5_runs"
SUPPORTED="SYNTHETIC_CONTEXT_POS_SUPPORTED"; MISMATCH="SYNTHETIC_CONTEXT_POS_MISMATCH"; TRACE_FAILED="TRACEABILITY_JOIN_FAILED"; TRACE_EXACT="EXACT_PHASE31_CONSENSUS_MATCH"
GENERATOR_UNAVAILABLE="SENTENCE_GENERATOR_UNAVAILABLE"; GENERATION_ERROR="SENTENCE_GENERATION_ERROR"; INVALID_GENERATOR_OUTPUT="INVALID_GENERATOR_OUTPUT"; TARGET_NOT_EXACTLY_ONCE="TARGET_NOT_EXACTLY_ONCE"; TAGGER_UNAVAILABLE="CLE_TAGGER_UNAVAILABLE"; TAGGER_RUNTIME_ERROR="TAGGER_RUNTIME_ERROR"; NON_CLE_REVIEW="NON_CLE_TAGGER_OUTPUT_REVIEW"; TARGET_SPAN_NOT_TAGGED="TARGET_SPAN_NOT_TAGGED"; MULTIWORD_REVIEW="MULTIWORD_TARGET_REVIEW"
AUDIT_COLUMNS=["run_id","run_timestamp_utc","generator_enabled","generator_available","cle_tagger_enabled","cle_tagger_available","document_id","token_id","source_selection_outcome","phase31_trace_join_status","english_lemma","english_c7_pos","english_broad_pos","english_usas_tags","urdu_candidate","projected_cle_urdu_pos","sentence_generator_provider","sentence_generator_model","sentence_generator_version","generator_raw_response","generator_parsed_json","synthetic_urdu_sentence","target_surface","target_occurrence_count","pos_tagger_provider","pos_tagger_version","pos_tagger_tagset","tagger_raw_stdout","tagger_raw_stderr","tagged_sentence_or_tokens","observed_urdu_cle_pos","observed_urdu_broad_pos","broad_pos_comparison","synthetic_context_status","projected_urdu_usas_tags","notes"]
CLE_BROAD={"NN":"NOUN","NNP":"PROPN","VBI":"VERB","VBF":"VERB","AUXA":"AUX","AUXP":"AUX","AUXT":"AUX","AUXM":"AUX","JJ":"ADJ","RB":"ADV","PRP":"PRON","PDM":"PRON","PRS":"PRON","PRD":"PRON","PRR":"PRON","PRF":"PRON","APNA":"PRON","PRE":"ADP","PSP":"ADP","CC":"CONJ","SC":"CONJ","SCK":"CONJ","SCP":"CONJ","NEG":"PART","PRT":"PART","VALA":"PART","Q":"NUM","CD":"NUM","OD":"NUM","FR":"NUM","QM":"NUM","FF":"OTHER"}
PUNCTUATION="،۔؛:,.!?！？()[]{}\"'“”‘’"

def conservative_normalize(v:str)->str: return unicodedata.normalize("NFC",v).strip()
def english_broad_pos(c:str)->str:
    for p,v in (("NN","NOUN"),("NP","PROPN"),("VV","VERB"),("JJ","ADJ"),("RR","ADV"),("PP","PRON"),("APP","PRON"),("AT","DET"),("DD","DET"),("II","ADP"),("IO","ADP"),("CC","CONJ")):
        if c.startswith(p): return v
    return {"VM":"AUX","XX":"PART"}.get(c,"OTHER")

def read_consensus_records(path:Path=INPUT_PATH)->list[dict[str,str]]:
    table=[x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip().startswith("|")]
    headers=[x.strip() for x in table[0].strip("|").split("|")]; result=[]
    for line in table[2:]:
        r=dict(zip(headers,[x.strip() for x in line.strip("|").split("|")]))
        result.append({"document_id":"","token_id":"","source_selection_outcome":"","phase31_trace_join_status":"","english_lemma":r["English Lemma"],"english_c7_pos":r["English C7 POS"],"english_broad_pos":english_broad_pos(r["English C7 POS"]),"english_usas_tags":r["English USAS Tags"],"urdu_candidate":r["Urdu Candidate"],"projected_cle_urdu_pos":r["Projected CLE Urdu POS"],"projected_urdu_usas_tags":r["Projected Urdu USAS Tags"]})
    return result

def resolve_lineage(records:list[dict[str,str]], trace_path:Path=TRACE_PATH)->list[dict[str,str]]:
    with trace_path.open(encoding="utf-8",newline="") as f: rows=[r for r in csv.DictReader(f,delimiter="\t") if r["selection_outcome"]=="AGREED_SINGLE_WORD_CANDIDATE"]
    output=[]
    for record in records:
        target=(record["english_lemma"],record["english_c7_pos"],record["urdu_candidate"],record["projected_cle_urdu_pos"])
        matches=[r for r in rows if (r["english_lemma"],r["english_c7_pos"],r["selected_urdu_candidate"],r["projected_cle_urdu_pos"])==target]; r=dict(record)
        if len(matches)==1: r.update(document_id=matches[0]["document_id"],token_id=matches[0]["token_id"],source_selection_outcome=matches[0]["selection_outcome"],phase31_trace_join_status=TRACE_EXACT)
        else: r.update(phase31_trace_join_status=TRACE_FAILED,trace_match_count=str(len(matches)))
        output.append(r)
    return output

def generator_instruction(t:str,p:str)->str:
    return f'''You create one artificial Urdu example sentence for POS-testing.
Target Urdu string: "{t}"
Expected broad POS: "{p}"

Return JSON only:
{{"sentence":"...", "target_surface":"{t}"}}

Rules:
- Write one short, natural Urdu-script sentence.
- The target string must appear once exactly as written: {t}.
  Copy it unchanged into the sentence.
- The exact target string must occur exactly once.
- Do not alter the target spelling.
- Use it as the expected broad POS where possible.
- Do not provide explanation, Markdown, translation, or extra keys.'''

def load_local_qwen25_generator(c:dict[str,Any])->Callable:
    """Load local Qwen once; the returned callable is reused for every row."""
    path=Path(str(c.get("model_path","")))
    if not c.get("local_files_only") or not path.is_dir(): raise FileNotFoundError("local Qwen model path is unavailable")
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True); model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True)
    def generate(config:dict[str,Any],t:str,p:str)->dict[str,Any]:
        inputs=tokenizer(generator_instruction(t,p),return_tensors="pt"); output=model.generate(**inputs,do_sample=False,max_new_tokens=int(config.get("max_new_tokens",96)))
        raw=tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:],skip_special_tokens=True)
        try: parsed=json.loads(raw)
        except json.JSONDecodeError: parsed=None
        return {"parsed":parsed,"raw_response":raw,"model_version":str(getattr(model.config,"_name_or_path",""))}
    return generate

def local_qwen25_instruction(c:dict[str,Any],t:str,p:str)->dict[str,Any]:
    return load_local_qwen25_generator(c)(c,t,p)

def local_cle_command(c:dict[str,Any],sentence:str)->dict[str,Any]:
    command=str(c.get("command",""))
    if not command: raise FileNotFoundError("CLE command unavailable")
    result=subprocess.run(command,input=json.dumps({"sentence":sentence},ensure_ascii=False),text=True,shell=True,capture_output=True,timeout=int(c.get("timeout_seconds",30)),encoding="utf-8")
    if result.returncode: raise RuntimeError(json.dumps({"returncode":result.returncode,"stderr":result.stderr},ensure_ascii=False))
    return {"parsed":json.loads(result.stdout),"raw_stdout":result.stdout,"raw_stderr":result.stderr}

def target_occurrences(s:str,t:str)->int: return sum(conservative_normalize(x.strip(PUNCTUATION))==conservative_normalize(t) for x in s.split())
def base_audit(r:dict[str,str],g:dict[str,Any],t:dict[str,Any])->dict[str,str]:
    row={x:"" for x in AUDIT_COLUMNS}; row.update(r); row.update(sentence_generator_provider=str(g.get("provider_id","")),sentence_generator_model=str(g.get("model_path","")),pos_tagger_provider=str(t.get("provider_id","")),pos_tagger_version=str(t.get("model_or_tool_version","")),pos_tagger_tagset=str(t.get("expected_tagset",""))); return row

def process_record(r:dict[str,str],c:dict[str,Any],generator_call:Callable=local_qwen25_instruction,tagger_call:Callable=local_cle_command)->dict[str,str]:
    g,t=c["sentence_generator"],c["cle_pos_tagger"]; row=base_audit(r,g,t)
    if r.get("phase31_trace_join_status")!=TRACE_EXACT: row.update(synthetic_context_status=TRACE_FAILED,notes="Phase 3.1 exact-match count: "+r.get("trace_match_count","0")); return row
    target=conservative_normalize(r["urdu_candidate"])
    if len(target.split())!=1: row["synthetic_context_status"]=MULTIWORD_REVIEW; return row
    if not g.get("enabled") or g.get("provider_id")!="local_qwen25_instruction" or not g.get("local_files_only") or not Path(str(g.get("model_path","")).strip()).is_dir(): row["synthetic_context_status"]=GENERATOR_UNAVAILABLE; return row
    try: generated=generator_call(g,target,r["english_broad_pos"])
    except Exception as e: row.update(synthetic_context_status=GENERATION_ERROR,notes=type(e).__name__); return row
    parsed=generated.get("parsed",generated) if isinstance(generated,dict) else None; row["generator_raw_response"]=str(generated.get("raw_response","")); row["generator_parsed_json"]=json.dumps(parsed,ensure_ascii=False,sort_keys=True) if isinstance(parsed,dict) else ""; row["sentence_generator_version"]=str(generated.get("model_version",""))
    if not isinstance(parsed,dict) or set(parsed)!={"sentence","target_surface"} or not all(isinstance(parsed[x],str) for x in parsed): row["synthetic_context_status"]=INVALID_GENERATOR_OUTPUT; return row
    sentence,surface=parsed["sentence"],parsed["target_surface"]; row.update(synthetic_urdu_sentence=sentence,target_surface=surface)
    if not conservative_normalize(sentence) or conservative_normalize(surface)!=target: row["synthetic_context_status"]=INVALID_GENERATOR_OUTPUT; return row
    row["target_occurrence_count"]=str(target_occurrences(sentence,target))
    if row["target_occurrence_count"]!="1": row["synthetic_context_status"]=TARGET_NOT_EXACTLY_ONCE; return row
    if not t.get("enabled") or t.get("provider_id")!="cle_external_adapter" or not t.get("command"): row["synthetic_context_status"]=TAGGER_UNAVAILABLE; return row
    try: result=tagger_call(t,sentence)
    except FileNotFoundError: row["synthetic_context_status"]=TAGGER_UNAVAILABLE; return row
    except Exception as e: row.update(synthetic_context_status=TAGGER_RUNTIME_ERROR,notes=str(e)); return row
    tagged=result.get("parsed",result) if isinstance(result,dict) else None; row["tagger_raw_stdout"]=str(result.get("raw_stdout","")); row["tagger_raw_stderr"]=str(result.get("raw_stderr","")); row["tagged_sentence_or_tokens"]=json.dumps(tagged,ensure_ascii=False,sort_keys=True) if isinstance(tagged,dict) else ""
    if not isinstance(tagged,dict) or tagged.get("tagset")!="CLE_URDU_POS_0.3" or not isinstance(tagged.get("tokens"),list): row["synthetic_context_status"]=NON_CLE_REVIEW; return row
    hits=[x for x in tagged["tokens"] if isinstance(x,dict) and conservative_normalize(str(x.get("surface","")))==target]
    if len(hits)!=1 or not hits[0].get("tag"): row["synthetic_context_status"]=TARGET_SPAN_NOT_TAGGED; return row
    row["observed_urdu_cle_pos"]=str(hits[0]["tag"]); row["observed_urdu_broad_pos"]=CLE_BROAD.get(row["observed_urdu_cle_pos"],"OTHER"); row["broad_pos_comparison"]="COMPATIBLE" if row["observed_urdu_broad_pos"]==row["english_broad_pos"] else "MISMATCH"; row["synthetic_context_status"]=SUPPORTED if row["broad_pos_comparison"]=="COMPATIBLE" else MISMATCH; return row

def write_tsv(rows:list[dict[str,str]],path:Path)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f: w=csv.DictWriter(f,fieldnames=AUDIT_COLUMNS,delimiter="\t",lineterminator="\n",extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def write_supported(rows:list[dict[str,str]],path:Path)->None:
    h=["English lemma","English C7 POS","English USAS tags","Urdu candidate","Observed CLE Urdu POS","Observed Urdu broad POS","Projected Urdu USAS tags","Evidence status"]; lines=["# Phase 5 synthetic-context POS-supported projection","# Synthetic model context only; not authentic corpus annotation. Semantic tags remain English-origin projected labels.","","| "+" | ".join(h)+" |","| "+" | ".join("---" for _ in h)+" |"]
    for r in rows:
        if r["synthetic_context_status"]==SUPPORTED: lines.append("| "+" | ".join([r["english_lemma"],r["english_c7_pos"],r["english_usas_tags"],r["urdu_candidate"],r["observed_urdu_cle_pos"],r["observed_urdu_broad_pos"],r["projected_urdu_usas_tags"],SUPPORTED])+" |")
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
def write_report(rows:list[dict[str,str]],c:dict[str,Any],path:Path)->None:
    counts=Counter(r["synthetic_context_status"] for r in rows); joins=sum(r.get("phase31_trace_join_status")==TRACE_EXACT for r in rows); g=c["sentence_generator"]; t=c["cle_pos_tagger"]; ga=bool(g.get("enabled") and g.get("local_files_only") and Path(str(g.get("model_path","")).strip()).is_dir()); ta=bool(t.get("enabled") and t.get("command")); status="\n".join(f"| {k} | {v} |" for k,v in sorted(counts.items()))
    text=f"""# Phase 5 synthetic-context Urdu POS report

| Measure | Value |
| --- | ---: |
| Input consensus records | {len(rows)} |
| Exact Phase 3.1 trace joins | {joins} |
| Phase 3.1 trace join failures | {len(rows)-joins} |
| Local Qwen generator available | {ga} |
| Local CLE command tagger available | {ta} |
| Generated sentences accepted for tagging | {sum(r['target_occurrence_count']=='1' for r in rows)} |
| Target-not-exactly-once rows | {counts[TARGET_NOT_EXACTLY_ONCE]} |
| CLE-tagger-unavailable rows | {counts[TAGGER_UNAVAILABLE]} |
| Rows with actual CLE observed tag | {sum(bool(r['observed_urdu_cle_pos']) for r in rows)} |
| Broad-category compatible | {sum(r['broad_pos_comparison']=='COMPATIBLE' for r in rows)} |
| Synthetic-context POS-supported | {counts[SUPPORTED]} |

| Status | Count |
| --- | ---: |
{status}

All context in this phase is model-generated synthetic Urdu, not authentic corpus annotation. English USAS tags remain English-origin projected labels; this phase does not independently establish Urdu semantic labels. No authentic Urdu corpus sentence or annotation was used.
"""; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(text,encoding="utf-8",newline="\n")
def run(config_path:Path=CONFIG_PATH,input_path:Path=INPUT_PATH,trace_path:Path=TRACE_PATH,audit_path:Path=AUDIT_PATH,review_path:Path=REVIEW_PATH,supported_path:Path=SUPPORTED_PATH,report_path:Path=REPORT_PATH,generator_loader:Callable=load_local_qwen25_generator,run_id:str|None=None,snapshot_audit_dir:Path=RUNS_AUDIT_DIR,snapshot_report_dir:Path=RUNS_REPORT_DIR)->list[dict[str,str]]:
    c=json.loads(config_path.read_text(encoding="utf-8")); g=c["sentence_generator"]; generator_call=local_qwen25_instruction
    if g.get("enabled") and g.get("provider_id")=="local_qwen25_instruction" and g.get("local_files_only") and Path(str(g.get("model_path","")).strip()).is_dir():
        try: generator_call=generator_loader(g)
        except Exception: generator_call=local_qwen25_instruction
    timestamp=datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00","Z")
    run_id=run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    generator_available=bool(g.get("enabled") and g.get("local_files_only") and Path(str(g.get("model_path","")).strip()).is_dir())
    tagger_available=bool(t:=c["cle_pos_tagger"].get("enabled") and c["cle_pos_tagger"].get("command"))
    rows=[process_record(r,c,generator_call=generator_call) for r in resolve_lineage(read_consensus_records(input_path),trace_path)]
    for row in rows: row.update(run_id=run_id,run_timestamp_utc=timestamp,generator_enabled=str(bool(g.get("enabled"))).lower(),generator_available=str(generator_available).lower(),cle_tagger_enabled=str(bool(c["cle_pos_tagger"].get("enabled"))).lower(),cle_tagger_available=str(tagger_available).lower())
    snapshot_audit=snapshot_audit_dir/f"{run_id}_audit.tsv"; snapshot_review=snapshot_audit_dir/f"{run_id}_review_queue.tsv"; snapshot_report=snapshot_report_dir/f"{run_id}_report.md"
    if any(path.exists() for path in (snapshot_audit,snapshot_review,snapshot_report)): raise FileExistsError(f"Phase 5 snapshot already exists for {run_id}")
    write_tsv(rows,audit_path); write_tsv([r for r in rows if r["synthetic_context_status"]!=SUPPORTED],review_path); write_supported(rows,supported_path); write_report(rows,c,report_path)
    write_tsv(rows,snapshot_audit); write_tsv([r for r in rows if r["synthetic_context_status"]!=SUPPORTED],snapshot_review); write_report(rows,c,snapshot_report); return rows
def main()->int:
    rows=run(); print(f"Exact Phase 3.1 trace joins: {sum(r['phase31_trace_join_status']==TRACE_EXACT for r in rows)}"); [print(f"{s}: {n}") for s,n in sorted(Counter(r["synthetic_context_status"] for r in rows).items())]; return 0
if __name__=="__main__": raise SystemExit(main())
