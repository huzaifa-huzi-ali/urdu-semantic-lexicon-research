"""Read-only Phase 5.1 evaluation using the public UNLT TnT integration."""
from __future__ import annotations
import csv, json, shutil, subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT=Path(__file__).resolve().parents[1]
CONFIG_PATH=ROOT/"config/phase51_unlt_tnt_config.json"
INPUT_PATH=ROOT/"data/experiments/phase5_synthetic_context_pos_audit.tsv"
AUDIT_PATH=ROOT/"data/experiments/phase51_unlt_tnt_audit.tsv"
REVIEW_PATH=ROOT/"data/experiments/phase51_unlt_tnt_review_queue.tsv"
REPORT_PATH=ROOT/"outputs/reports/phase51_unlt_tnt_report.md"
SUPPORTED_PATH=ROOT/"outputs/phase51_unlt_tnt_supported_candidates.txt"
UNAVAILABLE="UNLT_TNT_UNAVAILABLE"; INIT_ERROR="UNLT_INITIALIZATION_ERROR"; RUNTIME_ERROR="UNLT_RUNTIME_ERROR"; TARGET_MISSING="UNLT_TARGET_NOT_TAGGED"; TAGSET_REVIEW="UNLT_TAGSET_NOT_CLE_REVIEW"; SUPPORTED="UNLT_CLE_COMPATIBLE_POS_SUPPORTED"; MISMATCH="UNLT_CLE_COMPATIBLE_POS_MISMATCH"
CLE={"NN":"NOUN","NNP":"PROPN","VBI":"VERB","VBF":"VERB","AUXA":"AUX","AUXP":"AUX","AUXT":"AUX","AUXM":"AUX","JJ":"ADJ","RB":"ADV","PRP":"PRON","PDM":"PRON","PRS":"PRON","PRD":"PRON","PRR":"PRON","PRF":"PRON","APNA":"PRON","PRE":"ADP","PSP":"ADP","CC":"CONJ","SC":"CONJ","SCK":"CONJ","SCP":"CONJ","NEG":"PART","PRT":"PART","VALA":"PART","Q":"NUM","CD":"NUM","OD":"NUM","FR":"NUM","QM":"NUM","FF":"OTHER"}
COLUMNS=["document_id","token_id","english_lemma","english_c7_pos","english_broad_pos","urdu_candidate","synthetic_urdu_sentence","target_occurrence_count","phase31_trace_join_status","phase5_status","unlt_command","java_version","tnt_path","tnt_version","unlt_raw_output","unlt_raw_stderr","unlt_tagset","observed_tokens_and_tags","target_token_evidence","observed_unlt_pos","observed_broad_pos","broad_pos_comparison","phase51_status","notes"]

def eligible_rows(path:Path=INPUT_PATH)->list[dict[str,str]]:
    with path.open(encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f,delimiter="\t"))
    return [r for r in rows if r.get("synthetic_context_status")=="CLE_TAGGER_UNAVAILABLE" and r.get("synthetic_urdu_sentence") and r.get("target_occurrence_count")=="1" and r.get("phase31_trace_join_status")=="EXACT_PHASE31_CONSENSUS_MATCH"]

def available(config:dict[str,Any])->bool:
    binary=str(config.get("tnt_executable","")).strip()
    return bool(config.get("enabled") and binary and (Path(binary).is_file() or shutil.which(binary)))

def run_unlt(config:dict[str,Any], sentence:str)->dict[str,Any]:
    """Adapter deliberately requires a configured official TnT executable."""
    binary=str(config["tnt_executable"]); workdir=ROOT/config["tnt_working_directory"]
    result=subprocess.run([binary,"1train"],input=sentence+"\n",text=True,capture_output=True,cwd=workdir,timeout=int(config["timeout_seconds"]),encoding="utf-8")
    if result.returncode: raise RuntimeError(result.stderr or f"exit {result.returncode}")
    tokens=[]
    for index,line in enumerate(result.stdout.splitlines()):
        fields=line.split()
        if len(fields)>=2: tokens.append({"surface":fields[0],"tag":fields[-1],"index":index})
    return {"tokens":tokens,"raw_output":result.stdout,"raw_stderr":result.stderr,"tagset":"UNLT_TNT_OBSERVED"}

def evaluate(record:dict[str,str], config:dict[str,Any], adapter:Callable=run_unlt)->dict[str,str]:
    row={key:"" for key in COLUMNS}
    for key in ("document_id","token_id","english_lemma","english_c7_pos","english_broad_pos","urdu_candidate","synthetic_urdu_sentence","target_occurrence_count","phase31_trace_join_status"): row[key]=record.get(key,"")
    row["phase5_status"]=record.get("synthetic_context_status",""); row["tnt_path"]=str(config.get("tnt_executable", ""))
    if not available(config): row["phase51_status"]=UNAVAILABLE; return row
    try: result=adapter(config,row["synthetic_urdu_sentence"])
    except FileNotFoundError: row["phase51_status"]=UNAVAILABLE; return row
    except Exception as exc: row.update(phase51_status=RUNTIME_ERROR,notes=str(exc)); return row
    row.update(unlt_raw_output=str(result.get("raw_output","")),unlt_raw_stderr=str(result.get("raw_stderr","")),observed_tokens_and_tags=json.dumps(result.get("tokens",[]),ensure_ascii=False))
    tags={str(token.get("tag")) for token in result.get("tokens",[]) if isinstance(token,dict)}
    row["unlt_tagset"]="CLE_URDU_POS_0.3" if tags and tags.issubset(CLE) else "UNLT_OBSERVED:"+",".join(sorted(tags))
    if not tags.issubset(CLE): row["phase51_status"]=TAGSET_REVIEW; return row
    hits=[t for t in result.get("tokens",[]) if str(t.get("surface",""))==row["urdu_candidate"]]
    row["target_token_evidence"]=json.dumps(hits,ensure_ascii=False)
    if len(hits)!=1: row["phase51_status"]=TARGET_MISSING; return row
    row["observed_unlt_pos"]=str(hits[0]["tag"]); row["observed_broad_pos"]=CLE[row["observed_unlt_pos"]]; row["broad_pos_comparison"]="COMPATIBLE" if row["observed_broad_pos"]==row["english_broad_pos"] else "MISMATCH"; row["phase51_status"]=SUPPORTED if row["broad_pos_comparison"]=="COMPATIBLE" else MISMATCH
    return row

def write(rows:list[dict[str,str]], path:Path)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f: w=csv.DictWriter(f,fieldnames=COLUMNS,delimiter="\t",lineterminator="\n"); w.writeheader(); w.writerows(rows)
def report(rows:list[dict[str,str]],config:dict[str,Any],path:Path)->None:
    counts=Counter(r["phase51_status"] for r in rows); text=f"""# Phase 5.1 UNLT + TnT evaluation report

| Measure | Value |
| --- | ---: |
| Eligible Phase 5 rows | {len(rows)} |
| Official UNLT source downloaded | {(ROOT/'tools/UNLT/.git').is_dir()} |
| TnT available | {available(config)} |
| Java available | {shutil.which(str(config.get('java_command','java'))) is not None} |
| Actual UNLT tagset observed | {next((r['unlt_tagset'] for r in rows if r['unlt_tagset']), 'Not observed: TnT unavailable')} |
| Smoke test output | Not run: dependencies unavailable |

| Status | Count |
| --- | ---: |
{"".join(f'| {k} | {v} |\n' for k,v in sorted(counts.items()))}

UNLT's observed tagset is not assumed to be CLE 0.3. No authentic corpus evidence or semantic conclusion is made by this evaluation.
"""; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(text,encoding="utf-8",newline="\n")
def supported(rows:list[dict[str,str]],path:Path)->None:
    lines=["# Phase 5.1 UNLT CLE-compatible POS-supported candidates", "# No authentic corpus annotation or semantic conclusion.",""]+[f"{r['english_lemma']} | {r['urdu_candidate']} | {r['observed_unlt_pos']} | {r['phase51_status']}" for r in rows if r["phase51_status"]==SUPPORTED]; path.parent.mkdir(parents=True,exist_ok=True); path.write_text("\n".join(lines)+"\n",encoding="utf-8")
def run(config_path:Path=CONFIG_PATH,input_path:Path=INPUT_PATH,audit_path:Path=AUDIT_PATH,review_path:Path=REVIEW_PATH,report_path:Path=REPORT_PATH,supported_path:Path=SUPPORTED_PATH)->list[dict[str,str]]:
    config=json.loads(config_path.read_text(encoding="utf-8")); rows=[evaluate(r,config) for r in eligible_rows(input_path)]; write(rows,audit_path); write([r for r in rows if r["phase51_status"]!=SUPPORTED],review_path); report(rows,config,report_path); supported(rows,supported_path); return rows
if __name__=="__main__":
    for status,count in sorted(Counter(r["phase51_status"] for r in run()).items()): print(f"{status}: {count}")
