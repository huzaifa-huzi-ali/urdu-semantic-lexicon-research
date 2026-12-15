"""Phase 5.2: NLLB-only candidate partition and HMM synthetic-context audit."""
from __future__ import annotations
import csv,json,re
from collections import Counter
from pathlib import Path
from typing import Any
from src.phase52_open_hmm_adapter import UrduHmmAdapter
ROOT=Path(__file__).resolve().parents[1]
P3=ROOT/"data/experiments/phase3_model_benchmark.tsv"; P5=ROOT/"data/experiments/phase5_synthetic_context_pos_audit.tsv"; CONFIG=ROOT/"config/phase52_hmm_tagger_config.json"
EXP=ROOT/"data/experiments"; OUT=ROOT/"outputs"
URDU=re.compile(r"[\u0600-\u06ff]")
CLE={"NN":"NOUN","NNP":"PROPN","VBI":"VERB","VBF":"VERB","AUXA":"AUX","AUXP":"AUX","AUXT":"AUX","AUXM":"AUX","JJ":"ADJ","RB":"ADV","PRP":"PRON","PDM":"PRON","PRS":"PRON","PRD":"PRON","PRR":"PRON","PRF":"PRON","APNA":"PRON","PRE":"ADP","PSP":"ADP","CC":"CONJ","SC":"CONJ","SCK":"CONJ","SCP":"CONJ","NEG":"PART","PRT":"PART","VALA":"PART","Q":"NUM","CD":"NUM","OD":"NUM","FR":"NUM","QM":"NUM","FF":"OTHER","PU":"OTHER"}
STATUS=["SYNTHETIC_CONTEXT_POS_SUPPORTED","SYNTHETIC_CONTEXT_POS_MISMATCH","HMM_TARGET_NOT_TAGGED","HMM_TAGSET_REVIEW","HMM_RUNTIME_ERROR","TARGET_OCCURRENCE_INVALID","INVALID_NLLB_OUTPUT"]
BASE=["document_id","token_id","english_lemma","english_c7_pos","english_broad_pos","english_usas_tags","nllb_urdu_candidate","projected_cle_urdu_pos","source_group","exclusion_reason"]
AUDIT=BASE+["synthetic_urdu_sentence","target_occurrence_count","sentence_source","qwen_raw_response","qwen_generation_attempts","target_validation_reason","hmm_provider","hmm_tagset","raw_hmm_output","observed_tokens_and_tags","observed_hmm_pos","observed_broad_pos","broad_pos_comparison","phase52_status","notes"]
def read_tsv(path:Path):
    with path.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f,delimiter="\t"))
def valid_token(text:str)->bool:return bool(text and len(text.split())==1 and URDU.search(text) and all(URDU.search(c) or c in "،۔" for c in text))
def partition(rows):
    content=[]; function=[]; mwe=[]; invalid=[]
    for r in rows:
        if r["provider_id"]!="nllb_200_local":continue
        candidate=r["normalized_urdu_candidate"].strip(); base={k:r.get(k,"") for k in ["document_id","token_id","english_lemma","english_c7_pos","english_broad_pos","english_usas_tags","projected_cle_urdu_pos"]}; base["nllb_urdu_candidate"]=candidate
        if r["eligibility_status"]=="LEXICAL_CANDIDATE" and valid_token(candidate):base["source_group"]="CONTENT";content.append(base)
        elif r["eligibility_status"]=="GRAMMAR_DEPENDENT_REVIEW" and valid_token(candidate):base["source_group"]="FUNCTION";function.append(base)
        elif candidate and len(candidate.split())>1 and URDU.search(candidate):base.update(source_group="MWE",exclusion_reason="MULTIWORD_URDU_OUTPUT");mwe.append(base)
        else:base.update(source_group="INVALID",exclusion_reason="EMPTY_NON_URDU_OR_MALFORMED_NLLB_OUTPUT");invalid.append(base)
    return content,function,mwe,invalid
def write(rows,path,columns=BASE):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:w=csv.DictWriter(f,fieldnames=columns,delimiter="\t",lineterminator="\n",extrasaction="ignore");w.writeheader();w.writerows(rows)
def urdu_tokens(text):return re.findall(r"[\u0600-\u06ff]+",text or "")
def exact_target_count(sentence,target):return sum(token==target for token in urdu_tokens(sentence))
def synthetic_index():
    result={(r["document_id"],r["token_id"]):r for r in read_tsv(P5)}
    prior=EXP/"phase52_hmm_pos_audit.tsv"
    if prior.is_file():
        for row in read_tsv(prior):
            if row.get("sentence_source")=="PHASE52_QWEN_REGENERATED":result[(row["document_id"],row["token_id"])]=row
    return result
def load_qwen(config):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    q=config["qwen_sentence_generator"];path=ROOT/q["model_path"]
    if not q.get("enabled") or not q.get("local_files_only") or not path.is_dir():raise RuntimeError("Qwen local generator unavailable")
    tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True);model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True)
    def generate(target):
        prompt=f"Write one grammatical Urdu sentence. Include the exact target Urdu candidate unchanged exactly once. Do not attach punctuation to the target. Do not add alternate spellings or repeated forms. Return only the sentence. Target: {target}"
        inputs=tokenizer(prompt,return_tensors="pt");output=model.generate(**inputs,do_sample=False,max_new_tokens=int(q.get("max_new_tokens",64)));return tokenizer.decode(output[0][inputs['input_ids'].shape[-1]:],skip_special_tokens=True)
    return generate
def repair_sentences(candidates,synthetics,config):
    attempts_limit=int(config['qwen_sentence_generator'].get('max_attempts',3))
    invalid=[r for r in candidates if exact_target_count(synthetics.get((r['document_id'],r['token_id']),{}).get('synthetic_urdu_sentence',''),r['nllb_urdu_candidate'])!=1 and not (synthetics.get((r['document_id'],r['token_id']),{}).get('sentence_source')=="PHASE52_QWEN_REGENERATED" and int(synthetics.get((r['document_id'],r['token_id']),{}).get('qwen_generation_attempts','0') or 0)>=attempts_limit)]
    if not invalid:return {}
    try: generate=load_qwen(config)
    except Exception as exc:return {(r['document_id'],r['token_id']):{"target_validation_reason":"QWEN_UNAVAILABLE:"+type(exc).__name__} for r in invalid}
    repaired={};attempts=attempts_limit
    for r in invalid:
        raw="";count=0
        for number in range(1,attempts+1):
            raw=generate(r['nllb_urdu_candidate']);count=exact_target_count(raw,r['nllb_urdu_candidate'])
            if count==1:break
        repaired[(r['document_id'],r['token_id'])]={"synthetic_urdu_sentence":raw,"target_occurrence_count":str(count),"sentence_source":"PHASE52_QWEN_REGENERATED","qwen_raw_response":raw,"qwen_generation_attempts":str(number),"target_validation_reason":"EXACTLY_ONCE" if count==1 else f"TARGET_COUNT_{count}"}
    return repaired
def evaluate(candidate,synthetics,adapter,tagset):
    row={k:"" for k in AUDIT};row.update(candidate); s=synthetics.get((candidate["document_id"],candidate["token_id"]),{});row.update({k:s.get(k,"") for k in ["synthetic_urdu_sentence","sentence_source","qwen_raw_response","qwen_generation_attempts","target_validation_reason"]});row["target_occurrence_count"]=str(exact_target_count(row["synthetic_urdu_sentence"],candidate["nllb_urdu_candidate"]));row["hmm_provider"]="peermohtaram_urdu_pos_tagger";row["hmm_tagset"]=",".join(sorted(tagset))
    if row["target_occurrence_count"]!="1" or not row["synthetic_urdu_sentence"]:row["phase52_status"]="TARGET_OCCURRENCE_INVALID";return row
    try: tokens=adapter.tag(row["synthetic_urdu_sentence"])
    except Exception as e:row.update(phase52_status="HMM_RUNTIME_ERROR",notes=type(e).__name__);return row
    row["observed_tokens_and_tags"]=json.dumps(tokens,ensure_ascii=False);row["raw_hmm_output"]="\n".join(f"{x['surface']}\t{x['tag']}" for x in tokens)
    if not set(x["tag"] for x in tokens).issubset(CLE):row["phase52_status"]="HMM_TAGSET_REVIEW";return row
    hits=[x for x in tokens if x["surface"]==candidate["nllb_urdu_candidate"]]
    if len(hits)!=1:row["phase52_status"]="HMM_TARGET_NOT_TAGGED";return row
    row["observed_hmm_pos"]=hits[0]["tag"];row["observed_broad_pos"]=CLE[hits[0]["tag"]];row["broad_pos_comparison"]="COMPATIBLE" if row["observed_broad_pos"]==row["english_broad_pos"] else "MISMATCH";row["phase52_status"]="SYNTHETIC_CONTEXT_POS_SUPPORTED" if row["broad_pos_comparison"]=="COMPATIBLE" else "SYNTHETIC_CONTEXT_POS_MISMATCH";return row
def run():
    config=json.loads(CONFIG.read_text(encoding="utf-8"));content,function,mwe,invalid=partition(read_tsv(P3))
    adapter=None;tagset=set()
    smoke_output=[]
    if config.get("enabled"):
        try:
            adapter=UrduHmmAdapter(ROOT/config["training_data_path"]).load_once();tagset=adapter.tagset
            smoke_output=adapter.tag("یہ ماڈل مفید ہے۔")
        except Exception:adapter=None
    blocker=config.get("last_enable_probe","HMM adapter disabled or unavailable");synthetics=synthetic_index();synthetics.update(repair_sentences(content+function,synthetics,config))
    rows=[evaluate(r,synthetics,adapter,tagset) if adapter else {**{k:"" for k in AUDIT},**r,"phase52_status":"HMM_RUNTIME_ERROR","notes":blocker} for r in content+function]
    write(rows,EXP/"phase52_hmm_pos_audit.tsv",AUDIT);write([r for r in rows if r["phase52_status"]!="SYNTHETIC_CONTEXT_POS_SUPPORTED"],EXP/"phase52_hmm_pos_review_queue.tsv",AUDIT)
    supported=[r for r in rows if r["phase52_status"]=="SYNTHETIC_CONTEXT_POS_SUPPORTED"]
    for name,group in [("phase52_nllb_hmm_pos_supported_content_lexicon.txt",[r for r in supported if r["source_group"]=="CONTENT"]),("phase52_nllb_hmm_pos_supported_function_words.txt",[r for r in supported if r["source_group"]=="FUNCTION"]),("phase52_nllb_multiword_expression_lexicon.txt",mwe)]: (OUT/name).write_text("\n".join(f"{r['english_lemma']} | {r['nllb_urdu_candidate']} | {r.get('phase52_status','MWE')}" for r in group)+"\n",encoding="utf-8")
    original={(r['document_id'],r['token_id']):r for r in read_tsv(P5)}; cause=Counter()
    for candidate in content+function:
        prior=original.get((candidate['document_id'],candidate['token_id']),{}); sentence=prior.get('synthetic_urdu_sentence','');count=exact_target_count(sentence,candidate['nllb_urdu_candidate'])
        if count!=1: cause['missing synthetic Urdu sentence' if not sentence else 'target repeated' if count>1 else 'target absent']=cause['missing synthetic Urdu sentence' if not sentence else 'target repeated' if count>1 else 'target absent']+1
    regenerated=sum(r['sentence_source']=='PHASE52_QWEN_REGENERATED' for r in rows);counts=Counter(r["phase52_status"] for r in rows);remaining=counts['TARGET_OCCURRENCE_INVALID'];report=f"# Phase 5.2 NLLB + HMM POS report\n\n| Measure | Count |\n| --- | ---: |\n| Content-word candidates | {len(content)} |\n| One-token function-word candidates | {len(function)} |\n| MWEs | {len(mwe)} |\n| Invalid/excluded outputs | {len(invalid)} |\n| Original invalid: missing synthetic Urdu sentence | {cause['missing synthetic Urdu sentence']} |\n| Original invalid: target repeated | {cause['target repeated']} |\n| Regenerated Qwen sentences | {regenerated} |\n| Remaining target-occurrence-invalid rows | {remaining} |\n| POS-supported rows | {counts['SYNTHETIC_CONTEXT_POS_SUPPORTED']} |\n| Mismatches | {counts['SYNTHETIC_CONTEXT_POS_MISMATCH']} |\n| Rows needing review | {len(rows)-counts['SYNTHETIC_CONTEXT_POS_SUPPORTED']} |\n\n## HMM smoke test\n\nInput: `یہ ماڈل مفید ہے۔`\n\nRaw token/POS output:\n\n```json\n{json.dumps(smoke_output,ensure_ascii=False)}\n```\n\nObserved HMM training tag inventory: `{','.join(sorted(tagset))}`. `nltk 3.10.3` is the only installed runtime dependency required by the downloaded repository.\n\nUrdu POS is observed from a free HMM tagger in Qwen-generated synthetic Urdu context. English USAS labels are projected from English evidence and are not independently verified Urdu semantic annotations.\n";(OUT/"reports/phase52_nllb_hmm_pos_report.md").write_text(report,encoding="utf-8")
    return content,function,mwe,invalid,rows
if __name__=="__main__":
    _,_,_,_,rows=run();[print(f"{k}: {v}") for k,v in sorted(Counter(r['phase52_status'] for r in rows).items())]
