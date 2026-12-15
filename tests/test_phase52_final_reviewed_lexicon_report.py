from __future__ import annotations
import csv,hashlib
from pathlib import Path
from src import phase52_final_reviewed_lexicon_report as p
def test_final_report_counts_and_preserves_evidence(tmp_path:Path):
    roots=[p.ROOT/"src",p.ROOT/"config",p.ROOT/"docs",p.ROOT/"data",p.ROOT/"outputs",p.ROOT/"tests"]
    files=[x for root in roots for x in root.rglob("*") if x.is_file() and "phase52_final_reviewed" not in x.name and "__pycache__" not in x.parts]
    before={x:hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
    selected,rows,mwes=p.run(report_path=tmp_path/"report.md",tsv_path=tmp_path/"lexicon.tsv",text_path=tmp_path/"lexicon.txt")
    counts={s:sum(r["phase52_status"]==s for r in rows) for s in (p.SUPPORTED,p.MISMATCH,p.REVIEW,p.INVALID)}
    assert len(selected)==16 and counts=={p.SUPPORTED:16,p.MISMATCH:7,p.REVIEW:1,p.INVALID:9}
    assert len(mwes)==len(p.read(p.MWE))==7
    assert sum(1 for _ in csv.DictReader((tmp_path/"lexicon.tsv").open(encoding="utf-8"),delimiter="\t"))==16
    text=(tmp_path/"report.md").read_text(encoding="utf-8")
    assert "Appendix A" in text and "Appendix B" in text and "Appendix C" in text and "Appendix D" in text
    assert before=={x:hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
def test_duplicate_source_records_preserved(tmp_path:Path):
    selected,_,_=p.run(report_path=tmp_path/"final.md",tsv_path=tmp_path/"final.tsv",text_path=tmp_path/"final.txt")
    pairs=[(r["english_lemma"],r["urdu_candidate"]) for r in selected]
    assert len(pairs)>len(set(pairs))
def test_human_readable_supported_lexicon_is_in_phase_documentation_site():
    text=(p.ROOT/"outputs/phase_documentation/phase_05_2.html").read_text(encoding="utf-8")
    assert "Supported single-token candidate lexicon" in text
    assert "Urdu POS is observed using a free HMM tagger" in text
    assert text.count("<details>")==16
    assert "0000007:210" in text and "0000007:280" in text
