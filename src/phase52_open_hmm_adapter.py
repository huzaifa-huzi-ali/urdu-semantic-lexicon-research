"""External compatibility adapter for peermohtaram/Urdu-POS-Tagger.

It reads, but never alters, the downloaded training data.  The original project
uses a trigram HMM/Viterbi decoder with Kneser-Ney smoothing; this adapter keeps
the repository isolated and exposes structured records to Phase 5.2.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path

class UrduHmmAdapter:
    def __init__(self, training_path: Path):
        self.training_path=training_path; self.module=None; self.model=None; self.tagset=set()
    def load_once(self) -> "UrduHmmAdapter":
        if not self.training_path.is_file(): raise FileNotFoundError(self.training_path)
        source=self.training_path.parent/"kn_pos.py"
        spec=importlib.util.spec_from_file_location("phase52_downloaded_kn_pos",source)
        if spec is None or spec.loader is None: raise RuntimeError("Downloaded HMM source cannot be loaded")
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        # Reuse the downloaded project's HMM preparation, Kneser-Ney and Viterbi.
        with self.training_path.open(encoding="utf-8-sig") as handle: converted=module.data_convert(handle)
        words,tags=module.wordstags_split(converted); bigrams,trigrams=module.calc_trigrams(tags)
        q_values=module.kneser_ney(trigrams); known=module.calc_known(words); rare=module.replace_rare(words,known)
        emissions,tagset=module.calc_emission(rare,tags)
        self.module=module; self.model=(tagset,known,q_values,emissions); self.tagset=set(tagset)-{module.START_SYMBOL,module.STOP_SYMBOL}
        if not self.tagset: raise RuntimeError("Training data has no observable tags")
        return self
    def tag(self, sentence: str) -> list[dict[str,str|int]]:
        tokens=sentence.split()
        if not tokens: raise RuntimeError("No whitespace-delimited input tokens")
        if self.module is None or self.model is None: raise RuntimeError("HMM has not been loaded")
        tagset,known,q_values,emissions=self.model
        raw=self.module.viterbi([tokens],tagset,known,q_values,emissions)
        output=[]
        for index,line in enumerate(raw):
            fields=line.split("\t")
            if len(fields)!=2: raise RuntimeError("Unexpected downloaded HMM output")
            output.append({"surface":fields[0],"tag":fields[1],"index":index})
        return output
