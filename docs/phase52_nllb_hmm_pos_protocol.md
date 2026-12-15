# Phase 5.2 NLLB + free HMM POS protocol

Phase 5.2 reads NLLB records from the retained Phase 3 benchmark and stored Qwen synthetic sentences from Phase 5. NLLB alone selects candidates; IndicTrans2, agreement logic, and semantic merging are not used. Distinct Urdu surfaces are never merged.

The public `peermohtaram/Urdu-POS-Tagger` repository is kept unchanged at `tools/Urdu-POS-Tagger`, commit `24748db9aa377cbda16e0889000b5c5480606d92`. Its README identifies `kn_pos.py` as a Python HMM tagger using Kneser-Ney smoothing. `Training_data.txt` supplies tab-separated word/tag data, test input is one token per line, and output is tab-separated token/tag records. The external adapter reads its training data and loads once per enabled run. Its observed tag inventory is captured from the training data; it is not described as CLE or CLE-compatible.

The repository requires the Python runtime package `nltk`; Phase 5.2 uses locally installed `nltk 3.10.3`. No NLTK corpus or model resource was requested or installed. The one-time smoke input `یہ ماڈل مفید ہے۔` produced `یہ/PDM`, `ماڈل/NN`, `مفید/JJ`, and `ہے۔/PU` through the repository's HMM/Viterbi path.

Only a stored synthetic sentence with exactly one target occurrence is sent to the adapter. Raw tag output, structured tokens, observed tags, and broad-category comparisons are audited. Urdu POS is observed from a free HMM tagger in Qwen-generated synthetic Urdu context. English USAS labels are projected from English evidence and are not independently verified Urdu semantic annotations.
