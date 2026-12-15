"""Update the existing v2.1 HTML report with the completed all-48 run."""
from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "outputs/reports/final_contextual_single_urdu_lemma_report_v2_1.html"
AUDIT = ROOT / "data/experiments/final_contextual_single_urdu_lemma_remaining15_audit.tsv"
SUPPORTED = "SUPPORTED_SINGLE_TOKEN_URDU_LEXICON"
MWE = "RETAINED_URDU_MWE_RESOURCE"
REVIEW = "FINAL_CONTEXTUAL_REVIEW_INVALID"
ZERO = "URDU_ZERO_REALISATION_FUNCTION_WORDS"


def esc(value: Any) -> str:
    return html.escape(str(value or ""), quote=True)


def read_rows() -> list[dict[str, str]]:
    with AUDIT.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 15 or len({r["source_id"] for r in rows}) != 15:
        raise ValueError("The expansion audit must contain exactly 15 unique source records")
    return rows


def pretty_json(value: str) -> str:
    if not value:
        return ""
    try:
        return json.dumps(json.loads(value), ensure_ascii=False, indent=2)
    except (ValueError, TypeError):
        return value


def evidence(row: dict[str, str]) -> str:
    raw = {
        "english_context_pos_raw": row.get("english_context_pos_raw", ""),
        "raw_simalign_links": row.get("raw_simalign_links", ""),
        "recorded_alignment_link": row.get("recorded_alignment_link", ""),
        "udpipe_tokens_json": row.get("udpipe_tokens_json", ""),
        "udpipe_raw_response_json": row.get("udpipe_raw_response_json", ""),
    }
    raw_text = json.dumps(raw, ensure_ascii=False, indent=2)
    return f'''<details class="pipeline-evidence"><summary>New final-engine evidence — {esc(row['source_id'])} {esc(row['english_lemma'])}</summary><div class="evidence-body"><div class="pipeline-grid">
<section class="stage"><h3>1. Original English source fields</h3><dl><dt>Source ID</dt><dd>{esc(row['source_id'])}</dd><dt>Lemma</dt><dd>{esc(row['english_lemma'])}</dd><dt>C7 POS</dt><dd>{esc(row['english_c7_pos'])}</dd><dt>Broad POS</dt><dd>{esc(row['english_broad_pos'])}</dd><dt>USAS tags</dt><dd>{esc(row['english_usas_tags'])}</dd><dt>Mapping basis</dt><dd>{esc(row['c7_broad_mapping_basis'])}</dd></dl></section>
<section class="stage"><h3>2. External English context</h3><dl><dt>Provider</dt><dd>{esc(row['external_context_provider'])}</dd><dt>Sentence ID</dt><dd>{esc(row['external_context_id'])}</dd><dt>URL</dt><dd><a href="{esc(row['external_context_url'])}">{esc(row['external_context_url'])}</a></dd><dt>Licence</dt><dd>{esc(row['external_context_license'])}</dd><dt>Owner</dt><dd>{esc(row['external_context_owner'])}</dd><dt>Sentence</dt><dd>{esc(row['selected_external_english_sentence'])}</dd><dt>Selection reason</dt><dd>{esc(row['approved_usage_match_reason'])}</dd><dt>Target</dt><dd>index {esc(row['english_target_token_index'])}; {esc(row['english_target_pos'])} / {esc(row['english_target_broad_pos'])}</dd></dl></section>
<section class="stage"><h3>3. Contextual NLLB translation</h3><dl><dt>Model</dt><dd>{esc(row['nllb_model'])}</dd><dt>Revision</dt><dd>{esc(row['nllb_model_revision'])}</dd><dt>Urdu sentence</dt><dd class="rtl">{esc(row['nllb_urdu_sentence'])}</dd></dl></section>
<section class="stage"><h3>4. SimAlign evidence</h3><dl><dt>Model</dt><dd>{esc(row['simalign_model'])}</dd><dt>Method</dt><dd>{esc(row['simalign_method'])}</dd><dt>Raw selected surface</dt><dd class="rtl">{esc(row['contextual_aligned_urdu_surface'])}</dd><dt>Indices</dt><dd>{esc(row['aligned_urdu_token_indices'])}</dd><dt>Alignment origin</dt><dd>{esc(row['alignment_origin'])}</dd><dt>Integrity</dt><dd>{esc(row['alignment_surface_integrity'])}</dd></dl><details><summary>Raw SimAlign links and selected-link evidence</summary><pre>{esc(pretty_json(row['raw_simalign_links']))}\n\n{esc(pretty_json(row['recorded_alignment_link']))}</pre></details></section>
<section class="stage"><h3>5. Hosted Urdu UDPipe</h3><dl><dt>Provider</dt><dd>{esc(row['udpipe_provider'])}</dd><dt>Model</dt><dd>{esc(row['udpipe_returned_model_id'])}</dd><dt>Surface</dt><dd class="rtl">{esc(row['observed_udpipe_surface'])}</dd><dt>Lemma</dt><dd class="rtl">{esc(row['observed_udpipe_lemma'])}</dd><dt>UPOS</dt><dd>{esc(row['observed_udpipe_upos'])}</dd><dt>Broad POS</dt><dd>{esc(row['observed_urdu_broad_pos'])}</dd></dl><details><summary>Raw CoNLL-U and token analysis</summary><pre>{esc(row['udpipe_raw_conllu'])}\n\n{esc(pretty_json(row['udpipe_tokens_json']))}</pre></details></section>
<section class="stage"><h3>6. Final partition</h3><dl><dt>English broad POS</dt><dd>{esc(row['english_broad_pos'])}</dd><dt>Operational surface</dt><dd class="rtl">{esc(row.get('operational_urdu_surface',''))}</dd><dt>Operational lemma</dt><dd class="rtl">{esc(row.get('operational_udpipe_lemma',''))}</dd><dt>Operational UPOS</dt><dd>{esc(row.get('operational_udpipe_upos',''))}</dd><dt>Operational broad POS</dt><dd>{esc(row.get('operational_urdu_broad_pos',''))}</dd><dt>Comparison</dt><dd>{esc(row['broad_pos_comparison'])}</dd><dt>Reconciliation rule</dt><dd>{esc(row.get('reconciliation_rule',''))}</dd><dt>Status</dt><dd>{esc(row['final_status'])}</dd><dt>Partition</dt><dd>{esc(row['final_partition'])}</dd><dt>Reason</dt><dd>{esc(row['final_partition_reason'])}</dd></dl></section>
</div><details class="raw-machine"><summary>Raw service JSON evidence</summary><pre>{esc(raw_text)}</pre></details></div></details>'''


def supported_markup(rows: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for row in rows:
        category = row.get("supported_subcategory") or "AUTOMATIC_CONTEXTUAL_POS_SUPPORTED"
        badge_class = "acronym" if category == "ACRONYM_NOMINAL_COMPATIBILITY" else ("controlled" if category == "TARGETED_FINITE_PREDICATE_REEXTRACTION" else "automatic")
        parts.append(
            f'''<tr class="data-row expansion-row"><td>{esc(row['source_id'])}</td><td>{esc(row['english_lemma'])}</td><td>{esc(row['english_c7_pos'])}</td><td>{esc(row['english_broad_pos'])}</td><td>{esc(row['english_usas_tags'])}</td><td>{esc(row['selected_external_english_sentence'])}</td><td class="rtl">{esc(row['nllb_urdu_sentence'])}</td><td class="rtl">{esc(row.get('operational_urdu_surface') or row['observed_udpipe_surface'])}</td><td class="rtl">{esc(row.get('operational_udpipe_lemma') or row['observed_udpipe_lemma'])}</td><td>{esc(row.get('operational_udpipe_upos') or row['observed_udpipe_upos'])}</td><td>{esc(row.get('operational_urdu_broad_pos') or row['observed_urdu_broad_pos'])}</td><td>{esc(row['broad_pos_comparison'])}</td><td><span class="badge {badge_class}">{esc(category)}</span></td></tr>
<tr class="evidence-row expansion-evidence"><td colspan="13">{evidence(row)}</td></tr>'''
        )
    return "\n".join(parts) + "\n"


def mwe_markup(rows: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for row in rows:
        analysis = json.loads(row.get("operational_token_level_analysis") or row.get("mwe_token_level_analysis") or "[]")
        tokens = "; ".join(f"{t.get('form','')} = {t.get('upos','')} ({t.get('deprel','')})" for t in analysis)
        parts.append(
            f'''<tr class="expansion-row"><td>{esc(row['source_id'])}</td><td>{esc(row['english_lemma'])}</td><td>{esc(row['approved_usage_match_reason'])}</td><td>{esc(row['english_broad_pos'])}</td><td>{esc(row['english_usas_tags'])}</td><td class="rtl">{esc(row.get('operational_urdu_surface') or row['contextual_aligned_urdu_surface'])}</td><td class="rtl">{esc(tokens)}</td><td>{esc(row['final_partition_reason'])}</td><td><span class="badge mwe">{esc(row['final_status'])}</span></td></tr>
<tr class="evidence-row expansion-evidence"><td colspan="9">{evidence(row)}</td></tr>'''
        )
    return "\n".join(parts) + "\n"


def review_section(rows: list[dict[str, str]]) -> str:
    body: list[str] = []
    for row in rows:
        body.append(
            f'''<tr class="data-row expansion-row"><td>{esc(row['source_id'])}</td><td>{esc(row['english_lemma'])}</td><td>{esc(row['english_c7_pos'])}</td><td>{esc(row['english_broad_pos'])}</td><td>{esc(row['selected_external_english_sentence'])}</td><td class="rtl">{esc(row['nllb_urdu_sentence'])}</td><td class="rtl">{esc(row['contextual_aligned_urdu_surface'])}</td><td>{esc(row['observed_udpipe_upos'])}</td><td>{esc(row['observed_urdu_broad_pos'])}</td><td>{esc(row['final_status'])}</td><td>{esc(row['final_partition_reason'])}</td></tr>
<tr class="evidence-row expansion-evidence"><td colspan="11">{evidence(row)}</td></tr>'''
        )
    return f'''<h2>Final contextual review / invalid</h2>
<p>These {len(rows)} records have complete new final-engine evidence but do not satisfy the strict one-token compatible-POS rule. A POS mismatch or alignment review is not automatically an NLLB translation error.</p>
<div class="table-wrap"><table id="contextual-review"><thead><tr><th>Source ID</th><th>English Lemma</th><th>C7 POS</th><th>English Broad POS</th><th>External English Context</th><th>NLLB Urdu Sentence</th><th>Aligned Urdu Surface</th><th>UDPipe UPOS</th><th>Urdu Broad POS</th><th>Status</th><th>Evidence-based reason</th></tr></thead><tbody>
{"".join(body)}</tbody></table></div>
'''


def zero_section(rows: list[dict[str, str]]) -> str:
    body: list[str] = []
    for row in rows:
        body.append(
            f'''<tr class="data-row expansion-row"><td>{esc(row['source_id'])}</td><td>{esc(row['english_lemma'])}</td><td>{esc(row['english_c7_pos'])}</td><td>{esc(row['english_broad_pos'])}</td><td>{esc(row['english_usas_tags'])}</td><td>{esc(row['selected_external_english_sentence'])}</td><td class="rtl">{esc(row['nllb_urdu_sentence'])}</td><td class="rtl">∅</td><td>{esc(row['final_partition_reason'])}</td><td><span class="badge zero">{esc(row['final_status'])}</span></td></tr>
<tr class="evidence-row expansion-evidence"><td colspan="10">{evidence(row)}</td></tr>'''
        )
    return f'''<h2>Urdu Zero-Realisation Function Words</h2>
<p>These English function words have a valid structural zero realisation in the contextual Urdu translation. A nearby aligned Urdu noun is not treated as their target, and no invented Urdu token or POS is supplied.</p>
<div class="table-wrap"><table id="zero-realisation"><thead><tr><th>Source ID</th><th>English Lemma</th><th>C7 POS</th><th>English Broad POS</th><th>English USAS</th><th>External English Context</th><th>NLLB Urdu Sentence</th><th>Urdu Realisation</th><th>Reason</th><th>Status</th></tr></thead><tbody>
{"".join(body)}</tbody></table></div>
'''


def replace_between(text: str, start: str, end: str, replacement: str) -> str:
    a = text.index(start)
    b = text.index(end, a) + len(end)
    return text[:a] + replacement + text[b:]


def update_report() -> dict[str, int]:
    rows = read_rows()
    supported = [r for r in rows if r["final_partition"] == SUPPORTED]
    mwes = [r for r in rows if r["final_partition"] == MWE]
    review = [r for r in rows if r["final_partition"] == REVIEW]
    zero = [r for r in rows if r["final_partition"] == ZERO]
    if len(supported) + len(mwes) + len(zero) + len(review) != 15:
        raise ValueError("Every new record must have exactly one final partition")
    totals = {"supported": 30 + len(supported), "mwes": 3 + len(mwes), "zero": len(zero), "review": len(review)}
    if totals["supported"] + totals["mwes"] + totals["zero"] + totals["review"] != 48:
        raise AssertionError("Final partitions do not sum to 48")
    text = HTML.read_text(encoding="utf-8")
    if ".acronym{" not in text:
        text = text.replace(".mwe{background:#f2eefe;color:#57358a}", ".mwe{background:#f2eefe;color:#57358a}.acronym{background:#e7f1ff;color:#174f86}.zero{background:#edf0f2;color:#37474f}", 1)
    text = re.sub(r'\n?<tr class="data-row expansion-row">.*?</tr>\s*<tr class="evidence-row expansion-evidence">.*?</tr>', '', text, flags=re.DOTALL)
    text = re.sub(r'\n?<tr class="expansion-row">.*?</tr>\s*<tr class="evidence-row expansion-evidence">.*?</tr>', '', text, flags=re.DOTALL)
    for heading in ('<h2>Urdu Zero-Realisation Function Words</h2>', '<h2>Final contextual review / invalid</h2>'):
        if heading in text:
            a = text.index(heading)
            scope = text.index('<p class="scope">“An Urdu MWE is retained at phrase level.', a)
            text = text[:a] + text[scope:]
    coverage = f'''<section class="coverage-wrap" aria-labelledby="coverage-title">
<h2 id="coverage-title">All-48 Final-Engine Accounting</h2>
<div class="table-wrap"><table class="coverage-table"><thead><tr><th>Source universe</th><th>Records</th><th>Final state</th></tr></thead><tbody>
<tr><td>Original English source records</td><td>48</td><td>Complete source universe</td></tr>
<tr><td>Records processed by the final contextual engine</td><td>48</td><td>33 preserved records + 15 newly processed records</td></tr>
<tr><td>Supported single-token Urdu lemmas</td><td>{totals['supported']}</td><td>Included in the strict lexicon</td></tr>
<tr><td>Retained Urdu MWEs</td><td>{totals['mwes']}</td><td>Kept in the phrase-level resource; no phrase-level POS assigned</td></tr>
<tr><td>Urdu zero-realisation function words</td><td>{totals['zero']}</td><td>Valid structural zero realisations; no Urdu POS invented</td></tr>
<tr><td>Final contextual review / invalid</td><td>{totals['review']}</td><td>Evidence retained; excluded from strict lexicon and MWE resource</td></tr>
</tbody></table></div>
<p>The final engine now accounts for all 48 original source records exactly once. The 15-record expansion used only original English source identity, lemma, C7 POS, and USAS tags as intake evidence; it did not reuse earlier Urdu candidates or historical translation/POS outputs.</p>
<div class="progress-list" aria-label="Completed coverage"><div><div class="progress-label"><span>Completed final-engine coverage</span><span>48 / 48</span></div><div class="progress-track"><div class="progress-fill progress-total"></div></div></div></div>
</section>'''
    text = replace_between(text, '<section class="coverage-wrap"', '</section>', coverage)
    if '<section class="future-contract"' in text:
        text = replace_between(text, '<section class="future-contract"', '</section>', '')
    summary_start = '<section class="summary" aria-label="Final record summary">'
    summary = f'''<section class="summary" aria-label="Final record summary"><div class="card"><strong>48</strong>Original source records processed</div><div class="card"><strong>{totals['supported']}</strong>Supported single-token Urdu lemmas</div><div class="card"><strong>{totals['mwes']}</strong>Retained Urdu MWEs</div><div class="card"><strong>{totals['zero']}</strong>Zero-realisation function words</div><div class="card"><strong>{totals['review']}</strong>Contextual review / invalid</div></section>'''
    text = replace_between(text, summary_start, '</section>', summary)
    will_note = '<p class="will-note">“The record will → ہونا is POS-supported by contextual UDPipe AUX tagging. Its canonical lemma is a documented controlled normalization, not the raw UDPipe lemma.”</p>'
    if will_note not in text:
        marker = summary + "\n"
        text = text.replace(marker, marker + will_note + "\n", 1)
    text = re.sub(r'Exactly \d+ source records are retained here:.*?</p>', f'Exactly {totals["supported"]} source records are retained here. Acronym nominal compatibility and targeted finite-predicate re-extraction are displayed as separate supported subcategories.</p>', text, count=1)
    supported_anchor = '<table id="supported-lexicon"'
    a = text.index(supported_anchor)
    b = text.index('</tbody>', a)
    text = text[:b] + supported_markup(supported) + text[b:]
    mwe_anchor = '<table id="retained-mwes"'
    a = text.index(mwe_anchor)
    b = text.index('</tbody>', a)
    text = text[:b] + mwe_markup(mwes) + text[b:]
    scope_anchor = '<p class="scope">“An Urdu MWE is retained at phrase level.'
    pos = text.index(scope_anchor)
    text = text[:pos] + zero_section(zero) + review_section(review) + text[pos:]
    footer = f'<p class="footer">Final mutually exclusive partition: {totals["supported"]} supported single-token records + {totals["mwes"]} retained Urdu MWEs + {totals["zero"]} Urdu zero-realisation function words + {totals["review"]} contextual review/invalid records = 48 original source records.</p>'
    text = re.sub(r'<p class="footer">Final (?:mutually exclusive )?partition:.*?</p>', footer, text, count=1)
    HTML.write_text(text, encoding="utf-8", newline="")
    return totals


def main() -> None:
    print(json.dumps(update_report(), indent=2))


if __name__ == "__main__":
    main()
