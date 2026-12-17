"""S058b step 2: the blind labelling page and the unblinded checklist page (self-contained HTML).

**The blind page** (one per stratum) holds the calibration batch, the approval census, the rejection
audit and the disagreements in one seeded shuffle. Each item shows its bundle only: the task,
evidence, snapshots, checks and documentation context. No judge output, route or sample membership
appears, and ``page_payload`` refuses a payload carrying any of the schema's hidden fields. The user
labels verdict, reason and ``applies_to_pair`` and downloads ``labels.<stratum>.json``; routes are
revealed only after that file is imported.

**The checklist page** is the second, unblinded pass over the user's approvals: the bundle, judge A's
decision and its checklist proposal as a pre-fill the user edits freely; it downloads
``checklists.<stratum>.json``. Everything stays in the file and the browser: no server, no network.
"""

from __future__ import annotations

import html
import json
from typing import Any

from docspectra_capstone.dataset_maker.review.envelope import ReviewError, _keys
from docspectra_capstone.dataset_maker.review.pr_validity import APPROVE_REASON, REJECT_REASONS

LABELS_SCHEMA = "docspectra.review_labels.v1"
CHECKLISTS_SCHEMA = "docspectra.review_checklists.v1"
CHECKLIST_FIELDS = ("behavior", "conditions", "required_identifiers", "verbatim_required", "exclusions",
                    "version_condition", "reference_span")


def page_payload(bundles: list[dict[str, Any]], order: list[str], hidden_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    by_id = {bundle["item_id"]: bundle for bundle in bundles}
    payload = [{"n": index, **{k: by_id[item][k] for k in ("item_id", "task", "evidence", "snapshots", "checks", "documentation_context")}}
               for index, item in enumerate(order, start=1)]
    leaked = _keys(payload) & set(hidden_fields)
    if leaked:
        raise ReviewError(f"blind-page-hidden-field:{sorted(leaked)}")
    return payload


def _embed(value: Any) -> str:
    # JSON inside <script>: no "</" sequence may close the element early
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


STYLE = """
:root{--bg:#f7f7f5;--fg:#1b1b1b;--muted:#5a5a5a;--card:#fff;--line:#ddd;--acc:#2b5fd9;--ok:#1a7f37;--no:#b42318}
@media (prefers-color-scheme: dark){:root{--bg:#161616;--fg:#e8e8e6;--muted:#a0a0a0;--card:#202020;--line:#383838;--acc:#7aa2ff;--ok:#56c26f;--no:#ff7a6b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;z-index:3}
header h1{font-size:16px;margin:0 12px 0 0}main{max-width:1100px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:0 0 18px;padding:14px 16px}
.card h2{font-size:16px;margin:0 0 6px}.muted{color:var(--muted);font-size:13px}
pre{white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px;max-height:420px;overflow:auto;font-size:13px}
details{margin:6px 0}summary{cursor:pointer;font-weight:600}
.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;border-top:1px solid var(--line);margin-top:10px;padding-top:10px}
.done{border-left:4px solid var(--ok)}button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}textarea,input[type=text],select{font:inherit;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
textarea{width:100%;min-height:52px}label{white-space:nowrap}
"""

RENDER_JS = r"""
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function bundleHtml(b){
  let h=`<div class="muted">task (${esc(b.task.source_kind)}, created ${esc((b.task.created_at||'').slice(0,10))}, cutoff ${esc((b.task.cutoff||'').slice(0,10))}) <a href="${esc(b.task.url)}" target="_blank" rel="noopener">link</a></div>`;
  h+=`<h2>${esc(b.task.title)}</h2><pre>${esc(b.task.text)}</pre>`;
  h+=`<details><summary>Evidence (${b.evidence.length})</summary>`+b.evidence.map(e=>`<div class="muted">${esc(e.label)} · ${esc(e.source)} ${e.url?`<a href="${esc(e.url)}" target="_blank" rel="noopener">link</a>`:''}</div><pre>${esc(e.text)}</pre>`).join('')+`</details>`;
  h+=`<details><summary>Snapshots and checks</summary><pre>${esc(Object.entries(b.snapshots).map(([k,v])=>k+': '+v.revision.slice(0,12)+'  '+(v.available_at||'')+'  ('+(v.role||'')+')').join('\n'))}\n\n${esc(b.checks.map(c=>c.id+': '+c.result+'  '+JSON.stringify(c.detail||{})).join('\n'))}</pre></details>`;
  const items=b.documentation_context.items;
  h+=`<details open><summary>Documentation context (${items.length} items, rule ${esc(b.documentation_context.rule)})</summary>`+items.map(i=>{
    const head=`${esc(i.kind)} · ${esc(i.snapshot||'')} · ${esc(i.path||'')}${i.rank?` · landing rank ${i.rank}`:''}${i.capped?' · capped':''}${i.present===false?' · absent at this snapshot':''}${i.same_as_touched_page?' · same page as above':''}`;
    return `<details${i.kind==='diff_hunks'?' open':''}><summary class="muted">${head}</summary><pre>${esc(i.text)}</pre></details>`}).join('')+`</details>`;
  return h}
function download(name,obj){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,1)],{type:'application/json'}));a.download=name;document.body.appendChild(a);a.click();a.remove()}
"""

BLIND_JS = r"""
const KEY='review-labels-'+PAGE.page_id;let state={};try{state=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(state))}catch(e){};count()}
function count(){const n=ITEMS.filter(b=>{const s=state[b.item_id];return s&&s.verdict&&s.reason&&s.applies_to_pair!=null}).length;document.getElementById('count').textContent=n+' / '+ITEMS.length+' labelled';
  ITEMS.forEach(b=>{const s=state[b.item_id];document.getElementById('c'+b.n).classList.toggle('done',!!(s&&s.verdict&&s.reason&&s.applies_to_pair!=null))})}
const main=document.querySelector('main');
ITEMS.forEach(b=>{const s=state[b.item_id]||{};const d=document.createElement('div');d.className='card';d.id='c'+b.n;
  d.innerHTML=`<div class="muted">item ${b.n} of ${ITEMS.length}</div>`+bundleHtml(b)+`<div class="controls">
   <label><input type="radio" name="v${b.n}" value="approve"> approve</label><label><input type="radio" name="v${b.n}" value="reject"> reject</label>
   <select id="r${b.n}"><option value="">reason…</option>${PAGE.reasons.map(r=>`<option>${r}</option>`).join('')}</select>
   <label>D1 change applies to the task: <select id="p${b.n}"><option value="">?</option><option value="true">yes</option><option value="false">no</option></select></label>
   <input type="text" id="n${b.n}" placeholder="note (optional)" size="40"></div>`;
  main.appendChild(d);
  d.querySelectorAll(`input[name=v${b.n}]`).forEach(r=>{if(r.value===s.verdict)r.checked=true;r.onchange=()=>{const st=state[b.item_id]=state[b.item_id]||{};st.verdict=r.value;const sel=document.getElementById('r'+b.n);if(r.value==='approve'){sel.value=PAGE.approve_reason;st.reason=PAGE.approve_reason}else if(sel.value===PAGE.approve_reason){sel.value='';st.reason=''}save()}});
  const sel=document.getElementById('r'+b.n);sel.value=s.reason||'';sel.onchange=()=>{const st=state[b.item_id]=state[b.item_id]||{};st.reason=sel.value;save()};
  const p=document.getElementById('p'+b.n);p.value=s.applies_to_pair==null?'':String(s.applies_to_pair);p.onchange=()=>{const st=state[b.item_id]=state[b.item_id]||{};st.applies_to_pair=p.value===''?null:p.value==='true';save()};
  const n=document.getElementById('n'+b.n);n.value=s.note||'';n.oninput=()=>{const st=state[b.item_id]=state[b.item_id]||{};st.note=n.value;save()}});
document.getElementById('export').onclick=()=>{const reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('reviewer id first');return}
  const labels=ITEMS.filter(b=>state[b.item_id]&&state[b.item_id].verdict).map(b=>({item_id:b.item_id,verdict:state[b.item_id].verdict,reason:state[b.item_id].reason||'',applies_to_pair:state[b.item_id].applies_to_pair==null?null:state[b.item_id].applies_to_pair,note:state[b.item_id].note||''}));
  download('labels.'+PAGE.stratum_key+'.json',{schema_version:PAGE.labels_schema,page_id:PAGE.page_id,stratum_key:PAGE.stratum_key,reviewer_id:reviewer,date:new Date().toISOString().slice(0,10),labels})};
count();
"""

CHECKLIST_JS = r"""
const KEY='review-checklists-'+PAGE.page_id;let state={};try{state=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(state))}catch(e){}}
const main=document.querySelector('main');
ITEMS.forEach(b=>{const pre=b.prefill||{};const s=state[b.item_id]=state[b.item_id]||Object.fromEntries(PAGE.fields.map(f=>[f,Array.isArray(pre[f])?pre[f].join(', '):(pre[f]||'')]));
  const d=document.createElement('div');d.className='card';
  const ja=b.judge_a?`<details open><summary>Judge A (${esc(b.judge_a.model)}): ${esc(b.judge_a.verdict)} · ${esc(b.judge_a.reason)}</summary><pre>${esc(b.judge_a.judgement)}\n\n${esc((b.judge_a.evidence||[]).map(e=>'['+e.source+'] '+e.quote+'  ('+e.where+')').join('\n'))}</pre></details>`:'';
  d.innerHTML=`<div class="muted">item ${b.n} of ${ITEMS.length} · your label: ${esc(b.user.verdict)} · applies to pair: ${esc(b.user.applies_to_pair)}</div>`+bundleHtml(b)+ja+
   `<div class="controls" style="display:block">`+PAGE.fields.map(f=>`<div><div class="muted">${f}</div><textarea id="${f}${b.n}"></textarea></div>`).join('')+`</div>`;
  main.appendChild(d);
  PAGE.fields.forEach(f=>{const t=document.getElementById(f+b.n);t.value=s[f]||'';t.oninput=()=>{s[f]=t.value;save()}})});
save();
document.getElementById('export').onclick=()=>{const reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('reviewer id first');return}
  const list=f=>String(f||'').split(',').map(x=>x.trim()).filter(Boolean);
  const checklists=ITEMS.map(b=>{const s=state[b.item_id];return {item_id:b.item_id,behavior:s.behavior,conditions:s.conditions,required_identifiers:list(s.required_identifiers),verbatim_required:list(s.verbatim_required),exclusions:s.exclusions,version_condition:s.version_condition,reference_span:s.reference_span}});
  download('checklists.'+PAGE.stratum_key+'.json',{schema_version:PAGE.checklists_schema,page_id:PAGE.page_id,stratum_key:PAGE.stratum_key,reviewer_id:reviewer,date:new Date().toISOString().slice(0,10),checklists})};
"""


def _page(title: str, page: dict[str, Any], items: list[dict[str, Any]], script: str, intro: str) -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{STYLE}</style></head><body>'
            f'<header><h1>{html.escape(title)}</h1><span id="count" class="muted"></span>'
            f'<input type="text" id="reviewer" placeholder="reviewer id" size="12">'
            f'<button class="primary" id="export">Download</button></header>'
            f'<main><div class="card muted">{intro}</div></main>'
            f'<script>const PAGE={_embed(page)};const ITEMS={_embed(items)};{RENDER_JS}{script}</script></body></html>')


def blind_page(stratum_key: str, page_id: str, payload: list[dict[str, Any]]) -> str:
    page = {"page_id": page_id, "stratum_key": stratum_key, "labels_schema": LABELS_SCHEMA,
            "reasons": [APPROVE_REASON, *REJECT_REASONS], "approve_reason": APPROVE_REASON}
    intro = (f"{len(payload)} episodes, in a random order. For each: approve or reject with one reason, and whether the D1 "
             "documentation change applies to the task. No model verdict is shown. Progress is kept in this browser; "
             "Download writes labels.&lt;stratum&gt;.json.")
    return _page(f"Blind review — {stratum_key}", page, payload, BLIND_JS, intro)


def checklist_page(stratum_key: str, page_id: str, items: list[dict[str, Any]]) -> str:
    page = {"page_id": page_id, "stratum_key": stratum_key, "checklists_schema": CHECKLISTS_SCHEMA, "fields": list(CHECKLIST_FIELDS)}
    intro = (f"The checklist pass (unblinded): {len(items)} episodes you approved. The fields are pre-filled from judge A's "
             "proposal where one exists; edit freely. Lists are comma-separated. Download writes checklists.&lt;stratum&gt;.json.")
    return _page(f"Checklists — {stratum_key}", page, items, CHECKLIST_JS, intro)


def check_labels(document: dict[str, Any], page_items: list[str], page_id: str) -> dict[str, dict[str, Any]]:
    """The user's exported labels, checked against the page they came from (every label valid)."""
    if document.get("schema_version") != LABELS_SCHEMA or document.get("page_id") != page_id:
        raise ReviewError("labels-not-from-this-page")
    labels: dict[str, dict[str, Any]] = {}
    allowed = set(page_items)
    for row in document["labels"]:
        item = row["item_id"]
        if item not in allowed or item in labels:
            raise ReviewError(f"label-item:{item}")
        if row["verdict"] not in ("approve", "reject") or row["reason"] not in (APPROVE_REASON, *REJECT_REASONS):
            raise ReviewError(f"label-value:{item}")
        if (row["verdict"] == "approve") != (row["reason"] == APPROVE_REASON) or not isinstance(row.get("applies_to_pair"), bool):
            raise ReviewError(f"label-incomplete:{item}")
        labels[item] = {**row, "reviewer_id": document["reviewer_id"], "date": document["date"]}
    return labels
