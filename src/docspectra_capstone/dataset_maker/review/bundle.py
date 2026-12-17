"""S058b step 2: the PR route's bundle writer and the checks that need no model.

``write_bundles`` reads one exported run root (``episodes.exploratory.jsonl``, ``proposals.jsonl``,
``diffs/``) and the bare mirror, and writes ``<stage>/bundles.jsonl``: one ``review_bundle.v1`` per
episode under ``pr_validity_v1``. The documentation context follows ``pr_context_v1``, the generic
context rule for PR bundles: the D1 diff hunks of each touched page (Dpre -> D1), the D0 text of each
touched page, then the landing search at D0 on the task text, at most ``landing_pages`` pages in rank
order (a landing page already present as a touched page is listed by rank without its text again).

The landing search is RA's ``tokenised_content_words_v1`` rule, reimplemented deterministically
(RA ``tests/rag_repo_search_agent/runner.py`` ``landing_terms`` / ``landing_search`` at ``8424d9b``)
over the corpus the reader imports (``corpus.root``, ``.md``, the ``cikm_faq_pattern_v2`` exclusion,
``stable_doc_id``). Checks (flags only, never decisions): ``code_change_confound``,
``span_resolution`` (S055's ``section_unit`` per touched page, Dpre -> D1), ``answer_in_question``
(the classify-stage screen's result) and ``contamination_age`` (task created more than the configured
number of years before the stage ran).
"""

from __future__ import annotations

import fnmatch
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import read_json, read_jsonl, write_jsonl
from docspectra_capstone.dataset_maker.git_store import GitStore
from docspectra_capstone.dataset_maker.review.envelope import ReviewError, context_item, make_bundle
from docspectra_capstone.dataset_maker.review.pr_validity import PR_VALIDITY_V1
from docspectra_capstone.exp6_sections import section_unit
from docspectra_capstone.retrieval.pinned_cikm import stable_doc_id

BUNDLES_FILE = "bundles.jsonl"
CONTEXT_RULE = "pr_context_v1"
STOP_WORDS_EN_V1 = frozenset((
    "a an the and or but if of to in on at by for from with without into onto over under about as is are was "
    "were be been being am do does did doing have has had having can could should would may might must will "
    "shall i you he she it we they me him her us them my your his its our their this that these those what "
    "which who whom whose when where why how not no yes any some all each every there here than then so too "
    "very just also only up down out off again further once more most other such own same").split())
TOKEN_RE = re.compile(r"[a-z0-9]+")
MIN_TOKEN_CHARS = 2
UNDERSCORE_EXEMPT = ("_sources",)


# --- the landing search (RA tokenised_content_words_v1) ---------------------------------------------------

def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def landing_terms(question: str, query_chars: int = 200) -> list[str]:
    return list(dict.fromkeys(t for t in tokens(question[:query_chars]) if len(t) >= MIN_TOKEN_CHARS and t not in STOP_WORDS_EN_V1))


def landing_search(corpus: dict[str, str], terms: list[str], hit_files: int = 10) -> list[str]:
    """Doc ids ranked by matched-term set size, then the most terms on one line, then doc id."""
    if not terms:
        return []
    wanted = set(terms)
    ranked: list[tuple[int, int, str]] = []
    for doc_id in sorted(corpus):
        matched: set[str] = set()
        best = 0
        for line in corpus[doc_id].splitlines():
            on_line = wanted & set(tokens(line))
            if on_line:
                matched |= on_line
                best = max(best, len(on_line))
        if matched:
            ranked.append((-len(matched), -best, doc_id))
    ranked.sort()
    return [doc_id for _, _, doc_id in ranked[:hit_files]]


def excluded(relative: str, faq_patterns: list[str]) -> bool:
    """RA's ``cikm_faq_pattern_v2`` path rule."""
    lowered = relative.lower()
    parts = lowered.split("/")
    if any(part.startswith("_") and part not in UNDERSCORE_EXEMPT for part in parts[:-1]):
        return True
    return (any(fnmatch.fnmatch(lowered, p.lower()) or fnmatch.fnmatch(parts[-1], p.lower()) for p in faq_patterns)
            or any("faq" in part for part in parts))


def corpus_at(store: GitStore, revision: str, corpus: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """``doc_id -> (repository path, text)`` of the reader's corpus at one revision."""
    root = corpus["root"].rstrip("/")
    listing = {path: blob for path, blob in store.ls_tree(revision, root).items()
               if any(path.endswith(ext) for ext in corpus.get("extensions", [".md"]))
               and not excluded(path[len(root) + 1:], corpus.get("faq_patterns", []))}
    paths = sorted(listing)
    texts = store.blobs([listing[path] for path in paths])
    return {stable_doc_id(path[len(root) + 1:]): (path, data.decode("utf-8", "replace")) for path, data in zip(paths, texts)}


# --- diffs ---------------------------------------------------------------------------------------------

def split_diff(diff: str) -> dict[str, str]:
    """A unified ``git diff`` split per b-path (the file's hunks, headers included)."""
    files: dict[str, str] = {}
    current, chunk = None, []
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            if current is not None:
                files[current] = "\n".join(chunk)
            current, chunk = line.rsplit(" b/", 1)[-1], [line]
        elif current is not None:
            chunk.append(line)
    if current is not None:
        files[current] = "\n".join(chunk)
    return files


# --- checks --------------------------------------------------------------------------------------------

def _years_between(earlier: str | None, later: datetime) -> float | None:
    if not earlier:
        return None
    start = datetime.fromisoformat(earlier.replace("Z", "+00:00"))
    return (later - start).days / 365.25


def checks_for(record: dict[str, Any], proposal: dict[str, Any], sections: dict[str, str], now: datetime,
               contamination_years: float) -> list[dict[str, Any]]:
    flags = record.get("classification", {}).get("flags") or []
    confound = "code_change_confound" in flags
    outside = proposal["intervention"].get("changed_paths_outside") or []
    resolvable = [path for path, status in sections.items() if status not in ("page", "not_mappable", "no_change", "absent")]
    aiq = proposal.get("answer_in_question") or {}
    age = _years_between(proposal["task"].get("created_at"), now)
    return [
        {"id": "code_change_confound", "result": "flag" if confound else "pass",
         "detail": {"changed_paths_outside_docs": outside[:10], "outside_count": len(outside)}},
        {"id": "span_resolution", "result": "pass" if resolvable else "flag", "detail": {"section_status": sections}},
        {"id": "answer_in_question", "result": "fail" if aiq.get("rules") else "pass",
         "detail": {"overlap": aiq.get("overlap"), "rules": aiq.get("rules") or []}},
        {"id": "contamination_age", "result": "flag" if age is not None and age > contamination_years else "pass",
         "detail": {"task_created_at": proposal["task"].get("created_at"), "years_before_stage": None if age is None else round(age, 2)}},
    ]


def task_text(record: dict[str, Any], proposal: dict[str, Any]) -> str:
    """The task text: the issue body, or its title alone when the body is empty (the bundle says so)."""
    prompt = record["task"].get("prompt") or ""
    return prompt if prompt.strip() else (proposal["task"].get("title") or record["task"].get("goal") or "")


# --- one bundle ----------------------------------------------------------------------------------------

def pr_bundle(record: dict[str, Any], proposal: dict[str, Any], diffs: dict[str, Any], store: GitStore,
              config: dict[str, Any], corpus: dict[str, Any], stratum_key: str, now: datetime,
              d0_corpus: dict[str, tuple[str, str]] | None = None) -> dict[str, Any]:
    caps = config["bundle"]["caps"]
    landing_cfg = config["bundle"]["landing"]
    task_record, source = record["task"], record["source"]
    snapshots = {name: {"revision": record["snapshots"][name]["revision"],
                        "available_at": record["snapshots"][name].get("available_at"),
                        "role": {"D0": "documentation when the task was written", "Dpre": "just before the fix",
                                 "D1": "just after the fix"}[name]}
                 for name in ("D0", "Dpre", "D1")}
    touched = list(proposal["intervention"]["changed_paths_scope"])[:caps["touched_pages"]]
    hunks = split_diff((diffs.get("dpre_to_d1") or {}).get("diff", ""))
    d0, dpre, d1 = (snapshots[name]["revision"] for name in ("D0", "Dpre", "D1"))
    items, sections = [], {}
    for path in touched:
        items.append(context_item("diff_hunks", hunks.get(path, ""), caps["diff_chars_per_page"], snapshot="Dpre->D1", path=path))
        before, after = store.show_file(dpre, path), store.show_file(d1, path)
        if after is None:
            sections[path] = "absent"
        else:
            sections[path] = section_unit((before or b"").decode("utf-8", "replace"), after.decode("utf-8", "replace")).status
    for path in touched:
        text = store.show_file(d0, path)
        items.append(context_item("page_text", "" if text is None else text.decode("utf-8", "replace"), caps["page_chars"],
                                  snapshot="D0", path=path, present=text is not None))
    corpus_d0 = d0_corpus if d0_corpus is not None else corpus_at(store, d0, corpus)
    ranked = landing_search({doc_id: text for doc_id, (_, text) in corpus_d0.items()},
                            landing_terms(task_text(record, proposal), landing_cfg["query_chars"]), landing_cfg["hit_files"])
    touched_ids = {stable_doc_id(path[len(corpus["root"].rstrip("/")) + 1:]): path for path in touched
                   if path.startswith(corpus["root"].rstrip("/") + "/")}
    for rank, doc_id in enumerate(ranked[:caps["landing_pages"]], start=1):
        path, text = corpus_d0[doc_id]
        if doc_id in touched_ids:
            items.append(context_item("landing_page", "", caps["landing_chars"], snapshot="D0", rank=rank, path=path,
                                      doc_id=doc_id, same_as_touched_page=True))
        else:
            items.append(context_item("landing_page", text, caps["landing_chars"], snapshot="D0", rank=rank, path=path, doc_id=doc_id))
    notes = {"landing_policy": landing_cfg["policy"], "landing_ranked_doc_ids": ranked,
             "touched_landing_ranks": {path: (ranked.index(doc_id) + 1 if doc_id in ranked else "not_offered")
                                       for doc_id, path in sorted(touched_ids.items())},
             "touched_paths_total": len(proposal["intervention"]["changed_paths_scope"])}
    evidence = [{"label": "pull_request", "source": "pr", "url": proposal.get("pr_url"),
                 "text": f"{proposal.get('pr_title') or ''}\n\n{proposal.get('pr_body') or ''}"[:caps["evidence_chars"]]}]
    for index, candidate in enumerate((proposal.get("resolution_candidates") or [])[:caps["evidence_items"] - 2], start=1):
        evidence.append({"label": f"thread_comment_{index}", "source": "thread", "url": None,
                         "text": (candidate.get("text") or "")[:caps["evidence_chars"]],
                         "signal": candidate.get("signal"), "author_association": candidate.get("author_association"),
                         "created_at": candidate.get("created_at")})
    task_meta = proposal["task"]
    evidence.append({"label": "task_metadata", "source": "task", "url": task_meta.get("url"),
                     "text": f"labels: {', '.join(task_meta.get('labels') or [])}; opener: {task_meta.get('opener_association')}; "
                             f"PR merged: {proposal.get('pr_merged_at')}"})
    title = task_meta.get("title") or task_record.get("goal") or ""
    text = task_text(record, proposal)
    task = {"title": title, "text": text[:caps["task_chars"]], "text_from_title": not (task_record.get("prompt") or "").strip(),
            "text_capped": len(text) > caps["task_chars"], "cutoff": record["temporal"]["task_cutoff_at"],
            "created_at": task_meta.get("created_at"), "source_kind": source["provider"], "url": source.get("url")}
    return make_bundle(item_id=record["episode_id"], stratum_key=stratum_key, schema=PR_VALIDITY_V1, task=task, evidence=evidence,
                       snapshots=snapshots,
                       checks=checks_for(record, proposal, sections, now, config["contamination"]["flag_created_before_run_years"]),
                       context_rule=CONTEXT_RULE, context_items=items, context_notes=notes)


def write_bundles(run_root: Path, mirror: Path, stage_root: Path, config: dict[str, Any], corpus: dict[str, Any],
                  stratum_key: str, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    records = read_jsonl(run_root / "episodes.exploratory.jsonl")
    proposals = {row["candidate_id"]: row for row in read_jsonl(run_root / "proposals.jsonl")}
    store = GitStore(mirror)
    bundles = []
    for record in sorted(records, key=lambda row: row["episode_id"]):
        candidate_id = record["discovery"]["candidate_id"]
        if candidate_id not in proposals:
            raise ReviewError(f"proposal-missing:{candidate_id}")
        diffs_path = run_root / "diffs" / f"{candidate_id}.json"
        diffs = read_json(diffs_path) if diffs_path.is_file() else {}
        bundles.append(pr_bundle(record, proposals[candidate_id], diffs, store, config, corpus, stratum_key, now))
    stage_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(stage_root / BUNDLES_FILE, bundles)
    return {"bundles": len(bundles), "stratum_key": stratum_key,
            "flags": {check_id: sum(1 for b in bundles for c in b["checks"] if c["id"] == check_id and c["result"] != "pass")
                      for check_id in ("code_change_confound", "span_resolution", "answer_in_question", "contamination_age")}}
