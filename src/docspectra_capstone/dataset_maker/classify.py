"""Deterministic proposals per candidate: task extraction, resolution ranking, classification (``dm_classify_v1``).

Rules only, no model. The task post is the issue body at its current
observation; ``historical_body_status`` is ``unchanged_evidenced`` when the
GraphQL edit count is zero and ``current_only`` (flag ``edited_source``)
otherwise; ``verified_at_cutoff`` is never written here. ``task.prompt`` is
the body with template boilerplate, greetings and signatures stripped by
fixed patterns, every removal listed. Resolution candidates rank
``user_confirmation`` > ``accepted_answer`` > ``maintainer_guidance``;
closure alone selects nothing. Every rule has an id; ``rules --print``
emits the catalogue with its hash so the design document cannot drift.
``answer_in_question`` (the 2026-09-21 smoke) marks a post that states its
own resolution: the mark lives in the candidate ledger with
``status=rejected`` and no episode record is written for it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import DatasetMakerError, read_json, read_jsonl, sha256_json, utc_now, write_json, write_jsonl
from docspectra_capstone.dataset_maker.acquire_github import Cache, descriptor_key, graphql_descriptor, rest_descriptor
from docspectra_capstone.dataset_maker.config import owner_and_name
from docspectra_capstone.dataset_maker.discover import DISCUSSION_GRAPHQL, INTERVENTIONS_FILE, ISSUE_GRAPHQL
from docspectra_capstone.dataset_maker.git_store import GitStore, matches_scope
from docspectra_capstone.dataset_maker.link_graph import MAINTAINERS

PROPOSALS_FILE = "proposals.jsonl"
LEDGER_FILE = "candidates.jsonl"

RULES: list[dict[str, str]] = [
    {"id": "strip_html_comments", "stage": "task_extract", "pattern": r"<!--.*?-->", "note": "issue-template comments"},
    {"id": "strip_checklist_lines", "stage": "task_extract", "pattern": r"^\s*(?:- \[[ xX]\]|Checklist:).*$", "note": "template checklists"},
    {"id": "strip_greetings", "stage": "task_extract", "pattern": r"^\s*(?:hi|hello|hey|dear)\b[^\n]{0,40}\n", "note": "opening greeting line"},
    {"id": "strip_signature", "stage": "task_extract", "pattern": r"\n\s*(?:thanks|thank you|regards|cheers|best)[^\n]{0,40}\s*$", "note": "closing signature"},
    {"id": "confirm_pattern", "stage": "resolution", "pattern": r"\b(?:that (?:worked|fixed|solved)|works (?:now|for me)|it works|this works|fixed it|solved (?:it|my)|resolved (?:it|my)|confirmed)\b", "note": "opener confirmation"},
    {"id": "primary_troubleshooting", "stage": "classify", "pattern": r"\b(?:does(?:n't| not) work|not working|error|fails?|failing|stuck|crash|panic|unexpected|logged out|discrepancy|inconsistent)\b", "note": "symptom vocabulary"},
    {"id": "primary_configuration", "stage": "classify", "pattern": r"\b(?:config(?:ure|uration)?|setting|flag|option|annotation|rbac|policy|permission|scope|credential|token|env(?:ironment)? var)\b", "note": "configuration vocabulary"},
    {"id": "primary_usage", "stage": "classify", "pattern": r"\b(?:how (?:do|can|to|should) (?:i|we|you)|is it possible|is there a way|how does|what is the (?:order|way))\b", "note": "usage question"},
    {"id": "primary_feature", "stage": "classify", "pattern": r"\b(?:feature request|add support|support for|would be nice|please add|proposal:|enhancement:)\b", "note": "feature request"},
    {"id": "primary_bug", "stage": "classify", "pattern": r"\b(?:bug|regression|panic|stack trace|nil pointer|segfault)\b", "note": "defect vocabulary"},
    {"id": "housekeeping", "stage": "classify", "pattern": r"\b(?:typo|wording|broken link|stale (?:image|gif|link|picture)|outdated link|formatting|rename|title categories|prefix)\b", "note": "documentation housekeeping"},
    {"id": "answer_in_question_title", "stage": "classify", "pattern": r"^\s*(?:docs?:|clarify\b|add .{0,60}\bto the (?:docs|faq)\b|document\b|update .{0,40}\bdocs?\b)", "note": "a docs-change proposal states its resolution"},
    {"id": "answer_in_question_overlap", "stage": "classify", "pattern": "content_word_overlap>=0.60", "note": "the D1 added sentences share ≥ 60 % of their content words with the post"},
    {"id": "code_change_confound", "stage": "classify", "pattern": "changed_paths outside docs scope", "note": "flag"},
    {"id": "edited_source", "stage": "classify", "pattern": "userContentEdits.totalCount > 0", "note": "flag; historical_body_status=current_only"},
]
RULES_ID = "dm_classify_v1"
STOP = set("a an the and or of to in on for with is are was were be been it this that these those i we you they he she "
           "my our your its their as at by from into than then there here so if but not no yes do does did have has had "
           "can could should would will may might when where which who what how why after before during while about".split())


def rules_catalogue() -> dict[str, Any]:
    payload = {"id": RULES_ID, "rules": RULES}
    return {**payload, "sha256": sha256_json(payload)}


def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9_.\-/]*[a-z0-9]|[a-z0-9]", text.lower())
    return {w for w in words if w not in STOP and len(w) > 2}


def normalize_task(body: str) -> tuple[str, list[str]]:
    notes = []
    text = body.replace("\r", "")
    for rule in RULES:
        if rule["stage"] != "task_extract":
            continue
        flags = re.S if rule["id"] == "strip_html_comments" else re.M | re.I
        new = re.sub(rule["pattern"], "", text, flags=flags)
        if new != text:
            notes.append(rule["id"])
            text = new
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, notes


def classify_primary(title: str, body: str, labels: list[str], opener_association: str | None) -> tuple[str, list[str]]:
    text = f"{title}\n{body}"
    fired = []
    hints = {l.lower() for l in labels}
    for rule in RULES:
        if rule["stage"] == "classify" and rule["id"].startswith(("primary_", "housekeeping")) and re.search(rule["pattern"], text, re.I):
            fired.append(rule["id"])
    if "housekeeping" in fired and opener_association in MAINTAINERS:
        return "other", fired + ["label_hint:" + ",".join(sorted(hints))] if hints else fired
    if "primary_feature" in fired or "enhancement" in hints and "primary_usage" not in fired and "primary_troubleshooting" not in fired:
        return "feature", fired
    if "primary_troubleshooting" in fired and "primary_configuration" in fired:
        return "troubleshooting", fired
    if "primary_configuration" in fired:
        return "configuration", fired
    if "primary_troubleshooting" in fired:
        return "troubleshooting", fired
    if "primary_usage" in fired:
        return "usage", fired
    if "primary_bug" in fired or "bug" in hints:
        return "bug", fired
    if "housekeeping" in fired:
        return "other", fired
    return "uncertain", fired


def rank_resolutions(opener: str | None, comments: list[dict[str, Any]], discussion_answer: dict[str, Any] | None) -> list[dict[str, Any]]:
    confirm = next(r for r in RULES if r["id"] == "confirm_pattern")["pattern"]
    candidates = []
    for comment in comments:
        login = (comment.get("user") or {}).get("login") or comment.get("author")
        body = (comment.get("body") or "").strip()
        if not body or (login and login.endswith("[bot]")):
            continue
        assoc = comment.get("author_association") or comment.get("authorAssociation")
        if login == opener and re.search(confirm, body, re.I):
            kind = "user_confirmation"
        elif assoc in MAINTAINERS:
            kind = "maintainer_guidance"
        else:
            continue
        candidates.append({"signal": kind, "author_association": assoc, "created_at": comment.get("created_at") or comment.get("createdAt"),
                           "native_id": str(comment.get("id") or comment.get("createdAt")), "url": comment.get("html_url"), "text": body})
    if discussion_answer:
        candidates.append({"signal": "accepted_answer", "author_association": discussion_answer.get("authorAssociation"),
                           "created_at": discussion_answer.get("createdAt"), "native_id": "discussion_answer",
                           "url": None, "text": discussion_answer.get("body") or ""})
    order = {"user_confirmation": 0, "accepted_answer": 1, "maintainer_guidance": 2}
    candidates.sort(key=lambda c: (order[c["signal"]], c["created_at"] or ""))
    return candidates


def added_lines(diff_text: str) -> dict[str, list[str]]:
    """Added lines per path from a unified diff (excluding the ``+++`` headers)."""
    result: dict[str, list[str]] = {}
    current = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            current = line[4:].strip()
            current = current[2:] if current.startswith("b/") else current
            result.setdefault(current, [])
        elif line.startswith("+") and not line.startswith("+++") and current:
            result[current].append(line[1:])
    return result


def classify_run(run_root: Path, mirror: Path, pilot: dict[str, Any], round_number: int) -> dict[str, Any]:
    run_root = Path(run_root)
    owner, name = owner_and_name(pilot)
    base = f"repos/{owner}/{name}"
    cache = Cache(run_root)
    store = GitStore(mirror)
    graph = read_json(run_root / f"link_graph.round-{round_number}.json")
    interventions = {r["intervention_id"]: r for r in read_jsonl(run_root / INTERVENTIONS_FILE)}
    proposals: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    run_id = read_json(run_root / "run_manifest.json")["run_id"]
    counts = {"candidates": 0, "answer_in_question": 0, "code_change_confound": 0, "edited_source": 0,
              "no_resolution_candidate": 0, "primary": {}}
    now = utc_now()
    for node in graph["interventions"]:
        row = interventions[node["intervention_id"]]
        if not node["task_links"]:
            continue
        pr_number = node["pr_number"]
        pr = (cache.load(descriptor_key(rest_descriptor(f"{base}/pulls/{pr_number}"))) or {}).get("body") or {}
        d1, dpre = row["commit"], (row["parents"][0] if row["parents"] else None)
        all_changed = store.changed_paths(dpre, d1) if dpre else row["touched_scope_paths"]
        scope_changed = [p for p in all_changed if matches_scope(p, pilot["docs_scope"])]
        outside = [p for p in all_changed if not matches_scope(p, pilot["docs_scope"])]
        diff_text = store.diff(dpre, d1, scope_changed) if dpre and scope_changed else ""
        added = added_lines(diff_text)
        added_words = set().union(*[content_words("\n".join(v)) for v in added.values()]) if added else set()
        for link in node["task_links"]:
            counts["candidates"] += 1
            candidate_id = f"cand_{sha256_json({'run': run_id, 'pr': pr_number, 'task': link['number'], 'kind': link['kind']})[:16]}"
            if link["kind"] == "issue":
                issue = (cache.load(descriptor_key(rest_descriptor(f"{base}/issues/{link['number']}"))) or {}).get("body") or {}
                comments = cache.load_pages(rest_descriptor(f"{base}/issues/{link['number']}/comments", paginate=True)) or []
                title, body = issue.get("title") or "", issue.get("body") or ""
                opener = (issue.get("user") or {}).get("login")
                created_at, url = issue.get("created_at"), issue.get("html_url")
                opener_assoc = issue.get("author_association")
                labels = [l.get("name") for l in issue.get("labels", []) if isinstance(l, dict) and l.get("name")]
                edits = cache.load(descriptor_key(graphql_descriptor(ISSUE_GRAPHQL, {"owner": owner, "name": name, "number": link["number"]})))
                node_edits = ((((edits or {}).get("body") or {}).get("data") or {}).get("repository") or {}).get("issue") or {}
                edit_count = (node_edits.get("userContentEdits") or {}).get("totalCount")
                discussion_answer = None
                provider = "github_issue"
            else:
                disc = cache.load(descriptor_key(graphql_descriptor(DISCUSSION_GRAPHQL, {"owner": owner, "name": name, "number": link["number"]})))
                dnode = (((disc or {}).get("body") or {}).get("data") or {}).get("repository", {}).get("discussion") or {}
                title, body = dnode.get("title") or "", dnode.get("body") or ""
                opener = (dnode.get("author") or {}).get("login")
                created_at, url = dnode.get("createdAt"), dnode.get("url")
                opener_assoc = dnode.get("authorAssociation")
                labels = []
                edit_count = 1 if dnode.get("lastEditedAt") else 0
                comments = [{"body": c.get("body"), "created_at": c.get("createdAt"), "author": (c.get("author") or {}).get("login"),
                             "author_association": c.get("authorAssociation"), "id": c.get("createdAt")}
                            for c in ((dnode.get("comments") or {}).get("nodes") or [])]
                discussion_answer = dnode.get("answer")
                provider = "github_discussion"
            prompt, notes = normalize_task(body)
            primary, fired = classify_primary(title, body, labels, opener_assoc)
            flags = []
            if outside:
                flags.append("code_change_confound")
                counts["code_change_confound"] += 1
            if edit_count:
                flags.append("edited_source")
                counts["edited_source"] += 1
            historical = "unchanged_evidenced" if edit_count == 0 else "current_only" if edit_count else "unknown"
            post_words = content_words(f"{title}\n{body}")
            overlap = (len(added_words & post_words) / len(added_words)) if added_words else 0.0
            aiq_rules = []
            if re.search(next(r for r in RULES if r["id"] == "answer_in_question_title")["pattern"], title, re.I):
                aiq_rules.append("answer_in_question_title")
            if added_words and overlap >= 0.60:
                aiq_rules.append("answer_in_question_overlap")
            resolutions = rank_resolutions(opener, comments, discussion_answer)
            if not resolutions:
                counts["no_resolution_candidate"] += 1
            counts["primary"][primary] = counts["primary"].get(primary, 0) + 1
            proposal = {
                "candidate_id": candidate_id, "intervention_id": row["intervention_id"], "pr_number": pr_number,
                "pr_url": pr.get("html_url"), "pr_title": pr.get("title"), "pr_body": pr.get("body") or "",
                "pr_merged_at": pr.get("merged_at"), "pr_author_association": pr.get("author_association"),
                "task": {"provider": provider, "number": link["number"], "url": url, "title": title, "body": body,
                         "created_at": created_at, "opener": opener, "opener_association": opener_assoc, "labels": labels,
                         "prompt": prompt, "normalization_notes": notes, "historical_body_status": historical,
                         "edit_count": edit_count},
                "classification": {"primary": primary, "flags": flags, "rules_fired": fired, "rules_id": RULES_ID},
                "provenance": {"strength": link["class"], "claim": "reported_motivation" if link["class"] == "A" else "explicit_link",
                               "forms": link["forms"], "motivation_quote": link.get("motivation_quote"),
                               "motivation_source": link.get("motivation_source"), "timeline_cross_reference": link.get("timeline_cross_reference"),
                               "edge_observed_at": link.get("edge_observed_at")},
                "answer_in_question": {"rules": aiq_rules, "overlap": round(overlap, 3)},
                "resolution_candidates": resolutions,
                "intervention": {"commit": d1, "parent": dpre, "committer_at": row["committer_at"], "author_at": row["author_at"],
                                 "merge_kind": row["merge_kind"], "changed_paths_scope": scope_changed,
                                 "changed_paths_outside": outside, "added_lines": added},
            }
            proposals.append(proposal)
            if aiq_rules:
                counts["answer_in_question"] += 1
                ledger_rows.append({"candidate_id": candidate_id, "run_id": run_id, "stage": "classify", "status": "rejected",
                                    "reason_codes": ["answer_in_question", *aiq_rules], "identities": {"pr": pr_number, "task": link["number"], "commit": d1},
                                    "evidence_ids": [], "decided_at": now, "actor": f"rule:{RULES_ID}"})
            else:
                ledger_rows.append({"candidate_id": candidate_id, "run_id": run_id, "stage": "classify", "status": "classified",
                                    "reason_codes": [f"primary:{primary}", *flags], "identities": {"pr": pr_number, "task": link["number"], "commit": d1},
                                    "evidence_ids": [], "decided_at": now, "actor": f"rule:{RULES_ID}"})
    write_jsonl(run_root / PROPOSALS_FILE, proposals)
    existing = [r for r in read_jsonl(run_root / LEDGER_FILE) if r.get("stage") != "classify"]
    write_jsonl(run_root / LEDGER_FILE, existing + ledger_rows)
    summary = {"schema_version": "docspectra.dataset_maker_classify.v1", "round": round_number, "counts": counts,
               "rules": rules_catalogue()["sha256"], "classified_at": now}
    write_json(run_root / "classify.json", summary)
    return summary
