"""Explicit-link tracing (spec §5, §7.1 step 4): references from PRs to issues, classes A–D.

Resolves, in source context, issue/discussion URLs, ``owner/repo#n``, local
``#n`` (only under the pilot repository's namespace), closing keywords and
timeline cross-references from the squash-merge title and body, the PR
body, PR comments, review comments and — once fetched — the issue
timelines. A number that resolves to a PR is an edge to a PR, never a task
link. A closing keyword, explicit reference or timeline edge is **B**; **A**
requires a motivation statement span naming the issue as the reason; C and
D are recorded, never promoted by code. ``link-graph --round N`` is
idempotent over everything fetched through round N.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import read_json, read_jsonl, utc_now, write_json
from docspectra_capstone.dataset_maker.acquire_github import Cache, descriptor_key, graphql_descriptor, rest_descriptor
from docspectra_capstone.dataset_maker.config import owner_and_name
from docspectra_capstone.dataset_maker.discover import DISCUSSION_GRAPHQL, INTERVENTIONS_FILE, ISSUE_GRAPHQL

CLOSING = re.compile(r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s*:?\s*(?:https://github\.com/(?P<repo1>[\w.-]+/[\w.-]+)/(?:issues|pull)/|(?P<repo2>[\w.-]+/[\w.-]+)?#)(?P<n>\d+)", re.I)
ISSUE_URL = re.compile(r"https://github\.com/(?P<repo>[\w.-]+/[\w.-]+)/(?P<kind>issues|pull|discussions)/(?P<n>\d+)")
CROSS_REPO = re.compile(r"(?<![\w/])(?P<repo>[\w.-]+/[\w.-]+)#(?P<n>\d+)\b")
BARE = re.compile(r"(?<![\w/&])#(?P<n>\d{2,7})\b")
DUPLICATE = re.compile(r"\bduplicate\s+of\s+(?:https://github\.com/[\w.-]+/[\w.-]+/issues/|#)(?P<n>\d+)", re.I)
MOTIVATION = re.compile(r"(?:in response to|as (?:asked|requested|reported|raised) in|because of|raised in|based on|"
                        r"reported in|discussed in|asked in|to address|addresses|follow[- ]up (?:to|of)|per|see)"
                        r"\W{0,12}(?:https://github\.com/[\w.-]+/[\w.-]+/(?:issues|discussions)/|#)(?P<n>\d+)", re.I)
TRACKER_TITLE = re.compile(r"^\s*(?:\[?(?:release|tracking|umbrella|roadmap|epic)\b|v?\d+\.\d+(?:\.\d+)?\s+release)", re.I)
MAINTAINERS = {"OWNER", "MEMBER", "COLLABORATOR"}


def _texts_for_intervention(row: dict[str, Any], cache: Cache, base: str) -> tuple[int | None, list[dict[str, Any]]]:
    """The PR number (title or association) and every text source with its observation time."""
    texts: list[dict[str, Any]] = []
    texts.append({"source": "commit_message", "text": f"{row['subject']}\n{row['body']}", "observed_at": None,
                  "author_association": None, "created_at": row["committer_at"], "native_id": row["commit"]})
    pr_number = row["pr_number"]
    if pr_number is None:
        assoc = cache.load(descriptor_key(rest_descriptor(f"{base}/commits/{row['commit']}/pulls")))
        if assoc and assoc.get("status") == 200 and isinstance(assoc.get("body"), list) and assoc["body"]:
            pr_number = assoc["body"][0]["number"]
            row["pr_number"], row["pr_source"] = pr_number, "commit_association"
    if pr_number is None:
        return None, texts
    pr = cache.load(descriptor_key(rest_descriptor(f"{base}/pulls/{pr_number}")))
    if pr and pr.get("status") == 200 and isinstance(pr.get("body"), dict):
        body = pr["body"]
        texts.append({"source": "pr_body", "text": f"{body.get('title') or ''}\n{body.get('body') or ''}",
                      "observed_at": pr["observed_at"], "author_association": body.get("author_association"),
                      "created_at": body.get("created_at"), "native_id": str(pr_number),
                      "url": body.get("html_url"), "merged_at": body.get("merged_at"),
                      "merge_commit_sha": body.get("merge_commit_sha"), "author": (body.get("user") or {}).get("login")})
    for source, path in (("pr_comment", f"{base}/issues/{pr_number}/comments"), ("review_comment", f"{base}/pulls/{pr_number}/comments")):
        pages = cache.load_pages(rest_descriptor(path, paginate=True))
        latest = cache.latest(descriptor_key(rest_descriptor(path, paginate=True)))
        observed_at = read_json(latest / "response.json")["observed_at"] if latest else None
        for comment in pages or []:
            texts.append({"source": source, "text": comment.get("body") or "", "observed_at": observed_at,
                          "author_association": comment.get("author_association"), "created_at": comment.get("created_at"),
                          "native_id": str(comment.get("id")), "url": comment.get("html_url"),
                          "author": (comment.get("user") or {}).get("login")})
    return pr_number, texts


def extract_references(text: str, own_repo: str) -> list[dict[str, Any]]:
    """Every explicit reference in ``text`` under the pilot namespace, with its kinds and motivation flag."""
    found: dict[tuple[str, int], dict[str, Any]] = {}

    def add(kind_ref: str, number: int, form: str) -> None:
        entry = found.setdefault((kind_ref, number), {"number": number, "ref_kind": kind_ref, "forms": set(), "motivation": False})
        entry["forms"].add(form)

    for match in CLOSING.finditer(text):
        repo = match.group("repo1") or match.group("repo2")
        if repo and repo.lower() != own_repo.lower():
            continue
        add("issue_or_pr", int(match.group("n")), "closing_keyword")
    for match in ISSUE_URL.finditer(text):
        if match.group("repo").lower() != own_repo.lower():
            continue
        kind = "discussion" if match.group("kind") == "discussions" else "issue_or_pr"
        add(kind, int(match.group("n")), "discussion_url" if kind == "discussion" else "issue_url")
    for match in CROSS_REPO.finditer(text):
        if match.group("repo").lower() == own_repo.lower():
            add("issue_or_pr", int(match.group("n")), "owner_repo_hash")
    for match in BARE.finditer(text):
        add("issue_or_pr", int(match.group("n")), "bare_hash")
    for match in MOTIVATION.finditer(text):
        entry = found.get(("issue_or_pr", int(match.group("n")))) or found.get(("discussion", int(match.group("n"))))
        if entry is not None:
            entry["motivation"] = True
            entry["motivation_quote"] = text[max(0, match.start() - 80): match.end() + 40].strip()
    return [{**v, "forms": sorted(v["forms"])} for v in found.values()]


def _issue_state(number: int, cache: Cache, base: str, owner: str, name: str) -> dict[str, Any]:
    """What is known about a referenced number after the rounds so far."""
    issue = cache.load(descriptor_key(rest_descriptor(f"{base}/issues/{number}")))
    if issue is None:
        return {"resolved": "unknown"}
    if issue.get("status") == 404 or issue.get("status") == 410:
        return {"resolved": "unavailable", "status": issue.get("status"), "observed_at": issue["observed_at"]}
    if issue.get("status") != 200 or not isinstance(issue.get("body"), dict):
        return {"resolved": "unavailable", "status": issue.get("status"), "observed_at": issue["observed_at"]}
    body = issue["body"]
    if "pull_request" in body:
        return {"resolved": "pr", "observed_at": issue["observed_at"], "title": body.get("title")}
    labels = [label.get("name") for label in body.get("labels", []) if isinstance(label, dict)]
    tracker = bool(TRACKER_TITLE.match(body.get("title") or "")) or "release" in {l.lower() for l in labels if l}
    edits = cache.load(descriptor_key(graphql_descriptor(ISSUE_GRAPHQL, {"owner": owner, "name": name, "number": number})))
    edit_count = None
    if edits and edits.get("status") in (200, "partial"):
        node = (((edits.get("body") or {}).get("data") or {}).get("repository") or {}).get("issue") or {}
        if node:
            edit_count = (node.get("userContentEdits") or {}).get("totalCount")
    timeline = cache.load_pages(rest_descriptor(f"{base}/issues/{number}/timeline", paginate=True)) or []
    return {"resolved": "tracker" if tracker else "issue", "observed_at": issue["observed_at"], "title": body.get("title"),
            "labels": labels, "state": body.get("state"), "created_at": body.get("created_at"),
            "user": (body.get("user") or {}).get("login"), "author_association": body.get("author_association"),
            "edit_count": edit_count, "timeline_events": len(timeline), "url": body.get("html_url")}


def _timeline_edges(number: int, cache: Cache, base: str) -> list[dict[str, Any]]:
    edges = []
    for event in cache.load_pages(rest_descriptor(f"{base}/issues/{number}/timeline", paginate=True)) or []:
        kind = event.get("event")
        if kind == "cross-referenced":
            source = (event.get("source") or {}).get("issue") or {}
            edges.append({"event": kind, "number": source.get("number"), "is_pr": "pull_request" in source,
                          "created_at": event.get("created_at"), "actor": (event.get("actor") or {}).get("login")})
        elif kind in ("referenced", "closed", "marked_as_duplicate", "connected"):
            edges.append({"event": kind, "commit_id": event.get("commit_id"), "created_at": event.get("created_at"),
                          "actor": (event.get("actor") or {}).get("login")})
    return edges


def build_link_graph(run_root: Path, pilot: dict[str, Any], round_number: int) -> dict[str, Any]:
    run_root = Path(run_root)
    owner, name = owner_and_name(pilot)
    own_repo = pilot["repository"]
    base = f"repos/{owner}/{name}"
    cache = Cache(run_root)
    interventions = read_jsonl(run_root / INTERVENTIONS_FILE)
    graph_rows: list[dict[str, Any]] = []
    unresolved: dict[tuple[str, int], dict[str, Any]] = {}
    association_prs: set[int] = set()
    counts = {"interventions": 0, "with_pr": 0, "with_any_reference": 0, "with_task_link": 0, "class_a": 0, "class_b": 0,
              "references_to_prs": 0, "references_unavailable": 0, "references_unknown": 0, "trackers": 0,
              "discussion_references": 0}
    known_prs = {row["pr_number"] for row in interventions if row["pr_number"]}
    for row in interventions:
        if row["excluded"] is not None:
            continue
        counts["interventions"] += 1
        pr_number, texts = _texts_for_intervention(row, cache, base)
        if pr_number is None:
            graph_rows.append({"intervention_id": row["intervention_id"], "pr_number": None, "references": [],
                               "task_links": [], "provenance_class": None, "pr_edges": []})
            continue
        counts["with_pr"] += 1
        if row["pr_source"] == "commit_association" and cache.load(descriptor_key(rest_descriptor(f"{base}/pulls/{pr_number}"))) is None:
            association_prs.add(pr_number)
        references: dict[tuple[str, int], dict[str, Any]] = {}
        for text in texts:
            for ref in extract_references(text["text"], own_repo):
                if ref["ref_kind"] == "issue_or_pr" and ref["number"] == pr_number:
                    continue
                entry = references.setdefault((ref["ref_kind"], ref["number"]), {
                    "number": ref["number"], "ref_kind": ref["ref_kind"], "forms": set(), "sources": set(),
                    "motivation": False, "motivation_quote": None, "motivation_source": None, "observed_at": text["observed_at"]})
                entry["forms"].update(ref["forms"])
                entry["sources"].add(text["source"])
                if ref["motivation"] and not entry["motivation"]:
                    entry["motivation"] = True
                    entry["motivation_quote"] = ref.get("motivation_quote")
                    entry["motivation_source"] = {"source": text["source"], "native_id": text["native_id"],
                                                  "created_at": text["created_at"], "url": text.get("url")}
        if references:
            counts["with_any_reference"] += 1
        task_links: list[dict[str, Any]] = []
        pr_edges: list[dict[str, Any]] = []
        out_refs: list[dict[str, Any]] = []
        for (ref_kind, number), entry in sorted(references.items(), key=lambda kv: kv[0][1]):
            entry = {**entry, "forms": sorted(entry["forms"]), "sources": sorted(entry["sources"])}
            if ref_kind == "discussion":
                counts["discussion_references"] += 1
                disc = cache.load(descriptor_key(graphql_descriptor(DISCUSSION_GRAPHQL, {"owner": owner, "name": name, "number": number})))
                if disc is None:
                    unresolved.setdefault(("discussion", number), {"kind": "discussion", "number": number, "depth": 1})
                    entry["resolved"] = "unknown"
                else:
                    node = (((disc.get("body") or {}).get("data") or {}).get("repository") or {}).get("discussion")
                    entry["resolved"] = "discussion" if node else "unavailable"
                    if node:
                        task_links.append({"kind": "discussion", "number": number, "forms": entry["forms"], "class": "A" if entry["motivation"] else "B"})
                out_refs.append(entry)
                continue
            if number in known_prs:
                entry["resolved"] = "pr"
                counts["references_to_prs"] += 1
                pr_edges.append({"number": number, "forms": entry["forms"]})
                out_refs.append(entry)
                continue
            state = _issue_state(number, cache, base, owner, name)
            entry["resolved"] = state["resolved"]
            entry["target"] = {k: v for k, v in state.items() if k != "resolved"}
            if state["resolved"] == "unknown":
                counts["references_unknown"] += 1
                unresolved.setdefault(("issue", number), {"kind": "issue", "number": number, "depth": 1})
            elif state["resolved"] == "pr":
                counts["references_to_prs"] += 1
                pr_edges.append({"number": number, "forms": entry["forms"]})
            elif state["resolved"] == "unavailable":
                counts["references_unavailable"] += 1
            elif state["resolved"] == "tracker":
                counts["trackers"] += 1
            else:
                timeline = _timeline_edges(number, cache, base)
                cross = [e for e in timeline if e["event"] == "cross-referenced" and e.get("number") == pr_number]
                task_links.append({"kind": "issue", "number": number, "forms": entry["forms"],
                                   "timeline_cross_reference": bool(cross), "class": "A" if entry["motivation"] else "B",
                                   "motivation_quote": entry["motivation_quote"], "motivation_source": entry["motivation_source"],
                                   "edge_observed_at": entry["observed_at"]})
                # depth-2 targets named by the issue's own body/comments: duplicate-of / umbrella
                issue = cache.load(descriptor_key(rest_descriptor(f"{base}/issues/{number}")))
                body_text = ((issue or {}).get("body") or {}).get("body") or ""
                comments = cache.load_pages(rest_descriptor(f"{base}/issues/{number}/comments", paginate=True)) or []
                for text in [body_text, *[c.get("body") or "" for c in comments]]:
                    for dup in DUPLICATE.finditer(text):
                        target = int(dup.group("n"))
                        if target != number and target not in known_prs and cache.load(descriptor_key(rest_descriptor(f"{base}/issues/{target}"))) is None:
                            unresolved.setdefault(("issue", target), {"kind": "issue", "number": target, "depth": 2, "via": number})
            out_refs.append(entry)
        provenance_class = None
        if task_links:
            counts["with_task_link"] += 1
            provenance_class = "A" if any(link["class"] == "A" for link in task_links) else "B"
            counts["class_a" if provenance_class == "A" else "class_b"] += 1
        graph_rows.append({"intervention_id": row["intervention_id"], "pr_number": pr_number, "pr_source": row["pr_source"],
                           "references": out_refs, "task_links": task_links, "pr_edges": pr_edges,
                           "provenance_class": provenance_class})
    graph = {"schema_version": "docspectra.dataset_maker_link_graph.v1", "round": round_number, "built_at": utc_now(),
             "interventions": graph_rows, "unresolved": sorted(unresolved.values(), key=lambda u: (u["depth"], u["number"])),
             "association_prs": sorted(association_prs), "counts": counts}
    write_json(run_root / f"link_graph.round-{round_number}.json", graph)
    # interventions may have gained pr_number by association
    from docspectra_capstone.dataset_maker._io import write_jsonl
    write_jsonl(run_root / INTERVENTIONS_FILE, interventions)
    return graph
