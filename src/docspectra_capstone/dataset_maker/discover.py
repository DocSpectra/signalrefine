"""Docs-first discovery over the mirror (capsule) and the per-round fetch plans.

``discover`` walks the frame (first-parent from the pin, stop at the first
commit older than the window start), keeps the commits whose first-parent
diff touches the docs scope, recovers the PR number from the squash title
``(#n)`` or the merge subject ``Merge pull request #n``, applies ``dm_discover_exclude_v1`` (``[Bot]`` / ``chore(deps)``
titles: counted, never screened), orders chronologically and takes the
first ``limit``. ``fetch-plan --round N`` writes the descriptors the host
may fetch: round 1 the PRs and their conversations, round 2 every
issue/discussion the link graph resolved, round 3 duplicate-of targets;
the plan is empty (exit 3) or ``max_rounds`` reached.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import DatasetMakerError, read_json, read_jsonl, sha256_json, utc_now, write_json, write_jsonl
from docspectra_capstone.dataset_maker.acquire_github import Cache, descriptor_key, graphql_descriptor, rest_descriptor
from docspectra_capstone.dataset_maker.config import owner_and_name
from docspectra_capstone.dataset_maker.git_store import GitStore

INTERVENTIONS_FILE = "interventions.jsonl"
_TITLE_PR = re.compile(r"\(#(\d+)\)\s*$")
_MERGE_PR = re.compile(r"^Merge pull request #(\d+)")
ISSUE_GRAPHQL = ("query($owner:String!,$name:String!,$number:Int!){repository(owner:$owner,name:$name){"
                 "issue(number:$number){number lastEditedAt userContentEdits(first:1){totalCount}}"
                 "} rateLimit{cost remaining resetAt}}")
DISCUSSION_GRAPHQL = ("query($owner:String!,$name:String!,$number:Int!){repository(owner:$owner,name:$name){"
                      "discussion(number:$number){number title body createdAt lastEditedAt url"
                      " author{login} authorAssociation answerChosenAt"
                      " answer{body createdAt author{login} authorAssociation}"
                      " comments(first:100){totalCount pageInfo{hasNextPage endCursor}"
                      " nodes{body createdAt author{login} authorAssociation"
                      " replies(first:50){totalCount pageInfo{hasNextPage endCursor} nodes{body createdAt author{login} authorAssociation}}}}}"
                      "} rateLimit{cost remaining resetAt}}")


def discover(run_root: Path, mirror: Path, pilot: dict[str, Any]) -> dict[str, Any]:
    store = GitStore(mirror)
    tip = pilot["pin_commit"] or store.rev_parse(pilot["branch"])
    tip_commit = store.commit(tip)
    window_start = pilot["window_start"]
    if window_start is None:
        raise DatasetMakerError("pilot-window-start-required")
    frame = store.first_parent_frame(tip, window_start)
    touched = store.commits_touching(frame, pilot["docs_root"], pilot["docs_scope"])
    prefixes = tuple(pilot["excluded_title_prefixes"])
    rows: list[dict[str, Any]] = []
    counts = {"frame_commits": len(frame), "touching_scope": len(touched), "excluded_by_rule": 0,
              "pr_from_title": 0, "needs_pr_lookup": 0, "screened": 0}
    for commit in reversed(frame):  # chronological: oldest first
        if commit.sha not in touched:
            continue
        match = _TITLE_PR.search(commit.subject) or _MERGE_PR.match(commit.subject)
        pr_number = int(match.group(1)) if match else None
        excluded = None
        if commit.subject.startswith(prefixes):
            excluded = pilot["exclude_rule"]
            counts["excluded_by_rule"] += 1
        elif pr_number is not None:
            counts["pr_from_title"] += 1
        else:
            counts["needs_pr_lookup"] += 1
        rows.append({
            "intervention_id": f"iv_{commit.sha[:12]}", "commit": commit.sha, "parents": list(commit.parents),
            "committer_at": commit.committer_at, "author_at": commit.author_at, "subject": commit.subject,
            "body": commit.body, "pr_number": pr_number, "pr_source": ("merge_title" if _MERGE_PR.match(commit.subject) else "squash_title") if pr_number else None,
            "touched_scope_paths": touched[commit.sha], "excluded": excluded,
            "merge_kind": "merge" if len(commit.parents) > 1 else "squash_or_direct",
        })
    limit = pilot.get("limit")
    screened = [r for r in rows if r["excluded"] is None]
    if limit is not None:
        keep = {r["intervention_id"] for r in screened[:limit]}
        rows = [r for r in rows if r["excluded"] is not None or r["intervention_id"] in keep]
        screened = screened[:limit]
    counts["screened"] = len(screened)
    for order, row in enumerate(rows):
        row["order"] = order
    write_jsonl(Path(run_root) / INTERVENTIONS_FILE, rows)
    summary = {"schema_version": "docspectra.dataset_maker_discovery.v1", "tip": tip, "tip_committer_at": tip_commit.committer_at,
               "window_start": window_start, "frame_oldest": frame[-1].sha if frame else None, "counts": counts,
               "limit": limit, "exclude_rule": pilot["exclude_rule"], "discovered_at": utc_now()}
    write_json(Path(run_root) / "discovery.json", summary)
    return summary


def _repo_paths(pilot: dict[str, Any]) -> str:
    owner, name = owner_and_name(pilot)
    return f"repos/{owner}/{name}"


def plan_round(run_root: Path, pilot: dict[str, Any], round_number: int) -> dict[str, Any]:
    """Write ``fetch_plan.round-N.json``; returns the plan (``descriptors`` may be empty)."""
    run_root = Path(run_root)
    base = _repo_paths(pilot)
    owner, name = owner_and_name(pilot)
    cache = Cache(run_root)
    descriptors: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(descriptor: dict[str, Any]) -> None:
        # the plan is the whole round (acquire --resume skips what is present); a re-plan is byte-stable
        key = descriptor_key(descriptor)
        if key in seen:
            return
        seen.add(key)
        descriptors.append(descriptor)

    if round_number == 1:
        for row in read_jsonl(run_root / INTERVENTIONS_FILE):
            if row["excluded"] is not None:
                continue
            if row["pr_number"] is None:
                add(rest_descriptor(f"{base}/commits/{row['commit']}/pulls"))
                continue
            n = row["pr_number"]
            add(rest_descriptor(f"{base}/pulls/{n}"))
            add(rest_descriptor(f"{base}/issues/{n}/comments", paginate=True))
            add(rest_descriptor(f"{base}/pulls/{n}/comments", paginate=True))
    else:
        previous = run_root / f"link_graph.round-{round_number - 1}.json"
        if not previous.is_file():
            raise DatasetMakerError(f"link-graph-missing:{previous.name}")
        graph = read_json(previous)
        for target in graph["unresolved"]:
            if round_number >= 3 and target.get("depth", 1) < 2:
                continue  # round 3 fetches only duplicate-of / umbrella targets named at depth 2
            if cache.latest(descriptor_key(rest_descriptor(f"{base}/issues/{target['number']}"))) is not None and target["kind"] == "issue":
                continue  # already observed in an earlier round (unresolved only for another reason)
            if target["kind"] == "discussion":
                add(graphql_descriptor(DISCUSSION_GRAPHQL, {"owner": owner, "name": name, "number": target["number"]}))
                continue
            n = target["number"]
            add(rest_descriptor(f"{base}/issues/{n}"))
            add(rest_descriptor(f"{base}/issues/{n}/comments", paginate=True))
            add(rest_descriptor(f"{base}/issues/{n}/timeline", paginate=True))
            add(graphql_descriptor(ISSUE_GRAPHQL, {"owner": owner, "name": name, "number": n}))
        for pr_number in graph.get("association_prs", []):
            add(rest_descriptor(f"{base}/pulls/{pr_number}"))
            add(rest_descriptor(f"{base}/issues/{pr_number}/comments", paginate=True))
            add(rest_descriptor(f"{base}/pulls/{pr_number}/comments", paginate=True))
    plan = {"schema_version": "docspectra.dataset_maker_fetch_plan.v1", "round": round_number,
            "descriptors": descriptors, "descriptors_sha256": sha256_json(descriptors), "planned_at": utc_now(),
            "max_rounds": pilot["max_rounds"]}
    write_json(run_root / f"fetch_plan.round-{round_number}.json", plan)
    return plan


def require_round_complete(run_root: Path, round_number: int) -> dict[str, Any]:
    """Every capsule stage after ``acquire --round N`` requires the completion file to match the plan."""
    run_root = Path(run_root)
    plan_path = run_root / f"fetch_plan.round-{round_number}.json"
    done_path = run_root / f"acquisition_complete.round-{round_number}.json"
    if not plan_path.is_file():
        raise DatasetMakerError(f"fetch-plan-missing:round-{round_number}")
    plan = read_json(plan_path)
    if not plan["descriptors"]:
        return {"round": round_number, "empty": True}
    if not done_path.is_file():
        raise DatasetMakerError(f"acquisition-incomplete:round-{round_number}:no-completion-file")
    done = read_json(done_path)
    if done.get("plan_sha256") != sha256_json(plan["descriptors"]):
        raise DatasetMakerError(f"acquisition-incomplete:round-{round_number}:plan-mismatch")
    cache = Cache(run_root)
    missing = [descriptor_key(d) for d in plan["descriptors"] if cache.latest(descriptor_key(d)) is None]
    if missing:
        raise DatasetMakerError(f"acquisition-incomplete:round-{round_number}:{missing[0]}")
    return done
