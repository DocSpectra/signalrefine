"""Snapshot pairing (spec §6): D0 at the cutoff, Dpre and D1 around the integration, temporal pattern.

Squash and direct commits: Dpre is the parent, D1 the commit. A merge
commit: Dpre the first parent, D1 the merge. Rebase merges (a multi-commit
range with no single integration commit) are quarantined
``rebase_merge_unsupported``. D0 is the last first-parent commit at or
before ``task_cutoff_at`` with ``availability_basis=commit_time_proxy`` —
the repository-source exposure model; no snapshot is publication-verified
in S053, so every live episode is at most exploratory on G3. Scope
manifests (path, blob, sha256) are written per revision; D0→D1 and Dpre→D1
diffs both computed; every D1 must be an ancestor of the pin.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import DatasetMakerError, read_json, read_jsonl, sha256_bytes, canonical_json_bytes, utc_now, write_json, write_jsonl
from docspectra_capstone.dataset_maker.classify import LEDGER_FILE, PROPOSALS_FILE
from docspectra_capstone.dataset_maker.git_store import GitStore, scope_manifest

PAIRS_FILE = "pairs.jsonl"


def write_manifest(run_root: Path, store: GitStore, sha: str, root: str, scope: str) -> tuple[str, str]:
    """Write ``corpora/<sha>/manifest.json`` once; returns (relative path, sha256 of the bytes)."""
    relative = f"corpora/{sha}/manifest.json"
    path = Path(run_root) / relative
    if not path.is_file():
        manifest = scope_manifest(store, sha, root, scope)
        write_json(path, manifest)
    return relative, sha256_bytes(path.read_bytes())


def temporal_pattern(cutoff: str, resolution_at: str | None, integrated_at: str) -> str:
    if cutoff > integrated_at:
        return "question_after_docs"
    if resolution_at is None:
        return "question_then_resolution_then_docs"  # the docs change is the resolution (integration = content time)
    if cutoff <= resolution_at <= integrated_at:
        return "question_then_resolution_then_docs"
    if resolution_at > integrated_at:
        return "docs_then_resolution"
    return "overlapping_or_uncertain"


def pair_run(run_root: Path, mirror: Path, pilot: dict[str, Any]) -> dict[str, Any]:
    run_root = Path(run_root)
    store = GitStore(mirror)
    pin = pilot["pin_commit"] or store.rev_parse(pilot["branch"])
    root, scope = pilot["docs_root"], pilot["docs_scope"]
    run_id = read_json(run_root / "run_manifest.json")["run_id"]
    ledger = read_jsonl(run_root / LEDGER_FILE)
    rejected = {r["candidate_id"] for r in ledger if r["status"] in ("rejected", "quarantined")}
    pairs: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    counts = {"paired": 0, "quarantined": {}, "patterns": {}, "confounding_present": 0, "long_lag": 0}
    now = utc_now()
    for proposal in read_jsonl(run_root / PROPOSALS_FILE):
        cid = proposal["candidate_id"]
        if cid in rejected:
            continue
        iv = proposal["intervention"]
        d1, dpre = iv["commit"], iv["parent"]
        reason = None
        if dpre is None:
            reason = "root_commit_unsupported"
        elif not store.is_ancestor(d1, pin):
            reason = "outside_pinned_history"
        elif iv["merge_kind"] == "merge" and len(store.commit(d1).parents) != 2:
            reason = "rebase_merge_unsupported"
        if reason:
            counts["quarantined"][reason] = counts["quarantined"].get(reason, 0) + 1
            ledger_rows.append({"candidate_id": cid, "run_id": run_id, "stage": "pair", "status": "quarantined",
                                "reason_codes": [reason], "identities": {"commit": d1}, "evidence_ids": [],
                                "decided_at": now, "actor": "rule:snapshots_v1"})
            continue
        cutoff = proposal["task"]["created_at"]
        if cutoff is None:
            counts["quarantined"]["task_cutoff_missing"] = counts["quarantined"].get("task_cutoff_missing", 0) + 1
            ledger_rows.append({"candidate_id": cid, "run_id": run_id, "stage": "pair", "status": "quarantined",
                                "reason_codes": ["task_cutoff_missing"], "identities": {"commit": d1}, "evidence_ids": [],
                                "decided_at": now, "actor": "rule:snapshots_v1"})
            continue
        d0_commit = store.first_parent_commit_at_or_before(pin, cutoff)
        if d0_commit is None:
            counts["quarantined"]["d0_unavailable"] = counts["quarantined"].get("d0_unavailable", 0) + 1
            ledger_rows.append({"candidate_id": cid, "run_id": run_id, "stage": "pair", "status": "quarantined",
                                "reason_codes": ["d0_unavailable"], "identities": {"commit": d1}, "evidence_ids": [],
                                "decided_at": now, "actor": "rule:snapshots_v1"})
            continue
        d1_commit = store.commit(d1)
        integrated_at = d1_commit.committer_at
        resolution_at = proposal["resolution_candidates"][0]["created_at"] if proposal["resolution_candidates"] else None
        pattern = temporal_pattern(cutoff, resolution_at, integrated_at)
        counts["patterns"][pattern] = counts["patterns"].get(pattern, 0) + 1
        long_lag = _days_between(cutoff, integrated_at) > pilot.get("discussion_search_window_days", 180)
        if long_lag:
            counts["long_lag"] += 1
        snapshots: dict[str, Any] = {}
        for label, commit in (("Dpre", store.commit(dpre)), ("D1", d1_commit), ("D0", d0_commit)):
            manifest_path, manifest_sha = write_manifest(run_root, store, commit.sha, root, scope)
            snapshots[label] = {"revision": commit.sha, "manifest_path": manifest_path, "manifest_sha256": manifest_sha,
                                "available_at": commit.committer_at, "availability_basis": "commit_time_proxy",
                                "committer_at": commit.committer_at, "author_at": commit.author_at}
        diffs = {"dpre_to_d1": _diff_record(store, dpre, d1, root, scope),
                 "d0_to_d1": _diff_record(store, d0_commit.sha, d1, root, scope)}
        diff_relative = f"diffs/{cid}.json"
        write_json(run_root / diff_relative, {"schema_version": "docspectra.dataset_maker_diffs.v1", "candidate_id": cid, **diffs})
        confounding = "present" if iv["changed_paths_outside"] else "none_detected"
        if confounding == "present":
            counts["confounding_present"] += 1
        pairs.append({"candidate_id": cid, "intervention_id": proposal["intervention_id"], "snapshots": snapshots,
                      "diff_manifest": diff_relative, "temporal": {"task_cutoff_at": cutoff, "resolution_content_at": resolution_at,
                      "integrated_at": integrated_at, "author_at": d1_commit.author_at, "pattern": pattern, "long_lag": long_lag},
                      "pairing": {"version_status": "unknown", "confounding": confounding,
                                  "rationale": ("changed paths outside the docs scope: " + ", ".join(iv["changed_paths_outside"][:5]))
                                  if iv["changed_paths_outside"] else "docs-only intervention; version compatibility not assessed in S053"},
                      "unrelated_intervening_paths": sorted(set(diffs["d0_to_d1"]["paths"]) - set(diffs["dpre_to_d1"]["paths"]))})
        counts["paired"] += 1
        ledger_rows.append({"candidate_id": cid, "run_id": run_id, "stage": "pair", "status": "paired",
                            "reason_codes": [f"pattern:{pattern}", f"confounding:{confounding}"], "identities": {"commit": d1, "dpre": dpre,
                            "d0": d0_commit.sha}, "evidence_ids": [], "decided_at": now, "actor": "rule:snapshots_v1"})
    write_jsonl(run_root / PAIRS_FILE, pairs)
    existing = [r for r in ledger if r.get("stage") != "pair"]
    write_jsonl(run_root / LEDGER_FILE, existing + ledger_rows)
    summary = {"schema_version": "docspectra.dataset_maker_pair.v1", "counts": counts, "pin": pin, "paired_at": now}
    write_json(run_root / "pair.json", summary)
    return summary


def _diff_record(store: GitStore, base: str, head: str, root: str, scope: str) -> dict[str, Any]:
    paths = [p for p in store.changed_paths(base, head)]
    scope_paths = [p for p in paths if p.startswith(root + "/")]
    text = store.diff(base, head, scope_paths) if scope_paths else ""
    return {"base": base, "head": head, "paths": paths, "scope_paths": scope_paths, "diff_sha256": sha256_bytes(text.encode("utf-8")),
            "diff": text}


def _days_between(start: str, end: str) -> float:
    import datetime as _dt
    a = _dt.datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ")
    b = _dt.datetime.strptime(end, "%Y-%m-%dT%H:%M:%SZ")
    return (b - a).total_seconds() / 86400.0
