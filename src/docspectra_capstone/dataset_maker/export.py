"""Episode assembly (spec §17.1) and the export files.

Builds one normalized episode record per paired candidate: evidence
artifacts under ``evidence/`` (task post, resolution comment, motivation
statement, the D1 page blobs), the §17.1 record with every required field,
gates G0–G8 with reasons, ``status=exploratory`` with zero reviews and
``adjudication=pending`` (the ``unreviewed`` label of the S053 prompt is
exactly that state; the schema's status enum is closed), ``split=pilot_unsplit``,
``rights.release_mode=withheld``. Writes ``episodes.exploratory.jsonl``
ordered by ``episode_id``, the ``metadata_only`` projection and
``checksums.sha256``. Code never writes ``status=core``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker import SCHEMA_VERSION
from docspectra_capstone.dataset_maker._io import (
    DatasetMakerError, canonical_json_bytes, read_json, read_jsonl, sha256_bytes, sha256_file, sha256_json, utc_now,
    write_bytes_atomic, write_json, write_jsonl,
)
from docspectra_capstone.dataset_maker.classify import LEDGER_FILE, PROPOSALS_FILE
from docspectra_capstone.dataset_maker.git_store import GitStore
from docspectra_capstone.dataset_maker.snapshots import PAIRS_FILE

EPISODES_FILE = "episodes.exploratory.jsonl"
METADATA_FILE = "episodes.metadata.jsonl"
ELIGIBLE_PRIMARY = ("usage", "configuration", "troubleshooting")
GATE_IDS = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")
METADATA_KEYS = ("schema_version", "episode_id", "record_revision", "run_id", "source", "provenance_class", "intervention",
                 "snapshot_ids", "release_mode", "reason_codes")


def episode_id(provider: str, repository: str, native_id: str, task_index: int, intervention_repository: str,
               start_revision: str, end_revision: str) -> str:
    return "ep_" + sha256_json({"provider": provider, "repository": repository, "native_id": native_id, "task_index": task_index,
                                "intervention_repository": intervention_repository, "start_revision": start_revision,
                                "end_revision": end_revision})


def _evidence(run_root: Path, evidence_id: str, kind: str, url: str, native_id: str | None, created_at: str | None,
              observed_at: str, text: str, span: dict[str, Any] | None) -> dict[str, Any]:
    relative = f"evidence/{evidence_id}.txt"
    data = text.encode("utf-8")
    write_bytes_atomic(Path(run_root) / relative, data)
    return {"id": evidence_id, "kind": kind, "url": url, "native_id": native_id, "revision_id": None, "created_at": created_at,
            "observed_at": observed_at, "artifact_path": relative, "content_sha256": sha256_bytes(data), "span": span}


def _gate(gate: str, result: str, reasons: list[str], evidence: list[str] | None = None) -> dict[str, Any]:
    return {"id": gate, "result": result, "reason_codes": reasons, "evidence_ids": evidence or []}


def build_episode(run_root: Path, pilot: dict[str, Any], run_id: str, proposal: dict[str, Any], pair: dict[str, Any],
                  observed_at: str, store: GitStore) -> dict[str, Any]:
    task, iv, prov = proposal["task"], proposal["intervention"], proposal["provenance"]
    repository = pilot["repository"]
    d1, dpre = iv["commit"], iv["parent"]
    eid = episode_id(task["provider"], repository, str(task["number"]), 0, repository, dpre, d1)
    short = eid[3:15]
    evidence: list[dict[str, Any]] = []
    e_task = _evidence(run_root, f"e-{short}-task", "task_post", task["url"] or f"https://github.com/{repository}",
                       str(task["number"]), task["created_at"], observed_at, task["body"], None)
    evidence.append(e_task)
    resolution_ids: list[str] = []
    for index, candidate in enumerate(proposal["resolution_candidates"][:3]):
        rid = f"e-{short}-res{index}"
        evidence.append(_evidence(run_root, rid, "answer" if candidate["signal"] != "user_confirmation" else "confirmation",
                                  candidate["url"] or task["url"] or f"https://github.com/{repository}", candidate["native_id"],
                                  candidate["created_at"], observed_at, candidate["text"],
                                  {"start": 0, "end": len(candidate["text"]), "quote": candidate["text"]}))
        resolution_ids.append(rid)
    edge_ids: list[str] = []
    pr_url = proposal["pr_url"] or f"https://github.com/{repository}/pull/{proposal['pr_number']}"
    if prov["motivation_quote"] and prov["motivation_source"]:
        mid = f"e-{short}-motiv"
        quote = prov["motivation_quote"]
        evidence.append(_evidence(run_root, mid, "motivation_statement", prov["motivation_source"].get("url") or pr_url,
                                  prov["motivation_source"].get("native_id"), prov["motivation_source"].get("created_at"),
                                  observed_at, quote, {"start": 0, "end": len(quote), "quote": quote}))
        edge_ids.append(mid)
    pr_body = f"{proposal['pr_title'] or ''}\n\n{proposal['pr_body'] or ''}"
    pid = f"e-{short}-pr"
    evidence.append(_evidence(run_root, pid, "reference_event", pr_url, str(proposal["pr_number"]), proposal["pr_merged_at"],
                              observed_at, pr_body, None))
    edge_ids.append(pid)
    cid_ev = f"e-{short}-commit"
    evidence.append(_evidence(run_root, cid_ev, "commit", f"https://github.com/{repository}/commit/{d1}", d1, iv["committer_at"],
                              observed_at, f"{d1}\n", None))
    doc_ids: list[str] = []
    for index, path in enumerate(iv["changed_paths_scope"]):
        content = store.show_file(d1, path)
        if content is None:
            continue
        did = f"e-{short}-doc{index}"
        evidence.append(_evidence(run_root, did, "document", f"https://github.com/{repository}/blob/{d1}/{path}", path,
                                  iv["committer_at"], observed_at, content.decode("utf-8", "replace"), None))
        doc_ids.append(did)
    primary = proposal["classification"]["primary"]
    resolution = proposal["resolution_candidates"][0] if proposal["resolution_candidates"] else None
    gates = [
        _gate("G0", "pass", ["acquisition_complete"]),
        _gate("G1", "pass" if primary in ELIGIBLE_PRIMARY else "fail", [f"primary:{primary}", *proposal["classification"]["flags"]], [e_task["id"]]),
        _gate("G2", "pass", [f"class:{prov['strength']}"], edge_ids),
        _gate("G3", "unknown", ["availability:commit_time_proxy", f"pattern:{pair['temporal']['pattern']}", "version_status:unknown"], [cid_ev]),
        _gate("G4", "unknown", ["resolution_unverified" if resolution else "no_resolution_candidate"], resolution_ids),
        _gate("G5", "unknown", ["answerability_not_assessed_s053"]),
        _gate("G6", "pass" if pair["pairing"]["confounding"] == "none_detected" else "fail", [f"confounding:{pair['pairing']['confounding']}", "dedup_provisional"]),
        _gate("G7", "unknown", ["rights_pending", "release_mode:withheld"]),
        _gate("G8", "pass", ["schema_and_invariants_checked_by_validate"]),
    ]
    reason_codes = sorted({r for g in gates for r in g["reason_codes"]} | {"unreviewed", "provisional_dedup"})
    snapshots = {}
    for label in ("D0", "Dpre", "D1"):
        snap = pair["snapshots"][label]
        snapshots[label] = {"repository": repository, "revision": snap["revision"], "manifest_path": snap["manifest_path"],
                            "manifest_sha256": snap["manifest_sha256"], "available_at": snap["available_at"],
                            "availability_basis": snap["availability_basis"], "availability_evidence_ids": [cid_ev] if label == "D1" else [],
                            "software_version": None, "scope_manifest": snap["manifest_path"]}
    record = {
        "schema_version": SCHEMA_VERSION, "episode_id": eid, "record_revision": 1, "run_id": run_id, "synthetic": False,
        "status": "exploratory",
        "discovery": {"direction": "docs_first", "candidate_id": proposal["candidate_id"], "query_manifest": "discovery.json"},
        "source": {"provider": task["provider"], "repository": repository, "url": task["url"] or pr_url, "native_id": str(task["number"]),
                   "created_at": task["created_at"], "observed_at": observed_at, "revision_id": None,
                   "historical_body_status": task["historical_body_status"]},
        "task": {"prompt": task["prompt"], "goal": task["title"], "starting_state": "as described in the task post; not adjudicated in S053",
                 "allowed_prior_knowledge": "general use of the product; not adjudicated in S053", "evidence_ids": [e_task["id"]],
                 "normalization_notes": task["normalization_notes"],
                 "environment": {"software_version": None, "platform": None, "dependencies_manifest": None, "version_evidence_ids": []},
                 "requirements": []},
        "classification": {"primary": primary, "flags": proposal["classification"]["flags"], "doc_changes": [],
                           "rationale": f"{proposal['classification']['rules_id']}: " + ", ".join(proposal["classification"]["rules_fired"]) or "no rule fired"},
        "provenance": {"strength": prov["strength"], "claim": prov["claim"], "edge_evidence_ids": edge_ids,
                       "rationale": f"forms: {', '.join(prov['forms'])}" + ("; timeline cross-reference" if prov.get("timeline_cross_reference") else "")},
        "temporal": {"task_cutoff_at": pair["temporal"]["task_cutoff_at"], "resolution_content_at": pair["temporal"]["resolution_content_at"],
                     "resolution_confirmed_at": resolution["created_at"] if resolution and resolution["signal"] == "user_confirmation" else None,
                     "integrated_at": pair["temporal"]["integrated_at"], "pattern": pair["temporal"]["pattern"],
                     "long_lag": pair["temporal"]["long_lag"], "rationale": "clocks from the issue, the selected comment and the merge commit (committer time)"},
        "intervention": {"repository": repository, "url": pr_url, "pr_number": proposal["pr_number"], "branch": pilot["branch"],
                         "start_revision": d1, "end_revision": d1, "integrated_revision": d1, "author_at": iv["author_at"],
                         "committer_at": iv["committer_at"], "changed_paths": iv["changed_paths_scope"] + iv["changed_paths_outside"],
                         "diff_manifest": pair["diff_manifest"], "evidence_ids": [cid_ev, pid]},
        "snapshots": snapshots,
        "pairing": {"version_status": pair["pairing"]["version_status"], "confounding": pair["pairing"]["confounding"],
                    "evidence_ids": [cid_ev], "rationale": pair["pairing"]["rationale"]},
        "resolution": {"summary": (resolution["text"][:600] if resolution else "the documentation change itself (no thread resolution on record)"),
                       "procedure": [], "signal": resolution["signal"] if resolution else "other", "evidence_ids": resolution_ids or [pid],
                       "contradictory_evidence_ids": [], "verification": "unverified", "verification_artifact": None},
        "answerability": {"D0": {"status": "unknown", "support_ids": [], "uncovered_requirement_ids": [], "search_audit": "not_assessed_in_s053",
                                 "rationale": "answerability judgments are human (S053b)"},
                          "D1": {"status": "unknown", "support_ids": [], "uncovered_requirement_ids": [], "search_audit": "not_assessed_in_s053",
                                 "rationale": "answerability judgments are human (S053b)"}, "delta": "unknown"},
        "supports": [], "references": [], "evidence": evidence,
        "dedup": {"group_id": f"grp_{task['provider']}_{task['number']}", "task_family_id": f"task_{task['provider']}_{task['number']}",
                  "intervention_family_id": f"iv_pr_{proposal['pr_number']}", "duplicate_of": None,
                  "rationale": "provisional families by task number and PR number; backport/duplicate grouping is S053b"},
        "split": "pilot_unsplit",
        "review": {"reviews": [], "adjudication": "pending", "adjudicated_by": None, "adjudicated_at": None, "rationale": "unreviewed (S053)"},
        "rights": {"release_mode": "withheld", "status": "pending", "license_manifest": "licenses/pending.json",
                   "attribution_manifest": "attribution/pending.json", "redaction_manifest": None, "evidence_ids": [],
                   "rationale": "no release in S053; rights review is S053b"},
        "quality": {"gates": gates, "reason_codes": reason_codes},
    }
    return record


def metadata_projection(record: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": record["schema_version"], "episode_id": record["episode_id"], "record_revision": record["record_revision"],
            "run_id": record["run_id"],
            "source": {k: record["source"][k] for k in ("provider", "repository", "url", "native_id", "created_at")},
            "provenance_class": record["provenance"]["strength"],
            "intervention": {"repository": record["intervention"]["repository"], "url": record["intervention"]["url"],
                             "revisions": {k: record["intervention"][k] for k in ("start_revision", "end_revision", "integrated_revision")}},
            "snapshot_ids": {label: {"revision": record["snapshots"][label]["revision"], "manifest_sha256": record["snapshots"][label]["manifest_sha256"]}
                             for label in ("D0", "Dpre", "D1")},
            "release_mode": record["rights"]["release_mode"], "reason_codes": record["quality"]["reason_codes"]}


def export_run(run_root: Path, mirror: Path, pilot: dict[str, Any]) -> dict[str, Any]:
    run_root = Path(run_root)
    store = GitStore(mirror)
    run_id = read_json(run_root / "run_manifest.json")["run_id"]
    proposals = {p["candidate_id"]: p for p in read_jsonl(run_root / PROPOSALS_FILE)}
    ledger = read_jsonl(run_root / LEDGER_FILE)
    rejected = {r["candidate_id"] for r in ledger if r["status"] in ("rejected", "quarantined")}
    now = utc_now()
    records = []
    for pair in read_jsonl(run_root / PAIRS_FILE):
        if pair["candidate_id"] in rejected:
            continue
        records.append(build_episode(run_root, pilot, run_id, proposals[pair["candidate_id"]], pair, now, store))
    ids = [r["episode_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise DatasetMakerError("episode-id-collision")
    records.sort(key=lambda r: r["episode_id"])
    write_jsonl(run_root / EPISODES_FILE, records)
    write_jsonl(run_root / METADATA_FILE, [metadata_projection(r) for r in records])
    checksums = []
    for name in (EPISODES_FILE, METADATA_FILE, LEDGER_FILE, PAIRS_FILE, PROPOSALS_FILE, "discovery.json", "pilot.json"):
        path = run_root / name
        if path.is_file():
            checksums.append(f"{sha256_file(path)}  {name}")
    write_bytes_atomic(run_root / "checksums.sha256", ("\n".join(checksums) + "\n").encode("utf-8"))
    existing = [r for r in ledger if r.get("stage") != "export"]
    rows = [{"candidate_id": r["discovery"]["candidate_id"], "run_id": run_id, "stage": "export", "status": "exported",
             "reason_codes": ["status:exploratory", "unreviewed"], "identities": {"episode_id": r["episode_id"]},
             "evidence_ids": [e["id"] for e in r["evidence"]], "decided_at": now, "actor": "export"} for r in records]
    write_jsonl(run_root / LEDGER_FILE, existing + rows)
    summary = {"schema_version": "docspectra.dataset_maker_export.v1", "episodes": len(records), "exported_at": now,
               "episodes_sha256": sha256_file(run_root / EPISODES_FILE)}
    write_json(run_root / "export.json", summary)
    return summary
