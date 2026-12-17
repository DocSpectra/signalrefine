"""Schema (§17.1, Draft 2020-12 with format checking) and the eight semantic invariants (§17) as named checks.

``validate`` exits non-zero on any failure. An empty candidate ledger with
incomplete acquisition is a failure (G0), never an empty success. The
checks are ``inv_1``…``inv_8`` with reason codes; a record that fails only
because it is the synthetic fixture fails ``inv_1`` on its placeholder
hashes and G8, as the specification says it must.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema

from docspectra_capstone.dataset_maker._io import DatasetMakerError, read_json, read_jsonl, sha256_bytes
from docspectra_capstone.dataset_maker.classify import LEDGER_FILE
from docspectra_capstone.dataset_maker.export import EPISODES_FILE, GATE_IDS, METADATA_FILE, METADATA_KEYS

SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "episode.v0.1.0.json"
_PRIVATE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|/workspace|/home/|/tmp/|\\\\)")


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def schema_errors(record: dict[str, Any]) -> list[str]:
    validator = jsonschema.Draft202012Validator(load_schema(), format_checker=jsonschema.FormatChecker())
    return [f"schema:{'/'.join(str(p) for p in e.absolute_path) or '<root>'}:{e.message[:120]}" for e in validator.iter_errors(record)]


def _resolve_text(run_root: Path | None, evidence: dict[str, Any]) -> str | None:
    if run_root is None:
        return None
    path = Path(run_root) / evidence["artifact_path"]
    if not path.is_file():
        return None
    # exact code points: no universal-newline translation (comment bodies carry CRLF)
    return path.read_bytes().decode("utf-8")


def invariant_failures(record: dict[str, Any], *, run_root: Path | None = None,
                       group_splits: dict[str, set[str]] | None = None,
                       blob_lookup=None) -> list[str]:
    """Return ``inv_n:reason`` codes; empty means every invariant holds (schema validity is checked separately)."""
    failures: list[str] = []
    evidence_by_id = {e["id"]: e for e in record["evidence"]}
    duplicates = len(evidence_by_id) != len(record["evidence"])
    requirement_ids = {r["id"] for r in record["task"]["requirements"]}
    support_ids = {s["id"] for s in record["supports"]}

    # inv_1: every referenced id resolves uniquely; snapshot manifests and evidence hashes verify
    if duplicates:
        failures.append("inv_1:duplicate_evidence_id")
    referenced = list(record["task"]["evidence_ids"]) + list(record["provenance"]["edge_evidence_ids"]) + \
        list(record["intervention"]["evidence_ids"]) + list(record["pairing"]["evidence_ids"]) + \
        list(record["resolution"]["evidence_ids"]) + list(record["resolution"]["contradictory_evidence_ids"]) + \
        list(record["rights"]["evidence_ids"]) + [s["evidence_id"] for s in record["supports"]] + \
        [i for r in record["references"] for i in r["evidence_ids"]] + \
        [i for g in record["quality"]["gates"] for i in g["evidence_ids"]] + \
        [i for label in ("D0", "Dpre", "D1") for i in record["snapshots"][label]["availability_evidence_ids"]] + \
        [i for r in record["task"]["requirements"] for i in r["evidence_ids"]]
    for eid in referenced:
        if eid not in evidence_by_id:
            failures.append(f"inv_1:unresolved_evidence:{eid}")
    for label in ("D0", "D1"):
        for sid in record["answerability"][label]["support_ids"]:
            if sid not in support_ids:
                failures.append(f"inv_1:unresolved_support:{sid}")
    for support in record["supports"]:
        for rid in support["requirement_ids"]:
            if rid not in requirement_ids:
                failures.append(f"inv_1:unresolved_requirement:{rid}")
    if run_root is not None:
        for evidence in record["evidence"]:
            path = Path(run_root) / evidence["artifact_path"]
            if not path.is_file():
                failures.append(f"inv_1:evidence_artifact_missing:{evidence['id']}")
            elif sha256_bytes(path.read_bytes()) != evidence["content_sha256"]:
                failures.append(f"inv_1:evidence_hash_mismatch:{evidence['id']}")
        for label in ("D0", "Dpre", "D1"):
            snap = record["snapshots"][label]
            path = Path(run_root) / snap["manifest_path"]
            if not path.is_file():
                failures.append(f"inv_1:manifest_missing:{label}")
            elif sha256_bytes(path.read_bytes()) != snap["manifest_sha256"]:
                failures.append(f"inv_1:manifest_hash_mismatch:{label}")
            elif read_json(path).get("revision") != snap["revision"]:
                failures.append(f"inv_1:manifest_revision_mismatch:{label}")
    else:
        for evidence in record["evidence"]:
            if re.fullmatch(r"(.)\1{63}", evidence["content_sha256"]):
                failures.append(f"inv_1:placeholder_hash:{evidence['id']}")

    # inv_2: Dpre precedes D1 on the integration history; the docs change is present in their diff; D0 ≤ cutoff
    d0, dpre, d1 = (record["snapshots"][k] for k in ("D0", "Dpre", "D1"))
    if dpre["revision"] == d1["revision"]:
        failures.append("inv_2:dpre_equals_d1")
    if dpre["available_at"] and d1["available_at"] and dpre["available_at"] > d1["available_at"]:
        failures.append("inv_2:dpre_after_d1")
    if d0["available_at"] and d0["available_at"] > record["temporal"]["task_cutoff_at"]:
        failures.append("inv_2:d0_after_cutoff")
    if record["intervention"]["integrated_revision"] != d1["revision"]:
        failures.append("inv_2:integrated_revision_not_d1")
    if not record["intervention"]["changed_paths"]:
        failures.append("inv_2:no_changed_paths")

    core = record["status"] == "core"
    reviews = record["review"]["reviews"]
    # inv_3: core implies synthetic=false, A/B, strict chronology, compatible version, approved, full rights, all nine gates pass once
    if core:
        gate_ids = [g["id"] for g in record["quality"]["gates"]]
        if record["synthetic"]:
            failures.append("inv_3:core_synthetic")
        if record["provenance"]["strength"] not in ("A", "B"):
            failures.append("inv_3:core_provenance")
        if record["temporal"]["pattern"] != "question_then_resolution_then_docs":
            failures.append("inv_3:core_pattern")
        if record["pairing"]["version_status"] != "compatible":
            failures.append("inv_3:core_version")
        if record["review"]["adjudication"] != "approved":
            failures.append("inv_3:core_adjudication")
        if record["rights"]["release_mode"] != "full" or record["rights"]["status"] != "cleared":
            failures.append("inv_3:core_rights")
        if sorted(gate_ids) != list(GATE_IDS) or any(g["result"] != "pass" for g in record["quality"]["gates"]):
            failures.append("inv_3:core_gates")
    # inv_4: core resolution not unverified; core D1 sufficient with every requirement supported; sufficient needs full coverage
    if core and record["resolution"]["verification"] == "unverified":
        failures.append("inv_4:core_resolution_unverified")
    if core and record["answerability"]["D1"]["status"] != "sufficient":
        failures.append("inv_4:core_d1_not_sufficient")
    for label in ("D0", "D1"):
        assessment = record["answerability"][label]
        if assessment["status"] == "sufficient":
            covered = {rid for s in record["supports"] if s["snapshot"] == label and s["id"] in assessment["support_ids"] for rid in s["requirement_ids"]}
            if requirement_ids - covered or assessment["uncovered_requirement_ids"]:
                failures.append(f"inv_4:sufficient_without_coverage:{label}")
    # inv_5: evidence spans agree with the artifact text; support quotes agree with the blob lines
    for evidence in record["evidence"]:
        span = evidence["span"]
        if span is None:
            continue
        text = _resolve_text(run_root, evidence)
        if text is None:
            continue
        if text[span["start"]:span["end"]] != span["quote"]:
            failures.append(f"inv_5:span_mismatch:{evidence['id']}")
    if blob_lookup is not None:
        for support in record["supports"]:
            content = blob_lookup(support["revision"], support["document_path"])
            if content is None:
                failures.append(f"inv_5:support_document_missing:{support['id']}")
                continue
            if sha256_bytes(content) != support["content_sha256"]:
                failures.append(f"inv_5:support_hash_mismatch:{support['id']}")
            lines = content.decode("utf-8", "replace").split("\n")
            quoted = "\n".join(lines[support["line_start"] - 1: support["line_end"]])
            if support["quote"].strip() not in quoted:
                failures.append(f"inv_5:support_quote_mismatch:{support['id']}")
    # inv_6: sufficient cites support; insufficient/partial carries a search audit and uncovered ids; unknown states a blocker
    for label in ("D0", "D1"):
        assessment = record["answerability"][label]
        if assessment["status"] == "sufficient" and not assessment["support_ids"]:
            failures.append(f"inv_6:sufficient_without_support:{label}")
        if assessment["status"] in ("insufficient", "partial") and (not assessment["search_audit"] or not assessment["uncovered_requirement_ids"]):
            failures.append(f"inv_6:{assessment['status']}_without_audit:{label}")
        if assessment["status"] == "unknown" and not assessment["rationale"]:
            failures.append(f"inv_6:unknown_without_blocker:{label}")
    # inv_7: core needs two distinct independent reviewers; class A needs a motivation statement
    if core:
        reviewers = {r["reviewer_id"] for r in reviews if r["independence"]}
        if len(reviewers) < 2:
            failures.append("inv_7:core_single_reviewer")
    if record["provenance"]["strength"] == "A" and not any(
            evidence_by_id.get(i, {}).get("kind") == "motivation_statement" for i in record["provenance"]["edge_evidence_ids"]):
        failures.append("inv_7:class_a_without_motivation_statement")
    # inv_8: split constant within the leakage group; no private absolute paths in exports
    if group_splits is not None:
        splits = group_splits.get(record["dedup"]["group_id"], set())
        if len(splits | {record["split"]}) > 1:
            failures.append("inv_8:split_varies_in_group")
    for path in [e["artifact_path"] for e in record["evidence"]] + [record["snapshots"][k]["manifest_path"] for k in ("D0", "Dpre", "D1")] + \
            [record["intervention"]["diff_manifest"], record["discovery"]["query_manifest"], record["rights"]["license_manifest"],
             record["rights"]["attribution_manifest"]]:
        if _PRIVATE_PATH.match(path) or ".." in Path(path).parts:
            failures.append(f"inv_8:private_or_escaping_path:{path}")
    return failures


def _all_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for k, v in value.items():
            keys.add(k)
            keys |= _all_keys(v)
    elif isinstance(value, list):
        for v in value:
            keys |= _all_keys(v)
    return keys


def validate_record(record: dict[str, Any], **kwargs: Any) -> list[str]:
    return schema_errors(record) + invariant_failures(record, **kwargs)


def validate_run(run_root: Path, *, blob_lookup=None) -> dict[str, Any]:
    run_root = Path(run_root)
    ledger = read_jsonl(run_root / LEDGER_FILE)
    failures: dict[str, list[str]] = {}
    # G0: every planned round complete
    rounds = sorted(int(p.name.split("round-")[1].split(".")[0]) for p in run_root.glob("fetch_plan.round-*.json"))
    from docspectra_capstone.dataset_maker.discover import require_round_complete
    g0 = []
    for round_number in rounds:
        try:
            require_round_complete(run_root, round_number)
        except DatasetMakerError as error:
            g0.append(str(error))
    if g0:
        failures["G0"] = g0
    if not ledger and not g0:
        failures["G0"] = failures.get("G0", []) + ["empty_ledger_with_no_acquisition"]
    records = read_jsonl(run_root / EPISODES_FILE)
    group_splits: dict[str, set[str]] = {}
    for record in records:
        group_splits.setdefault(record["dedup"]["group_id"], set()).add(record["split"])
    for record in records:
        problems = validate_record(record, run_root=run_root, group_splits=group_splits, blob_lookup=blob_lookup)
        if problems:
            failures[record["episode_id"]] = problems
    if (run_root / EPISODES_FILE).is_file():
        for row in read_jsonl(run_root / METADATA_FILE):
            if tuple(sorted(row)) != tuple(sorted(METADATA_KEYS)):
                failures[f"metadata:{row.get('episode_id')}"] = ["metadata_projection_keys"]
            leak = sorted(_all_keys(row) & {"task", "answer", "quote", "prompt", "body", "supports", "evidence", "resolution"})
            if leak:
                failures[f"metadata:{row.get('episode_id')}"] = failures.get(f"metadata:{row.get('episode_id')}", []) + [f"metadata_projection_text:{','.join(leak)}"]
    ids = [r["episode_id"] for r in records]
    if ids != sorted(ids):
        failures["ordering"] = ["episodes_not_sorted_by_id"]
    return {"schema_version": "docspectra.dataset_maker_validation.v1", "episodes": len(records), "rounds": rounds,
            "failures": failures, "ok": not failures}
