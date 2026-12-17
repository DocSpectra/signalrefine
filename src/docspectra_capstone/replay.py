"""Generic deterministic replay from raw execution artifacts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from docspectra_capstone.artifacts import (
    read_json,
    sha256_file,
    sha256_json,
    write_json,
)
from docspectra_capstone.contracts import (
    ConditionCallSemantics,
    ConditionCallSetManifest,
    RawReplaySummary,
    ReplayFailure,
    RequestExecutionJournal,
    RequestJournalState,
    WorkflowCheckpoint,
    WorkflowStepStatus,
)
from docspectra_capstone.contracts.replay import (
    raw_replay_canonical_payload,
    raw_replay_operational_payload,
)

_REPLAY_INPUT_NAMES = {
    "execution_journal.json",
    "response_received.json",
    "model_invocations.jsonl",
    "budget_decisions.jsonl",
    "patch_proposals.jsonl",
    "patch_whitespace_normalization.jsonl",
    "negotiation_outcomes.jsonl",
    "candidate_branch_manifest.json",
    "condition_status.json",
    "retrieval_arena_run.json",
    "retrieval_arena_runs.jsonl",
    "workflow_checkpoint.json",
    "workflow_conformance_manifest.json",
    "condition_call_set_manifest.json",
    "completed_call_bindings.jsonl",
}


def _walk(root: Path, name: str) -> list[Path]:
    try:
        return sorted(
            (path for path in root.rglob(name) if path.is_file()),
            key=lambda path: path.relative_to(root).as_posix(),
        )
    except OSError:
        return []


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(
                f"expected a JSON object at {path}:{line_number}"
            )
        records.append(value)
    return records


def _increment(counter: Counter[str], value: Any) -> None:
    counter[str(value if value is not None else "unknown")] += 1


def summarize_raw_artifacts(
    roots: Iterable[str | Path],
    *,
    output_path: str | Path | None = None,
) -> RawReplaySummary:
    """Reconstruct statuses and aggregate counts without executing a backend."""

    resolved = [Path(root).resolve() for root in roots]
    if not resolved or any(not root.is_dir() for root in resolved):
        raise ValueError("every raw replay root must be an existing directory")
    labeled = [(f"root_{index:03d}", root) for index, root in enumerate(resolved, 1)]
    source_hashes: dict[str, str] = {}
    request_counts: Counter[str] = Counter()
    proposal_outcomes: Counter[str] = Counter()
    candidate_statuses: Counter[str] = Counter()
    evaluation_statuses: Counter[str] = Counter()
    budget_statuses: Counter[str] = Counter()
    normalization_counts: Counter[str] = Counter()
    observed_model_identity_hashes: Counter[str] = Counter()
    resume_decisions: Counter[str] = Counter()
    block_statuses: dict[str, str] = {}
    failures: list[ReplayFailure] = []
    incomplete_blocks: list[str] = []
    journal_request_ids: set[str] = set()
    raw_invocation_records: dict[str, dict[str, Any]] = {}
    aggregate_invocation_records: dict[str, dict[str, Any]] = {}
    aggregate_author_records: dict[str, dict[str, Any]] = {}
    proposal_ids: set[str] = set()
    negotiation_ids: set[str] = set()
    candidate_ids: set[str] = set()
    evaluation_ids: set[str] = set()
    input_tokens = 0
    output_tokens = 0
    runtime_seconds = 0.0
    author_input_tokens = 0
    author_output_tokens = 0
    author_runtime_seconds = 0.0
    journal_author_dispatches = 0
    journal_dispatches = 0
    exact_call_sets: dict[str, ConditionCallSetManifest] = {}
    normalization_audit_hashes_seen: set[str] = set()

    for label, root in labeled:
        for name in _REPLAY_INPUT_NAMES:
            for path in _walk(root, name):
                relative = path.relative_to(root).as_posix()
                source_hashes[f"{label}/{relative}"] = sha256_file(path)

        for path in _walk(root, "condition_call_set_manifest.json"):
            call_set = read_json(path, ConditionCallSetManifest)
            prior = exact_call_sets.get(call_set.condition_execution_id)
            if prior is not None and prior.manifest_hash != call_set.manifest_hash:
                raise ValueError(
                    "conflicting condition call-set publications for "
                    f"{call_set.condition_execution_id}"
                )
            exact_call_sets[call_set.condition_execution_id] = call_set

        for path in _walk(root, "execution_journal.json"):
            relative_root = f"{label}/{path.parent.relative_to(root).as_posix()}"
            journal = read_json(path, RequestExecutionJournal)
            journal_request_ids.add(journal.request_identity.request_id)
            final = journal.transitions[-1]
            _increment(request_counts, final.state.value)
            if any(
                item.state is RequestJournalState.DISPATCH_STARTED
                for item in journal.transitions
            ):
                journal_dispatches += 1
                if journal.request_identity.role == "author":
                    journal_author_dispatches += 1
            if any(
                item.state is RequestJournalState.RESPONSE_RECEIVED
                for item in journal.transitions
            ):
                request_counts["response_received"] += 1
            for transition in journal.transitions:
                _increment(resume_decisions, transition.resume_decision.value)
            response_path = path.parent / "response_received.json"
            if response_path.is_file():
                response = _json(response_path)
                input_tokens += int(response.get("input_tokens", 0))
                output_tokens += int(response.get("output_tokens", 0))
                runtime_seconds += float(response.get("latency_ms", 0.0)) / 1000.0
                if journal.request_identity.role == "author":
                    author_input_tokens += int(response.get("input_tokens", 0))
                    author_output_tokens += int(response.get("output_tokens", 0))
                    author_runtime_seconds += (
                        float(response.get("latency_ms", 0.0)) / 1000.0
                    )
            if final.state in {
                RequestJournalState.FAILED,
                RequestJournalState.INCOMPLETE,
            }:
                failures.append(
                    ReplayFailure(
                        artifact_root=relative_root,
                        stage=final.stage,
                        reason=final.reason,
                        terminal_status=final.state.value,
                    )
                )
                if final.state is RequestJournalState.INCOMPLETE:
                    incomplete_blocks.append(relative_root)
            if final.stage == "post_call_wall_budget":
                budget_statuses["exhausted_after_call"] += 1

        for path in _walk(root, "model_invocations.jsonl"):
            for record in _jsonl(path):
                invocation_id = str(record.get("invocation_id", ""))
                if invocation_id:
                    relative = path.relative_to(root).as_posix()
                    target = (
                        raw_invocation_records
                        if (
                            "/model_calls/" in f"/{relative}"
                            or relative.startswith("inference/")
                            or (path.parent / "execution_journal.json").is_file()
                        )
                        else aggregate_invocation_records
                    )
                    target.setdefault(invocation_id, record)
                    if record.get("agent_role") == "author":
                        aggregate_author_records.setdefault(invocation_id, record)

        for path in _walk(root, "patch_proposals.jsonl"):
            for record in _jsonl(path):
                patch_id = str(record.get("patch_id", ""))
                if patch_id and patch_id not in proposal_ids:
                    proposal_ids.add(patch_id)
                    proposal_outcomes["proposed"] += 1

        for path in _walk(root, "patch_whitespace_normalization.jsonl"):
            for record in _jsonl(path):
                audit_hash = str(record.get("audit_hash", ""))
                if audit_hash and audit_hash in normalization_audit_hashes_seen:
                    continue
                if audit_hash:
                    normalization_audit_hashes_seen.add(audit_hash)
                normalization_counts["proposals"] += 1
                normalization_counts["affected_lines"] += int(
                    record.get("affected_line_count", 0)
                )
                normalization_counts["removed_spaces"] += int(
                    record.get("removed_space_count", 0)
                )
                normalization_counts["removed_tabs"] += int(
                    record.get("removed_tab_count", 0)
                )
                normalization_counts["markdown_hard_break_lines"] += int(
                    record.get("markdown_hard_break_line_count", 0)
                )

        for path in _walk(root, "condition_status.json"):
            record = _json(path)
            identity_hash = record.get("observed_model_identity_hash")
            if identity_hash:
                observed_model_identity_hashes[str(identity_hash)] += 1

        for path in _walk(root, "negotiation_outcomes.jsonl"):
            for record in _jsonl(path):
                negotiation_id = str(record.get("negotiation_id", ""))
                if negotiation_id and negotiation_id not in negotiation_ids:
                    negotiation_ids.add(negotiation_id)
                    _increment(proposal_outcomes, record.get("status"))

        for path in _walk(root, "candidate_branch_manifest.json"):
            record = _json(path)
            candidate_id = (
                f"{record.get('run_id')}:{record.get('candidate_commit')}"
            )
            if candidate_id not in candidate_ids:
                candidate_ids.add(candidate_id)
                relative = path.relative_to(root).as_posix()
                if "/control/" in f"/{relative}":
                    candidate_statuses["control_no_change"] += 1
                else:
                    candidate_statuses["completed"] += 1
                    candidate_statuses["applied_patches"] += len(
                        record.get("applied_patch_ids", [])
                    )

        for name in ("retrieval_arena_run.json", "retrieval_arena_runs.jsonl"):
            for path in _walk(root, name):
                records = [_json(path)] if name.endswith(".json") else _jsonl(path)
                for record in records:
                    run_id = str(record.get("retrieval_run_id", ""))
                    if run_id and run_id not in evaluation_ids:
                        evaluation_ids.add(run_id)
                        _increment(evaluation_statuses, record.get("status"))

        for path in _walk(root, "budget_decisions.jsonl"):
            for record in _jsonl(path):
                decision = str(record.get("decision", "unknown"))
                budget_statuses[decision] += 1
                if decision in {"defer_issue", "denied", "budget_exhausted"}:
                    budget_statuses["exhausted_or_deferred"] += 1

        for path in _walk(root, "workflow_checkpoint.json"):
            block = f"{label}/{path.parent.relative_to(root).as_posix()}"
            checkpoint = read_json(path, WorkflowCheckpoint)
            final_manifest = path.parent / "workflow_conformance_manifest.json"
            if final_manifest.is_file():
                status = "completed"
            else:
                failed_steps = [
                    item
                    for item in checkpoint.steps
                    if item.status is WorkflowStepStatus.FAILED
                ]
                incomplete_steps = [
                    item
                    for item in checkpoint.steps
                    if item.status
                    in {
                        WorkflowStepStatus.INCOMPLETE,
                        WorkflowStepStatus.IN_PROGRESS,
                    }
                ]
                if failed_steps:
                    status = "failed"
                    for item in failed_steps:
                        failures.append(
                            ReplayFailure(
                                artifact_root=block,
                                stage=item.failure_stage or item.step_name,
                                reason=item.failure_reason or "workflow step failed",
                                terminal_status=item.status.value,
                            )
                        )
                elif incomplete_steps:
                    status = "incomplete"
                    incomplete_blocks.append(block)
                    for item in incomplete_steps:
                        failures.append(
                            ReplayFailure(
                                artifact_root=block,
                                stage=item.failure_stage or item.step_name,
                                reason=(
                                    item.failure_reason
                                    or "workflow step interrupted before terminal publication"
                                ),
                                terminal_status=item.status.value,
                            )
                        )
                else:
                    status = "failed"
                    last = checkpoint.steps[-1].step_name if checkpoint.steps else "start"
                    failures.append(
                        ReplayFailure(
                            artifact_root=block,
                            stage=f"unrecorded_after:{last}",
                            reason=(
                                "legacy checkpoint has no terminal workflow manifest"
                            ),
                            terminal_status="legacy_unjournaled_failure",
                        )
                    )
            block_statuses[block] = status

    legacy_calls = 0
    raw_author_calls = 0
    raw_author_input = 0
    raw_author_output = 0
    raw_author_runtime = 0.0
    invocation_records = (
        raw_invocation_records
        if raw_invocation_records
        else aggregate_invocation_records
    )
    for record in invocation_records.values():
        metadata = record.get("metadata")
        task_key = metadata.get("task_key") if isinstance(metadata, dict) else None
        if task_key not in journal_request_ids:
            legacy_calls += 1
            record_input = int(record.get("input_token_estimate", 0))
            record_output = int(record.get("output_token_count") or 0)
            record_runtime = float(record.get("latency_ms") or 0.0) / 1000.0
            input_tokens += record_input
            output_tokens += record_output
            runtime_seconds += record_runtime
            if str(task_key).startswith("s019_author_request"):
                raw_author_calls += 1
                raw_author_input += record_input
                raw_author_output += record_output
                raw_author_runtime += record_runtime

    legacy_author_calls = 0
    if journal_author_dispatches == 0 and aggregate_author_records:
        legacy_author_calls = len(aggregate_author_records)
        author_input_tokens = sum(
            int(record.get("input_token_estimate", 0))
            for record in aggregate_author_records.values()
        )
        author_output_tokens = sum(
            int(record.get("output_token_count") or 0)
            for record in aggregate_author_records.values()
        )
        author_runtime_seconds = sum(
            float(record.get("latency_ms") or 0.0) / 1000.0
            for record in aggregate_author_records.values()
        )
    elif journal_author_dispatches == 0:
        legacy_author_calls = raw_author_calls
        author_input_tokens = raw_author_input
        author_output_tokens = raw_author_output
        author_runtime_seconds = raw_author_runtime

    request_counts["calls"] = journal_dispatches + legacy_calls
    request_counts["author_calls"] = (
        journal_author_dispatches + legacy_author_calls
    )
    if exact_call_sets:
        ordered_call_sets = [
            exact_call_sets[key] for key in sorted(exact_call_sets)
        ]
        expected = sum(item.expected_request_count for item in ordered_call_sets)
        completed = sum(item.completed_count for item in ordered_call_sets)
        failed = sum(item.failed_count for item in ordered_call_sets)
        incomplete = sum(item.incomplete_count for item in ordered_call_sets)
        author_sets = [
            item
            for item in ordered_call_sets
            if item.semantics is ConditionCallSemantics.GOVERNED_AUTHOR
        ]
        request_counts = Counter(
            {
                "calls": expected,
                "author_calls": sum(
                    item.expected_request_count for item in author_sets
                ),
                "completed": completed,
                "failed": failed,
                "incomplete": incomplete,
                "response_received": completed,
            }
        )
        input_tokens = sum(item.input_tokens for item in ordered_call_sets)
        output_tokens = sum(item.output_tokens for item in ordered_call_sets)
        runtime_seconds = (
            sum(item.runtime_ms for item in ordered_call_sets) / 1000.0
        )
        author_input_tokens = sum(item.input_tokens for item in author_sets)
        author_output_tokens = sum(item.output_tokens for item in author_sets)
        author_runtime_seconds = (
            sum(item.runtime_ms for item in author_sets) / 1000.0
        )
        budget_statuses = Counter(
            {
                "allow": sum(
                    item.budget_charge_count for item in ordered_call_sets
                )
            }
        )
        proposal_outcomes["proposed"] = sum(
            len(item.proposal_ids) for item in ordered_call_sets
        )
        normalization_counts["proposals"] = sum(
            len(item.normalization_audit_hashes)
            for item in ordered_call_sets
        )
        observed_model_identity_hashes = Counter(
            item.observed_model_identity_hash
            for item in ordered_call_sets
            if item.observed_model_identity_hash is not None
        )
    token_totals = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "author_input_tokens": author_input_tokens,
        "author_output_tokens": author_output_tokens,
        "author_total_tokens": author_input_tokens + author_output_tokens,
    }
    aggregation = {
        "blocks": len(block_statuses),
        "completed_blocks": sum(
            status == "completed" for status in block_statuses.values()
        ),
        "failed_blocks": sum(
            status == "failed" for status in block_statuses.values()
        ),
        "incomplete_blocks": sum(
            status == "incomplete" for status in block_statuses.values()
        ),
        "model_calls": request_counts["calls"],
        "proposals": proposal_outcomes["proposed"],
        "candidate_branches": candidate_statuses["completed"],
        "evaluation_runs": sum(evaluation_statuses.values()),
    }
    values = {
        "source_roots": [label for label, _root in labeled],
        "source_artifact_hashes": dict(sorted(source_hashes.items())),
        "block_statuses": dict(sorted(block_statuses.items())),
        "request_counts": dict(sorted(request_counts.items())),
        "proposal_outcomes": dict(sorted(proposal_outcomes.items())),
        "candidate_statuses": dict(sorted(candidate_statuses.items())),
        "evaluation_statuses": dict(sorted(evaluation_statuses.items())),
        "budget_statuses": dict(sorted(budget_statuses.items())),
        "normalization_counts": dict(sorted(normalization_counts.items())),
        "observed_model_identity_hashes": dict(
            sorted(observed_model_identity_hashes.items())
        ),
        "token_totals": token_totals,
        "model_runtime_seconds": runtime_seconds,
        "author_model_runtime_seconds": author_runtime_seconds,
        "failures": sorted(
            failures,
            key=lambda item: (
                item.artifact_root,
                item.stage,
                item.reason,
                item.terminal_status,
            ),
        ),
        "incomplete_blocks": sorted(set(incomplete_blocks)),
        "resume_decisions": dict(sorted(resume_decisions.items())),
        "aggregation": aggregation,
    }
    provisional = RawReplaySummary.model_construct(
        **values,
        schema_version="docspectra.raw_replay_summary.v2",
        canonical_replay_hash=None,
        operational_audit_hash=None,
        summary_hash="0" * 64,
        metadata={},
    )
    summary_hash = sha256_json(
        provisional.model_dump(
            mode="json",
            exclude={
                "canonical_replay_hash",
                "operational_audit_hash",
                "summary_hash",
                "metadata",
            },
        )
    )
    provisional = RawReplaySummary.model_construct(
        **values,
        schema_version="docspectra.raw_replay_summary.v2",
        canonical_replay_hash=None,
        operational_audit_hash=None,
        summary_hash=summary_hash,
        metadata={},
    )
    canonical_replay_hash = sha256_json(
        raw_replay_canonical_payload(provisional)
    )
    operational_audit_hash = sha256_json(
        raw_replay_operational_payload(provisional)
    )
    summary = RawReplaySummary(
        **values,
        schema_version="docspectra.raw_replay_summary.v2",
        canonical_replay_hash=canonical_replay_hash,
        operational_audit_hash=operational_audit_hash,
        summary_hash=summary_hash,
    )
    if output_path is not None:
        write_json(output_path, summary)
    return summary
