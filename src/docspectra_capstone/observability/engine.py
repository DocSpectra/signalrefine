"""Cross-stage trace finalization and deterministic budget accounting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
from pathlib import Path
from typing import Any, Iterable, TypeVar

import yaml
from pydantic import BaseModel, TypeAdapter

from docspectra_capstone.artifacts import (
    finalize_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_id,
    validate_manifest_hash,
    write_json,
    write_jsonl,
)
from docspectra_capstone.representation import (
    load_portable_yaml,
    sha256_portable_file,
)
from docspectra_capstone.contracts import (
    AuditEvent,
    PatchRevisionAudit,
    BudgetDecision,
    CandidateBranchManifest,
    CapabilityDecisionRecord,
    CompletedCallBinding,
    ConditionCallSemantics,
    ConditionCallSetManifest,
    CostSummary,
    CorpusSnapshot,
    EditorDecision,
    EvidenceRecord,
    FrontierDirectCandidate,
    FrontierDirectPolicyIdentity,
    ExperimentManifest,
    ExecutionManifest,
    InferenceBackendId,
    ImprovementCandidate,
    MergeDecisionArtifact,
    ModelInvocation,
    NegotiationOutcome,
    ObservabilityBudgetPolicy,
    ObservabilityManifest,
    PatchProposal,
    PatchProvenanceArtifact,
    PatchWhitespaceNormalizationAudit,
    PolicyDecision,
    ResearchFinding,
    RevisionPlanArtifact,
    RunStatusSummary,
    SignalFinding,
    SupervisorDecisionArtifact,
    SourceSnapshotIdentity,
    TaskAttemptRecord,
    TokenUsage,
    TraceEvent,
)
from docspectra_capstone.source_git import (
    validate_candidate_source_proof,
    validate_source_git_bindings,
)
from docspectra_capstone.contracts.core import (
    BudgetDecisionType,
    PolicyDecisionType,
    RunStatus,
)
from docspectra_capstone.contracts.observability import (
    AttemptDisposition,
    BudgetAdmission,
    RunValidity,
)

OBSERVABILITY_ENGINE_VERSION = "observability-engine-v1"
_REDACTED = "<redacted>"
_SENSITIVE_KEY_PARTS = (
    "api_key",
    "authorization",
    "credential",
    "password",
    "private_key",
    "secret",
)
_SENSITIVE_TOKEN_KEYS = {
    "access_token",
    "auth_token",
    "bearer_token",
    "refresh_token",
}
_SENSITIVE_ENVIRONMENT_KEYS = {
    "computername",
    "home",
    "hostname",
    "logname",
    "user",
    "username",
    "userprofile",
}


class ObservabilityError(RuntimeError):
    """Raised when run finalization cannot safely continue."""


@dataclass(frozen=True)
class ObservabilityResult:
    status: RunStatusSummary
    cost: CostSummary
    manifest: ObservabilityManifest
    output_dir: Path


ModelT = TypeVar("ModelT", bound=BaseModel)
_CANDIDATE_ADAPTER = TypeAdapter(ImprovementCandidate | FrontierDirectCandidate)


def load_budget_policy(path: str | Path) -> ObservabilityBudgetPolicy:
    try:
        payload = load_portable_yaml(Path(path))
        if not isinstance(payload, dict):
            raise ValueError("budget policy root must be a mapping")
        return ObservabilityBudgetPolicy.model_validate(payload)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ObservabilityError(f"invalid budget policy: {error}") from error


def _is_sensitive_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_")
    return (
        normalized in _SENSITIVE_ENVIRONMENT_KEYS
        or normalized in _SENSITIVE_TOKEN_KEYS
        or any(part in normalized for part in _SENSITIVE_KEY_PARTS)
    )


def redact_sensitive(
    value: Any,
    *,
    path: str = "",
) -> tuple[Any, list[str]]:
    """Return a deterministic deep-redacted value and the redacted field paths."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python")
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        fields: list[str] = []
        for key in sorted(value):
            child_path = f"{path}.{key}" if path else str(key)
            if _is_sensitive_key(str(key)):
                redacted[key] = _REDACTED
                fields.append(child_path)
            else:
                redacted[key], child_fields = redact_sensitive(
                    value[key],
                    path=child_path,
                )
                fields.extend(child_fields)
        return redacted, fields
    if isinstance(value, list):
        redacted_items: list[Any] = []
        fields: list[str] = []
        for index, item in enumerate(value):
            child, child_fields = redact_sensitive(
                item,
                path=f"{path}[{index}]",
            )
            redacted_items.append(child)
            fields.extend(child_fields)
        return redacted_items, fields
    return value, []


def _deduplicate(
    records: Iterable[ModelT],
    *,
    id_field: str,
) -> tuple[list[ModelT], int, list[str]]:
    by_id: dict[str, ModelT] = {}
    duplicate_count = 0
    conflicts: list[str] = []
    for record in records:
        identifier = str(getattr(record, id_field))
        prior = by_id.get(identifier)
        if prior is None:
            by_id[identifier] = record
        elif prior == record:
            duplicate_count += 1
        else:
            conflicts.append(f"conflicting duplicate {id_field}={identifier}")
    return [by_id[key] for key in sorted(by_id)], duplicate_count, conflicts


def _read_required_jsonl(
    roots: list[tuple[str, Path]],
    filename: str,
    model_type: Any,
    *,
    source_hashes: dict[str, str],
    missing: list[str],
) -> list[ModelT]:
    records: list[ModelT] = []
    found = False
    for label, root in roots:
        path = root / filename
        if not path.is_file():
            continue
        found = True
        source_hashes[f"{label}/{filename}"] = sha256_file(path)
        if isinstance(model_type, TypeAdapter):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(model_type.validate_json(line))
        else:
            records.extend(read_jsonl(path, model_type))
    if not found:
        missing.append(filename)
    return records


def _price(
    prices: dict[str, float],
    invocation: ModelInvocation,
) -> float:
    for key in (
        f"{invocation.model_provider}/{invocation.model_name}",
        invocation.model_name,
        invocation.model_provider,
        "default",
    ):
        if key in prices:
            return prices[key]
    return 0.0


def admit_model_invocations(
    invocations: list[ModelInvocation],
    policy: ObservabilityBudgetPolicy,
) -> tuple[
    list[ModelInvocation],
    list[TokenUsage],
    list[BudgetDecision],
    list[BudgetAdmission],
    CostSummary,
]:
    """Admit invocations in a canonical order against cumulative hard limits."""

    ordered = sorted(
        invocations,
        key=lambda item: (
            item.created_at,
            item.step_name,
            item.agent_role,
            item.invocation_id,
        ),
    )
    used_input = 0
    used_output = 0
    used_runtime = 0.0
    used_cost = 0.0
    normalized: list[ModelInvocation] = []
    usages: list[TokenUsage] = []
    decisions: list[BudgetDecision] = []
    admissions: list[BudgetAdmission] = []
    deferred = 0
    for invocation in ordered:
        input_tokens = invocation.input_token_estimate
        output_tokens = invocation.output_token_count or 0
        total_tokens = input_tokens + output_tokens
        latency_ms = invocation.latency_ms or 0.0
        cost = (
            input_tokens
            * _price(policy.input_cost_per_million_usd, invocation)
            + output_tokens
            * _price(policy.output_cost_per_million_usd, invocation)
        ) / 1_000_000
        projected = {
            "input": used_input + input_tokens,
            "output": used_output + output_tokens,
            "total": used_input + used_output + total_tokens,
            "runtime": used_runtime + latency_ms,
            "cost": used_cost + cost,
        }
        violations = [
            name
            for name, exceeds in (
                ("input_tokens", projected["input"] > policy.max_input_tokens),
                ("output_tokens", projected["output"] > policy.max_output_tokens),
                ("total_tokens", projected["total"] > policy.max_total_tokens),
                (
                    "model_runtime_ms",
                    projected["runtime"] > policy.max_model_runtime_ms,
                ),
                (
                    "estimated_cost_usd",
                    projected["cost"] > policy.max_estimated_cost_usd,
                ),
            )
            if exceeds
        ]
        admitted = not violations
        if admitted:
            used_input = projected["input"]
            used_output = projected["output"]
            used_runtime = projected["runtime"]
            used_cost = projected["cost"]
            decision = BudgetDecisionType.ALLOW
            reason = "within all declared run-level model budgets"
        else:
            deferred += 1
            decision = BudgetDecisionType.DEFER_ISSUE
            reason = "budget exhausted: " + ", ".join(violations)
        remaining = max(policy.max_total_tokens - used_input - used_output, 0)
        identity = {
            "invocation_id": invocation.invocation_id,
            "policy_id": policy.policy_id,
            "decision": decision.value,
        }
        decisions.append(
            BudgetDecision(
                budget_decision_id=stable_id("budget_decision", identity),
                session_id=invocation.session_id,
                step_name=invocation.step_name,
                decision=decision,
                reason=reason,
                estimated_tokens=total_tokens,
                remaining_budget=remaining,
                created_at=invocation.created_at,
                metadata={"budget_policy_id": policy.policy_id},
            )
        )
        admissions.append(
            BudgetAdmission(
                invocation_id=invocation.invocation_id,
                decision=decision,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                estimated_cost_usd=cost,
                remaining_tokens=remaining,
                reason=reason,
            )
        )
        if admitted:
            normalized.append(invocation)
            usages.append(
                TokenUsage(
                    usage_id=stable_id("token_usage", identity),
                    invocation_id=invocation.invocation_id,
                    session_id=invocation.session_id,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    estimated_cost_usd=cost,
                    budget_limit_tokens=policy.max_total_tokens,
                    created_at=invocation.created_at,
                    metadata={"budget_policy_id": policy.policy_id},
                )
            )
    summary = CostSummary(
        invocation_count=len(ordered),
        admitted_invocation_count=len(normalized),
        deferred_invocation_count=deferred,
        input_tokens=used_input,
        output_tokens=used_output,
        total_tokens=used_input + used_output,
        model_runtime_ms=used_runtime,
        estimated_cost_usd=used_cost,
        budget_exhausted=deferred > 0,
    )
    return normalized, usages, decisions, admissions, summary


def _task_attempts(
    invocations: list[ModelInvocation],
    policy: ObservabilityBudgetPolicy,
) -> tuple[list[TaskAttemptRecord], list[str]]:
    attempts: list[TaskAttemptRecord] = []
    invalid: list[str] = []
    seen: dict[tuple[str, int], str] = {}
    for occurrence, invocation in enumerate(
        sorted(invocations, key=lambda item: (item.invocation_id, sha256_json(item)))
    ):
        metadata = invocation.metadata
        task_key = str(metadata.get("task_key", invocation.invocation_id))
        idempotency_key = str(
            metadata.get("idempotency_key", invocation.invocation_id)
        )
        attempt_number = int(metadata.get("attempt_number", 1))
        input_hash = str(
            metadata.get(
                "payload_hash",
                sha256_json(
                    {
                        "session_id": invocation.session_id,
                        "step_name": invocation.step_name,
                    }
                ),
            )
        )
        output_hash_value = metadata.get("output_hash")
        output_hash = (
            str(output_hash_value)
            if output_hash_value is not None
            else sha256_json(
                {
                    "invocation_id": invocation.invocation_id,
                    "status": invocation.status.value,
                }
            )
        )
        signature = sha256_json(invocation)
        prior_signature = seen.get((idempotency_key, attempt_number))
        if prior_signature is not None:
            if prior_signature != signature:
                invalid.append(
                    "conflicting retry record for "
                    f"{idempotency_key} attempt {attempt_number}"
                )
            disposition = AttemptDisposition.DEDUPLICATED
        elif attempt_number > policy.max_attempts_per_task:
            disposition = AttemptDisposition.EXHAUSTED
            invalid.append(
                f"task {task_key} exceeded max attempts "
                f"{policy.max_attempts_per_task}"
            )
        elif attempt_number == 1:
            disposition = AttemptDisposition.EXECUTED
        else:
            disposition = AttemptDisposition.RETRY
        seen[(idempotency_key, attempt_number)] = signature
        attempts.append(
            TaskAttemptRecord(
                task_attempt_id=stable_id(
                    "task_attempt",
                    {
                        "idempotency_key": idempotency_key,
                        "attempt_number": attempt_number,
                        "occurrence": occurrence,
                        "signature": signature,
                    },
                ),
                task_key=task_key,
                invocation_id=invocation.invocation_id,
                idempotency_key=idempotency_key,
                attempt_number=attempt_number,
                disposition=disposition,
                status=invocation.status,
                input_hash=input_hash,
                output_hash=output_hash,
                created_at=invocation.created_at,
            )
        )
    return attempts, invalid


def _cross_stage_trace(
    *,
    run_id: str,
    experiment: ExperimentManifest,
    execution: ExecutionManifest,
    created_at: datetime,
    source_trace_ids: list[str],
) -> tuple[str, list[TraceEvent]]:
    trace_id = stable_id(
        "trace",
        {
            "run_id": run_id,
            "experiment_id": experiment.experiment_id,
            "execution_id": execution.execution_id,
        },
    )
    root_span = stable_id("span", {"trace_id": trace_id, "name": "run"})
    stages = (
        "ingestion",
        "metric_evaluation",
        "finding_generation",
        "candidate_selection",
        "lane_refinement",
        "merge",
        "supervisor_decision",
        "patch_application",
        "condition_branch_creation",
    )
    events = [
        TraceEvent(
            trace_event_id=stable_id(
                "trace_event", {"trace_id": trace_id, "name": "run"}
            ),
            trace_id=trace_id,
            parent_span_id=None,
            span_id=root_span,
            name="run",
            event_type="span",
            started_at=created_at,
            ended_at=created_at,
            status=RunStatus.COMPLETED,
            attributes={
                "run_id": run_id,
                "experiment_id": experiment.experiment_id,
                "execution_id": execution.execution_id,
                "source_trace_ids": source_trace_ids,
            },
        )
    ]
    events.extend(
        TraceEvent(
            trace_event_id=stable_id(
                "trace_event", {"trace_id": trace_id, "name": name}
            ),
            trace_id=trace_id,
            parent_span_id=root_span,
            span_id=stable_id("span", {"trace_id": trace_id, "name": name}),
            name=name,
            event_type="span",
            started_at=created_at,
            ended_at=created_at,
            status=RunStatus.COMPLETED,
            attributes={"run_id": run_id},
        )
        for name in stages
    )
    return trace_id, events


# ``selection_control.CONTROL_SAMPLE_KEY`` (importing it here would be circular
# through metrics → authoring → execution); tests/test_observability.py pins the equality.
CONTROL_SAMPLE_METADATA_KEY = "control_sample"


def _lineage_errors(
    *,
    experiment: ExperimentManifest,
    branch: CandidateBranchManifest,
    findings: list[SignalFinding],
    candidates: list[ImprovementCandidate | FrontierDirectCandidate],
    research: list[ResearchFinding],
    evidence: list[EvidenceRecord],
    patches: list[PatchProposal],
    editors: list[EditorDecision],
    negotiations: list[NegotiationOutcome],
    merges: list[MergeDecisionArtifact],
    supervisors: list[SupervisorDecisionArtifact],
    plan: RevisionPlanArtifact,
    provenance: list[PatchProvenanceArtifact],
) -> list[str]:
    errors: list[str] = []
    # S051b D3: a corpus-frame control candidate (S051, ``selection_control``
    # v2) cites one synthetic ``control_finding_*`` that is deliberately not
    # in the finding set; its provenance lives on the candidate record
    # (``finding_provenance``), so a patch on such a candidate links to the
    # candidate's own finding ids. Every other candidate's findings must be
    # in the set as before.
    control_finding_ids = {
        finding_id
        for item in candidates
        if (getattr(item, "metadata", None) or {}).get(CONTROL_SAMPLE_METADATA_KEY) is True
        for finding_id in getattr(item, "finding_ids", [])
    }
    ids = {
        "finding": {item.finding_id for item in findings} | control_finding_ids,
        "candidate": {item.candidate_id for item in candidates},
        "research": {item.research_id for item in research},
        "evidence": {item.evidence_id for item in evidence},
        "patch": {item.patch_id for item in patches},
        "editor": {item.editor_decision_id for item in editors},
        "negotiation": {item.negotiation_id for item in negotiations},
        "merge": {item.merge_decision_id for item in merges},
        "supervisor": {item.supervisor_decision_id for item in supervisors},
    }
    if (
        branch.source_git_dag_manifest_hash is None
        and experiment.source_git_commit != branch.source_commit
    ):
        errors.append("experiment source commit does not match candidate source")
    if plan.revision_plan_id != branch.revision_plan_id:
        errors.append("revision plan does not match candidate branch manifest")
    if plan.accepted_patch_ids != branch.applied_patch_ids:
        errors.append("accepted patches do not match branch applied patches")
    for item in provenance:
        links = (
            ("finding", item.finding_ids),
            ("candidate", [item.candidate_id]),
            ("research", item.research_ids),
            ("evidence", item.evidence_ids),
            ("editor", item.editor_decision_ids),
            ("merge", [item.merge_decision_id]),
            ("supervisor", [item.supervisor_decision_id]),
            ("patch", [item.patch_id]),
        )
        for kind, values in links:
            unknown = sorted(set(values) - ids[kind])
            if unknown:
                errors.append(
                    f"patch {item.patch_id} has unknown {kind} links: "
                    + ", ".join(unknown)
                )
        if item.applied and item.applied_commit != branch.candidate_commit:
            errors.append(
                f"patch {item.patch_id} applied commit does not match branch"
            )
    provenance_patch_ids = {item.patch_id for item in provenance if item.applied}
    missing_applied = sorted(set(plan.accepted_patch_ids) - provenance_patch_ids)
    if missing_applied:
        errors.append(
            "accepted patches lack applied provenance: "
            + ", ".join(missing_applied)
        )
    return errors


def finalize_observability(
    *,
    run_id: str,
    ingestion_dir: str | Path,
    metrics_dir: str | Path,
    rules_dir: str | Path,
    selection_dir: str | Path,
    lane_dir: str | Path,
    governance_dir: str | Path,
    experiment_manifest_path: str | Path,
    execution_manifest_path: str | Path,
    budget_policy_path: str | Path,
    output_dir: str | Path,
    created_at: datetime | None = None,
) -> ObservabilityResult:
    """Validate and summarize one governed run without changing its decisions."""

    observation_time = created_at or datetime.now(UTC).replace(microsecond=0)
    if observation_time.tzinfo is None:
        raise ObservabilityError("created_at must include a timezone")
    output = Path(output_dir).resolve()
    if output.exists():
        raise ObservabilityError("output directory must not already exist")
    roots = [
        ("ingestion", Path(ingestion_dir).resolve()),
        ("metrics", Path(metrics_dir).resolve()),
        ("rules", Path(rules_dir).resolve()),
        ("selection", Path(selection_dir).resolve()),
        ("lane", Path(lane_dir).resolve()),
        ("governance", Path(governance_dir).resolve()),
    ]
    absent_roots = [label for label, root in roots if not root.is_dir()]
    if absent_roots:
        raise ObservabilityError(
            "missing stage directories: " + ", ".join(absent_roots)
        )
    experiment_path = Path(experiment_manifest_path).resolve()
    execution_path = Path(execution_manifest_path).resolve()
    experiment = read_json(experiment_path, ExperimentManifest)
    execution = read_json(execution_path, ExecutionManifest)
    policy = load_budget_policy(budget_policy_path)
    source_hashes = {
        "experiment_manifest.json": sha256_file(experiment_path),
        "execution_manifest.json": sha256_file(execution_path),
        "budget_policy.yaml": sha256_portable_file(budget_policy_path),
    }
    missing: list[str] = []
    invalid: list[str] = []
    from docspectra_capstone.derivation import (
        DerivationValidationError,
        validate_corpus_derivation,
        validate_finding_set,
        validate_metric_observation_set,
        validate_selection_set,
    )

    derivation_checks = [("corpus", validate_corpus_derivation, roots[0][1])]
    candidate_artifact = roots[3][1] / "improvement_candidates.jsonl"
    candidate_text = (
        candidate_artifact.read_text(encoding="utf-8")
        if candidate_artifact.is_file()
        else ""
    )
    frontier_identity_path = roots[4][1] / "frontier_direct_policy_identity.json"
    frontier_direct = frontier_identity_path.is_file()
    if frontier_direct:
        try:
            read_json(frontier_identity_path, FrontierDirectPolicyIdentity)
            source_hashes[
                f"{roots[4][1].name}/frontier_direct_policy_identity.json"
            ] = sha256_file(frontier_identity_path)
        except (OSError, ValueError) as error:
            invalid.append(f"frontier direct identity invalid: {error}")
    if not frontier_direct and (roots[1][1] / "metrics.jsonl").is_file():
        derivation_checks.append(
            ("metrics", validate_metric_observation_set, roots[1][1])
        )
    if not frontier_direct and (roots[2][1] / "signal_findings.jsonl").is_file():
        derivation_checks.append(("findings", validate_finding_set, roots[2][1]))
    if (
        not frontier_direct
        and (
        (roots[3][1] / "selection_set.json").is_file()
        or '"finding_set_id":"' in candidate_text
        )
    ):
        derivation_checks.append(
            ("selection", validate_selection_set, roots[3][1])
        )
    for label, validator, root in derivation_checks:
        try:
            validator(root)
        except (DerivationValidationError, OSError, ValueError) as error:
            invalid.append(f"{label} derivation invalid: {error}")

    required = {
        "audit_log.jsonl": AuditEvent,
        "trace_events.jsonl": TraceEvent,
        "signal_findings.jsonl": SignalFinding,
        "improvement_candidates.jsonl": _CANDIDATE_ADAPTER,
        "research_findings.jsonl": ResearchFinding,
        "evidence_index.jsonl": EvidenceRecord,
        "patch_proposals.jsonl": PatchProposal,
        "editor_decisions.jsonl": EditorDecision,
        "negotiation_outcomes.jsonl": NegotiationOutcome,
        "model_invocations.jsonl": ModelInvocation,
        "merge_decisions.jsonl": MergeDecisionArtifact,
        "supervisor_decisions.jsonl": SupervisorDecisionArtifact,
        "patch_provenance.jsonl": PatchProvenanceArtifact,
    }
    loaded: dict[str, list[Any]] = {
        filename: _read_required_jsonl(
            roots,
            filename,
            model_type,
            source_hashes=source_hashes,
            missing=missing,
        )
        for filename, model_type in required.items()
    }
    singleton_paths = {
        "corpus_snapshot.json": roots[0][1],
        "revision_plan.json": roots[-1][1],
        "candidate_branch_manifest.json": roots[-1][1],
    }
    for filename, root in singleton_paths.items():
        path = root / filename
        if not path.is_file():
            raise ObservabilityError(f"required artifact is missing: {path}")
        source_hashes[f"{root.name}/{filename}"] = sha256_file(path)
    snapshot = read_json(roots[0][1] / "corpus_snapshot.json", CorpusSnapshot)
    plan = read_json(roots[-1][1] / "revision_plan.json", RevisionPlanArtifact)
    branch = read_json(
        roots[-1][1] / "candidate_branch_manifest.json",
        CandidateBranchManifest,
    )
    validate_manifest_hash(branch)
    if experiment.corpus_snapshot_id != snapshot.snapshot_id:
        invalid.append("experiment manifest corpus snapshot does not match ingestion")
    source_identity_path = roots[0][1] / "source_identity.json"
    proof_claimed = any(
        value is not None
        for value in (
            snapshot.source_git_dag_manifest_hash,
            experiment.source_git_dag_manifest_hash,
            branch.source_git_dag_manifest_hash,
        )
    )
    if proof_claimed:
        if not source_identity_path.is_file():
            invalid.append("typed source/Git proof identity is missing")
        else:
            source_hashes[
                f"{roots[0][1].name}/source_identity.json"
            ] = sha256_file(source_identity_path)
            source_identity = read_json(
                source_identity_path, SourceSnapshotIdentity
            )
            try:
                validate_manifest_hash(source_identity)
                validate_source_git_bindings(
                    source_identity,
                    upstream_commit=experiment.upstream_source_commit,
                    upstream_tree=experiment.upstream_source_tree,
                    translated_commit=snapshot.translated_execution_commit,
                    translated_tree=snapshot.translated_execution_tree,
                    prepared_commit=branch.prepared_baseline_commit,
                    prepared_tree=branch.prepared_baseline_tree,
                    source_git_dag_manifest_hash=(
                        experiment.source_git_dag_manifest_hash
                    ),
                )
                if (
                    source_identity.manifest_hash
                    != experiment.source_identity_manifest_hash
                    or source_identity.manifest_hash
                    != snapshot.source_identity_manifest_hash
                    or source_identity.manifest_hash
                    != branch.source_identity_manifest_hash
                ):
                    raise ValueError(
                        "consumer source identity hashes do not match"
                    )
                assert branch.candidate_identity is not None
                assert branch.prepared_baseline_commit is not None
                assert branch.prepared_baseline_tree is not None
                assert branch.candidate_parent_commit is not None
                assert branch.source_git_dag_manifest_hash is not None
                assert branch.candidate_identity_dag is not None
                assert branch.candidate_identity_dag_manifest_hash is not None
                validate_candidate_source_proof(
                    source_identity,
                    condition_execution_id=branch.run_id,
                    candidate_identity=branch.candidate_identity,
                    prepared_baseline_commit=branch.prepared_baseline_commit,
                    prepared_baseline_tree=branch.prepared_baseline_tree,
                    candidate_parent_commit=branch.candidate_parent_commit,
                    candidate_commit=branch.candidate_commit,
                    candidate_tree=branch.candidate_tree,
                    source_git_dag_manifest_hash=(
                        branch.source_git_dag_manifest_hash
                    ),
                    candidate_identity_dag=branch.candidate_identity_dag,
                    candidate_identity_dag_manifest_hash=(
                        branch.candidate_identity_dag_manifest_hash
                    ),
                )
            except Exception as error:
                invalid.append(f"source/Git provenance is invalid: {error}")
    elif snapshot.git_commit != experiment.source_git_commit:
        invalid.append("experiment manifest source commit does not match ingestion")

    dedupe_fields = {
        "audit_log.jsonl": "audit_event_id",
        "trace_events.jsonl": "trace_event_id",
        "signal_findings.jsonl": "finding_id",
        "improvement_candidates.jsonl": "candidate_id",
        "research_findings.jsonl": "research_id",
        "evidence_index.jsonl": "evidence_id",
        "patch_proposals.jsonl": "patch_id",
        "editor_decisions.jsonl": "editor_decision_id",
        "negotiation_outcomes.jsonl": "negotiation_id",
        "merge_decisions.jsonl": "merge_decision_id",
        "supervisor_decisions.jsonl": "supervisor_decision_id",
        "patch_provenance.jsonl": "provenance_id",
    }
    deduplicated_counts: dict[str, int] = {}
    for filename, id_field in dedupe_fields.items():
        records, count, conflicts = _deduplicate(
            loaded[filename],
            id_field=id_field,
        )
        loaded[filename] = records
        deduplicated_counts[filename] = count
        invalid.extend(conflicts)
    invocation_records, _, invocation_conflicts = _deduplicate(
        loaded["model_invocations.jsonl"],
        id_field="invocation_id",
    )
    invalid.extend(invocation_conflicts)
    call_set: ConditionCallSetManifest | None = None
    completed_bindings: list[CompletedCallBinding] = []
    call_set_path = roots[4][1] / "condition_call_set_manifest.json"
    binding_path = roots[4][1] / "completed_call_bindings.jsonl"
    if call_set_path.is_file():
        call_set = read_json(call_set_path, ConditionCallSetManifest)
        source_hashes[
            f"{roots[4][1].name}/condition_call_set_manifest.json"
        ] = sha256_file(call_set_path)
        if binding_path.is_file():
            completed_bindings = read_jsonl(
                binding_path, CompletedCallBinding
            )
            source_hashes[
                f"{roots[4][1].name}/completed_call_bindings.jsonl"
            ] = sha256_file(binding_path)
        if sorted(item.binding_hash for item in completed_bindings) != (
            call_set.completed_call_binding_hashes
        ):
            invalid.append(
                "condition call-set binding inventory differs from retained bindings"
            )
        if (
            call_set.condition_execution_id != run_id
            or call_set.condition_id != experiment.condition_id
            or experiment.experiment_id
            != f"{call_set.experiment_id}-{call_set.condition_id}"
        ):
            invalid.append(
                "condition call-set context differs from execution manifest"
            )
        raw_invocations: list[ModelInvocation] = []
        for binding in completed_bindings:
            candidates = list(
                (roots[4][1] / "model_calls").glob(
                    f"*/model_invocations.jsonl"
                )
            )
            matches: list[ModelInvocation] = []
            for candidate in candidates:
                for item in read_jsonl(candidate, ModelInvocation):
                    if item.invocation_id == binding.model_invocation_id:
                        matches.append(item)
            if (
                len(matches) != 1
                or sha256_json(matches[0]) != binding.model_invocation_hash
            ):
                invalid.append(
                    "completed-call invocation differs from retained raw invocation"
                )
            else:
                raw_invocations.append(matches[0])
        if len(raw_invocations) == len(completed_bindings):
            invocation_records = raw_invocations
    normalization_path = roots[4][1] / "patch_whitespace_normalization.jsonl"
    normalization_audits: list[PatchWhitespaceNormalizationAudit] = []
    # S050: the lane's revision audits (original -> revised patch identity).
    revision_audit_path = roots[4][1] / "patch_revision_audits.jsonl"
    revision_audits: list[PatchRevisionAudit] = (
        read_jsonl(revision_audit_path, PatchRevisionAudit) if revision_audit_path.is_file() else []
    )
    if normalization_path.is_file():
        source_hashes[
            f"{roots[4][1].name}/patch_whitespace_normalization.jsonl"
        ] = sha256_file(normalization_path)
        normalization_audits = read_jsonl(
            normalization_path,
            PatchWhitespaceNormalizationAudit,
        )
        normalization_audits, normalization_deduplicated, conflicts = _deduplicate(
            normalization_audits,
            id_field="normalization_id",
        )
        deduplicated_counts["patch_whitespace_normalization.jsonl"] = (
            normalization_deduplicated
        )
        invalid.extend(conflicts)
    if (
        execution.inference_parameters.get("backend")
        == InferenceBackendId.OLLAMA.value
    ):
        observed = execution.observed_model_identity
        observed_post = execution.observed_model_identity_post
        if observed is None or observed_post is None:
            invalid.append(
                "Ollama condition observability lacks admitted observed identity"
            )
        else:
            admitted = [
                item
                for item in invocation_records
                if item.model_provider == InferenceBackendId.OLLAMA.value
                and (
                    call_set is not None
                    or item.agent_role in {"author", "frontier_direct_author"}
                )
            ]
            # S051a: a governed condition with zero completed calls (an exact
            # zero-call set: every candidate terminal at preparation or its
            # call retired) has no admitted invocation and no call-set
            # identity of its own; the execution's observed identity is the
            # block's, admitted by the workflow and re-observed at closeout.
            zero_call_set = (
                call_set is not None
                and call_set.expected_request_count == 0
                and call_set.semantics is ConditionCallSemantics.GOVERNED_AUTHOR
            )
            if not admitted and not zero_call_set:
                invalid.append(
                    "Ollama condition observability has no admitted model invocation"
                )
            elif any(
                item.observed_model_identity_hash != observed.identity_hash
                or item.observed_model_digest != observed.model_digest
                for item in admitted
            ):
                invalid.append(
                    "model invocation identity differs from condition execution evidence"
                )
            if observed.identity_hash != observed_post.identity_hash:
                invalid.append(
                    "condition observed identity changed before observability admission"
                )
            if call_set is None:
                invalid.append(
                    "Ollama condition observability lacks an exact condition call-set"
                )
            elif zero_call_set:
                if admitted or call_set.condition_model_invocation_ids:
                    invalid.append(
                        "a zero-call condition call-set cannot carry model invocations"
                    )
            elif (
                call_set.observed_model_identity_hash != observed.identity_hash
                or call_set.observed_model_digest != observed.model_digest
                or len(admitted) != call_set.expected_request_count
                or sorted(item.invocation_id for item in admitted)
                != call_set.condition_model_invocation_ids
            ):
                invalid.append(
                    "condition call-set identity or invocation inventory differs "
                    "from observed execution"
                )
            guided_author_invocations = (
                admitted
                if call_set is not None
                and call_set.semantics is ConditionCallSemantics.GOVERNED_AUTHOR
                else [
                    item for item in admitted if item.agent_role == "author"
                ]
            )
            if guided_author_invocations:
                patches_by_id = {
                    item.patch_id: item
                    for item in loaded["patch_proposals.jsonl"]
                }
                # S050: a v2 revision replaces the proposal under a new
                # identity; the audit names the original and the lane's
                # revision audits carry the final diff hash of the chain.
                revised_by_prior = {
                    item.prior_patch_id: item for item in revision_audits
                }

                def final_of(patch_id: str) -> tuple[str, str | None]:
                    seen: set[str] = set()
                    diff_hash = None
                    while patch_id in revised_by_prior and patch_id not in seen:
                        seen.add(patch_id)
                        link = revised_by_prior[patch_id]
                        patch_id, diff_hash = link.revised_patch_id, link.revised_diff_hash
                    return patch_id, diff_hash

                audits_by_patch = {
                    final_of(item.patch_id)[0]: item for item in normalization_audits
                }
                if set(audits_by_patch) != set(patches_by_id):
                    invalid.append(
                        "guided Ollama patch normalization audits do not cover proposals"
                    )
                for patch_id, audit in audits_by_patch.items():
                    patch = patches_by_id.get(patch_id)
                    if patch is None:
                        continue
                    if audit.candidate_id != patch.candidate_id:
                        invalid.append(
                            "patch normalization audit candidate differs from proposal"
                        )
                    if audit.observed_model_identity_hash != observed.identity_hash:
                        invalid.append(
                            "patch normalization audit identity differs from execution"
                        )
                    expected_diff_hash = final_of(audit.patch_id)[1] or audit.normalized_diff_hash
                    if expected_diff_hash != hashlib.sha256(
                        patch.unified_diff.encode("utf-8")
                    ).hexdigest():
                        invalid.append(
                            "patch normalization audit diff differs from proposal"
                        )
    task_attempts, attempt_errors = _task_attempts(
        invocation_records
        if call_set is not None
        else loaded["model_invocations.jsonl"],
        policy,
    )
    invalid.extend(attempt_errors)

    (
        admitted_invocations,
        token_usage,
        budget_decisions,
        _,
        cost_summary,
    ) = admit_model_invocations(invocation_records, policy)
    if cost_summary.budget_exhausted:
        invalid.append(
            "one or more completed model invocations exceed the declared budget"
        )

    invalid.extend(
        _lineage_errors(
            experiment=experiment,
            branch=branch,
            findings=loaded["signal_findings.jsonl"],
            candidates=loaded["improvement_candidates.jsonl"],
            research=loaded["research_findings.jsonl"],
            evidence=loaded["evidence_index.jsonl"],
            patches=loaded["patch_proposals.jsonl"],
            editors=loaded["editor_decisions.jsonl"],
            negotiations=loaded["negotiation_outcomes.jsonl"],
            merges=loaded["merge_decisions.jsonl"],
            supervisors=loaded["supervisor_decisions.jsonl"],
            plan=plan,
            provenance=loaded["patch_provenance.jsonl"],
        )
    )

    source_traces: list[TraceEvent] = loaded["trace_events.jsonl"]
    trace_id, run_traces = _cross_stage_trace(
        run_id=run_id,
        experiment=experiment,
        execution=execution,
        created_at=observation_time,
        source_trace_ids=sorted({item.trace_id for item in source_traces}),
    )
    capabilities = [
        CapabilityDecisionRecord(
            capability_decision_id=stable_id(
                "capability_decision",
                {
                    "execution_id": execution.execution_id,
                    "capability": capability,
                    "status": status.value,
                },
            ),
            execution_id=execution.execution_id,
            capability=capability,
            status=status,
            required=True,
            admitted=status.value == "available",
            reason=(
                "resolved capability is available"
                if status.value == "available"
                else "resolved capability is not available"
            ),
            created_at=observation_time,
        )
        for capability, status in sorted(execution.resolved_capabilities.items())
    ]
    if any(not item.admitted for item in capabilities):
        invalid.append("execution manifest contains unavailable capabilities")

    redacted_experiment, experiment_redactions = redact_sensitive(
        experiment,
        path="experiment_manifest",
    )
    redacted_execution, execution_redactions = redact_sensitive(
        execution,
        path="execution_manifest",
    )
    redacted_invocations_payload, invocation_redactions = redact_sensitive(
        [item.model_dump(mode="python") for item in admitted_invocations],
        path="model_invocations",
    )
    redacted_invocations = [
        ModelInvocation.model_validate(item)
        for item in redacted_invocations_payload
    ]
    redacted_fields = sorted(
        set(
            experiment_redactions
            + execution_redactions
            + invocation_redactions
        )
    )
    policies = [
        PolicyDecision(
            policy_decision_id=stable_id(
                "policy_decision",
                {
                    "run_id": run_id,
                    "action": "redact_sensitive_fields",
                    "count": len(redacted_fields),
                },
            ),
            session_id=run_id,
            actor=OBSERVABILITY_ENGINE_VERSION,
            action="redact_sensitive_fields",
            resource="persisted_observability_artifacts",
            decision=PolicyDecisionType.ALLOW,
            reason=f"redacted {len(redacted_fields)} sensitive fields",
            created_at=observation_time,
        ),
        PolicyDecision(
            policy_decision_id=stable_id(
                "policy_decision",
                {
                    "run_id": run_id,
                    "action": "validate_manifest_linkage",
                    "valid": not invalid and not missing,
                },
            ),
            session_id=run_id,
            actor=OBSERVABILITY_ENGINE_VERSION,
            action="validate_manifest_linkage",
            resource=experiment.experiment_id,
            decision=(
                PolicyDecisionType.ALLOW
                if not invalid and not missing
                else PolicyDecisionType.DENY
            ),
            reason=(
                "all scientific and execution records are linked"
                if not invalid and not missing
                else "missing or inconsistent scientific records"
            ),
            created_at=observation_time,
        ),
    ]
    audits: list[AuditEvent] = loaded["audit_log.jsonl"]
    audits.append(
        AuditEvent(
            audit_event_id=stable_id(
                "audit_event",
                {
                    "run_id": run_id,
                    "trace_id": trace_id,
                    "action": "finalize_observability",
                },
            ),
            session_id=run_id,
            trace_id=trace_id,
            actor=OBSERVABILITY_ENGINE_VERSION,
            action="finalize_observability",
            resource=experiment.experiment_id,
            result="completed" if not invalid and not missing else "invalid",
            timestamp=observation_time,
            metadata={
                "budget_policy_id": policy.policy_id,
                "deduplicated_record_counts": deduplicated_counts,
            },
        )
    )
    audits, _, audit_conflicts = _deduplicate(
        audits,
        id_field="audit_event_id",
    )
    invalid.extend(audit_conflicts)

    experiment_hash = sha256_json(experiment)
    execution_hash = sha256_json(execution)
    validity = (
        RunValidity.INVALID
        if invalid or missing
        else RunValidity.VALID
    )
    status_value = (
        RunStatus.FAILED if validity == RunValidity.INVALID else RunStatus.COMPLETED
    )
    record_counts = {
        "audit_events": len(audits),
        "trace_events": len(run_traces),
        "source_trace_events": len(source_traces),
        "model_invocations": len(redacted_invocations),
        "token_usage": len(token_usage),
        "budget_decisions": len(budget_decisions),
        "policy_decisions": len(policies),
        "capability_decisions": len(capabilities),
        "task_attempts": len(task_attempts),
        "patch_provenance": len(loaded["patch_provenance.jsonl"]),
        "patch_whitespace_normalization": len(normalization_audits),
    }
    status = RunStatusSummary(
        run_id=run_id,
        experiment_id=experiment.experiment_id,
        execution_id=execution.execution_id,
        trace_id=trace_id,
        validity=validity,
        status=status_value,
        record_counts=record_counts,
        missing_records=sorted(set(missing)),
        invalid_reasons=sorted(set(invalid)),
        redacted_fields=redacted_fields,
        budget_exhausted=cost_summary.budget_exhausted,
        experiment_manifest_hash=experiment_hash,
        execution_manifest_hash=execution_hash,
        candidate_branch_manifest_hash=branch.manifest_hash,
        condition_call_set_manifest_hash=(
            call_set.manifest_hash if call_set is not None else None
        ),
        created_at=observation_time,
        metadata={"observability_engine_version": OBSERVABILITY_ENGINE_VERSION},
    )

    output.mkdir(parents=True)
    write_json(output / "experiment_manifest.json", redacted_experiment)
    write_json(output / "execution_manifest.json", redacted_execution)
    write_jsonl(output / "audit_log.jsonl", audits)
    write_jsonl(output / "trace_events.jsonl", run_traces)
    write_jsonl(output / "model_invocations.jsonl", redacted_invocations)
    if normalization_path.is_file():
        write_jsonl(
            output / "patch_whitespace_normalization.jsonl",
            normalization_audits,
        )
    write_jsonl(output / "token_usage.jsonl", token_usage)
    write_jsonl(output / "budget_decisions.jsonl", budget_decisions)
    write_jsonl(output / "policy_decisions.jsonl", policies)
    write_jsonl(output / "capability_decisions.jsonl", capabilities)
    write_jsonl(output / "task_attempts.jsonl", task_attempts)
    write_json(output / "cost_summary.json", cost_summary)
    write_json(output / "run_status_summary.json", status)
    if call_set is not None:
        write_json(output / "condition_call_set_manifest.json", call_set)
        write_jsonl(output / "completed_call_bindings.jsonl", completed_bindings)
    output_artifacts = [
        "experiment_manifest.json",
        "execution_manifest.json",
        "audit_log.jsonl",
        "trace_events.jsonl",
        "model_invocations.jsonl",
        "token_usage.jsonl",
        "budget_decisions.jsonl",
        "policy_decisions.jsonl",
        "capability_decisions.jsonl",
        "task_attempts.jsonl",
        "cost_summary.json",
        "run_status_summary.json",
    ]
    if call_set is not None:
        output_artifacts.extend(
            [
                "condition_call_set_manifest.json",
                "completed_call_bindings.jsonl",
            ]
        )
    manifest_payload = finalize_manifest(
        {
            "schema_version": "docspectra.observability_manifest.v1",
            "run_id": run_id,
            "experiment_id": experiment.experiment_id,
            "execution_id": execution.execution_id,
            "trace_id": trace_id,
            "source_artifact_hashes": dict(sorted(source_hashes.items())),
            "output_artifact_hashes": {
                name: sha256_file(output / name) for name in output_artifacts
            },
            "policy_id": policy.policy_id,
            "policy_version": policy.policy_version,
            "condition_call_set_manifest_hash": (
                call_set.manifest_hash if call_set is not None else None
            ),
            "created_at": observation_time,
            "metadata": {},
        }
    )
    manifest = ObservabilityManifest.model_validate(manifest_payload)
    write_json(output / "observability_manifest.json", manifest)
    return ObservabilityResult(
        status=status,
        cost=cost_summary,
        manifest=manifest,
        output_dir=output,
    )
