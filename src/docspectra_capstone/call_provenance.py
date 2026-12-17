"""Fail-closed compiler for observed-model request and condition call provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from docspectra_capstone.artifacts import (
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_id,
    write_json,
    write_jsonl,
)
from docspectra_capstone.contracts import (
    AuthorTransformationManifest,
    BudgetDecision,
    CompletedCallBinding,
    ConditionCallSemantics,
    ConditionCallSetManifest,
    DeclaredModelIdentity,
    ExecutionManifest,
    HistoricalCallProvenanceClassification,
    InferenceResponse,
    ModelInvocation,
    PatchProposal,
    PatchRevisionAudit,
    PatchWhitespaceNormalizationAudit,
    RequestExecutionJournal,
    RequestJournalState,
    WorkflowCheckpoint,
    WorkflowStepStatus,
)
from docspectra_capstone.contracts.core import BudgetDecisionType


class CallProvenanceError(ValueError):
    """Raised when one request or condition cannot be admitted exactly."""


def _only(path: Path, model_type: type, label: str):
    records = read_jsonl(path, model_type)
    if len(records) != 1:
        raise CallProvenanceError(f"{label} requires exactly one record")
    return records[0]


def build_completed_call_binding(
    call_dir: str | Path,
    *,
    experiment_id: str,
    block_id: str,
    seed: int,
    condition_id: str,
    condition_execution_id: str,
    transformation: AuthorTransformationManifest | None = None,
    normalization_audit: PatchWhitespaceNormalizationAudit | None = None,
) -> CompletedCallBinding:
    """Bind one completed journal to exact observed and retained artifacts."""

    root = Path(call_dir).resolve()
    required = (
        "declared_model_identity.json",
        "execution_journal.json",
        "execution_manifest.json",
        "inference_response.json",
        "model_invocations.jsonl",
        "observed_model_identity.json",
        "observed_model_identity_post.json",
        "response_received.json",
    )
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise CallProvenanceError(
            "completed call is missing required artifacts: " + ", ".join(missing)
        )
    journal = read_json(root / "execution_journal.json", RequestExecutionJournal)
    final = journal.transitions[-1]
    if final.state is not RequestJournalState.COMPLETED:
        raise CallProvenanceError(
            f"request journal is not completed: {final.state.value}"
        )
    request = journal.request_identity
    if (
        request.condition_id != condition_id
        or request.candidate_id
        not in (
            transformation.candidate_id if transformation is not None else request.candidate_id,
        )
    ):
        raise CallProvenanceError("request identity differs from condition call")
    if transformation is not None:
        expected_context = (
            transformation.experiment_id,
            transformation.block_id,
            transformation.seed,
            transformation.condition_id,
            transformation.condition_execution_id,
            transformation.request_id,
            transformation.candidate_id,
        )
        observed_context = (
            experiment_id,
            block_id,
            seed,
            condition_id,
            condition_execution_id,
            request.request_id,
            request.candidate_id,
        )
        if observed_context != expected_context:
            raise CallProvenanceError(
                "author transformation differs from completed request context"
            )
        if normalization_audit is None:
            raise CallProvenanceError(
                "guided completed call is missing normalization audit"
            )
        if (
            normalization_audit.patch_id != transformation.patch_id
            or normalization_audit.candidate_id != transformation.candidate_id
        ):
            raise CallProvenanceError(
                "normalization audit differs from transformation proposal"
            )
    declared = read_json(
        root / "declared_model_identity.json", DeclaredModelIdentity
    )
    execution = read_json(root / "execution_manifest.json", ExecutionManifest)
    observed = execution.observed_model_identity
    observed_post = execution.observed_model_identity_post
    if observed is None or observed_post is None:
        raise CallProvenanceError("completed call lacks observed pre/post identity")
    observed_artifact = read_json(
        root / "observed_model_identity.json", type(observed)
    )
    observed_post_artifact = read_json(
        root / "observed_model_identity_post.json", type(observed_post)
    )
    if (
        request.experiment_id != experiment_id
        or request.block_id != block_id
        or request.seed != seed
        or request.condition_execution_id != condition_execution_id
        or
        execution.declared_model_identity != declared
        or observed_artifact != observed
        or observed_post_artifact != observed_post
        or request.declared_model_claim_hash != declared.claim_hash
        or request.observed_model_record_hash != observed.record_hash
        or
        observed.identity_hash != observed_post.identity_hash
        or observed.model_digest != observed_post.model_digest
        or request.observed_model_identity_hash != observed.identity_hash
    ):
        raise CallProvenanceError("completed call observed identity was replaced")
    raw = read_json(root / "response_received.json", InferenceResponse)
    response = read_json(root / "inference_response.json", InferenceResponse)
    if raw != response or raw.request_id != request.request_id:
        raise CallProvenanceError("retained response differs from completed request")
    if (
        raw.observed_model_identity_hash != observed.identity_hash
        or raw.observed_model_digest != observed.model_digest
    ):
        raise CallProvenanceError("retained response observed identity differs")
    invocation = _only(
        root / "model_invocations.jsonl", ModelInvocation, "completed call invocation"
    )
    if (
        invocation.observed_model_identity_hash != observed.identity_hash
        or invocation.observed_model_digest != observed.model_digest
        or invocation.metadata.get("request_identity_hash") != request.identity_hash
    ):
        raise CallProvenanceError("completed invocation differs from request evidence")
    decisions = read_jsonl(root / "budget_decisions.jsonl", BudgetDecision)
    if len(decisions) != 1 or decisions[0].decision is not BudgetDecisionType.ALLOW:
        raise CallProvenanceError(
            "completed call requires exactly one admitted budget charge"
        )
    values = {
        "schema_version": "docspectra.completed_call_binding.v1",
        "binding_id": stable_id(
            "completed_call_binding",
            {
                "request_identity_hash": request.identity_hash,
                "completed_journal_hash": journal.manifest_hash,
            },
        ),
        "experiment_id": experiment_id,
        "block_id": block_id,
        "seed": seed,
        "condition_id": condition_id,
        "condition_execution_id": condition_execution_id,
        "request_id": request.request_id,
        "candidate_id": request.candidate_id,
        "role": request.role,
        "request_identity_hash": request.identity_hash,
        "declared_model_claim_hash": declared.claim_hash,
        "observed_model_identity_hash": observed.identity_hash,
        "observed_model_digest": observed.model_digest,
        "observed_pre_record_hash": observed.record_hash,
        "observed_post_record_hash": observed_post.record_hash,
        "journal_id": journal.journal_id,
        "completed_journal_hash": journal.manifest_hash,
        "terminal_transition_hash": final.transition_hash,
        "raw_response_artifact_hash": sha256_file(root / "response_received.json"),
        "response_output_hash": raw.output_hash,
        "inference_response_artifact_hash": sha256_file(
            root / "inference_response.json"
        ),
        "execution_manifest_artifact_hash": sha256_file(
            root / "execution_manifest.json"
        ),
        "model_invocation_id": invocation.invocation_id,
        "model_invocation_hash": sha256_json(invocation),
        "author_transformation_manifest_hash": (
            transformation.manifest_hash if transformation is not None else None
        ),
        "patch_id": transformation.patch_id if transformation is not None else None,
        "patch_hash": (
            transformation.patch_hash if transformation is not None else None
        ),
        "normalization_audit_hash": (
            normalization_audit.audit_hash
            if normalization_audit is not None
            else None
        ),
        "input_tokens": raw.input_tokens,
        "output_tokens": raw.output_tokens,
        "total_tokens": raw.input_tokens + raw.output_tokens,
        "runtime_ms": raw.latency_ms,
        "terminal_status": "completed",
    }
    return CompletedCallBinding(**values, binding_hash=sha256_json(values))


def compile_condition_call_set(
    *,
    lane_dir: str | Path | None,
    output_path: str | Path,
    experiment_id: str,
    block_id: str,
    seed: int,
    condition_id: str,
    condition_execution_id: str,
    semantics: ConditionCallSemantics,
    eligible_candidate_ids: Iterable[str],
) -> ConditionCallSetManifest:
    """Compile one exact call source and reject every missing or extra projection."""

    eligible_values = list(eligible_candidate_ids)
    eligible_candidates = sorted(set(eligible_values))
    if len(eligible_candidates) != len(eligible_values):
        raise CallProvenanceError("eligible candidate inventory contains duplicates")
    if semantics is ConditionCallSemantics.BASELINE_NO_MODEL:
        if lane_dir is not None or eligible_candidates:
            raise CallProvenanceError("baseline compilation requires no lane or candidates")
        values = {
            "schema_version": "docspectra.condition_call_set_manifest.v1",
            "call_set_id": stable_id(
                "condition_call_set",
                {
                    "condition_execution_id": condition_execution_id,
                    "expected_requests": [],
                },
            ),
            "experiment_id": experiment_id,
            "block_id": block_id,
            "seed": seed,
            "condition_id": condition_id,
            "condition_execution_id": condition_execution_id,
            "semantics": semantics,
            "expected_candidate_ids": [],
            "expected_request_ids": [],
            "expected_request_count": 0,
            "completed_call_binding_hashes": [],
            "completed_journal_hashes": [],
            "request_identity_hashes": [],
            "proposal_ids": [],
            "normalization_audit_hashes": [],
            "author_transformation_manifest_hashes": [],
            "condition_model_invocation_ids": [],
            "observed_model_identity_hash": None,
            "observed_model_digest": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "runtime_ms": 0.0,
            "budget_charge_count": 0,
            "completed_count": 0,
            "failed_count": 0,
            "incomplete_count": 0,
        }
        manifest = ConditionCallSetManifest(
            **values, manifest_hash=sha256_json(values)
        )
        write_json(output_path, manifest)
        return manifest

    if lane_dir is None:
        raise CallProvenanceError("governed call-set compilation requires a lane")
    lane = Path(lane_dir).resolve()
    call_root = lane / "model_calls"
    transformation_path = lane / "author_transformations.jsonl"
    audit_path = lane / "patch_whitespace_normalization.jsonl"
    if semantics is ConditionCallSemantics.FRONTIER_DIRECT and (
        transformation_path.is_file() or audit_path.is_file()
    ):
        raise CallProvenanceError(
            "Frontier Direct cannot claim guided transformation projections"
        )
    transformations = (
        read_jsonl(transformation_path, AuthorTransformationManifest)
        if transformation_path.is_file()
        else []
    )
    audits = (
        read_jsonl(
            audit_path,
            PatchWhitespaceNormalizationAudit,
        )
        if audit_path.is_file()
        else []
    )
    proposals = read_jsonl(lane / "patch_proposals.jsonl", PatchProposal)
    # S050: a v2 revision replaces the proposal under a new patch identity;
    # the author transformation names the original. The lane's revision
    # audits map original ids to final ids so the accounting stays bijective.
    revision_path = lane / "patch_revision_audits.jsonl"
    revised_by_prior = {
        item.prior_patch_id: item.revised_patch_id
        for item in (read_jsonl(revision_path, PatchRevisionAudit) if revision_path.is_file() else [])
    }

    def final_patch_id(patch_id: str) -> str:
        seen: set[str] = set()
        while patch_id in revised_by_prior and patch_id not in seen:
            seen.add(patch_id)
            patch_id = revised_by_prior[patch_id]
        return patch_id

    if semantics is ConditionCallSemantics.GOVERNED_AUTHOR:
        proposal_candidates = [item.candidate_id for item in proposals]
        expected_candidates = sorted(set(proposal_candidates))
        if len(expected_candidates) != len(proposal_candidates):
            raise CallProvenanceError("duplicate proposal candidate ownership")
        unexpected_candidates = sorted(
            set(expected_candidates).difference(eligible_candidates)
        )
        if unexpected_candidates:
            raise CallProvenanceError(
                "proposal candidates fall outside the eligible condition inventory: "
                + ", ".join(unexpected_candidates)
            )
    else:
        expected_candidates = eligible_candidates
        if expected_candidates != ["direct_task_bundle"]:
            raise CallProvenanceError(
                "Frontier Direct requires the exact direct_task_bundle call owner"
            )
        proposal_ids = [item.patch_id for item in proposals]
        if len(set(proposal_ids)) != len(proposal_ids):
            raise CallProvenanceError("duplicate Frontier Direct proposal patch identity")
        proposal_candidates = [item.candidate_id for item in proposals]
        if len(set(proposal_candidates)) != len(proposal_candidates):
            raise CallProvenanceError(
                "duplicate Frontier Direct proposal candidate ownership"
            )
    journal_paths = sorted(call_root.glob("*/execution_journal.json"))
    if len(journal_paths) != len(expected_candidates):
        raise CallProvenanceError(
            "expected request count differs from completed journal inventory"
        )
    aggregate = read_jsonl(lane / "model_invocations.jsonl", ModelInvocation)
    role = (
        "author"
        if semantics is ConditionCallSemantics.GOVERNED_AUTHOR
        else "frontier_direct_author"
    )
    aggregate = [item for item in aggregate if item.agent_role == role]
    if len(aggregate) != len(expected_candidates):
        raise CallProvenanceError(
            "condition aggregate invocation inventory is missing, extra, or duplicated"
        )
    transformation_by_request = {item.request_id: item for item in transformations}
    if len(transformation_by_request) != len(transformations):
        raise CallProvenanceError("duplicate author transformation request")
    audit_by_patch = {item.patch_id: item for item in audits}
    if len(audit_by_patch) != len(audits):
        raise CallProvenanceError("duplicate proposal normalization audit")
    bindings: list[CompletedCallBinding] = []
    for journal_path in journal_paths:
        journal = read_json(journal_path, RequestExecutionJournal)
        transformation = transformation_by_request.get(
            journal.request_identity.request_id
        )
        audit = (
            audit_by_patch.get(transformation.patch_id)
            if transformation is not None
            else None
        )
        bindings.append(
            build_completed_call_binding(
                journal_path.parent,
                experiment_id=experiment_id,
                block_id=block_id,
                seed=seed,
                condition_id=condition_id,
                condition_execution_id=condition_execution_id,
                transformation=transformation,
                normalization_audit=audit,
            )
        )
    bindings.sort(key=lambda item: item.request_id)
    if sorted(item.candidate_id for item in bindings) != expected_candidates:
        raise CallProvenanceError(
            "completed-call candidates differ from the declared condition plan"
        )
    if any(item.role != role for item in bindings):
        raise CallProvenanceError("completed call role differs from condition semantics")
    binding_requests = {item.request_id for item in bindings}
    if semantics is ConditionCallSemantics.GOVERNED_AUTHOR:
        if (
            len(transformations) != len(bindings)
            or len(audits) != len(bindings)
            or sorted(final_patch_id(item.patch_id) for item in transformations)
            != sorted(item.patch_id for item in proposals)
        ):
            raise CallProvenanceError(
                "guided request/journal/call/proposal/audit accounting is not bijective"
            )
    else:
        if transformations or audits:
            raise CallProvenanceError(
                "Frontier Direct cannot claim guided transformation projections"
            )
        if len(binding_requests) != 1:
            raise CallProvenanceError(
                "Frontier Direct requires exactly one completed request identity"
            )
        direct_request_id = next(iter(binding_requests))
        for proposal in proposals:
            proposal_request_id = proposal.metadata.get("direct_request_id")
            if not isinstance(proposal_request_id, str) or not proposal_request_id:
                raise CallProvenanceError(
                    "Frontier Direct proposal lacks direct request ownership"
                )
            if proposal_request_id != direct_request_id:
                raise CallProvenanceError(
                    "Frontier Direct proposal request ownership differs from the "
                    "completed request"
                )
    aggregate_requests = {
        str(item.metadata.get("scientific_request_id") or item.metadata.get("task_key"))
        for item in aggregate
    }
    if aggregate_requests != binding_requests:
        raise CallProvenanceError(
            "condition aggregate invocations differ from completed request set"
        )
    identity_hashes = {item.observed_model_identity_hash for item in bindings}
    digests = {item.observed_model_digest for item in bindings}
    # S051a: a governed condition whose every candidate terminated at
    # preparation or was rejected (its calls retired under
    # ``rejected_model_calls``) has zero completed calls -- a valid,
    # journaled outcome (a corpus-frame control lands there); its call set
    # carries no observed identity and the workflow admits the block's.
    if len(identity_hashes) > 1 or len(digests) > 1:
        raise CallProvenanceError(
            "condition calls do not share one observed model identity"
        )
    binding_path = Path(output_path).resolve().with_name(
        "completed_call_bindings.jsonl"
    )
    write_jsonl(binding_path, bindings)
    values = {
        "schema_version": "docspectra.condition_call_set_manifest.v1",
        "call_set_id": stable_id(
            "condition_call_set",
            {
                "condition_execution_id": condition_execution_id,
                "binding_hashes": sorted(item.binding_hash for item in bindings),
            },
        ),
        "experiment_id": experiment_id,
        "block_id": block_id,
        "seed": seed,
        "condition_id": condition_id,
        "condition_execution_id": condition_execution_id,
        "semantics": semantics,
        "expected_candidate_ids": expected_candidates,
        "expected_request_ids": sorted(binding_requests),
        "expected_request_count": len(expected_candidates),
        "completed_call_binding_hashes": sorted(
            item.binding_hash for item in bindings
        ),
        "completed_journal_hashes": sorted(
            item.completed_journal_hash for item in bindings
        ),
        "request_identity_hashes": sorted(
            item.request_identity_hash for item in bindings
        ),
        "proposal_ids": sorted(item.patch_id for item in proposals),
        "normalization_audit_hashes": sorted(
            item.audit_hash for item in audits
        ),
        "author_transformation_manifest_hashes": sorted(
            item.manifest_hash for item in transformations
        ),
        "condition_model_invocation_ids": sorted(
            item.model_invocation_id for item in bindings
        ),
        "observed_model_identity_hash": next(iter(identity_hashes), None),
        "observed_model_digest": next(iter(digests), None),
        "input_tokens": sum(item.input_tokens for item in bindings),
        "output_tokens": sum(item.output_tokens for item in bindings),
        "total_tokens": sum(item.total_tokens for item in bindings),
        "runtime_ms": sum(item.runtime_ms for item in bindings),
        "budget_charge_count": len(bindings),
        "completed_count": len(bindings),
        "failed_count": 0,
        "incomplete_count": 0,
    }
    manifest = ConditionCallSetManifest(
        **values, manifest_hash=sha256_json(values)
    )
    write_json(output_path, manifest)
    return manifest


def classify_historical_call_provenance(
    root: str | Path,
    *,
    source_label: str,
) -> HistoricalCallProvenanceClassification:
    """Classify retained legacy evidence read-only without dedupe repair."""

    source = Path(root).resolve()
    journals = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(source.rglob("execution_journal.json"))
    ]
    completed = sum(
        item.get("transitions", [{}])[-1].get("state") == "completed"
        for item in journals
    )
    projections = 0
    for path in sorted(source.rglob("model_invocations.jsonl")):
        if "model_calls" not in path.parts and path.parent.name != "inference":
            projections += len(read_jsonl(path, ModelInvocation))
    terminal_status = "legacy_unjournaled_failure"
    checkpoints = sorted(source.rglob("workflow_checkpoint.json"))
    if checkpoints:
        checkpoint = read_json(checkpoints[0], WorkflowCheckpoint)
        if any(item.status is WorkflowStepStatus.FAILED for item in checkpoint.steps):
            terminal_status = "failed"
        elif (checkpoints[0].parent / "workflow_conformance_manifest.json").is_file():
            terminal_status = "completed"
        elif any(
            item.status
            in {WorkflowStepStatus.INCOMPLETE, WorkflowStepStatus.IN_PROGRESS}
            for item in checkpoint.steps
        ):
            terminal_status = "incomplete"
    values = {
        "schema_version": "docspectra.historical_call_provenance.v1",
        "source_label": source_label,
        "terminal_status": terminal_status,
        "completed_journal_count": completed,
        "aggregate_projection_count": projections,
        "exact_call_set_available": False,
        "scientifically_corrected": False,
        "reason": (
            "retained evidence predates exact condition call-set manifests; "
            "raw journals remain canonical and aggregate projections are reported "
            "without duplicate compensation or scientific repair"
        ),
    }
    return HistoricalCallProvenanceClassification(
        **values, classification_hash=sha256_json(values)
    )


__all__ = [
    "CallProvenanceError",
    "build_completed_call_binding",
    "classify_historical_call_provenance",
    "compile_condition_call_set",
]
