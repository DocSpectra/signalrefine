"""Production compiler and validator for one workflow candidate/evaluator lineage."""

from __future__ import annotations

from pathlib import Path

from docspectra_capstone.artifacts import (
    read_json,
    sha256_file,
    sha256_json,
    stable_id,
    validate_manifest_hash,
)
from docspectra_capstone.contracts.development_evaluation import (
    CandidateEvaluationBinding,
    CandidateEvaluationOperationalAudit,
)
from docspectra_capstone.contracts.core import RetrievalCondition
from docspectra_capstone.contracts.freeze import (
    BranchFreezeManifest,
    BranchSupervisorApproval,
)
from docspectra_capstone.contracts.governance import CandidateBranchManifest
from docspectra_capstone.contracts.ingestion import SourceSnapshotIdentity
from docspectra_capstone.contracts.workflow import (
    WorkflowConditionRecord,
    WorkflowConformanceManifest,
)
from docspectra_capstone.retrieval.frozen_binding import (
    resolve_frozen_corpus_binding,
)


class CandidateEvaluationBindingError(ValueError):
    """Raised when one candidate cannot be bound directly to evaluation."""


def _enum_value(value: object) -> object:
    return getattr(value, "value", value)


def _receipt_content_identities(receipts: list) -> tuple[list[str], str | None]:
    """Bind ordered Git/index effects without inheriting raw proposal hashes."""

    identities: list[str] = []
    previous: str | None = None
    for receipt in receipts:
        payload = {
            "schema_version": "docspectra.indexed_patch_content_identity.v1",
            "patch_id": receipt.patch_id,
            "normalized_diff_hash": receipt.normalized_diff_hash,
            "apply_ordinal": receipt.apply_ordinal,
            "target_path": receipt.target_path,
            "stage0_blob": receipt.stage0_blob,
            "stage0_mode": receipt.stage0_mode,
            "post_apply_blob": receipt.post_apply_blob,
            "post_apply_mode": receipt.post_apply_mode,
            "index_tree": receipt.index_tree,
            "previous_content_hash": previous,
        }
        previous = sha256_json(payload)
        identities.append(previous)
    return identities, previous


def _canonical_frozen_branch(branch) -> dict:
    return {
        "condition_id": branch.condition_id,
        "execution_id": branch.execution_id,
        "seed": branch.seed,
        "role": _enum_value(branch.role),
        "branch_id": branch.branch_id,
        "branch_ref": branch.branch_ref,
        "commit": branch.commit,
        "tree": branch.tree,
        "supervisor_approved": branch.supervisor_approved,
        "observed_model_digest": branch.observed_model_digest,
    }


def compile_candidate_evaluation_binding(
    *,
    experiment_id: str,
    block_id: str,
    seed: int,
    condition: str,
    execution_id: str,
    execution_identity_hash: str,
    workflow_manifest_path: str | Path,
    condition_record_path: str | Path,
    source_identity_path: str | Path,
    candidate_branch_manifest_path: str | Path,
    branch_freeze_manifest_path: str | Path,
    source_repository_path: str | Path,
    source_docs_root: str,
    exporter_source_commit: str,
    exporter_policy_hash: str,
    evaluator_policy_hash: str,
    immutable_evaluator_policy_hash: str,
    evaluator_container_identity_hash: str,
    baseline_lock_hash: str,
    evaluation_request_projection_hash: str,
) -> CandidateEvaluationBinding:
    """Compile the exact validated workflow/freeze candidate into one binding."""

    workflow_path = Path(workflow_manifest_path).resolve()
    condition_path = Path(condition_record_path).resolve()
    source_path = Path(source_identity_path).resolve()
    candidate_path = Path(candidate_branch_manifest_path).resolve()
    freeze_path = Path(branch_freeze_manifest_path).resolve()
    workflow = read_json(workflow_path, WorkflowConformanceManifest)
    condition_record = read_json(condition_path, WorkflowConditionRecord)
    source = read_json(source_path, SourceSnapshotIdentity)
    candidate = read_json(candidate_path, CandidateBranchManifest)
    freeze = read_json(freeze_path, BranchFreezeManifest)
    if any(name.startswith('registered_accounting_') for name in freeze.canonical_artifact_hashes):
        raise CandidateEvaluationBindingError('registered-freeze-evaluator-ingress-required')
    for artifact in (workflow, source, candidate, freeze):
        validate_manifest_hash(artifact)
    if (
        condition_record.run_id != execution_id
        or condition_record.condition_id.value != condition
        or freeze.experiment_id != experiment_id
        or source.source_identity_id != workflow.source_identity_id
        or source.manifest_hash != workflow.source_identity_manifest_hash
        or source.upstream_commit != workflow.upstream_source_commit
        or source.upstream_tree != workflow.upstream_source_tree
        or source.translated_commit != workflow.translated_execution_commit
        or source.translated_tree != workflow.translated_execution_tree
    ):
        raise CandidateEvaluationBindingError(
            "workflow, execution, source, and freeze identities do not align"
        )
    selected = [
        item
        for item in freeze.condition_branches
        if item.condition_id == condition
        and item.execution_id == execution_id
        and item.seed == seed
    ]
    if len(selected) != 1:
        raise CandidateEvaluationBindingError(
            "binding must select exactly one frozen condition execution"
        )
    frozen_branch = selected[0]
    if (
        condition_record.candidate_commit != candidate.candidate_commit
        or condition_record.candidate_tree != candidate.candidate_tree
        or frozen_branch.commit != candidate.candidate_commit
        or frozen_branch.tree != candidate.candidate_tree
    ):
        raise CandidateEvaluationBindingError(
            "workflow, candidate manifest, and frozen Git branch differ"
        )
    frozen = resolve_frozen_corpus_binding(
        branch_freeze_manifest_path=freeze_path,
        experiment_id=experiment_id,
        condition_id=condition,
        source_repo=source_repository_path,
        docs_root=source_docs_root,
        corpus_id=workflow.corpus_id or candidate.corpus_id,
        candidate_branch_manifest_path=(
            None if condition == "baseline" else candidate_path
        ),
        execution_id=execution_id,
        seed=seed,
    )
    upstream_inventory_hash = sha256_json(
        [item.model_dump(mode="json") for item in source.upstream_inventory]
    )
    translated_inventory_hash = sha256_json(
        [item.model_dump(mode="json") for item in source.translated_inventory]
    )
    receipts = candidate.application_receipts or []
    patch_ids = list(candidate.applied_patch_order or candidate.applied_patch_ids)
    patch_hashes = [item.patch_hash for item in receipts]
    receipt_hashes = [item.receipt_hash for item in receipts]
    receipt_content_hashes, receipt_content_chain_hash = (
        _receipt_content_identities(receipts)
    )
    if receipts and [item.patch_id for item in receipts] != patch_ids:
        raise CandidateEvaluationBindingError(
            "candidate final patch order differs from indexed receipts"
        )
    if not receipts and patch_ids:
        raise CandidateEvaluationBindingError(
            "candidate final patches require indexed application receipts"
        )
    dataset_identity_hash = sha256_json(
        {
            "schema_version": "docspectra.bound_candidate_dataset_identity.v1",
            "candidate_commit": frozen.commit,
            "candidate_tree": frozen.tree,
            "candidate_inventory_hash": frozen.tracked_inventory_hash,
            "exporter_source_commit": exporter_source_commit,
            "exporter_policy_hash": exporter_policy_hash,
        }
    )
    raw_freeze_projection_hash = sha256_json(
        {
            "freeze_manifest_hash": freeze.manifest_hash,
            "freeze_request_hash": freeze.freeze_request_hash,
            "frozen_branch_hash": frozen_branch.branch_hash,
            "candidate_manifest_hash": sha256_file(candidate_path),
            "candidate_commit": frozen.commit,
            "candidate_tree": frozen.tree,
            "candidate_inventory_hash": frozen.tracked_inventory_hash,
        }
    )
    approval_path = Path(frozen_branch.supervisor_approval_path).resolve()
    if sha256_file(approval_path) != frozen_branch.supervisor_approval_hash:
        raise CandidateEvaluationBindingError(
            "selected supervisor approval raw hash differs from freeze"
        )
    approval = read_json(approval_path, BranchSupervisorApproval)
    if (
        approval.experiment_id != experiment_id
        or approval.condition_id != condition
        or approval.execution_id != execution_id
        or approval.seed != seed
        or approval.commit != frozen.commit
        or approval.tree != frozen.tree
        or not approval.approved
    ):
        raise CandidateEvaluationBindingError(
            "selected supervisor approval content differs from candidate"
        )
    candidate_content_hash = sha256_json(
        {
            "schema_version": "docspectra.candidate_content_identity.v1",
            "run_id": candidate.run_id,
            "corpus_id": candidate.corpus_id,
            "source_identity_id": candidate.source_identity_id,
            "upstream_source_commit": candidate.upstream_source_commit,
            "upstream_source_tree": candidate.upstream_source_tree,
            "translated_execution_commit": candidate.translated_execution_commit,
            "translated_execution_tree": candidate.translated_execution_tree,
            "prepared_baseline_commit": candidate.prepared_baseline_commit,
            "prepared_baseline_tree": candidate.prepared_baseline_tree,
            "candidate_parent_commit": candidate.candidate_parent_commit,
            "candidate_parent_tree": candidate.candidate_parent_tree,
            "candidate_ref": candidate.candidate_ref,
            "candidate_commit": candidate.candidate_commit,
            "candidate_tree": candidate.candidate_tree,
            "applied_patch_order": patch_ids,
            "receipt_content_hashes": receipt_content_hashes,
            "receipt_content_chain_hash": receipt_content_chain_hash,
            "index_clean": candidate.index_clean,
            "worktree_clean": candidate.worktree_clean,
            "condition_lanes": [
                _enum_value(item) for item in candidate.condition_lanes
            ],
        }
    )
    condition_content_hash = sha256_json(
        {
            "schema_version": "docspectra.workflow_condition_content_identity.v1",
            "condition_id": _enum_value(condition_record.condition_id),
            "condition_kind": _enum_value(condition_record.condition_kind),
            "run_id": condition_record.run_id,
            "lane_mode": _enum_value(condition_record.lane_mode),
            "structural_condition": _enum_value(
                condition_record.structural_condition
            ),
            "source_commit": condition_record.source_commit,
            "source_identity_id": condition_record.source_identity_id,
            "prepared_baseline_commit": condition_record.prepared_baseline_commit,
            "prepared_baseline_tree": condition_record.prepared_baseline_tree,
            "candidate_branch": condition_record.candidate_branch,
            "candidate_commit": condition_record.candidate_commit,
            "candidate_tree": condition_record.candidate_tree,
            "observed_model_digest": condition_record.observed_model_digest,
            "applied_patch_count": condition_record.applied_patch_count,
            "status": _enum_value(condition_record.status),
            "candidate_content_hash": candidate_content_hash,
        }
    )
    workflow_content_hash = sha256_json(
        {
            "schema_version": "docspectra.workflow_content_identity.v1",
            "workflow_id": workflow.workflow_id,
            "workflow_version": workflow.workflow_version,
            "run_id": workflow.run_id,
            "development_only": workflow.development_only,
            "source_identity_id": workflow.source_identity_id,
            "upstream_commit": workflow.upstream_source_commit,
            "upstream_tree": workflow.upstream_source_tree,
            "translated_commit": workflow.translated_execution_commit,
            "translated_tree": workflow.translated_execution_tree,
            "corpus_id": workflow.corpus_id,
            "corpus_snapshot_id": workflow.corpus_snapshot_id,
            "condition_content_hash": condition_content_hash,
        }
    )
    supervisor_approval_content_hash = sha256_json(
        {
            "schema_version": "docspectra.supervisor_approval_content_identity.v1",
            "experiment_id": approval.experiment_id,
            "condition_id": approval.condition_id,
            "execution_id": approval.execution_id,
            "seed": approval.seed,
            "branch_id": approval.branch_id,
            "commit": approval.commit,
            "tree": approval.tree,
            "supervisor_id": approval.supervisor_id,
            "approved": approval.approved,
            "source_identity_id": approval.source_identity_id,
            "upstream_source_commit": approval.upstream_source_commit,
            "upstream_source_tree": approval.upstream_source_tree,
            "translated_execution_commit": approval.translated_execution_commit,
            "translated_execution_tree": approval.translated_execution_tree,
            "candidate_parent_commit": approval.candidate_parent_commit,
            "candidate_parent_tree": approval.candidate_parent_tree,
            "candidate_ref": approval.candidate_ref,
            "observed_model_digest": approval.observed_model_digest,
            "candidate_content_hash": candidate_content_hash,
        }
    )
    canonical_branches = [
        _canonical_frozen_branch(item)
        for item in sorted(
            freeze.condition_branches,
            key=lambda item: (
                item.condition_id,
                item.execution_id or "",
                item.seed if item.seed is not None else -1,
            ),
        )
    ]
    freeze_request_content_hash = sha256_json(
        {
            "schema_version": "docspectra.freeze_request_content_identity.v1",
            "experiment_id": freeze.experiment_id,
            "baseline_snapshot_id": freeze.baseline_snapshot_id,
            "source_commit": freeze.source_commit,
            "source_tree": freeze.source_tree,
            "source_identity_id": freeze.source_identity_id,
            "upstream_source_commit": freeze.upstream_source_commit,
            "upstream_source_tree": freeze.upstream_source_tree,
            "translated_execution_commit": freeze.translated_execution_commit,
            "translated_execution_tree": freeze.translated_execution_tree,
            "evaluation_commitment_hash": freeze.evaluation_commitment_hash,
            "evaluation_isolation_record_hash": (
                freeze.evaluation_isolation_record_hash
            ),
            "required_condition_ids": freeze.required_condition_ids,
            "required_execution_ids": freeze.required_execution_ids,
            "condition_branches": canonical_branches,
        }
    )
    freeze_manifest_content_hash = sha256_json(
        {
            "schema_version": "docspectra.freeze_manifest_content_identity.v1",
            "freeze_request_content_hash": freeze_request_content_hash,
            "condition_branch_ids": freeze.condition_branch_ids,
            "all_required_branches_present": freeze.all_required_branches_present,
            "state": _enum_value(freeze.state),
        }
    )
    frozen_branch_content_hash = sha256_json(
        {
            "schema_version": "docspectra.frozen_branch_content_identity.v1",
            **_canonical_frozen_branch(frozen_branch),
            "candidate_content_hash": candidate_content_hash,
            "supervisor_approval_content_hash": (
                supervisor_approval_content_hash
            ),
        }
    )
    artifact_hashes = {
        "candidate_branch_manifest": sha256_file(candidate_path),
        "candidate_branch_manifest_self_hash": candidate.manifest_hash,
        "condition_record": sha256_file(condition_path),
        "source_identity": sha256_file(source_path),
        "workflow_manifest": sha256_file(workflow_path),
        "branch_freeze_manifest": sha256_file(freeze_path),
    }
    raw_lineage_hashes = {
        "application_receipt_chain": (
            candidate.application_receipt_chain_hash or "0" * 64
        ),
        "candidate_manifest": sha256_file(candidate_path),
        "freeze_manifest": freeze.manifest_hash,
        "freeze_projection": raw_freeze_projection_hash,
        "freeze_request": freeze.freeze_request_hash,
        "frozen_branch": frozen_branch.branch_hash,
        "supervisor_approval": frozen_branch.supervisor_approval_hash,
    }
    operational_values = {
        "schema_version": (
            "docspectra.candidate_evaluation_operational_audit.v1"
        ),
        "locations": {
            "branch_freeze_manifest": str(freeze_path),
            "candidate_branch_manifest": str(candidate_path),
            "condition_record": str(condition_path),
            "source_identity": str(source_path),
            "source_repository": str(Path(source_repository_path).resolve()),
            "workflow_manifest": str(workflow_path),
        },
        "raw_artifact_hashes": artifact_hashes,
        "raw_lineage_hashes": raw_lineage_hashes,
    }
    operational_audit = CandidateEvaluationOperationalAudit.model_validate(
        {
            **operational_values,
            "audit_hash": sha256_json(operational_values),
        }
    )
    payload = {
        "schema_version": "docspectra.candidate_evaluation_binding.v2",
        "binding_id": stable_id(
            "candidate_evaluation_binding",
            {
                "execution_id": execution_id,
                "candidate_commit": frozen.commit,
                "candidate_tree": frozen.tree,
                "dataset_identity_hash": dataset_identity_hash,
                "evaluation_request_projection_hash": (
                    evaluation_request_projection_hash
                ),
            },
        ),
        "experiment_id": experiment_id,
        "block_id": block_id,
        "seed": seed,
        "condition": RetrievalCondition(condition),
        "execution_id": execution_id,
        "execution_identity_hash": execution_identity_hash,
        "source_identity_id": source.source_identity_id,
        "source_identity_manifest_hash": source.manifest_hash,
        "upstream_commit": source.upstream_commit,
        "upstream_tree": source.upstream_tree,
        "upstream_inventory_hash": upstream_inventory_hash,
        "translated_commit": source.translated_commit,
        "translated_tree": source.translated_tree,
        "translated_inventory_hash": translated_inventory_hash,
        "prepared_commit": candidate.prepared_baseline_commit
        or source.translated_commit,
        "prepared_tree": candidate.prepared_baseline_tree or source.translated_tree,
        "prepared_inventory_hash": translated_inventory_hash,
        "candidate_parent_commit": candidate.candidate_parent_commit
        or source.translated_commit,
        "candidate_parent_tree": candidate.candidate_parent_tree
        or source.translated_tree,
        "candidate_ref": candidate.candidate_ref
        or (
            candidate.candidate_branch
            if candidate.candidate_branch.startswith("refs/heads/")
            else f"refs/heads/{candidate.candidate_branch}"
        ),
        "candidate_commit": frozen.commit,
        "candidate_tree": frozen.tree,
        "candidate_inventory_hash": frozen.tracked_inventory_hash,
        "candidate_manifest_hash": sha256_file(candidate_path),
        "final_patch_ids": patch_ids,
        "final_patch_hashes": patch_hashes,
        "application_receipt_hashes": receipt_hashes,
        "application_receipt_chain_hash": (
            candidate.application_receipt_chain_hash if receipts else None
        ),
        "supervisor_approval_hash": frozen_branch.supervisor_approval_hash,
        "freeze_request_hash": freeze.freeze_request_hash,
        "freeze_manifest_hash": freeze.manifest_hash,
        "frozen_branch_hash": frozen_branch.branch_hash,
        "freeze_projection_hash": raw_freeze_projection_hash,
        "materialization_inventory_hash": frozen.tracked_inventory_hash,
        "exporter_source_commit": exporter_source_commit,
        "exporter_policy_hash": exporter_policy_hash,
        "dataset_identity_hash": dataset_identity_hash,
        "evaluator_policy_hash": evaluator_policy_hash,
        "immutable_evaluator_policy_hash": immutable_evaluator_policy_hash,
        "evaluator_container_identity_hash": evaluator_container_identity_hash,
        "baseline_lock_hash": baseline_lock_hash,
        "evaluation_request_projection_hash": evaluation_request_projection_hash,
        "evaluation_transaction_id": stable_id(
            "candidate_evaluation_transaction",
            {
                "execution_id": execution_id,
                "candidate_commit": frozen.commit,
                "dataset_identity_hash": dataset_identity_hash,
                "request_projection_hash": evaluation_request_projection_hash,
            },
        ),
        "artifact_hashes": artifact_hashes,
        "workflow_content_hash": workflow_content_hash,
        "condition_content_hash": condition_content_hash,
        "candidate_content_hash": candidate_content_hash,
        "receipt_content_hashes": receipt_content_hashes,
        "receipt_content_chain_hash": receipt_content_chain_hash,
        "supervisor_approval_content_hash": supervisor_approval_content_hash,
        "freeze_request_content_hash": freeze_request_content_hash,
        "freeze_manifest_content_hash": freeze_manifest_content_hash,
        "frozen_branch_content_hash": frozen_branch_content_hash,
        "operational_audit": operational_audit.model_dump(mode="json"),
    }
    canonical_payload = {
        key: value
        for key, value in payload.items()
        if key
        not in {
            "candidate_manifest_hash",
            "final_patch_hashes",
            "application_receipt_hashes",
            "application_receipt_chain_hash",
            "supervisor_approval_hash",
            "freeze_request_hash",
            "freeze_manifest_hash",
            "frozen_branch_hash",
            "freeze_projection_hash",
            "artifact_hashes",
            "operational_audit",
        }
    }
    return CandidateEvaluationBinding.model_validate(
        {**payload, "binding_hash": sha256_json(canonical_payload)}
    )


def validate_candidate_evaluation_binding(
    binding: CandidateEvaluationBinding,
) -> CandidateEvaluationBinding:
    """Revalidate the self-hash before every consumer boundary."""

    return CandidateEvaluationBinding.model_validate_json(binding.model_dump_json())
