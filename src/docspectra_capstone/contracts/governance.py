"""Strict artifacts for merge, supervisor, and candidate-branch governance."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, JsonValue, model_serializer, model_validator

from docspectra_capstone.artifacts import sha256_json

from .base import ContractModel
from .core import SignalFamily, SupervisorDecisionType


class MergeDisposition(str, Enum):
    FORWARD = "forward"
    DUPLICATE = "duplicate"
    CONFLICT = "conflict"


class IndexedPatchApplicationReceipt(ContractModel):
    """One exact indexed Git transition in canonical patch order."""

    schema_version: str = "docspectra.indexed_patch_application_receipt.v1"
    patch_id: str
    patch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalized_diff_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    apply_ordinal: int = Field(ge=1)
    target_path: str
    stage0_blob: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    stage0_mode: str = Field(pattern=r"^(100644|100755|120000)$")
    post_apply_blob: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    post_apply_mode: str = Field(pattern=r"^(100644|100755|120000)$")
    index_tree: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    previous_receipt_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    receipt_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_receipt(self) -> "IndexedPatchApplicationReceipt":
        if (
            not self.target_path
            or self.target_path.startswith("/")
            or "\\" in self.target_path
            or ".." in self.target_path.split("/")
        ):
            raise ValueError("application receipt target_path must be normalized")
        payload = self.model_dump(mode="json", exclude={"receipt_hash"})
        if self.receipt_hash != sha256_json(payload):
            raise ValueError("application receipt hash does not match payload")
        return self


class PatchMergeResolution(ContractModel):
    patch_id: str
    priority_rank: int = Field(ge=1)
    patch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    disposition: MergeDisposition
    duplicate_of: str | None = None
    conflicts_with: list[str]
    compatible_with: list[str]
    rationale: str

    @model_validator(mode="after")
    def validate_resolution(self) -> "PatchMergeResolution":
        for name in ("conflicts_with", "compatible_with"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
            if self.patch_id in values:
                raise ValueError(f"{name} cannot contain the patch itself")
        if self.disposition == MergeDisposition.DUPLICATE:
            if self.duplicate_of is None:
                raise ValueError("duplicate disposition requires duplicate_of")
        elif self.duplicate_of is not None:
            raise ValueError("duplicate_of is allowed only for duplicate patches")
        if self.disposition == MergeDisposition.CONFLICT and not self.conflicts_with:
            raise ValueError("conflict disposition requires conflicts_with")
        return self


class MergeDecisionArtifact(ContractModel):
    schema_version: str = "docspectra.merge_decision.v1"
    merge_decision_id: str
    corpus_id: str
    source_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    input_patch_ids: list[str]
    priority_order: list[str]
    resolutions: list[PatchMergeResolution]
    merge_input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    requires_human_review: bool
    rationale: str
    created_at: datetime

    @model_validator(mode="after")
    def validate_partition(self) -> "MergeDecisionArtifact":
        if self.input_patch_ids != sorted(set(self.input_patch_ids)):
            raise ValueError("input_patch_ids must be sorted and unique")
        if sorted(self.priority_order) != self.input_patch_ids:
            raise ValueError("priority_order must contain every input patch")
        resolution_ids = [item.patch_id for item in self.resolutions]
        if resolution_ids != self.input_patch_ids:
            raise ValueError("resolutions must be patch-ID sorted and complete")
        has_conflict = any(
            item.disposition == MergeDisposition.CONFLICT
            for item in self.resolutions
        )
        if self.requires_human_review != has_conflict:
            raise ValueError("human-review flag must match conflict resolutions")
        return self


class SupervisorDecisionArtifact(ContractModel):
    schema_version: str = "docspectra.supervisor_decision.v1"
    supervisor_decision_id: str
    patch_id: str
    patch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: SupervisorDecisionType
    rationale: str
    merge_decision_id: str
    final_editor_decision_id: str
    negotiation_id: str
    research_ids: list[str]
    evidence_ids: list[str]
    source_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    budget_rank: int | None = Field(default=None, ge=1)
    created_at: datetime

    @model_validator(mode="after")
    def validate_sorted_links(self) -> "SupervisorDecisionArtifact":
        for name in ("research_ids", "evidence_ids"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        if self.decision == SupervisorDecisionType.ACCEPT and self.budget_rank is None:
            raise ValueError("accepted patch requires a budget rank")
        return self


class RevisionPlanArtifact(ContractModel):
    schema_version: str = "docspectra.revision_plan.v1"
    revision_plan_id: str
    corpus_id: str
    source_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    candidate_branch: str
    merge_decision_id: str
    supervisor_decision_ids: list[str]
    accepted_patch_ids: list[str]
    deferred_patch_ids: list[str]
    rejected_patch_ids: list[str]
    escalated_patch_ids: list[str]
    non_authorable_negotiation_ids: list[str]
    max_approved_patches: int = Field(ge=0)
    plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    summary: str
    created_at: datetime

    @model_validator(mode="after")
    def validate_outcomes(self) -> "RevisionPlanArtifact":
        outcome_lists = (
            self.accepted_patch_ids,
            self.deferred_patch_ids,
            self.rejected_patch_ids,
            self.escalated_patch_ids,
        )
        for values in (*outcome_lists, self.supervisor_decision_ids):
            if values != sorted(set(values)):
                raise ValueError("revision plan ID lists must be sorted and unique")
        flattened = [item for values in outcome_lists for item in values]
        if len(flattened) != len(set(flattened)):
            raise ValueError("patch outcome lists must be disjoint")
        if len(self.accepted_patch_ids) > self.max_approved_patches:
            raise ValueError("accepted patches exceed the approval budget")
        return self


class PatchProvenanceArtifact(ContractModel):
    schema_version: str = "docspectra.patch_provenance.v1"
    provenance_id: str
    patch_id: str
    patch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_id: str
    finding_ids: list[str]
    research_ids: list[str]
    evidence_ids: list[str]
    evidence_hashes: dict[str, str]
    editor_decision_ids: list[str]
    editor_decision_hashes: dict[str, str]
    merge_decision_id: str
    merge_decision_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    supervisor_decision_id: str
    supervisor_decision_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    source_file_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_files: list[str]
    applied: bool
    applied_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    provenance_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    @model_validator(mode="after")
    def validate_provenance(self) -> "PatchProvenanceArtifact":
        for name in (
            "finding_ids",
            "research_ids",
            "evidence_ids",
            "editor_decision_ids",
            "target_files",
        ):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        if set(self.evidence_hashes) != set(self.evidence_ids):
            raise ValueError("evidence hashes must cover evidence IDs exactly")
        if set(self.editor_decision_hashes) != set(self.editor_decision_ids):
            raise ValueError("editor hashes must cover editor decision IDs exactly")
        if self.applied != (self.applied_commit is not None):
            raise ValueError("applied state must match applied_commit")
        return self


class CandidateBranchManifest(ContractModel):
    schema_version: str = "docspectra.candidate_branch_manifest.v1"
    run_id: str
    corpus_id: str
    source_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    source_identity_id: str | None = None
    source_identity_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    source_git_dag_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    prepared_baseline_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    prepared_baseline_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    candidate_parent_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    candidate_identity: str | None = None
    candidate_identity_dag: dict[str, JsonValue] | None = None
    candidate_identity_dag_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    upstream_source_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    upstream_source_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_execution_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_execution_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    candidate_parent_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    candidate_ref: str | None = None
    merge_decision_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    supervisor_decision_hashes: dict[str, str] | None = None
    application_receipts: list[IndexedPatchApplicationReceipt] | None = None
    applied_patch_order: list[str] | None = None
    application_receipt_chain_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    deterministic_commit_input_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    index_clean: bool | None = None
    worktree_clean: bool | None = None
    source_branch: str
    candidate_branch: str
    candidate_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    candidate_tree: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    revision_plan_id: str
    revision_plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    applied_patch_ids: list[str]
    condition_lanes: list[SignalFamily]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    @model_validator(mode="after")
    def validate_manifest_lists(self) -> "CandidateBranchManifest":
        proof_fields = (
            self.source_identity_id,
            self.source_identity_manifest_hash,
            self.source_git_dag_manifest_hash,
            self.prepared_baseline_commit,
            self.prepared_baseline_tree,
            self.candidate_parent_commit,
            self.candidate_identity,
            self.candidate_identity_dag,
            self.candidate_identity_dag_manifest_hash,
        )
        if any(value is not None for value in proof_fields):
            if any(value is None for value in proof_fields):
                raise ValueError("candidate source/Git proof bindings must be complete")
            if self.source_commit != self.prepared_baseline_commit:
                raise ValueError(
                    "source_commit is the prepared-baseline compatibility alias"
                )
            if self.candidate_parent_commit != self.prepared_baseline_commit:
                raise ValueError(
                    "candidate parent must be the prepared translated baseline"
                )
        if self.applied_patch_ids != sorted(set(self.applied_patch_ids)):
            raise ValueError("applied_patch_ids must be sorted and unique")
        if len(self.condition_lanes) != len(set(self.condition_lanes)):
            raise ValueError("condition_lanes must be unique")
        lineage_fields = (
            self.upstream_source_commit,
            self.upstream_source_tree,
            self.translated_execution_commit,
            self.translated_execution_tree,
            self.candidate_parent_tree,
            self.candidate_ref,
            self.merge_decision_hash,
            self.supervisor_decision_hashes,
            self.application_receipts,
            self.applied_patch_order,
            self.application_receipt_chain_hash,
            self.deterministic_commit_input_hash,
            self.index_clean,
            self.worktree_clean,
        )
        if any(value is not None for value in lineage_fields):
            if any(value is None for value in lineage_fields):
                raise ValueError("candidate governance/Git lineage must be complete")
            assert self.translated_execution_commit is not None
            assert self.translated_execution_tree is not None
            assert self.candidate_parent_tree is not None
            assert self.candidate_ref is not None
            assert self.supervisor_decision_hashes is not None
            assert self.application_receipts is not None
            assert self.applied_patch_order is not None
            assert self.application_receipt_chain_hash is not None
            if self.source_commit != self.translated_execution_commit:
                raise ValueError(
                    "source_commit is the translated-execution compatibility alias"
                )
            if self.prepared_baseline_commit != self.translated_execution_commit:
                raise ValueError("candidate base commit must be translated execution")
            if self.prepared_baseline_tree != self.translated_execution_tree:
                raise ValueError("candidate base tree must be translated execution")
            if self.candidate_parent_commit != self.translated_execution_commit:
                raise ValueError("candidate parent commit must be translated execution")
            if self.candidate_parent_tree != self.translated_execution_tree:
                raise ValueError("candidate parent tree must be translated execution")
            if self.candidate_ref != f"refs/heads/{self.candidate_branch}":
                raise ValueError("candidate_ref must be the full candidate branch ref")
            if self.index_clean is not True or self.worktree_clean is not True:
                raise ValueError("candidate index and worktree must be clean")
            if set(self.supervisor_decision_hashes) != set(
                self.applied_patch_ids
            ):
                raise ValueError(
                    "supervisor decision hashes must cover applied patches exactly"
                )
            ordinals = [item.apply_ordinal for item in self.application_receipts]
            receipt_patch_ids = [
                item.patch_id for item in self.application_receipts
            ]
            if ordinals != list(range(1, len(ordinals) + 1)):
                raise ValueError("application receipt ordinals must be contiguous")
            if (
                sorted(self.applied_patch_order) != self.applied_patch_ids
                or receipt_patch_ids != self.applied_patch_order
            ):
                raise ValueError(
                    "application receipts must follow canonical applied patch order"
                )
            if self.application_receipts:
                if (
                    self.application_receipts[-1].receipt_hash
                    != self.application_receipt_chain_hash
                ):
                    raise ValueError("application receipt chain head is stale")
        return self

    @model_serializer(mode="wrap")
    def serialize_with_legacy_compatibility(self, handler: object) -> object:
        data = handler(self)  # type: ignore[operator]
        if (
            self.schema_version == "docspectra.candidate_branch_manifest.v1"
            and self.source_git_dag_manifest_hash is None
        ):
            for field_name in (
                "source_identity_id",
                "source_identity_manifest_hash",
                "source_git_dag_manifest_hash",
                "prepared_baseline_commit",
                "prepared_baseline_tree",
                "candidate_parent_commit",
                "candidate_identity",
                "candidate_identity_dag",
                "candidate_identity_dag_manifest_hash",
                "upstream_source_commit",
                "upstream_source_tree",
                "translated_execution_commit",
                "translated_execution_tree",
                "candidate_parent_tree",
                "candidate_ref",
                "merge_decision_hash",
                "supervisor_decision_hashes",
                "application_receipts",
                "applied_patch_order",
                "application_receipt_chain_hash",
                "deterministic_commit_input_hash",
                "index_clean",
                "worktree_clean",
            ):
                data.pop(field_name, None)
        return data
