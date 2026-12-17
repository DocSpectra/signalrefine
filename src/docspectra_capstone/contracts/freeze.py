"""Strict contracts for complete branch-set freezing and evaluator reveal."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal
import re

from pydantic import Field, model_validator

from .base import ContractModel

SHA256_PATTERN = r"^[0-9a-f]{64}$"
GIT_OBJECT_PATTERN = r"^[0-9a-f]{40,64}$"


class FreezeState(str, Enum):
    SEALED = "sealed"
    FROZEN = "frozen"
    REVEALED = "revealed"
    INVALIDATED = "invalidated"


class ConditionRole(str, Enum):
    PRIMARY = "primary"
    PRESPECIFIED_SENSITIVITY = "prespecified_sensitivity"


class FreezeArtifactKind(str, Enum):
    CONFIG = "config"
    PROMPT = "prompt"
    POLICY = "policy"
    BUDGET = "budget"
    MODEL_POLICY = "model_policy"
    CANONICAL_ARTIFACT = "canonical_artifact"


REQUIRED_ARTIFACT_KINDS = frozenset(FreezeArtifactKind)


class RequiredCondition(ContractModel):
    condition_id: str
    role: ConditionRole
    execution_id: str | None = None
    seed: int | None = None

    @model_validator(mode="after")
    def validate_execution(self) -> "RequiredCondition":
        if (self.execution_id is None) != (self.seed is None):
            raise ValueError("seeded conditions require both execution_id and seed")
        return self


class FreezeArtifactInput(ContractModel):
    artifact_id: str
    kind: FreezeArtifactKind
    path: str
    sha256: str = Field(pattern=SHA256_PATTERN)


class ConditionBranchInput(ContractModel):
    condition_id: str
    execution_id: str | None = None
    seed: int | None = None
    branch_id: str
    branch_ref: str
    commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    artifact_ids: list[str]
    supervisor_approval_path: str
    supervisor_approval_hash: str = Field(pattern=SHA256_PATTERN)
    observed_model_identity_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    observed_model_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    condition_call_set_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    candidate_manifest_path: str | None = None
    candidate_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    application_receipt_chain_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )

    @model_validator(mode="after")
    def validate_artifacts(self) -> "ConditionBranchInput":
        if (self.execution_id is None) != (self.seed is None):
            raise ValueError("seeded branches require both execution_id and seed")
        if self.artifact_ids != sorted(set(self.artifact_ids)):
            raise ValueError("artifact_ids must be sorted and unique")
        if (self.observed_model_identity_hash is None) != (
            self.observed_model_digest is None
        ):
            raise ValueError(
                "freeze inputs require joint observed identity hash and digest"
            )
        lineage = (
            self.candidate_manifest_path,
            self.candidate_manifest_hash,
            self.application_receipt_chain_hash,
        )
        if any(value is not None for value in lineage) and any(
            value is None for value in lineage
        ):
            raise ValueError("freeze candidate lineage inputs must be complete")
        return self


class BranchSupervisorApproval(ContractModel):
    schema_version: str = "docspectra.branch_supervisor_approval.v1"
    approval_id: str
    experiment_id: str
    condition_id: str
    execution_id: str | None = None
    seed: int | None = None
    branch_id: str
    commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    supervisor_id: str
    decision_id: str
    decision_hash: str = Field(pattern=SHA256_PATTERN)
    approved: bool
    approved_at: datetime
    candidate_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    application_receipt_chain_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    source_identity_id: str | None = None
    upstream_source_commit: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    upstream_source_tree: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    translated_execution_commit: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    translated_execution_tree: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    candidate_parent_commit: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    candidate_parent_tree: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    candidate_ref: str | None = None
    observed_model_identity_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    observed_model_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    condition_call_set_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )

    @model_validator(mode="after")
    def validate_execution(self) -> "BranchSupervisorApproval":
        if (self.execution_id is None) != (self.seed is None):
            raise ValueError("seeded approvals require both execution_id and seed")
        lineage = (
            self.candidate_manifest_hash,
            self.application_receipt_chain_hash,
            self.source_identity_id,
            self.upstream_source_commit,
            self.upstream_source_tree,
            self.translated_execution_commit,
            self.translated_execution_tree,
            self.candidate_parent_commit,
            self.candidate_parent_tree,
            self.candidate_ref,
        )
        if any(value is not None for value in lineage) and any(
            value is None for value in lineage
        ):
            raise ValueError("supervisor approval candidate lineage must be complete")
        if (self.observed_model_identity_hash is None) != (
            self.observed_model_digest is None
        ):
            raise ValueError(
                "supervisor approval requires joint observed identity hash and digest"
            )
        return self


class BranchFreezeRequest(ContractModel):
    """A sealed, membership-blind request to freeze one declared branch set."""

    schema_version: str = "docspectra.branch_freeze_request.v1"
    experiment_id: str
    baseline_snapshot_id: str
    source_repo: str
    source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_identity_id: str | None = None
    source_identity_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    upstream_source_commit: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    upstream_source_tree: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    translated_execution_commit: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    translated_execution_tree: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    evaluation_commitment_hash: str = Field(pattern=SHA256_PATTERN)
    evaluation_isolation_record_hash: str = Field(pattern=SHA256_PATTERN)
    required_conditions: list[RequiredCondition] = Field(min_length=1)
    branches: list[ConditionBranchInput] = Field(min_length=1)
    artifacts: list[FreezeArtifactInput] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_inventory(self) -> "BranchFreezeRequest":
        source_lineage = (
            self.source_identity_id,
            self.source_identity_manifest_hash,
            self.upstream_source_commit,
            self.upstream_source_tree,
            self.translated_execution_commit,
            self.translated_execution_tree,
        )
        if any(value is not None for value in source_lineage):
            if any(value is None for value in source_lineage):
                raise ValueError("typed freeze source lineage must be complete")
            if (
                self.source_commit != self.translated_execution_commit
                or self.source_tree != self.translated_execution_tree
            ):
                raise ValueError(
                    "freeze source aliases must identify translated execution"
                )
        required_ids = [
            item.execution_id or item.condition_id for item in self.required_conditions
        ]
        if required_ids != sorted(set(required_ids)):
            raise ValueError("required_conditions must be execution-ID sorted and unique")
        branch_ids = [item.execution_id or item.condition_id for item in self.branches]
        if branch_ids != sorted(set(branch_ids)):
            raise ValueError("branches must be execution-ID sorted and unique")
        if set(required_ids) != set(branch_ids):
            missing = sorted(set(required_ids) - set(branch_ids))
            extra = sorted(set(branch_ids) - set(required_ids))
            raise ValueError(
                f"branch inventory must exactly match required conditions; "
                f"missing={missing}, extra={extra}"
            )
        artifact_ids = [item.artifact_id for item in self.artifacts]
        if artifact_ids != sorted(set(artifact_ids)):
            raise ValueError("artifacts must be artifact-ID sorted and unique")
        known = set(artifact_ids)
        for branch in self.branches:
            unknown = sorted(set(branch.artifact_ids) - known)
            if unknown:
                raise ValueError(
                    f"condition {branch.condition_id} references unknown artifacts: "
                    f"{unknown}"
                )
            kinds = {
                artifact.kind
                for artifact in self.artifacts
                if artifact.artifact_id in branch.artifact_ids
            }
            missing_kinds = sorted(
                (kind.value for kind in REQUIRED_ARTIFACT_KINDS - kinds)
            )
            if missing_kinds:
                raise ValueError(
                    f"condition {branch.condition_id} is missing artifact kinds: "
                    f"{missing_kinds}"
                )
        return self


class FrozenConditionBranch(ContractModel):
    condition_id: str
    execution_id: str | None = None
    seed: int | None = None
    role: ConditionRole
    branch_id: str
    branch_ref: str
    commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    artifact_hashes: dict[str, str]
    supervisor_approval_id: str
    supervisor_decision_id: str
    supervisor_approved: bool
    supervisor_approval_hash: str = Field(pattern=SHA256_PATTERN)
    supervisor_approval_path: str
    observed_model_identity_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    observed_model_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    condition_call_set_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    branch_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    application_receipt_chain_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )

    @model_validator(mode="after")
    def validate_hashes(self) -> "FrozenConditionBranch":
        if (self.execution_id is None) != (self.seed is None):
            raise ValueError("seeded frozen branches require execution_id and seed")
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in self.artifact_hashes.values()
        ):
            raise ValueError("artifact_hashes must contain SHA-256 digests")
        if (self.observed_model_identity_hash is None) != (
            self.observed_model_digest is None
        ):
            raise ValueError(
                "frozen branches require joint observed identity hash and digest"
            )
        if (self.candidate_manifest_hash is None) != (
            self.application_receipt_chain_hash is None
        ):
            raise ValueError("frozen candidate lineage must be complete")
        return self


class BranchFreezeManifest(ContractModel):
    """The immutable complete branch set required before evaluator reveal."""

    schema_version: str = "docspectra.branch_freeze_manifest.v1"
    branch_freeze_manifest_id: str
    experiment_id: str
    baseline_snapshot_id: str
    source_repo: str
    source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_identity_id: str | None = None
    source_identity_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    upstream_source_commit: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    upstream_source_tree: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    translated_execution_commit: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    translated_execution_tree: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    source_dirty: bool
    evaluation_commitment_hash: str = Field(pattern=SHA256_PATTERN)
    evaluation_isolation_record_hash: str = Field(pattern=SHA256_PATTERN)
    freeze_request_hash: str = Field(pattern=SHA256_PATTERN)
    required_condition_ids: list[str]
    required_execution_ids: list[str]
    condition_branches: list[FrozenConditionBranch]
    condition_branch_ids: list[str]
    condition_branch_hashes: dict[str, str]
    supervisor_decision_ids: list[str]
    canonical_artifact_hashes: dict[str, str]
    all_required_branches_present: bool
    state: FreezeState
    frozen_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_complete(self) -> "BranchFreezeManifest":
        if self.source_dirty:
            raise ValueError("frozen source must be clean")
        if self.state is not FreezeState.FROZEN:
            raise ValueError("branch freeze manifest state must be frozen")
        if not self.all_required_branches_present:
            raise ValueError("all_required_branches_present must be true")
        source_lineage = (
            self.source_identity_id,
            self.source_identity_manifest_hash,
            self.upstream_source_commit,
            self.upstream_source_tree,
            self.translated_execution_commit,
            self.translated_execution_tree,
        )
        if any(value is not None for value in source_lineage):
            if any(value is None for value in source_lineage):
                raise ValueError("frozen typed source lineage must be complete")
            if (
                self.source_commit != self.translated_execution_commit
                or self.source_tree != self.translated_execution_tree
            ):
                raise ValueError(
                    "frozen source aliases must identify translated execution"
                )
        if self.required_condition_ids != sorted(set(self.required_condition_ids)):
            raise ValueError("required_condition_ids must be sorted and unique")
        condition_ids = sorted(set(item.condition_id for item in self.condition_branches))
        if condition_ids != self.required_condition_ids:
            raise ValueError("condition branches must cover required conditions exactly")
        execution_ids = [
            item.execution_id or item.condition_id for item in self.condition_branches
        ]
        if execution_ids != self.required_execution_ids:
            raise ValueError("condition branches must match required executions exactly")
        if self.condition_branch_ids != sorted(set(self.condition_branch_ids)):
            raise ValueError("condition_branch_ids must be sorted and unique")
        if self.condition_branch_ids != sorted(
            item.branch_id for item in self.condition_branches
        ):
            raise ValueError("condition_branch_ids must match condition branches")
        expected_hashes = {
            item.execution_id or item.condition_id: item.branch_hash
            for item in self.condition_branches
        }
        if self.condition_branch_hashes != expected_hashes:
            raise ValueError("condition_branch_hashes must match branches exactly")
        expected_decisions = sorted(
            item.supervisor_decision_id for item in self.condition_branches
        )
        if self.supervisor_decision_ids != expected_decisions:
            raise ValueError("supervisor_decision_ids must match branches exactly")
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in self.canonical_artifact_hashes.values()
        ):
            raise ValueError(
                "canonical_artifact_hashes must contain SHA-256 digests"
            )
        return self


class RevealAuthorization(ContractModel):
    schema_version: str = "docspectra.reveal_authorization.v1"
    authorization_id: str
    experiment_id: str
    branch_freeze_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    evaluator_id: str
    authorization_reason: str
    authorized_at: datetime
    authorization_hash: str = Field(pattern=SHA256_PATTERN)


class EvaluationRevealState(ContractModel):
    schema_version: str = "docspectra.evaluation_reveal_state.v1"
    state_id: str
    experiment_id: str
    state: FreezeState
    evaluation_commitment_hash: str = Field(pattern=SHA256_PATTERN)
    evaluation_isolation_record_hash: str = Field(pattern=SHA256_PATTERN)
    branch_freeze_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    predecessor_state_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    reveal_authorization_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    invalidation_reason: str | None = None
    successor_experiment_id: str | None = None
    observed_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_transition_shape(self) -> "EvaluationRevealState":
        if self.state is FreezeState.SEALED:
            if any(
                value is not None
                for value in (
                    self.branch_freeze_manifest_hash,
                    self.predecessor_state_hash,
                    self.reveal_authorization_hash,
                    self.invalidation_reason,
                )
            ):
                raise ValueError("sealed state cannot reference a freeze or reveal")
        elif self.state is FreezeState.FROZEN:
            if not self.branch_freeze_manifest_hash or not self.predecessor_state_hash:
                raise ValueError("frozen state requires freeze and predecessor hashes")
            if self.reveal_authorization_hash or self.invalidation_reason:
                raise ValueError("frozen state cannot contain reveal or invalidation data")
        elif self.state is FreezeState.REVEALED:
            if not all(
                (
                    self.branch_freeze_manifest_hash,
                    self.predecessor_state_hash,
                    self.reveal_authorization_hash,
                )
            ):
                raise ValueError("revealed state requires freeze, predecessor, and authorization")
            if self.invalidation_reason:
                raise ValueError("revealed state cannot contain invalidation data")
        elif self.state is FreezeState.INVALIDATED:
            if not all(
                (
                    self.branch_freeze_manifest_hash,
                    self.predecessor_state_hash,
                    self.invalidation_reason,
                    self.successor_experiment_id,
                )
            ):
                raise ValueError(
                    "invalidated state requires freeze, predecessor, reason, and successor"
                )
            if self.successor_experiment_id == self.experiment_id:
                raise ValueError("post-reveal changes require a new experiment identity")
        return self


class UnchangedBranchAcceptance(ContractModel):
    """An actual unchanged-branch decision, never a synthetic patch approval."""
    schema_version: Literal["docspectra.unchanged_branch_acceptance.v1"]
    kind: Literal["baseline_control", "governed_no_change"]
    experiment_id: str
    registration_hash: str = Field(pattern=SHA256_PATTERN)
    execution_id: str
    execution_identity_hash: str = Field(pattern=SHA256_PATTERN)
    seed: int = Field(ge=0)
    condition_id: str
    condition_run_id: str
    source_identity_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    branch_ref: str
    source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    candidate_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    candidate_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    condition_record_hash: str = Field(pattern=SHA256_PATTERN)
    call_set_hash: str = Field(pattern=SHA256_PATTERN)
    evidence_hashes: dict[str, str]
    accepted: Literal[True]
    reveal_authorized: Literal[False]
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def unchanged(self):
        if self.metadata:
            raise ValueError("unchanged-acceptance-metadata-forbidden")
        if (self.kind == "baseline_control") != (self.condition_id == "baseline"):
            raise ValueError("unchanged-acceptance-kind-mismatch")
        if (self.source_commit, self.source_tree) != (self.candidate_commit, self.candidate_tree):
            raise ValueError("unchanged-acceptance-source-mismatch")
        if not self.branch_ref.startswith("refs/heads/"):
            raise ValueError("unchanged-acceptance-branch-ref")
        if not self.evidence_hashes or any(
            not re.fullmatch(SHA256_PATTERN, value) for value in self.evidence_hashes.values()
        ):
            raise ValueError("unchanged-acceptance-evidence-hash")
        from docspectra_capstone.artifacts import validate_manifest_hash
        validate_manifest_hash(self)
        return self