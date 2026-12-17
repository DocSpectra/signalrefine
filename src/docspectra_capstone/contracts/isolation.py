"""Strict contracts for evaluation partitioning and storage isolation."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, model_validator

from .base import ContractModel

SHA256_PATTERN = r"^[0-9a-f]{64}$"


class PartitionLabel(str, Enum):
    DEVELOPMENT = "development"
    HELD_OUT = "held_out"
    INELIGIBLE = "ineligible"


class IsolationRole(str, Enum):
    INVESTIGATOR = "investigator"
    RESEARCHER = "researcher"
    AUTHOR = "author"
    EDITOR = "editor"
    MERGE_ARBITER = "merge_arbiter"
    SUPERVISOR = "supervisor"
    EVALUATOR = "evaluator"


AUTHORING_ROLES = [
    IsolationRole.INVESTIGATOR,
    IsolationRole.RESEARCHER,
    IsolationRole.AUTHOR,
    IsolationRole.EDITOR,
    IsolationRole.MERGE_ARBITER,
    IsolationRole.SUPERVISOR,
]


class SupportRecord(ContractModel):
    """One query and its labeled documentation support targets."""

    schema_version: str = "docspectra.support_record.v1"
    record_id: str
    corpus_id: str
    query_id: str
    question_text: str
    support_target_ids: list[str]
    gold_answer: str | None = None
    exposed_to_authoring: bool = False
    exposure_reason: str | None = None

    @model_validator(mode="after")
    def validate_record(self) -> "SupportRecord":
        if not self.question_text.strip():
            raise ValueError("question_text must be non-empty")
        if not self.support_target_ids:
            raise ValueError("support_target_ids must be non-empty")
        if self.support_target_ids != sorted(set(self.support_target_ids)):
            raise ValueError("support_target_ids must be sorted and unique")
        if self.exposed_to_authoring != (self.exposure_reason is not None):
            raise ValueError(
                "exposed records require exposure_reason; eligible records forbid it"
            )
        return self


class SupportGroup(ContractModel):
    """A connected component over query records and shared support targets."""

    schema_version: str = "docspectra.support_group.v1"
    group_id: str
    corpus_id: str
    record_ids: list[str]
    query_ids: list[str]
    support_target_ids: list[str]
    eligible_for_holdout: bool
    ineligibility_reasons: list[str]

    @model_validator(mode="after")
    def validate_group(self) -> "SupportGroup":
        for name in ("record_ids", "query_ids", "support_target_ids"):
            values = getattr(self, name)
            if not values or values != sorted(set(values)):
                raise ValueError(f"{name} must be non-empty, sorted, and unique")
        if self.eligible_for_holdout == bool(self.ineligibility_reasons):
            raise ValueError(
                "eligible groups forbid reasons; ineligible groups require reasons"
            )
        if self.ineligibility_reasons != sorted(set(self.ineligibility_reasons)):
            raise ValueError("ineligibility_reasons must be sorted and unique")
        return self


class PartitionAssignment(ContractModel):
    schema_version: str = "docspectra.partition_assignment.v1"
    assignment_id: str
    corpus_id: str
    support_group_id: str
    partition: PartitionLabel
    record_ids: list[str]
    query_ids: list[str]
    support_target_ids: list[str]

    @model_validator(mode="after")
    def validate_assignment(self) -> "PartitionAssignment":
        for name in ("record_ids", "query_ids", "support_target_ids"):
            values = getattr(self, name)
            if not values or values != sorted(set(values)):
                raise ValueError(f"{name} must be non-empty, sorted, and unique")
        return self


class DevelopmentPartitionManifest(ContractModel):
    schema_version: str = "docspectra.development_partition_manifest.v1"
    development_partition_id: str
    source_question_set_hash: str = Field(pattern=SHA256_PATTERN)
    source_support_surface_hash: str = Field(pattern=SHA256_PATTERN)
    source_corpus_snapshot_id: str
    diagnostic_graph_snapshot_id: str
    grouping_policy_version: str
    split_policy_version: str
    development_record_ids: list[str]
    development_query_ids: list[str]
    development_support_group_ids: list[str]
    artifact_hashes: dict[str, str]
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_development(self) -> "DevelopmentPartitionManifest":
        for name in (
            "development_record_ids",
            "development_query_ids",
            "development_support_group_ids",
        ):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        if any(len(value) != 64 for value in self.artifact_hashes.values()):
            raise ValueError("artifact_hashes must contain SHA-256 digests")
        return self


class SealedEvaluationManifest(ContractModel):
    """Evaluator-only membership and artifact commitment."""

    schema_version: str = "docspectra.sealed_evaluation_manifest.v1"
    sealed_manifest_id: str
    source_question_set_hash: str = Field(pattern=SHA256_PATTERN)
    source_support_surface_hash: str = Field(pattern=SHA256_PATTERN)
    source_corpus_snapshot_id: str
    diagnostic_graph_snapshot_id: str
    grouping_policy_version: str
    split_policy_version: str
    split_seed_hash: str = Field(pattern=SHA256_PATTERN)
    held_out_record_ids: list[str]
    held_out_query_ids: list[str]
    held_out_support_group_ids: list[str]
    ineligible_record_ids: list[str]
    artifact_hashes: dict[str, str]
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_evaluation(self) -> "SealedEvaluationManifest":
        for name in (
            "held_out_record_ids",
            "held_out_query_ids",
            "held_out_support_group_ids",
            "ineligible_record_ids",
        ):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        if any(len(value) != 64 for value in self.artifact_hashes.values()):
            raise ValueError("artifact_hashes must contain SHA-256 digests")
        return self


class EvaluationAccessPolicy(ContractModel):
    schema_version: str = "docspectra.evaluation_access_policy.v1"
    access_policy_version: str
    authoring_root: str
    evaluation_root: str
    authoring_roles: list[IsolationRole]
    evaluator_roles: list[IsolationRole]
    created_at: datetime
    policy_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_roles(self) -> "EvaluationAccessPolicy":
        if self.authoring_roles != AUTHORING_ROLES:
            raise ValueError("authoring_roles must use the canonical bounded-role order")
        if self.evaluator_roles != [IsolationRole.EVALUATOR]:
            raise ValueError("only evaluator may access the evaluation root")
        if set(self.authoring_roles) & set(self.evaluator_roles):
            raise ValueError("authoring and evaluator roles must be disjoint")
        return self


class EvaluationCommitment(ContractModel):
    """The complete membership-blind artifact visible to authoring roles."""

    schema_version: str = "docspectra.evaluation_commitment.v1"
    sealed_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    grouping_policy_version: str
    split_policy_version: str
    access_policy_version: str
    development_count: int = Field(ge=0)
    held_out_count: int = Field(ge=0)
    ineligible_count: int = Field(ge=0)


class EvaluationIsolationRecord(ContractModel):
    """Evaluator-only linkage between roots, manifests, and access policy."""

    schema_version: str = "docspectra.evaluation_isolation_record.v1"
    isolation_record_id: str
    development_partition_id: str
    development_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    sealed_manifest_id: str
    sealed_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    access_policy_hash: str = Field(pattern=SHA256_PATTERN)
    source_corpus_snapshot_id: str
    diagnostic_graph_snapshot_id: str
    reveal_status: str = Field(pattern=r"^sealed$")
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)
