"""Typed identity and audit records for role-payload leakage validation."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, model_validator

from .base import ContractModel


class AuthoringRole(str, Enum):
    INVESTIGATOR = "investigator"
    RESEARCHER = "researcher"
    AUTHOR = "author"
    EDITOR = "editor"
    MERGE = "merge"
    SUPERVISOR = "supervisor"
    LOGGING = "logging"
    MODEL_ADAPTER = "model_adapter"
    # S056 (E-EXP7): the style-directed candidate author (S054 [F-B1]); sees one resolved span.
    EXP7_CANDIDATE_AUTHOR = "exp7_candidate_author"


class RoleArtifactClass(str, Enum):
    IMPROVEMENT_CANDIDATE = "improvement_candidate"
    FRONTIER_DIRECT_CANDIDATE = "frontier_direct_candidate"
    FRONTIER_DIRECT_REQUEST = "frontier_direct_request"
    RESEARCH_FINDING = "research_finding"
    EVIDENCE_RECORD = "evidence_record"
    AUTHOR_REQUEST = "author_request"
    EDITOR_REQUEST = "editor_request"
    REVISION_REQUEST = "revision_request"
    PATCH_PROPOSAL = "patch_proposal"
    EDITOR_DECISION = "editor_decision"
    REVISION_RESPONSE = "revision_response"
    NEGOTIATION_OUTCOME = "negotiation_outcome"
    LANE_REVISION_PLAN = "lane_revision_plan"
    MERGE_DECISION = "merge_decision"
    SUPERVISOR_DECISION = "supervisor_decision"
    REVISION_PLAN = "revision_plan"
    PATCH_PROVENANCE = "patch_provenance"
    CANDIDATE_BRANCH_MANIFEST = "candidate_branch_manifest"
    MODEL_INVOCATION = "model_invocation"
    AUDIT_EVENT = "audit_event"
    TRACE_EVENT = "trace_event"
    EXCEPTION_RECORD = "exception_record"
    RETRY_RECORD = "retry_record"
    EXP7_CANDIDATE_REQUEST = "exp7_candidate_request"


class RoleLeakagePolicyIdentity(ContractModel):
    schema_version: str = "docspectra.role_leakage_policy_identity.v1"
    policy_id: str
    policy_version: str
    validator_version: str
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    roles: list[AuthoringRole]
    artifact_classes: list[RoleArtifactClass]

    @model_validator(mode="after")
    def validate_order(self) -> "RoleLeakagePolicyIdentity":
        if self.roles != sorted(set(self.roles), key=lambda item: item.value):
            raise ValueError("roles must be sorted and unique")
        if self.artifact_classes != sorted(
            set(self.artifact_classes), key=lambda item: item.value
        ):
            raise ValueError("artifact_classes must be sorted and unique")
        return self


class RolePayloadValidationRecord(ContractModel):
    schema_version: str = "docspectra.role_payload_validation.v1"
    validation_id: str
    policy_id: str
    policy_version: str
    validator_version: str
    role: AuthoringRole
    artifact_class: RoleArtifactClass
    payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: str = Field(pattern=r"^passed$")
    validated_at: datetime
