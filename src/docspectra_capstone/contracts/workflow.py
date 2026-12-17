"""Strict contracts for local governed workflow conformance."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
import hashlib
import json

from pydantic import Field, JsonValue, model_serializer, model_validator

from .base import ContractModel, omit_default_fields
from .core import ACTION_SPACES, APPEND_ONLY_ACTION_SPACE, RunStatus
from .metrics import StructuralCondition


class WorkflowConditionId(str, Enum):
    BASELINE = "baseline"
    LIGHTWEIGHT_ONLY = "lightweight_only"
    STRUCTURAL_FULL = "structural_full"
    SPECIFICITY_ONLY = "specificity_only"
    COMBINED = "combined"
    FRONTIER_DIRECT = "frontier_direct"
    STRUCTURAL_TOPOLOGY_ONLY = "structural_topology_only"
    # S051: the EXP-5 workflow conditions (docstyle lane; structural lane under
    # the fragment-aware link rule). Optional extensions after the canonical
    # seven; a config lists them only when its lane_configs bind them.
    DOCSTYLE_ONLY = "docstyle_only"
    STRUCTURAL_ONLY = "structural_only"


CANONICAL_CONDITION_ORDER = [
    WorkflowConditionId.BASELINE,
    WorkflowConditionId.LIGHTWEIGHT_ONLY,
    WorkflowConditionId.STRUCTURAL_FULL,
    WorkflowConditionId.SPECIFICITY_ONLY,
    WorkflowConditionId.COMBINED,
    WorkflowConditionId.FRONTIER_DIRECT,
    WorkflowConditionId.STRUCTURAL_TOPOLOGY_ONLY,
]
S051_EXTENSION_CONDITIONS = [
    WorkflowConditionId.DOCSTYLE_ONLY,
    WorkflowConditionId.STRUCTURAL_ONLY,
]


class WorkflowConditionKind(str, Enum):
    CONTROL = "control"
    GOVERNED = "governed"


class WorkflowStepStatus(str, Enum):
    PLANNED = "planned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"


class WorkflowConfigSource(ContractModel):
    schema_version: str = "docspectra.workflow_conformance_config.v1"
    workflow_id: str
    workflow_version: str
    run_id: str
    development_only: bool
    source_fixture: str
    docs_root: str
    created_at: datetime
    conditions: list[WorkflowConditionId]
    metric_config_full: str
    metric_config_topology_only: str
    rule_catalog: str
    selection_config: str
    researcher_config: str
    authoring_config: str
    frontier_direct_config: str
    lane_configs: dict[WorkflowConditionId, str]
    observability_budget: str
    personal_profile: str
    workflow_model_policy: str
    inference_model_policy: str
    inference_budget: str
    inference_prompt: str
    inference_estimated_input_tokens: int = Field(ge=0)
    inference_max_output_tokens: int = Field(gt=0)
    max_approved_patches: int = Field(ge=0)
    # S027: the refinement action space every authoring lane of this workflow
    # runs under; ``append_only_v1`` is EXP-1 and the default.
    action_space: str = APPEND_ONLY_ACTION_SPACE

    @model_validator(mode="after")
    def validate_scope(self) -> "WorkflowConfigSource":
        if not self.development_only:
            raise ValueError("S012 workflow must be development_only")
        if self.action_space not in ACTION_SPACES:
            raise ValueError(f"unknown workflow action_space: {self.action_space}")
        canonical = len(CANONICAL_CONDITION_ORDER)
        extensions = self.conditions[canonical:]
        if self.conditions[:canonical] != CANONICAL_CONDITION_ORDER or extensions != [
            item for item in S051_EXTENSION_CONDITIONS if item in extensions
        ]:
            raise ValueError("conditions must use the canonical S012 order")
        guided = {
            WorkflowConditionId.LIGHTWEIGHT_ONLY,
            WorkflowConditionId.STRUCTURAL_FULL,
            WorkflowConditionId.SPECIFICITY_ONLY,
            WorkflowConditionId.COMBINED,
            WorkflowConditionId.STRUCTURAL_TOPOLOGY_ONLY,
            *extensions,
        }
        if set(self.lane_configs) != guided:
            raise ValueError("lane_configs must cover the five governed conditions")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return self

    @model_serializer(mode="wrap")
    def serialize_without_default_action(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, ("action_space",))  # type: ignore[operator]


class WorkflowStepRecord(ContractModel):
    schema_version: str = "docspectra.workflow_step.v1"
    step_id: str
    step_name: str
    condition_id: WorkflowConditionId | None = None
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_hashes: dict[str, str]
    status: WorkflowStepStatus
    attempt_number: int = Field(ge=1)
    created_at: datetime
    failure_stage: str | None = None
    failure_reason: str | None = None
    resume_decision: str = "new_execution"
    record_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )

    @model_validator(mode="after")
    def validate_terminal_state(self) -> "WorkflowStepRecord":
        failed = self.status in {
            WorkflowStepStatus.FAILED,
            WorkflowStepStatus.INCOMPLETE,
        }
        if failed != bool(self.failure_stage and self.failure_reason):
            raise ValueError(
                "failed or incomplete workflow steps require failure details"
            )
        if self.record_hash is not None:
            payload = self.model_dump(
                mode="json",
                exclude={"record_hash", "metadata"},
            )
            encoded = json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            if self.record_hash != hashlib.sha256(encoded).hexdigest():
                raise ValueError("workflow step record_hash does not match")
        return self


class WorkflowCheckpoint(ContractModel):
    schema_version: str = "docspectra.workflow_checkpoint.v1"
    run_id: str
    workflow_id: str
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    steps: list[WorkflowStepRecord]
    created_at: datetime
    manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )

    @model_validator(mode="after")
    def validate_steps(self) -> "WorkflowCheckpoint":
        names = [item.step_name for item in self.steps]
        if len(names) != len(set(names)):
            raise ValueError("checkpoint step names must be unique")
        if self.manifest_hash is not None:
            payload = self.model_dump(
                mode="json",
                exclude={"manifest_hash", "metadata"},
            )
            encoded = json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            if self.manifest_hash != hashlib.sha256(encoded).hexdigest():
                raise ValueError("workflow checkpoint manifest_hash does not match")
        return self


class WorkflowConditionRecord(ContractModel):
    schema_version: str = "docspectra.workflow_condition.v1"
    condition_id: WorkflowConditionId
    condition_kind: WorkflowConditionKind
    run_id: str
    lane_mode: str | None = None
    structural_condition: StructuralCondition | None = None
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
    candidate_identity: str | None = None
    candidate_identity_dag_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    candidate_branch: str
    candidate_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    candidate_tree: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    candidate_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observability_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    call_set_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    observed_model_identity_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    observed_model_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    applied_patch_count: int = Field(ge=0)
    artifact_root: str
    status: RunStatus

    @model_validator(mode="after")
    def validate_kind(self) -> "WorkflowConditionRecord":
        proof_fields = (
            self.source_identity_id,
            self.source_identity_manifest_hash,
            self.source_git_dag_manifest_hash,
            self.prepared_baseline_commit,
            self.prepared_baseline_tree,
            self.candidate_identity,
            self.candidate_identity_dag_manifest_hash,
        )
        if any(value is not None for value in proof_fields):
            if any(value is None for value in proof_fields):
                raise ValueError("workflow source/Git proof bindings must be complete")
            if self.source_commit != self.prepared_baseline_commit:
                raise ValueError(
                    "source_commit is the prepared-baseline compatibility alias"
                )
        if self.condition_kind is WorkflowConditionKind.CONTROL:
            if self.lane_mode is not None or self.structural_condition is not None:
                raise ValueError("control conditions cannot declare a signal lane")
            if self.observability_manifest_hash is not None:
                raise ValueError("control conditions do not run governed finalization")
            if self.applied_patch_count:
                raise ValueError("S012 control conditions must be no-change branches")
            if (
                self.observed_model_identity_hash is not None
                or self.observed_model_digest is not None
            ):
                raise ValueError("control conditions cannot claim observed model identity")
        elif self.lane_mode is None or self.observability_manifest_hash is None:
            raise ValueError("governed conditions require lane and observability data")
        if (
            self.schema_version == "docspectra.workflow_condition.v2"
            and self.call_set_manifest_hash is None
        ):
            raise ValueError("v2 condition records require an exact call set")
        if (self.observed_model_identity_hash is None) != (
            self.observed_model_digest is None
        ):
            raise ValueError(
                "observed model identity hash and digest must be jointly available"
            )
        return self


class AuthoringIsolationScan(ContractModel):
    schema_version: str = "docspectra.authoring_isolation_scan.v1"
    scanned_files: list[str]
    forbidden_fields: list[str]
    passed: bool
    created_at: datetime


class WorkflowRunSummary(ContractModel):
    schema_version: str = "docspectra.workflow_run_summary.v1"
    run_id: str
    workflow_id: str
    development_only: bool
    status: RunStatus
    completed_conditions: list[WorkflowConditionId]
    failed_conditions: list[WorkflowConditionId]
    completed_steps: list[str]
    local_inference_backend: str
    local_inference_policy_id: str
    authoring_isolation_passed: bool
    total_applied_patches: int = Field(ge=0)
    observed_model_identity_hashes: dict[str, str] = Field(default_factory=dict)
    selected_condition: WorkflowConditionId | None = None
    created_at: datetime

    @model_validator(mode="after")
    def validate_completion(self) -> "WorkflowRunSummary":
        if self.status is RunStatus.COMPLETED:
            expected_conditions = (
                [self.selected_condition]
                if self.selected_condition is not None
                else CANONICAL_CONDITION_ORDER
            )
            if self.completed_conditions != expected_conditions:
                raise ValueError("completed run must contain every canonical condition")
            if self.failed_conditions:
                raise ValueError("completed run cannot contain failed conditions")
            if not self.authoring_isolation_passed:
                raise ValueError("completed run requires a passing isolation scan")
        return self


class WorkflowConformanceManifest(ContractModel):
    schema_version: str = "docspectra.workflow_conformance_manifest.v1"
    workflow_id: str
    workflow_version: str
    run_id: str
    development_only: bool
    source_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    source_identity_id: str | None = None
    source_identity_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    source_git_dag_manifest_hash: str | None = Field(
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
    upstream_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    upstream_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    corpus_id: str | None = None
    corpus_snapshot_id: str
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_condition: WorkflowConditionId | None = None
    condition_records: list[WorkflowConditionRecord]
    inference_artifact_hashes: dict[str, str]
    output_artifact_hashes: dict[str, str]
    run_status_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_conditions(self) -> "WorkflowConformanceManifest":
        proof_fields = (
            self.source_identity_manifest_hash,
            self.source_git_dag_manifest_hash,
            self.upstream_source_commit,
            self.upstream_source_tree,
            self.translated_execution_commit,
            self.translated_execution_tree,
        )
        if any(value is not None for value in proof_fields):
            if self.source_identity_id is None or any(
                value is None for value in proof_fields
            ):
                raise ValueError(
                    "workflow conformance source/Git bindings must be complete"
                )
            if self.source_commit != self.translated_execution_commit:
                raise ValueError(
                    "workflow source_commit is the translated-execution alias"
                )
            if self.upstream_commit != self.upstream_source_commit:
                raise ValueError(
                    "workflow upstream_commit is the upstream-source alias"
                )
            if self.upstream_tree != self.upstream_source_tree:
                raise ValueError(
                    "workflow upstream_tree is the upstream-source-tree alias"
                )
            if self.translated_tree != self.translated_execution_tree:
                raise ValueError(
                    "workflow translated_tree is the translated-tree alias"
                )
        expected_conditions = (
            [self.selected_condition]
            if self.selected_condition is not None
            else CANONICAL_CONDITION_ORDER
        )
        if [item.condition_id for item in self.condition_records] != expected_conditions:
            raise ValueError("condition records must use canonical S012 order")
        if not self.development_only:
            raise ValueError("S012 manifest must remain development-only")
        return self

    @model_serializer(mode="wrap")
    def serialize_with_legacy_compatibility(self, handler: object) -> object:
        data = handler(self)  # type: ignore[operator]
        if (
            self.schema_version == "docspectra.workflow_conformance_manifest.v1"
            and self.source_git_dag_manifest_hash is None
        ):
            for field_name in (
                "source_identity_manifest_hash",
                "source_git_dag_manifest_hash",
                "upstream_source_commit",
                "upstream_source_tree",
                "translated_execution_commit",
                "translated_execution_tree",
            ):
                data.pop(field_name, None)
        return data


class WorkflowPause(ContractModel):
    """Non-final result returned by an explicit stop-after test hook."""

    run_id: str
    completed_steps: list[str]
    next_step: str | None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
