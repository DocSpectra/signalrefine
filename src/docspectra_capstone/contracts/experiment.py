"""Strict contracts for reproducible multi-condition experiment runs."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pydantic import Field, model_validator

from .base import ContractModel
from .workflow import CANONICAL_CONDITION_ORDER, WorkflowConditionId


class ConditionRunStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ConditionFixture(ContractModel):
    condition_id: WorkflowConditionId
    branch_ref: str
    branch_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    branch_tree: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    evaluation_partition_id: str
    evaluation_partition_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: ConditionRunStatus = ConditionRunStatus.COMPLETED
    retrieval_metrics: dict[str, float] = Field(default_factory=dict)
    accepted_patches: int = Field(default=0, ge=0)
    rejected_patches: int = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)
    runtime_seconds: float = Field(default=0.0, ge=0.0)
    failure_reason: str | None = None

    @model_validator(mode="after")
    def validate_status(self) -> "ConditionFixture":
        if self.status is ConditionRunStatus.COMPLETED and self.failure_reason:
            raise ValueError("completed fixtures cannot declare failure_reason")
        if self.status is not ConditionRunStatus.COMPLETED and not self.failure_reason:
            raise ValueError("non-completed fixtures require failure_reason")
        return self


class ExperimentRunnerConfig(ContractModel):
    schema_version: str = "docspectra.experiment_runner_config.v1"
    runner_id: str
    runner_version: str
    experiment_id: str
    development_only: bool
    created_at: datetime
    replication_count: int = Field(ge=1)
    retry_limit: int = Field(default=1, ge=0)
    conditions: list[WorkflowConditionId]
    fixtures: list[ConditionFixture]

    @model_validator(mode="after")
    def validate_inventory(self) -> "ExperimentRunnerConfig":
        if not self.development_only:
            raise ValueError("S017 fixture runner must be development_only")
        if self.conditions != CANONICAL_CONDITION_ORDER:
            raise ValueError("conditions must use the canonical experiment order")
        if [item.condition_id for item in self.fixtures] != self.conditions:
            raise ValueError("fixtures must exactly match canonical conditions")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        partitions = {
            (item.evaluation_partition_id, item.evaluation_partition_hash)
            for item in self.fixtures
        }
        if len(partitions) != 1:
            raise ValueError("all conditions must reference one evaluation partition")
        return self


class ConditionRunRecord(ContractModel):
    schema_version: str = "docspectra.condition_run_record.v1"
    condition_id: WorkflowConditionId
    replication_index: int = Field(ge=1)
    condition_run_id: str
    replication_id: str
    status: ConditionRunStatus
    attempts: int = Field(ge=1)
    output_root: str
    branch_ref: str
    branch_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    branch_tree: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    evaluation_partition_id: str
    evaluation_partition_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    retrieval_metrics: dict[str, float]
    accepted_patches: int = Field(ge=0)
    rejected_patches: int = Field(ge=0)
    tokens_used: int = Field(ge=0)
    runtime_seconds: float = Field(ge=0.0)
    failure_reason: str | None = None
    created_at: datetime
    record_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class BranchInventoryRecord(ContractModel):
    condition_id: WorkflowConditionId
    branch_ref: str
    branch_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    branch_tree: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    condition_run_ids: list[str]


class BranchSetInventory(ContractModel):
    schema_version: str = "docspectra.branch_set_inventory.v1"
    experiment_id: str
    required_condition_ids: list[WorkflowConditionId]
    branches: list[BranchInventoryRecord]
    complete: bool
    evaluation_partition_id: str
    evaluation_partition_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_complete(self) -> "BranchSetInventory":
        observed = [item.condition_id for item in self.branches]
        if self.required_condition_ids != CANONICAL_CONDITION_ORDER:
            raise ValueError("required conditions must use canonical order")
        if observed != self.required_condition_ids or not self.complete:
            raise ValueError("branch inventory must be complete and canonical")
        return self


class ExperimentRunStatusSummary(ContractModel):
    schema_version: str = "docspectra.run_status_summary.v1"
    experiment_id: str
    total_runs: int = Field(ge=0)
    completed_runs: int = Field(ge=0)
    failed_runs: int = Field(ge=0)
    incomplete_runs: int = Field(ge=0)
    budget_exhausted_runs: int = Field(ge=0)
    complete_branch_inventory: bool
    held_out_revealed: bool
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


# Registered accounting is distinct from the historical development fixture.
