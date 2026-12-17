"""Strict cross-stage observability and budgeting contracts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, JsonValue, model_validator

from .base import ContractModel
from .core import BudgetDecisionType, RunStatus
from .execution import CapabilityStatus


class RunValidity(str, Enum):
    VALID = "valid"
    DEGRADED = "degraded"
    INVALID = "invalid"


class AttemptDisposition(str, Enum):
    EXECUTED = "executed"
    RETRY = "retry"
    DEDUPLICATED = "deduplicated"
    EXHAUSTED = "exhausted"


class ObservabilityBudgetPolicy(ContractModel):
    schema_version: str = "docspectra.observability_budget_policy.v1"
    policy_id: str
    policy_version: str
    max_input_tokens: int = Field(ge=0)
    max_output_tokens: int = Field(ge=0)
    max_total_tokens: int = Field(ge=0)
    max_estimated_cost_usd: float = Field(ge=0.0)
    max_model_runtime_ms: float = Field(ge=0.0)
    max_attempts_per_task: int = Field(ge=1)
    input_cost_per_million_usd: dict[str, float]
    output_cost_per_million_usd: dict[str, float]

    @model_validator(mode="after")
    def validate_prices(self) -> "ObservabilityBudgetPolicy":
        if any(value < 0 for value in self.input_cost_per_million_usd.values()):
            raise ValueError("input token prices must be non-negative")
        if any(value < 0 for value in self.output_cost_per_million_usd.values()):
            raise ValueError("output token prices must be non-negative")
        return self


class CapabilityDecisionRecord(ContractModel):
    schema_version: str = "docspectra.capability_decision.v1"
    capability_decision_id: str
    execution_id: str
    capability: str
    status: CapabilityStatus
    required: bool
    admitted: bool
    reason: str
    created_at: datetime


class TaskAttemptRecord(ContractModel):
    schema_version: str = "docspectra.task_attempt.v1"
    task_attempt_id: str
    task_key: str
    invocation_id: str
    idempotency_key: str
    attempt_number: int = Field(ge=1)
    disposition: AttemptDisposition
    status: RunStatus
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    created_at: datetime


class CostSummary(ContractModel):
    schema_version: str = "docspectra.cost_summary.v1"
    invocation_count: int = Field(ge=0)
    admitted_invocation_count: int = Field(ge=0)
    deferred_invocation_count: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    model_runtime_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)
    budget_exhausted: bool


class RunStatusSummary(ContractModel):
    schema_version: str = "docspectra.run_status_summary.v1"
    run_id: str
    experiment_id: str
    execution_id: str
    trace_id: str
    validity: RunValidity
    status: RunStatus
    record_counts: dict[str, int]
    missing_records: list[str]
    invalid_reasons: list[str]
    redacted_fields: list[str]
    budget_exhausted: bool
    experiment_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_branch_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    condition_call_set_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    created_at: datetime

    @model_validator(mode="after")
    def validate_lists(self) -> "RunStatusSummary":
        for name in ("missing_records", "invalid_reasons", "redacted_fields"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        if self.validity == RunValidity.VALID and (
            self.missing_records or self.invalid_reasons
        ):
            raise ValueError("valid runs cannot carry missing or invalid records")
        return self


class ObservabilityManifest(ContractModel):
    schema_version: str = "docspectra.observability_manifest.v1"
    run_id: str
    experiment_id: str
    execution_id: str
    trace_id: str
    source_artifact_hashes: dict[str, str]
    output_artifact_hashes: dict[str, str]
    policy_id: str
    policy_version: str
    condition_call_set_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class BudgetAdmission(ContractModel):
    invocation_id: str
    decision: BudgetDecisionType
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)
    remaining_tokens: int = Field(ge=0)
    reason: str
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
