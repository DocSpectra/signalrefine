"""Typed final readiness evidence for a compiled experiment plan."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from docspectra_capstone.artifacts import sha256_json

from .base import ContractModel
from .development_evaluation import CandidateEvaluationBinding


class ScientificExecutionProjection(ContractModel):
    """Root-independent scientific identity emitted at producer boundaries."""

    schema_version: str = "docspectra.scientific_execution_projection.v1"
    policy_id: str = "scientific-projection-field-policy-v1"
    policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_id: str
    execution_identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    condition: str
    seed: int = Field(ge=0)
    workflow: dict[str, Any]
    frozen_branch: dict[str, Any]
    replay: dict[str, Any]
    evaluator_transaction_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    projection_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_projection_hash(self) -> "ScientificExecutionProjection":
        payload = self.model_dump(
            mode="json", exclude={"projection_hash", "metadata"}
        )
        if self.projection_hash != sha256_json(payload):
            raise ValueError("scientific projection_hash does not match")
        return self


class ExperimentExecutionWitness(ContractModel):
    schema_version: str = "docspectra.experiment_execution_witness.v1"
    execution_id: str
    identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    condition: str
    seed: int = Field(ge=0)
    workflow_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    freeze_branch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    replay_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    scientific_projection: ScientificExecutionProjection
    candidate_evaluation_binding: CandidateEvaluationBinding
    operational_audit_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_dispatch_count: int = Field(ge=0)
    docker_dispatch_count: int = Field(ge=0)
    inner_components: list[str]


class ExperimentReadinessGate(ContractModel):
    gate_id: str
    passed: bool
    evidence_hashes: list[str]
    failure_reason: str | None = None

    @model_validator(mode="after")
    def validate_gate(self) -> "ExperimentReadinessGate":
        if self.passed == (self.failure_reason is not None):
            raise ValueError("failed gates require one reason; passed gates require none")
        return self


class ExperimentReadinessManifest(ContractModel):
    schema_version: str = "docspectra.experiment_readiness_manifest.v1"
    readiness_id: str
    development_only: bool
    plan_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    fixture_provenance_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    block_count: int = Field(ge=0)
    execution_count: int = Field(ge=0)
    upstream_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    translated_execution_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_dispatch_counts: dict[str, int]
    docker_dispatch_count: int = Field(ge=0)
    inner_component_witness_count: int = Field(ge=0)
    candidate_binding_count: int = Field(ge=0)
    unique_candidate_binding_count: int = Field(ge=0)
    candidate_continuity_pass_count: int = Field(ge=0)
    witnesses: list[ExperimentExecutionWitness]
    gates: list[ExperimentReadinessGate]
    double_run_hashes: list[str]
    double_run_byte_identical: bool
    forbidden_actions: dict[str, bool]
    residual_risks: list[str]
    machine_verdict: Literal["ready_for_root_review", "not_ready"]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_fail_closed_verdict(self) -> "ExperimentReadinessManifest":
        ready = (
            self.development_only
            and self.block_count == 3
            and self.execution_count == 21
            and len(self.witnesses) == 21
            and self.candidate_binding_count == 21
            and self.unique_candidate_binding_count == 21
            and self.candidate_continuity_pass_count == 21
            and all(item.passed for item in self.gates)
            and self.double_run_byte_identical
            and not any(self.forbidden_actions.values())
        )
        if ready != (self.machine_verdict == "ready_for_root_review"):
            raise ValueError("machine verdict must fail closed over all readiness gates")
        return self
