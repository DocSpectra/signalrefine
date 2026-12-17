"""Typed PRE-S019c readiness evidence."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, model_validator

from .base import ContractModel


class ReadinessVerdict(str, Enum):
    READY_FOR_ROOT_REVIEW = "ready_for_root_review"
    NOT_READY = "not_ready"


class ReadinessGate(ContractModel):
    gate_id: str
    passed: bool
    evidence: list[str]
    failure_reason: str | None = None

    @model_validator(mode="after")
    def validate_result(self) -> "ReadinessGate":
        if self.passed == (self.failure_reason is not None):
            raise ValueError("failed gates require one reason; passed gates require none")
        if not self.evidence:
            raise ValueError("readiness gates require evidence")
        return self


class PreS019cReadinessManifest(ContractModel):
    schema_version: str = "docspectra.pre_s019c_readiness_manifest.v1"
    readiness_id: str
    development_only: bool
    canonical_condition_ids: list[str]
    predecessor_gate_ids: list[str]
    gates: list[ReadinessGate]
    scientific_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    double_run_hashes: list[str]
    failure_classifications: list[str]
    forbidden_actions: dict[str, bool]
    residual_risks: list[str]
    machine_verdict: ReadinessVerdict
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_readiness(self) -> "PreS019cReadinessManifest":
        if self.development_only is not True:
            raise ValueError("PRE-S019c readiness must remain development-only")
        if [item.gate_id for item in self.gates] != sorted(
            set(item.gate_id for item in self.gates)
        ):
            raise ValueError("readiness gates must be gate-ID sorted and unique")
        ready = all(item.passed for item in self.gates)
        if ready != (
            self.machine_verdict is ReadinessVerdict.READY_FOR_ROOT_REVIEW
        ):
            raise ValueError("machine verdict must fail closed over every gate")
        if any(self.forbidden_actions.values()):
            raise ValueError("readiness evidence cannot record a forbidden action")
        return self
