"""Typed set-level contracts for corpus-to-selection derivation."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, model_validator

from .base import ContractModel


class DerivationStage(str, Enum):
    CORPUS = "corpus_snapshot"
    GRAPH = "graph_snapshot"
    METRICS = "metric_observation_set"
    FINDINGS = "finding_set"
    SELECTION = "selection_set"


class NamedIdentityHash(ContractModel):
    """One canonically ordered configuration, policy, or artifact digest."""

    name: str
    identity: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CandidateTargetSelection(ContractModel):
    """Complete diagnostic targets retained for one authoring path."""

    candidate_id: str
    authoring_path: str
    primary_target_id: str
    primary_target_binding_id: str
    target_ids: list[str]
    target_binding_ids: list[str]
    finding_ids: list[str]

    @model_validator(mode="after")
    def validate_complete_targets(self) -> "CandidateTargetSelection":
        for field_name in ("target_ids", "target_binding_ids", "finding_ids"):
            values = getattr(self, field_name)
            if not values or values != sorted(set(values)):
                raise ValueError(f"{field_name} must be non-empty, sorted, and unique")
        if self.primary_target_id not in self.target_ids:
            raise ValueError("primary target must be retained in target_ids")
        if self.primary_target_binding_id not in self.target_binding_ids:
            raise ValueError(
                "primary target binding must be retained in target_binding_ids"
            )
        return self


class DerivationSetManifest(ContractModel):
    """Self-hashed scientific set plus the complete PRE-S019e DAG."""

    schema_version: str = "docspectra.derivation_set.v1"
    stage: DerivationStage
    set_id: str
    corpus_id: str
    corpus_snapshot_id: str
    graph_snapshot_id: str | None = None
    metric_observation_set_id: str | None = None
    finding_set_id: str | None = None
    selection_set_id: str | None = None
    transformation_policy_id: str
    transformation_version: str
    ordered_input_ids: list[str]
    ordered_output_ids: list[str]
    configuration_hashes: list[NamedIdentityHash]
    policy_hashes: list[NamedIdentityHash]
    artifact_hashes: list[NamedIdentityHash]
    record_ids: list[str]
    complete_finding_ids: list[str] = Field(default_factory=list)
    complete_target_binding_ids: list[str] = Field(default_factory=list)
    nonauthorable_finding_ids: list[str] = Field(default_factory=list)
    candidate_targets: list[CandidateTargetSelection] = Field(default_factory=list)
    identity_dag_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_canonical_shape(self) -> "DerivationSetManifest":
        for field_name in (
            "ordered_input_ids",
            "ordered_output_ids",
            "record_ids",
            "complete_finding_ids",
            "complete_target_binding_ids",
            "nonauthorable_finding_ids",
        ):
            values = getattr(self, field_name)
            if values != sorted(set(values)):
                raise ValueError(f"{field_name} must be sorted and unique")
        for field_name in (
            "configuration_hashes",
            "policy_hashes",
            "artifact_hashes",
        ):
            values = getattr(self, field_name)
            names = [item.name for item in values]
            if names != sorted(set(names)):
                raise ValueError(f"{field_name} must be name-sorted and unique")
        candidate_ids = [item.candidate_id for item in self.candidate_targets]
        if candidate_ids != sorted(set(candidate_ids)):
            raise ValueError("candidate_targets must be candidate-ID sorted")
        required = {
            DerivationStage.CORPUS: (False, False, False, False),
            DerivationStage.GRAPH: (True, False, False, False),
            DerivationStage.METRICS: (True, True, False, False),
            DerivationStage.FINDINGS: (True, True, True, False),
            DerivationStage.SELECTION: (True, True, True, True),
        }[self.stage]
        actual = (
            self.graph_snapshot_id is not None,
            self.metric_observation_set_id is not None,
            self.finding_set_id is not None,
            self.selection_set_id is not None,
        )
        if actual != required:
            raise ValueError(f"{self.stage.value} has an invalid stage identity shape")
        stage_value = {
            DerivationStage.CORPUS: self.corpus_snapshot_id,
            DerivationStage.GRAPH: self.graph_snapshot_id,
            DerivationStage.METRICS: self.metric_observation_set_id,
            DerivationStage.FINDINGS: self.finding_set_id,
            DerivationStage.SELECTION: self.selection_set_id,
        }[self.stage]
        if self.set_id != stage_value:
            raise ValueError("set_id must equal the stage-specific identity")
        return self
