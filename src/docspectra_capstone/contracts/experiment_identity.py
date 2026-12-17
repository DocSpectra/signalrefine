"""Typed identities for a frozen multi-seed experiment execution plan."""

from __future__ import annotations

from pydantic import Field, model_validator

from .base import ContractModel


class ExperimentDependencyIdentity(ContractModel):
    schema_version: str = "docspectra.experiment_dependency_identity.v1"
    path: str
    declaring_path: str
    kind: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class IdentityDerivationEdge(ContractModel):
    schema_version: str = "docspectra.identity_derivation_edge.v1"
    edge_id: str
    edge_kind: str
    input_hashes: list[str]
    output_identity: str
    edge_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExperimentExecutionIdentity(ContractModel):
    schema_version: str = "docspectra.experiment_execution_identity.v1"
    execution_id: str
    block_id: str
    seed: int = Field(ge=0)
    ordinal: int = Field(ge=0, lt=7)
    condition: str
    run_id: str
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    dependency_hashes: dict[str, str]
    derivation_edges: list[IdentityDerivationEdge]
    identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExperimentSeedBlock(ContractModel):
    schema_version: str = "docspectra.experiment_seed_block.v1"
    block_id: str
    seed: int = Field(ge=0)
    run_id: str
    config_path: str
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow_model_policy_path: str
    workflow_model_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    executions: list[ExperimentExecutionIdentity]

    @model_validator(mode="after")
    def validate_execution_block(self) -> "ExperimentSeedBlock":
        if len(self.executions) != 7:
            raise ValueError("each experiment block must contain exactly seven executions")
        if any(item.block_id != self.block_id for item in self.executions):
            raise ValueError("execution block_id does not match its containing block")
        if any(item.seed != self.seed for item in self.executions):
            raise ValueError("execution seed does not match its containing block")
        return self


class ExperimentIdentityPlan(ContractModel):
    schema_version: str = "docspectra.experiment_identity_plan.v1"
    plan_id: str
    canonical_conditions: list[str]
    cross_seed_invariance_allowlist: list[str]
    dependencies: list[ExperimentDependencyIdentity]
    blocks: list[ExperimentSeedBlock]
    executions: list[ExperimentExecutionIdentity]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_plan_shape(self) -> "ExperimentIdentityPlan":
        flattened = [item for block in self.blocks for item in block.executions]
        if flattened != self.executions:
            raise ValueError("executions must be the ordered flattening of blocks")
        if len({item.execution_id for item in flattened}) != len(flattened):
            raise ValueError("execution_id values must be unique")
        return self


class FixtureRetainedSource(ContractModel):
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: str


class ExperimentReadinessFixtureProvenance(ContractModel):
    schema_version: str = "docspectra.experiment_readiness_fixture_provenance.v1"
    fixture_id: str
    retained_sources: list[FixtureRetainedSource]
    expected_typed_identities: dict[str, str]
    minimization_policy: dict[str, str | bool | int]
    minimization_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    exclusions: list[str]
    provenance_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
