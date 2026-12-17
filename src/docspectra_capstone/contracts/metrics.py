"""Typed contracts specific to deterministic metric evaluation."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, JsonValue, model_serializer, model_validator

from .base import ContractModel, omit_default_fields
from .core import MetricFamily


class MetricWarningCode(str, Enum):
    """Stable warning categories emitted by deterministic metrics."""

    ZERO_EDGE_GRAPH = "zero_edge_graph"
    NO_PARAGRAPH_TEXT = "no_paragraph_text"
    NO_SPECIFICITY_CANDIDATE_TEXT = "no_specificity_candidate_text"


class StructuralCondition(str, Enum):
    """Declared structural ablation boundary."""

    TOPOLOGY_ONLY = "structural_topology_only"
    FULL = "structural_full"


class MetricWarning(ContractModel):
    """A stable non-fatal diagnostic from metric evaluation."""

    warning_id: str
    corpus_id: str
    graph_snapshot_id: str
    code: MetricWarningCode
    message: str
    created_at: datetime


class MetricCatalogIdentity(ContractModel):
    """Content-addressed identity for one versioned metric catalog."""

    catalog_name: str
    catalog_version: str
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    entry_count: int = Field(ge=0)


class MetricConfiguration(ContractModel):
    """Effective deterministic configuration persisted with metric output."""

    schema_version: str
    configuration_id: str
    evaluator_version: str
    enabled_families: list[MetricFamily]
    enabled_metrics: list[str] | None = None
    short_section_max_words: int = Field(ge=0)
    long_section_min_words: int = Field(ge=1)
    vague_phrase_catalog: MetricCatalogIdentity
    generic_verb_catalog: MetricCatalogIdentity
    structural_condition: StructuralCondition = StructuralCondition.FULL
    spectral_policy_id: str = "spectral_solver_policy_v1"
    spectral_dense_threshold: int = Field(default=1200, ge=2)
    spectral_solver_tolerance: float = Field(default=1e-7, gt=0.0)
    spectral_max_iterations: int = Field(default=10000, ge=1)
    magnetic_charge: float = Field(default=0.25, ge=0.0, le=0.5)
    dispersion_k: int = Field(default=10, ge=1)
    phase_k: int = Field(default=10, ge=1)
    # S051: the docstyle catalogs (present exactly when the family is enabled)
    # and the link-diagnosis switch; all serialize only when set, so every
    # historical metric_config.json and configuration_id are unchanged.
    docstyle_vagueness_catalog: MetricCatalogIdentity | None = None
    docstyle_constraint_catalog: MetricCatalogIdentity | None = None
    docstyle_pronoun_catalog: MetricCatalogIdentity | None = None
    docstyle_imperative_catalog: MetricCatalogIdentity | None = None
    link_diagnosis: bool = False

    @model_serializer(mode="wrap")
    def _serialize(self, handler):  # type: ignore[no-untyped-def]
        return omit_default_fields(handler(self), self, (
            "docstyle_vagueness_catalog", "docstyle_constraint_catalog", "docstyle_pronoun_catalog",
            "docstyle_imperative_catalog", "link_diagnosis"))  # type: ignore[operator]

    @model_validator(mode="after")
    def validate_thresholds_and_selection(self) -> "MetricConfiguration":
        docstyle_catalogs = (self.docstyle_vagueness_catalog, self.docstyle_constraint_catalog,
                             self.docstyle_pronoun_catalog, self.docstyle_imperative_catalog)
        if (MetricFamily.DOCSTYLE in self.enabled_families) != all(item is not None for item in docstyle_catalogs):
            raise ValueError("docstyle catalogs are present exactly when the docstyle family is enabled")
        if self.long_section_min_words <= self.short_section_max_words:
            raise ValueError(
                "long_section_min_words must exceed short_section_max_words"
            )
        if not self.enabled_families:
            raise ValueError("enabled_families must not be empty")
        if len(set(self.enabled_families)) != len(self.enabled_families):
            raise ValueError("enabled_families must not contain duplicates")
        if self.enabled_metrics is not None and (
            not self.enabled_metrics
            or len(set(self.enabled_metrics)) != len(self.enabled_metrics)
        ):
            raise ValueError(
                "enabled_metrics must be null or a non-empty unique list"
            )
        if self.spectral_policy_id != "spectral_solver_policy_v1":
            raise ValueError("unsupported spectral_policy_id")
        if self.spectral_solver_tolerance != 1e-7:
            raise ValueError(
                "spectral_solver_policy_v1 requires solver tolerance 1e-7"
            )
        if self.magnetic_charge != 0.25:
            raise ValueError(
                "spectral_solver_policy_v1 requires magnetic charge 0.25"
            )
        if self.dispersion_k != 10 or self.phase_k != 10:
            raise ValueError(
                "spectral_solver_policy_v1 requires dispersion_k=10 "
                "and phase_k=10"
            )
        return self


class SpectralSolverCertificate(ContractModel):
    """Compact independently verified certificate for one Hermitian operator."""

    operator_name: str
    operator_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    operator_dtype: str
    solver: str
    solver_converged: bool
    requested_k: int
    returned_count: int
    ncv: int | None = None
    tolerance: float | None = None
    max_iterations: int | None = None
    initial_vector_hash: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    eigenvalues: list[float]
    local_gaps: list[float]
    residual_betas: list[float]
    residual_envelope: float = Field(ge=0.0)
    max_residual_beta: float = Field(ge=0.0)
    hermitian_defect: float = Field(ge=0.0)
    hermitian_envelope: float = Field(ge=0.0)
    orthogonality_defect: float = Field(ge=0.0)
    orthogonality_envelope: float = Field(ge=0.0)
    clusters: list[list[int]]
    conformance_passed: bool

    @model_validator(mode="after")
    def validate_certificate(self) -> "SpectralSolverCertificate":
        count = len(self.eigenvalues)
        if self.returned_count != count:
            raise ValueError("returned_count must match eigenvalue count")
        if len(self.residual_betas) != count:
            raise ValueError("residual_betas must match eigenvalue count")
        if len(self.local_gaps) != max(count - 1, 0):
            raise ValueError("local_gaps must separate adjacent eigenvalues")
        flattened = [index for cluster in self.clusters for index in cluster]
        if flattened != list(range(count)):
            raise ValueError("clusters must partition ordered eigenvalue indices")
        return self


class SpectralDiagnostics(ContractModel):
    """Self-hashed Stage 3 result governed by one numerical policy."""

    schema_version: str
    diagnostics_id: str
    graph_snapshot_id: str
    metric_configuration_id: str
    policy_id: str
    structural_condition: StructuralCondition
    magnetic_charge: float
    dispersion_k: int
    phase_k: int
    dense_threshold: int
    solver_tolerance: float
    combinatorial: SpectralSolverCertificate
    magnetic: SpectralSolverCertificate
    derived_metrics: dict[str, JsonValue]
    downstream_stability_passed: bool
    conformance_passed: bool
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_gate(self) -> "SpectralDiagnostics":
        if self.structural_condition != StructuralCondition.FULL:
            raise ValueError("spectral diagnostics require structural_full")
        if (
            self.policy_id != "spectral_solver_policy_v1"
            or self.magnetic_charge != 0.25
            or self.dispersion_k != 10
            or self.phase_k != 10
            or self.solver_tolerance != 1e-7
        ):
            raise ValueError(
                "spectral diagnostics do not match spectral_solver_policy_v1"
            )
        if self.conformance_passed != (
            self.combinatorial.conformance_passed
            and self.magnetic.conformance_passed
            and self.downstream_stability_passed
        ):
            raise ValueError("conformance_passed does not match certificate gates")
        return self
