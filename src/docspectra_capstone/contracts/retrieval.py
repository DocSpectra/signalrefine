"""Typed boundary records for pinned Retrieval Arena evaluation."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, JsonValue, model_validator

from .base import ContractModel
from .core import RetrievalCondition, RunStatus
from .ingestion import GitTreeEntry

SHA256_PATTERN = r"^[0-9a-f]{64}$"
GIT_OBJECT_PATTERN = r"^[0-9a-f]{40,64}$"


class ReplayStatus(str, Enum):
    MATCHED_EXACTLY = "MATCHED_EXACTLY"
    MATCHED_WITH_DIFFERENCES = "MATCHED_WITH_DIFFERENCES"
    INCOMPLETE = "INCOMPLETE"
    MISMATCHED = "MISMATCHED"


class EvaluationProfile(str, Enum):
    OPERATIONAL_AUTOMATIC = "operational_automatic"
    SCIENTIFIC_CALIBRATION = "scientific_calibration"


class LineageMappingShape(str, Enum):
    ONE_TO_ONE = "one_to_one"
    SPLIT = "split"
    CONSOLIDATION = "consolidation"


class FrozenCorpusBinding(ContractModel):
    """A complete, derived binding from one frozen Git execution to corpus bytes."""

    repository: str
    docs_root: str
    experiment_id: str
    corpus_id: str
    condition_id: str
    execution_id: str | None = None
    seed: int | None = None
    branch_id: str
    branch_ref: str
    commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_identity_id: str
    corpus_snapshot_id: str
    tracked_inventory: list[GitTreeEntry]
    tracked_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_branch_manifest_path: str | None = None
    candidate_branch_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    supervisor_approval_hash: str = Field(pattern=SHA256_PATTERN)
    branch_freeze_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    binding_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_binding(self) -> "FrozenCorpusBinding":
        paths = [item.path for item in self.tracked_inventory]
        if paths != sorted(set(paths)):
            raise ValueError("tracked inventory must be path-sorted and unique")
        if (self.execution_id is None) != (self.seed is None):
            raise ValueError("seeded bindings require both execution_id and seed")
        if self.condition_id == "baseline" and self.candidate_branch_manifest_hash:
            raise ValueError("baseline cannot bind a candidate branch manifest")
        if (self.candidate_branch_manifest_path is None) != (
            self.candidate_branch_manifest_hash is None
        ):
            raise ValueError("candidate manifest path and hash must be jointly available")
        payload = self.model_dump(mode="json")
        declared = payload.pop("binding_hash")
        from docspectra_capstone.artifacts import sha256_json

        if declared != sha256_json(payload):
            raise ValueError("frozen corpus binding hash does not match")
        return self


class DatasetPreparationRequest(ContractModel):
    schema_version: str = "docspectra.dataset_preparation_request.v1"
    dataset_id: str
    experiment_id: str
    corpus_id: str
    condition: RetrievalCondition
    source_repo: str
    docs_root: str
    candidate_branch_manifest_path: str | None = None
    execution_id: str | None = None
    seed: int | None = None
    graph_snapshot_id: str | None = None
    graph_transformation_version: str | None = None
    graph_transformation_manifest_path: str | None = None
    held_out_records_path: str
    query_set_id: str
    support_surface_id: str
    support_surface_manifest_path: str
    isolation_record_path: str
    sealed_evaluation_manifest_path: str
    branch_freeze_manifest_path: str
    reveal_state_path: str
    graph_edges_path: str | None = None

    @model_validator(mode="after")
    def validate_frozen_source(self) -> "DatasetPreparationRequest":
        if (self.execution_id is None) != (self.seed is None):
            raise ValueError("seeded dataset requests require execution_id and seed")
        if self.condition is RetrievalCondition.BASELINE:
            if self.candidate_branch_manifest_path is not None:
                raise ValueError("baseline cannot accept a candidate branch manifest")
        elif self.candidate_branch_manifest_path is None:
            raise ValueError("candidate dataset requires a branch manifest")
        return self


class DatasetPreparationManifest(ContractModel):
    schema_version: str = "docspectra.dataset_preparation_manifest.v1"
    dataset_id: str
    experiment_id: str
    corpus_id: str
    condition: RetrievalCondition
    corpus_snapshot_id: str
    source_identity_id: str
    frozen_binding: FrozenCorpusBinding
    frozen_binding_hash: str = Field(pattern=SHA256_PATTERN)
    graph_snapshot_id: str | None = None
    graph_transformation_version: str | None = None
    graph_transformation_manifest_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    query_set_id: str
    query_set_hash: str = Field(pattern=SHA256_PATTERN)
    support_surface_id: str
    support_surface_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    held_out_records_hash: str = Field(pattern=SHA256_PATTERN)
    document_id_map_hash: str = Field(pattern=SHA256_PATTERN)
    artifact_hashes: dict[str, str]
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_artifacts(self) -> "DatasetPreparationManifest":
        if (
            self.corpus_snapshot_id != self.frozen_binding.corpus_snapshot_id
            or self.source_identity_id != self.frozen_binding.source_identity_id
            or self.frozen_binding_hash != self.frozen_binding.binding_hash
        ):
            raise ValueError("dataset identity must be derived from frozen binding")
        required = {"answers.jsonl", "document_id_map.jsonl", "questions.jsonl"}
        if not required.issubset(self.artifact_hashes):
            raise ValueError("dataset artifact hashes omit a required CIKM artifact")
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in self.artifact_hashes.values()
        ):
            raise ValueError("dataset artifact hashes must be lowercase SHA-256")
        if (self.graph_snapshot_id is None) != (
            self.graph_transformation_version is None
        ):
            raise ValueError(
                "graph snapshot and transformation version must be jointly available"
            )
        if (self.graph_snapshot_id is None) != (
            self.graph_transformation_manifest_hash is None
        ):
            raise ValueError(
                "graph snapshot and transformation manifest must be jointly available"
            )
        return self


class GraphTransformationManifest(ContractModel):
    schema_version: str = "docspectra.graph_transformation_manifest.v1"
    graph_snapshot_id: str
    corpus_snapshot_id: str
    transformation_version: str
    artifact_hashes: dict[str, str]
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)


class SupportSurfaceManifest(ContractModel):
    schema_version: str = "docspectra.support_surface_manifest.v1"
    support_surface_id: str
    query_set_id: str
    query_set_hash: str = Field(pattern=SHA256_PATTERN)
    source_records_hash: str = Field(pattern=SHA256_PATTERN)
    support_target_count: int = Field(ge=0)
    artifact_hashes: dict[str, str]
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)


class RetrievalAdapterPolicy(ContractModel):
    schema_version: str = "docspectra.retrieval_adapter_policy.v1"
    policy_id: str
    compatibility_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    replay_lineage_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    metric_schema_version: str
    declared_metrics: list[str]
    required_runner_artifacts: list[str]

    @model_validator(mode="after")
    def validate_policy(self) -> "RetrievalAdapterPolicy":
        for name in ("declared_metrics", "required_runner_artifacts"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        return self


class RetrievalArenaV2Binding(ContractModel):
    """Exact external ranked-scoring implementation and scientific policy."""

    schema_version: str = "docspectra.retrieval_arena_v2_binding.v1"
    retrieval_arena_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    retrieval_arena_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    metric_schema_version: str = "retrieval_arena.ranked_metrics.v2"
    context_item_budget_k: int = Field(ge=1)
    primary_metric: str = "evidence_recall_at_k"
    declared_metrics: list[str]
    engine_name: str = "ir_measures"
    engine_version: str = "0.4.3"
    engine_artifact_sha256: str = Field(pattern=SHA256_PATTERN)
    provider_name: str = "pytrec_eval"
    provider_version: str = "0.5.10"
    parity_oracle_name: str = "trec_eval"
    parity_oracle_version: str = "9.0.8"
    parity_corpus_sha256: str = Field(pattern=SHA256_PATTERN)
    binding_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_ranked_binding(self) -> "RetrievalArenaV2Binding":
        if self.declared_metrics != sorted(set(self.declared_metrics)):
            raise ValueError("ranked declared_metrics must be sorted and unique")
        if self.primary_metric not in self.declared_metrics:
            raise ValueError("ranked primary metric must be declared")
        payload = self.model_dump(mode="json")
        declared = payload.pop("binding_hash")
        from docspectra_capstone.artifacts import sha256_json

        if declared != sha256_json(payload):
            raise ValueError("Retrieval Arena v2 binding hash does not match")
        return self


class EvidenceRequirement(ContractModel):
    """Stable evaluator-only evidence requirement for one query."""

    schema_version: str = "docspectra.evidence_requirement.v1"
    query_id: str
    evidence_requirement_id: str
    requirement_text: str
    requirement_provenance_sha256: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_requirement(self) -> "EvidenceRequirement":
        payload = self.model_dump(mode="json")
        declared = payload.pop("requirement_provenance_sha256")
        from docspectra_capstone.artifacts import sha256_json

        if declared != sha256_json(payload):
            raise ValueError("evidence requirement provenance hash does not match")
        return self


class SnapshotEvidenceUnit(ContractModel):
    """One exact contextual evidence unit in one frozen corpus snapshot."""

    schema_version: str = "docspectra.snapshot_evidence_unit.v1"
    query_id: str
    evidence_requirement_id: str
    condition_id: str
    corpus_snapshot_id: str
    repository_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    repository_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    document_path: str
    document_blob_sha256: str = Field(pattern=SHA256_PATTERN)
    support_target_id: str
    evidence_unit_id: str
    normalized_evidence_sha256: str = Field(pattern=SHA256_PATTERN)
    bounded_context_sha256: str = Field(pattern=SHA256_PATTERN)
    structural_owner: str
    unit_sha256: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_unit(self) -> "SnapshotEvidenceUnit":
        if not self.document_path or "\\" in self.document_path or self.document_path.startswith("/"):
            raise ValueError("evidence-unit document path must be non-empty relative POSIX")
        payload = self.model_dump(mode="json")
        declared = payload.pop("unit_sha256")
        from docspectra_capstone.artifacts import sha256_json

        if declared != sha256_json(payload):
            raise ValueError("snapshot evidence-unit hash does not match")
        return self


class SupportLineageCandidate(ContractModel):
    """Candidate source/destination edge; Capstone derives its transfer class."""

    schema_version: str = "docspectra.support_lineage_candidate.v1"
    query_id: str
    evidence_requirement_id: str
    source_unit_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    destination_unit_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    mapping_shape: LineageMappingShape = LineageMappingShape.ONE_TO_ONE
    patch_provenance_hashes: list[str]
    repository_document_lineage_exact: bool
    ambiguous: bool = False
    contradictory_destination: bool = False
    conflicting: bool = False
    candidate_sha256: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_candidate(self) -> "SupportLineageCandidate":
        if self.source_unit_sha256 is None and self.destination_unit_sha256 is None:
            raise ValueError("lineage candidate requires a source or destination unit")
        if self.patch_provenance_hashes != sorted(set(self.patch_provenance_hashes)):
            raise ValueError("lineage patch provenance hashes must be sorted and unique")
        for value in self.patch_provenance_hashes:
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError("lineage patch provenance must use lowercase SHA-256")
        payload = self.model_dump(mode="json")
        declared = payload.pop("candidate_sha256")
        from docspectra_capstone.artifacts import sha256_json

        if declared != sha256_json(payload):
            raise ValueError("support-lineage candidate hash does not match")
        return self


class DualProfileEvaluationBinding(ContractModel):
    """Exact accepted evaluator/profile/lineage identity at the Capstone boundary."""

    schema_version: str = "docspectra.dual_profile_evaluation_binding.v1"
    retrieval_arena_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    retrieval_arena_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    evaluation_profile: EvaluationProfile
    classification: str
    source_condition_id: str
    destination_condition_id: str
    source_snapshot_id: str
    destination_snapshot_id: str
    source_repository_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_repository_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    destination_repository_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    destination_repository_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    context_item_budget_k: int = Field(ge=1)
    ranked_binding_hash: str = Field(pattern=SHA256_PATTERN)
    lineage_policy_id: str
    profile_policy_schema: str = "retrieval_arena.evaluation_profile_policy.v1"
    requirements_schema: str = "retrieval_arena.evidence_requirements.v1"
    bindings_schema: str = "retrieval_arena.requirement_bindings.v1"
    lineage_schema: str = "retrieval_arena.support_lineage.v1"
    config_schema: str = "retrieval_arena.dual_profile_config.v1"
    automatic_result_schema: str = "retrieval_arena.automatic_result.v1"
    calibration_result_schema: str = "retrieval_arena.calibration_result.v1"
    automatic_replay_schema: str = "retrieval_arena.automatic_replay.v1"
    calibration_replay_schema: str = "retrieval_arena.calibration_replay.v1"
    review_policy_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    review_packet_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    judgment_artifact_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    binding_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_dual_profile_binding(self) -> "DualProfileEvaluationBinding":
        if self.classification not in {"confirmatory", "exploratory"}:
            raise ValueError("dual-profile classification is unsupported")
        if self.source_condition_id != "original" or self.destination_condition_id == "original":
            raise ValueError("dual-profile binding must project original to one treatment condition")
        if self.source_snapshot_id == self.destination_snapshot_id:
            raise ValueError("dual-profile source and destination snapshots must differ")
        calibration = (
            self.review_policy_sha256,
            self.review_packet_sha256,
            self.judgment_artifact_sha256,
        )
        if self.evaluation_profile is EvaluationProfile.OPERATIONAL_AUTOMATIC:
            if any(value is not None for value in calibration):
                raise ValueError("operational_automatic rejects calibration artifacts")
        elif any(value is None for value in calibration):
            raise ValueError("scientific_calibration requires exact immutable artifacts")
        payload = self.model_dump(mode="json")
        declared = payload.pop("binding_hash")
        from docspectra_capstone.artifacts import sha256_json

        if declared != sha256_json(payload):
            raise ValueError("dual-profile evaluation binding hash does not match")
        return self


class DualProfileRunnerOutput(ContractModel):
    """Hash-preserving normalization of externally owned dual-profile output."""

    schema_version: str = "docspectra.dual_profile_runner_output.v1"
    status: RunStatus
    evaluation_profile: EvaluationProfile
    classification: str
    policy_id: str
    result_schema_version: str
    replay_schema_version: str
    result_content_sha256: str = Field(pattern=SHA256_PATTERN)
    result_file_sha256: str = Field(pattern=SHA256_PATTERN)
    replay_content_sha256: str = Field(pattern=SHA256_PATTERN)
    replay_file_sha256: str = Field(pattern=SHA256_PATTERN)
    exact_input_hashes: dict[str, str | None]
    artifact_hashes: dict[str, str]
    standard_metric_aggregate: dict[str, JsonValue] | None = None
    calibration_availability: str


class RetrievalArenaInvocationRequest(ContractModel):
    schema_version: str = "docspectra.retrieval_arena_invocation_request.v1"
    experiment_id: str
    corpus_id: str
    condition: RetrievalCondition
    dataset_dir: str
    dataset_manifest_path: str
    retrieval_arena_repo: str
    retrieval_arena_ref: str
    retrieval_arena_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    compatibility_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    replay_lineage_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    adapter_policy_path: str
    adapter_policy_hash: str = Field(pattern=SHA256_PATTERN)
    config_path: str
    config_hash: str = Field(pattern=SHA256_PATTERN)
    scoring_hash: str = Field(pattern=SHA256_PATTERN)
    metric_schema_version: str
    invocation_argv: list[str] = Field(min_length=1)
    isolation_record_path: str
    sealed_evaluation_manifest_path: str
    branch_freeze_manifest_path: str
    reveal_state_path: str
    evaluation_access_log_path: str
    execution_manifest_path: str

    @model_validator(mode="after")
    def validate_argv(self) -> "RetrievalArenaInvocationRequest":
        allowed = {"{dataset}", "{config}", "{output}"}
        used = {item for item in self.invocation_argv if item.startswith("{")}
        if used - allowed:
            raise ValueError(f"unsupported invocation placeholders: {sorted(used)}")
        if not allowed.issubset(set(self.invocation_argv)):
            raise ValueError(
                "invocation_argv must contain {dataset}, {config}, and {output}"
            )
        return self


class RetrievalReplayManifest(ContractModel):
    schema_version: str = "docspectra.retrieval_replay_manifest.v1"
    retrieval_run_id: str
    experiment_id: str
    dataset_id: str
    corpus_id: str
    condition: RetrievalCondition
    query_set_id: str
    query_set_hash: str = Field(pattern=SHA256_PATTERN)
    corpus_snapshot_id: str
    graph_snapshot_id: str | None = None
    graph_transformation_version: str | None = None
    support_surface_id: str
    retrieval_arena_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    config_hash: str = Field(pattern=SHA256_PATTERN)
    scoring_hash: str = Field(pattern=SHA256_PATTERN)
    metric_schema_version: str
    resolved_run_identity_hash: str = Field(pattern=SHA256_PATTERN)
    status: RunStatus
    output_artifact_hashes: dict[str, str]
    execution_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    started_at: datetime
    completed_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)


class RetrievalMetricDelta(ContractModel):
    metric: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    relative_delta: float | None
    available: bool
    unavailable_reason: str | None = None

    @model_validator(mode="after")
    def validate_availability(self) -> "RetrievalMetricDelta":
        numeric = (self.baseline, self.candidate, self.delta)
        if self.available and any(value is None for value in numeric):
            raise ValueError("available metric deltas require numeric values")
        if not self.available and (
            any(value is not None for value in numeric)
            or self.relative_delta is not None
            or not self.unavailable_reason
        ):
            raise ValueError(
                "unavailable metric deltas require a reason and no numeric values"
            )
        return self


class RetrievalComparison(ContractModel):
    schema_version: str = "docspectra.retrieval_comparison.v1"
    comparison_id: str
    experiment_id: str
    corpus_id: str
    baseline_run_id: str
    candidate_run_id: str
    candidate_condition: RetrievalCondition
    status: ReplayStatus
    comparability: dict[str, bool]
    mismatch_reasons: list[str]
    snapshot_comparison: dict[str, JsonValue]
    replay_fidelity: dict[str, JsonValue]
    retrieval_drift: list[RetrievalMetricDelta]
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_status(self) -> "RetrievalComparison":
        if self.mismatch_reasons != sorted(set(self.mismatch_reasons)):
            raise ValueError("mismatch_reasons must be sorted and unique")
        if self.status is ReplayStatus.MISMATCHED and not self.mismatch_reasons:
            raise ValueError("mismatched comparisons require reasons")
        if self.status is not ReplayStatus.MISMATCHED and self.mismatch_reasons:
            raise ValueError("only mismatched comparisons may carry mismatch reasons")
        return self


class RetrievalExperimentManifest(ContractModel):
    schema_version: str = "docspectra.retrieval_experiment_manifest.v1"
    experiment_id: str
    corpus_id: str
    query_set_id: str
    query_set_hash: str = Field(pattern=SHA256_PATTERN)
    retrieval_arena_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    config_hash: str = Field(pattern=SHA256_PATTERN)
    scoring_hash: str = Field(pattern=SHA256_PATTERN)
    run_manifest_hashes: dict[str, str]
    comparison_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_runs(self) -> "RetrievalExperimentManifest":
        if set(self.run_manifest_hashes) != {"baseline", "candidate"}:
            raise ValueError(
                "retrieval experiment manifest requires baseline and candidate runs"
            )
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in self.run_manifest_hashes.values()
        ):
            raise ValueError("run manifest hashes must be lowercase SHA-256")
        return self


class RetrievalRunnerOutput(ContractModel):
    """Minimal normalized process output consumed from an external evaluator."""

    schema_version: str = "docspectra.retrieval_runner_output.v1"
    status: RunStatus
    metrics: dict[str, float | None]
    metric_schema_version: str
    unavailable_metrics: dict[str, str] = Field(default_factory=dict)
    artifact_paths: list[str]

    @model_validator(mode="after")
    def validate_metrics(self) -> "RetrievalRunnerOutput":
        if set(self.metrics) & set(self.unavailable_metrics):
            raise ValueError("metrics cannot be both numeric and unavailable")
        if self.status is RunStatus.COMPLETED and not (
            self.metrics or self.unavailable_metrics
        ):
            raise ValueError("completed retrieval output requires metric records")
        if any(value is None for value in self.metrics.values()):
            raise ValueError("unavailable runner metrics require a separate reason")
        return self
