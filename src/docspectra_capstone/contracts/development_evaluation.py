"""Typed contracts for development-only pinned CIKM candidate evaluation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import Field, model_validator

from .base import ContractModel
from .core import RetrievalCondition, RunStatus
from .retrieval import ReplayStatus

SHA256_PATTERN = r"^[0-9a-f]{64}$"
GIT_OBJECT_PATTERN = r"^[0-9a-f]{40,64}$"


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


class PinnedCikmExporterPolicy(ContractModel):
    schema_version: str = "docspectra.pinned_cikm_exporter_policy.v1"
    policy_id: str
    exporter_kind: Literal["pinned_cikm_v1"]
    exporter_source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    supported_suffixes: list[str]
    markdown_suffixes: list[str]
    rst_suffixes: list[str]
    html_suffixes: list[str]
    faq_patterns: list[str]
    exclude_faq_from_corpus: Literal[True]
    document_id_algorithm: Literal["normalized-path-sha1-8"]
    decode_policy: Literal["utf-8-replace"]
    graph_policy_id: str

    @model_validator(mode="after")
    def validate_inventories(self) -> "PinnedCikmExporterPolicy":
        for name in (
            "supported_suffixes",
            "markdown_suffixes",
            "rst_suffixes",
            "html_suffixes",
            "faq_patterns",
        ):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        union = sorted(
            set(self.markdown_suffixes)
            | set(self.rst_suffixes)
            | set(self.html_suffixes)
        )
        if union != self.supported_suffixes:
            raise ValueError("format subsets must exactly cover supported_suffixes")
        return self


class DevelopmentEvaluatorPolicy(ContractModel):
    schema_version: str = "docspectra.development_evaluator_policy.v1"
    policy_id: str
    development_only: Literal[True]
    formal_held_out_adapter: Literal[False]
    retrieval_arena_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    metric_schema_version: str
    declared_metrics: list[str]
    required_runner_artifacts: list[str]
    timeout_seconds: float = Field(gt=0.0, le=3600.0)
    immutable_evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_inventories(self) -> "DevelopmentEvaluatorPolicy":
        for name in ("declared_metrics", "required_runner_artifacts"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        return self


class CandidateEvaluationOperationalAudit(ContractModel):
    """Exact physical observations excluded from canonical candidate identity."""

    schema_version: Literal[
        "docspectra.candidate_evaluation_operational_audit.v1"
    ] = "docspectra.candidate_evaluation_operational_audit.v1"
    locations: dict[str, str]
    raw_artifact_hashes: dict[str, str]
    raw_lineage_hashes: dict[str, str]
    audit_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_audit(self) -> "CandidateEvaluationOperationalAudit":
        if not self.locations:
            raise ValueError("candidate operational audit requires locations")
        for name in ("raw_artifact_hashes", "raw_lineage_hashes"):
            values = getattr(self, name)
            if not values:
                raise ValueError(f"{name} must not be empty")
            if any(
                len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in values.values()
            ):
                raise ValueError(f"{name} must contain SHA-256 identities")
        payload = self.model_dump(mode="json", exclude={"audit_hash", "metadata"})
        if self.audit_hash != _canonical_hash(payload):
            raise ValueError("candidate operational audit_hash does not match")
        return self


class CandidateEvaluationBinding(ContractModel):
    """One content-addressed candidate lineage admitted to one evaluator transaction."""

    schema_version: Literal[
        "docspectra.candidate_evaluation_binding.v1",
        "docspectra.candidate_evaluation_binding.v2",
    ] = "docspectra.candidate_evaluation_binding.v2"
    binding_id: str
    experiment_id: str
    block_id: str
    seed: int = Field(ge=0)
    condition: RetrievalCondition
    execution_id: str
    execution_identity_hash: str = Field(pattern=SHA256_PATTERN)
    source_identity_id: str
    source_identity_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    upstream_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    upstream_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    upstream_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    translated_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    translated_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    translated_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    prepared_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    prepared_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    prepared_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_parent_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    candidate_parent_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    candidate_ref: str
    candidate_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    candidate_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    candidate_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    final_patch_ids: list[str]
    final_patch_hashes: list[str]
    application_receipt_hashes: list[str]
    application_receipt_chain_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    supervisor_approval_hash: str = Field(pattern=SHA256_PATTERN)
    freeze_request_hash: str = Field(pattern=SHA256_PATTERN)
    freeze_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    frozen_branch_hash: str = Field(pattern=SHA256_PATTERN)
    freeze_projection_hash: str = Field(pattern=SHA256_PATTERN)
    materialization_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    exporter_source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    exporter_policy_hash: str = Field(pattern=SHA256_PATTERN)
    dataset_identity_hash: str = Field(pattern=SHA256_PATTERN)
    evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    immutable_evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    evaluator_container_identity_hash: str = Field(pattern=SHA256_PATTERN)
    baseline_lock_hash: str = Field(pattern=SHA256_PATTERN)
    evaluation_request_projection_hash: str = Field(pattern=SHA256_PATTERN)
    evaluation_transaction_id: str
    artifact_hashes: dict[str, str]
    workflow_content_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    condition_content_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    candidate_content_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    receipt_content_hashes: list[str] | None = None
    receipt_content_chain_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    supervisor_approval_content_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    freeze_request_content_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    freeze_manifest_content_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    frozen_branch_content_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    operational_audit: CandidateEvaluationOperationalAudit | None = None
    binding_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_binding(self) -> "CandidateEvaluationBinding":
        if not (
            self.translated_commit
            == self.prepared_commit
            == self.candidate_parent_commit
        ):
            raise ValueError("binding commit roles do not form one translated parent")
        if not (
            self.translated_tree
            == self.prepared_tree
            == self.candidate_parent_tree
        ):
            raise ValueError("binding tree roles do not form one translated parent")
        if self.candidate_inventory_hash != self.materialization_inventory_hash:
            raise ValueError("candidate and materialization inventories differ")
        if self.candidate_ref == "" or not self.candidate_ref.startswith("refs/heads/"):
            raise ValueError("candidate_ref must be a full branch ref")
        if len(self.final_patch_ids) != len(set(self.final_patch_ids)):
            raise ValueError("ordered final patch IDs must be unique")
        for name in ("final_patch_hashes", "application_receipt_hashes"):
            values = getattr(self, name)
            if any(
                len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in values
            ):
                raise ValueError(f"{name} must contain SHA-256 identities")
        if len(self.final_patch_ids) != len(self.final_patch_hashes):
            raise ValueError("final patch IDs and hashes must have equal cardinality")
        if bool(self.application_receipt_hashes) != bool(
            self.application_receipt_chain_hash
        ):
            raise ValueError("application receipt chain must be jointly present")
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in self.artifact_hashes.values()
        ):
            raise ValueError("binding artifact hashes must be SHA-256 identities")
        if self.schema_version == "docspectra.candidate_evaluation_binding.v2":
            canonical_fields = (
                self.workflow_content_hash,
                self.condition_content_hash,
                self.candidate_content_hash,
                self.receipt_content_hashes,
                self.supervisor_approval_content_hash,
                self.freeze_request_content_hash,
                self.freeze_manifest_content_hash,
                self.frozen_branch_content_hash,
                self.operational_audit,
            )
            if any(value is None for value in canonical_fields):
                raise ValueError(
                    "v2 candidate binding requires canonical content and audit roles"
                )
            if bool(self.receipt_content_hashes) != bool(
                self.receipt_content_chain_hash
            ):
                raise ValueError(
                    "canonical receipt content chain must be jointly present"
                )
            if len(self.final_patch_ids) != len(self.receipt_content_hashes or []):
                raise ValueError(
                    "canonical receipt content must cover final patch order"
                )
            assert self.operational_audit is not None
            expected_raw = {
                "application_receipt_chain": (
                    self.application_receipt_chain_hash or "0" * 64
                ),
                "candidate_manifest": self.candidate_manifest_hash,
                "freeze_manifest": self.freeze_manifest_hash,
                "freeze_projection": self.freeze_projection_hash,
                "freeze_request": self.freeze_request_hash,
                "frozen_branch": self.frozen_branch_hash,
                "supervisor_approval": self.supervisor_approval_hash,
            }
            if self.operational_audit.raw_artifact_hashes != self.artifact_hashes:
                raise ValueError(
                    "candidate operational artifact hashes differ from raw binding"
                )
            if self.operational_audit.raw_lineage_hashes != expected_raw:
                raise ValueError(
                    "candidate operational lineage hashes differ from raw binding"
                )
            payload = self.model_dump(
                mode="json",
                exclude={
                    "binding_hash",
                    "metadata",
                    "candidate_manifest_hash",
                    "final_patch_hashes",
                    "application_receipt_hashes",
                    "application_receipt_chain_hash",
                    "supervisor_approval_hash",
                    "freeze_request_hash",
                    "freeze_manifest_hash",
                    "frozen_branch_hash",
                    "freeze_projection_hash",
                    "artifact_hashes",
                    "operational_audit",
                },
            )
        else:
            if any(
                value is not None
                for value in (
                    self.workflow_content_hash,
                    self.condition_content_hash,
                    self.candidate_content_hash,
                    self.receipt_content_hashes,
                    self.receipt_content_chain_hash,
                    self.supervisor_approval_content_hash,
                    self.freeze_request_content_hash,
                    self.freeze_manifest_content_hash,
                    self.frozen_branch_content_hash,
                    self.operational_audit,
                )
            ):
                raise ValueError("legacy v1 binding cannot carry v2 identity roles")
            payload = self.model_dump(
                mode="json",
                exclude={
                    "binding_hash",
                    "metadata",
                    "workflow_content_hash",
                    "condition_content_hash",
                    "candidate_content_hash",
                    "receipt_content_hashes",
                    "receipt_content_chain_hash",
                    "supervisor_approval_content_hash",
                    "freeze_request_content_hash",
                    "freeze_manifest_content_hash",
                    "frozen_branch_content_hash",
                    "operational_audit",
                },
            )
        if self.binding_hash != _canonical_hash(payload):
            raise ValueError("candidate evaluation binding_hash does not match")
        return self


class DatasetFileIdentity(ContractModel):
    path: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=SHA256_PATTERN)


class PinnedCikmDatasetManifest(ContractModel):
    schema_version: Literal[
        "docspectra.pinned_cikm_dataset_manifest.v2"
    ] = "docspectra.pinned_cikm_dataset_manifest.v2"
    dataset_id: str
    corpus_id: str
    role: Literal["unchanged_source_oracle", "candidate"]
    source_identity_id: str
    source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    translated_execution_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    translated_execution_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    materialized_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    materialized_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    materialized_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    frozen_corpus_binding_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    candidate_evaluation_binding_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    candidate_branch: str | None = None
    candidate_commit: str | None = Field(
        default=None, pattern=GIT_OBJECT_PATTERN
    )
    candidate_tree: str | None = Field(default=None, pattern=GIT_OBJECT_PATTERN)
    exporter_source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    exporter_policy_hash: str = Field(pattern=SHA256_PATTERN)
    graph_policy_hash: str = Field(pattern=SHA256_PATTERN)
    source_page_count: int = Field(ge=0)
    corpus_document_count: int = Field(ge=0)
    faq_page_count: int = Field(ge=0)
    question_count: int = Field(ge=0)
    answer_count: int = Field(ge=0)
    graph_edge_count: int = Field(ge=0)
    ordered_query_ids: list[str]
    question_hash: str = Field(pattern=SHA256_PATTERN)
    answer_hash: str = Field(pattern=SHA256_PATTERN)
    graph_hash: str = Field(pattern=SHA256_PATTERN)
    support_hash: str = Field(pattern=SHA256_PATTERN)
    corpus_hash: str = Field(pattern=SHA256_PATTERN)
    core_dataset_hash: str = Field(pattern=SHA256_PATTERN)
    document_id_map_hash: str = Field(pattern=SHA256_PATTERN)
    core_inventory: list[DatasetFileIdentity]
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_manifest(self) -> "PinnedCikmDatasetManifest":
        if len(self.ordered_query_ids) != len(set(self.ordered_query_ids)):
            raise ValueError("ordered query IDs must be unique")
        if self.question_count != len(self.ordered_query_ids):
            raise ValueError("question count must match ordered query IDs")
        if self.question_count != self.answer_count:
            raise ValueError("questions and answers must have equal counts")
        paths = [item.path for item in self.core_inventory]
        if paths != sorted(set(paths)):
            raise ValueError("core inventory must be path-sorted and unique")
        candidate_values = (
            self.candidate_branch,
            self.candidate_commit,
            self.candidate_tree,
        )
        if self.role == "candidate" and any(value is None for value in candidate_values):
            raise ValueError("candidate export requires branch, commit, and tree")
        if self.role == "candidate" and self.frozen_corpus_binding_hash is None:
            raise ValueError("candidate export requires a frozen corpus binding")
        if self.role == "candidate" and self.candidate_evaluation_binding_hash is None:
            raise ValueError("candidate export requires a candidate evaluation binding")
        if self.role == "unchanged_source_oracle" and any(
            value is not None for value in candidate_values
        ):
            raise ValueError("unchanged-source oracle cannot carry candidate identity")
        if (
            self.role == "unchanged_source_oracle"
            and (
                self.frozen_corpus_binding_hash is not None
                or self.candidate_evaluation_binding_hash is not None
            )
        ):
            raise ValueError("source oracle cannot carry a candidate freeze binding")
        return self


class RetainedDevelopmentBaseline(ContractModel):
    schema_version: str = "docspectra.retained_development_baseline.v1"
    baseline_id: str
    experiment_id: str
    corpus_id: str
    source_identity_id: str
    source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    corpus_snapshot_id: str
    graph_snapshot_id: str
    graph_transformation_version: str
    dataset_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    exporter_source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    exporter_policy_hash: str = Field(pattern=SHA256_PATTERN)
    evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    immutable_evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    baseline_lock_hash: str = Field(pattern=SHA256_PATTERN)
    retrieval_arena_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    config_hash: str = Field(pattern=SHA256_PATTERN)
    scoring_hash: str = Field(pattern=SHA256_PATTERN)
    metric_schema_version: str
    query_set_id: str
    ordered_query_ids: list[str]
    query_set_hash: str = Field(pattern=SHA256_PATTERN)
    question_hash: str = Field(pattern=SHA256_PATTERN)
    answer_hash: str = Field(pattern=SHA256_PATTERN)
    support_surface_id: str
    support_hash: str = Field(pattern=SHA256_PATTERN)
    graph_policy_hash: str = Field(pattern=SHA256_PATTERN)
    metrics: dict[str, float | None]
    unavailable_metrics: dict[str, str] = Field(default_factory=dict)
    result_artifact_hash: str = Field(pattern=SHA256_PATTERN)
    raw_summary_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    started_at: datetime
    completed_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_baseline(self) -> "RetainedDevelopmentBaseline":
        if len(self.ordered_query_ids) != len(set(self.ordered_query_ids)):
            raise ValueError("ordered query IDs must be unique")
        numeric_metrics = {
            name for name, value in self.metrics.items() if value is not None
        }
        if numeric_metrics & set(self.unavailable_metrics):
            raise ValueError("baseline metrics cannot be numeric and unavailable")
        if {name for name, value in self.metrics.items() if value is None} != set(
            self.unavailable_metrics
        ):
            raise ValueError("null baseline metrics require explicit reasons")
        return self


class DevelopmentCandidateEvaluationRequest(ContractModel):
    schema_version: Literal[
        "docspectra.development_candidate_evaluation_request.v2"
    ] = "docspectra.development_candidate_evaluation_request.v2"
    evaluation_id: str
    experiment_id: str
    corpus_id: str
    condition: RetrievalCondition
    development_only: Literal[True]
    workflow_root: str
    workflow_manifest_path: str
    condition_record_path: str
    candidate_branch_manifest_path: str
    source_identity_path: str
    source_repository_path: str
    source_docs_root: str
    branch_freeze_manifest_path: str
    freeze_execution_id: str
    freeze_seed: int
    frozen_oracle_dataset_dir: str
    frozen_support_path: str
    exporter_policy_path: str
    exporter_policy_hash: str = Field(pattern=SHA256_PATTERN)
    evaluator_policy_path: str
    evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    immutable_evaluator_policy_path: str
    immutable_evaluator_policy_file_hash: str = Field(pattern=SHA256_PATTERN)
    evaluator_repository_path: str
    baseline_manifest_path: str
    baseline_lock_path: str
    retrieval_config_path: str
    retrieval_config_hash: str = Field(pattern=SHA256_PATTERN)
    scoring_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_evaluation_binding: CandidateEvaluationBinding | None = None

    @model_validator(mode="after")
    def validate_request(self) -> "DevelopmentCandidateEvaluationRequest":
        if self.condition is RetrievalCondition.BASELINE:
            raise ValueError("candidate evaluation condition cannot be baseline")
        return self


class EvaluationJournalState(str, Enum):
    RESERVED = "reserved"
    PRE_DISPATCH = "pre_dispatch"
    DISPATCHED = "dispatched"
    RAW_RESULT_RECEIVED = "raw_result_received"
    POST_OBSERVED = "post_observed"
    NORMALIZED = "normalized"
    COMPARED = "compared"
    SUMMARIZED = "summarized"
    PUBLICATION_PREPARED = "publication_prepared"
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"


class EvaluationInputIdentity(ContractModel):
    path_class: str
    logical_name: str
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(ge=0)


class EvaluationRequestOperationalAudit(ContractModel):
    """Exact request locations and file observations outside canonical identity."""

    schema_version: Literal[
        "docspectra.evaluation_request_operational_audit.v1"
    ] = "docspectra.evaluation_request_operational_audit.v1"
    locations: dict[str, str]
    inputs: list[EvaluationInputIdentity]
    audit_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_audit(self) -> "EvaluationRequestOperationalAudit":
        names = [item.logical_name for item in self.inputs]
        if names != sorted(set(names)):
            raise ValueError("operational request inputs must be sorted and unique")
        payload = self.model_dump(mode="json", exclude={"audit_hash", "metadata"})
        if self.audit_hash != _canonical_hash(payload):
            raise ValueError("evaluation request operational audit_hash does not match")
        return self


class EvaluationRequestIdentity(ContractModel):
    schema_version: Literal[
        "docspectra.evaluation_request_identity.v1",
        "docspectra.evaluation_request_identity.v2",
    ] = "docspectra.evaluation_request_identity.v2"
    request_id: str
    evaluation_id: str
    request_payload_hash: str = Field(pattern=SHA256_PATTERN)
    inputs: list[EvaluationInputIdentity]
    identity_closure_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_evaluation_binding_hash: str = Field(pattern=SHA256_PATTERN)
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_inputs(self) -> "EvaluationRequestIdentity":
        names = [item.logical_name for item in self.inputs]
        if names != sorted(set(names)):
            raise ValueError("evaluation inputs must be name-sorted and unique")
        payload = self.model_dump(mode="json", exclude={"manifest_hash"})
        if self.manifest_hash != _canonical_hash(payload):
            raise ValueError("evaluation request manifest_hash does not match")
        return self


class EvaluationJournalTransition(ContractModel):
    sequence: int = Field(ge=0)
    state: EvaluationJournalState
    detail: str
    artifact_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    observed_at: datetime
    transition_hash: str = Field(pattern=SHA256_PATTERN)


class EvaluationTransactionJournal(ContractModel):
    schema_version: str = "docspectra.evaluation_transaction_journal.v1"
    request_identity: EvaluationRequestIdentity
    transitions: list[EvaluationJournalTransition]
    journal_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_transitions(self) -> "EvaluationTransactionJournal":
        if not self.transitions:
            raise ValueError("evaluation journal requires transitions")
        if [item.sequence for item in self.transitions] != list(
            range(len(self.transitions))
        ):
            raise ValueError("evaluation journal sequence is not contiguous")
        terminal = {
            EvaluationJournalState.COMPLETED,
            EvaluationJournalState.FAILED,
            EvaluationJournalState.INCOMPLETE,
        }
        if any(item.state in terminal for item in self.transitions[:-1]):
            raise ValueError("evaluation journal transitioned after terminal state")
        previous: str | None = None
        for transition in self.transitions:
            payload = transition.model_dump(
                mode="json",
                exclude={"transition_hash"},
            )
            expected = _canonical_hash({"previous": previous, **payload})
            if transition.transition_hash != expected:
                raise ValueError("evaluation journal transition hash does not match")
            previous = transition.transition_hash
        payload = self.model_dump(mode="json", exclude={"journal_hash"})
        if self.journal_hash != _canonical_hash(payload):
            raise ValueError("evaluation journal_hash does not match")
        return self


class EvaluationPublicationArtifact(ContractModel):
    path: str
    artifact_class: str
    schema_version: str | None = None
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=SHA256_PATTERN)
    parent_identity: str
    derivation_edge: str
    publication_state: Literal["published"]


class EvaluationPublicationManifest(ContractModel):
    schema_version: str = "docspectra.evaluation_publication_manifest.v1"
    publication_id: str
    request_identity_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_evaluation_binding_hash: str = Field(pattern=SHA256_PATTERN)
    artifacts: list[EvaluationPublicationArtifact]
    optional_missing: dict[str, str]
    publication_state: Literal["prepared"]
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_artifacts(self) -> "EvaluationPublicationManifest":
        paths = [item.path for item in self.artifacts]
        if paths != sorted(set(paths)):
            raise ValueError("publication artifacts must be path-sorted and unique")
        return self


class EvaluationPublicationLock(ContractModel):
    schema_version: str = "docspectra.evaluation_publication_lock.v1"
    publication_id: str
    request_identity_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_evaluation_binding_hash: str = Field(pattern=SHA256_PATTERN)
    publication_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    terminal_status_hash: str = Field(pattern=SHA256_PATTERN)
    summary_hash: str = Field(pattern=SHA256_PATTERN)
    replay_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    publication_state: Literal["completed"]
    manifest_hash: str = Field(pattern=SHA256_PATTERN)


class DevelopmentEvaluationPublicationIdentity(ContractModel):
    """Stable publication/lock identities plus an exact raw publication audit."""

    schema_version: Literal[
        "docspectra.development_evaluation_publication_identity.v1"
    ] = "docspectra.development_evaluation_publication_identity.v1"
    request_identity_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_evaluation_binding_hash: str = Field(pattern=SHA256_PATTERN)
    canonical_replay_hash: str = Field(pattern=SHA256_PATTERN)
    canonical_identity_hashes: dict[str, str]
    published_paths: list[str]
    canonical_publication_hash: str = Field(pattern=SHA256_PATTERN)
    canonical_lock_hash: str = Field(pattern=SHA256_PATTERN)
    operational_publication_audit_hash: str = Field(pattern=SHA256_PATTERN)
    record_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_identities(self) -> "DevelopmentEvaluationPublicationIdentity":
        if self.published_paths != sorted(set(self.published_paths)):
            raise ValueError("canonical publication paths must be sorted and unique")
        canonical_payload = self.model_dump(
            mode="json",
            exclude={
                "canonical_publication_hash",
                "canonical_lock_hash",
                "operational_publication_audit_hash",
                "record_hash",
                "metadata",
            },
        )
        if self.canonical_publication_hash != _canonical_hash(canonical_payload):
            raise ValueError("canonical publication hash does not match")
        lock_payload = {
            "schema_version": "docspectra.canonical_publication_lock.v1",
            "canonical_publication_hash": self.canonical_publication_hash,
            "canonical_replay_hash": self.canonical_replay_hash,
            "status_hash": self.canonical_identity_hashes["status"],
            "summary_hash": self.canonical_identity_hashes["summary"],
        }
        if self.canonical_lock_hash != _canonical_hash(lock_payload):
            raise ValueError("canonical publication lock hash does not match")
        record_payload = self.model_dump(
            mode="json", exclude={"record_hash", "metadata"}
        )
        if self.record_hash != _canonical_hash(record_payload):
            raise ValueError("publication identity record_hash does not match")
        return self


class DevelopmentTerminalStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    MISMATCHED = "mismatched"


class DevelopmentEvaluationStatus(ContractModel):
    schema_version: str = "docspectra.development_evaluation_status.v1"
    evaluation_id: str
    candidate_evaluation_binding_hash: str = Field(pattern=SHA256_PATTERN)
    terminal_status: DevelopmentTerminalStatus
    failure_classification: str | None = None
    failure_stage: str | None = None
    failure_reason: str | None = None
    process_exit_status: int | None = None
    timed_out: bool = False
    comparison_status: ReplayStatus | None = None
    candidate_run_status: RunStatus
    started_at: datetime
    completed_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_terminal(self) -> "DevelopmentEvaluationStatus":
        failed = self.terminal_status is not DevelopmentTerminalStatus.COMPLETED
        details = bool(
            self.failure_classification and self.failure_stage and self.failure_reason
        )
        if failed != details:
            raise ValueError("non-completed status requires complete failure details")
        return self


class DevelopmentEvaluationBlockSummary(ContractModel):
    block_id: str
    condition: RetrievalCondition
    status: DevelopmentTerminalStatus
    baseline_run_id: str
    candidate_run_id: str
    comparison_id: str | None = None
    comparison_status: ReplayStatus | None = None
    candidate_branch: str
    candidate_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    candidate_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    corpus_changed: bool
    available_metric_count: int = Field(ge=0)
    nonzero_delta_count: int = Field(ge=0)


class DevelopmentEvaluationSummary(ContractModel):
    schema_version: str = "docspectra.development_evaluation_summary.v1"
    evaluation_id: str
    candidate_evaluation_binding_hash: str = Field(pattern=SHA256_PATTERN)
    development_only: Literal[True]
    blocks: list[DevelopmentEvaluationBlockSummary]
    aggregate: dict[str, int]
    ordered_query_ids: list[str]
    question_hash: str = Field(pattern=SHA256_PATTERN)
    answer_hash: str = Field(pattern=SHA256_PATTERN)
    support_hash: str = Field(pattern=SHA256_PATTERN)
    exporter_policy_hash: str = Field(pattern=SHA256_PATTERN)
    evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    immutable_evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    baseline_lock_hash: str = Field(pattern=SHA256_PATTERN)
    config_hash: str = Field(pattern=SHA256_PATTERN)
    scoring_hash: str = Field(pattern=SHA256_PATTERN)
    metric_schema_version: str
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)


class DevelopmentEvaluationReplayManifest(ContractModel):
    schema_version: Literal[
        "docspectra.development_evaluation_replay_manifest.v2",
        "docspectra.development_evaluation_replay_manifest.v3",
    ] = "docspectra.development_evaluation_replay_manifest.v3"
    evaluation_id: str
    candidate_evaluation_binding_hash: str = Field(pattern=SHA256_PATTERN)
    experiment_id: str
    corpus_id: str
    condition: RetrievalCondition
    workflow_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    source_identity_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_branch_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    candidate_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    branch_freeze_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    frozen_corpus_binding_hash: str = Field(pattern=SHA256_PATTERN)
    oracle_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_dataset_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    immutable_evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    baseline_lock_hash: str = Field(pattern=SHA256_PATTERN)
    baseline_run_hash: str = Field(pattern=SHA256_PATTERN)
    candidate_run_hash: str = Field(pattern=SHA256_PATTERN)
    comparison_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    status_hash: str = Field(pattern=SHA256_PATTERN)
    summary_hash: str = Field(pattern=SHA256_PATTERN)
    authoring_root_before_hash: str = Field(pattern=SHA256_PATTERN)
    authoring_root_after_hash: str = Field(pattern=SHA256_PATTERN)
    request_operational_audit_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    canonical_identity_hashes: dict[str, str] | None = None
    canonical_replay_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    operational_audit_hash: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    created_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        value = super().model_dump(*args, **kwargs)
        if self.schema_version.endswith(".v2"):
            for name in (
                "canonical_identity_hashes",
                "canonical_replay_hash",
                "operational_audit_hash",
                "request_operational_audit_hash",
            ):
                value.pop(name, None)
        return value

    @model_validator(mode="after")
    def validate_identity_split(self) -> "DevelopmentEvaluationReplayManifest":
        if self.schema_version.endswith(".v3"):
            if (
                self.canonical_identity_hashes is None
                or self.canonical_replay_hash is None
                or self.operational_audit_hash is None
                or self.request_operational_audit_hash is None
            ):
                raise ValueError("v3 evaluation replay requires canonical and audit roles")
            required = {
                "authoring",
                "baseline_result",
                "candidate",
                "candidate_dataset",
                "candidate_result",
                "comparison",
                "freeze_manifest",
                "frozen_branch",
                "oracle_dataset",
                "request",
                "status",
                "summary",
                "workflow",
            }
            if set(self.canonical_identity_hashes) != required:
                raise ValueError(
                    "evaluation replay canonical identity roles are incomplete"
                )
            if any(
                len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in self.canonical_identity_hashes.values()
            ):
                raise ValueError("canonical replay roles must be SHA-256 identities")
            canonical_payload = {
                "schema_version": (
                    "docspectra.canonical_development_evaluation_replay.v1"
                ),
                "evaluation_id": self.evaluation_id,
                "candidate_evaluation_binding_hash": (
                    self.candidate_evaluation_binding_hash
                ),
                "experiment_id": self.experiment_id,
                "corpus_id": self.corpus_id,
                "condition": self.condition,
                "candidate_commit": self.candidate_commit,
                "candidate_tree": self.candidate_tree,
                "immutable_evaluator_policy_hash": (
                    self.immutable_evaluator_policy_hash
                ),
                "baseline_lock_hash": self.baseline_lock_hash,
                "canonical_identity_hashes": self.canonical_identity_hashes,
            }
            if self.canonical_replay_hash != _canonical_hash(canonical_payload):
                raise ValueError("canonical evaluation replay hash does not match")
            operational_payload = {
                "schema_version": (
                    "docspectra.development_evaluation_replay_audit.v1"
                ),
                "request_operational_audit_hash": (
                    self.request_operational_audit_hash
                ),
                "workflow_manifest_hash": self.workflow_manifest_hash,
                "candidate_branch_manifest_hash": (
                    self.candidate_branch_manifest_hash
                ),
                "branch_freeze_manifest_hash": (
                    self.branch_freeze_manifest_hash
                ),
                "frozen_corpus_binding_hash": self.frozen_corpus_binding_hash,
                "oracle_manifest_hash": self.oracle_manifest_hash,
                "candidate_dataset_manifest_hash": (
                    self.candidate_dataset_manifest_hash
                ),
                "baseline_run_hash": self.baseline_run_hash,
                "candidate_run_hash": self.candidate_run_hash,
                "comparison_hash": self.comparison_hash,
                "status_hash": self.status_hash,
                "summary_hash": self.summary_hash,
                "authoring_root_before_hash": self.authoring_root_before_hash,
                "authoring_root_after_hash": self.authoring_root_after_hash,
            }
            if self.operational_audit_hash != _canonical_hash(operational_payload):
                raise ValueError("evaluation replay operational audit hash does not match")
        elif any(
            value is not None
            for value in (
                self.canonical_identity_hashes,
                self.canonical_replay_hash,
                self.operational_audit_hash,
                self.request_operational_audit_hash,
            )
        ):
            raise ValueError("legacy evaluation replay cannot carry v3 identity roles")
        return self
