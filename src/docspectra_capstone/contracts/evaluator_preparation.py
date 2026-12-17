"""Closed evaluator-only historical input and membership-blind evidence contracts."""
from __future__ import annotations

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from .isolation import EvaluationCommitment
from .retrieval import RetrievalArenaV2Binding


Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class RegistrationContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    @model_validator(mode="before")
    @classmethod
    def reject_unresolved_placeholders(cls, value):
        def inspect(item):
            if isinstance(item, str) and item.strip().casefold() in {
                "", "pending", "tbd", "todo", "unknown", "unresolved", "placeholder",
                "0" * 40, "0" * 64, "sha256:" + "0" * 64,
            }:
                raise ValueError("registration-unresolved-placeholder")
            if isinstance(item, dict):
                for child in item.values():
                    inspect(child)
            elif isinstance(item, list):
                for child in item:
                    inspect(child)
        inspect(value)
        return value


class EvaluationSurfaceCommitments(RegistrationContract):
    """Opaque evaluator-owned commitments: deliberately no payload paths."""
    questions_sha256: Hash
    answers_sha256: Hash
    support_sha256: Hash
    scoring_sha256: Hash
    owner_admission_receipt_hash: Hash
    isolation: EvaluationCommitment

    @model_validator(mode="after")
    def blind_commitment(self):
        from docspectra_capstone.isolation.engine import (
            ACCESS_POLICY_VERSION, ALL_ELIGIBLE_EVALUATOR_ONLY_SPLIT_POLICY_VERSION,
            GROUPING_POLICY_VERSION, SPLIT_POLICY_VERSION,
        )
        if (self.isolation.grouping_policy_version != GROUPING_POLICY_VERSION or
            self.isolation.split_policy_version not in {
                SPLIT_POLICY_VERSION, ALL_ELIGIBLE_EVALUATOR_ONLY_SPLIT_POLICY_VERSION} or
            self.isolation.access_policy_version != ACCESS_POLICY_VERSION):
            raise ValueError("registration-isolation-policy-mismatch")
        if self.isolation.metadata or self.isolation.schema_version != "docspectra.evaluation_commitment.v1":
            raise ValueError("registration-isolation-extension-forbidden")
        if self.isolation.split_policy_version == SPLIT_POLICY_VERSION and (
                self.isolation.development_count == 0 or self.isolation.held_out_count == 0):
            raise ValueError("registration-empty-partition")
        if self.isolation.split_policy_version == ALL_ELIGIBLE_EVALUATOR_ONLY_SPLIT_POLICY_VERSION and (
                self.isolation.development_count != 0 or self.isolation.held_out_count == 0):
            raise ValueError("registration-empty-partition")
        return self


class RegistrationBertScoreProvider(RegistrationContract):
    """RA v1 provider metadata; artifact paths remain opaque to registration."""
    schema_version: Literal["retrieval_arena.bertscore_provider.v1"]
    provider_id: str
    package_name: Literal["bert-score"]
    package_version: str
    package_artifact_path: str
    package_artifact_sha256: Hash
    checkpoint_id: str
    checkpoint_revision: str
    model_artifact_path: str
    model_artifact_sha256: Hash
    tokenizer_id: str
    tokenizer_revision: str
    tokenizer_artifact_path: str
    tokenizer_artifact_sha256: Hash
    baseline_policy: Literal["none", "registered_artifact"]
    baseline_artifact_path: str | None
    baseline_artifact_sha256: Hash | None
    rescaling_policy: Literal["none", "rescale_with_registered_baseline"]
    language: str
    device: Literal["cpu", "cuda"]
    dtype: Literal["float32"]
    runtime_download: Literal[False]
    provider_sha256: Hash

    @model_validator(mode="after")
    def consistent_provider(self):
        baseline = self.baseline_policy == "registered_artifact"
        if ((self.baseline_artifact_path is not None) != baseline or
            (self.baseline_artifact_sha256 is not None) != baseline or
            (self.rescaling_policy == "rescale_with_registered_baseline" and not baseline)):
            raise ValueError("registration-bertscore-baseline-policy-mismatch")
        from docspectra_capstone.artifacts import sha256_json
        payload = self.model_dump(mode="json")
        declared = payload.pop("provider_sha256")
        if sha256_json(payload) != declared:
            raise ValueError("registration-bertscore-provider-self-hash-mismatch")
        return self


class RegistrationBertScoreProviderV2(RegistrationBertScoreProvider):
    """RA v2 metadata binds explicit local checkpoint depth; assets stay opaque."""

    schema_version: Literal["retrieval_arena.bertscore_provider.v2"]
    num_layers: int = Field(gt=0)


class Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class PreparationRequest(Closed):
    schema_version: Literal["docspectra.evaluator_preparation_request.v1"]
    historical_version: Literal["docspectra.historical_inputs.v1"]
    purpose: Literal["synthetic_fixture", "owner_actual_inputs"]
    adapter_version: Literal["historical_exact_join_v1"]
    identity_policy: Literal["preserve_ids_sort_records_and_targets_v1"]
    duplicate_policy: Literal["reject_all_v1"]
    split_decision: Literal["initial_split_authorized", "preserve_committed_split"]
    split_policy_version: Literal[
        "corpus_stratified_grouped_75_25_v1", "all_eligible_evaluator_only_v1"
    ] | None = None
    scientific_decision_sha256: Hash
    expected_sealed_manifest_hash: Hash | None
    source_corpus_snapshot_id: str = Field(min_length=1)
    diagnostic_graph_snapshot_id: str = Field(min_length=1)
    split_seed: str = Field(min_length=1)
    created_at: str
    ranked: RetrievalArenaV2Binding

    @property
    def selected_split_policy_version(self) -> str:
        return self.split_policy_version or "corpus_stratified_grouped_75_25_v1"

    @model_serializer(mode="wrap")
    def preserve_legacy_serialization(self, handler):
        payload = handler(self)
        if self.split_policy_version is None:
            payload.pop("split_policy_version", None)
        return payload

    @model_validator(mode="after")
    def split_binding(self):
        if (self.split_decision == "preserve_committed_split") != (self.expected_sealed_manifest_hash is not None):
            raise ValueError("evaluator-preparation-split-decision")
        from datetime import datetime
        stamp = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError("evaluator-preparation-timestamp")
        if self.ranked.metadata:
            raise ValueError("evaluator-preparation-ranked-extension")
        return self


class ExposureProvenance(Closed):
    """No free-form text or paths: owner evidence remains in private storage."""
    schema_version: Literal["docspectra.exposure_provenance.v1"]
    source_kind: Literal["synthetic", "historical_private", "historical_published"]
    prior_use: Literal["known", "none_attested", "unknown"]
    publication: Literal["known", "none_attested", "unknown"]
    agent_exposure: Literal["known", "none_attested", "unknown"]
    source_evidence_sha256: Hash
    owner_statement_sha256: Hash
    history_evidence_sha256: Hash

    def allowed_claim(self) -> str:
        if self.source_kind == "synthetic":
            return "synthetic_only"
        if "known" in (self.prior_use, self.publication, self.agent_exposure) or self.source_kind == "historical_published":
            return "historical_comparison_only"
        # Even a negative owner statement does not establish a fresh holdout.
        return "freshness_unestablished"


class SourceHashes(Closed):
    questions: Hash
    answers: Hash
    support: Hash
    scoring: Hash
    request: Hash
    exposure: Hash
    image: Hash
    provider: Hash
    dependency_lock: Hash


class PreparedCommitments(Closed):
    schema_version: Literal["docspectra.prepared_evaluator_commitments.v1"]
    status: Literal["inputs_prepared_no_reveal"]
    execution_authorized: Literal[False]
    purpose: Literal["synthetic_fixture", "owner_actual_inputs"]
    adapter_version: Literal["historical_exact_join_v1"]
    identity_policy: Literal["preserve_ids_sort_records_and_targets_v1"]
    duplicate_policy: Literal["reject_all_v1"]
    scientific_decision_sha256: Hash
    source_hashes: SourceHashes
    questions_sha256: Hash
    answers_sha256: Hash
    support_sha256: Hash
    scoring_sha256: Hash
    isolation: EvaluationCommitment
    isolation_record_hash: Hash
    private_output_hashes: dict[str, Hash]
    exposure: ExposureProvenance
    allowed_claim: Literal["synthetic_only", "historical_comparison_only", "freshness_unestablished"]
    ranked_binding_hash: Hash
    manifest_hash: Hash

    @model_validator(mode="after")
    def validate_projection(self):
        from docspectra_capstone.artifacts import sha256_json
        payload = self.model_dump(mode="json")
        claimed = payload.pop("manifest_hash")
        if claimed != sha256_json(payload) or self.allowed_claim != self.exposure.allowed_claim():
            raise ValueError("evaluator-preparation-manifest-invalid")
        if (self.purpose == "synthetic_fixture") != (self.exposure.source_kind == "synthetic"):
            raise ValueError("evaluator-preparation-purpose-mismatch")
        self.surface()
        return self

    def surface(self) -> EvaluationSurfaceCommitments:
        return EvaluationSurfaceCommitments(
            questions_sha256=self.questions_sha256, answers_sha256=self.answers_sha256,
            support_sha256=self.support_sha256, scoring_sha256=self.scoring_sha256,
            owner_admission_receipt_hash=self.manifest_hash, isolation=self.isolation)
