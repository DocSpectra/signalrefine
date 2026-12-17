"""Typed observed-model, completed-call, and condition call-set contracts."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from docspectra_capstone.artifacts import sha256_json

from .base import ContractModel

SHA256 = r"^[0-9a-f]{64}$"
MODEL_DIGEST = r"^sha256:[0-9a-f]{64}$"


class ConditionCallSemantics(str, Enum):
    BASELINE_NO_MODEL = "baseline_no_model"
    GOVERNED_AUTHOR = "governed_author"
    FRONTIER_DIRECT = "frontier_direct"


class CompletedCallBinding(ContractModel):
    """One terminal journal bound to its observed request and retained result."""

    schema_version: str = "docspectra.completed_call_binding.v1"
    binding_id: str
    experiment_id: str
    block_id: str
    seed: int
    condition_id: str
    condition_execution_id: str
    request_id: str
    candidate_id: str
    role: str
    request_identity_hash: str = Field(pattern=SHA256)
    declared_model_claim_hash: str = Field(pattern=SHA256)
    observed_model_identity_hash: str = Field(pattern=SHA256)
    observed_model_digest: str = Field(pattern=MODEL_DIGEST)
    observed_pre_record_hash: str = Field(pattern=SHA256)
    observed_post_record_hash: str = Field(pattern=SHA256)
    journal_id: str
    completed_journal_hash: str = Field(pattern=SHA256)
    terminal_transition_hash: str = Field(pattern=SHA256)
    raw_response_artifact_hash: str = Field(pattern=SHA256)
    response_output_hash: str = Field(pattern=SHA256)
    inference_response_artifact_hash: str = Field(pattern=SHA256)
    execution_manifest_artifact_hash: str = Field(pattern=SHA256)
    model_invocation_id: str
    model_invocation_hash: str = Field(pattern=SHA256)
    author_transformation_manifest_hash: str | None = Field(
        default=None, pattern=SHA256
    )
    patch_id: str | None = None
    patch_hash: str | None = Field(default=None, pattern=SHA256)
    normalization_audit_hash: str | None = Field(default=None, pattern=SHA256)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    runtime_ms: float = Field(ge=0.0)
    terminal_status: str
    binding_hash: str = Field(pattern=SHA256)

    @model_validator(mode="after")
    def validate_binding(self) -> "CompletedCallBinding":
        if self.terminal_status != "completed":
            raise ValueError("completed-call binding requires a completed journal")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("completed-call token total does not add up")
        optional_patch = (
            self.author_transformation_manifest_hash,
            self.patch_id,
            self.patch_hash,
            self.normalization_audit_hash,
        )
        if any(item is not None for item in optional_patch) and any(
            item is None for item in optional_patch
        ):
            raise ValueError(
                "guided completed calls require transformation, patch, and audit binding"
            )
        payload = self.model_dump(
            mode="json", exclude={"binding_hash", "metadata"}
        )
        if self.binding_hash != sha256_json(payload):
            raise ValueError("completed-call binding_hash does not match")
        return self


class ConditionCallSetManifest(ContractModel):
    """Exact one-source accounting for every request in one condition."""

    schema_version: str = "docspectra.condition_call_set_manifest.v1"
    call_set_id: str
    experiment_id: str
    block_id: str
    seed: int
    condition_id: str
    condition_execution_id: str
    semantics: ConditionCallSemantics
    expected_candidate_ids: list[str]
    expected_request_ids: list[str]
    expected_request_count: int = Field(ge=0)
    completed_call_binding_hashes: list[str]
    completed_journal_hashes: list[str]
    request_identity_hashes: list[str]
    proposal_ids: list[str]
    normalization_audit_hashes: list[str]
    author_transformation_manifest_hashes: list[str]
    condition_model_invocation_ids: list[str]
    observed_model_identity_hash: str | None = Field(default=None, pattern=SHA256)
    observed_model_digest: str | None = Field(default=None, pattern=MODEL_DIGEST)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    runtime_ms: float = Field(ge=0.0)
    budget_charge_count: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    incomplete_count: int = Field(ge=0)
    manifest_hash: str = Field(pattern=SHA256)

    @model_validator(mode="after")
    def validate_call_set(self) -> "ConditionCallSetManifest":
        if self.expected_request_ids != sorted(set(self.expected_request_ids)):
            raise ValueError("expected request IDs must be sorted and unique")
        if self.expected_candidate_ids != sorted(set(self.expected_candidate_ids)):
            raise ValueError("expected candidate IDs must be sorted and unique")
        if self.expected_request_count != len(self.expected_request_ids):
            raise ValueError("expected request count does not match request IDs")
        if self.expected_request_count != len(self.expected_candidate_ids):
            raise ValueError("expected request count does not match candidate plan")
        exact_lists = (
            self.completed_call_binding_hashes,
            self.completed_journal_hashes,
            self.request_identity_hashes,
            self.condition_model_invocation_ids,
        )
        if any(items != sorted(set(items)) for items in exact_lists):
            raise ValueError("call-set identity inventories must be sorted and unique")
        proposal_lists = (
            self.proposal_ids,
            self.normalization_audit_hashes,
            self.author_transformation_manifest_hashes,
        )
        if any(items != sorted(set(items)) for items in proposal_lists):
            raise ValueError(
                "proposal and transformation inventories must be sorted and unique"
            )
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("condition call-set token total does not add up")
        if (
            self.completed_count
            + self.failed_count
            + self.incomplete_count
            != self.expected_request_count
        ):
            raise ValueError("terminal call counts do not match expected requests")
        if self.semantics is ConditionCallSemantics.BASELINE_NO_MODEL:
            if self.expected_request_count != 0 or any(exact_lists):
                raise ValueError("baseline must have an exact zero-call set")
            if (
                self.proposal_ids
                or self.normalization_audit_hashes
                or self.author_transformation_manifest_hashes
                or self.observed_model_identity_hash is not None
                or self.observed_model_digest is not None
                or self.budget_charge_count
                or self.total_tokens
                or self.runtime_ms
            ):
                raise ValueError("baseline cannot carry model-call projections")
        else:
            if any(len(items) != self.expected_request_count for items in exact_lists):
                raise ValueError("request/journal/binding/invocation accounting is not bijective")
            # S051a: a governed condition with zero completed calls (every
            # candidate terminal at preparation or rejected, its calls retired)
            # is an exact zero-call set with no observed identity of its own;
            # the workflow admits the block's identity. A corpus-frame
            # control lands here on a small corpus.
            if self.expected_request_count == 0 and self.semantics is ConditionCallSemantics.GOVERNED_AUTHOR:
                if (
                    self.observed_model_identity_hash is not None
                    or self.observed_model_digest is not None
                    or self.proposal_ids
                    or self.normalization_audit_hashes
                    or self.author_transformation_manifest_hashes
                    or self.budget_charge_count
                    or self.total_tokens
                    or self.runtime_ms
                ):
                    raise ValueError("a zero-call governed condition cannot carry model-call projections")
                return self
            if self.expected_request_count == 0:
                raise ValueError("governed conditions require nonzero expected calls")
            if (
                self.observed_model_identity_hash is None
                or self.observed_model_digest is None
            ):
                raise ValueError("governed call sets require observed model evidence")
            if self.budget_charge_count != self.expected_request_count:
                raise ValueError("each dispatch must receive exactly one budget charge")
            if self.semantics is ConditionCallSemantics.GOVERNED_AUTHOR:
                if (
                    len(self.proposal_ids) != self.expected_request_count
                    or len(self.normalization_audit_hashes)
                    != self.expected_request_count
                    or len(self.author_transformation_manifest_hashes)
                    != self.expected_request_count
                ):
                    raise ValueError(
                        "guided call/proposal/audit/transformation accounting is not bijective"
                    )
            elif (
                self.normalization_audit_hashes
                or self.author_transformation_manifest_hashes
            ):
                raise ValueError(
                    "Frontier Direct cannot claim guided transformation projections"
                )
        payload = self.model_dump(
            mode="json", exclude={"manifest_hash", "metadata"}
        )
        if self.manifest_hash != sha256_json(payload):
            raise ValueError("condition call-set manifest_hash does not match")
        return self


class HistoricalCallProvenanceClassification(ContractModel):
    """Read-only classification for legacy evidence without invented repair."""

    schema_version: str = "docspectra.historical_call_provenance.v1"
    source_label: str
    terminal_status: str
    completed_journal_count: int = Field(ge=0)
    aggregate_projection_count: int = Field(ge=0)
    exact_call_set_available: bool
    scientifically_corrected: bool
    reason: str
    classification_hash: str = Field(pattern=SHA256)

    @model_validator(mode="after")
    def validate_classification(self) -> "HistoricalCallProvenanceClassification":
        if self.scientifically_corrected:
            raise ValueError("legacy classification may not repair historical evidence")
        payload = self.model_dump(
            mode="json", exclude={"classification_hash", "metadata"}
        )
        if self.classification_hash != sha256_json(payload):
            raise ValueError("historical classification_hash does not match")
        return self
