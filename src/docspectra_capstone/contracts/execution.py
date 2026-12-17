"""Execution-profile contracts and provider-neutral boundary records."""

from __future__ import annotations

import hashlib
import ipaddress
import json
from datetime import datetime
from enum import Enum
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, JsonValue, model_validator

from .base import ContractModel


def _identity_hash(payload: dict[str, JsonValue]) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StringEnum(str, Enum):
    """JSON-friendly enum base."""


class ExecutionProfileId(StringEnum):
    PERSONAL_HYBRID = "personal_hybrid"
    DGX_SPARK = "dgx_spark"
    HPC_RESERVED = "hpc_reserved"


class DataEgressPolicy(StringEnum):
    DENY = "deny"
    EXPLICIT_APPROVAL = "explicit_approval"
    ALLOW = "allow"


class FailurePolicy(StringEnum):
    FAIL_CLOSED = "fail_closed"
    FAIL_FAST = "fail_fast"
    MARK_DEGRADED = "mark_degraded"


class CapabilityStatus(StringEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class TaskStatus(StringEnum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class InferenceBackendId(StringEnum):
    DETERMINISTIC_STUB = "deterministic_stub"
    OLLAMA = "ollama"
    CLOUD = "cloud"


class DataClassification(StringEnum):
    PUBLIC = "public"
    REPOSITORY_INTERNAL = "repository_internal"
    RESTRICTED = "restricted"
    SECRET = "secret"


class AdmissionStatus(StringEnum):
    ADMITTED = "admitted"
    DENIED = "denied"


class DeclaredModelIdentity(ContractModel):
    """Configured model/runtime claims kept separate from observations."""

    schema_version: str = "docspectra.declared_model_identity.v1"
    provider: str
    policy_id: str
    model_reference: str
    model_name: str
    model_tag: str
    model_revision: str
    immutable_revision: bool
    quantization: str
    precision: str
    endpoint: str
    claim_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_claim_hash(self) -> "DeclaredModelIdentity":
        payload = {
            "schema_version": self.schema_version,
            "provider": self.provider,
            "policy_id": self.policy_id,
            "model_reference": self.model_reference,
            "model_name": self.model_name,
            "model_tag": self.model_tag,
            "model_revision": self.model_revision,
            "immutable_revision": self.immutable_revision,
            "quantization": self.quantization,
            "precision": self.precision,
            "endpoint": self.endpoint,
        }
        if self.claim_hash != _identity_hash(payload):
            raise ValueError("declared model identity claim_hash does not match")
        return self


class ObservedModelIdentity(ContractModel):
    """Immutable model and runtime identity observed through a local provider."""

    schema_version: str = "docspectra.observed_model_identity.v1"
    provider: str
    model_reference: str
    model_name: str
    model_tag: str
    model_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    model_revision: str = Field(pattern=r"^[0-9a-f]{12}$")
    quantization: str
    runtime_name: str
    runtime_version: str
    api_identity: str
    endpoint: str
    resolved_addresses: list[str]
    connected_peer_addresses: list[str]
    observation_sources: list[str]
    observed_at: datetime
    digest_addressed_invocation_supported: bool
    identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    record_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_observation(self) -> "ObservedModelIdentity":
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise ValueError("observed_at must be timezone-aware")
        for field_name in (
            "resolved_addresses",
            "connected_peer_addresses",
            "observation_sources",
        ):
            values = getattr(self, field_name)
            if not values:
                raise ValueError(f"{field_name} must not be empty")
            if values != sorted(set(values)):
                raise ValueError(f"{field_name} must be sorted and unique")
        if self.model_revision != self.model_digest.removeprefix("sha256:")[:12]:
            raise ValueError("model_revision must be the digest's 12-character prefix")
        identity_payload = {
            "schema_version": self.schema_version,
            "provider": self.provider,
            "model_reference": self.model_reference,
            "model_name": self.model_name,
            "model_tag": self.model_tag,
            "model_digest": self.model_digest,
            "model_revision": self.model_revision,
            "quantization": self.quantization,
            "runtime_name": self.runtime_name,
            "runtime_version": self.runtime_version,
            "api_identity": self.api_identity,
            "endpoint": self.endpoint,
            "digest_addressed_invocation_supported": (
                self.digest_addressed_invocation_supported
            ),
        }
        if self.identity_hash != _identity_hash(identity_payload):
            raise ValueError("observed model identity_hash does not match")
        record_payload = {
            **identity_payload,
            "resolved_addresses": self.resolved_addresses,
            "connected_peer_addresses": self.connected_peer_addresses,
            "observation_sources": self.observation_sources,
            "observed_at": self.observed_at.isoformat(),
            "identity_hash": self.identity_hash,
        }
        if self.record_hash != _identity_hash(record_payload):
            raise ValueError("observed model record_hash does not match")
        return self


class ModelIdentityVerification(ContractModel):
    schema_version: str = "docspectra.model_identity_verification.v1"
    policy_id: str
    declared_model_identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_model_identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_record_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["matched"]
    checked_at: datetime
    verification_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_checked_at(self) -> "ModelIdentityVerification":
        if self.checked_at.tzinfo is None or self.checked_at.utcoffset() is None:
            raise ValueError("checked_at must be timezone-aware")
        payload = {
            "schema_version": self.schema_version,
            "policy_id": self.policy_id,
            "declared_model_identity_hash": self.declared_model_identity_hash,
            "observed_model_identity_hash": self.observed_model_identity_hash,
            "observed_record_hash": self.observed_record_hash,
            "status": self.status,
            "checked_at": self.checked_at.isoformat(),
        }
        if self.verification_hash != _identity_hash(payload):
            raise ValueError("model identity verification_hash does not match")
        return self


class ExperimentManifest(ContractModel):
    experiment_id: str
    condition_id: str
    corpus_snapshot_id: str
    source_git_commit: str
    source_identity_id: str | None = None
    source_identity_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    source_git_dag_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    upstream_source_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    upstream_source_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_execution_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_execution_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    prepared_baseline_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    prepared_baseline_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    upstream_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    corpus_id: str | None = None
    schema_version: str
    metric_catalog_version: str
    rule_catalog_version: str
    selection_policy_version: str
    workflow_protocol_version: str
    prompt_bundle_version: str
    evaluation_config_version: str
    question_set_id: str
    question_set_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    graph_snapshot_id: str | None = None
    support_surface_id: str | None = None
    retrieval_arena_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    retrieval_run_manifest_hashes: dict[str, str] = Field(default_factory=dict)
    seed_policy: dict[str, JsonValue]
    actual_seed: int | None = None
    numerical_equivalence_policy_version: str
    canonical_input_hashes: dict[str, str]

    @model_validator(mode="after")
    def validate_retrieval_references(self) -> "ExperimentManifest":
        proof_fields = (
            self.source_identity_manifest_hash,
            self.source_git_dag_manifest_hash,
            self.upstream_source_commit,
            self.upstream_source_tree,
            self.translated_execution_commit,
            self.translated_execution_tree,
            self.prepared_baseline_commit,
            self.prepared_baseline_tree,
        )
        if any(value is not None for value in proof_fields):
            if self.source_identity_id is None or any(
                value is None for value in proof_fields
            ):
                raise ValueError("source/Git proof bindings must be complete")
            if self.source_git_commit != self.upstream_source_commit:
                raise ValueError(
                    "source_git_commit is the upstream-source compatibility alias"
                )
            if self.upstream_tree != self.upstream_source_tree:
                raise ValueError(
                    "upstream_tree is the upstream-source-tree compatibility alias"
                )
            if self.translated_tree != self.translated_execution_tree:
                raise ValueError(
                    "translated_tree is the translated-tree compatibility alias"
                )
            if (
                self.prepared_baseline_commit
                != self.translated_execution_commit
                or self.prepared_baseline_tree != self.translated_execution_tree
            ):
                raise ValueError(
                    "prepared baseline must bind the translated execution snapshot"
                )
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in self.retrieval_run_manifest_hashes.values()
        ):
            raise ValueError(
                "retrieval run manifest references must be lowercase SHA-256"
            )
        declared_seed = self.seed_policy.get("seed")
        if declared_seed is not None:
            if not isinstance(declared_seed, int) or isinstance(
                declared_seed, bool
            ):
                raise ValueError("seed_policy.seed must be an integer")
            if self.actual_seed != declared_seed:
                raise ValueError(
                    "actual_seed must equal the configured seed_policy seed"
                )
        return self


class ExecutionManifest(ContractModel):
    execution_id: str
    execution_profile: ExecutionProfileId
    host_architecture: str
    operating_system: str
    environment_digest: str
    runtime_versions: dict[str, str]
    resolved_capabilities: dict[str, CapabilityStatus]
    scheduler_backend: str
    inference_policy_id: str
    model_revision: str
    quantization_and_precision: str
    inference_parameters: dict[str, JsonValue]
    declared_model_identity: DeclaredModelIdentity | None = None
    observed_model_identity: ObservedModelIdentity | None = None
    observed_model_identity_post: ObservedModelIdentity | None = None
    actual_seed: int | None = None
    numerical_backend: str
    worker_topology: dict[str, JsonValue]
    retry_policy: dict[str, JsonValue]
    artifact_store: str
    telemetry_exporters: list[str]

    @model_validator(mode="after")
    def validate_actual_seed(self) -> "ExecutionManifest":
        configured_seed = self.inference_parameters.get("seed")
        if configured_seed is not None:
            if not isinstance(configured_seed, int) or isinstance(
                configured_seed, bool
            ):
                raise ValueError("inference_parameters.seed must be an integer")
            if self.actual_seed != configured_seed:
                raise ValueError(
                    "actual_seed must equal the configured inference seed"
                )
        backend = self.inference_parameters.get("backend")
        identities = (
            self.declared_model_identity,
            self.observed_model_identity,
            self.observed_model_identity_post,
        )
        if backend == InferenceBackendId.OLLAMA.value:
            if any(identity is None for identity in identities):
                raise ValueError(
                    "Ollama execution manifests require declared, pre-call, "
                    "and post-call observed identities"
                )
            assert self.declared_model_identity is not None
            assert self.observed_model_identity is not None
            assert self.observed_model_identity_post is not None
            if (
                self.observed_model_identity.identity_hash
                != self.observed_model_identity_post.identity_hash
            ):
                raise ValueError("Ollama pre/post observed identities do not match")
            if self.model_revision != self.observed_model_identity.model_revision:
                raise ValueError("model_revision must come from observed identity")
            if (
                self.quantization_and_precision.split("/", maxsplit=1)[0].upper()
                != self.observed_model_identity.quantization.upper()
            ):
                raise ValueError(
                    "quantization_and_precision must use observed quantization"
                )
        elif any(identity is not None for identity in identities):
            if not all(identity is not None for identity in identities):
                raise ValueError("model identity bindings must be complete")
        return self


class ExecutionProfile(ContractModel):
    profile_id: ExecutionProfileId
    profile_schema_version: str
    required_capabilities: list[str]
    optional_capabilities: list[str]
    resource_limits: dict[str, JsonValue]
    allowed_inference_backends: list[str]
    allowed_scheduler_backends: list[str]
    allowed_artifact_stores: list[str]
    data_egress_policy: DataEgressPolicy
    telemetry_requirements: list[str]
    failure_policy: FailurePolicy


class StructuredOutputStringProperty(ContractModel):
    type: Literal["string"] = "string"
    enum: list[str] | None = None

    @model_validator(mode="after")
    def validate_enum(self) -> "StructuredOutputStringProperty":
        if self.enum is not None and (
            not self.enum
            or len(set(self.enum)) != len(self.enum)
            or any(not value for value in self.enum)
        ):
            raise ValueError("structured output enum must be non-empty and unique")
        return self


class StructuredOutputArrayProperty(ContractModel):
    type: Literal["array"] = "array"
    items: StructuredOutputStringProperty | StructuredOutputObjectSchema


class StructuredOutputObjectSchema(ContractModel):
    type: Literal["object"] = "object"
    properties: dict[
        str,
        StructuredOutputStringProperty
        | StructuredOutputArrayProperty
        | StructuredOutputObjectSchema,
    ]
    required: list[str]
    additional_properties: Literal[False] = False

    @model_validator(mode="after")
    def validate_closed_world(self) -> "StructuredOutputObjectSchema":
        if not self.properties or any(
            not name or name != name.strip() for name in self.properties
        ):
            raise ValueError("structured output properties must be non-empty")
        if len(set(self.required)) != len(self.required):
            raise ValueError("structured output required fields must be unique")
        if set(self.required) != set(self.properties):
            raise ValueError(
                "structured output requires every and only declared property"
            )
        if self.required != sorted(self.properties):
            raise ValueError("structured output required fields must be canonical")
        return self


class InferenceRequest(ContractModel):
    request_id: str
    prompt: str
    model_policy_id: str
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    estimated_input_tokens: int = Field(default=0, ge=0)
    max_output_tokens: int = Field(default=0, ge=0)
    data_classification: DataClassification = DataClassification.REPOSITORY_INTERNAL
    require_structured_output: bool = True
    structured_output_schema: StructuredOutputObjectSchema | None = None

    @model_validator(mode="after")
    def validate_structured_output(self) -> "InferenceRequest":
        if (
            self.structured_output_schema is not None
            and not self.require_structured_output
        ):
            raise ValueError(
                "structured output schema requires require_structured_output"
            )
        return self


class InferenceRequestArtifact(ContractModel):
    schema_version: str = "docspectra.inference_request_artifact.v1"
    request: InferenceRequest
    artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_artifact_hash(self) -> "InferenceRequestArtifact":
        payload = self.model_dump(
            mode="json", exclude={"artifact_hash", "metadata"}
        )
        if self.artifact_hash != _identity_hash(payload):
            raise ValueError("inference request artifact_hash does not match")
        return self


class InferenceResponse(ContractModel):
    request_id: str
    output_text: str
    provider: str
    model_revision: str
    observed_model_identity_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    observed_model_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    output_hash: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def validate_observed_binding(self) -> "InferenceResponse":
        expected = _identity_hash({"output_text": self.output_text})
        if self.output_hash != expected:
            raise ValueError(
                "output_hash does not match exact UTF-8 output_text"
            )
        if self.provider == InferenceBackendId.OLLAMA.value and (
            self.observed_model_identity_hash is None
            or self.observed_model_digest is None
        ):
            raise ValueError("Ollama responses require observed identity binding")
        return self


class RequestJournalState(StringEnum):
    PLANNED = "planned"
    RESERVED = "reserved"
    DISPATCH_STARTED = "dispatch_started"
    RESPONSE_RECEIVED = "response_received"
    NORMALIZED = "normalized"
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"


class ResumeDecision(StringEnum):
    NEW_RESERVATION = "new_reservation"
    RESUME_PRE_DISPATCH = "resume_pre_dispatch"
    ADOPT_MATCHING_RESPONSE = "adopt_matching_response"
    REPLAY_COMPLETED = "replay_completed"
    REFUSE_AMBIGUOUS = "refuse_ambiguous"
    REFUSE_MISMATCH = "refuse_mismatch"


class ScientificRequestIdentity(ContractModel):
    """Complete deterministic identity for one at-most-once model request."""

    schema_version: str = "docspectra.scientific_request_identity.v1"
    request_identity_id: str
    request_id: str
    experiment_id: str = "not_applicable"
    block_id: str = "not_applicable"
    seed: int = 0
    condition_execution_id: str = "not_applicable"
    source_identity_id: str
    corpus_id: str
    condition_id: str
    candidate_id: str
    role: str
    prompt_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    profile_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    budget_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    declared_model_claim_hash: str = "not_applicable"
    observed_model_identity_hash: str
    observed_model_record_hash: str = "not_applicable"
    attempt_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_hashes: dict[str, str]
    identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_identity(self) -> "ScientificRequestIdentity":
        if not self.input_hashes or any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in self.input_hashes.values()
        ):
            raise ValueError("request input_hashes must be non-empty SHA-256 values")
        payload = self.model_dump(mode="json", exclude={"identity_hash", "metadata"})
        if self.identity_hash != _identity_hash(payload):
            raise ValueError("scientific request identity_hash does not match")
        return self


class RequestJournalTransition(ContractModel):
    """One self-hashed monotonic transition in an execution journal."""

    schema_version: str = "docspectra.request_journal_transition.v1"
    sequence: int = Field(ge=1)
    state: RequestJournalState
    stage: str
    reason: str
    response_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    resume_decision: ResumeDecision
    previous_transition_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    created_at: datetime
    transition_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_transition(self) -> "RequestJournalTransition":
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("journal transition created_at must be timezone-aware")
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in self.artifact_hashes.values()
        ):
            raise ValueError("journal artifact hashes must be lowercase SHA-256")
        payload = self.model_dump(
            mode="json",
            exclude={"transition_hash", "metadata"},
        )
        if self.transition_hash != _identity_hash(payload):
            raise ValueError("request journal transition_hash does not match")
        return self


class RequestExecutionJournal(ContractModel):
    """Atomic at-most-once reservation and replay record."""

    schema_version: str = "docspectra.request_execution_journal.v1"
    journal_id: str
    request_identity: ScientificRequestIdentity
    transitions: list[RequestJournalTransition]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_journal(self) -> "RequestExecutionJournal":
        if not self.transitions:
            raise ValueError("request execution journal requires transitions")
        previous: str | None = None
        normal_order = {
            RequestJournalState.PLANNED: 0,
            RequestJournalState.RESERVED: 1,
            RequestJournalState.DISPATCH_STARTED: 2,
            RequestJournalState.RESPONSE_RECEIVED: 3,
            RequestJournalState.NORMALIZED: 4,
            RequestJournalState.COMPLETED: 5,
        }
        last_rank = -1
        terminal_seen = False
        for index, transition in enumerate(self.transitions, start=1):
            if transition.sequence != index:
                raise ValueError("journal transition sequence is not contiguous")
            if transition.previous_transition_hash != previous:
                raise ValueError("journal transition hash chain is broken")
            if terminal_seen:
                raise ValueError("journal cannot transition after a terminal state")
            if transition.state in {
                RequestJournalState.FAILED,
                RequestJournalState.INCOMPLETE,
            }:
                terminal_seen = True
            else:
                rank = normal_order[transition.state]
                if rank < last_rank:
                    raise ValueError("journal transitions must be monotonic")
                last_rank = rank
                terminal_seen = transition.state is RequestJournalState.COMPLETED
            previous = transition.transition_hash
        payload = self.model_dump(mode="json", exclude={"manifest_hash", "metadata"})
        if self.manifest_hash != _identity_hash(payload):
            raise ValueError("request execution journal manifest_hash does not match")
        return self


class ModelPolicyConfig(ContractModel):
    schema_version: str = "docspectra.model_policy.v1"
    policy_id: str
    policy_version: str
    backend: InferenceBackendId
    model_name: str
    model_revision: str
    immutable_revision: bool
    quantization: str
    precision: str
    context_window_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0.0)
    top_p: float = Field(gt=0.0, le=1.0)
    seed: int
    thinking: bool
    model_weight_bytes: int = Field(ge=0)
    context_cache_bytes_per_request: int = Field(ge=0)
    runtime_overhead_bytes: int = Field(ge=0)
    requested_concurrency: int = Field(ge=1)
    timeout_seconds: float = Field(gt=0.0)
    max_attempts: int = Field(ge=1)
    endpoint: str | None = None

    @model_validator(mode="after")
    def validate_backend(self) -> "ModelPolicyConfig":
        if self.backend is InferenceBackendId.OLLAMA and not self.endpoint:
            raise ValueError("Ollama policies require an explicit endpoint")
        if self.backend is InferenceBackendId.OLLAMA:
            if not self.immutable_revision:
                raise ValueError("Ollama policies require an immutable revision")
            revision = self.model_revision.removeprefix("sha256:")
            if (
                len(revision) not in {12, 64}
                or any(character not in "0123456789abcdef" for character in revision)
            ):
                raise ValueError(
                    "Ollama model_revision must be a lowercase 12- or "
                    "64-character digest"
                )
            final_segment = self.model_name.rsplit("/", maxsplit=1)[-1]
            if ":" not in final_segment:
                raise ValueError("Ollama model_name must include an explicit tag")
            assert self.endpoint is not None
            try:
                endpoint = urlsplit(self.endpoint)
                endpoint_port = endpoint.port
            except ValueError as error:
                raise ValueError(f"invalid Ollama endpoint: {error}") from error
            if (
                endpoint.scheme.lower() != "http"
                or endpoint.hostname is None
                or endpoint_port is None
                or endpoint.username is not None
                or endpoint.password is not None
                or endpoint.path not in {"", "/"}
                or endpoint.query
                or endpoint.fragment
            ):
                raise ValueError(
                    "Ollama endpoint must be an explicit loopback HTTP origin"
                )
            host = endpoint.hostname.lower()
            if host != "localhost":
                try:
                    address = ipaddress.ip_address(host)
                except ValueError as error:
                    raise ValueError(
                        "Ollama endpoint must use a loopback IP or localhost"
                    ) from error
                if address.is_unspecified or not address.is_loopback:
                    raise ValueError("Ollama endpoint must use a loopback address")
        if self.backend is InferenceBackendId.CLOUD and not self.endpoint:
            raise ValueError("cloud policies require an explicit endpoint")
        return self


class PersonalHybridProfileConfig(ContractModel):
    schema_version: str = "docspectra.personal_hybrid_profile.v1"
    profile_id: ExecutionProfileId
    profile_version: str
    default_backend: InferenceBackendId
    local_working_set_limit_bytes: int = Field(gt=0)
    max_concurrency: int = Field(ge=1)
    artifact_store: str
    scheduler_backend: str
    cloud_escalation_enabled: bool = False
    allowed_cloud_data_classifications: list[DataClassification] = Field(
        default_factory=list
    )
    telemetry_exporters: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_personal_profile(self) -> "PersonalHybridProfileConfig":
        if self.profile_id is not ExecutionProfileId.PERSONAL_HYBRID:
            raise ValueError("personal profile config must use personal_hybrid")
        if self.default_backend is InferenceBackendId.CLOUD:
            raise ValueError("personal_hybrid cannot default to cloud inference")
        if not self.cloud_escalation_enabled and self.allowed_cloud_data_classifications:
            raise ValueError(
                "disabled cloud escalation cannot declare allowed classifications"
            )
        return self


class WorkingSetAdmission(ContractModel):
    policy_id: str
    status: AdmissionStatus
    model_weight_bytes: int = Field(ge=0)
    context_cache_bytes: int = Field(ge=0)
    runtime_overhead_bytes: int = Field(ge=0)
    concurrency: int = Field(ge=1)
    total_working_set_bytes: int = Field(ge=0)
    limit_bytes: int = Field(gt=0)
    reason: str


class EgressDecision(ContractModel):
    policy_id: str
    backend: InferenceBackendId
    data_classification: DataClassification
    status: AdmissionStatus
    reason: str


class ScheduledTask(ContractModel):
    task_key: str
    canonical_input_hash: str
    payload: dict[str, JsonValue]
    idempotency_key: str


class TaskResult(ContractModel):
    task_key: str
    output_hash: str
    status: TaskStatus
    payload: dict[str, JsonValue]


class CapabilityReport(ContractModel):
    capabilities: dict[str, CapabilityStatus]


class TelemetryRecord(ContractModel):
    namespace: str
    measurements: dict[str, int | float | str | bool]


class StubExperimentFixture(ContractModel):
    fixture_id: str
    records: list[dict[str, JsonValue]]


class StubReplayResult(ContractModel):
    fixture_id: str
    scientific_artifact_hash: str
    scientific_records: list[dict[str, JsonValue]]
    execution_manifest: ExecutionManifest
