"""Governed personal_hybrid model admission and execution."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import yaml

from docspectra_capstone.artifacts import (
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_id,
    write_json,
    write_jsonl,
)
from docspectra_capstone.representation import load_portable_yaml
from docspectra_capstone.contracts.core import (
    ModelInvocation,
    PolicyDecision,
    PolicyDecisionType,
    RunStatus,
)
from docspectra_capstone.contracts.execution import (
    AdmissionStatus,
    CapabilityStatus,
    DataClassification,
    DeclaredModelIdentity,
    EgressDecision,
    ExecutionManifest,
    ExecutionProfileId,
    InferenceBackendId,
    InferenceRequest,
    InferenceResponse,
    ModelPolicyConfig,
    ObservedModelIdentity,
    PersonalHybridProfileConfig,
    RequestExecutionJournal,
    RequestJournalState,
    ResumeDecision,
    WorkingSetAdmission,
)
from docspectra_capstone.observability import (
    admit_model_invocations,
    load_budget_policy,
)

from .interfaces import InferenceBackend, ModelIdentityProvider
from .journal import (
    RAW_RESPONSE_FILENAME,
    ExecutionJournalError,
    append_transition,
    build_request_artifact,
    build_request_identity,
    create_or_load_journal,
    REQUEST_ARTIFACT_FILENAME,
)
from .ollama import (
    InferenceRuntimeError,
    OllamaInferenceBackend,
    verify_observed_identity,
)
from .stub import DeterministicStubInferenceBackend


class PersonalInferenceError(RuntimeError):
    """Raised when personal inference is denied or cannot complete safely."""


@dataclass(frozen=True)
class PersonalInferenceResult:
    response: InferenceResponse
    execution_manifest: ExecutionManifest
    working_set_admission: WorkingSetAdmission
    egress_decision: EgressDecision
    model_invocation: ModelInvocation
    declared_model_identity: DeclaredModelIdentity | None
    observed_model_identity: ObservedModelIdentity | None
    observed_model_identity_post: ObservedModelIdentity | None
    request_journal: RequestExecutionJournal
    resume_decision: ResumeDecision
    attempts: int
    output_dir: Path


def _load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        payload = load_portable_yaml(Path(path))
    except (OSError, yaml.YAMLError) as error:
        raise PersonalInferenceError(f"invalid configuration: {error}") from error
    if not isinstance(payload, dict):
        raise PersonalInferenceError("configuration root must be a mapping")
    return payload


def load_personal_profile(path: str | Path) -> PersonalHybridProfileConfig:
    try:
        return PersonalHybridProfileConfig.model_validate(
            _load_yaml(path), strict=False
        )
    except ValueError as error:
        raise PersonalInferenceError(f"invalid personal profile: {error}") from error


def load_model_policy(path: str | Path) -> ModelPolicyConfig:
    try:
        return ModelPolicyConfig.model_validate(_load_yaml(path), strict=False)
    except ValueError as error:
        raise PersonalInferenceError(f"invalid model policy: {error}") from error


def admit_working_set(
    profile: PersonalHybridProfileConfig,
    policy: ModelPolicyConfig,
) -> WorkingSetAdmission:
    context_bytes = (
        policy.context_cache_bytes_per_request * policy.requested_concurrency
    )
    total = policy.model_weight_bytes + context_bytes + policy.runtime_overhead_bytes
    violations: list[str] = []
    if policy.requested_concurrency > profile.max_concurrency:
        violations.append(
            f"requested concurrency {policy.requested_concurrency} exceeds "
            f"profile maximum {profile.max_concurrency}"
        )
    if total > profile.local_working_set_limit_bytes:
        violations.append(
            f"estimated working set {total} exceeds limit "
            f"{profile.local_working_set_limit_bytes}"
        )
    admitted = not violations
    return WorkingSetAdmission(
        policy_id=policy.policy_id,
        status=AdmissionStatus.ADMITTED if admitted else AdmissionStatus.DENIED,
        model_weight_bytes=policy.model_weight_bytes,
        context_cache_bytes=context_bytes,
        runtime_overhead_bytes=policy.runtime_overhead_bytes,
        concurrency=policy.requested_concurrency,
        total_working_set_bytes=total,
        limit_bytes=profile.local_working_set_limit_bytes,
        reason=(
            "within aggregate personal local-model working-set and concurrency limits"
            if admitted
            else "; ".join(violations)
        ),
    )


def decide_egress(
    profile: PersonalHybridProfileConfig,
    policy: ModelPolicyConfig,
    *,
    data_classification: DataClassification,
    run_allows_cloud: bool,
    budget_admitted: bool,
) -> EgressDecision:
    if policy.backend is not InferenceBackendId.CLOUD:
        return EgressDecision(
            policy_id=policy.policy_id,
            backend=policy.backend,
            data_classification=data_classification,
            status=AdmissionStatus.ADMITTED,
            reason="local backend does not transmit repository evidence",
        )
    checks = {
        "profile cloud escalation is disabled": profile.cloud_escalation_enabled,
        "run policy did not allow cloud escalation": run_allows_cloud,
        "data classification is not approved for cloud egress": (
            data_classification in profile.allowed_cloud_data_classifications
        ),
        "S010 budget admission denied the request": budget_admitted,
    }
    failures = [reason for reason, passed in checks.items() if not passed]
    return EgressDecision(
        policy_id=policy.policy_id,
        backend=policy.backend,
        data_classification=data_classification,
        status=AdmissionStatus.DENIED if failures else AdmissionStatus.ADMITTED,
        reason=(
            "; ".join(failures)
            if failures
            else "profile, run, data-classification, and budget gates approved"
        ),
    )


def build_execution_manifest(
    profile: PersonalHybridProfileConfig,
    policy: ModelPolicyConfig,
    *,
    execution_id: str,
    declared_identity: DeclaredModelIdentity | None = None,
    observed_identity: ObservedModelIdentity | None = None,
    observed_identity_post: ObservedModelIdentity | None = None,
) -> ExecutionManifest:
    if policy.backend is InferenceBackendId.OLLAMA and (
        declared_identity is None
        or observed_identity is None
        or observed_identity_post is None
    ):
        raise PersonalInferenceError(
            "Ollama execution manifest requires observed pre/post identity"
        )
    model_revision = (
        observed_identity.model_revision
        if observed_identity is not None
        else policy.model_revision
    )
    quantization = (
        observed_identity.quantization
        if observed_identity is not None
        else policy.quantization
    )
    environment = {
        "architecture": platform.machine() or "unknown",
        "operating_system": platform.system() or "unknown",
        "python": platform.python_version(),
    }
    return ExecutionManifest(
        execution_id=execution_id,
        execution_profile=ExecutionProfileId.PERSONAL_HYBRID,
        host_architecture=environment["architecture"],
        operating_system=environment["operating_system"],
        environment_digest=f"sha256:{sha256_json(environment)}",
        runtime_versions={
            "inference_adapter": "personal-hybrid-v1",
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            **(
                {"ollama": observed_identity.runtime_version}
                if observed_identity is not None
                else {}
            ),
        },
        resolved_capabilities={
            "python": CapabilityStatus.AVAILABLE,
            policy.backend.value: CapabilityStatus.AVAILABLE,
        },
        scheduler_backend=profile.scheduler_backend,
        inference_policy_id=policy.policy_id,
        model_revision=model_revision,
        quantization_and_precision=f"{quantization}/{policy.precision}",
        inference_parameters={
            "backend": policy.backend.value,
            "context_window_tokens": policy.context_window_tokens,
            "max_output_tokens": policy.max_output_tokens,
            "temperature": policy.temperature,
            "top_p": policy.top_p,
            "seed": policy.seed,
            "thinking": policy.thinking,
            "immutable_revision": policy.immutable_revision,
        },
        declared_model_identity=declared_identity,
        observed_model_identity=observed_identity,
        observed_model_identity_post=observed_identity_post,
        actual_seed=policy.seed,
        numerical_backend="profile-independent-cpu",
        worker_topology={
            "workers": policy.requested_concurrency,
            "bounded": True,
        },
        retry_policy={
            "max_attempts": policy.max_attempts,
            "timeout_seconds": policy.timeout_seconds,
        },
        artifact_store=profile.artifact_store,
        telemetry_exporters=profile.telemetry_exporters,
        metadata={
            "profile_version": profile.profile_version,
            "model_name": policy.model_name,
            "model_policy_version": policy.policy_version,
        },
    )


def run_personal_inference(
    *,
    profile: PersonalHybridProfileConfig,
    policy: ModelPolicyConfig,
    budget_policy_path: str | Path,
    request: InferenceRequest,
    output_dir: str | Path,
    allow_live_ollama: bool = False,
    run_allows_cloud: bool = False,
    backend: InferenceBackend | None = None,
    identity_provider: ModelIdentityProvider | None = None,
    created_at: datetime | None = None,
    identity_observed_at: datetime | None = None,
    request_identity_context: dict[str, Any] | None = None,
    wall_time_limit_seconds: float | None = None,
    failure_injector: Callable[[str], None] | None = None,
) -> PersonalInferenceResult:
    """Execute or replay one deterministic request without duplicate dispatch."""

    def inject(point: str) -> None:
        if failure_injector is not None:
            failure_injector(point)

    timestamp = created_at or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise PersonalInferenceError("created_at must be timezone-aware")
    if identity_observed_at is not None and (
        identity_observed_at.tzinfo is None
        or identity_observed_at.utcoffset() is None
    ):
        raise PersonalInferenceError("identity_observed_at must be timezone-aware")
    if request.model_policy_id != policy.policy_id:
        raise PersonalInferenceError("request model policy does not match configuration")
    if request.max_output_tokens > policy.max_output_tokens:
        raise PersonalInferenceError("request exceeds model-policy output limit")
    if wall_time_limit_seconds is not None and wall_time_limit_seconds <= 0:
        raise PersonalInferenceError("wall_time_limit_seconds must be positive")
    working_set = admit_working_set(profile, policy)
    if (
        policy.backend is not InferenceBackendId.CLOUD
        and working_set.status is AdmissionStatus.DENIED
    ):
        raise PersonalInferenceError(working_set.reason)
    planned = ModelInvocation(
        invocation_id=stable_id(
            "model_invocation",
            {"request_id": request.request_id, "policy_id": policy.policy_id},
        ),
        session_id=stable_id("inference_session", {"request_id": request.request_id}),
        step_name="personal_hybrid.inference",
        agent_role="provider_neutral_inference",
        model_provider=policy.backend.value,
        model_name=policy.model_name,
        model_tier=0 if policy.backend is InferenceBackendId.DETERMINISTIC_STUB else 1,
        input_token_estimate=request.estimated_input_tokens,
        output_token_count=request.max_output_tokens,
        latency_ms=policy.timeout_seconds * 1000.0,
        status=RunStatus.PENDING,
        created_at=timestamp,
        metadata={
            "task_key": request.request_id,
            "idempotency_key": request.request_id,
            "payload_hash": sha256_json(request),
            "attempt_number": 1,
        },
    )
    budget_policy = load_budget_policy(budget_policy_path)
    if policy.max_attempts > budget_policy.max_attempts_per_task:
        raise PersonalInferenceError(
            f"model policy allows {policy.max_attempts} attempts but budget "
            f"policy allows {budget_policy.max_attempts_per_task}"
        )
    admitted, _, budget_decisions, admissions, _ = admit_model_invocations(
        [planned], budget_policy
    )
    budget_admitted = bool(admitted)
    egress = decide_egress(
        profile,
        policy,
        data_classification=request.data_classification,
        run_allows_cloud=run_allows_cloud,
        budget_admitted=budget_admitted,
    )
    if not budget_admitted:
        raise PersonalInferenceError(admissions[0].reason)
    if egress.status is AdmissionStatus.DENIED:
        raise PersonalInferenceError(egress.reason)
    if policy.backend is InferenceBackendId.CLOUD:
        raise PersonalInferenceError(
            "cloud egress gates passed but no cloud provider adapter is configured"
        )
    if policy.backend is InferenceBackendId.OLLAMA and not allow_live_ollama:
        raise PersonalInferenceError(
            "live Ollama requires explicit --allow-live-ollama opt-in"
        )
    selected_backend = backend
    if selected_backend is None:
        selected_backend = (
            DeterministicStubInferenceBackend()
            if policy.backend is InferenceBackendId.DETERMINISTIC_STUB
            else OllamaInferenceBackend(policy)
        )
    ollama_identity_provider: ModelIdentityProvider | None = None
    if policy.backend is InferenceBackendId.OLLAMA:
        if identity_provider is not None:
            ollama_identity_provider = identity_provider
        elif isinstance(selected_backend, OllamaInferenceBackend):
            ollama_identity_provider = selected_backend
        else:
            ollama_identity_provider = OllamaInferenceBackend(policy)

    declared_identity: DeclaredModelIdentity | None = None
    observed_identity: ObservedModelIdentity | None = None
    observed_identity_post: ObservedModelIdentity | None = None

    if ollama_identity_provider is not None:
        try:
            observed_identity = ollama_identity_provider.observe_identity(
                observed_at=identity_observed_at
            )
            declared_identity = verify_observed_identity(policy, observed_identity)
            if isinstance(selected_backend, OllamaInferenceBackend):
                selected_backend.admit_identity(observed_identity)
        except (InferenceRuntimeError, OSError, TimeoutError, ValueError) as error:
            raise PersonalInferenceError(
                f"Ollama identity admission failed before dispatch: {error}"
            ) from error

    request_artifact = build_request_artifact(request)
    identity = build_request_identity(
        profile=profile,
        policy=policy,
        budget_policy_path=budget_policy_path,
        request=request,
        request_artifact=request_artifact,
        declared_model_claim_hash=(
            declared_identity.claim_hash
            if declared_identity is not None
            else None
        ),
        observed_identity=observed_identity,
        context=request_identity_context,
    )
    destination = Path(output_dir)
    try:
        journal, created = create_or_load_journal(
            output_dir=destination,
            identity=identity,
            request_artifact=request_artifact,
            created_at=timestamp,
        )
    except ExecutionJournalError as error:
        raise PersonalInferenceError(str(error)) from error

    state = journal.transitions[-1].state
    if state is RequestJournalState.COMPLETED:
        return _load_personal_inference_result(
            destination,
            resume_decision=ResumeDecision.REPLAY_COMPLETED,
        )
    if state in {RequestJournalState.FAILED, RequestJournalState.INCOMPLETE}:
        raise PersonalInferenceError(
            f"existing request journal is terminal: {state.value}; "
            "backend dispatch is refused"
        )

    raw_response_path = destination / RAW_RESPONSE_FILENAME
    response: InferenceResponse | None = None
    resume_decision = (
        ResumeDecision.NEW_RESERVATION
        if created
        else ResumeDecision.RESUME_PRE_DISPATCH
    )
    if raw_response_path.is_file():
        try:
            response = read_json(raw_response_path, InferenceResponse)
        except ValueError as error:
            raise PersonalInferenceError(
                "retained response artifact is malformed; dispatch is refused"
            ) from error
        if response.request_id != request.request_id:
            raise PersonalInferenceError(
                "retained response request identity does not match; dispatch is refused"
            )
        if response.provider != policy.backend.value:
            raise PersonalInferenceError(
                "retained response provider does not match; dispatch is refused"
            )
        resume_decision = ResumeDecision.ADOPT_MATCHING_RESPONSE
        if state in {
            RequestJournalState.PLANNED,
            RequestJournalState.RESERVED,
            RequestJournalState.DISPATCH_STARTED,
        }:
            journal = append_transition(
                output_dir=destination,
                journal=journal,
                state=RequestJournalState.RESPONSE_RECEIVED,
                stage="response_reconciliation",
                reason="complete matching retained response adopted without dispatch",
                response_hash=sha256_file(raw_response_path),
                artifact_hashes={
                    RAW_RESPONSE_FILENAME: sha256_file(raw_response_path)
                },
                resume_decision=resume_decision,
                created_at=timestamp,
            )
            state = journal.transitions[-1].state
    elif state in {
        RequestJournalState.DISPATCH_STARTED,
        RequestJournalState.RESPONSE_RECEIVED,
        RequestJournalState.NORMALIZED,
    }:
        if state is not RequestJournalState.DISPATCH_STARTED:
            reason = "journal declares a response but its artifact is missing"
        else:
            reason = (
                "dispatch_started has no complete matching response; "
                "duplicate dispatch is prohibited"
            )
        if state is not RequestJournalState.NORMALIZED:
            journal = append_transition(
                output_dir=destination,
                journal=journal,
                state=RequestJournalState.INCOMPLETE,
                stage="response_reconciliation",
                reason=reason,
                resume_decision=ResumeDecision.REFUSE_AMBIGUOUS,
                created_at=timestamp,
            )
        raise PersonalInferenceError(reason)

    dispatch_started = any(
        item.state is RequestJournalState.DISPATCH_STARTED
        for item in journal.transitions
    )
    started = time.perf_counter()
    if response is None:
        try:
            inject("inference.before_call")
        except Exception as error:
            journal = append_transition(
                output_dir=destination,
                journal=journal,
                state=RequestJournalState.FAILED,
                stage="pre_dispatch",
                reason=f"{type(error).__name__}: {error}",
                resume_decision=resume_decision,
                created_at=timestamp,
            )
            raise PersonalInferenceError(
                f"inference failed before dispatch: {error}"
            ) from error
        journal = append_transition(
            output_dir=destination,
            journal=journal,
            state=RequestJournalState.DISPATCH_STARTED,
            stage="dispatch",
            reason="durable dispatch marker published before backend invocation",
            resume_decision=resume_decision,
            created_at=timestamp,
        )
        dispatch_started = True
        try:
            inject("inference.post_dispatch_pre_call")
            response = selected_backend.invoke(request)
            inject("inference.after_response")
            if ollama_identity_provider is not None:
                observed_identity_post = ollama_identity_provider.observe_identity(
                    observed_at=identity_observed_at
                )
                verify_observed_identity(policy, observed_identity_post)
                assert observed_identity is not None
                if (
                    observed_identity.identity_hash
                    != observed_identity_post.identity_hash
                ):
                    raise InferenceRuntimeError(
                        "observed Ollama identity changed during inference"
                    )
                if response.provider != InferenceBackendId.OLLAMA.value:
                    raise InferenceRuntimeError(
                        "Ollama policy returned a non-Ollama response"
                    )
                response = response.model_copy(
                    update={
                        "model_revision": observed_identity.model_revision,
                        "observed_model_identity_hash": (
                            observed_identity.identity_hash
                        ),
                        "observed_model_digest": observed_identity.model_digest,
                    }
                )
            inject("inference.raw_persistence")
            write_json(raw_response_path, response)
            journal = append_transition(
                output_dir=destination,
                journal=journal,
                state=RequestJournalState.RESPONSE_RECEIVED,
                stage="raw_persistence",
                reason="complete matching response atomically persisted",
                response_hash=sha256_file(raw_response_path),
                artifact_hashes={
                    RAW_RESPONSE_FILENAME: sha256_file(raw_response_path)
                },
                resume_decision=resume_decision,
                created_at=timestamp,
            )
        except Exception as error:
            if (
                ollama_identity_provider is not None
                and observed_identity is not None
                and observed_identity_post is None
            ):
                try:
                    failed_post = ollama_identity_provider.observe_identity(
                        observed_at=identity_observed_at
                    )
                    verify_observed_identity(policy, failed_post)
                    if (
                        observed_identity.identity_hash
                        != failed_post.identity_hash
                    ):
                        error = InferenceRuntimeError(
                            "observed Ollama identity changed during failed inference"
                        )
                except Exception as identity_error:
                    error = identity_error
            if journal.transitions[-1].state is RequestJournalState.DISPATCH_STARTED:
                journal = append_transition(
                    output_dir=destination,
                    journal=journal,
                    state=RequestJournalState.INCOMPLETE,
                    stage="transport_or_response_persistence",
                    reason=f"{type(error).__name__}: {error}",
                    resume_decision=ResumeDecision.REFUSE_AMBIGUOUS,
                    created_at=timestamp,
                )
            raise PersonalInferenceError(
                "inference dispatch is incomplete; duplicate dispatch is refused: "
                f"{error}"
            ) from error

    assert response is not None
    if (
        ollama_identity_provider is not None
        and observed_identity_post is None
    ):
        observed_identity_post = ollama_identity_provider.observe_identity(
            observed_at=identity_observed_at
        )
        verify_observed_identity(policy, observed_identity_post)
        assert observed_identity is not None
        if (
            observed_identity.identity_hash
            != observed_identity_post.identity_hash
        ):
            raise PersonalInferenceError(
                "observed Ollama identity changed before response replay"
            )
    elapsed = max(
        time.perf_counter() - started,
        response.latency_ms / 1000.0,
    )
    if wall_time_limit_seconds is not None and elapsed > wall_time_limit_seconds:
        journal = append_transition(
            output_dir=destination,
            journal=journal,
            state=RequestJournalState.FAILED,
            stage="post_call_wall_budget",
            reason=(
                f"wall time {elapsed:.6f}s exceeded "
                f"{wall_time_limit_seconds:.6f}s after response"
            ),
            response_hash=sha256_file(raw_response_path),
            artifact_hashes={RAW_RESPONSE_FILENAME: sha256_file(raw_response_path)},
            resume_decision=resume_decision,
            created_at=timestamp,
        )
        raise PersonalInferenceError(
            "inference response exceeded the post-call wall-time budget"
        )

    if journal.transitions[-1].state is RequestJournalState.RESPONSE_RECEIVED:
        journal = append_transition(
            output_dir=destination,
            journal=journal,
            state=RequestJournalState.NORMALIZED,
            stage="normalization",
            reason="typed response and immutable model bindings validated",
            response_hash=sha256_file(raw_response_path),
            artifact_hashes={RAW_RESPONSE_FILENAME: sha256_file(raw_response_path)},
            resume_decision=resume_decision,
            created_at=timestamp,
        )

    invocation = planned.model_copy(
        update={
            "output_token_count": response.output_tokens,
            "latency_ms": response.latency_ms,
            "status": RunStatus.COMPLETED,
            "metadata": {
                **planned.metadata,
                "attempt_number": 1,
                "output_hash": response.output_hash,
                "request_identity_hash": identity.identity_hash,
                "dispatch_started": dispatch_started,
            },
            "declared_model_identity_hash": (
                declared_identity.claim_hash
                if declared_identity is not None
                else None
            ),
            "observed_model_identity_hash": (
                observed_identity.identity_hash
                if observed_identity is not None
                else None
            ),
            "observed_model_digest": (
                observed_identity.model_digest
                if observed_identity is not None
                else None
            ),
        }
    )
    execution_id = stable_id(
        "execution",
        {
            "profile_version": profile.profile_version,
            "policy_id": policy.policy_id,
            "request_id": request.request_id,
        },
    )
    manifest = build_execution_manifest(
        profile,
        policy,
        execution_id=execution_id,
        declared_identity=declared_identity,
        observed_identity=observed_identity,
        observed_identity_post=observed_identity_post,
    )
    try:
        inject("inference.before_publication")
        write_json(destination / "execution_manifest.json", manifest)
        write_json(destination / "working_set_admission.json", working_set)
        write_json(destination / "egress_decision.json", egress)
        write_json(destination / "inference_response.json", response)
        if declared_identity is not None:
            write_json(destination / "declared_model_identity.json", declared_identity)
        if observed_identity is not None:
            write_json(destination / "observed_model_identity.json", observed_identity)
        if observed_identity_post is not None:
            write_json(
                destination / "observed_model_identity_post.json",
                observed_identity_post,
            )
        write_jsonl(destination / "model_invocations.jsonl", [invocation])
        write_jsonl(destination / "budget_decisions.jsonl", budget_decisions)
        write_jsonl(
            destination / "policy_decisions.jsonl",
            [
                PolicyDecision(
                    policy_decision_id=stable_id(
                        "policy_decision",
                        {
                            "request_id": request.request_id,
                            "policy_id": policy.policy_id,
                            "backend": policy.backend.value,
                            "classification": request.data_classification.value,
                        },
                    ),
                    session_id=invocation.session_id,
                    actor="personal_hybrid_egress_gate",
                    action="invoke_inference",
                    resource=policy.backend.value,
                    decision=PolicyDecisionType.ALLOW,
                    reason=egress.reason,
                    created_at=timestamp,
                    metadata={
                        "data_classification": request.data_classification.value,
                        "model_policy_id": policy.policy_id,
                        "declared_model_identity_hash": (
                            declared_identity.claim_hash
                            if declared_identity is not None
                            else None
                        ),
                        "observed_model_identity_hash": (
                            observed_identity.identity_hash
                            if observed_identity is not None
                            else None
                        ),
                    },
                )
            ],
        )
        published = {
            name: sha256_file(destination / name)
            for name in (
                "budget_decisions.jsonl",
                "egress_decision.json",
                "execution_manifest.json",
                "inference_response.json",
                "model_invocations.jsonl",
                "policy_decisions.jsonl",
                RAW_RESPONSE_FILENAME,
                REQUEST_ARTIFACT_FILENAME,
                "working_set_admission.json",
            )
        }
        journal = append_transition(
            output_dir=destination,
            journal=journal,
            state=RequestJournalState.COMPLETED,
            stage="publication",
            reason="all normalized per-call artifacts atomically published",
            response_hash=sha256_file(raw_response_path),
            artifact_hashes=published,
            resume_decision=resume_decision,
            created_at=timestamp,
        )
    except Exception as error:
        if journal.transitions[-1].state is RequestJournalState.NORMALIZED:
            journal = append_transition(
                output_dir=destination,
                journal=journal,
                state=RequestJournalState.FAILED,
                stage="publication",
                reason=f"{type(error).__name__}: {error}",
                response_hash=sha256_file(raw_response_path),
                resume_decision=resume_decision,
                created_at=timestamp,
            )
        raise PersonalInferenceError(
            f"inference artifact publication failed: {error}"
        ) from error
    return _load_personal_inference_result(
        destination,
        resume_decision=resume_decision,
    )


def _load_personal_inference_result(
    destination: Path,
    *,
    resume_decision: ResumeDecision,
) -> PersonalInferenceResult:
    """Reconstruct a completed result from its journal-bound artifacts."""

    journal = read_json(
        destination / "execution_journal.json",
        RequestExecutionJournal,
    )
    if journal.transitions[-1].state is not RequestJournalState.COMPLETED:
        raise PersonalInferenceError("execution journal is not completed")
    for name, expected in journal.transitions[-1].artifact_hashes.items():
        path = destination / name
        if not path.is_file() or sha256_file(path) != expected:
            raise PersonalInferenceError(
                f"completed inference artifact changed or is missing: {name}"
            )
    invocation = read_jsonl(
        destination / "model_invocations.jsonl",
        ModelInvocation,
    )[0]
    declared_path = destination / "declared_model_identity.json"
    observed_path = destination / "observed_model_identity.json"
    observed_post_path = destination / "observed_model_identity_post.json"
    return PersonalInferenceResult(
        response=read_json(
            destination / "inference_response.json",
            InferenceResponse,
        ),
        execution_manifest=read_json(
            destination / "execution_manifest.json",
            ExecutionManifest,
        ),
        working_set_admission=read_json(
            destination / "working_set_admission.json",
            WorkingSetAdmission,
        ),
        egress_decision=read_json(
            destination / "egress_decision.json",
            EgressDecision,
        ),
        model_invocation=invocation,
        declared_model_identity=(
            read_json(declared_path, DeclaredModelIdentity)
            if declared_path.is_file()
            else None
        ),
        observed_model_identity=(
            read_json(observed_path, ObservedModelIdentity)
            if observed_path.is_file()
            else None
        ),
        observed_model_identity_post=(
            read_json(observed_post_path, ObservedModelIdentity)
            if observed_post_path.is_file()
            else None
        ),
        request_journal=journal,
        resume_decision=resume_decision,
        attempts=int(invocation.metadata.get("attempt_number", 1)),
        output_dir=destination,
    )
