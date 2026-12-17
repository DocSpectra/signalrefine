"""Atomic at-most-once reservation and execution-journal helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from docspectra_capstone.artifacts import (
    read_json,
    sha256_file,
    sha256_json,
    stable_id,
    write_json,
)
from docspectra_capstone.contracts.execution import (
    InferenceRequest,
    InferenceRequestArtifact,
    ModelPolicyConfig,
    ObservedModelIdentity,
    PersonalHybridProfileConfig,
    RequestExecutionJournal,
    RequestJournalState,
    RequestJournalTransition,
    ResumeDecision,
    ScientificRequestIdentity,
)

JOURNAL_FILENAME = "execution_journal.json"
RAW_RESPONSE_FILENAME = "response_received.json"
REQUEST_ARTIFACT_FILENAME = "inference_request.json"


class ExecutionJournalError(RuntimeError):
    """Raised when an at-most-once journal cannot be reconciled safely."""


def build_request_artifact(request: InferenceRequest) -> InferenceRequestArtifact:
    payload = {
        "schema_version": "docspectra.inference_request_artifact.v1",
        "request": request.model_dump(mode="json"),
    }
    return InferenceRequestArtifact(
        request=request,
        artifact_hash=sha256_json(payload),
    )


def build_request_identity(
    *,
    profile: PersonalHybridProfileConfig,
    policy: ModelPolicyConfig,
    budget_policy_path: str | Path,
    request: InferenceRequest,
    request_artifact: InferenceRequestArtifact,
    declared_model_claim_hash: str | None,
    observed_identity: ObservedModelIdentity | None,
    context: dict[str, Any] | None = None,
) -> ScientificRequestIdentity:
    """Bind every declared request input before dispatch."""

    supplied = dict(context or {})
    required_context = {
        name: str(supplied.pop(name, "not_applicable"))
        for name in (
            "source_identity_id",
            "corpus_id",
            "condition_id",
            "candidate_id",
            "role",
        )
    }
    execution_context = {
        "experiment_id": str(supplied.pop("experiment_id", "not_applicable")),
        "block_id": str(supplied.pop("block_id", "not_applicable")),
        "seed": int(supplied.pop("seed", 0)),
        "condition_execution_id": str(
            supplied.pop("condition_execution_id", "not_applicable")
        ),
    }
    profile_hash = sha256_json(profile)
    policy_hash = sha256_json(policy)
    budget_hash = sha256_file(budget_policy_path)
    request_hash = sha256_json(request)
    prompt_hash = sha256_json({"prompt": request.prompt})
    attempt_policy_hash = sha256_json(
        {
            "declared_max_attempts": policy.max_attempts,
            "timeout_seconds": policy.timeout_seconds,
            "backend_retry": "prohibited_for_request_identity",
        }
    )
    input_hashes = {
        "budget_policy": budget_hash,
        "context": sha256_json(supplied),
        "model_policy": policy_hash,
        "profile": profile_hash,
        "request": request_hash,
        "inference_request_artifact": request_artifact.artifact_hash,
    }
    payload = {
        "schema_version": "docspectra.scientific_request_identity.v1",
        "request_identity_id": stable_id(
            "scientific_request",
            {
                "request_id": request.request_id,
                "request_hash": request_hash,
                "profile_hash": profile_hash,
                "model_policy_hash": policy_hash,
                "budget_policy_hash": budget_hash,
                "observed_model_identity_hash": (
                    observed_identity.identity_hash
                    if observed_identity is not None
                    else "not_applicable"
                ),
                **required_context,
                **execution_context,
                "input_hashes": input_hashes,
                "attempt_policy_hash": attempt_policy_hash,
            },
        ),
        "request_id": request.request_id,
        **execution_context,
        **required_context,
        "prompt_hash": prompt_hash,
        "request_hash": request_hash,
        "request_artifact_hash": request_artifact.artifact_hash,
        "profile_hash": profile_hash,
        "model_policy_hash": policy_hash,
        "budget_policy_hash": budget_hash,
        "declared_model_claim_hash": (
            declared_model_claim_hash or "not_applicable"
        ),
        "observed_model_identity_hash": (
            observed_identity.identity_hash
            if observed_identity is not None
            else "not_applicable"
        ),
        "observed_model_record_hash": (
            observed_identity.record_hash
            if observed_identity is not None
            else "not_applicable"
        ),
        "attempt_policy_hash": attempt_policy_hash,
        "input_hashes": dict(sorted(input_hashes.items())),
    }
    payload["identity_hash"] = sha256_json(payload)
    return ScientificRequestIdentity.model_validate(payload)


def _transition(
    *,
    sequence: int,
    state: RequestJournalState,
    stage: str,
    reason: str,
    response_hash: str | None,
    artifact_hashes: dict[str, str],
    resume_decision: ResumeDecision,
    previous_transition_hash: str | None,
    created_at: datetime,
) -> RequestJournalTransition:
    values = {
        "sequence": sequence,
        "state": state,
        "stage": stage,
        "reason": reason,
        "response_hash": response_hash,
        "artifact_hashes": dict(sorted(artifact_hashes.items())),
        "resume_decision": resume_decision,
        "previous_transition_hash": previous_transition_hash,
        "created_at": created_at,
    }
    provisional = RequestJournalTransition.model_construct(
        **values,
        transition_hash="0" * 64,
        metadata={},
    )
    transition_hash = sha256_json(
        provisional.model_dump(
            mode="json",
            exclude={"transition_hash", "metadata"},
        )
    )
    return RequestJournalTransition(
        **values,
        transition_hash=transition_hash,
    )


def _journal(
    identity: ScientificRequestIdentity,
    transitions: list[RequestJournalTransition],
) -> RequestExecutionJournal:
    payload = {
        "schema_version": "docspectra.request_execution_journal.v1",
        "journal_id": stable_id(
            "execution_journal",
            {"request_identity_hash": identity.identity_hash},
        ),
        "request_identity": identity.model_dump(mode="json"),
        "transitions": [
            transition.model_dump(mode="json") for transition in transitions
        ],
    }
    payload["manifest_hash"] = sha256_json(payload)
    return RequestExecutionJournal(
        journal_id=payload["journal_id"],
        request_identity=identity,
        transitions=transitions,
        manifest_hash=payload["manifest_hash"],
    )


def create_or_load_journal(
    *,
    output_dir: str | Path,
    identity: ScientificRequestIdentity,
    request_artifact: InferenceRequestArtifact,
    created_at: datetime,
) -> tuple[RequestExecutionJournal, bool]:
    """Atomically establish a reservation directory or load its exact journal."""

    output = Path(output_dir)
    journal_path = output / JOURNAL_FILENAME
    if output.exists():
        if not output.is_dir():
            raise ExecutionJournalError("inference output path is not a directory")
        if not journal_path.is_file():
            if any(output.iterdir()):
                raise ExecutionJournalError(
                    "non-empty inference output has no execution journal"
                )
        else:
            journal = read_json(journal_path, RequestExecutionJournal)
            if journal.request_identity.identity_hash != identity.identity_hash:
                raise ExecutionJournalError(
                    "existing execution journal has a mismatched request identity"
                )
            request_path = output / REQUEST_ARTIFACT_FILENAME
            if not request_path.is_file():
                raise ExecutionJournalError(
                    "existing execution journal is missing its inference request artifact"
                )
            retained_request = read_json(request_path, InferenceRequestArtifact)
            if retained_request.artifact_hash != request_artifact.artifact_hash:
                raise ExecutionJournalError(
                    "existing inference request artifact has a mismatched identity"
                )
            return journal, False
    else:
        output.mkdir(parents=True, exist_ok=False)

    planned = _transition(
        sequence=1,
        state=RequestJournalState.PLANNED,
        stage="reservation",
        reason="deterministic request identity planned",
        response_hash=None,
        artifact_hashes={},
        resume_decision=ResumeDecision.NEW_RESERVATION,
        previous_transition_hash=None,
        created_at=created_at,
    )
    journal = _journal(identity, [planned])
    write_json(journal_path, journal)
    request_path = output / REQUEST_ARTIFACT_FILENAME
    write_json(request_path, request_artifact)
    reserved = _transition(
        sequence=2,
        state=RequestJournalState.RESERVED,
        stage="reservation",
        reason="at-most-once request identity durably reserved",
        response_hash=None,
        artifact_hashes={
            JOURNAL_FILENAME: sha256_file(journal_path),
            REQUEST_ARTIFACT_FILENAME: sha256_file(request_path),
        },
        resume_decision=ResumeDecision.NEW_RESERVATION,
        previous_transition_hash=planned.transition_hash,
        created_at=created_at,
    )
    journal = _journal(identity, [planned, reserved])
    write_json(journal_path, journal)
    return journal, True


def append_transition(
    *,
    output_dir: str | Path,
    journal: RequestExecutionJournal,
    state: RequestJournalState,
    stage: str,
    reason: str,
    created_at: datetime,
    response_hash: str | None = None,
    artifact_hashes: dict[str, str] | None = None,
    resume_decision: ResumeDecision = ResumeDecision.NEW_RESERVATION,
) -> RequestExecutionJournal:
    """Atomically append one self-hashed journal transition."""

    prior = journal.transitions[-1]
    if prior.state in {
        RequestJournalState.COMPLETED,
        RequestJournalState.FAILED,
        RequestJournalState.INCOMPLETE,
    }:
        raise ExecutionJournalError("cannot transition a terminal execution journal")
    transition = _transition(
        sequence=len(journal.transitions) + 1,
        state=state,
        stage=stage,
        reason=reason,
        response_hash=response_hash,
        artifact_hashes=artifact_hashes or {},
        resume_decision=resume_decision,
        previous_transition_hash=prior.transition_hash,
        created_at=created_at,
    )
    updated = _journal(
        journal.request_identity,
        [*journal.transitions, transition],
    )
    write_json(Path(output_dir) / JOURNAL_FILENAME, updated)
    return updated


def load_journal(output_dir: str | Path) -> RequestExecutionJournal:
    return read_json(
        Path(output_dir) / JOURNAL_FILENAME,
        RequestExecutionJournal,
    )
