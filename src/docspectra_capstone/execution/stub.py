"""Deterministic execution stubs for cross-profile contract conformance."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

from pydantic import JsonValue

from docspectra_capstone.artifacts import canonical_json_bytes, stable_id
from docspectra_capstone.contracts.execution import (
    CapabilityReport,
    CapabilityStatus,
    ExecutionManifest,
    ExecutionProfile,
    ExecutionProfileId,
    InferenceRequest,
    InferenceResponse,
    ScheduledTask,
    StubExperimentFixture,
    StubReplayResult,
    TaskResult,
    TaskStatus,
    TelemetryRecord,
)


class CapabilityAdmissionError(RuntimeError):
    """Raised when a fail-closed profile lacks a required capability."""


class ProfileNotRunnableError(RuntimeError):
    """Raised for a valid reservation profile without a site overlay."""


class DeterministicStubInferenceBackend:
    """A local backend whose response is solely a function of its request."""

    def invoke(self, request: InferenceRequest) -> InferenceResponse:
        deterministic_result_hash = hashlib.sha256(
            canonical_json_bytes(
                {
                    "model_policy_id": request.model_policy_id,
                    "parameters": request.parameters,
                    "prompt": request.prompt,
                    "structured_output_schema": (
                        request.structured_output_schema.model_dump(mode="json")
                        if request.structured_output_schema is not None
                        else None
                    ),
                }
            )
        ).hexdigest()
        return InferenceResponse(
            request_id=request.request_id,
            output_text=json.dumps(
                {"result": f"stub:{deterministic_result_hash}"},
                sort_keys=True,
                separators=(",", ":"),
            ),
            provider="deterministic_stub",
            model_revision="stub-v1",
            output_hash=hashlib.sha256(
                canonical_json_bytes(
                    {
                        "output_text": json.dumps(
                            {"result": f"stub:{deterministic_result_hash}"},
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    }
                )
            ).hexdigest(),
            input_tokens=request.estimated_input_tokens,
            output_tokens=0,
            latency_ms=0.0,
        )


class InlineDeterministicScheduler:
    """Executes normalized tasks in a deterministic task-key order."""

    def run(self, tasks: Sequence[ScheduledTask]) -> list[TaskResult]:
        return [
            TaskResult(
                task_key=task.task_key,
                output_hash=hashlib.sha256(
                    canonical_json_bytes(task.payload)
                ).hexdigest(),
                status=TaskStatus.COMPLETED,
                payload=task.payload,
            )
            for task in sorted(tasks, key=lambda item: item.task_key)
        ]


class InMemoryArtifactStore:
    def __init__(self) -> None:
        self._artifacts: dict[str, bytes] = {}

    def put(self, artifact_id: str, content: bytes) -> str:
        self._artifacts[artifact_id] = bytes(content)
        return hashlib.sha256(content).hexdigest()

    def get(self, artifact_id: str) -> bytes:
        return self._artifacts[artifact_id]


class StaticCapabilityProvider:
    def __init__(self, capabilities: Mapping[str, CapabilityStatus]) -> None:
        self._capabilities = dict(capabilities)

    def discover(self) -> CapabilityReport:
        return CapabilityReport(capabilities=self._capabilities)


class NullTelemetryProvider:
    def snapshot(self) -> list[TelemetryRecord]:
        return []


def admit_profile(
    profile: ExecutionProfile,
    capability_report: CapabilityReport,
) -> None:
    missing = [
        capability
        for capability in profile.required_capabilities
        if capability_report.capabilities.get(capability)
        is not CapabilityStatus.AVAILABLE
    ]
    if missing:
        raise CapabilityAdmissionError(
            f"profile {profile.profile_id.value} is missing required "
            f"capabilities: {', '.join(sorted(missing))}"
        )


def _stub_capabilities(profile: ExecutionProfile) -> CapabilityReport:
    capabilities = {
        capability: CapabilityStatus.AVAILABLE
        for capability in profile.required_capabilities
    }
    capabilities.update(
        {
            capability: CapabilityStatus.AVAILABLE
            for capability in profile.optional_capabilities
        }
    )
    return CapabilityReport(capabilities=capabilities)


def _execution_manifest(
    profile: ExecutionProfile,
    fixture: StubExperimentFixture,
    capabilities: CapabilityReport,
) -> ExecutionManifest:
    is_spark = profile.profile_id is ExecutionProfileId.DGX_SPARK
    return ExecutionManifest(
        execution_id=stable_id(
            "execution",
            {"fixture_id": fixture.fixture_id, "profile_id": profile.profile_id},
        ),
        execution_profile=profile.profile_id,
        host_architecture="aarch64-simulated" if is_spark else "local-simulated",
        operating_system="provider-neutral-stub",
        environment_digest="sha256:stub-v1",
        runtime_versions={"docspectra_stub": "1"},
        resolved_capabilities=capabilities.capabilities,
        scheduler_backend="inline",
        inference_policy_id="deterministic-stub-v1",
        model_revision="stub-v1",
        quantization_and_precision="not_applicable",
        inference_parameters={"temperature": 0.0},
        numerical_backend="python-reference",
        worker_topology={"workers": 1},
        retry_policy={"max_attempts": 1},
        artifact_store="memory",
        telemetry_exporters=[],
    )


def run_stub_fixture(
    profile: ExecutionProfile,
    fixture: StubExperimentFixture,
) -> StubReplayResult:
    """Replay a frozen fixture without allowing profile-dependent science."""

    if profile.profile_id is ExecutionProfileId.HPC_RESERVED:
        raise ProfileNotRunnableError(
            "hpc_reserved requires a site overlay and is not runnable"
        )

    capabilities = _stub_capabilities(profile)
    admit_profile(profile, capabilities)

    tasks = [
        ScheduledTask(
            task_key=stable_id(
                "task",
                {
                    "fixture_id": fixture.fixture_id,
                    "record_index": index,
                    "record": record,
                },
            ),
            canonical_input_hash=hashlib.sha256(
                canonical_json_bytes(record)
            ).hexdigest(),
            payload=record,
            idempotency_key=stable_id(
                "attempt",
                {
                    "fixture_id": fixture.fixture_id,
                    "record_index": index,
                    "record": record,
                },
            ),
        )
        for index, record in enumerate(fixture.records)
    ]
    task_results = InlineDeterministicScheduler().run(tasks)
    results_by_task_key = {result.task_key: result for result in task_results}
    scientific_records: list[dict[str, JsonValue]] = [
        {
            "input_hash": task.canonical_input_hash,
            "output_hash": result.output_hash,
            "record": result.payload,
            "task_key": result.task_key,
        }
        for task in sorted(tasks, key=lambda item: item.task_key)
        for result in [results_by_task_key[task.task_key]]
    ]
    scientific_artifact_hash = hashlib.sha256(
        canonical_json_bytes(scientific_records)
    ).hexdigest()
    return StubReplayResult(
        fixture_id=fixture.fixture_id,
        scientific_artifact_hash=scientific_artifact_hash,
        scientific_records=scientific_records,
        execution_manifest=_execution_manifest(profile, fixture, capabilities),
    )
