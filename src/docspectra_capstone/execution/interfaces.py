"""Provider-neutral execution interfaces.

Scientific modules depend on these protocols and normalized records, never on
platform SDKs.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from docspectra_capstone.contracts.execution import (
    CapabilityReport,
    InferenceRequest,
    InferenceResponse,
    ObservedModelIdentity,
    ScheduledTask,
    TaskResult,
    TelemetryRecord,
)


@runtime_checkable
class InferenceBackend(Protocol):
    def invoke(self, request: InferenceRequest) -> InferenceResponse: ...


@runtime_checkable
class ModelIdentityProvider(Protocol):
    def observe_identity(
        self,
        *,
        observed_at: datetime | None = None,
    ) -> ObservedModelIdentity: ...


@runtime_checkable
class SchedulerBackend(Protocol):
    def run(self, tasks: Sequence[ScheduledTask]) -> list[TaskResult]: ...


@runtime_checkable
class ArtifactStore(Protocol):
    def put(self, artifact_id: str, content: bytes) -> str: ...

    def get(self, artifact_id: str) -> bytes: ...


@runtime_checkable
class CapabilityProvider(Protocol):
    def discover(self) -> CapabilityReport: ...


@runtime_checkable
class TelemetryProvider(Protocol):
    def snapshot(self) -> list[TelemetryRecord]: ...
