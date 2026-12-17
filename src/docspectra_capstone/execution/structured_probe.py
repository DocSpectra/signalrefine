"""Development-only Ollama structured-output probe with raw response retention."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

from docspectra_capstone.artifacts import read_json, sha256_file, write_json
from docspectra_capstone.contracts.execution import (
    InferenceRequest,
    InferenceRequestArtifact,
    ModelPolicyConfig,
    StructuredOutputObjectSchema,
    StructuredOutputStringProperty,
)
from docspectra_capstone.contracts.frontier_direct import (
    frontier_direct_output_schema,
)

from .ollama import (
    InferenceRuntimeError,
    OllamaInferenceBackend,
    _DuplicateJsonField,
    _json_object_pairs,
    _validate_structured_value,
    verify_observed_identity,
)


STATUS_SCHEMA = StructuredOutputObjectSchema(
    properties={
        "status": StructuredOutputStringProperty(enum=["ok"]),
    },
    required=["status"],
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _strict_json(value: str | bytes) -> Any:
    return json.loads(value, object_pairs_hook=_json_object_pairs)


def classify_ollama_structured_response(
    response_body: bytes,
    *,
    require_status_schema: bool,
    requested_schema: StructuredOutputObjectSchema | None = None,
) -> dict[str, Any]:
    """Classify outer Ollama JSON and its exact message content independently."""

    result: dict[str, Any] = {
        "classification": "outer_json_invalid",
        "outer_json_valid": False,
        "message_content_present": False,
        "structured_json_valid": False,
        "structured_object_valid": False,
        "status_schema_valid": False,
        "requested_schema_valid": False,
    }
    try:
        outer = _strict_json(response_body)
    except (UnicodeDecodeError, json.JSONDecodeError, _DuplicateJsonField) as error:
        result["detail"] = f"{type(error).__name__}:{error}"
        return result
    if not isinstance(outer, dict):
        result["detail"] = "outer response is not an object"
        return result
    result["outer_json_valid"] = True
    result["done"] = outer.get("done")
    result["done_reason"] = outer.get("done_reason")
    result["prompt_eval_count"] = outer.get("prompt_eval_count")
    result["eval_count"] = outer.get("eval_count")
    message = outer.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        result["classification"] = "message_content_missing"
        result["detail"] = "message.content is not a string"
        return result
    content_bytes = content.encode("utf-8")
    result["message_content_present"] = True
    result["content_bytes"] = len(content_bytes)
    result["content_sha256"] = _sha256_bytes(content_bytes)
    try:
        structured = _strict_json(content)
    except (json.JSONDecodeError, _DuplicateJsonField) as error:
        result["classification"] = "structured_json_invalid"
        result["detail"] = f"{type(error).__name__}:{error}"
        return result
    result["structured_json_valid"] = True
    if not isinstance(structured, dict):
        result["classification"] = "structured_json_non_object"
        result["detail"] = type(structured).__name__
        return result
    result["structured_object_valid"] = True
    result["structured_keys"] = sorted(structured)
    status_valid = structured == {"status": "ok"}
    result["status_schema_valid"] = status_valid
    if require_status_schema and not status_valid:
        result["classification"] = "status_schema_invalid"
        result["detail"] = "expected exactly {status: ok}"
        return result
    if requested_schema is not None:
        try:
            _validate_structured_value(structured, requested_schema, path="")
        except InferenceRuntimeError as error:
            result["classification"] = "requested_schema_invalid"
            result["detail"] = str(error)
            return result
        result["requested_schema_valid"] = True
    result["classification"] = "valid_object"
    return result


def _probe_request(request: InferenceRequest, mode: str) -> InferenceRequest:
    if mode == "exact-json":
        return request
    schema = (
        frontier_direct_output_schema()
        if mode == "frontier-schema"
        else STATUS_SCHEMA
    )
    updates: dict[str, Any] = {"structured_output_schema": schema}
    if mode == "status-schema-instructed":
        updates["prompt"] = (
            request.prompt
            + '\nReturn exactly one JSON object: {"status":"ok"}'
        )
    return request.model_copy(update=updates)


def run_ollama_structured_output_probe(
    *,
    policy: ModelPolicyConfig,
    request_paths: Sequence[str | Path],
    output_dir: str | Path,
    mode: str = "exact-json",
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    """Send each retained request once and retain bytes even when parsing fails."""

    if mode not in {
        "exact-json",
        "frontier-schema",
        "status-schema",
        "status-schema-instructed",
    }:
        raise ValueError(f"unsupported structured probe mode: {mode}")
    if not request_paths:
        raise ValueError("structured probe requires at least one request artifact")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    artifacts = [read_json(path, InferenceRequestArtifact) for path in request_paths]
    timestamp = observed_at or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("observed_at must be timezone-aware")

    identity_backend = OllamaInferenceBackend(policy)
    observed = identity_backend.observe_identity(observed_at=timestamp)
    declared = verify_observed_identity(policy, observed)
    write_json(destination / "declared_model_identity.json", declared)
    write_json(destination / "observed_model_identity.json", observed)

    status_schema_required = mode in {"status-schema", "status-schema-instructed"}
    requested_schema = (
        frontier_direct_output_schema() if mode == "frontier-schema" else None
    )
    cases: list[dict[str, Any]] = []
    for ordinal, (source_path, artifact) in enumerate(
        zip(request_paths, artifacts, strict=True), start=1
    ):
        case_dir = destination / f"{ordinal:02d}"
        case_dir.mkdir()
        request_path = Path(source_path)
        retained_bytes = request_path.read_bytes()
        (case_dir / "inference_request.json").write_bytes(retained_bytes)
        outbound_path = case_dir / "ollama_request.json"
        response_path = case_dir / "ollama_response.raw.json"

        backend = OllamaInferenceBackend(
            policy,
            request_body_observer=outbound_path.write_bytes,
            response_body_observer=response_path.write_bytes,
        )
        backend.admit_identity(observed)
        backend_status = "completed"
        backend_error: str | None = None
        try:
            response = backend.invoke(_probe_request(artifact.request, mode))
            write_json(case_dir / "normalized_response.json", response)
        except InferenceRuntimeError as error:
            backend_status = "rejected"
            backend_error = str(error)

        if response_path.is_file():
            classification = classify_ollama_structured_response(
                response_path.read_bytes(),
                require_status_schema=status_schema_required,
                requested_schema=requested_schema,
            )
        else:
            classification = {
                "classification": "response_not_captured",
                "outer_json_valid": False,
                "message_content_present": False,
                "structured_json_valid": False,
                "structured_object_valid": False,
                "status_schema_valid": False,
                "requested_schema_valid": False,
            }
        case = {
            "ordinal": ordinal,
            "source_path": str(request_path),
            "source_file_sha256": _sha256_bytes(retained_bytes),
            "request_artifact_hash": artifact.artifact_hash,
            "request_id": artifact.request.request_id,
            "mode": mode,
            "backend_status": backend_status,
            "backend_error": backend_error,
            "outbound_request_sha256": (
                sha256_file(outbound_path) if outbound_path.is_file() else None
            ),
            "raw_response_sha256": (
                sha256_file(response_path) if response_path.is_file() else None
            ),
            **classification,
        }
        write_json(case_dir / "result.json", case)
        cases.append(case)

    closeout_backend = OllamaInferenceBackend(policy)
    closeout = closeout_backend.observe_identity(observed_at=timestamp)
    verify_observed_identity(policy, closeout)
    identity_stable = closeout.identity_hash == observed.identity_hash
    write_json(destination / "closeout_model_identity.json", closeout)
    result = {
        "schema_version": "docspectra.ollama_structured_output_probe.v1",
        "mode": mode,
        "request_count": len(artifacts),
        "unique_request_artifact_hashes": sorted(
            {artifact.artifact_hash for artifact in artifacts}
        ),
        "dispatch_count": sum(
            1 for case in cases if case["outbound_request_sha256"] is not None
        ),
        "raw_response_count": sum(
            1 for case in cases if case["raw_response_sha256"] is not None
        ),
        "valid_object_count": sum(
            1 for case in cases if case["classification"] == "valid_object"
        ),
        "identity_stable": identity_stable,
        "cases": cases,
        "passed": (
            len(cases) == len(artifacts)
            and identity_stable
            and (
                mode == "exact-json"
                or all(case["classification"] == "valid_object" for case in cases)
            )
        ),
    }
    write_json(destination / "result.json", result)
    return result
