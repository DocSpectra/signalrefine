"""Fail-closed loopback Ollama identity and inference boundary."""

from __future__ import annotations

import http.client
import ipaddress
import json
import socket
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import SplitResult, urlsplit

from docspectra_capstone.artifacts import sha256_json, write_json
from docspectra_capstone.contracts.execution import (
    DeclaredModelIdentity,
    InferenceRequest,
    InferenceResponse,
    ModelIdentityVerification,
    ModelPolicyConfig,
    ObservedModelIdentity,
    StructuredOutputArrayProperty,
    StructuredOutputObjectSchema,
    StructuredOutputStringProperty,
)


class InferenceRuntimeError(RuntimeError):
    """Raised when a configured inference runtime cannot return a valid result."""


class _DuplicateJsonField(ValueError):
    """Raised before duplicate JSON keys can overwrite identity evidence."""


@dataclass(frozen=True)
class _Endpoint:
    normalized: str
    host: str
    port: int
    host_header: str
    resolved_addresses: tuple[str, ...]


@dataclass(frozen=True)
class _HttpResult:
    payload: dict[str, Any]
    peer_address: str


def _split_model_reference(reference: str) -> tuple[str, str]:
    final_segment = reference.rsplit("/", maxsplit=1)[-1]
    if ":" not in final_segment:
        raise InferenceRuntimeError("Ollama model reference requires an explicit tag")
    name, tag = reference.rsplit(":", maxsplit=1)
    if not name or not tag:
        raise InferenceRuntimeError("Ollama model name and tag must not be empty")
    return name, tag


def _normalize_digest(value: Any) -> str:
    if not isinstance(value, str):
        raise InferenceRuntimeError("Ollama model digest is missing or malformed")
    digest = value.strip().lower()
    if digest.startswith("sha256:"):
        digest = digest[7:]
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise InferenceRuntimeError(
            "Ollama model digest must be a complete lowercase SHA-256"
        )
    return f"sha256:{digest}"


def _json_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonField(f"duplicate JSON identity field: {key}")
        result[key] = value
    return result


def _parse_json_object(body: bytes, *, source: str) -> dict[str, Any]:
    try:
        value = json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_json_object_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, _DuplicateJsonField) as error:
        raise InferenceRuntimeError(f"{source} returned invalid JSON: {error}") from error
    if not isinstance(value, dict):
        raise InferenceRuntimeError(f"{source} response must be a JSON object")
    return value


def _native_structured_schema(
    schema: StructuredOutputStringProperty
    | StructuredOutputArrayProperty
    | StructuredOutputObjectSchema,
) -> dict[str, Any]:
    if isinstance(schema, StructuredOutputStringProperty):
        return {
            "type": schema.type,
            **({"enum": list(schema.enum)} if schema.enum is not None else {}),
        }
    if isinstance(schema, StructuredOutputArrayProperty):
        return {
            "type": schema.type,
            "items": _native_structured_schema(schema.items),
        }
    return {
        "type": schema.type,
        "properties": {
            name: _native_structured_schema(property_schema)
            for name, property_schema in sorted(schema.properties.items())
        },
        "required": list(schema.required),
        "additionalProperties": schema.additional_properties,
    }


def _validate_structured_value(
    value: Any,
    schema: StructuredOutputStringProperty
    | StructuredOutputArrayProperty
    | StructuredOutputObjectSchema,
    *,
    path: str,
) -> None:
    if isinstance(schema, StructuredOutputStringProperty):
        if not isinstance(value, str):
            raise InferenceRuntimeError(
                "Ollama structured output field must be a string: " + path
            )
        if schema.enum is not None and value not in schema.enum:
            raise InferenceRuntimeError(
                "Ollama structured output field is outside enum: " + path
            )
        return
    if isinstance(schema, StructuredOutputArrayProperty):
        if not isinstance(value, list):
            raise InferenceRuntimeError(
                "Ollama structured output field must be an array: " + path
            )
        for index, item in enumerate(value):
            _validate_structured_value(
                item,
                schema.items,
                path=f"{path}[{index}]",
            )
        return
    if not isinstance(value, dict):
        raise InferenceRuntimeError(
            "Ollama structured output field must be an object: " + path
        )
    if set(value) != set(schema.required):
        raise InferenceRuntimeError(
            "Ollama structured output fields do not match request schema: " + path
        )
    for name, property_schema in schema.properties.items():
        child_path = f"{path}.{name}" if path else name
        _validate_structured_value(
            value[name],
            property_schema,
            path=child_path,
        )


def _loopback_address(value: str, *, source: str) -> str:
    try:
        address = ipaddress.ip_address(value.split("%", maxsplit=1)[0])
    except ValueError as error:
        raise InferenceRuntimeError(f"{source} is not an IP address: {value}") from error
    if address.is_unspecified:
        raise InferenceRuntimeError(f"{source} must not be a wildcard address")
    if not address.is_loopback:
        raise InferenceRuntimeError(f"{source} must be loopback: {address.compressed}")
    return address.compressed


def validate_loopback_peer(value: str) -> str:
    """Validate and canonicalize the address of an actually connected peer."""

    return _loopback_address(value, source="connected Ollama peer")


def _validate_endpoint(endpoint: str) -> _Endpoint:
    try:
        parsed: SplitResult = urlsplit(endpoint)
        port = parsed.port
    except ValueError as error:
        raise InferenceRuntimeError(f"invalid Ollama endpoint: {error}") from error
    if parsed.scheme.lower() != "http":
        raise InferenceRuntimeError("Ollama endpoint must use loopback HTTP")
    if not parsed.hostname or port is None:
        raise InferenceRuntimeError("Ollama endpoint requires an explicit host and port")
    if parsed.username is not None or parsed.password is not None:
        raise InferenceRuntimeError("Ollama endpoint userinfo is prohibited")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise InferenceRuntimeError(
            "Ollama endpoint must not contain a path, query, or fragment"
        )
    host = parsed.hostname.lower()
    if host == "localhost":
        try:
            infos = socket.getaddrinfo(
                host,
                port,
                type=socket.SOCK_STREAM,
                proto=socket.IPPROTO_TCP,
            )
        except OSError as error:
            raise InferenceRuntimeError(
                f"localhost resolution failed: {error}"
            ) from error
        addresses = sorted(
            {
                _loopback_address(info[4][0], source="localhost resolution")
                for info in infos
            }
        )
        if not addresses:
            raise InferenceRuntimeError("localhost resolution returned no addresses")
    else:
        try:
            addresses = [_loopback_address(host, source="Ollama endpoint")]
        except InferenceRuntimeError:
            raise InferenceRuntimeError(
                "Ollama endpoint host must be a loopback IP literal or localhost"
            ) from None
    host_header = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    normalized_host = f"[{host}]" if ":" in host else host
    return _Endpoint(
        normalized=f"http://{normalized_host}:{port}",
        host=host,
        port=port,
        host_header=host_header,
        resolved_addresses=tuple(addresses),
    )


class _LoopbackHttpClient:
    """Direct HTTP client that ignores proxy environment variables."""

    def __init__(self, endpoint: str, timeout: float) -> None:
        self.endpoint = _validate_endpoint(endpoint)
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        response_body_observer: Callable[[bytes], None] | None = None,
    ) -> _HttpResult:
        last_error: Exception | None = None
        for address in self.endpoint.resolved_addresses:
            connection = http.client.HTTPConnection(
                address,
                self.endpoint.port,
                timeout=self.timeout,
            )
            try:
                connection.connect()
                assert connection.sock is not None
                peer = validate_loopback_peer(connection.sock.getpeername()[0])
                connection.putrequest(
                    method,
                    path,
                    skip_host=True,
                    skip_accept_encoding=True,
                )
                connection.putheader("Host", self.endpoint.host_header)
                connection.putheader("Accept", "application/json")
                if body is not None:
                    connection.putheader("Content-Type", "application/json")
                    connection.putheader("Content-Length", str(len(body)))
                connection.endheaders(body)
                response = connection.getresponse()
                if 300 <= response.status < 400:
                    raise InferenceRuntimeError(
                        f"Ollama redirects are prohibited: HTTP {response.status}"
                    )
                if response.status < 200 or response.status >= 300:
                    raise InferenceRuntimeError(
                        f"Ollama request failed: HTTP {response.status}"
                    )
                response_body = response.read(4 * 1024 * 1024 + 1)
                if len(response_body) > 4 * 1024 * 1024:
                    raise InferenceRuntimeError("Ollama response exceeds 4 MiB")
                if response_body_observer is not None:
                    response_body_observer(response_body)
                return _HttpResult(
                    payload=_parse_json_object(response_body, source=path),
                    peer_address=peer,
                )
            except InferenceRuntimeError:
                raise
            except (OSError, TimeoutError, http.client.HTTPException) as error:
                last_error = error
            finally:
                connection.close()
        raise InferenceRuntimeError(
            f"Ollama connection failed: {last_error}"
        ) from last_error


def declared_model_identity(policy: ModelPolicyConfig) -> DeclaredModelIdentity:
    """Normalize and hash the policy's claims without treating them as observed."""

    if policy.endpoint is None:
        raise InferenceRuntimeError("Ollama policy has no endpoint")
    endpoint = _validate_endpoint(policy.endpoint)
    model_name, model_tag = _split_model_reference(policy.model_name)
    payload = {
        "schema_version": "docspectra.declared_model_identity.v1",
        "provider": "ollama",
        "policy_id": policy.policy_id,
        "model_reference": policy.model_name,
        "model_name": model_name,
        "model_tag": model_tag,
        "model_revision": policy.model_revision,
        "immutable_revision": policy.immutable_revision,
        "quantization": policy.quantization,
        "precision": policy.precision,
        "endpoint": endpoint.normalized,
    }
    return DeclaredModelIdentity(**payload, claim_hash=sha256_json(payload))


def _find_exact_tag(
    payload: dict[str, Any],
    model_reference: str,
) -> dict[str, Any]:
    models = payload.get("models")
    if not isinstance(models, list):
        raise InferenceRuntimeError("Ollama /api/tags response requires models")
    matches: list[dict[str, Any]] = []
    for item in models:
        if not isinstance(item, dict):
            raise InferenceRuntimeError("Ollama /api/tags model entries must be objects")
        names = {item.get("name"), item.get("model")}
        if model_reference in names:
            matches.append(item)
    if not matches:
        raise InferenceRuntimeError(
            f"Ollama model tag is not installed exactly: {model_reference}"
        )
    if len(matches) != 1:
        raise InferenceRuntimeError(
            f"Ollama model tag identity is duplicated: {model_reference}"
        )
    match = matches[0]
    for field in ("name", "model"):
        value = match.get(field)
        if value is not None and value != model_reference:
            raise InferenceRuntimeError(
                f"Ollama model {field} disagrees with the configured tag"
            )
    return match


def _quantization(payload: dict[str, Any], *, source: str) -> str:
    details = payload.get("details")
    if not isinstance(details, dict):
        raise InferenceRuntimeError(f"{source} response requires details")
    value = details.get("quantization_level")
    if not isinstance(value, str) or not value.strip():
        raise InferenceRuntimeError(f"{source} quantization is missing or malformed")
    return value.strip().upper()


def _record_hash(payload: dict[str, Any]) -> str:
    return sha256_json(payload)


class OllamaInferenceBackend:
    """Observe identity and normalize Ollama responses without an Ollama SDK."""

    provider = "ollama"

    def __init__(
        self,
        policy: ModelPolicyConfig,
        *,
        request_body_observer: Callable[[bytes], None] | None = None,
        response_body_observer: Callable[[bytes], None] | None = None,
    ) -> None:
        if policy.endpoint is None:
            raise InferenceRuntimeError("Ollama policy has no endpoint")
        self.policy = policy
        self._client = _LoopbackHttpClient(policy.endpoint, policy.timeout_seconds)
        self._admitted_identity: ObservedModelIdentity | None = None
        self._request_body_observer = request_body_observer
        self._response_body_observer = response_body_observer

    def observe_identity(
        self,
        *,
        observed_at: datetime | None = None,
    ) -> ObservedModelIdentity:
        timestamp = observed_at or datetime.now(UTC)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise InferenceRuntimeError("observed_at must be timezone-aware")
        version_result = self._client.request("GET", "/api/version")
        tags_result = self._client.request("GET", "/api/tags")
        # Identity uses only show.details, so omit the large tokenizer tables.
        show_body = json.dumps(
            {"model": self.policy.model_name, "verbose": False},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        show_result = self._client.request("POST", "/api/show", body=show_body)
        runtime_version = version_result.payload.get("version")
        if not isinstance(runtime_version, str) or not runtime_version.strip():
            raise InferenceRuntimeError("Ollama runtime version is missing or malformed")
        tag_record = _find_exact_tag(tags_result.payload, self.policy.model_name)
        digest = _normalize_digest(tag_record.get("digest"))
        tag_quantization = _quantization(tag_record, source="/api/tags")
        show_quantization = _quantization(show_result.payload, source="/api/show")
        if tag_quantization != show_quantization:
            raise InferenceRuntimeError(
                "Ollama tag and manifest quantization observations disagree"
            )
        model_name, model_tag = _split_model_reference(self.policy.model_name)
        peers = sorted(
            {
                version_result.peer_address,
                tags_result.peer_address,
                show_result.peer_address,
            }
        )
        identity_payload = {
            "schema_version": "docspectra.observed_model_identity.v1",
            "provider": self.provider,
            "model_reference": self.policy.model_name,
            "model_name": model_name,
            "model_tag": model_tag,
            "model_digest": digest,
            "model_revision": digest.removeprefix("sha256:")[:12],
            "quantization": show_quantization,
            "runtime_name": "ollama",
            "runtime_version": runtime_version.strip(),
            "api_identity": "ollama-http-api-v1",
            "endpoint": self._client.endpoint.normalized,
            "digest_addressed_invocation_supported": False,
        }
        identity_hash = _record_hash(identity_payload)
        record_payload = {
            **identity_payload,
            "resolved_addresses": sorted(self._client.endpoint.resolved_addresses),
            "connected_peer_addresses": peers,
            "observation_sources": ["/api/show", "/api/tags", "/api/version"],
            "observed_at": timestamp.isoformat(),
            "identity_hash": identity_hash,
        }
        return ObservedModelIdentity(
            **identity_payload,
            resolved_addresses=record_payload["resolved_addresses"],
            connected_peer_addresses=peers,
            observation_sources=record_payload["observation_sources"],
            observed_at=timestamp,
            identity_hash=identity_hash,
            record_hash=_record_hash(record_payload),
        )

    def admit_identity(self, observed: ObservedModelIdentity) -> None:
        """Bind the next request to one verified observation."""

        verify_observed_identity(self.policy, observed)
        self._admitted_identity = observed

    def invoke(self, request: InferenceRequest) -> InferenceResponse:
        admitted = self._admitted_identity
        if admitted is None:
            raise InferenceRuntimeError(
                "Ollama generation requires a verified observed identity"
            )
        self._admitted_identity = None
        structured_format: str | dict[str, Any] | None = None
        if request.require_structured_output:
            schema = request.structured_output_schema
            structured_format = (
                "json" if schema is None else _native_structured_schema(schema)
            )
        payload = {
            "model": self.policy.model_name,
            "messages": [{"role": "user", "content": request.prompt}],
            "stream": False,
            "format": structured_format,
            "think": self.policy.thinking,
            "options": {
                "num_ctx": self.policy.context_window_tokens,
                "num_predict": min(
                    request.max_output_tokens or self.policy.max_output_tokens,
                    self.policy.max_output_tokens,
                ),
                "temperature": self.policy.temperature,
                "top_p": self.policy.top_p,
                "seed": self.policy.seed,
            },
        }
        started = time.perf_counter()
        request_body = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if self._request_body_observer is not None:
            self._request_body_observer(request_body)
        raw = self._client.request(
            "POST",
            "/api/chat",
            body=request_body,
            response_body_observer=self._response_body_observer,
        ).payload
        measured_latency_ms = (time.perf_counter() - started) * 1000.0
        total_duration = raw.get("total_duration")
        latency_ms = (
            total_duration / 1_000_000.0
            if isinstance(total_duration, int)
            and not isinstance(total_duration, bool)
            and total_duration >= 0
            else measured_latency_ms
        )
        response_model = raw.get("model")
        if response_model != self.policy.model_name:
            raise InferenceRuntimeError(
                "Ollama response model does not match the admitted tag"
            )
        message = raw.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise InferenceRuntimeError("Ollama response is missing message.content")
        if request.require_structured_output:
            try:
                structured = json.loads(
                    content,
                    object_pairs_hook=_json_object_pairs,
                )
            except (json.JSONDecodeError, _DuplicateJsonField) as error:
                raise InferenceRuntimeError(
                    "Ollama returned malformed structured output"
                ) from error
            if not isinstance(structured, dict):
                raise InferenceRuntimeError(
                    "Ollama structured output must be a JSON object"
                )
            schema = request.structured_output_schema
            if schema is not None:
                _validate_structured_value(structured, schema, path="")
        input_tokens = raw.get("prompt_eval_count", 0)
        output_tokens = raw.get("eval_count", 0)
        if (
            not isinstance(input_tokens, int)
            or isinstance(input_tokens, bool)
            or input_tokens < 0
            or not isinstance(output_tokens, int)
            or isinstance(output_tokens, bool)
            or output_tokens < 0
        ):
            raise InferenceRuntimeError("Ollama usage counters must be non-negative")
        return InferenceResponse(
            request_id=request.request_id,
            output_text=content,
            provider=self.provider,
            model_revision=admitted.model_revision,
            observed_model_identity_hash=admitted.identity_hash,
            observed_model_digest=admitted.model_digest,
            output_hash=sha256_json({"output_text": content}),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )


def verify_observed_identity(
    policy: ModelPolicyConfig,
    observed: ObservedModelIdentity,
) -> DeclaredModelIdentity:
    """Compare an observation to the immutable configured policy."""

    declared = declared_model_identity(policy)
    failures: list[str] = []
    if observed.provider != declared.provider:
        failures.append("provider")
    if observed.model_reference != declared.model_reference:
        failures.append("model tag")
    declared_revision = declared.model_revision.removeprefix("sha256:")
    observed_digest = observed.model_digest.removeprefix("sha256:")
    if len(declared_revision) == 64:
        if observed_digest != declared_revision:
            failures.append("digest")
    elif observed.model_revision != declared_revision:
        failures.append("revision")
    if observed.quantization.upper() != declared.quantization.upper():
        failures.append("quantization")
    if observed.runtime_name != "ollama":
        failures.append("runtime")
    if observed.endpoint != declared.endpoint:
        failures.append("endpoint")
    if failures:
        raise InferenceRuntimeError(
            "observed Ollama identity disagrees with policy: "
            + ", ".join(failures)
        )
    return declared


def observe_and_verify_ollama_identity(
    policy: ModelPolicyConfig,
    *,
    observed_at: datetime | None = None,
) -> tuple[DeclaredModelIdentity, ObservedModelIdentity]:
    """Perform one no-generation, fail-closed identity observation."""

    backend = OllamaInferenceBackend(policy)
    observed = backend.observe_identity(observed_at=observed_at)
    declared = verify_observed_identity(policy, observed)
    return declared, observed


def verify_ollama_block_closeout(
    policy: ModelPolicyConfig,
    admitted_identity: ObservedModelIdentity,
    *,
    observed_at: datetime | None = None,
) -> tuple[DeclaredModelIdentity, ObservedModelIdentity]:
    """Re-observe a block and reject runtime or model replacement."""

    declared, observed = observe_and_verify_ollama_identity(
        policy,
        observed_at=observed_at,
    )
    if admitted_identity.identity_hash != observed.identity_hash:
        raise InferenceRuntimeError(
            "observed Ollama identity changed before block closeout"
        )
    return declared, observed


def verify_ollama_identity_to_dir(
    policy: ModelPolicyConfig,
    output_dir: str | Path,
    *,
    observed_at: datetime | None = None,
) -> ModelIdentityVerification:
    """Persist one no-generation operator verification bundle."""

    timestamp = observed_at or datetime.now(UTC)
    declared, observed = observe_and_verify_ollama_identity(
        policy,
        observed_at=timestamp,
    )
    hash_payload = {
        "schema_version": "docspectra.model_identity_verification.v1",
        "policy_id": policy.policy_id,
        "declared_model_identity_hash": declared.claim_hash,
        "observed_model_identity_hash": observed.identity_hash,
        "observed_record_hash": observed.record_hash,
        "status": "matched",
        "checked_at": timestamp.isoformat(),
    }
    verification = ModelIdentityVerification(
        **{**hash_payload, "checked_at": timestamp},
        verification_hash=sha256_json(hash_payload),
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "declared_model_identity.json", declared)
    write_json(destination / "observed_model_identity.json", observed)
    write_json(destination / "model_identity_verification.json", verification)
    return verification
