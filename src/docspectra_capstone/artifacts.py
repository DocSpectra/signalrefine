"""Canonical JSON and JSONL persistence for typed DocSpectra artifacts.

The full SHA-256 and manifest behavior is adapted from Retrieval Arena at
f67c53c44f90189f952b7886ec6de5ab3c96799c (MIT), specifically
``retrieval_arena/hashing.py`` and ``retrieval_arena/manifests.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

ModelT = TypeVar("ModelT", bound=BaseModel)


def _json_ready(value: BaseModel | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return value
    raise TypeError("expected a Pydantic model or mapping")


def canonical_json(value: BaseModel | Mapping[str, Any] | list[Any]) -> str:
    """Return deterministic compact JSON suitable for hashing and artifacts."""

    if isinstance(value, BaseModel):
        ready: Any = value.model_dump(mode="json")
    else:
        ready = value
    ready = to_jsonable_python(ready)
    return json.dumps(
        ready,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def canonical_json_bytes(
    value: BaseModel | Mapping[str, Any] | list[Any],
) -> bytes:
    return canonical_json(value).encode("utf-8")


def stable_id(prefix: str, fields: Mapping[str, Any] | BaseModel) -> str:
    """Create a repeatable, content-addressed identifier."""

    if not prefix or not prefix.replace("-", "").replace("_", "").isalnum():
        raise ValueError("prefix must contain only letters, numbers, '-' or '_'")
    digest = hashlib.sha256(canonical_json_bytes(_json_ready(fields))).hexdigest()
    return f"{prefix}_{digest[:24]}"


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file's exact bytes with full SHA-256."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Hash a canonical JSON value with full SHA-256."""

    if isinstance(value, BaseModel):
        ready: Any = value.model_dump(mode="json")
    else:
        ready = value
    return hashlib.sha256(canonical_json_bytes(ready)).hexdigest()


def sha256_jsonl(path: str | Path) -> str:
    """Hash canonicalized non-blank JSONL records."""

    digest = hashlib.sha256()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSONL record at line {line_number}: {error}"
                ) from error
            digest.update(canonical_json_bytes(value))
            digest.update(b"\n")
    return digest.hexdigest()


def directory_inventory(root: str | Path) -> list[dict[str, Any]]:
    """Return a path-sorted inventory beneath ``root``."""

    base = Path(root).resolve()
    if not base.is_dir():
        raise ValueError(f"inventory root is not a directory: {base}")
    entries = [
        {
            "path": path.relative_to(base).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in base.rglob("*")
        if path.is_file()
    ]
    return sorted(entries, key=lambda item: item["path"])


def _manifest_dict(manifest: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
    return dict(_json_ready(manifest))


def compute_manifest_hash(manifest: BaseModel | Mapping[str, Any]) -> str:
    """Hash a manifest while excluding only its self-hash field."""

    payload = _manifest_dict(manifest)
    payload.pop("manifest_hash", None)
    return sha256_json(payload)


def finalize_manifest(
    manifest: BaseModel | Mapping[str, Any],
) -> dict[str, Any]:
    """Return a copy of ``manifest`` carrying its canonical self-hash."""

    finalized = _manifest_dict(manifest)
    finalized["manifest_hash"] = compute_manifest_hash(finalized)
    return finalized


def validate_manifest_hash(manifest: BaseModel | Mapping[str, Any]) -> bool:
    """Validate a manifest self-hash, raising on absence or tampering."""

    value = _manifest_dict(manifest)
    manifest_hash = value.get("manifest_hash")
    if (
        not isinstance(manifest_hash, str)
        or len(manifest_hash) != 64
        or any(character not in "0123456789abcdef" for character in manifest_hash)
    ):
        raise ValueError(
            "manifest_hash must be a 64-character lowercase SHA-256 digest"
        )
    if manifest_hash != compute_manifest_hash(value):
        raise ValueError("manifest_hash does not match manifest payload")
    return True


def write_json(path: str | Path, model: BaseModel | Mapping[str, Any]) -> None:
    """Atomically publish one canonical JSON artifact with a trailing newline."""

    target = Path(path)
    _atomic_write_bytes(
        target,
        (canonical_json(_json_ready(model)) + "\n").encode("utf-8"),
    )


def read_json(path: str | Path, model_type: type[ModelT]) -> ModelT:
    """Read one JSON artifact into the requested strict model."""

    return model_type.model_validate_json(Path(path).read_bytes())


def write_jsonl(path: str | Path, records: Iterable[BaseModel]) -> None:
    """Atomically publish typed records as deterministic JSON Lines."""

    target = Path(path)
    lines = [canonical_json(record) for record in records]
    content = "\n".join(lines)
    if lines:
        content += "\n"
    _atomic_write_bytes(target, content.encode("utf-8"))


def write_text(path: str | Path, content: str) -> None:
    """Atomically publish UTF-8 text."""

    _atomic_write_bytes(Path(path), content.encode("utf-8"))


def _atomic_write_bytes(target: Path, content: bytes) -> None:
    """Durably replace ``target`` without exposing a partially written file."""

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_jsonl(path: str | Path, model_type: type[ModelT]) -> list[ModelT]:
    """Read non-blank JSON Lines into the requested strict model."""

    records: list[ModelT] = []
    with Path(path).open("rb") as artifact:
        for line_number, line in enumerate(artifact, start=1):
            if not line.strip():
                continue
            try:
                records.append(model_type.model_validate_json(line))
            except ValueError as error:
                raise ValueError(
                    f"invalid JSONL record at line {line_number}: {error}"
                ) from error
    return records
