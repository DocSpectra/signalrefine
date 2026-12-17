"""Standard-library I/O for the dataset maker (host and capsule).

``canonical_json_bytes`` is byte-identical to ``artifacts.canonical_json_bytes``
for plain JSON values (sorted keys, compact separators, UTF-8, no NaN); the
test suite asserts that. Nothing here imports the rest of the package.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable, Iterator


class DatasetMakerError(ValueError):
    """A fail-closed dataset-maker error (typed exit propagation)."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def canonical_json_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json(path: Path, value: Any) -> None:
    write_bytes_atomic(Path(path), canonical_json_bytes(value) + b"\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(canonical_json_bytes(value) + b"\n")


def write_jsonl(path: Path, values: Iterable[Any]) -> None:
    write_bytes_atomic(Path(path), b"".join(canonical_json_bytes(v) + b"\n" for v in values))


def read_jsonl(path: Path) -> list[Any]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def iter_jsonl(path: Path) -> Iterator[Any]:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


_SHA = re.compile(r"^[0-9a-f]{40}$")


def is_sha(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA.match(value))


def rfc3339(value: str | None) -> str | None:
    """Normalize a GitHub timestamp to RFC 3339 UTC with ``Z``; ``None`` stays ``None``."""
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise DatasetMakerError(f"timestamp-invalid:{value!r}")
    if value.endswith("Z") and "T" in value:
        return value
    if value.endswith("+00:00"):
        return value[:-6] + "Z"
    raise DatasetMakerError(f"timestamp-not-utc:{value}")
