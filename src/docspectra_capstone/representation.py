"""Canonical Git-blob reads with separate physical-worktree observations."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from docspectra_capstone.artifacts import sha256_json
from docspectra_capstone.contracts.representation import (
    CanonicalGitBlobIdentity,
    OperationalFileObservation,
)


class RepresentationError(ValueError):
    """Raised when a scientific input has no safe canonical representation."""


@dataclass(frozen=True)
class PortableArtifact:
    data: bytes
    canonical_identity: CanonicalGitBlobIdentity | None
    operational_observation: OperationalFileObservation


def _git(repo: Path, *arguments: str, binary: bool = False) -> bytes | str:
    try:
        completed = subprocess.run(
            [verification_git_executable(), "-C", str(repo), *arguments],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=not binary,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        detail = (
            error.stderr.decode("utf-8", "replace").strip()
            if binary
            and isinstance(error, subprocess.CalledProcessError)
            and isinstance(error.stderr, bytes)
            else (
                error.stderr.strip()
                if isinstance(error, subprocess.CalledProcessError)
                and isinstance(error.stderr, str)
                else str(error)
            )
        )
        raise RepresentationError(
            f"git {' '.join(arguments)} failed: {detail}"
        ) from error
    return completed.stdout


@lru_cache(maxsize=1024)
def _repository_root_cached(parent: str) -> str | None:
    try:
        output = _git(Path(parent), "rev-parse", "--show-toplevel")
    except RepresentationError:
        return None
    return str(Path(str(output).strip()).resolve())


def _repository_root(path: Path) -> Path | None:
    result = _repository_root_cached(str(path.parent.resolve()))
    return Path(result) if result is not None else None


def _logical_path(path: Path, root: Path) -> str:
    try:
        logical = Path(os.path.abspath(path)).relative_to(root).as_posix()
    except ValueError as error:
        raise RepresentationError(f"artifact escapes Git root: {path}") from error
    if not logical or logical.startswith("../"):
        raise RepresentationError(f"invalid repository-relative path: {path}")
    return logical


def _eol_classification(data: bytes) -> str:
    crlf = data.count(b"\r\n")
    bare_lf = data.count(b"\n") - crlf
    bare_cr = data.count(b"\r") - crlf
    if crlf and not bare_lf and not bare_cr:
        return "crlf"
    if bare_lf and not crlf and not bare_cr:
        return "lf"
    if not crlf and not bare_lf and not bare_cr:
        return "none"
    return "mixed"


def _observe(path: Path, canonical_hash: str | None) -> OperationalFileObservation:
    exists = path.is_file()
    data = path.read_bytes() if exists else None
    payload = {
        "schema_version": "docspectra.operational_file_observation.v1",
        "canonical_identity_hash": canonical_hash,
        "path": str(path.resolve()),
        "exists": exists,
        "size_bytes": len(data) if data is not None else None,
        "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
        "eol_classification": (
            _eol_classification(data) if data is not None else "missing"
        ),
    }
    return OperationalFileObservation(
        **payload, observation_hash=sha256_json(payload)
    )


@lru_cache(maxsize=32)
def _snapshot(
    repository: str, resolved_commit: str
) -> tuple[str, dict[str, tuple[str, str, bytes]]]:
    repo = Path(repository)
    tree_output = _git(repo, "ls-tree", "-r", "-z", resolved_commit, binary=True)
    assert isinstance(tree_output, bytes)
    entries: dict[str, tuple[str, str]] = {}
    for record in tree_output.split(b"\0"):
        if not record:
            continue
        prefix, raw_path = record.split(b"\t", 1)
        mode, object_type, object_id = prefix.decode("ascii").split(" ", 2)
        if object_type == "blob":
            entries[raw_path.decode("utf-8", "strict")] = (mode, object_id)

    contents: dict[str, bytes] = {}
    ordered = list(entries.items())
    try:
        batch = subprocess.run(
            [verification_git_executable(), "-C", str(repo), "cat-file", "--batch"],
            input=b"".join(
                object_id.encode("ascii") + b"\n"
                for _, (_, object_id) in ordered
            ),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise RepresentationError(f"Git blob batch read failed: {error}") from error
    offset = 0
    for path, (_, expected_object_id) in ordered:
        line_end = batch.find(b"\n", offset)
        if line_end < 0:
            raise RepresentationError("truncated Git cat-file batch header")
        header = batch[offset:line_end].decode("ascii").split()
        if len(header) != 3:
            raise RepresentationError(f"invalid Git cat-file header for {path}")
        object_id, object_type, raw_size = header
        if object_id != expected_object_id or object_type != "blob":
            raise RepresentationError(f"unexpected Git object for {path}")
        size = int(raw_size)
        start = line_end + 1
        end = start + size
        if end >= len(batch) or batch[end : end + 1] != b"\n":
            raise RepresentationError(f"truncated Git blob bytes for {path}")
        contents[path] = batch[start:end]
        offset = end + 1
    snapshot = {
        path: (mode, object_id, contents[path])
        for path, (mode, object_id) in entries.items()
        if path in contents
    }
    forbidden_attributes = ("filter=", "working-tree-encoding", " ident")
    for path, (_, _, data) in snapshot.items():
        if path == ".gitattributes" or path.endswith("/.gitattributes"):
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as error:
                raise RepresentationError(
                    f"non-UTF-8 Git attributes are unsupported: {path}"
                ) from error
            if any(token in text for token in forbidden_attributes):
                raise RepresentationError(
                    f"unsupported representation-changing Git attributes: {path}"
                )
    return resolved_commit, snapshot


@lru_cache(maxsize=64)
def _git_dir(repository: str) -> Path:
    repo = Path(repository)
    value = Path(str(_git(repo, "rev-parse", "--git-dir")).strip())
    return (repo / value).resolve() if not value.is_absolute() else value.resolve()


def _head_fingerprint(repository: str) -> str:
    git_dir = _git_dir(repository)
    head = (git_dir / "HEAD").read_text(encoding="ascii").strip()
    if not head.startswith("ref: "):
        return head
    reference = head.removeprefix("ref: ")
    loose = git_dir / Path(*reference.split("/"))
    if loose.is_file():
        return f"{head}:{loose.read_text(encoding='ascii').strip()}"
    packed = git_dir / "packed-refs"
    packed_hash = (
        hashlib.sha256(packed.read_bytes()).hexdigest()
        if packed.is_file()
        else "missing"
    )
    return f"{head}:{packed_hash}"


@lru_cache(maxsize=128)
def _resolve_commit_cached(
    repository: str, commit: str, fingerprint: str
) -> str:
    del fingerprint
    return str(
        _git(
            Path(repository),
            "rev-parse",
            "--verify",
            f"{commit}^{{commit}}",
        )
    ).strip()


def read_portable_artifact(
    path: str | Path,
    *,
    commit: str = "HEAD",
    require_tracked: bool = False,
) -> PortableArtifact:
    """Read exact committed bytes when tracked, otherwise explicit local bytes."""

    source = Path(os.path.abspath(Path(path)))
    repo = _repository_root(source)
    if repo is None:
        if require_tracked:
            raise RepresentationError(f"artifact is not inside a Git repository: {source}")
        data = source.read_bytes()
        return PortableArtifact(data, None, _observe(source, None))

    logical = _logical_path(source, repo)
    try:
        fingerprint = _head_fingerprint(str(repo)) if commit == "HEAD" else commit
        resolved = _resolve_commit_cached(str(repo), commit, fingerprint)
        resolved_commit, snapshot = _snapshot(str(repo), resolved)
    except RepresentationError:
        if require_tracked:
            raise
        data = source.read_bytes()
        return PortableArtifact(data, None, _observe(source, None))
    entry = snapshot.get(logical)
    if entry is None:
        if require_tracked:
            raise RepresentationError(
                f"artifact is not tracked at {resolved_commit}: {logical}"
            )
        data = source.read_bytes()
        return PortableArtifact(data, None, _observe(source, None))
    mode, object_id, data = entry
    if mode not in {"100644", "100755"}:
        raise RepresentationError(
            f"tracked scientific artifact must be a regular blob: {logical} {mode}"
        )
    payload = {
        "schema_version": "docspectra.canonical_git_blob_identity.v1",
        "repository_commit": resolved_commit,
        "path": logical,
        "git_object_id": object_id,
        "git_mode": mode,
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    identity = CanonicalGitBlobIdentity(
        **payload, identity_hash=sha256_json(payload)
    )
    return PortableArtifact(data, identity, _observe(source, identity.identity_hash))


def read_portable_bytes(
    path: str | Path, *, commit: str = "HEAD", require_tracked: bool = False
) -> bytes:
    return read_portable_artifact(
        path, commit=commit, require_tracked=require_tracked
    ).data


def sha256_portable_file(
    path: str | Path, *, commit: str = "HEAD", require_tracked: bool = False
) -> str:
    return hashlib.sha256(
        read_portable_bytes(path, commit=commit, require_tracked=require_tracked)
    ).hexdigest()


def load_portable_yaml(
    path: str | Path, *, commit: str = "HEAD", require_tracked: bool = False
) -> Any:
    data = read_portable_bytes(path, commit=commit, require_tracked=require_tracked)
    if data.startswith(b"\xef\xbb\xbf"):
        raise RepresentationError(f"UTF-8 BOM is forbidden: {path}")
    try:
        return yaml.safe_load(data.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise RepresentationError(f"invalid canonical UTF-8 YAML {path}: {error}") from error


def load_portable_json(
    path: str | Path, *, commit: str = "HEAD", require_tracked: bool = False
) -> Any:
    data = read_portable_bytes(path, commit=commit, require_tracked=require_tracked)
    if data.startswith(b"\xef\xbb\xbf"):
        raise RepresentationError(f"UTF-8 BOM is forbidden: {path}")
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RepresentationError(f"invalid canonical UTF-8 JSON {path}: {error}") from error


def materialize_portable_file(
    source: str | Path,
    destination: str | Path,
    *,
    commit: str = "HEAD",
    require_tracked: bool = True,
) -> CanonicalGitBlobIdentity:
    artifact = read_portable_artifact(
        source, commit=commit, require_tracked=require_tracked
    )
    if artifact.canonical_identity is None:
        raise RepresentationError(f"materialization source is not canonical: {source}")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(artifact.data)
    return artifact.canonical_identity
from docspectra_capstone.git_subprocess import verification_git_executable
