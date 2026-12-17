"""Fail-closed candidate authorability validation against the Git index."""

from __future__ import annotations

import hashlib
import stat
import subprocess
from enum import Enum
from pathlib import Path, PurePosixPath

from docspectra_capstone.artifacts import stable_id
from docspectra_capstone.contracts import (
    AuthorabilityRecord,
    ImprovementCandidate,
    TargetScope,
)

_ALLOWED_MARKDOWN_SUFFIXES = {".md", ".markdown"}
_REGULAR_GIT_MODES = {"100644", "100755"}


class AuthorabilityFailureCode(str, Enum):
    EMPTY_PATH = "empty_path"
    NON_NORMALIZED_PATH = "non_normalized_path"
    PATH_ESCAPE = "path_escape"
    MISSING_PROVENANCE = "missing_provenance"
    NON_AUTHORABLE_SCOPE = "non_authorable_scope"
    TARGET_MISMATCH = "target_mismatch"
    NOT_TRACKED = "not_tracked"
    AMBIGUOUS_INDEX_ENTRY = "ambiguous_index_entry"
    NON_STAGE_ZERO = "non_stage_zero"
    NON_REGULAR = "non_regular"
    NON_MARKDOWN = "non_markdown"
    BINARY = "binary"
    INVALID_ENCODING = "invalid_encoding"
    GIT_FAILURE = "git_failure"


class AuthorabilityError(ValueError):
    """One typed rejection before repository research or model invocation."""

    def __init__(self, code: AuthorabilityFailureCode, message: str) -> None:
        self.code = code
        super().__init__(f"{code.value}: {message}")


def _git_bytes(repo: Path, *args: str) -> bytes:
    try:
        completed = subprocess.run(
            [verification_git_executable(), "-C", str(repo), *args],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        raise AuthorabilityError(
            AuthorabilityFailureCode.GIT_FAILURE,
            "Git executable is not available",
        ) from error
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise AuthorabilityError(
            AuthorabilityFailureCode.GIT_FAILURE,
            detail or f"git {' '.join(args)} failed",
        )
    return completed.stdout


def _normalized_path(repo: Path, value: str) -> tuple[str, Path]:
    if not value:
        raise AuthorabilityError(
            AuthorabilityFailureCode.EMPTY_PATH,
            "candidate path must be non-empty",
        )
    if "\\" in value:
        raise AuthorabilityError(
            AuthorabilityFailureCode.NON_NORMALIZED_PATH,
            "candidate path must use POSIX separators",
        )
    parts = value.split("/")
    pure = PurePosixPath(value)
    if (
        pure.is_absolute()
        or value != pure.as_posix()
        or any(part in {"", ".", ".."} for part in parts)
    ):
        code = (
            AuthorabilityFailureCode.PATH_ESCAPE
            if pure.is_absolute() or ".." in parts
            else AuthorabilityFailureCode.NON_NORMALIZED_PATH
        )
        raise AuthorabilityError(
            code,
            (
                f"candidate path escapes repository: {value}"
                if code == AuthorabilityFailureCode.PATH_ESCAPE
                else "candidate path is not a normalized repository-relative "
                f"path: {value}"
            ),
        )
    resolved = (repo / Path(*pure.parts)).resolve()
    try:
        resolved.relative_to(repo)
    except ValueError as error:
        raise AuthorabilityError(
            AuthorabilityFailureCode.PATH_ESCAPE,
            f"candidate path escapes repository: {value}",
        ) from error
    return value, resolved


def _index_entries(repo: Path, path: str) -> list[tuple[str, str, str, str]]:
    raw = _git_bytes(
        repo,
        "ls-files",
        "--stage",
        "-z",
        "--",
        f":(literal){path}",
    )
    entries: list[tuple[str, str, str, str]] = []
    for item in (part for part in raw.split(b"\0") if part):
        try:
            header, encoded_path = item.split(b"\t", 1)
            mode, blob_id, stage_number = header.decode("ascii").split(" ")
            tracked_path = encoded_path.decode("utf-8")
        except (UnicodeDecodeError, ValueError) as error:
            raise AuthorabilityError(
                AuthorabilityFailureCode.AMBIGUOUS_INDEX_ENTRY,
                "candidate index entry is not canonical",
            ) from error
        entries.append((mode, blob_id, stage_number, tracked_path))
    return entries


def validate_candidate_authorability(
    repo_path: str | Path,
    candidate: ImprovementCandidate,
) -> AuthorabilityRecord:
    """Prove that a candidate names exactly one authorable stage-0 Markdown blob."""

    repo = Path(repo_path).resolve()
    normalized, resolved = _normalized_path(repo, candidate.path)
    provenance = candidate.target_provenance
    if provenance is None:
        raise AuthorabilityError(
            AuthorabilityFailureCode.MISSING_PROVENANCE,
            "candidate lacks typed target path provenance",
        )
    if provenance.scope != TargetScope.DOCUMENT:
        raise AuthorabilityError(
            AuthorabilityFailureCode.NON_AUTHORABLE_SCOPE,
            "repository-wide targets cannot be mapped to an arbitrary file",
        )
    if (
        provenance.target_id != candidate.target_id
        or provenance.path != normalized
        or all(
            item.target_provenance != provenance
            for item in candidate.finding_provenance
        )
    ):
        raise AuthorabilityError(
            AuthorabilityFailureCode.TARGET_MISMATCH,
            "candidate target identity is incompatible with path provenance",
        )
    suffix = PurePosixPath(normalized).suffix.casefold()
    if suffix not in _ALLOWED_MARKDOWN_SUFFIXES:
        raise AuthorabilityError(
            AuthorabilityFailureCode.NON_MARKDOWN,
            f"candidate path has a disallowed suffix: {suffix or '<none>'}",
        )
    entries = _index_entries(repo, normalized)
    if not entries:
        raise AuthorabilityError(
            AuthorabilityFailureCode.NOT_TRACKED,
            f"candidate path is not tracked at stage 0: {normalized}",
        )
    if len(entries) != 1 or entries[0][3] != normalized:
        raise AuthorabilityError(
            AuthorabilityFailureCode.AMBIGUOUS_INDEX_ENTRY,
            f"candidate path does not resolve to exactly one index entry: {normalized}",
        )
    mode, blob_id, stage_number, _ = entries[0]
    if stage_number != "0":
        raise AuthorabilityError(
            AuthorabilityFailureCode.NON_STAGE_ZERO,
            f"candidate path is not a stage-0 entry: {normalized}",
        )
    if mode not in _REGULAR_GIT_MODES:
        raise AuthorabilityError(
            AuthorabilityFailureCode.NON_REGULAR,
            f"candidate path is not a regular Git file: {normalized} ({mode})",
        )
    try:
        file_mode = resolved.lstat().st_mode
    except OSError as error:
        raise AuthorabilityError(
            AuthorabilityFailureCode.NON_REGULAR,
            f"candidate working-tree path is unavailable: {normalized}",
        ) from error
    if resolved.is_symlink() or not stat.S_ISREG(file_mode):
        raise AuthorabilityError(
            AuthorabilityFailureCode.NON_REGULAR,
            f"candidate working-tree path is not regular: {normalized}",
        )
    content = _git_bytes(repo, "show", f":{normalized}")
    if b"\0" in content:
        raise AuthorabilityError(
            AuthorabilityFailureCode.BINARY,
            f"candidate stage-0 blob is binary: {normalized}",
        )
    try:
        content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise AuthorabilityError(
            AuthorabilityFailureCode.INVALID_ENCODING,
            f"candidate stage-0 blob is not valid UTF-8: {normalized}",
        ) from error
    commit = _git_bytes(repo, "rev-parse", "HEAD").decode("ascii").strip()
    content_sha256 = hashlib.sha256(content).hexdigest()
    identity = {
        "candidate_id": candidate.candidate_id,
        "target_provenance": provenance.model_dump(mode="json"),
        "repository_commit": commit,
        "git_mode": mode,
        "blob_id": blob_id,
        "content_sha256": content_sha256,
    }
    return AuthorabilityRecord(
        authorability_record_id=stable_id("authorability", identity),
        candidate_id=candidate.candidate_id,
        target_type=provenance.target_type,
        target_id=candidate.target_id,
        path=normalized,
        corpus_snapshot_id=provenance.corpus_snapshot_id,
        graph_snapshot_id=provenance.graph_snapshot_id,
        repository_commit=commit,
        git_mode=mode,
        blob_id=blob_id,
        content_sha256=content_sha256,
        byte_count=len(content),
        encoding="utf-8",
        allowed_suffix=suffix,
    )
from docspectra_capstone.git_subprocess import verification_git_executable
