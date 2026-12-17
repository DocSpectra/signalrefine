"""Content-addressed reconstruction of a tracked Git source subtree."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from docspectra_capstone.artifacts import (
    finalize_manifest,
    sha256_json,
    stable_id,
    validate_manifest_hash,
    write_json,
)
from docspectra_capstone.contracts import (
    GitEntryType,
    GitTreeEntry,
    SourceSnapshotIdentity,
    SourceTranslationPolicy,
    TranslationPolicyId,
)
from docspectra_capstone.git_subprocess import parse_cat_file_batch, verification_git_executable

from .source import IngestionError
from docspectra_capstone.source_git import (
    SOURCE_IDENTITY_V2,
    compile_source_git_dag,
    prepared_git_state,
    validate_prepared_source,
)

POLICY_VERSION = "1.0.0"
POLICY_ID = TranslationPolicyId.GIT_WORKTREE_CRLF_V1
_REJECTED_ATTRIBUTES = ("filter", "working-tree-encoding", "ident")


def _run(
    repo: Path,
    *arguments: str,
    input_bytes: bytes | None = None,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> bytes:
    try:
        completed = subprocess.run(
            [verification_git_executable(), "-C", str(repo), *arguments],
            input=input_bytes,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
    except OSError as error:
        raise IngestionError("Git executable is not available") from error
    if check and completed.returncode:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise IngestionError(detail or f"git {' '.join(arguments)} failed")
    return completed.stdout


def _text(repo: Path, *arguments: str, check: bool = True) -> str:
    return _run(repo, *arguments, check=check).decode("utf-8").strip()


def _normalize_subtree(value: str) -> str:
    normalized = value.replace("\\", "/").strip("/")
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or any(character in normalized for character in ("\0", "\n", "\r", "\t"))
    ):
        raise IngestionError("source_subtree must be a contained POSIX path")
    return normalized


def _source_state(repo: Path, subtree: str) -> tuple[str, str, bytes]:
    head = _text(repo, "rev-parse", "HEAD")
    # ``git write-tree`` can create an index lock even when the index is
    # unchanged. The tracked/index delta is already covered by porcelain
    # status, so use the immutable HEAD tree for a strictly read-only capture.
    index_tree = _text(repo, "rev-parse", "HEAD^{tree}")
    status = _run(
        repo,
        "status",
        "--porcelain=v1",
        "-z",
        "--ignored",
        "--untracked-files=all",
        "--",
        subtree,
    )
    return head, index_tree, status


def _require_unchanged(
    repo: Path,
    subtree: str,
    expected: tuple[str, str, bytes],
) -> None:
    observed = _source_state(repo, subtree)
    if observed != expected:
        raise IngestionError(
            "source HEAD, index, or worktree changed during capture"
        )


def _translation_policy() -> SourceTranslationPolicy:
    payload = {
        "schema_version": "docspectra.source_translation_policy.v1",
        "policy_id": POLICY_ID,
        "policy_version": POLICY_VERSION,
        "core_autocrlf": True,
        "core_eol": "crlf",
        "tracked_entries_only": True,
        "preserve_git_modes": True,
        "reject_submodules": True,
        "reject_external_filters": True,
        "reject_working_tree_encoding": True,
        "reject_ident_expansion": True,
    }
    return SourceTranslationPolicy(
        **payload,
        policy_hash=sha256_json(payload),
    )


def _tree_entries(
    repo: Path,
    *,
    commit: str,
    subtree: str,
) -> list[tuple[str, str, str, str]]:
    raw = _run(repo, "ls-tree", "-rz", "--full-tree", commit, "--", subtree)
    prefix = f"{subtree}/"
    entries: list[tuple[str, str, str, str]] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        header, separator, raw_path = record.partition(b"\t")
        if not separator:
            raise IngestionError("malformed git ls-tree record")
        try:
            mode, object_type, object_id = header.decode("ascii").split(" ")
            full_path = raw_path.decode("utf-8")
        except (UnicodeDecodeError, ValueError) as error:
            raise IngestionError(
                "source paths and ls-tree records must be UTF-8"
            ) from error
        if subtree == ".":
            relative = full_path
        elif full_path == subtree:
            relative = PurePosixPath(full_path).name
        elif full_path.startswith(prefix):
            relative = full_path[len(prefix) :]
        else:
            raise IngestionError("source tree entry escaped the selected subtree")
        if any(character in relative for character in ("\0", "\n", "\r", "\t")):
            raise IngestionError("control characters in source paths are unsupported")
        if mode == "160000" or object_type == "commit":
            raise IngestionError("submodules are rejected by the translation policy")
        if object_type != "blob" or mode not in {"100644", "100755", "120000"}:
            raise IngestionError(
                f"unsupported Git entry {mode} {object_type}: {relative}"
            )
        entries.append((relative, mode, object_type, object_id))
    if not entries:
        raise IngestionError("selected source subtree contains no tracked entries")
    entries.sort(key=lambda item: item[0])
    if len({entry[0] for entry in entries}) != len(entries):
        raise IngestionError("selected source subtree contains duplicate paths")
    return entries


def _full_path(subtree: str, relative: str) -> str:
    """The tree-relative path of one entry (S023: the whole repository is the subtree ``.``)."""
    return relative if subtree == "." else f"{subtree}/{relative}"


def _attributes(
    repo: Path,
    *,
    subtree: str,
    relative_paths: list[str],
) -> dict[str, dict[str, str]]:
    full_paths = [_full_path(subtree, path) for path in relative_paths]
    attribute_env = os.environ.copy()
    attribute_env["GIT_ATTR_NOSYSTEM"] = "1"
    raw = _run(
        repo,
        "-c",
        f"core.attributesFile={os.devnull}",
        "check-attr",
        "--cached",
        "-z",
        "--stdin",
        "text",
        "eol",
        *_REJECTED_ATTRIBUTES,
        input_bytes=b"\0".join(path.encode("utf-8") for path in full_paths) + b"\0",
        env=attribute_env,
    )
    parts = raw.split(b"\0")
    if parts and not parts[-1]:
        parts.pop()
    if len(parts) % 3:
        raise IngestionError("malformed git check-attr response")
    result: dict[str, dict[str, str]] = {path: {} for path in full_paths}
    for offset in range(0, len(parts), 3):
        path = parts[offset].decode("utf-8")
        name = parts[offset + 1].decode("utf-8")
        value = parts[offset + 2].decode("utf-8")
        result.setdefault(path, {})[name] = value
    for path in full_paths:
        values = result.get(path, {})
        for name in _REJECTED_ATTRIBUTES:
            value = values.get(name, "unspecified")
            if value not in {"unspecified", "unset", "false"}:
                raise IngestionError(
                    f"unsupported Git attribute {name}={value}: {path}"
                )
    return result


def _blob_batch(repo: Path, names: list[str], *options: str, filters: bool = False,
                env: dict[str, str] | None = None) -> list[bytes]:
    """The contents of ``names`` (object ids or ``<commit>:<path>``) through one ``cat-file --batch``."""
    if not names:
        return []
    stream = _run(repo, *options, "cat-file", *(("--filters",) if filters else ()), "--batch",
                  input_bytes=b"".join(name.encode("utf-8") + b"\n" for name in names), env=env)
    try:
        return parse_cat_file_batch(stream, names)
    except ValueError as error:
        raise IngestionError(str(error)) from error


def _translated_bytes_batch(
    repo: Path,
    *,
    commit: str,
    entries: list[tuple[str, str]],
) -> list[bytes]:
    """The working-tree translation of every ``(full_path, mode)`` entry, in order (S023: one checkout, not one process per file).

    Symlink targets are read raw through one ``cat-file --batch``. Regular
    files are converted by git's own checkout path under the fixed translation
    configuration (``core.autocrlf=true``, ``core.eol=crlf``,
    ``core.safecrlf=false``, no attributes file, ``GIT_ATTR_NOSYSTEM``): the
    commit's full tree is read into a temporary index (so the tree's own
    ``.gitattributes`` apply to every path exactly as ``cat-file --filters
    --path=<path>`` applied them) and the entries are checked out into a
    temporary work tree with ``checkout-index``, then read back. The source
    repository's index and work tree are never touched.
    """
    symlink_names = [f"{commit}:{path}" for path, mode in entries if mode == "120000"]
    symlinks = iter(_blob_batch(repo, symlink_names))
    file_paths = [path for path, mode in entries if mode != "120000"]
    files: dict[str, bytes] = {}
    if file_paths:
        with tempfile.TemporaryDirectory(prefix="docspectra-translate-") as scratch:
            scratch_root = Path(scratch)
            work_tree = scratch_root / "wt"
            work_tree.mkdir()
            env = os.environ.copy()
            env["GIT_ATTR_NOSYSTEM"] = "1"
            env["GIT_INDEX_FILE"] = str(scratch_root / "index")
            _run(repo, "read-tree", commit, env=env)
            _run(
                repo,
                "-c", "core.autocrlf=true", "-c", "core.eol=crlf", "-c", "core.safecrlf=false",
                "-c", f"core.attributesFile={os.devnull}", "-c", "core.symlinks=false",
                f"--work-tree={work_tree}",
                "checkout-index", "-f", "-z", "--stdin",
                input_bytes=b"".join(path.encode("utf-8") + b"\0" for path in file_paths),
                env=env,
            )
            for path in file_paths:
                target = work_tree / Path(*PurePosixPath(path).parts)
                if not target.is_file():
                    raise IngestionError(f"translated entry was not checked out: {path}")
                files[path] = target.read_bytes()
    return [next(symlinks) if mode == "120000" else files[path] for path, mode in entries]


def _repository_identity(repo: Path) -> str:
    origin = _text(repo, "config", "--get", "remote.origin.url", check=False)
    if origin:
        return origin
    roots = sorted(
        value
        for value in _text(repo, "rev-list", "--max-parents=0", "HEAD").splitlines()
        if value
    )
    return f"local-git:{sha256_json({'root_commits': roots})}"


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def materialize_source_snapshot(
    *,
    source_repository: str | Path,
    destination_repository: str | Path,
    expected_commit: str,
    source_subtree: str,
    identity_path: str | Path,
    captured_at: datetime | None = None,
    capture_checkpoint: Callable[[str], None] | None = None,
    require_clean_worktree: bool = True,
) -> SourceSnapshotIdentity:
    """Reconstruct a tracked subtree with explicit Git byte/mode semantics."""

    source = Path(source_repository).resolve()
    destination = Path(destination_repository).resolve()
    identity_target = Path(identity_path).resolve()
    if not source.is_dir():
        raise IngestionError(f"local source repository is missing: {source}")
    if destination.exists():
        raise IngestionError(f"prepared source already exists: {destination}")
    subtree = _normalize_subtree(source_subtree)
    observation_time = captured_at or datetime.now(UTC).replace(microsecond=0)
    if observation_time.tzinfo is None or observation_time.utcoffset() is None:
        raise IngestionError("captured_at must be timezone-aware")

    initial = _source_state(source, subtree)
    if initial[0] != expected_commit:
        raise IngestionError(
            f"local source commit mismatch: expected {expected_commit}, "
            f"observed {initial[0]}"
        )
    if require_clean_worktree and initial[2]:
        raise IngestionError(
            "source subtree contains modified, untracked, or ignored entries"
        )
    info_attributes = Path(
        _text(source, "rev-parse", "--path-format=absolute", "--git-path", "info/attributes")
    )
    if info_attributes.is_file() and any(
        line.strip() and not line.lstrip().startswith("#")
        for line in info_attributes.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
    ):
        raise IngestionError(
            "repository-local info/attributes is outside the source tree"
        )
    if capture_checkpoint is not None:
        capture_checkpoint("after_initial_validation")
    upstream_tree = _text(source, "rev-parse",
                          f"{expected_commit}^{{tree}}" if subtree == "." else f"{expected_commit}:{subtree}")
    raw_entries = _tree_entries(
        source, commit=expected_commit, subtree=subtree
    )
    if os.name == "nt" and len(
        {entry[0].casefold() for entry in raw_entries}
    ) != len(raw_entries):
        raise IngestionError(
            "case-colliding source paths cannot be materialized on Windows"
        )
    _attributes(
        source,
        subtree=subtree,
        relative_paths=[entry[0] for entry in raw_entries],
    )
    if capture_checkpoint is not None:
        capture_checkpoint("after_attribute_validation")
    _require_unchanged(source, subtree, initial)

    upstream_inventory: list[GitTreeEntry] = []
    translated_payloads: list[tuple[str, str, GitEntryType, bytes]] = []
    # S023: every upstream blob and every translated blob through one batch each.
    upstream_blobs = _blob_batch(source, [object_id for _r, _m, _t, object_id in raw_entries])
    translated_blobs = _translated_bytes_batch(
        source, commit=expected_commit,
        entries=[(_full_path(subtree, relative), mode) for relative, mode, _t, _o in raw_entries])
    for (relative, mode, _object_type, object_id), upstream_bytes, translated in zip(
            raw_entries, upstream_blobs, translated_blobs):
        entry_type = (
            GitEntryType.SYMLINK if mode == "120000" else GitEntryType.BLOB
        )
        upstream_inventory.append(
            GitTreeEntry(
                path=relative,
                mode=mode,
                entry_type=entry_type,
                git_object_id=object_id,
                size_bytes=len(upstream_bytes),
                sha256=_hash_bytes(upstream_bytes),
            )
        )
        translated_payloads.append((relative, mode, entry_type, translated))
    _require_unchanged(source, subtree, initial)
    if capture_checkpoint is not None:
        capture_checkpoint("before_materialization")

    destination.mkdir(parents=True)
    _run(destination, "init", "-q", "-b", "main", str(destination))
    _run(destination, "config", "core.autocrlf", "false")
    _run(destination, "config", "core.filemode", "false")
    translated_inventory: list[GitTreeEntry] = []
    index_lines: list[bytes] = []
    written: list[tuple[str, str, GitEntryType, bytes]] = []
    for relative, mode, entry_type, content in translated_payloads:
        target = destination / Path(*PurePosixPath(relative).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry_type is GitEntryType.SYMLINK:
            link_target = content.decode("utf-8")
            link_path = PurePosixPath(link_target)
            if link_path.is_absolute() or ".." in link_path.parts:
                raise IngestionError(
                    f"escaping tracked symlink is rejected: {relative}"
                )
            try:
                target.symlink_to(link_target)
            except OSError as error:
                raise IngestionError(
                    f"platform cannot materialize tracked symlink: {relative}"
                ) from error
        else:
            target.write_bytes(content)
            if mode == "100755" and os.name != "nt":
                target.chmod(target.stat().st_mode | 0o111)
        written.append((relative, mode, entry_type, content))
    # S023: every translated blob written to the object store through one hash-object batch.
    object_ids = _run(
        destination, "hash-object", "-w", "--no-filters", "--stdin-paths",
        input_bytes=b"".join(
            str(Path(*PurePosixPath(relative).parts)).encode("utf-8") + b"\n"
            for relative, _m, entry_type, _c in written if entry_type is not GitEntryType.SYMLINK),
    ).decode("ascii").split()
    if len(object_ids) != sum(1 for _r, _m, entry_type, _c in written if entry_type is not GitEntryType.SYMLINK):
        raise IngestionError("git hash-object batch returned an unexpected count")
    file_ids = iter(object_ids)
    for relative, mode, entry_type, content in written:
        if entry_type is GitEntryType.SYMLINK:
            translated_object_id = _run(
                destination, "hash-object", "-w", "--stdin", input_bytes=content,
            ).decode("ascii").strip()
        else:
            translated_object_id = next(file_ids)
        translated_inventory.append(
            GitTreeEntry(
                path=relative,
                mode=mode,
                entry_type=entry_type,
                git_object_id=translated_object_id,
                size_bytes=len(content),
                sha256=_hash_bytes(content),
            )
        )
        index_lines.append(
            f"{mode} {translated_object_id}\t{relative}\n".encode("utf-8")
        )
    _run(
        destination,
        "update-index",
        "--add",
        "--index-info",
        input_bytes=b"".join(index_lines),
    )
    translated_tree = _text(destination, "write-tree")
    commit_env = os.environ.copy()
    commit_env.update(
        {
            "GIT_AUTHOR_NAME": "DocSpectra Source Identity",
            "GIT_AUTHOR_EMAIL": "docspectra-source@example.invalid",
            "GIT_COMMITTER_NAME": "DocSpectra Source Identity",
            "GIT_COMMITTER_EMAIL": "docspectra-source@example.invalid",
            "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+00:00",
            "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+00:00",
        }
    )
    synthetic_commit = _run(
        destination,
        "commit-tree",
        translated_tree,
        "-m",
        f"Snapshot {expected_commit}",
        env=commit_env,
    ).decode("ascii").strip()
    _run(destination, "update-ref", "refs/heads/main", synthetic_commit)
    _run(destination, "symbolic-ref", "HEAD", "refs/heads/main")
    if _text(destination, "status", "--porcelain"):
        raise IngestionError("translated source repository is not index-clean")

    policy = _translation_policy()
    upstream_repository = _repository_identity(source)
    corpus_id = stable_id(
        "corpus",
        {
            "upstream_repository": upstream_repository,
            "source_subtree": subtree,
            "translation_policy_hash": policy.policy_hash,
            "translated_tree": translated_tree,
        },
    )
    prepared = prepared_git_state(destination)
    draft_payload = {
        "schema_version": "docspectra.source_snapshot_identity.v1",
        "source_identity_id": stable_id(
            "source_identity",
            {
                "upstream_repository": upstream_repository,
                "upstream_commit": expected_commit,
                "source_subtree": subtree,
                "upstream_tree": upstream_tree,
                "translation_policy_hash": policy.policy_hash,
                "translated_commit": synthetic_commit,
                "translated_tree": translated_tree,
            },
        ),
        "upstream_repository": upstream_repository,
        "upstream_commit": expected_commit,
        "source_subtree": subtree,
        "upstream_tree": upstream_tree,
        "upstream_inventory": [
            entry.model_dump(mode="python") for entry in upstream_inventory
        ],
        "translation_policy": policy.model_dump(mode="python"),
        "translated_commit": synthetic_commit,
        "translated_tree": translated_tree,
        "translated_inventory": [
            entry.model_dump(mode="python") for entry in translated_inventory
        ],
        "prepared_head_commit": prepared["head_commit"],
        "prepared_head_tree": prepared["head_tree"],
        "prepared_index_tree": prepared["index_tree"],
        "prepared_index_inventory": [
            entry.model_dump(mode="python")
            for entry in prepared["index_inventory"]
        ],
        "prepared_worktree_inventory": [
            entry.model_dump(mode="python")
            for entry in prepared["worktree_inventory"]
        ],
        "prepared_worktree_hash": prepared["worktree_hash"],
        "source_git_dag": None,
        "source_git_dag_manifest_hash": None,
        "corpus_id": corpus_id,
        "captured_at": observation_time,
        "manifest_hash": "0" * 64,
        "metadata": {
            "entry_count": len(upstream_inventory),
        },
    }
    draft = SourceSnapshotIdentity.model_validate(draft_payload)
    source_git_dag = compile_source_git_dag(draft)
    identity_payload = {
        **draft_payload,
        "schema_version": SOURCE_IDENTITY_V2,
        "source_git_dag": source_git_dag.model_dump(mode="json"),
        "source_git_dag_manifest_hash": source_git_dag.manifest_hash,
    }
    identity = SourceSnapshotIdentity.model_validate(
        finalize_manifest(identity_payload)
    )
    validate_manifest_hash(identity)
    validate_prepared_source(destination, identity)
    write_json(identity_target, identity)
    if capture_checkpoint is not None:
        capture_checkpoint("before_final_verification")
    _require_unchanged(source, subtree, initial)
    return identity


def verify_materialized_source(
    source_repository: str | Path,
    identity: SourceSnapshotIdentity,
) -> bool:
    """Verify the translated Git tree, exact inventory, and identity hash."""

    validate_manifest_hash(identity)
    try:
        return validate_prepared_source(source_repository, identity)
    except ValueError as error:
        raise IngestionError(str(error)) from error
