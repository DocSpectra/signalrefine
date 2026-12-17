"""Canonical source/Git identity compiler and fail-closed validator.

This module is the PRE-S019e-2 production consumer of ``identity.py``.  It
does not define a second ontology: every comparison and cross-representation
relationship is compiled through the PRE-S019e-1 references and edges.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from docspectra_capstone.artifacts import (
    canonical_json_bytes,
    finalize_manifest,
    sha256_json,
)
from docspectra_capstone.contracts.ingestion import (
    GitEntryType,
    GitTreeEntry,
    SourceSnapshotIdentity,
)
from docspectra_capstone.identity import (
    IdentifierAlgorithm,
    IdentityDag,
    IdentityFailureCode,
    IdentityReference,
    IdentityRole,
    IdentityValidationError,
    compile_identity_dag,
    make_identity_reference,
    make_transformation_edge,
    require_derivation,
    require_identity_equal,
    validate_identity_dag,
)


SOURCE_IDENTITY_V2 = "docspectra.source_snapshot_identity.v2"


def upgrade_verified_legacy_source_identity(
    repository: str | Path,
    legacy: SourceSnapshotIdentity,
) -> SourceSnapshotIdentity:
    """Reconstruct PRE-S019e-2 proof only from a verified legacy artifact.

    This is intentionally strict: the retained translated commit is treated as
    a claim until its exact HEAD/tree/index/worktree representations have been
    observed and matched.  No object identifier is synthesized.
    """

    if legacy.schema_version != "docspectra.source_snapshot_identity.v1":
        raise IdentityValidationError(
            IdentityFailureCode.ROLE_MISMATCH,
            "only the retained v1 source identity can be reconstructed",
        )
    legacy_payload = legacy.model_dump(
        mode="json",
        exclude={
            "manifest_hash",
            "translated_commit",
            "prepared_head_commit",
            "prepared_head_tree",
            "prepared_index_tree",
            "prepared_index_inventory",
            "prepared_worktree_inventory",
            "prepared_worktree_hash",
            "source_git_dag",
            "source_git_dag_manifest_hash",
        },
    )
    if sha256_json(legacy_payload) != legacy.manifest_hash:
        raise IdentityValidationError(
            IdentityFailureCode.SELF_HASH,
            "legacy source identity manifest hash does not match",
        )
    translated_commit = legacy.metadata.get("synthetic_commit")
    if not isinstance(translated_commit, str):
        raise IdentityValidationError(
            IdentityFailureCode.PROOF_MISSING,
            "legacy source identity lacks its retained synthetic commit",
        )
    observed = prepared_git_state(repository)
    if observed["status"]:
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            "retained prepared source is not clean",
        )
    if (
        observed["head_commit"] != translated_commit
        or observed["head_tree"] != legacy.translated_tree
        or observed["index_tree"] != legacy.translated_tree
        or observed["index_inventory"] != legacy.translated_inventory
        or observed["worktree_inventory"] != legacy.translated_inventory
    ):
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            "legacy proof does not match exact retained Git representations",
        )
    payload = legacy.model_dump(
        mode="json",
        exclude={
            "schema_version",
            "manifest_hash",
            "metadata",
            "translated_commit",
            "prepared_head_commit",
            "prepared_head_tree",
            "prepared_index_tree",
            "prepared_index_inventory",
            "prepared_worktree_inventory",
            "prepared_worktree_hash",
            "source_git_dag",
            "source_git_dag_manifest_hash",
        },
    )
    draft = SourceSnapshotIdentity.model_validate_json(
        canonical_json_bytes(
            {
                **payload,
                "schema_version": "docspectra.source_snapshot_identity.v1",
                "translated_commit": translated_commit,
                "prepared_head_commit": observed["head_commit"],
                "prepared_head_tree": observed["head_tree"],
                "prepared_index_tree": observed["index_tree"],
                "prepared_index_inventory": observed["index_inventory"],
                "prepared_worktree_inventory": observed["worktree_inventory"],
                "prepared_worktree_hash": observed["worktree_hash"],
                "metadata": {
                    "entry_count": len(legacy.translated_inventory),
                    "reconstructed_from_manifest_hash": legacy.manifest_hash,
                },
                "manifest_hash": "0" * 64,
            }
        )
    )
    dag = compile_source_git_dag(draft)
    finalized = finalize_manifest(
        {
            **draft.model_dump(
                mode="json",
                exclude={
                    "manifest_hash",
                    "source_git_dag",
                    "source_git_dag_manifest_hash",
                },
            ),
            "schema_version": SOURCE_IDENTITY_V2,
            "source_git_dag": dag.model_dump(mode="json"),
            "source_git_dag_manifest_hash": dag.manifest_hash,
        }
    )
    reconstructed = SourceSnapshotIdentity.model_validate_json(
        canonical_json_bytes(finalized)
    )
    validate_prepared_source(repository, reconstructed)
    return reconstructed


def _inventory_hash(entries: list[GitTreeEntry]) -> str:
    return sha256_json(
        [entry.model_dump(mode="json") for entry in entries]
    )


def _source_nodes(
    identity: SourceSnapshotIdentity,
) -> dict[IdentityRole, IdentityReference]:
    if (
        identity.translated_commit is None
        or identity.prepared_index_tree is None
        or identity.prepared_worktree_hash is None
    ):
        raise IdentityValidationError(
            IdentityFailureCode.PROOF_MISSING,
            "source identity lacks translated commit/index/worktree proof",
        )
    return {
        IdentityRole.UPSTREAM_REPOSITORY: make_identity_reference(
            IdentityRole.UPSTREAM_REPOSITORY,
            identity.upstream_repository,
        ),
        IdentityRole.UPSTREAM_SOURCE_COMMIT: make_identity_reference(
            IdentityRole.UPSTREAM_SOURCE_COMMIT,
            identity.upstream_commit,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.UPSTREAM_SOURCE_TREE: make_identity_reference(
            IdentityRole.UPSTREAM_SOURCE_TREE,
            identity.upstream_tree,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.TRANSLATED_SNAPSHOT_COMMIT: make_identity_reference(
            IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
            identity.translated_commit,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.TRANSLATED_SNAPSHOT_TREE: make_identity_reference(
            IdentityRole.TRANSLATED_SNAPSHOT_TREE,
            identity.translated_tree,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.PREPARED_GIT_INDEX: make_identity_reference(
            IdentityRole.PREPARED_GIT_INDEX,
            identity.prepared_index_tree,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.PREPARED_WORKTREE: make_identity_reference(
            IdentityRole.PREPARED_WORKTREE,
            identity.prepared_worktree_hash,
            IdentifierAlgorithm.SHA256,
        ),
    }


def compile_source_git_dag(identity: SourceSnapshotIdentity) -> IdentityDag:
    """Compile the canonical upstream-to-prepared source proof."""

    if (
        identity.prepared_index_inventory is None
        or identity.prepared_worktree_inventory is None
    ):
        raise IdentityValidationError(
            IdentityFailureCode.PROOF_MISSING,
            "source identity lacks prepared inventories",
        )
    nodes = _source_nodes(identity)
    edges = [
        make_transformation_edge(
            policy_id="capture-upstream-git-v1",
            policy_version="1.0.0",
            inputs=[nodes[IdentityRole.UPSTREAM_REPOSITORY]],
            outputs=[
                nodes[IdentityRole.UPSTREAM_SOURCE_COMMIT],
                nodes[IdentityRole.UPSTREAM_SOURCE_TREE],
            ],
            parameters={
                "source_subtree": identity.source_subtree,
                "upstream_inventory_hash": _inventory_hash(
                    identity.upstream_inventory
                ),
            },
        ),
        make_transformation_edge(
            policy_id="git-worktree-crlf-v1",
            policy_version=identity.translation_policy.policy_version,
            inputs=[
                nodes[IdentityRole.UPSTREAM_SOURCE_COMMIT],
                nodes[IdentityRole.UPSTREAM_SOURCE_TREE],
            ],
            outputs=[
                nodes[IdentityRole.TRANSLATED_SNAPSHOT_COMMIT],
                nodes[IdentityRole.TRANSLATED_SNAPSHOT_TREE],
            ],
            parameters={
                "translation_policy_hash": (
                    identity.translation_policy.policy_hash
                ),
                "upstream_inventory_hash": _inventory_hash(
                    identity.upstream_inventory
                ),
                "translated_inventory_hash": _inventory_hash(
                    identity.translated_inventory
                ),
            },
        ),
        make_transformation_edge(
            policy_id="prepare-git-index-v1",
            policy_version="1.0.0",
            inputs=[
                nodes[IdentityRole.TRANSLATED_SNAPSHOT_COMMIT],
                nodes[IdentityRole.TRANSLATED_SNAPSHOT_TREE],
            ],
            outputs=[nodes[IdentityRole.PREPARED_GIT_INDEX]],
            parameters={
                "prepared_head_commit": identity.prepared_head_commit or "",
                "prepared_head_tree": identity.prepared_head_tree or "",
                "stage0_inventory_hash": _inventory_hash(
                    identity.prepared_index_inventory
                ),
            },
        ),
        make_transformation_edge(
            policy_id="materialize-worktree-v1",
            policy_version="1.0.0",
            inputs=[nodes[IdentityRole.PREPARED_GIT_INDEX]],
            outputs=[nodes[IdentityRole.PREPARED_WORKTREE]],
            parameters={
                "worktree_inventory_hash": _inventory_hash(
                    identity.prepared_worktree_inventory
                ),
            },
        ),
    ]
    return compile_identity_dag(nodes.values(), edges)


def require_complete_source_git_proof(
    identity: SourceSnapshotIdentity,
) -> IdentityDag:
    """Validate and return the exact stored canonical source proof."""

    if identity.schema_version != SOURCE_IDENTITY_V2:
        raise IdentityValidationError(
            IdentityFailureCode.PROOF_MISSING,
            "legacy source identity has no complete PRE-S019e-2 proof",
        )
    if (
        identity.source_git_dag is None
        or identity.source_git_dag_manifest_hash is None
    ):
        raise IdentityValidationError(
            IdentityFailureCode.PROOF_MISSING,
            "source identity does not contain a typed transformation DAG",
        )
    validate_identity_dag(identity.source_git_dag)
    stored = IdentityDag.model_validate_json(
        canonical_json_bytes(identity.source_git_dag)
    )
    expected = compile_source_git_dag(identity)
    if (
        stored.manifest_hash != identity.source_git_dag_manifest_hash
        or stored != expected
    ):
        raise IdentityValidationError(
            IdentityFailureCode.SELF_HASH,
            "stored source/Git proof differs from canonical compilation",
        )
    return stored


def validate_source_git_bindings(
    identity: SourceSnapshotIdentity,
    *,
    upstream_commit: str | None = None,
    upstream_tree: str | None = None,
    translated_commit: str | None = None,
    translated_tree: str | None = None,
    prepared_commit: str | None = None,
    prepared_tree: str | None = None,
    source_git_dag_manifest_hash: str | None = None,
) -> bool:
    """Validate role-correct consumer values against one compiled proof."""

    dag = require_complete_source_git_proof(identity)
    nodes = _source_nodes(identity)

    def equal(
        role: IdentityRole,
        value: str | None,
        algorithm: IdentifierAlgorithm,
    ) -> None:
        if value is not None:
            require_identity_equal(
                nodes[role],
                make_identity_reference(role, value, algorithm),
            )

    equal(
        IdentityRole.UPSTREAM_SOURCE_COMMIT,
        upstream_commit,
        IdentifierAlgorithm.GIT_SHA1,
    )
    equal(
        IdentityRole.UPSTREAM_SOURCE_TREE,
        upstream_tree,
        IdentifierAlgorithm.GIT_SHA1,
    )
    equal(
        IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
        translated_commit,
        IdentifierAlgorithm.GIT_SHA1,
    )
    equal(
        IdentityRole.TRANSLATED_SNAPSHOT_TREE,
        translated_tree,
        IdentifierAlgorithm.GIT_SHA1,
    )
    equal(
        IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
        prepared_commit,
        IdentifierAlgorithm.GIT_SHA1,
    )
    equal(
        IdentityRole.TRANSLATED_SNAPSHOT_TREE,
        prepared_tree,
        IdentifierAlgorithm.GIT_SHA1,
    )
    if (
        source_git_dag_manifest_hash is not None
        and source_git_dag_manifest_hash != dag.manifest_hash
    ):
        raise IdentityValidationError(
            IdentityFailureCode.SELF_HASH,
            "consumer source/Git proof hash differs from source identity",
        )
    require_derivation(
        dag,
        nodes[IdentityRole.UPSTREAM_SOURCE_COMMIT],
        nodes[IdentityRole.TRANSLATED_SNAPSHOT_COMMIT],
    )
    require_derivation(
        dag,
        nodes[IdentityRole.TRANSLATED_SNAPSHOT_COMMIT],
        nodes[IdentityRole.PREPARED_WORKTREE],
    )
    return True


def compile_candidate_source_dag(
    identity: SourceSnapshotIdentity,
    *,
    condition_execution_id: str,
    candidate_identity: str,
    candidate_commit: str,
    candidate_tree: str,
    candidate_parent_commit: str,
) -> IdentityDag:
    """Extend the source proof with a typed candidate-reference edge."""

    source_dag = require_complete_source_git_proof(identity)
    source_nodes = _source_nodes(identity)
    condition = make_identity_reference(
        IdentityRole.CONDITION_EXECUTION,
        condition_execution_id,
    )
    candidate = make_identity_reference(
        IdentityRole.CANDIDATE,
        candidate_identity,
    )
    commit = make_identity_reference(
        IdentityRole.CANDIDATE_COMMIT,
        candidate_commit,
        IdentifierAlgorithm.GIT_SHA1,
    )
    tree = make_identity_reference(
        IdentityRole.CANDIDATE_TREE,
        candidate_tree,
        IdentifierAlgorithm.GIT_SHA1,
    )
    edge = make_transformation_edge(
        policy_id="build-candidate-v1",
        policy_version="1.0.0",
        inputs=[
            condition,
            source_nodes[IdentityRole.TRANSLATED_SNAPSHOT_COMMIT],
            source_nodes[IdentityRole.TRANSLATED_SNAPSHOT_TREE],
        ],
        outputs=[candidate, commit, tree],
        parameters={
            "candidate_parent_commit": candidate_parent_commit,
            "source_git_dag_manifest_hash": source_dag.manifest_hash,
        },
    )
    return compile_identity_dag(
        [*source_dag.nodes, condition, candidate, commit, tree],
        [*source_dag.edges, edge],
    )


def validate_candidate_source_bindings(
    identity: SourceSnapshotIdentity,
    *,
    repository: str | Path,
    condition_execution_id: str,
    candidate_identity: str,
    prepared_baseline_commit: str,
    prepared_baseline_tree: str,
    candidate_parent_commit: str,
    candidate_commit: str,
    candidate_tree: str,
    source_git_dag_manifest_hash: str,
    candidate_identity_dag: Mapping[str, Any],
    candidate_identity_dag_manifest_hash: str,
) -> bool:
    """Validate candidate reference, exact parent, and typed derivation."""

    validate_source_git_bindings(
        identity,
        prepared_commit=prepared_baseline_commit,
        prepared_tree=prepared_baseline_tree,
        source_git_dag_manifest_hash=source_git_dag_manifest_hash,
    )
    if candidate_parent_commit != prepared_baseline_commit:
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            "candidate parent is not the prepared translated baseline",
        )
    repo = Path(repository).resolve()
    observed_commit = _git_text(repo, "rev-parse", candidate_commit)
    observed_tree = _git_text(repo, "rev-parse", f"{candidate_commit}^{{tree}}")
    parents = _git_text(
        repo, "rev-list", "--parents", "-n", "1", candidate_commit
    ).split()
    unchanged_reference = candidate_commit == prepared_baseline_commit
    parent_matches = (
        unchanged_reference
        or (len(parents) == 2 and parents[1] == candidate_parent_commit)
    )
    if (
        observed_commit != candidate_commit
        or observed_tree != candidate_tree
        or not parent_matches
    ):
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            "candidate Git commit/tree/parent differs from declared reference",
        )
    return validate_candidate_source_proof(
        identity,
        condition_execution_id=condition_execution_id,
        candidate_identity=candidate_identity,
        prepared_baseline_commit=prepared_baseline_commit,
        prepared_baseline_tree=prepared_baseline_tree,
        candidate_parent_commit=candidate_parent_commit,
        candidate_commit=candidate_commit,
        candidate_tree=candidate_tree,
        source_git_dag_manifest_hash=source_git_dag_manifest_hash,
        candidate_identity_dag=candidate_identity_dag,
        candidate_identity_dag_manifest_hash=candidate_identity_dag_manifest_hash,
    )


def validate_candidate_source_proof(
    identity: SourceSnapshotIdentity,
    *,
    condition_execution_id: str,
    candidate_identity: str,
    prepared_baseline_commit: str,
    prepared_baseline_tree: str,
    candidate_parent_commit: str,
    candidate_commit: str,
    candidate_tree: str,
    source_git_dag_manifest_hash: str,
    candidate_identity_dag: Mapping[str, Any],
    candidate_identity_dag_manifest_hash: str,
) -> bool:
    """Validate a persisted candidate proof without re-opening its worktree."""

    validate_source_git_bindings(
        identity,
        prepared_commit=prepared_baseline_commit,
        prepared_tree=prepared_baseline_tree,
        source_git_dag_manifest_hash=source_git_dag_manifest_hash,
    )
    if candidate_parent_commit != prepared_baseline_commit:
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            "candidate parent is not the prepared translated baseline",
        )
    expected = compile_candidate_source_dag(
        identity,
        condition_execution_id=condition_execution_id,
        candidate_identity=candidate_identity,
        candidate_commit=candidate_commit,
        candidate_tree=candidate_tree,
        candidate_parent_commit=candidate_parent_commit,
    )
    validate_identity_dag(candidate_identity_dag)
    stored = IdentityDag.model_validate_json(
        canonical_json_bytes(candidate_identity_dag)
    )
    if (
        stored != expected
        or stored.manifest_hash != candidate_identity_dag_manifest_hash
    ):
        raise IdentityValidationError(
            IdentityFailureCode.SELF_HASH,
            "candidate source derivation differs from canonical compilation",
        )
    by_role = {node.role: node for node in stored.nodes}
    require_derivation(
        stored,
        by_role[IdentityRole.TRANSLATED_SNAPSHOT_COMMIT],
        by_role[IdentityRole.CANDIDATE_COMMIT],
    )
    return True


def _git_bytes(repo: Path, *arguments: str, input_bytes: bytes | None = None) -> bytes:
    try:
        completed = subprocess.run(
            [verification_git_executable(), "-C", str(repo), *arguments],
            input=input_bytes,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        raise IdentityValidationError(
            IdentityFailureCode.PROOF_MISSING,
            "Git executable is unavailable",
        ) from error
    if completed.returncode:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            detail or f"git {' '.join(arguments)} failed",
        )
    return completed.stdout


def _git_text(repo: Path, *arguments: str) -> str:
    return _git_bytes(repo, *arguments).decode("utf-8").strip()


def _blob_sha1(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def _index_inventory(repo: Path) -> list[GitTreeEntry]:
    raw = _git_bytes(repo, "ls-files", "--stage", "-z")
    rows: list[tuple[str, str, str]] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        header, separator, raw_path = record.partition(b"\t")
        if not separator:
            raise IdentityValidationError(
                IdentityFailureCode.PROOF_MISSING,
                "malformed stage-0 index entry",
            )
        try:
            mode, object_id, stage = header.decode("ascii").split(" ")
            path = raw_path.decode("utf-8")
        except (UnicodeDecodeError, ValueError) as error:
            raise IdentityValidationError(
                IdentityFailureCode.PROOF_MISSING,
                "prepared index paths must be UTF-8",
            ) from error
        if stage != "0" or mode not in {"100644", "100755", "120000"}:
            raise IdentityValidationError(
                IdentityFailureCode.PROOF_MISSING,
                f"unsupported prepared index entry {mode}/{stage}: {path}",
            )
        rows.append((path, mode, object_id))
    # S023: every indexed blob through one cat-file batch instead of one subprocess per entry.
    entries: list[GitTreeEntry] = []
    stream = _git_bytes(repo, "cat-file", "--batch",
                        input_bytes=b"".join(object_id.encode("ascii") + b"\n" for _p, _m, object_id in rows)) if rows else b""
    try:
        contents = parse_cat_file_batch(stream, [object_id for _p, _m, object_id in rows])
    except ValueError as error:
        raise IdentityValidationError(IdentityFailureCode.PROOF_MISSING, str(error)) from error
    for (path, mode, object_id), content in zip(rows, contents):
        entries.append(
            GitTreeEntry(
                path=path,
                mode=mode,
                entry_type=(
                    GitEntryType.SYMLINK
                    if mode == "120000"
                    else GitEntryType.BLOB
                ),
                git_object_id=object_id,
                size_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            )
        )
    entries.sort(key=lambda entry: entry.path)
    return entries


def _worktree_inventory(
    repo: Path, index_inventory: list[GitTreeEntry]
) -> list[GitTreeEntry]:
    entries: list[GitTreeEntry] = []
    for indexed in index_inventory:
        target = repo / Path(*PurePosixPath(indexed.path).parts)
        if indexed.entry_type is GitEntryType.SYMLINK:
            if not target.is_symlink():
                raise IdentityValidationError(
                    IdentityFailureCode.VALUE_MISMATCH,
                    f"prepared symlink is missing or replaced: {indexed.path}",
                )
            content = os.readlink(target).encode("utf-8")
        else:
            if not target.is_file() or target.is_symlink():
                raise IdentityValidationError(
                    IdentityFailureCode.VALUE_MISMATCH,
                    f"prepared worktree file is missing or replaced: {indexed.path}",
                )
            content = target.read_bytes()
        entries.append(
            GitTreeEntry(
                path=indexed.path,
                mode=indexed.mode,
                entry_type=indexed.entry_type,
                git_object_id=_blob_sha1(content),
                size_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            )
        )
    return entries


def prepared_git_state(
    repository: str | Path,
) -> dict[str, Any]:
    """Observe exact prepared HEAD, stage-0 index, and worktree state."""

    repo = Path(repository).resolve()
    status = _git_bytes(
        repo,
        "status",
        "--porcelain=v1",
        "-z",
        "--ignored",
        "--untracked-files=all",
    )
    index = _index_inventory(repo)
    worktree = _worktree_inventory(repo, index)
    return {
        "head_commit": _git_text(repo, "rev-parse", "HEAD"),
        "head_tree": _git_text(repo, "rev-parse", "HEAD^{tree}"),
        "index_tree": _git_text(repo, "write-tree"),
        "index_inventory": index,
        "worktree_inventory": worktree,
        "worktree_hash": _inventory_hash(worktree),
        "status": status,
    }


def validate_prepared_source(
    repository: str | Path,
    identity: SourceSnapshotIdentity,
    *,
    checkpoint: Callable[[str], None] | None = None,
) -> bool:
    """Atomically bracket and validate the prepared Git representations."""

    require_complete_source_git_proof(identity)
    initial = prepared_git_state(repository)
    if initial["status"]:
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            "prepared index/worktree is dirty, untracked, or ignored",
        )
    if checkpoint is not None:
        checkpoint("after_prepared_state_observation")
    expected = {
        "head_commit": identity.prepared_head_commit,
        "head_tree": identity.prepared_head_tree,
        "index_tree": identity.prepared_index_tree,
        "index_inventory": identity.prepared_index_inventory,
        "worktree_inventory": identity.prepared_worktree_inventory,
        "worktree_hash": identity.prepared_worktree_hash,
        "status": b"",
    }
    if initial != expected:
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            "prepared HEAD, stage-0 index, worktree bytes, modes, or inventory drifted",
        )
    if checkpoint is not None:
        checkpoint("before_prepared_state_recheck")
    final = prepared_git_state(repository)
    if final != initial:
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            "prepared Git state changed during proof validation",
        )
    return True
from docspectra_capstone.git_subprocess import parse_cat_file_batch, verification_git_executable
