"""Typed contracts for deterministic local-Git Markdown ingestion."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import PurePosixPath

from pydantic import Field, JsonValue, model_serializer, model_validator

from .base import ContractModel


class SourceType(str, Enum):
    """Supported ingestion source types."""

    LOCAL_GIT = "local_git"


class GitEntryType(str, Enum):
    """Git object kinds accepted at the source reconstruction boundary."""

    BLOB = "blob"
    SYMLINK = "symlink"


class TranslationPolicyId(str, Enum):
    """Versioned source-to-snapshot byte translation policies."""

    GIT_WORKTREE_CRLF_V1 = "git_worktree_crlf_v1"


class GitTreeEntry(ContractModel):
    """One exact path/blob/mode entry in an upstream or translated tree."""

    path: str
    mode: str = Field(pattern=r"^(100644|100755|120000)$")
    entry_type: GitEntryType
    git_object_id: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_path_and_type(self) -> "GitTreeEntry":
        path = PurePosixPath(self.path)
        if (
            not self.path
            or "\\" in self.path
            or path.is_absolute()
            or ".." in path.parts
        ):
            raise ValueError("tree entry path must be a contained POSIX path")
        if (self.mode == "120000") != (
            self.entry_type is GitEntryType.SYMLINK
        ):
            raise ValueError("symlink entry type must match mode 120000")
        return self


class SourceTranslationPolicy(ContractModel):
    """Explicit, content-addressed policy for source byte translation."""

    schema_version: str = "docspectra.source_translation_policy.v1"
    policy_id: TranslationPolicyId
    policy_version: str
    core_autocrlf: bool
    core_eol: str
    tracked_entries_only: bool
    preserve_git_modes: bool
    reject_submodules: bool
    reject_external_filters: bool
    reject_working_tree_encoding: bool
    reject_ident_expansion: bool
    policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class SourceSnapshotIdentity(ContractModel):
    """Stable upstream-to-translated source identity and complete inventories."""

    schema_version: str = "docspectra.source_snapshot_identity.v1"
    source_identity_id: str
    upstream_repository: str
    upstream_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    source_subtree: str
    upstream_tree: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    upstream_inventory: list[GitTreeEntry]
    translation_policy: SourceTranslationPolicy
    translated_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_tree: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    translated_inventory: list[GitTreeEntry]
    prepared_head_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    prepared_head_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    prepared_index_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    prepared_index_inventory: list[GitTreeEntry] | None = None
    prepared_worktree_inventory: list[GitTreeEntry] | None = None
    prepared_worktree_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    source_git_dag: dict[str, JsonValue] | None = None
    source_git_dag_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    corpus_id: str
    captured_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_inventories(self) -> "SourceSnapshotIdentity":
        upstream_paths = [entry.path for entry in self.upstream_inventory]
        translated_paths = [entry.path for entry in self.translated_inventory]
        if upstream_paths != sorted(upstream_paths) or len(upstream_paths) != len(
            set(upstream_paths)
        ):
            raise ValueError("upstream inventory must be path-sorted and unique")
        if translated_paths != upstream_paths:
            raise ValueError(
                "translated inventory paths must exactly match upstream paths"
            )
        if any(
            source.mode != translated.mode
            for source, translated in zip(
                self.upstream_inventory, self.translated_inventory, strict=True
            )
        ):
            raise ValueError("translation must preserve every Git mode")
        if self.schema_version == "docspectra.source_snapshot_identity.v2":
            required = {
                "translated_commit": self.translated_commit,
                "prepared_head_commit": self.prepared_head_commit,
                "prepared_head_tree": self.prepared_head_tree,
                "prepared_index_tree": self.prepared_index_tree,
                "prepared_index_inventory": self.prepared_index_inventory,
                "prepared_worktree_inventory": self.prepared_worktree_inventory,
                "prepared_worktree_hash": self.prepared_worktree_hash,
                "source_git_dag": self.source_git_dag,
                "source_git_dag_manifest_hash": (
                    self.source_git_dag_manifest_hash
                ),
            }
            absent = sorted(name for name, value in required.items() if value is None)
            if absent:
                raise ValueError(
                    "source identity v2 requires complete Git proof: "
                    + ", ".join(absent)
                )
            if (
                self.prepared_head_commit != self.translated_commit
                or self.prepared_head_tree != self.translated_tree
                or self.prepared_index_tree != self.translated_tree
            ):
                raise ValueError(
                    "prepared HEAD/tree/index must bind the translated snapshot"
                )
            if self.prepared_index_inventory != self.translated_inventory:
                raise ValueError(
                    "prepared stage-0 inventory must match translated inventory"
                )
            if self.prepared_worktree_inventory != self.prepared_index_inventory:
                raise ValueError(
                    "prepared worktree inventory must match stage-0 inventory"
                )
        return self

    @model_serializer(mode="wrap")
    def serialize_with_legacy_compatibility(self, handler: object) -> object:
        data = handler(self)  # type: ignore[operator]
        if (
            self.schema_version == "docspectra.source_snapshot_identity.v1"
            and self.translated_commit is None
        ):
            for field_name in (
                "translated_commit",
                "prepared_head_commit",
                "prepared_head_tree",
                "prepared_index_tree",
                "prepared_index_inventory",
                "prepared_worktree_inventory",
                "prepared_worktree_hash",
                "source_git_dag",
                "source_git_dag_manifest_hash",
            ):
                data.pop(field_name, None)
        return data


class WarningCode(str, Enum):
    """Stable warning categories emitted by the Markdown ingestor."""

    AMBIGUOUS_LINK = "ambiguous_link"
    FRONT_MATTER_UNTERMINATED = "front_matter_unterminated"
    HEADING_LEVEL_JUMP = "heading_level_jump"
    MALFORMED_REFERENCE_DEFINITION = "malformed_reference_definition"
    MISSING_HEADING = "missing_heading"
    MISSING_REFERENCE_DEFINITION = "missing_reference_definition"
    RAW_HTML_LINK = "raw_html_link"
    UNRESOLVED_LINK = "unresolved_link"


class CorpusSourceDescriptor(ContractModel):
    """Resolved, non-mutating boundary for one local Git source."""

    corpus_id: str | None = None
    source_type: SourceType = SourceType.LOCAL_GIT
    repo_path: str
    repo_url: str | None = None
    requested_ref: str | None = None
    resolved_commit: str
    docs_root: str
    include_globs: list[str] = Field(default_factory=lambda: ["**/*"])
    exclude_globs: list[str] = Field(default_factory=list)
    require_clean_worktree: bool = True

    @model_validator(mode="after")
    def validate_selection(self) -> "CorpusSourceDescriptor":
        if not self.include_globs or any(not value for value in self.include_globs):
            raise ValueError("include_globs must contain non-empty patterns")
        if any(not value for value in self.exclude_globs):
            raise ValueError("exclude_globs must contain non-empty patterns")
        return self


class FileInventoryEntry(ContractModel):
    """One selected Markdown file and its scientific identity."""

    path: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_id: str

    @model_validator(mode="after")
    def validate_path(self) -> "FileInventoryEntry":
        path = PurePosixPath(self.path)
        if (
            not self.path
            or "\\" in self.path
            or path.is_absolute()
            or ".." in path.parts
        ):
            raise ValueError("inventory path must be a contained POSIX path")
        return self


class IngestionWarning(ContractModel):
    """A stable non-fatal ingestion diagnostic."""

    warning_id: str
    corpus_id: str
    path: str
    line: int | None = Field(default=None, ge=1)
    code: WarningCode
    message: str
    raw_value: str | None = None
    occurrence: int = Field(default=1, ge=1)
