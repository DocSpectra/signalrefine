"""End-to-end deterministic Markdown ingestion and artifact writing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docspectra_capstone.artifacts import (
    finalize_manifest,
    sha256_file,
    sha256_json,
    sha256_jsonl,
    stable_id,
    validate_manifest_hash,
    write_json,
    write_jsonl,
)
from docspectra_capstone.contracts import (
    AuditEvent,
    CorpusSnapshot,
    DocEdge,
    DocNode,
    FileInventoryEntry,
    IngestionWarning,
    RunStatus,
    SourceSnapshotIdentity,
    TextUnit,
    TraceEvent,
)
from docspectra_capstone.derivation import compile_corpus_derivation

from .discovery import (
    DEFAULT_EXCLUDED_DIRECTORIES,
    MARKDOWN_SUFFIXES,
    discover_markdown_files,
)
from .links import build_hierarchy_edges, build_markdown_edges
from .markdown import LinkOccurrence, parse_markdown_page
from .source import (
    IngestionError,
    ResolvedSource,
    assert_source_unchanged,
    resolve_source,
    resolve_head_tree,
)
from .source_identity import verify_materialized_source

INGESTION_VERSION = "markdown-ingestion-v1"
PARSER_VERSION = "conservative-markdown-blocks-v1"
SNAPSHOT_SCHEMA_VERSION = "docspectra.corpus_snapshot.v1"
SCIENTIFIC_ARTIFACTS = (
    "doc_nodes.jsonl",
    "doc_edges.jsonl",
    "text_units.jsonl",
    "ingestion_warnings.jsonl",
)
OBSERVABILITY_ARTIFACTS = ("audit_log.jsonl", "trace_events.jsonl")


@dataclass(frozen=True)
class IngestionResult:
    """Summary and typed records produced by one ingestion run."""

    snapshot: CorpusSnapshot
    nodes: list[DocNode]
    edges: list[DocEdge]
    text_units: list[TextUnit]
    warnings: list[IngestionWarning]
    output_dir: Path


def validate_snapshot_artifacts(
    snapshot: CorpusSnapshot, output_dir: str | Path
) -> bool:
    """Verify the snapshot self-hash and every declared JSONL artifact."""

    validate_manifest_hash(snapshot)
    root = Path(output_dir)
    for name, expected_hash in snapshot.artifact_hashes.items():
        path = root / name
        if not path.is_file():
            raise IngestionError(f"snapshot artifact is missing: {name}")
        actual_hash = sha256_jsonl(path)
        if actual_hash != expected_hash:
            raise IngestionError(f"snapshot artifact hash mismatch: {name}")
    return True


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _semantic_descriptor_payload(
    source: ResolvedSource, *, corpus_id: str
) -> dict[str, object]:
    descriptor = source.descriptor
    return {
        "corpus_id": corpus_id,
        "source_type": descriptor.source_type.value,
        "repo_url": descriptor.repo_url,
        "requested_ref": descriptor.requested_ref,
        "resolved_commit": descriptor.resolved_commit,
        "docs_root": descriptor.docs_root,
        "include_globs": descriptor.include_globs,
        "exclude_globs": descriptor.exclude_globs,
        "require_clean_worktree": descriptor.require_clean_worktree,
    }


def _derive_corpus_id(source: ResolvedSource) -> str:
    descriptor = source.descriptor
    if descriptor.corpus_id:
        return descriptor.corpus_id
    repository_identity: object = descriptor.repo_url or {
        "root_commits": descriptor.metadata.get("root_commits", [])
    }
    return stable_id(
        "corpus",
        {
            "repository_identity": repository_identity,
            "docs_root": descriptor.docs_root,
        },
    )


def _inventory(
    source: ResolvedSource, files: list[Path], *, corpus_id: str
) -> list[FileInventoryEntry]:
    entries = []
    for path in files:
        relative_path = path.relative_to(source.docs_root_path).as_posix()
        entries.append(
            FileInventoryEntry(
                path=relative_path,
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
                document_id=stable_id(
                    "node",
                    {
                        "corpus_id": corpus_id,
                        "type": "page",
                        "path": relative_path,
                    },
                ),
            )
        )
    return entries


def _observability(
    *,
    snapshot_id: str,
    created_at: datetime,
    docs_root: str,
    counts: dict[str, int],
) -> tuple[list[AuditEvent], list[TraceEvent]]:
    trace_id = stable_id("trace", {"snapshot_id": snapshot_id})
    session_id = stable_id("session", {"snapshot_id": snapshot_id})
    audit = AuditEvent(
        audit_event_id=stable_id(
            "audit",
            {
                "snapshot_id": snapshot_id,
                "action": "ingest_markdown",
            },
        ),
        session_id=session_id,
        trace_id=trace_id,
        actor="deterministic_ingestor",
        action="ingest_markdown",
        resource=docs_root,
        result="completed",
        timestamp=created_at,
        metadata={
            "snapshot_id": snapshot_id,
            "artifacts": [
                *SCIENTIFIC_ARTIFACTS,
                *OBSERVABILITY_ARTIFACTS,
                "corpus_snapshot.json",
            ],
        },
    )
    names = [
        "ingestion.start",
        "ingestion.resolve_source",
        "ingestion.discover_files",
        "ingestion.parse_markdown",
        "ingestion.extract_links",
        "ingestion.build_hierarchy",
        "ingestion.hash_artifacts",
        "ingestion.write_artifacts",
        "ingestion.complete",
    ]
    root_span_id = stable_id(
        "span", {"snapshot_id": snapshot_id, "name": "ingestion.start"}
    )
    events = []
    for name in names:
        span_id = stable_id(
            "span", {"snapshot_id": snapshot_id, "name": name}
        )
        events.append(
            TraceEvent(
                trace_event_id=stable_id(
                    "trace_event",
                    {"trace_id": trace_id, "name": name},
                ),
                trace_id=trace_id,
                parent_span_id=None if name == "ingestion.start" else root_span_id,
                span_id=span_id,
                name=name,
                event_type="span",
                started_at=created_at,
                ended_at=created_at,
                status=RunStatus.COMPLETED,
                attributes={
                    "snapshot_id": snapshot_id,
                    "docs_root": docs_root,
                    **counts,
                },
            )
        )
    return [audit], events


def ingest_markdown(
    *,
    repo_path: str | Path,
    docs_root: str,
    output_dir: str | Path,
    corpus_id: str | None = None,
    repo_url: str | None = None,
    requested_ref: str | None = None,
    include_globs: list[str] | None = None,
    exclude_globs: list[str] | None = None,
    require_clean_worktree: bool = True,
    created_at: datetime | None = None,
    source_identity: SourceSnapshotIdentity | None = None,
) -> IngestionResult:
    """Ingest one clean local Git worktree without changing its source."""

    observation_time = created_at or datetime.now(UTC).replace(microsecond=0)
    if observation_time.tzinfo is None:
        raise IngestionError("created_at must include a timezone")
    source = resolve_source(
        repo_path=repo_path,
        docs_root=docs_root,
        corpus_id=corpus_id,
        repo_url=repo_url,
        requested_ref=requested_ref,
        include_globs=include_globs,
        exclude_globs=exclude_globs,
        require_clean_worktree=require_clean_worktree,
    )
    observed_head_tree = resolve_head_tree(source)
    if source_identity is not None:
        verify_materialized_source(source.repo_root, source_identity)
        if corpus_id is not None and corpus_id != source_identity.corpus_id:
            raise IngestionError(
                "declared corpus_id does not match source identity"
            )
    destination = Path(output_dir).resolve()
    if _inside(destination, source.repo_root):
        raise IngestionError("output_dir must be outside the source repository")

    resolved_corpus_id = (
        source_identity.corpus_id
        if source_identity is not None
        else _derive_corpus_id(source)
    )
    files = discover_markdown_files(
        source.docs_root_path,
        include_globs=source.descriptor.include_globs,
        exclude_globs=source.descriptor.exclude_globs,
    )
    inventory = _inventory(source, files, corpus_id=resolved_corpus_id)
    source_descriptor_hash = sha256_json(
        _semantic_descriptor_payload(source, corpus_id=resolved_corpus_id)
    )
    ingestion_config_hash = sha256_json(
        {
            "docs_root": source.descriptor.docs_root,
            "include_globs": source.descriptor.include_globs,
            "exclude_globs": source.descriptor.exclude_globs,
            "require_clean_worktree": require_clean_worktree,
            "ingestion_version": INGESTION_VERSION,
            "parser_version": PARSER_VERSION,
        }
    )
    content_hash = sha256_json(
        {"files": [entry.model_dump(mode="json") for entry in inventory]}
    )
    snapshot_id = stable_id(
        "snapshot",
        {
            "corpus_id": resolved_corpus_id,
            "resolved_commit": source.head_commit,
            "source_descriptor_hash": source_descriptor_hash,
            "ingestion_config_hash": ingestion_config_hash,
            "ingestion_version": INGESTION_VERSION,
            "content_hash": content_hash,
            "source_identity_id": (
                source_identity.source_identity_id
                if source_identity is not None
                else None
            ),
        },
    )

    pages: list[DocNode] = []
    sections: list[DocNode] = []
    text_units: list[TextUnit] = []
    link_occurrences: list[LinkOccurrence] = []
    warnings: list[IngestionWarning] = []
    for path in files:
        relative_path = path.relative_to(source.docs_root_path).as_posix()
        parsed = parse_markdown_page(
            path,
            relative_path=relative_path,
            corpus_id=resolved_corpus_id,
        )
        pages.append(parsed.page)
        sections.extend(parsed.sections)
        text_units.extend(parsed.text_units)
        link_occurrences.extend(parsed.links)
        warnings.extend(parsed.warnings)

    pages.sort(key=lambda node: node.path)
    sections.sort(
        key=lambda node: (
            node.path,
            int(node.metadata.get("start_line", 0)),
            int(node.metadata.get("occurrence", 0)),
        )
    )
    nodes = [*pages, *sections]
    text_units.sort(
        key=lambda unit: (
            unit.path,
            unit.start_line or 0,
            unit.unit_type.value,
            int(unit.metadata.get("occurrence", 0)),
        )
    )
    markdown_edges, link_warnings = build_markdown_edges(
        corpus_id=resolved_corpus_id,
        pages=pages,
        sections=sections,
        occurrences=link_occurrences,
    )
    hierarchy_edges = build_hierarchy_edges(
        corpus_id=resolved_corpus_id, sections=sections
    )
    markdown_edges.sort(
        key=lambda edge: (
            edge.source_path,
            int(edge.metadata.get("source_line", 0)),
            int(edge.metadata.get("occurrence", 0)),
        )
    )
    hierarchy_edges.sort(
        key=lambda edge: (edge.source_node_id, edge.target_node_id or "")
    )
    edges: list[DocEdge] = [*markdown_edges, *hierarchy_edges]
    warnings.extend(link_warnings)
    warnings.sort(
        key=lambda warning: (
            warning.path,
            warning.line or 0,
            warning.code.value,
            warning.occurrence,
        )
    )

    destination.mkdir(parents=True, exist_ok=True)
    artifact_records = {
        "doc_nodes.jsonl": nodes,
        "doc_edges.jsonl": edges,
        "text_units.jsonl": text_units,
        "ingestion_warnings.jsonl": warnings,
    }
    for name, records in artifact_records.items():
        write_jsonl(destination / name, records)
    if source_identity is not None:
        write_json(destination / "source_identity.json", source_identity)

    counts = {
        "file_count": len(files),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "text_unit_count": len(text_units),
        "warning_count": len(warnings),
    }
    audit, traces = _observability(
        snapshot_id=snapshot_id,
        created_at=observation_time,
        docs_root=source.descriptor.docs_root,
        counts=counts,
    )
    write_jsonl(destination / "audit_log.jsonl", audit)
    write_jsonl(destination / "trace_events.jsonl", traces)

    artifact_hashes = {
        name: sha256_jsonl(destination / name)
        for name in (*SCIENTIFIC_ARTIFACTS, *OBSERVABILITY_ARTIFACTS)
    }
    snapshot_payload = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "corpus_id": resolved_corpus_id,
        "snapshot_id": snapshot_id,
        "repo_path": str(source.repo_root),
        "repo_url": source.descriptor.repo_url,
        "git_commit": source.head_commit,
        "source_identity_id": (
            source_identity.source_identity_id
            if source_identity is not None
            else None
        ),
        "source_identity_manifest_hash": (
            source_identity.manifest_hash
            if source_identity is not None
            else None
        ),
        "source_git_dag_manifest_hash": (
            source_identity.source_git_dag_manifest_hash
            if source_identity is not None
            else None
        ),
        "upstream_source_commit": (
            source_identity.upstream_commit
            if source_identity is not None
            else None
        ),
        "upstream_source_tree": (
            source_identity.upstream_tree
            if source_identity is not None
            else None
        ),
        "translated_execution_commit": (
            source_identity.translated_commit
            if source_identity is not None
            else source.head_commit
        ),
        "translated_execution_tree": (
            source_identity.translated_tree
            if source_identity is not None
            else observed_head_tree
        ),
        "prepared_baseline_commit": (
            source_identity.prepared_head_commit
            if source_identity is not None
            else None
        ),
        "prepared_baseline_tree": (
            source_identity.prepared_head_tree
            if source_identity is not None
            else None
        ),
        "upstream_commit": (
            source_identity.upstream_commit
            if source_identity is not None
            else None
        ),
        "upstream_tree": (
            source_identity.upstream_tree
            if source_identity is not None
            else None
        ),
        "translated_tree": (
            source_identity.translated_tree
            if source_identity is not None
            else None
        ),
        "translation_policy_hash": (
            source_identity.translation_policy.policy_hash
            if source_identity is not None
            else None
        ),
        "docs_root": source.descriptor.docs_root,
        "created_at": observation_time,
        "ingestion_version": INGESTION_VERSION,
        "source_descriptor_hash": source_descriptor_hash,
        "ingestion_config_hash": ingestion_config_hash,
        "content_hash": content_hash,
        "file_inventory": [
            entry.model_dump(mode="json") for entry in inventory
        ],
        "artifact_hashes": artifact_hashes,
        "manifest_hash": "0" * 64,
        "metadata": {
            "branch": source.branch,
            "parser_version": PARSER_VERSION,
            "supported_suffixes": sorted(MARKDOWN_SUFFIXES),
            "default_excluded_directories": sorted(
                DEFAULT_EXCLUDED_DIRECTORIES
            ),
            **counts,
        },
    }
    finalized = finalize_manifest(snapshot_payload)
    snapshot = CorpusSnapshot.model_validate(finalized)
    validate_manifest_hash(snapshot)
    write_json(destination / "corpus_snapshot.json", snapshot)
    validate_snapshot_artifacts(snapshot, destination)
    compile_corpus_derivation(
        snapshot=snapshot,
        source_identity=source_identity,
        output_dir=destination,
    )
    assert_source_unchanged(source)
    return IngestionResult(
        snapshot=snapshot,
        nodes=nodes,
        edges=edges,
        text_units=text_units,
        warnings=warnings,
        output_dir=destination,
    )
