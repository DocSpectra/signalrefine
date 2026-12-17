"""Persist the query-independent graph and deterministic metric families."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docspectra_capstone.artifacts import (
    finalize_manifest,
    read_json,
    read_jsonl,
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
    EdgeType,
    GraphProjectionEdge,
    GraphSnapshot,
    MetricRecord,
    MetricConfiguration,
    MetricWarning,
    MetricWarningCode,
    NodeType,
    RunStatus,
    SpectralDiagnostics,
    StructuralCondition,
    TextUnit,
    TextUnitType,
    TargetPathProvenance,
    TraceEvent,
)
from docspectra_capstone.contracts.core import (
    MetricFamily,
    MetricValueType,
    TargetType,
)
from docspectra_capstone.ingestion import validate_snapshot_artifacts
from docspectra_capstone.derivation import (
    compile_metric_derivation,
    metric_observation_id,
)
from docspectra_capstone.metrics.text_metrics import (
    evaluate_lightweight_metrics,
    evaluate_specificity_metrics,
    load_metric_configuration,
)
from docspectra_capstone.metrics.docstyle import evaluate_docstyle_metrics
from docspectra_capstone.metrics.link_diagnosis import LinkDiagnosisError, evaluate_link_diagnosis
from docspectra_capstone.metrics.structural_metrics import (
    STAGE3_METRICS,
    SpectralConformanceError,
    evaluate_stage2_directed_flow_metrics,
    evaluate_stage3_spectral_metrics,
)
from docspectra_capstone.metrics.provenance import (
    document_target_provenance,
    structural_target_provenance,
)

GRAPH_PROJECTION = "page_markdown_v1"
GRAPH_TRANSFORMATION_VERSION = "page-graph-projection-v1"
GRAPH_SNAPSHOT_SCHEMA_VERSION = "docspectra.graph_snapshot.v2"
METRIC_EVALUATOR_VERSION = "stage1-structural-v1"
REQUIRED_INPUT_ARTIFACTS = (
    "corpus_snapshot.json",
    "doc_nodes.jsonl",
    "doc_edges.jsonl",
    "text_units.jsonl",
)
PROJECTION_SOURCE_ARTIFACTS = ("doc_nodes.jsonl", "doc_edges.jsonl")
PROJECTION_CONFIG = {
    "edge_type": "markdown_link",
    "resolved": True,
    "external": False,
    "project_sections_to_pages": True,
    "remove_self_loops": True,
    "deduplicate_page_pairs": True,
    "node_order": "page_path_then_node_id",
    "edge_order": "source_page_node_id_then_target_page_node_id",
}
STAGE1_PAGE_METRICS = (
    "in_degree",
    "out_degree",
    "is_orphan",
    "is_sink",
    "is_source",
    "weak_component_id",
    "weak_component_size",
)


class MetricsError(ValueError):
    """Raised when deterministic metric inputs or artifacts are invalid."""


@dataclass(frozen=True)
class MetricEvaluationResult:
    """Typed records and paths produced by one query-independent evaluation."""

    graph_snapshot: GraphSnapshot
    metric_configuration: MetricConfiguration
    spectral_diagnostics: SpectralDiagnostics | None
    metrics: list[MetricRecord]
    warnings: list[MetricWarning]
    output_dir: Path


def _graph_content_payload(
    *,
    corpus_id: str,
    corpus_snapshot_id: str,
    source_artifact_hashes: dict[str, str],
    node_ids: list[str],
    page_targets: list[TargetPathProvenance],
    edges: list[GraphProjectionEdge],
) -> dict[str, object]:
    return {
        "corpus_id": corpus_id,
        "corpus_snapshot_id": corpus_snapshot_id,
        "transformation_version": GRAPH_TRANSFORMATION_VERSION,
        "projection": GRAPH_PROJECTION,
        "projection_config": PROJECTION_CONFIG,
        "source_artifact_hashes": source_artifact_hashes,
        "node_ids": node_ids,
        "page_targets": page_targets,
        "edges": [edge.model_dump(mode="json") for edge in edges],
    }


def build_page_markdown_projection(
    *,
    snapshot: CorpusSnapshot,
    nodes: list[DocNode],
    edges: list[DocEdge],
    source_artifact_hashes: dict[str, str],
    created_at: datetime,
) -> GraphSnapshot:
    """Build the canonical query-independent ``page_markdown_v1`` view."""

    if created_at.tzinfo is None:
        raise MetricsError("created_at must include a timezone")
    if any(node.corpus_id != snapshot.corpus_id for node in nodes):
        raise MetricsError("doc_nodes.jsonl contains a mismatched corpus_id")
    if any(edge.corpus_id != snapshot.corpus_id for edge in edges):
        raise MetricsError("doc_edges.jsonl contains a mismatched corpus_id")

    pages = sorted(
        (node for node in nodes if node.node_type == NodeType.PAGE),
        key=lambda node: (node.path, node.node_id),
    )
    if not pages:
        raise MetricsError("page_markdown_v1 requires at least one page node")
    page_by_path: dict[str, DocNode] = {}
    for page in pages:
        if page.path in page_by_path:
            raise MetricsError(f"duplicate page path in doc_nodes.jsonl: {page.path}")
        page_by_path[page.path] = page

    owner_by_node_id: dict[str, str] = {}
    for node in nodes:
        if node.node_id in owner_by_node_id:
            raise MetricsError(f"duplicate node_id in doc_nodes.jsonl: {node.node_id}")
        if node.node_type == NodeType.PAGE:
            owner_by_node_id[node.node_id] = node.node_id
            continue
        owner = page_by_path.get(node.path)
        if owner is None:
            raise MetricsError(
                f"section node has no owning page in doc_nodes.jsonl: {node.node_id}"
            )
        owner_by_node_id[node.node_id] = owner.node_id

    projected_pairs: set[tuple[str, str]] = set()
    for edge in edges:
        if (
            edge.edge_type != EdgeType.MARKDOWN_LINK
            or not edge.resolved
            or edge.external
        ):
            continue
        if edge.target_node_id is None:
            raise MetricsError(f"resolved Markdown edge has no target: {edge.edge_id}")
        try:
            source_page_id = owner_by_node_id[edge.source_node_id]
            target_page_id = owner_by_node_id[edge.target_node_id]
        except KeyError as error:
            raise MetricsError(
                f"Markdown edge references an unknown graph node: {edge.edge_id}"
            ) from error
        if source_page_id != target_page_id:
            projected_pairs.add((source_page_id, target_page_id))

    projected_edges = [
        GraphProjectionEdge(
            source_page_node_id=source,
            target_page_node_id=target,
        )
        for source, target in sorted(projected_pairs)
    ]
    node_ids = [page.node_id for page in pages]
    page_targets = [
        document_target_provenance(
            target_type=TargetType.PAGE,
            target_id=page.node_id,
            path=page.path,
            corpus_snapshot_id=snapshot.snapshot_id,
            source_artifact_name="doc_nodes.jsonl",
            source_artifact_hash=source_artifact_hashes["doc_nodes.jsonl"],
        )
        for page in pages
    ]
    content_payload = _graph_content_payload(
        corpus_id=snapshot.corpus_id,
        corpus_snapshot_id=snapshot.snapshot_id,
        source_artifact_hashes=source_artifact_hashes,
        node_ids=node_ids,
        page_targets=page_targets,
        edges=projected_edges,
    )
    content_hash = sha256_json(content_payload)
    graph_snapshot_id = stable_id(
        "graph_snapshot",
        {
            **content_payload,
            "content_hash": content_hash,
        },
    )
    payload = {
        "schema_version": GRAPH_SNAPSHOT_SCHEMA_VERSION,
        "graph_snapshot_id": graph_snapshot_id,
        "corpus_id": snapshot.corpus_id,
        "corpus_snapshot_id": snapshot.snapshot_id,
        "transformation_version": GRAPH_TRANSFORMATION_VERSION,
        "projection": GRAPH_PROJECTION,
        "source_artifact_hashes": source_artifact_hashes,
        "node_ids": node_ids,
        "page_targets": page_targets,
        "edges": [edge.model_dump(mode="json") for edge in projected_edges],
        "content_hash": content_hash,
        "created_at": created_at,
        "manifest_hash": "0" * 64,
        "metadata": {
            "projection_config": PROJECTION_CONFIG,
            "node_count": len(node_ids),
            "edge_count": len(projected_edges),
        },
    }
    return GraphSnapshot.model_validate(finalize_manifest(payload))


def validate_graph_snapshot(
    graph_snapshot: GraphSnapshot,
    input_dir: str | Path,
) -> bool:
    """Validate self-hash, source bindings, content, and scientific identity."""

    if graph_snapshot.projection != GRAPH_PROJECTION:
        raise MetricsError(
            f"unsupported graph projection: {graph_snapshot.projection}"
        )
    if graph_snapshot.transformation_version != GRAPH_TRANSFORMATION_VERSION:
        raise MetricsError(
            "unsupported graph transformation version: "
            f"{graph_snapshot.transformation_version}"
        )
    try:
        validate_manifest_hash(graph_snapshot)
    except ValueError as error:
        raise MetricsError(str(error)) from error

    root = Path(input_dir)
    for name, expected_hash in graph_snapshot.source_artifact_hashes.items():
        path = root / name
        if not path.is_file():
            raise MetricsError(f"graph source artifact is missing: {name}")
        actual_hash = sha256_jsonl(path)
        if actual_hash != expected_hash:
            raise MetricsError(f"graph source artifact hash mismatch: {name}")

    corpus_snapshot_path = root / "corpus_snapshot.json"
    if not corpus_snapshot_path.is_file():
        raise MetricsError("graph source artifact is missing: corpus_snapshot.json")
    corpus_snapshot = read_json(corpus_snapshot_path, CorpusSnapshot)
    if graph_snapshot.corpus_id != corpus_snapshot.corpus_id:
        raise MetricsError("graph snapshot corpus_id does not match corpus snapshot")
    if graph_snapshot.corpus_snapshot_id != corpus_snapshot.snapshot_id:
        raise MetricsError(
            "graph snapshot corpus_snapshot_id does not match corpus snapshot"
        )

    content_payload = _graph_content_payload(
        corpus_id=graph_snapshot.corpus_id,
        corpus_snapshot_id=graph_snapshot.corpus_snapshot_id,
        source_artifact_hashes=graph_snapshot.source_artifact_hashes,
        node_ids=graph_snapshot.node_ids,
        page_targets=graph_snapshot.page_targets,
        edges=graph_snapshot.edges,
    )
    expected_content_hash = sha256_json(content_payload)
    if graph_snapshot.content_hash != expected_content_hash:
        raise MetricsError("graph snapshot content_hash does not match its content")
    expected_graph_id = stable_id(
        "graph_snapshot",
        {
            **content_payload,
            "content_hash": expected_content_hash,
        },
    )
    if graph_snapshot.graph_snapshot_id != expected_graph_id:
        raise MetricsError("graph_snapshot_id does not match graph content")
    expected_projection = build_page_markdown_projection(
        snapshot=corpus_snapshot,
        nodes=read_jsonl(root / "doc_nodes.jsonl", DocNode),
        edges=read_jsonl(root / "doc_edges.jsonl", DocEdge),
        source_artifact_hashes=graph_snapshot.source_artifact_hashes,
        created_at=graph_snapshot.created_at,
    )
    if (
        graph_snapshot.node_ids != expected_projection.node_ids
        or graph_snapshot.page_targets != expected_projection.page_targets
        or graph_snapshot.edges != expected_projection.edges
        or graph_snapshot.metadata.get("projection_config") != PROJECTION_CONFIG
    ):
        raise MetricsError(
            "graph snapshot does not match canonical page_markdown_v1 projection"
        )
    return True


def _weak_components(graph_snapshot: GraphSnapshot) -> list[list[str]]:
    neighbors = {node_id: set() for node_id in graph_snapshot.node_ids}
    for edge in graph_snapshot.edges:
        neighbors[edge.source_page_node_id].add(edge.target_page_node_id)
        neighbors[edge.target_page_node_id].add(edge.source_page_node_id)

    unseen = set(graph_snapshot.node_ids)
    components: list[list[str]] = []
    for seed in graph_snapshot.node_ids:
        if seed not in unseen:
            continue
        unseen.remove(seed)
        queue = deque([seed])
        members: list[str] = []
        while queue:
            node_id = queue.popleft()
            members.append(node_id)
            for neighbor in sorted(neighbors[node_id]):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    queue.append(neighbor)
        components.append(sorted(members))
    return components


def _metric_record(
    *,
    graph_snapshot: GraphSnapshot,
    metric_name: str,
    target_type: TargetType,
    target_id: str,
    value: int | float | bool | str,
    value_type: MetricValueType,
    created_at: datetime,
    configuration_id: str,
    metadata: dict[str, object],
) -> MetricRecord:
    provenance = structural_target_provenance(
        graph_snapshot,
        target_type=target_type,
        target_id=target_id,
    )
    definition_id = stable_id(
        "metric_definition",
        {
            "metric_family": MetricFamily.STRUCTURAL.value,
            "metric_name": metric_name,
            "target_type": target_type.value,
            "evaluator_version": METRIC_EVALUATOR_VERSION,
        },
    )
    observation_id = metric_observation_id(
        metric_family=MetricFamily.STRUCTURAL.value,
        metric_name=metric_name,
        target_type=target_type.value,
        target_id=target_id,
        value=value,
        value_type=value_type.value,
        evaluator_version=METRIC_EVALUATOR_VERSION,
        metric_configuration_id=configuration_id,
        corpus_snapshot_id=provenance.corpus_snapshot_id,
        graph_snapshot_id=provenance.graph_snapshot_id,
        target_binding_id=provenance.target_binding_id or "",
    )
    return MetricRecord(
        metric_id=observation_id,
        metric_definition_id=definition_id,
        metric_observation_id=observation_id,
        corpus_id=graph_snapshot.corpus_id,
        metric_family=MetricFamily.STRUCTURAL,
        metric_name=metric_name,
        target_type=target_type,
        target_id=target_id,
        value=value,
        value_type=value_type,
        evaluator_version=METRIC_EVALUATOR_VERSION,
        created_at=created_at,
        target_provenance=provenance,
        metadata={
            "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
            "metric_configuration_id": configuration_id,
            **metadata,
        },
    )


def evaluate_stage1_structural_metrics(
    graph_snapshot: GraphSnapshot,
    *,
    created_at: datetime,
    metric_configuration_id: str = "legacy-unbound",
) -> list[MetricRecord]:
    """Compute directed degree flags and weak-component measurements."""

    if created_at.tzinfo is None:
        raise MetricsError("created_at must include a timezone")
    in_degree = {node_id: 0 for node_id in graph_snapshot.node_ids}
    out_degree = {node_id: 0 for node_id in graph_snapshot.node_ids}
    for edge in graph_snapshot.edges:
        out_degree[edge.source_page_node_id] += 1
        in_degree[edge.target_page_node_id] += 1

    components = _weak_components(graph_snapshot)
    component_by_node: dict[str, tuple[str, int]] = {}
    for members in components:
        component_id = stable_id(
            "component",
            {
                "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
                "node_ids": members,
            },
        )
        for node_id in members:
            component_by_node[node_id] = (component_id, len(members))

    records: list[MetricRecord] = []
    for node_id in graph_snapshot.node_ids:
        incoming = in_degree[node_id]
        outgoing = out_degree[node_id]
        component_id, component_size = component_by_node[node_id]
        page_values = {
            "in_degree": (incoming, MetricValueType.INTEGER),
            "out_degree": (outgoing, MetricValueType.INTEGER),
            "is_orphan": (
                incoming == 0 and outgoing == 0,
                MetricValueType.BOOLEAN,
            ),
            "is_sink": (
                incoming > 0 and outgoing == 0,
                MetricValueType.BOOLEAN,
            ),
            "is_source": (
                incoming == 0 and outgoing > 0,
                MetricValueType.BOOLEAN,
            ),
            "weak_component_id": (component_id, MetricValueType.STRING),
            "weak_component_size": (component_size, MetricValueType.INTEGER),
        }
        for metric_name in STAGE1_PAGE_METRICS:
            value, value_type = page_values[metric_name]
            records.append(
                _metric_record(
                    graph_snapshot=graph_snapshot,
                    metric_name=metric_name,
                    target_type=TargetType.PAGE,
                    target_id=node_id,
                    value=value,
                    value_type=value_type,
                    created_at=created_at,
                    configuration_id=metric_configuration_id,
                    metadata={
                        "weak_connectivity": "undirected_shadow",
                    },
                )
            )

    largest_component_size = max(len(component) for component in components)
    records.append(
        _metric_record(
            graph_snapshot=graph_snapshot,
            metric_name="corpus_weak_component_count",
            target_type=TargetType.CORPUS,
            target_id=graph_snapshot.corpus_id,
            value=len(components),
            value_type=MetricValueType.INTEGER,
            created_at=created_at,
            configuration_id=metric_configuration_id,
            metadata={"weak_connectivity": "undirected_shadow"},
        )
    )
    records.append(
        _metric_record(
            graph_snapshot=graph_snapshot,
            metric_name="largest_component_ratio",
            target_type=TargetType.CORPUS,
            target_id=graph_snapshot.corpus_id,
            value=largest_component_size / len(graph_snapshot.node_ids),
            value_type=MetricValueType.FLOAT,
            created_at=created_at,
            configuration_id=metric_configuration_id,
            metadata={"weak_connectivity": "undirected_shadow"},
        )
    )
    return records


def _merge_by_id(records: list[object], additions: list[object], id_field: str):
    merged = list(records)
    known = {getattr(record, id_field) for record in records}
    for addition in additions:
        identifier = getattr(addition, id_field)
        if identifier not in known:
            merged.append(addition)
            known.add(identifier)
    return merged


def _metric_observability(
    graph_snapshot: GraphSnapshot,
    *,
    metric_configuration: MetricConfiguration,
    created_at: datetime,
    metric_count: int,
    warning_count: int,
) -> tuple[list[AuditEvent], list[TraceEvent]]:
    trace_id = stable_id(
        "trace",
        {
            "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
            "metric_configuration_id": metric_configuration.configuration_id,
            "stage": "metrics",
        },
    )
    session_id = stable_id(
        "session",
        {
            "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
            "metric_configuration_id": metric_configuration.configuration_id,
            "stage": "metrics",
        },
    )
    audit = AuditEvent(
        audit_event_id=stable_id(
            "audit",
            {
                "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
                "action": "evaluate_query_independent_metrics",
                "metric_configuration_id": (
                    metric_configuration.configuration_id
                ),
            },
        ),
        session_id=session_id,
        trace_id=trace_id,
        actor="deterministic_metric_evaluator",
        action="evaluate_query_independent_metrics",
        resource=graph_snapshot.graph_snapshot_id,
        result="completed",
        timestamp=created_at,
        metadata={
            "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
            "metric_configuration_id": metric_configuration.configuration_id,
            "metric_count": metric_count,
            "warning_count": warning_count,
        },
    )
    names = [
        "metrics.start",
        "metrics.lightweight",
        "metrics.structural",
        "metrics.specificity",
        "metrics.write_artifacts",
        "metrics.complete",
    ]
    root_span_id = stable_id(
        "span",
        {
            "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
            "metric_configuration_id": metric_configuration.configuration_id,
            "name": "metrics.start",
        },
    )
    traces = [
        TraceEvent(
            trace_event_id=stable_id(
                "trace_event",
                {
                    "trace_id": trace_id,
                    "name": name,
                },
            ),
            trace_id=trace_id,
            parent_span_id=None if name == "metrics.start" else root_span_id,
            span_id=stable_id(
                "span",
                {
                    "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
                    "metric_configuration_id": (
                        metric_configuration.configuration_id
                    ),
                    "name": name,
                },
            ),
            name=name,
            event_type="span",
            started_at=created_at,
            ended_at=created_at,
            status=RunStatus.COMPLETED,
            attributes={
                "graph_snapshot_id": graph_snapshot.graph_snapshot_id,
                "metric_configuration_id": (
                    metric_configuration.configuration_id
                ),
                "metric_count": metric_count,
                "warning_count": warning_count,
            },
        )
        for name in names
    ]
    return [audit], traces


def _load_observability(
    input_dir: Path,
) -> tuple[list[AuditEvent], list[TraceEvent]]:
    audit_path = input_dir / "audit_log.jsonl"
    trace_path = input_dir / "trace_events.jsonl"
    audits = read_jsonl(audit_path, AuditEvent) if audit_path.is_file() else []
    traces = read_jsonl(trace_path, TraceEvent) if trace_path.is_file() else []
    return audits, traces


def _refresh_in_place_snapshot(
    snapshot: CorpusSnapshot,
    directory: Path,
) -> None:
    payload = snapshot.model_dump()
    artifact_hashes = dict(snapshot.artifact_hashes)
    artifact_hashes["audit_log.jsonl"] = sha256_jsonl(directory / "audit_log.jsonl")
    artifact_hashes["trace_events.jsonl"] = sha256_jsonl(
        directory / "trace_events.jsonl"
    )
    payload["artifact_hashes"] = artifact_hashes
    payload["manifest_hash"] = "0" * 64
    refreshed = CorpusSnapshot.model_validate(finalize_manifest(payload))
    write_json(directory / "corpus_snapshot.json", refreshed)


def run_metrics(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    created_at: datetime | None = None,
    source_root: str | Path | None = None,
) -> MetricEvaluationResult:
    """Persist ``page_markdown_v1`` and all enabled deterministic metrics.

    S051: ``source_root`` (the pinned page source the ingestion read) is
    required only when the configuration says ``link_diagnosis: true``
    (``metrics/link_diagnosis.py`` re-reads the page text); the docstyle
    family runs when ``enabled_families`` names it. Neither is named by any
    historical configuration, whose ``metrics.jsonl`` is therefore unchanged.
    """

    observation_time = created_at or datetime.now(UTC).replace(microsecond=0)
    if observation_time.tzinfo is None:
        raise MetricsError("created_at must include a timezone")
    source = Path(input_dir).resolve()
    destination = Path(output_dir).resolve()
    for name in REQUIRED_INPUT_ARTIFACTS:
        if not (source / name).is_file():
            raise MetricsError(f"required metric input is missing: {name}")

    snapshot = read_json(source / "corpus_snapshot.json", CorpusSnapshot)
    try:
        validate_snapshot_artifacts(snapshot, source)
    except (ValueError, OSError) as error:
        raise MetricsError(str(error)) from error
    nodes = read_jsonl(source / "doc_nodes.jsonl", DocNode)
    edges = read_jsonl(source / "doc_edges.jsonl", DocEdge)
    text_units = read_jsonl(source / "text_units.jsonl", TextUnit)
    if any(unit.corpus_id != snapshot.corpus_id for unit in text_units):
        raise MetricsError("text_units.jsonl contains a mismatched corpus_id")
    effective_config_path: Path | None
    if config_path is not None:
        effective_config_path = Path(config_path).resolve()
        if not effective_config_path.is_file():
            raise MetricsError(
                f"metric configuration is missing: {effective_config_path}"
            )
    else:
        default_config_path = source / "metric_config.yaml"
        effective_config_path = (
            default_config_path if default_config_path.is_file() else None
        )
    try:
        metric_config = load_metric_configuration(effective_config_path)
    except ValueError as error:
        raise MetricsError(str(error)) from error

    source_hashes = {
        name: sha256_jsonl(source / name) for name in PROJECTION_SOURCE_ARTIFACTS
    }
    target_source_hashes = {
        "doc_nodes.jsonl": source_hashes["doc_nodes.jsonl"],
        "text_units.jsonl": sha256_jsonl(source / "text_units.jsonl"),
    }
    graph_snapshot = build_page_markdown_projection(
        snapshot=snapshot,
        nodes=nodes,
        edges=edges,
        source_artifact_hashes=source_hashes,
        created_at=observation_time,
    )
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "graph_snapshot.json", graph_snapshot)
    persisted_graph = read_json(
        destination / "graph_snapshot.json",
        GraphSnapshot,
    )
    validate_graph_snapshot(persisted_graph, source)

    metrics: list[MetricRecord] = []
    spectral_diagnostics: SpectralDiagnostics | None = None
    if MetricFamily.STRUCTURAL in metric_config.record.enabled_families:
        metrics.extend(
            record
            for record in evaluate_stage1_structural_metrics(
                persisted_graph,
                created_at=observation_time,
                metric_configuration_id=metric_config.record.configuration_id,
            )
            if (
                metric_config.record.enabled_metrics is None
                or record.metric_name in metric_config.record.enabled_metrics
            )
        )
        metrics.extend(
            evaluate_stage2_directed_flow_metrics(
                persisted_graph,
                metric_configuration=metric_config.record,
                created_at=observation_time,
            )
        )
        stage3_selected = (
            metric_config.record.structural_condition == StructuralCondition.FULL
            and (
                metric_config.record.enabled_metrics is None
                or bool(
                    set(metric_config.record.enabled_metrics).intersection(
                        STAGE3_METRICS
                    )
                )
            )
        )
        if stage3_selected:
            try:
                stage3_records, spectral_diagnostics = (
                    evaluate_stage3_spectral_metrics(
                        persisted_graph,
                        metric_configuration=metric_config.record,
                        created_at=observation_time,
                    )
                )
            except SpectralConformanceError as error:
                raise MetricsError(str(error)) from error
            metrics.extend(stage3_records)
    metrics.extend(
        evaluate_lightweight_metrics(
            corpus_id=snapshot.corpus_id,
            nodes=nodes,
            edges=edges,
            text_units=text_units,
            config=metric_config,
            created_at=observation_time,
            corpus_snapshot_id=snapshot.snapshot_id,
            graph_snapshot_id=persisted_graph.graph_snapshot_id,
            source_artifact_hashes=target_source_hashes,
        )
    )
    specificity_metrics, candidate_count = evaluate_specificity_metrics(
        corpus_id=snapshot.corpus_id,
        nodes=nodes,
        text_units=text_units,
        config=metric_config,
        created_at=observation_time,
        corpus_snapshot_id=snapshot.snapshot_id,
        graph_snapshot_id=persisted_graph.graph_snapshot_id,
        source_artifact_hashes=target_source_hashes,
    )
    metrics.extend(specificity_metrics)
    metrics.extend(
        evaluate_docstyle_metrics(
            corpus_id=snapshot.corpus_id,
            nodes=nodes,
            text_units=text_units,
            config=metric_config,
            created_at=observation_time,
            corpus_snapshot_id=snapshot.snapshot_id,
            graph_snapshot_id=persisted_graph.graph_snapshot_id,
            source_artifact_hashes=target_source_hashes,
        )
    )
    if metric_config.record.link_diagnosis:
        try:
            metrics.extend(
                evaluate_link_diagnosis(
                    corpus_id=snapshot.corpus_id,
                    nodes=nodes,
                    edges=edges,
                    input_dir=source,
                    source_root=Path(source_root) if source_root is not None else None,
                    created_at=observation_time,
                    corpus_snapshot_id=snapshot.snapshot_id,
                    graph_snapshot_id=persisted_graph.graph_snapshot_id,
                    source_artifact_hashes=target_source_hashes,
                    configuration_id=metric_config.record.configuration_id,
                    enabled_metrics=metric_config.record.enabled_metrics,
                )
            )
        except LinkDiagnosisError as error:
            raise MetricsError(str(error)) from error
    warnings = []
    if not persisted_graph.edges:
        warnings.append(
            MetricWarning(
                warning_id=stable_id(
                    "metric_warning",
                    {
                        "graph_snapshot_id": persisted_graph.graph_snapshot_id,
                        "code": MetricWarningCode.ZERO_EDGE_GRAPH.value,
                    },
                ),
                corpus_id=persisted_graph.corpus_id,
                graph_snapshot_id=persisted_graph.graph_snapshot_id,
                code=MetricWarningCode.ZERO_EDGE_GRAPH,
                message="page_markdown_v1 contains no projected edges",
                created_at=observation_time,
            )
        )
    if not any(unit.unit_type == TextUnitType.PARAGRAPH for unit in text_units):
        warnings.append(
            MetricWarning(
                warning_id=stable_id(
                    "metric_warning",
                    {
                        "graph_snapshot_id": persisted_graph.graph_snapshot_id,
                        "code": MetricWarningCode.NO_PARAGRAPH_TEXT.value,
                    },
                ),
                corpus_id=persisted_graph.corpus_id,
                graph_snapshot_id=persisted_graph.graph_snapshot_id,
                code=MetricWarningCode.NO_PARAGRAPH_TEXT,
                message="text_units.jsonl contains no paragraph text units",
                created_at=observation_time,
            )
        )
    if (
        MetricFamily.SPECIFICITY in metric_config.record.enabled_families
        and candidate_count == 0
    ):
        warnings.append(
            MetricWarning(
                warning_id=stable_id(
                    "metric_warning",
                    {
                        "graph_snapshot_id": persisted_graph.graph_snapshot_id,
                        "code": (
                            MetricWarningCode.NO_SPECIFICITY_CANDIDATE_TEXT.value
                        ),
                    },
                ),
                corpus_id=persisted_graph.corpus_id,
                graph_snapshot_id=persisted_graph.graph_snapshot_id,
                code=MetricWarningCode.NO_SPECIFICITY_CANDIDATE_TEXT,
                message=(
                    "text_units.jsonl contains no paragraph or list-item "
                    "specificity candidate text"
                ),
                created_at=observation_time,
            )
        )
    write_json(destination / "metric_config.json", metric_config.record)
    if spectral_diagnostics is not None:
        write_json(
            destination / "spectral_diagnostics.json",
            spectral_diagnostics,
        )
        persisted_diagnostics = read_json(
            destination / "spectral_diagnostics.json",
            SpectralDiagnostics,
        )
        try:
            validate_manifest_hash(persisted_diagnostics)
        except ValueError as error:
            raise MetricsError(str(error)) from error
        if (
            persisted_diagnostics.graph_snapshot_id
            != persisted_graph.graph_snapshot_id
        ):
            raise MetricsError(
                "spectral diagnostics graph_snapshot_id does not match graph"
            )
    write_jsonl(destination / "metrics.jsonl", metrics)
    write_jsonl(destination / "metric_warnings.jsonl", warnings)

    existing_audits, existing_traces = _load_observability(source)
    metric_audits, metric_traces = _metric_observability(
        persisted_graph,
        metric_configuration=metric_config.record,
        created_at=observation_time,
        metric_count=len(metrics),
        warning_count=len(warnings),
    )
    combined_audits = _merge_by_id(
        existing_audits,
        metric_audits,
        "audit_event_id",
    )
    combined_traces = _merge_by_id(
        existing_traces,
        metric_traces,
        "trace_event_id",
    )
    write_jsonl(destination / "audit_log.jsonl", combined_audits)
    write_jsonl(destination / "trace_events.jsonl", combined_traces)
    if source == destination:
        _refresh_in_place_snapshot(snapshot, destination)
    compile_metric_derivation(
        input_dir=source,
        output_dir=destination,
        graph=persisted_graph,
        configuration=metric_config.record,
        records=metrics,
        created_at=observation_time,
    )

    return MetricEvaluationResult(
        graph_snapshot=persisted_graph,
        metric_configuration=metric_config.record,
        spectral_diagnostics=spectral_diagnostics,
        metrics=metrics,
        warnings=warnings,
        output_dir=destination,
    )
