"""``broken_link_count_v2`` and ``site_route_count`` (S051): the fragment-aware link measure.

S050b showed the lightweight ``broken_link_count`` (unresolved non-external
``doc_edges``) is fragment-blind and counts site-absolute routes as broken:
every repair the v2 pipeline made was an ``anchor_missing`` occurrence the
metric recorded as resolved, on pages selected for their site routes. This
module measures what the v2 preparer repairs, with the preparer's own
functions (``authoring.refinement_v2.scan_link_occurrences`` /
``classify_occurrence`` over ``ingestion.link_fragments.page_anchors``), in
spec §4's classes:

    broken_link_count_v2 = missing_reference + relative_missing + anchor_missing
    site_route_count     = site_route

The page text is re-read from ``source_root`` (the pinned source the
ingestion input already carries), so ``run_metrics`` gains that optional
input; the family label is ``structural`` with its own evaluator id
``link-diagnosis-v1``. The structural evaluator (the resolved-edge
projection) is untouched, and these records are emitted only when the
metric configuration says ``link_diagnosis: true`` -- absent from every
historical configuration, so a re-run of one produces a byte-identical
``metrics.jsonl``. v1 ``broken_link_count`` stays computed and unchanged.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from docspectra_capstone.authoring.refinement_v2 import (
    CorpusIndex,
    classify_occurrence,
    scan_link_occurrences,
)
from docspectra_capstone.contracts import DocEdge, DocNode, EdgeType, MetricRecord, NodeType
from docspectra_capstone.contracts.core import MetricFamily, MetricValueType, TargetType
from docspectra_capstone.contracts.refinement_v2 import LinkOccurrenceClass
from docspectra_capstone.metrics.provenance import document_target_provenance
from docspectra_capstone.metrics.text_metrics import LINK_DIAGNOSIS_METRICS, _make_record

LINK_DIAGNOSIS_EVALUATOR_VERSION = "link-diagnosis-v1"
BROKEN_V2_CLASSES = (
    LinkOccurrenceClass.MISSING_REFERENCE,
    LinkOccurrenceClass.RELATIVE_MISSING,
    LinkOccurrenceClass.ANCHOR_MISSING,
)


class LinkDiagnosisError(ValueError):
    """Raised when the diagnosis is requested without a readable source root."""


def read_page_from(source_root: Path):
    """The page reader the corpus index uses: the pinned source, or ``None`` when absent."""
    root = source_root.resolve()

    def read_page(path: str) -> str | None:
        target = (root / path)
        try:
            resolved = target.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            return None
        if not resolved.is_file():
            return None
        try:
            return resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None

    return read_page


def diagnose_page(text: str, *, path: str, index: CorpusIndex) -> dict[str, int]:
    """Occurrence-class counts of one page, by the preparer's scan and classification."""
    counts: dict[str, int] = {}
    for item in scan_link_occurrences(text, path=path):
        result = classify_occurrence(item, path=path, index=index)
        if result is None:
            continue
        counts[result.classification.value] = counts.get(result.classification.value, 0) + 1
    return counts


def evaluate_link_diagnosis(
    *,
    corpus_id: str,
    nodes: list[DocNode],
    edges: list[DocEdge],
    input_dir: Path,
    source_root: Path | None,
    created_at: datetime,
    corpus_snapshot_id: str,
    graph_snapshot_id: str,
    source_artifact_hashes: dict[str, str],
    configuration_id: str,
    enabled_metrics: list[str] | None,
) -> list[MetricRecord]:
    """Two page metrics per page, from the page text and the corpus index of the ingestion."""
    if source_root is None or not Path(source_root).is_dir():
        raise LinkDiagnosisError("link_diagnosis requires source_root (the pinned page source)")
    index = CorpusIndex.from_ingestion(input_dir, read_page_from(Path(source_root)))
    unresolved_by_path: dict[str, int] = {}
    for edge in edges:
        if edge.edge_type == EdgeType.MARKDOWN_LINK and not edge.resolved and not edge.external:
            unresolved_by_path[edge.source_path] = unresolved_by_path.get(edge.source_path, 0) + 1
    pages = sorted((node for node in nodes if node.node_type == NodeType.PAGE), key=lambda n: (n.path, n.node_id))
    records: list[MetricRecord] = []
    for page in pages:
        text = index.read_page(page.path)
        if text is None:
            raise LinkDiagnosisError(f"link_diagnosis cannot read the page source: {page.path}")
        counts = diagnose_page(text, path=page.path, index=index)
        values = {
            "broken_link_count_v2": sum(counts.get(cls.value, 0) for cls in BROKEN_V2_CLASSES),
            "site_route_count": counts.get(LinkOccurrenceClass.SITE_ROUTE.value, 0),
        }
        provenance = document_target_provenance(
            target_type=TargetType.PAGE, target_id=page.node_id, path=page.path, corpus_snapshot_id=corpus_snapshot_id,
            graph_snapshot_id=graph_snapshot_id, source_artifact_name="doc_nodes.jsonl",
            source_artifact_hash=source_artifact_hashes["doc_nodes.jsonl"])
        for metric_name in LINK_DIAGNOSIS_METRICS:
            if enabled_metrics is not None and metric_name not in enabled_metrics:
                continue
            records.append(_make_record(
                corpus_id=corpus_id, family=MetricFamily.STRUCTURAL, evaluator_version=LINK_DIAGNOSIS_EVALUATOR_VERSION,
                metric_name=metric_name, target_type=TargetType.PAGE, target_id=page.node_id,
                value=values[metric_name], value_type=MetricValueType.INTEGER, created_at=created_at,
                configuration_id=configuration_id, target_provenance=provenance,
                metadata={
                    "path": page.path,
                    "occurrence_classes": dict(sorted(counts.items())),
                    "doc_edges_unresolved_v1": unresolved_by_path.get(page.path, 0),
                    "classes": [cls.value for cls in BROKEN_V2_CLASSES] if metric_name == "broken_link_count_v2"
                    else [LinkOccurrenceClass.SITE_ROUTE.value],
                },
            ))
    return records
