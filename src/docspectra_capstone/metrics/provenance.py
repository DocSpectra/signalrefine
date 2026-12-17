"""Canonical deterministic target-to-path provenance construction."""

from __future__ import annotations

from docspectra_capstone.contracts import (
    GraphSnapshot,
    TargetPathProvenance,
    TargetScope,
)
from docspectra_capstone.contracts.core import TargetType
from docspectra_capstone.artifacts import stable_id


def document_target_provenance(
    *,
    target_type: TargetType,
    target_id: str,
    path: str,
    corpus_snapshot_id: str,
    source_artifact_name: str,
    source_artifact_hash: str,
    graph_snapshot_id: str | None = None,
) -> TargetPathProvenance:
    """Bind one document target to its exact source-snapshot path."""

    binding_id = stable_id(
        "target_binding",
        {
            "target_entity_id": target_id,
            "target_type": target_type.value,
            "scope": TargetScope.DOCUMENT.value,
            "path": path,
            "corpus_snapshot_id": corpus_snapshot_id,
            "source_artifact_name": source_artifact_name,
            "source_artifact_hash": source_artifact_hash,
        },
    )
    return TargetPathProvenance(
        scope=TargetScope.DOCUMENT,
        target_type=target_type,
        target_id=target_id,
        target_entity_id=target_id,
        target_binding_id=binding_id,
        path=path,
        corpus_snapshot_id=corpus_snapshot_id,
        graph_snapshot_id=graph_snapshot_id,
        source_artifact_name=source_artifact_name,
        source_artifact_hash=source_artifact_hash,
    )


def structural_target_provenance(
    graph_snapshot: GraphSnapshot,
    *,
    target_type: TargetType,
    target_id: str,
) -> TargetPathProvenance:
    """Resolve structural page and repository scopes through one typed map."""

    if target_type == TargetType.CORPUS:
        if target_id != graph_snapshot.corpus_id:
            raise ValueError("corpus metric target does not match graph snapshot")
        binding_id = stable_id(
            "target_binding",
            {
                "target_entity_id": target_id,
                "target_type": target_type.value,
                "scope": TargetScope.REPOSITORY.value,
                "path": None,
                "corpus_snapshot_id": graph_snapshot.corpus_snapshot_id,
                "source_artifact_name": "graph_snapshot.json#content",
                "source_artifact_hash": graph_snapshot.content_hash,
            },
        )
        return TargetPathProvenance(
            scope=TargetScope.REPOSITORY,
            target_type=target_type,
            target_id=target_id,
            target_entity_id=target_id,
            target_binding_id=binding_id,
            path=None,
            corpus_snapshot_id=graph_snapshot.corpus_snapshot_id,
            graph_snapshot_id=graph_snapshot.graph_snapshot_id,
            source_artifact_name="graph_snapshot.json#content",
            source_artifact_hash=graph_snapshot.content_hash,
        )
    if target_type != TargetType.PAGE:
        raise ValueError(
            f"unsupported structural target type for path provenance: {target_type}"
        )
    matches = [
        item for item in graph_snapshot.page_targets if item.target_id == target_id
    ]
    if len(matches) != 1:
        raise ValueError(
            "structural page target must resolve to exactly one graph page path"
        )
    return matches[0].model_copy(
        update={"graph_snapshot_id": graph_snapshot.graph_snapshot_id}
    )
