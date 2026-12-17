"""Deterministic local-Git Markdown ingestion."""

from .engine import (
    IngestionResult,
    ingest_markdown,
    validate_snapshot_artifacts,
)
from .source import IngestionError
from .source_identity import (
    materialize_source_snapshot,
    verify_materialized_source,
)

__all__ = [
    "IngestionError",
    "IngestionResult",
    "ingest_markdown",
    "materialize_source_snapshot",
    "validate_snapshot_artifacts",
    "verify_materialized_source",
]
