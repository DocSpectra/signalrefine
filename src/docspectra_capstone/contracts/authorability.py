"""Typed records for the fail-closed pre-authoring Git boundary."""

from __future__ import annotations

from pydantic import Field

from .base import ContractModel
from .core import TargetType


class AuthorabilityRecord(ContractModel):
    """Proof that one candidate resolves to one regular stage-0 Markdown blob."""

    schema_version: str = "docspectra.authorability_record.v1"
    authorability_record_id: str
    candidate_id: str
    target_type: TargetType
    target_id: str
    path: str
    corpus_snapshot_id: str
    graph_snapshot_id: str | None = None
    repository_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    git_mode: str = Field(pattern=r"^100(?:644|755)$")
    blob_id: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_count: int = Field(ge=0)
    encoding: str
    allowed_suffix: str
