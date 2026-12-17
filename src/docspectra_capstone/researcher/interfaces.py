"""Provider-neutral researcher adapter boundary."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from docspectra_capstone.contracts import (
    ImprovementCandidate,
    ResearchFinding,
    WorkflowProvenance,
)


@runtime_checkable
class ResearchAdapter(Protocol):
    """Convert one typed candidate into one bounded evidence packet."""

    def research(
        self,
        candidate: ImprovementCandidate,
        *,
        provenance: WorkflowProvenance,
        created_at: datetime,
    ) -> ResearchFinding: ...
