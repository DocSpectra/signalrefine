"""Shared lane interface implemented by every signal-family protocol."""

from __future__ import annotations

from typing import Protocol

from docspectra_capstone.contracts import (
    EditorDecision,
    ImprovementCandidate,
    LaneRevisionPlan,
    PatchProposal,
    ResearchFinding,
)
from docspectra_capstone.authoring import NegotiationResult


class LaneProtocol(Protocol):
    """The common candidate-to-plan workflow; lanes may not drift from it."""

    def evaluate_candidates(
        self,
        candidates: list[ImprovementCandidate],
    ) -> tuple[list[ImprovementCandidate], list[ImprovementCandidate]]: ...

    def investigate(
        self,
        candidate: ImprovementCandidate,
    ) -> ImprovementCandidate: ...

    def research(self, candidate: ImprovementCandidate) -> ResearchFinding: ...

    def negotiate(
        self,
        candidate: ImprovementCandidate,
        research: ResearchFinding,
    ) -> NegotiationResult: ...

    def produce_revision_plan(
        self,
        *,
        processed: list[ImprovementCandidate],
        deferred: list[ImprovementCandidate],
        research_findings: list[ResearchFinding],
        patch_proposals: list[PatchProposal],
        editor_decisions: list[EditorDecision],
    ) -> LaneRevisionPlan: ...
