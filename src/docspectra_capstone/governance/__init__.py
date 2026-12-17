"""Governed merge, supervisor, and patch-application stage."""

from .engine import GovernanceError, GovernanceResult, apply_revision
from .provenance import (
    GovernanceProvenanceError,
    derive_branch_supervisor_approval,
    derive_condition_branch_input,
    verify_candidate_git_lineage,
)

__all__ = [
    "GovernanceError",
    "GovernanceProvenanceError",
    "GovernanceResult",
    "apply_revision",
    "derive_branch_supervisor_approval",
    "derive_condition_branch_input",
    "verify_candidate_git_lineage",
]
