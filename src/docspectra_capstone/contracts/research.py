"""Typed policy and identity contracts for repository-grounded research."""

from __future__ import annotations

from pydantic import Field, model_validator

from .base import ContractModel
from .core import EvidenceSourceType


class ResearcherPolicySource(ContractModel):
    schema_version: str
    policy_name: str
    policy_version: str
    adapter: str
    allowed_source_types: list[EvidenceSourceType]
    include_globs: list[str]
    exclude_globs: list[str]
    max_files_searched: int = Field(ge=1)
    max_file_bytes: int = Field(ge=1)
    max_evidence_records: int = Field(ge=1)
    max_excerpt_chars: int = Field(ge=1)
    context_unit_budget_per_candidate: int = Field(ge=1)
    context_units_per_evidence: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_policy(self) -> "ResearcherPolicySource":
        if self.adapter != "deterministic_repository":
            raise ValueError(
                "S007 supports only the deterministic_repository adapter"
            )
        forbidden = {
            EvidenceSourceType.ISSUE,
            EvidenceSourceType.EXTERNAL,
        }
        if not self.allowed_source_types:
            raise ValueError("allowed_source_types cannot be empty")
        if len(self.allowed_source_types) != len(set(self.allowed_source_types)):
            raise ValueError("allowed_source_types must be unique")
        if any(source in forbidden for source in self.allowed_source_types):
            raise ValueError("internet and external evidence sources are forbidden")
        if not self.include_globs or any(not value for value in self.include_globs):
            raise ValueError("include_globs must contain non-empty patterns")
        if any(not value for value in self.exclude_globs):
            raise ValueError("exclude_globs cannot contain empty patterns")
        if self.context_units_per_evidence > self.context_unit_budget_per_candidate:
            raise ValueError("one evidence record must fit the context budget")
        return self


class ResearcherPolicyIdentity(ContractModel):
    schema_version: str
    policy_id: str
    policy_name: str
    policy_version: str
    adapter: str
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
