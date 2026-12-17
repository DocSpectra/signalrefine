"""Typed contracts for deterministic finding selection."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field, model_serializer, model_validator

from .base import ContractModel, omit_default_fields
from .core import V1_SIGNAL_FAMILIES, Severity, SignalFamily, omit_zero_later_lanes

# S051 (spec 005 amendment): the deduplication scopes and the fill policies.
DEDUPLICATION_SCOPE_LANE_PATH_V1 = "lane_path_v1"
# One candidate per (lane, rule, object): page-target findings group by their
# authored path, text-unit and section findings by their target id; a unit
# matched by two rules is two candidates, each with exactly one finding.
DEDUPLICATION_SCOPE_LANE_UNIT_V1 = "lane_unit_v1"
DEDUPLICATION_SCOPES = (DEDUPLICATION_SCOPE_LANE_PATH_V1, DEDUPLICATION_SCOPE_LANE_UNIT_V1)
# Each rule is filled independently to its quota by its own priority; the
# global severity fill of v1 is reproduced byte-identically when absent.
FILL_POLICY_PER_RULE_QUOTA = "per_rule_quota"


class SelectionConfigSource(ContractModel):
    """Validated author-authored content of ``selection_config.yaml``."""

    schema_version: str
    policy_name: str
    policy_version: str
    priority_factors: list[str]
    retrieval_priority_enabled: bool
    deduplication_scope: str
    minimum_severity: Severity
    severity_weights: dict[Severity, int]
    max_candidates: int = Field(ge=0)
    max_candidates_per_lane: dict[SignalFamily, int]
    candidate_type_by_finding_type: dict[str, str]
    objective_by_candidate_type: dict[str, str]
    required_evidence_by_candidate_type: dict[str, list[str]]
    # S051: ``per_rule_quota`` with one quota per rule id; both serialize only
    # when set, so every v1 policy's content hash is unchanged. A quota of
    # ``null`` means no quota: every object the rule flags is selected, bounded
    # only by the lane cap (user decision, 2026-09-19: a gate-only rule such
    # as STRUCT_BROKEN_LINK_CLUSTER has no rank to fill a quota by, and a cap
    # on it would only hide the dose).
    fill_policy: str | None = None
    max_candidates_per_rule: dict[str, int | None] | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):  # type: ignore[no-untyped-def]
        data = omit_default_fields(handler(self), self, ("fill_policy", "max_candidates_per_rule"))
        return omit_zero_later_lanes(data, "max_candidates_per_lane")

    @model_validator(mode="after")
    def validate_policy(self) -> "SelectionConfigSource":
        if self.priority_factors != ["severity"]:
            raise ValueError("version-one priority_factors must be [severity]")
        if self.retrieval_priority_enabled:
            raise ValueError("retrieval-derived priority is not authorized")
        if self.deduplication_scope not in DEDUPLICATION_SCOPES:
            raise ValueError("unsupported deduplication_scope")
        if self.fill_policy is not None and self.fill_policy != FILL_POLICY_PER_RULE_QUOTA:
            raise ValueError("unsupported fill_policy")
        if (self.fill_policy is None) != (self.max_candidates_per_rule is None):
            raise ValueError("per_rule_quota requires max_candidates_per_rule and vice versa")
        if self.max_candidates_per_rule is not None:
            if not self.max_candidates_per_rule or any(
                not rule_id or (quota is not None and quota < 0)
                for rule_id, quota in self.max_candidates_per_rule.items()
            ):
                raise ValueError("max_candidates_per_rule must map rule ids to non-negative quotas or null")
            finite = [quota for quota in self.max_candidates_per_rule.values() if quota is not None]
            unbounded = len(finite) != len(self.max_candidates_per_rule)
            if not unbounded and sum(finite) != self.max_candidates:
                raise ValueError("max_candidates must equal the sum of the per-rule quotas")
            if unbounded and sum(finite) > self.max_candidates:
                raise ValueError("max_candidates must cover the sum of the finite per-rule quotas")
        # S051: lanes of the v1 inventory must be declared; a later lane
        # (docstyle) is 0 when absent and never enters the serialized policy.
        if not set(V1_SIGNAL_FAMILIES) <= set(self.max_candidates_per_lane):
            raise ValueError("max_candidates_per_lane must define every lane")
        for lane in SignalFamily:
            self.max_candidates_per_lane.setdefault(lane, 0)
        if set(self.severity_weights) != set(Severity):
            raise ValueError("severity_weights must define every severity")
        weights = [self.severity_weights[level] for level in Severity]
        if any(weight < 0 for weight in weights):
            raise ValueError("severity weights must be non-negative")
        if weights != sorted(weights):
            raise ValueError("severity weights must increase with severity")
        if any(value < 0 for value in self.max_candidates_per_lane.values()):
            raise ValueError("lane candidate budgets must be non-negative")
        if not self.candidate_type_by_finding_type:
            raise ValueError("candidate type mapping must not be empty")
        candidate_types = set(self.candidate_type_by_finding_type.values())
        if candidate_types - set(self.objective_by_candidate_type):
            raise ValueError("every candidate type requires an objective")
        if candidate_types - set(self.required_evidence_by_candidate_type):
            raise ValueError("every candidate type requires evidence guidance")
        return self


class SelectionPolicyIdentity(ContractModel):
    """Content-addressed identity of the effective selection policy."""

    schema_version: str
    policy_id: str
    policy_name: str
    policy_version: str
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class CandidateSelectionReport(ContractModel):
    """Deterministic summary of selection inputs, filtering, and budgets."""

    schema_version: str
    selection_report_id: str
    corpus_id: str | None
    selection_policy_id: str
    selection_policy_version: str
    selection_policy_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    findings_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    findings_generated: int = Field(ge=0)
    findings_selected: int = Field(ge=0)
    findings_discarded: int = Field(ge=0)
    duplicate_findings_collapsed: int = Field(ge=0)
    candidate_groups_ranked: int = Field(ge=0)
    candidates_created: int = Field(ge=0)
    candidates_deferred_by_budget: int = Field(ge=0)
    candidate_distribution_by_lane: dict[SignalFamily, int]
    discarded_findings_by_reason: dict[str, int]
    selected_candidate_ids: list[str]
    created_at: datetime

    @model_serializer(mode="wrap")
    def _serialize(self, handler):  # type: ignore[no-untyped-def]
        # S051: a later lane with 0 candidates is omitted, so a historical
        # report re-serializes byte-identically and reads back as 0.
        return omit_zero_later_lanes(handler(self), "candidate_distribution_by_lane")

    @model_validator(mode="after")
    def validate_counts(self) -> "CandidateSelectionReport":
        if self.findings_selected + self.findings_discarded != self.findings_generated:
            raise ValueError("selected and discarded findings must total generated")
        if self.candidates_created != len(self.selected_candidate_ids):
            raise ValueError("selected candidate IDs must match candidates_created")
        if self.selected_candidate_ids != sorted(self.selected_candidate_ids):
            raise ValueError("selected_candidate_ids must be sorted")
        if not set(V1_SIGNAL_FAMILIES) <= set(self.candidate_distribution_by_lane):
            raise ValueError("candidate distribution must define every lane")
        for lane in SignalFamily:
            self.candidate_distribution_by_lane.setdefault(lane, 0)
        if sum(self.candidate_distribution_by_lane.values()) != self.candidates_created:
            raise ValueError("lane distribution must total candidates_created")
        return self
