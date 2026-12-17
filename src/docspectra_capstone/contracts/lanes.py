"""Typed contracts shared by every deterministic signal lane."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, model_validator

from .base import ContractModel
from .core import V1_SIGNAL_FAMILIES, SignalFamily
from .metrics import StructuralCondition


class LaneMode(str, Enum):
    LIGHTWEIGHT = "lightweight"
    STRUCTURAL = "structural"
    SPECIFICITY = "specificity"
    # S051: the docstyle lane (configs/lane_s051_docstyle.yaml).
    DOCSTYLE = "docstyle"
    COMBINED = "combined"
    FRONTIER_DIRECT = "frontier_direct"


class LaneBudgetConfig(ContractModel):
    enabled: bool
    max_candidates: int = Field(ge=0)
    token_budget: int = Field(ge=0)
    model_ladder: list[str]
    stub_tokens_per_candidate: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_stub_only(self) -> "LaneBudgetConfig":
        if self.model_ladder != ["deterministic_stub"]:
            raise ValueError("S006 model_ladder must be [deterministic_stub]")
        return self


class LaneProtocolConfigSource(ContractModel):
    schema_version: str
    protocol_name: str
    protocol_version: str
    mode: LaneMode
    adapter: str
    combined_order: list[SignalFamily]
    structural_condition: StructuralCondition | None = None
    lanes: dict[SignalFamily, LaneBudgetConfig]

    @model_validator(mode="after")
    def validate_protocol(self) -> "LaneProtocolConfigSource":
        if self.mode == LaneMode.FRONTIER_DIRECT:
            raise ValueError(
                "frontier_direct uses its dedicated direct-task protocol"
            )
        if self.adapter != "deterministic_stub":
            raise ValueError("S006 supports only the deterministic_stub adapter")
        # S051: combined mode requires the v1 lanes and admits the later ones
        # (the three tracked lane_*combined.yaml keep loading unchanged).
        if self.mode == LaneMode.COMBINED:
            if not set(V1_SIGNAL_FAMILIES) <= set(self.lanes):
                raise ValueError("configured lanes must exactly match the selected mode")
        elif set(self.lanes) != {SignalFamily(self.mode.value)}:
            raise ValueError("configured lanes must exactly match the selected mode")
        if any(not config.enabled for config in self.lanes.values()):
            raise ValueError("every configured lane must be enabled")
        canonical_order = [lane for lane in SignalFamily if lane in self.lanes]
        if self.mode == LaneMode.COMBINED:
            if self.combined_order != canonical_order:
                raise ValueError(
                    "combined_order must be lightweight, structural, specificity"
                )
            if self.structural_condition != StructuralCondition.FULL:
                raise ValueError("combined mode requires structural_full")
        elif self.combined_order:
            raise ValueError("combined_order is allowed only for combined mode")
        if self.mode == LaneMode.STRUCTURAL:
            if self.structural_condition is None:
                raise ValueError("structural mode requires a structural_condition")
        elif self.mode != LaneMode.COMBINED and self.structural_condition is not None:
            raise ValueError(
                "structural_condition is allowed only for structural or combined mode"
            )
        return self


class LaneProtocolIdentity(ContractModel):
    schema_version: str
    protocol_id: str
    protocol_name: str
    protocol_version: str
    mode: LaneMode
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class LaneMetricTotals(ContractModel):
    candidates_available: int = Field(ge=0)
    candidates_processed: int = Field(ge=0)
    candidates_deferred_by_budget: int = Field(ge=0)
    patches_proposed: int = Field(ge=0)
    patches_accepted: int = Field(ge=0)
    patches_rejected: int = Field(ge=0)
    patches_deferred: int = Field(ge=0)
    tokens_consumed: int = Field(ge=0)
    token_budget: int = Field(ge=0)
    cost_estimate_usd: float = Field(ge=0.0)
    runtime_ms: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_totals(self) -> "LaneMetricTotals":
        if (
            self.candidates_processed + self.candidates_deferred_by_budget
            != self.candidates_available
        ):
            raise ValueError("processed and budget-deferred candidates must total input")
        if self.patches_proposed > self.candidates_processed:
            raise ValueError("patches_proposed cannot exceed processed candidates")
        if (
            self.patches_accepted
            + self.patches_rejected
            + self.patches_deferred
            != self.patches_proposed
        ):
            raise ValueError("patch outcomes must partition proposed patches")
        if self.tokens_consumed > self.token_budget:
            raise ValueError("tokens_consumed cannot exceed token_budget")
        return self


class LaneMetrics(ContractModel):
    schema_version: str
    lane_metrics_id: str
    corpus_id: str | None
    mode: LaneMode
    lanes: list[SignalFamily]
    structural_condition: StructuralCondition | None = None
    lane_protocol_id: str
    lane_protocol_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidates_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    totals: LaneMetricTotals
    per_lane: dict[SignalFamily, LaneMetricTotals]
    created_at: datetime

    @model_validator(mode="after")
    def validate_metrics(self) -> "LaneMetrics":
        if set(self.lanes) != set(self.per_lane):
            raise ValueError("lanes must match per_lane keys")
        if self.lanes != [
            lane for lane in SignalFamily if lane in self.per_lane
        ]:
            raise ValueError("lanes must use canonical signal-family order")
        numeric_fields = (
            "candidates_available",
            "candidates_processed",
            "candidates_deferred_by_budget",
            "patches_proposed",
            "patches_accepted",
            "patches_rejected",
            "patches_deferred",
            "tokens_consumed",
            "token_budget",
        )
        for field in numeric_fields:
            if getattr(self.totals, field) != sum(
                getattr(item, field) for item in self.per_lane.values()
            ):
                raise ValueError(f"aggregate {field} does not match per-lane totals")
        return self


class LaneRevisionPlan(ContractModel):
    schema_version: str
    lane_revision_plan_id: str
    corpus_id: str | None
    mode: LaneMode
    lanes: list[SignalFamily]
    structural_condition: StructuralCondition | None = None
    lane_protocol_id: str
    lane_protocol_version: str
    lane_protocol_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidates_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_ids_processed: list[str]
    candidate_ids_deferred_by_budget: list[str]
    research_finding_ids: list[str]
    patch_proposal_ids: list[str]
    editor_decision_ids: list[str]
    revision_response_ids: list[str] = Field(default_factory=list)
    negotiation_outcome_ids: list[str] = Field(default_factory=list)
    accepted_patch_ids: list[str]
    rejected_patch_ids: list[str]
    deferred_patch_ids: list[str]
    summary: str
    created_at: datetime

    @model_validator(mode="after")
    def validate_plan(self) -> "LaneRevisionPlan":
        ordered_fields = (
            "candidate_ids_processed",
            "candidate_ids_deferred_by_budget",
            "research_finding_ids",
            "patch_proposal_ids",
            "editor_decision_ids",
            "revision_response_ids",
            "negotiation_outcome_ids",
            "accepted_patch_ids",
            "rejected_patch_ids",
            "deferred_patch_ids",
        )
        for field in ordered_fields:
            values = getattr(self, field)
            if values != sorted(values) or len(values) != len(set(values)):
                raise ValueError(f"{field} must be sorted and unique")
        outcomes = (
            set(self.accepted_patch_ids)
            | set(self.rejected_patch_ids)
            | set(self.deferred_patch_ids)
        )
        if outcomes != set(self.patch_proposal_ids):
            raise ValueError("patch outcomes must partition patch_proposal_ids")
        if (
            set(self.accepted_patch_ids) & set(self.rejected_patch_ids)
            or set(self.accepted_patch_ids) & set(self.deferred_patch_ids)
            or set(self.rejected_patch_ids) & set(self.deferred_patch_ids)
        ):
            raise ValueError("patch outcome lists must be disjoint")
        return self
