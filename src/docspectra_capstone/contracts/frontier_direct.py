"""Strict contracts for the matched bounded Frontier Direct condition."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from .base import ContractModel, omit_default_fields
from .core import (
    ACTION_SPACES,
    APPEND_ONLY_ACTION_SPACE,
    CandidateStatus,
    PatchType,
    RiskLevel,
    TargetPathProvenance,
)
from .execution import (
    StructuredOutputArrayProperty,
    StructuredOutputObjectSchema,
    StructuredOutputStringProperty,
)


FRONTIER_DIRECT_TASK_ID = "frontier-direct-task-v1"
FRONTIER_DIRECT_SCOPE_ID = "frontier-direct-scope-v1"
FRONTIER_DIRECT_TASK_TEXT = (
    "Inspect only the supplied bounded repository evidence. Propose accurate, "
    "necessary documentation improvements within the allowed files and supplied "
    "change budget. Improve clarity, completeness, consistency, and navigability "
    "while preserving supported technical meaning, commands, APIs, and safety "
    "constraints. Ground every change in the supplied repository evidence; do "
    "not speculate or invent unsupported behavior. Return only bounded patch "
    "proposals in the required schema. You are not given, and must not infer, "
    "metric findings, optimization targets, evaluation questions, gold answers, "
    "retrieved contexts, or evaluation outcomes."
)


def frontier_direct_output_schema(
    action_space: str = APPEND_ONLY_ACTION_SPACE,
) -> StructuredOutputObjectSchema:
    """Return the exact provider payload schema for Frontier Direct authoring.

    The append-only space keeps the EXP-1 five-field patch object byte for
    byte; an in-place space (S027) adds ``patch_type`` (enum of the space's
    actions), ``target_heading``, and ``link_target`` to every patch object.
    """

    properties = {
        "addition": StructuredOutputStringProperty(),
        "path": StructuredOutputStringProperty(),
        "rationale": StructuredOutputStringProperty(),
        "risk_level": StructuredOutputStringProperty(
            enum=[level.value for level in RiskLevel]
        ),
        "summary": StructuredOutputStringProperty(),
    }
    if action_space != APPEND_ONLY_ACTION_SPACE:
        if action_space not in ACTION_SPACES:
            raise ValueError(f"unknown action space: {action_space}")
        properties["link_target"] = StructuredOutputStringProperty()
        properties["patch_type"] = StructuredOutputStringProperty(
            enum=[item.value for item in ACTION_SPACES[action_space]]
        )
        properties["target_heading"] = StructuredOutputStringProperty()
    patch_schema = StructuredOutputObjectSchema(
        properties=properties,
        required=sorted(properties),
    )
    return StructuredOutputObjectSchema(
        properties={
            "patches": StructuredOutputArrayProperty(items=patch_schema),
        },
        required=["patches"],
    )


class FrontierDirectConfigSource(ContractModel):
    schema_version: Literal["docspectra.frontier_direct_config.v1"]
    task_id: Literal["frontier-direct-task-v1"]
    task_text: str
    scope_policy_id: Literal["frontier-direct-scope-v1"]
    matching_reference_condition: Literal["combined"]
    ranking_fields: list[str]
    rank_algorithm: Literal["sha256_canonical_json"]
    presentation_order: Literal["normalized_lexical_path"]
    author_request_count: Literal[1]
    style_constraints: list[str]
    safety_constraints: list[str]

    @model_validator(mode="after")
    def validate_frozen_policy(self) -> "FrontierDirectConfigSource":
        if self.task_text != FRONTIER_DIRECT_TASK_TEXT:
            raise ValueError("frontier-direct-task-v1 wording changed")
        if self.ranking_fields != [
            "source_identity",
            "corpus_id",
            "paired_seed",
            "normalized_path",
        ]:
            raise ValueError("frontier-direct-scope-v1 ranking fields changed")
        for field in ("style_constraints", "safety_constraints"):
            values = getattr(self, field)
            if not values or values != sorted(set(values)):
                raise ValueError(f"{field} must be sorted and unique")
        return self


class FrontierDirectPolicyIdentity(ContractModel):
    schema_version: Literal["docspectra.frontier_direct_policy_identity.v1"]
    task_id: Literal["frontier-direct-task-v1"]
    task_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope_policy_id: Literal["frontier-direct-scope-v1"]
    scope_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    matching_reference_condition: Literal["combined"]


class FrontierDirectBudget(ContractModel):
    candidate_cap: int = Field(ge=1)
    context_budget_tokens: int = Field(ge=1)
    max_input_tokens: int = Field(ge=1)
    max_output_tokens: int = Field(ge=0)
    max_total_tokens: int = Field(ge=1)
    max_model_runtime_ms: float = Field(ge=0.0)
    max_wall_seconds: float = Field(gt=0.0)
    max_attempts_per_task: int = Field(ge=1)
    provider_max_attempts: int = Field(ge=1)
    max_approved_patches: int = Field(ge=1)
    max_modified_lines_per_patch: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_totals(self) -> "FrontierDirectBudget":
        if self.max_input_tokens + self.max_output_tokens > self.max_total_tokens:
            raise ValueError("direct token components exceed max_total_tokens")
        return self


class FrontierDirectMatchProfile(ContractModel):
    condition_id: Literal["combined", "frontier_direct"]
    model_policy_id: str
    model_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_revision: str
    source_identity: str
    corpus_id: str
    corpus_snapshot_id: str
    repository_evidence_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    governance_prompt_bundle_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    budget: FrontierDirectBudget
    editor_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    supervisor_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    branch_treatment: str
    evaluation_treatment: str


class FrontierDirectMatchRecord(ContractModel):
    schema_version: Literal["docspectra.frontier_direct_match.v1"]
    reference_condition: Literal["combined"]
    reference: FrontierDirectMatchProfile
    direct: FrontierDirectMatchProfile
    matched_fields: list[str]
    intentional_difference: Literal["task_without_metric_generated_findings"]
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_exact_match(self) -> "FrontierDirectMatchRecord":
        if self.reference.condition_id != "combined":
            raise ValueError("reference profile must be combined")
        if self.direct.condition_id != "frontier_direct":
            raise ValueError("direct profile must be frontier_direct")
        reference = self.reference.model_dump(
            mode="json", exclude={"condition_id", "metadata"}
        )
        direct = self.direct.model_dump(
            mode="json", exclude={"condition_id", "metadata"}
        )
        differing = sorted(
            key for key in set(reference) | set(direct)
            if reference.get(key) != direct.get(key)
        )
        if differing:
            raise ValueError(
                "frontier-direct matching fields differ: " + ", ".join(differing)
            )
        if self.matched_fields != sorted(reference):
            raise ValueError("matched_fields must enumerate every compared field")
        payload = self.model_dump(
            mode="json", exclude={"manifest_hash", "metadata"}
        )
        from docspectra_capstone.artifacts import sha256_json

        if self.manifest_hash != sha256_json(payload):
            raise ValueError("frontier direct match manifest_hash does not match")
        return self


class FrontierDirectEvidenceDocument(ContractModel):
    path: str
    content: str
    context_tokens: int = Field(ge=0)


class FrontierDirectAuthorRequest(ContractModel):
    """The complete model-adapter payload; private scope metadata is excluded."""

    schema_version: Literal["docspectra.frontier_direct_author_request.v1"]
    request_id: str
    task_id: Literal["frontier-direct-task-v1"]
    task_text: str
    source_identity: str
    corpus_id: str
    allowed_files: list[FrontierDirectEvidenceDocument]
    style_constraints: list[str]
    safety_constraints: list[str]
    change_budget: FrontierDirectBudget

    @model_validator(mode="after")
    def validate_payload(self) -> "FrontierDirectAuthorRequest":
        if self.task_text != FRONTIER_DIRECT_TASK_TEXT:
            raise ValueError("direct author task wording changed")
        paths = [item.path for item in self.allowed_files]
        if not paths or paths != sorted(set(paths)):
            raise ValueError("direct evidence paths must be lexical and unique")
        if len(paths) > self.change_budget.candidate_cap:
            raise ValueError("direct evidence exceeds the matched candidate cap")
        if sum(item.context_tokens for item in self.allowed_files) > (
            self.change_budget.context_budget_tokens
        ):
            raise ValueError("direct evidence exceeds the matched context budget")
        return self


class FrontierDirectPatchDraft(ContractModel):
    path: str
    addition: str
    summary: str
    rationale: str
    risk_level: RiskLevel = RiskLevel.LOW
    # S027: the in-place action fields; absent (append) for every EXP-1 draft.
    patch_type: PatchType = PatchType.APPEND_V1
    target_heading: str | None = None
    link_target: str | None = None

    @model_serializer(mode="wrap")
    def serialize_without_default_action(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, ("patch_type", "target_heading", "link_target"))  # type: ignore[operator]


class FrontierDirectRawAuthorResponse(ContractModel):
    """Parsed provider payload before path admission or canonical ordering."""

    schema_version: Literal["docspectra.frontier_direct_author_response.v1"]
    request_id: str
    patches: list[FrontierDirectPatchDraft]


class FrontierDirectAuthorResponse(ContractModel):
    schema_version: Literal["docspectra.frontier_direct_author_response.v1"]
    request_id: str
    patches: list[FrontierDirectPatchDraft]

    @model_validator(mode="after")
    def validate_patches(self) -> "FrontierDirectAuthorResponse":
        paths = [item.path for item in self.patches]
        if paths != sorted(set(paths)):
            raise ValueError("direct response paths must be sorted and unique")
        return self


class FrontierDirectResponseAdmission(ContractModel):
    """Self-hashed evidence for the one raw-to-canonical response boundary."""

    schema_version: Literal["docspectra.frontier_direct_response_admission.v1"]
    policy_id: Literal["frontier-direct-response-canonicalization-v1"]
    policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_id: str
    verdict: Literal["accepted", "rejected"]
    reason: str
    raw_response_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_paths: list[str]
    canonical_paths: list[str]
    canonical_response_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_admission(self) -> "FrontierDirectResponseAdmission":
        if self.verdict == "accepted":
            if not self.canonical_response_hash:
                raise ValueError("accepted direct response lacks canonical hash")
            if self.canonical_paths != sorted(set(self.canonical_paths)):
                raise ValueError("accepted direct response paths are not canonical")
        elif self.canonical_response_hash is not None or self.canonical_paths:
            raise ValueError("rejected direct response cannot claim canonical output")
        from docspectra_capstone.artifacts import sha256_json

        payload = self.model_dump(
            mode="json", exclude={"manifest_hash", "metadata"}
        )
        if self.manifest_hash != sha256_json(payload):
            raise ValueError("frontier direct admission manifest_hash does not match")
        return self


class FrontierDirectCandidate(ContractModel):
    schema_version: Literal["docspectra.frontier_direct_candidate.v1"]
    candidate_id: str
    finding_ids: list[str] = Field(default_factory=list)
    corpus_id: str
    lane: None = None
    path: str
    target_id: str
    priority: int = Field(ge=0)
    status: CandidateStatus
    direct_task_id: Literal["frontier-direct-task-v1"]
    scope_policy_id: Literal["frontier-direct-scope-v1"]
    target_provenance: TargetPathProvenance

    @model_validator(mode="after")
    def validate_finding_free(self) -> "FrontierDirectCandidate":
        if self.finding_ids:
            raise ValueError("direct candidates cannot carry finding IDs")
        if (
            self.target_provenance.path != self.path
            or self.target_provenance.target_id != self.target_id
        ):
            raise ValueError("direct candidate target provenance does not match")
        return self


class FrontierDirectScopePath(ContractModel):
    path: str
    rank_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected: bool


class FrontierDirectScopeRecord(ContractModel):
    schema_version: Literal["docspectra.frontier_direct_scope_record.v1"]
    policy_id: Literal["frontier-direct-scope-v1"]
    source_identity: str
    corpus_id: str
    paired_seed: int
    eligible_path_count: int = Field(ge=1)
    candidate_cap: int = Field(ge=1)
    ranked_paths: list[FrontierDirectScopePath]
    selected_paths_lexical: list[str]
    packed_paths_lexical: list[str]
    context_budget_tokens: int = Field(ge=1)
    context_tokens_used: int = Field(ge=0)
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_scope(self) -> "FrontierDirectScopeRecord":
        paths = [item.path for item in self.ranked_paths]
        if len(paths) != self.eligible_path_count or len(paths) != len(set(paths)):
            raise ValueError("direct ranked path inventory is incomplete")
        selected = sorted(item.path for item in self.ranked_paths if item.selected)
        if selected != self.selected_paths_lexical:
            raise ValueError("direct selected path inventory does not match ranks")
        if self.selected_paths_lexical != sorted(self.selected_paths_lexical):
            raise ValueError("direct selected paths must be lexical")
        if self.packed_paths_lexical != sorted(self.packed_paths_lexical):
            raise ValueError("direct packed paths must be lexical")
        if not set(self.packed_paths_lexical).issubset(self.selected_paths_lexical):
            raise ValueError("direct packed paths must be selected")
        if self.context_tokens_used > self.context_budget_tokens:
            raise ValueError("direct packed context exceeds budget")
        from docspectra_capstone.artifacts import sha256_json

        payload = self.model_dump(
            mode="json", exclude={"manifest_hash", "metadata"}
        )
        if self.manifest_hash != sha256_json(payload):
            raise ValueError("frontier direct scope manifest_hash does not match")
        return self
