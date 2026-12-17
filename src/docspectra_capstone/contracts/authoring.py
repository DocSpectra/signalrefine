"""Typed policy and payload contracts for bounded author/editor negotiation."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
import hashlib
import json
from typing import Any

from pydantic import Field, JsonValue, model_serializer, model_validator

from .base import ContractModel, omit_default_fields
from .core import (
    ACTION_SPACES,
    APPEND_ONLY_ACTION_SPACE,
    DOCSTYLE_ACTION_SPACE,
    LINK_ONLY_ACTION_SPACE,
    LINK_REPAIR_ACTION_SPACE,
    V2_ACTION_SPACES,
    DirectWorkflowProvenance,
    EditorDecision,
    EvidenceRecord,
    PatchProposal,
    PatchType,
    ResearchOutcome,
    RiskLevel,
    WorkflowProvenance,
)
from .execution import (
    StructuredOutputArrayProperty,
    StructuredOutputObjectSchema,
    StructuredOutputStringProperty,
)
from .refinement_v2 import (
    AuthorDiagnosis,
    AuthorIntervention,
    BeforeAfter,
    DeficiencyType,
    DiagnosisOutcome,
    InterventionAction,
    REFINEMENT_POLICY_V2,
    RoutedEvidence,
    ContentExcerptEvidence,
    DOCSTYLE_ACTIONS,
    DOCSTYLE_DEFICIENCIES,
    StructuralEvidence,
    TargetContext,
)


AUTHOR_RESPONSE_FIELDS_V1 = ("addition", "rationale", "summary")
AUTHOR_RESPONSE_FIELDS_V2 = (
    "link_target", "patch_type", "rationale", "summary", "target_heading", "text",
)
# S038: the link-only space's three-field decision object. The model links
# the planned mention or withdraws it; it constructs nothing else.
AUTHOR_RESPONSE_FIELDS_V3 = ("decision", "rationale", "summary")
# S050: the link-repair space's diagnosis + intervention object (spec §5);
# the two nested objects are typed by ``contracts.refinement_v2``.
AUTHOR_RESPONSE_FIELDS_V4 = ("diagnosis", "intervention", "rationale", "summary")
AUTHOR_RESPONSE_FIELD_TYPES_V4 = {
    "diagnosis": "object", "intervention": "object", "rationale": "string", "summary": "string",
}
LINK_DECISION_LINK = "link"
LINK_DECISION_WITHDRAW = "withdraw"
LINK_DECISIONS = (LINK_DECISION_LINK, LINK_DECISION_WITHDRAW)
DETERMINISTIC_LINK_AUTHOR_ADAPTER = "deterministic_link_author"


def governed_author_output_schema(
    action_space: str = APPEND_ONLY_ACTION_SPACE,
) -> StructuredOutputObjectSchema:
    """Return the exact provider payload schema for one governed author call.

    The append-only space keeps the EXP-1 three-field object byte for byte;
    an in-place space (S027) requests the six-field object whose
    ``patch_type`` enum is exactly the space's actions.
    """

    if action_space == APPEND_ONLY_ACTION_SPACE:
        return StructuredOutputObjectSchema(
            properties={
                "addition": StructuredOutputStringProperty(),
                "rationale": StructuredOutputStringProperty(),
                "summary": StructuredOutputStringProperty(),
            },
            required=["addition", "rationale", "summary"],
        )
    if action_space not in ACTION_SPACES:
        raise ValueError(f"unknown action space: {action_space}")
    if action_space == LINK_ONLY_ACTION_SPACE:
        return StructuredOutputObjectSchema(
            properties={
                "decision": StructuredOutputStringProperty(enum=list(LINK_DECISIONS)),
                "rationale": StructuredOutputStringProperty(),
                "summary": StructuredOutputStringProperty(),
            },
            required=list(AUTHOR_RESPONSE_FIELDS_V3),
        )
    if action_space == LINK_REPAIR_ACTION_SPACE:
        return link_repair_author_output_schema()
    if action_space == DOCSTYLE_ACTION_SPACE:
        return docstyle_author_output_schema()
    return StructuredOutputObjectSchema(
        properties={
            "link_target": StructuredOutputStringProperty(),
            "patch_type": StructuredOutputStringProperty(
                enum=[item.value for item in ACTION_SPACES[action_space]]
            ),
            "rationale": StructuredOutputStringProperty(),
            "summary": StructuredOutputStringProperty(),
            "target_heading": StructuredOutputStringProperty(),
            "text": StructuredOutputStringProperty(),
        },
        required=list(AUTHOR_RESPONSE_FIELDS_V2),
    )


def link_repair_author_output_schema() -> StructuredOutputObjectSchema:
    """S050: the v2 author object -- diagnosis, intervention, summary, rationale."""

    ids = StructuredOutputArrayProperty(items=StructuredOutputStringProperty())
    diagnosis = StructuredOutputObjectSchema(
        properties={
            "content_evidence_ids": ids,
            "deficiency_type": StructuredOutputStringProperty(enum=[item.value for item in DeficiencyType]),
            "description": StructuredOutputStringProperty(),
            "diagnostic_evidence_ids": ids,
            "outcome": StructuredOutputStringProperty(enum=[item.value for item in DiagnosisOutcome]),
            "target_object_id": StructuredOutputStringProperty(),
        },
        required=["content_evidence_ids", "deficiency_type", "description", "diagnostic_evidence_ids",
                  "outcome", "target_object_id"],
    )
    operands = StructuredOutputObjectSchema(
        properties={name: StructuredOutputStringProperty()
                    for name in ("anchor_line", "anchor_text", "fragment", "link_target", "target_heading", "text")},
        required=["anchor_line", "anchor_text", "fragment", "link_target", "target_heading", "text"],
    )
    intervention = StructuredOutputObjectSchema(
        properties={
            "action": StructuredOutputStringProperty(enum=[item.value for item in InterventionAction]),
            "operands": operands,
            "target_object_id": StructuredOutputStringProperty(),
        },
        required=["action", "operands", "target_object_id"],
    )
    return StructuredOutputObjectSchema(
        properties={
            "diagnosis": diagnosis,
            "intervention": intervention,
            "rationale": StructuredOutputStringProperty(),
            "summary": StructuredOutputStringProperty(),
        },
        required=list(AUTHOR_RESPONSE_FIELDS_V4),
    )


def docstyle_author_output_schema() -> StructuredOutputObjectSchema:
    """S051a: the ``docstyle_v1`` author object -- the v2 diagnosis + intervention shape with the
    docstyle deficiencies and actions; operands are ``text`` (specify) and ``items`` (enumerate)."""

    ids = StructuredOutputArrayProperty(items=StructuredOutputStringProperty())
    diagnosis = StructuredOutputObjectSchema(
        properties={
            "content_evidence_ids": ids,
            "deficiency_type": StructuredOutputStringProperty(
                enum=[*[item.value for item in DOCSTYLE_DEFICIENCIES], DeficiencyType.UNSUPPORTED_OR_UNREPAIRABLE.value]),
            "description": StructuredOutputStringProperty(),
            "diagnostic_evidence_ids": ids,
            "outcome": StructuredOutputStringProperty(enum=[item.value for item in DiagnosisOutcome]),
            "target_object_id": StructuredOutputStringProperty(),
        },
        required=["content_evidence_ids", "deficiency_type", "description", "diagnostic_evidence_ids",
                  "outcome", "target_object_id"],
    )
    operands = StructuredOutputObjectSchema(
        properties={"items": StructuredOutputArrayProperty(items=StructuredOutputStringProperty()),
                    "text": StructuredOutputStringProperty()},
        required=["items", "text"],
    )
    intervention = StructuredOutputObjectSchema(
        properties={
            "action": StructuredOutputStringProperty(
                enum=[*[item.value for item in DOCSTYLE_ACTIONS], InterventionAction.NONE.value]),
            "operands": operands,
            "target_object_id": StructuredOutputStringProperty(),
        },
        required=["action", "operands", "target_object_id"],
    )
    return StructuredOutputObjectSchema(
        properties={
            "diagnosis": diagnosis,
            "intervention": intervention,
            "rationale": StructuredOutputStringProperty(),
            "summary": StructuredOutputStringProperty(),
        },
        required=list(AUTHOR_RESPONSE_FIELDS_V4),
    )


def link_repair_editor_output_schema() -> StructuredOutputObjectSchema:
    """S050: the semantic editor's object (existing decision and objection vocabularies)."""

    from .core import EditorDecisionType, EditorObjectionType

    return StructuredOutputObjectSchema(
        properties={
            "decision": StructuredOutputStringProperty(enum=[
                EditorDecisionType.ACCEPT_RECOMMENDED.value, EditorDecisionType.REVISE_RECOMMENDED.value,
                EditorDecisionType.REJECT_RECOMMENDED.value]),
            "evidence_assessment": StructuredOutputStringProperty(),
            "objections": StructuredOutputArrayProperty(items=StructuredOutputStringProperty(
                enum=[item.value for item in EditorObjectionType])),
            "required_changes": StructuredOutputArrayProperty(items=StructuredOutputStringProperty()),
            "risk_assessment": StructuredOutputStringProperty(),
        },
        required=["decision", "evidence_assessment", "objections", "required_changes", "risk_assessment"],
    )


def link_repair_revision_output_schema(action_space: str = LINK_REPAIR_ACTION_SPACE) -> StructuredOutputObjectSchema:
    """S050: the author's revision object -- a complete replacement intervention or a withdrawal.

    S051a: under ``docstyle_v1`` the intervention object is the docstyle author's.
    """

    intervention = governed_author_output_schema(action_space).properties["intervention"]
    return StructuredOutputObjectSchema(
        properties={
            "changes_made": StructuredOutputArrayProperty(items=StructuredOutputStringProperty()),
            "intervention": intervention,
            "response_rationale": StructuredOutputStringProperty(),
            "response_type": StructuredOutputStringProperty(enum=["revise_patch", "withdraw_patch"]),
        },
        required=["changes_made", "intervention", "response_rationale", "response_type"],
    )


class NegotiationStatus(str, Enum):
    ACCEPT_RECOMMENDED = "accept_recommended"
    REVISION_RECOMMENDED = "revision_recommended"
    REJECT_RECOMMENDED = "reject_recommended"
    MORE_RESEARCH_REQUIRED = "more_research_required"
    ESCALATED = "escalated"
    WITHDRAWN = "withdrawn"


class AuthoringPolicySource(ContractModel):
    schema_version: str
    policy_name: str
    policy_version: str
    adapter: str
    prompt_bundle_version: str
    max_rounds: int = Field(ge=1, le=3)
    max_modified_lines: int = Field(ge=1, le=500)
    allowed_patch_types: list[str]
    forbidden_claim_terms: list[str]
    author_prompt: str
    editor_prompt: str
    revision_prompt: str
    # S027: the refinement action space this policy admits and, optionally,
    # the tracked prompt bundle file whose text ``load_authoring_policy``
    # splices into ``author_prompt`` (the content hash covers the spliced text).
    action_space: str = APPEND_ONLY_ACTION_SPACE
    author_prompt_file: str | None = None

    @model_validator(mode="after")
    def validate_policy(self) -> "AuthoringPolicySource":
        if self.adapter not in {"deterministic_stub", "personal_ollama_author",
                                DETERMINISTIC_LINK_AUTHOR_ADAPTER}:
            raise ValueError(
                "authoring adapter must be deterministic_stub, "
                f"personal_ollama_author or {DETERMINISTIC_LINK_AUTHOR_ADAPTER}"
            )
        if self.adapter == DETERMINISTIC_LINK_AUTHOR_ADAPTER and self.action_space != LINK_ONLY_ACTION_SPACE:
            # S038: the rule arm's adapter reads the planned pair and calls no
            # model; it is admitted only under the link-only space.
            raise ValueError("deterministic_link_author requires link_only_v1")
        if self.action_space not in ACTION_SPACES:
            raise ValueError(f"unknown authoring action space: {self.action_space}")
        # S050: the round count is action-space-specific -- three for every
        # existing space (S008, byte-identical), two for link_repair_v2
        # (author/editor, optionally revision/editor; spec §7).
        # S051a: ``docstyle_v1`` is a v2 space too (two rounds).
        expected_rounds = 2 if self.action_space in V2_ACTION_SPACES else 3
        if self.max_rounds != expected_rounds:
            raise ValueError(
                f"max_rounds must be {expected_rounds} for action space {self.action_space}"
                + ("" if self.action_space in V2_ACTION_SPACES else " (S008)")
            )
        for field in (
            "allowed_patch_types",
            "forbidden_claim_terms",
        ):
            values = getattr(self, field)
            if not values or values != sorted(set(values)):
                raise ValueError(f"{field} must be non-empty, sorted, and unique")
        if not all(
            prompt.strip()
            for prompt in (
                self.author_prompt,
                self.editor_prompt,
                self.revision_prompt,
            )
        ):
            raise ValueError("all role prompts must be non-empty")
        return self

    @model_serializer(mode="wrap")
    def serialize_without_default_action(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, ("action_space", "author_prompt_file"))  # type: ignore[operator]


class AuthoringPolicyIdentity(ContractModel):
    schema_version: str
    policy_id: str
    policy_name: str
    policy_version: str
    prompt_bundle_id: str
    prompt_bundle_version: str
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class PatchWhitespaceNormalizationPolicy(ContractModel):
    schema_version: str = "docspectra.patch_whitespace_normalization_policy.v1"
    policy_id: str
    policy_version: str
    removed_code_points: list[str]
    scope: str
    markdown_hard_break_limitation: bool
    policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_policy(self) -> "PatchWhitespaceNormalizationPolicy":
        if self.removed_code_points != ["U+0009", "U+0020"]:
            raise ValueError(
                "normalization may remove only terminal U+0009 and U+0020"
            )
        payload = self.model_dump(
            mode="json",
            exclude={"policy_hash", "metadata"},
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.policy_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("normalization policy_hash does not match")
        return self


class PatchWhitespaceNormalizationAudit(ContractModel):
    schema_version: str = "docspectra.patch_whitespace_normalization_audit.v1"
    normalization_id: str
    policy_id: str
    policy_version: str
    policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_id: str
    patch_id: str
    path: str
    raw_model_response_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalized_proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalized_diff_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_model_identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_model_identity_pre_record_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_model_identity_post_record_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    affected_line_count: int = Field(ge=0)
    removed_space_count: int = Field(ge=0)
    removed_tab_count: int = Field(ge=0)
    markdown_hard_break_line_count: int = Field(ge=0)
    audit_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_audit(self) -> "PatchWhitespaceNormalizationAudit":
        removed = self.removed_space_count + self.removed_tab_count
        if (self.affected_line_count == 0) != (removed == 0):
            raise ValueError(
                "affected-line count and removed-character counts disagree"
            )
        if self.markdown_hard_break_line_count > self.affected_line_count:
            raise ValueError(
                "Markdown hard-break count cannot exceed affected lines"
            )
        payload = self.model_dump(
            mode="json",
            exclude={"audit_hash", "metadata"},
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.audit_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("normalization audit_hash does not match")
        return self


class AuthorCallContext(ContractModel):
    """Typed scientific/source context bound to one author call."""

    schema_version: str = "docspectra.author_call_context.v1"
    experiment_id: str
    block_id: str
    seed: int
    condition_id: str
    condition_execution_id: str
    source_identity_id: str
    upstream_source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    upstream_source_tree: str = Field(pattern=r"^[0-9a-f]{40}$")
    translated_execution_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    translated_execution_tree: str = Field(pattern=r"^[0-9a-f]{40}$")
    corpus_id: str


class AuthorResponseParserPolicy(ContractModel):
    schema_version: str = "docspectra.author_response_parser_policy.v1"
    policy_id: str
    policy_version: str
    encoding: str
    bom_allowed: bool
    duplicate_fields_allowed: bool
    required_fields: list[str]
    unexpected_fields_allowed: bool
    field_types: dict[str, str]
    policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_parser_policy(self) -> "AuthorResponseParserPolicy":
        frozen_field_sets = (list(AUTHOR_RESPONSE_FIELDS_V1), list(AUTHOR_RESPONSE_FIELDS_V2),
                             list(AUTHOR_RESPONSE_FIELDS_V3), list(AUTHOR_RESPONSE_FIELDS_V4))
        expected_types = (
            AUTHOR_RESPONSE_FIELD_TYPES_V4
            if self.required_fields == list(AUTHOR_RESPONSE_FIELDS_V4)
            else {name: "string" for name in self.required_fields}
        )
        if (
            self.encoding != "utf-8"
            or self.bom_allowed
            or self.duplicate_fields_allowed
            or self.unexpected_fields_allowed
            or self.required_fields not in frozen_field_sets
            or self.field_types != expected_types
        ):
            raise ValueError("author response parser policy is not the frozen policy")
        payload = self.model_dump(
            mode="json", exclude={"policy_hash", "metadata"}
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.policy_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("author parser policy_hash does not match")
        return self


PARSED_AUTHOR_RESPONSE_V2_FIELDS = frozenset({"patch_type", "target_heading", "link_target"})
PARSED_AUTHOR_RESPONSE_V3_FIELDS = frozenset({"decision"})
PARSED_AUTHOR_RESPONSE_V4_FIELDS = frozenset({"diagnosis", "intervention"})


class ParsedAuthorResponse(ContractModel):
    schema_version: str = "docspectra.parsed_author_response.v1"
    parsed_response_id: str
    addition: str
    summary: str
    rationale: str
    parser_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_text_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    parsed_response_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    # S027 (schema v2): the in-place action fields; ``addition`` carries the
    # v2 ``text``. A v1 response never carries them and hashes as before.
    patch_type: PatchType | None = None
    target_heading: str | None = None
    link_target: str | None = None
    # S038 (schema v3): the link-only decision; ``addition`` is empty.
    decision: str | None = None
    # S050 (schema v4): the diagnosis and the bounded intervention;
    # ``addition`` carries the intervention's ``text`` operand.
    diagnosis: AuthorDiagnosis | None = None
    intervention: AuthorIntervention | None = None

    @model_serializer(mode="wrap")
    def serialize_without_v2_fields(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, tuple(sorted(PARSED_AUTHOR_RESPONSE_V2_FIELDS
                                                                       | PARSED_AUTHOR_RESPONSE_V3_FIELDS
                                                                       | PARSED_AUTHOR_RESPONSE_V4_FIELDS)))  # type: ignore[operator]

    @model_validator(mode="after")
    def validate_parsed_response(self) -> "ParsedAuthorResponse":
        v2 = self.schema_version == "docspectra.parsed_author_response.v2"
        v3 = self.schema_version == "docspectra.parsed_author_response.v3"
        v4 = self.schema_version == "docspectra.parsed_author_response.v4"
        if not v2 and any(
            getattr(self, name) is not None for name in PARSED_AUTHOR_RESPONSE_V2_FIELDS
        ):
            raise ValueError("a v1 parsed author response carries no action fields")
        if v2 and self.patch_type is None:
            raise ValueError("a v2 parsed author response names its patch_type")
        if v3 != (self.decision is not None) or (v3 and (self.decision not in LINK_DECISIONS or self.addition)):
            raise ValueError("a v3 parsed author response names its link decision and nothing else")
        if v4 != (self.diagnosis is not None and self.intervention is not None) or (
                not v4 and (self.diagnosis is not None or self.intervention is not None)):
            raise ValueError("a v4 parsed author response names its diagnosis and intervention")
        payload = self.model_dump(
            mode="json",
            exclude={"parsed_response_id", "parsed_response_hash", "metadata"}
            | (set() if v2 else PARSED_AUTHOR_RESPONSE_V2_FIELDS)
            | (set() if v3 else PARSED_AUTHOR_RESPONSE_V3_FIELDS)
            | (set() if v4 else PARSED_AUTHOR_RESPONSE_V4_FIELDS),
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        if self.parsed_response_hash != digest:
            raise ValueError("parsed_response_hash does not match")
        if self.parsed_response_id != f"parsed_author_response_{digest[:24]}":
            raise ValueError("parsed_response_id does not match")
        return self


class AuthorProposalArtifact(ContractModel):
    schema_version: str = "docspectra.author_proposal_artifact.v1"
    stage: str
    addition: str
    summary: str
    rationale: str
    proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_proposal_hash(self) -> "AuthorProposalArtifact":
        if self.stage not in {"raw", "normalized"}:
            raise ValueError("proposal stage must be raw or normalized")
        payload = self.model_dump(
            mode="json", exclude={"proposal_hash", "metadata"}
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.proposal_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("proposal_hash does not match")
        return self


class FinalDiffArtifact(ContractModel):
    schema_version: str = "docspectra.final_diff_artifact.v1"
    path: str
    unified_diff: str
    diff_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_diff_hash(self) -> "FinalDiffArtifact":
        if self.diff_hash != hashlib.sha256(
            self.unified_diff.encode("utf-8")
        ).hexdigest():
            raise ValueError("diff_hash does not match exact UTF-8 unified diff")
        return self


class PatchRevisionAudit(ContractModel):
    schema_version: str = "docspectra.patch_revision_audit.v1"
    revision_response_id: str
    prior_patch_id: str
    prior_patch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    revised_patch_id: str
    revised_patch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    revised_diff_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    audit_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_revision_audit(self) -> "PatchRevisionAudit":
        if self.prior_patch_id == self.revised_patch_id:
            raise ValueError("a changed diff requires a new patch identity")
        payload = self.model_dump(mode="json", exclude={"audit_hash", "metadata"})
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.audit_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("patch revision audit_hash does not match")
        return self


class AuthorTransformationManifest(ContractModel):
    schema_version: str = "docspectra.author_transformation_manifest.v1"
    transformation_id: str
    terminal_status: str
    experiment_id: str
    block_id: str
    seed: int
    condition_id: str
    condition_execution_id: str
    source_identity_id: str
    upstream_source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    upstream_source_tree: str = Field(pattern=r"^[0-9a-f]{40}$")
    translated_execution_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    translated_execution_tree: str = Field(pattern=r"^[0-9a-f]{40}$")
    corpus_id: str
    candidate_id: str
    request_id: str
    patch_id: str
    patch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    parser_policy_id: str
    parser_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalization_policy_id: str
    normalization_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_paths: dict[str, str]
    artifact_hashes: dict[str, str]
    edge_hashes: dict[str, str]
    identity_references: dict[str, str]
    identity_dag: dict[str, JsonValue]
    identity_dag_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_manifest(self) -> "AuthorTransformationManifest":
        if self.terminal_status != "completed":
            raise ValueError("retained author transformation must be completed")
        if not self.artifact_paths or set(self.artifact_paths) != set(
            self.artifact_hashes
        ):
            raise ValueError("author artifact path/hash inventories must match")
        if len(set(self.artifact_paths.values())) != len(self.artifact_paths):
            raise ValueError("author artifact paths must be unique")
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in [
                *self.artifact_hashes.values(),
                *self.edge_hashes.values(),
            ]
        ):
            raise ValueError("author transformation hashes must be SHA-256")
        from docspectra_capstone.identity import IdentityDag

        dag = IdentityDag.model_validate_json(
            json.dumps(
                self.identity_dag,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        if dag.manifest_hash != self.identity_dag_manifest_hash:
            raise ValueError("author identity DAG manifest hash does not match")
        expected_references = {
            node.role.value: node.identity_id for node in dag.nodes
        }
        if self.identity_references != expected_references:
            raise ValueError("author identity reference inventory does not match DAG")
        expected_edges = {edge.policy_id: edge.self_hash for edge in dag.edges}
        if self.edge_hashes != expected_edges:
            raise ValueError("author transformation edge inventory does not match DAG")
        payload = self.model_dump(
            mode="json", exclude={"manifest_hash", "metadata"}
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.manifest_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("author transformation manifest_hash does not match")
        return self


class AuthorTransformationReplaySummary(ContractModel):
    schema_version: str = "docspectra.author_transformation_replay.v1"
    transformation_id: str
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    identity_dag_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    completed_journal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_response_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_text_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    parsed_response_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalization_audit_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalized_proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    final_diff_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    final_patch_id: str
    final_patch_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    unbound_edges: list[str]
    summary_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_summary(self) -> "AuthorTransformationReplaySummary":
        if self.unbound_edges:
            raise ValueError("author replay contains unbound edges")
        payload = self.model_dump(
            mode="json", exclude={"summary_hash", "metadata"}
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.summary_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("author replay summary_hash does not match")
        return self


class EvidenceCitation(ContractModel):
    evidence_id: str
    source_path: str
    repository_commit: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    excerpt: str
    claim_supported: str
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_range(self) -> "EvidenceCitation":
        if self.end_line < self.start_line:
            raise ValueError("evidence citation end_line cannot precede start_line")
        return self


class AuthorRolePayload(ContractModel):
    schema_version: str = "docspectra.author_payload.v1"
    candidate_id: str
    corpus_id: str
    path: str
    issue_type: str
    objective: str
    required_evidence: list[str]
    finding_ids: list[str]
    research_id: str
    research_result: ResearchOutcome
    research_claims: list[str]
    evidence: list[EvidenceCitation]
    source_context: str
    workflow_provenance: WorkflowProvenance
    # S050 (v2): the prepared object, the routed evidence and the
    # corpus-structure product evidence; a v1 payload never carries them and
    # serializes byte-identically to before.
    refinement_policy: str | None = None
    target_context: TargetContext | None = None
    diagnostic_evidence: list[RoutedEvidence] | None = None
    product_evidence: list[StructuralEvidence | ContentExcerptEvidence] | None = None
    editorial_policy: list[RoutedEvidence] | None = None

    @model_serializer(mode="wrap")
    def serialize_without_v2_fields(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, V2_PAYLOAD_FIELDS)  # type: ignore[operator]

    @model_validator(mode="after")
    def validate_payload(self) -> "AuthorRolePayload":
        if self.finding_ids != sorted(set(self.finding_ids)):
            raise ValueError("author finding_ids must be sorted and unique")
        evidence_ids = [item.evidence_id for item in self.evidence]
        if evidence_ids != sorted(set(evidence_ids)):
            raise ValueError("author evidence must be ID-sorted and unique")
        if self.research_result == ResearchOutcome.SUPPORTED and not self.evidence:
            raise ValueError("supported author payload requires evidence")
        _validate_v2_fields(self)
        return self


V2_PAYLOAD_FIELDS = ("refinement_policy", "target_context", "diagnostic_evidence", "product_evidence",
                     "editorial_policy")


def _validate_v2_fields(payload: Any) -> None:
    v2 = payload.refinement_policy is not None
    carried = [name for name in V2_PAYLOAD_FIELDS[1:] if getattr(payload, name) is not None]
    if v2 and (payload.refinement_policy != REFINEMENT_POLICY_V2 or payload.target_context is None):
        raise ValueError("a v2 payload names refinement_policy v2 and its target context")
    if not v2 and carried:
        raise ValueError("a v1 payload carries no v2 fields")


class EditorRolePayload(ContractModel):
    schema_version: str = "docspectra.editor_payload.v1"
    round_number: int = Field(ge=1, le=3)
    patch: PatchProposal
    research_id: str
    research_result: ResearchOutcome
    research_claims: list[str]
    evidence: list[EvidenceCitation]
    source_context: str
    workflow_provenance: WorkflowProvenance | DirectWorkflowProvenance
    # S027: the action beside the diff and, for replace_section_v1, the exact
    # body the diff removes, so the editor judges removed text as it judges
    # added text.
    patch_type: PatchType = PatchType.APPEND_V1
    replaced_text: str | None = None
    # S050 (v2): the semantic editor sees the diagnosis, the routed evidence,
    # the target and the exact before/after -- never an evaluation field.
    refinement_policy: str | None = None
    target_context: TargetContext | None = None
    diagnostic_evidence: list[RoutedEvidence] | None = None
    product_evidence: list[StructuralEvidence | ContentExcerptEvidence] | None = None
    editorial_policy: list[RoutedEvidence] | None = None
    diagnosis: AuthorDiagnosis | None = None
    intervention: AuthorIntervention | None = None
    before_after: BeforeAfter | None = None

    @model_validator(mode="after")
    def validate_action(self) -> "EditorRolePayload":
        if self.patch_type is not self.patch.patch_type:
            raise ValueError("editor payload patch_type must match the patch")
        if (self.replaced_text is not None) != (
            self.patch_type is PatchType.REPLACE_SECTION_V1
        ):
            raise ValueError("replaced_text accompanies replace_section_v1 only")
        _validate_v2_fields(self)
        # A v2 editor payload always carries the exact before/after; the
        # diagnosis and intervention are absent only in the S050 calibration
        # replay, where the editor judges a v1 proposal as it stands.
        if (self.refinement_policy is not None) != (self.before_after is not None):
            raise ValueError("a v2 editor payload carries its before/after")
        if self.refinement_policy is None and (self.diagnosis is not None or self.intervention is not None):
            raise ValueError("a v1 editor payload carries no diagnosis or intervention")
        return self

    @model_serializer(mode="wrap")
    def serialize_without_default_action(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, ("patch_type", "replaced_text", *V2_PAYLOAD_FIELDS,
                                                         "diagnosis", "intervention", "before_after"))  # type: ignore[operator]


class RevisionRolePayload(ContractModel):
    schema_version: str = "docspectra.revision_payload.v1"
    round_number: int = Field(ge=1, le=3)
    patch: PatchProposal
    editor_decision: EditorDecision
    evidence: list[EvidenceCitation]
    source_context: str
    workflow_provenance: WorkflowProvenance | DirectWorkflowProvenance
    # S050 (v2): the revision sees what the author saw plus the decision.
    refinement_policy: str | None = None
    target_context: TargetContext | None = None
    diagnostic_evidence: list[RoutedEvidence] | None = None
    product_evidence: list[StructuralEvidence | ContentExcerptEvidence] | None = None
    editorial_policy: list[RoutedEvidence] | None = None
    diagnosis: AuthorDiagnosis | None = None
    intervention: AuthorIntervention | None = None
    before_after: BeforeAfter | None = None

    @model_validator(mode="after")
    def validate_v2(self) -> "RevisionRolePayload":
        _validate_v2_fields(self)
        return self

    @model_serializer(mode="wrap")
    def serialize_without_v2_fields(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, (*V2_PAYLOAD_FIELDS, "diagnosis", "intervention",
                                                         "before_after"))  # type: ignore[operator]


class NegotiationOutcome(ContractModel):
    schema_version: str = "docspectra.negotiation_outcome.v1"
    negotiation_id: str
    candidate_id: str
    research_id: str
    patch_id: str | None = None
    final_editor_decision_id: str | None = None
    status: NegotiationStatus
    rounds_completed: int = Field(ge=0, le=3)
    evidence_ids: list[str]
    reason: str
    created_at: datetime
    workflow_provenance: WorkflowProvenance | DirectWorkflowProvenance

    @model_validator(mode="after")
    def validate_outcome(self) -> "NegotiationOutcome":
        if self.evidence_ids != sorted(set(self.evidence_ids)):
            raise ValueError("negotiation evidence_ids must be sorted and unique")
        if self.patch_id is None and self.final_editor_decision_id is not None:
            raise ValueError("editor decision cannot exist without a patch")
        if self.rounds_completed == 0 and self.patch_id is not None:
            raise ValueError("a patch requires at least one negotiation round")
        return self
