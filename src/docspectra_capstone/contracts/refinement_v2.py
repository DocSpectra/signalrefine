"""S050: typed payloads of the refinement pipeline v2 (``link_repair_v2``).

The v2 pipeline diagnoses one supported link defect on a selected page,
repairs exactly that object and observes the repair locally
(``docs/design/E-EXP2L-refinement-pipeline-v2-spec-2026-09-18.md`` §4-§9).
These contracts are the wire shapes between the deterministic preparer, the
author (diagnosis + bounded intervention), the semantic editor, the lane's
``refinement_proposals.v2.jsonl`` row and the ``trigger_repair`` observation.
Every field name here is allowlisted explicitly in ``leakage/engine.py``;
no evaluation identity or outcome has a field on any of them.
"""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_serializer, model_validator

from .base import ContractModel, omit_default_fields
from .core import PatchType

REFINEMENT_POLICY_V1 = "v1"
REFINEMENT_POLICY_V2 = "v2"
REFINEMENT_POLICIES = (REFINEMENT_POLICY_V1, REFINEMENT_POLICY_V2)
DEFAULT_EDITORIAL_POLICY_GLOBS = (".github/**",)
DIAGNOSIS_DESCRIPTION_MAX_CHARS = 320
TARGET_CONTEXT_MAX_CHARS = 6000
EVIDENCE_RECORD_MAX = 6
EVIDENCE_RECORD_MAX_CHARS = 600
EDITORIAL_RULE_MAX = 2
EDITORIAL_RULE_MAX_CHARS = 240
OPERAND_MAX_CHARS = 512
REPLACEMENT_TEXT_MAX_CHARS = 4000
# Per-role caps (spec §10): input / generated tokens, generated includes
# the model's reasoning; ``num_ctx`` stays the policy's 8192.
ROLE_CAPS = {
    "author": (6144, 1536),
    "editor": (6144, 768),
    "revision": (6144, 1536),
}


class LinkOccurrenceClass(str, Enum):
    """Spec §4 classification of one internal link occurrence, in rule order."""

    MISSING_REFERENCE = "missing_reference"
    ANCHOR_MISSING = "anchor_missing"
    RESOLVED = "resolved"
    SITE_ROUTE = "site_route"
    RELATIVE_MISSING = "relative_missing"
    PROTECTED = "protected"
    UNKNOWN = "unknown"


DIAGNOSABLE_CLASSES = frozenset(
    {LinkOccurrenceClass.MISSING_REFERENCE, LinkOccurrenceClass.ANCHOR_MISSING,
     LinkOccurrenceClass.RELATIVE_MISSING}
)


class DeficiencyType(str, Enum):
    INCORRECT_LINK = "incorrect_link"
    MISSING_LINK = "missing_link"
    # S051a: the docstyle family's two diagnoses (a hedged claim the evidence
    # can make specific; a step sequence written as prose).
    HEDGED_CLAIM = "hedged_claim"
    PROSE_PROCEDURE = "prose_procedure"
    UNSUPPORTED_OR_UNREPAIRABLE = "unsupported_or_unrepairable"


class DiagnosisOutcome(str, Enum):
    REPAIRABLE = "repairable"
    UNSUPPORTED_OR_UNREPAIRABLE = "unsupported_or_unrepairable"


class InterventionAction(str, Enum):
    REPLACE_LINK_V1 = "replace_link_v1"
    LINK_MENTION_V1 = "link_mention_v1"
    ADD_LINK_V1 = "add_link_v1"
    REPLACE_SECTION_V1 = "replace_section_v1"
    # S051a: the docstyle actions; both construct a ``replace_section_v1``
    # patch (unit-bounded for specify, section-bounded for enumerate).
    SPECIFY_UNIT_V1 = "specify_unit_v1"
    ENUMERATE_PROCEDURE_V1 = "enumerate_procedure_v1"
    NONE = "none"


# Spec §6: which diagnosis each action may answer.
ACTIONS_BY_DEFICIENCY: dict[DeficiencyType, tuple[InterventionAction, ...]] = {
    DeficiencyType.INCORRECT_LINK: (InterventionAction.REPLACE_LINK_V1, InterventionAction.REPLACE_SECTION_V1),
    DeficiencyType.MISSING_LINK: (InterventionAction.REPLACE_LINK_V1, InterventionAction.LINK_MENTION_V1,
                                  InterventionAction.ADD_LINK_V1, InterventionAction.REPLACE_SECTION_V1),
    DeficiencyType.HEDGED_CLAIM: (InterventionAction.SPECIFY_UNIT_V1,),
    DeficiencyType.PROSE_PROCEDURE: (InterventionAction.ENUMERATE_PROCEDURE_V1,),
    DeficiencyType.UNSUPPORTED_OR_UNREPAIRABLE: (InterventionAction.NONE,),
}
PATCH_TYPE_BY_ACTION = {
    InterventionAction.REPLACE_LINK_V1: PatchType.REPLACE_LINK_V1,
    InterventionAction.LINK_MENTION_V1: PatchType.LINK_MENTION_V1,
    InterventionAction.ADD_LINK_V1: PatchType.ADD_LINK_V1,
    InterventionAction.REPLACE_SECTION_V1: PatchType.REPLACE_SECTION_V1,
    InterventionAction.SPECIFY_UNIT_V1: PatchType.REPLACE_SECTION_V1,
    InterventionAction.ENUMERATE_PROCEDURE_V1: PatchType.REPLACE_SECTION_V1,
}
DOCSTYLE_ACTIONS = (InterventionAction.SPECIFY_UNIT_V1, InterventionAction.ENUMERATE_PROCEDURE_V1)
DOCSTYLE_DEFICIENCIES = (DeficiencyType.HEDGED_CLAIM, DeficiencyType.PROSE_PROCEDURE)


class EvidenceRole(str, Enum):
    DIAGNOSTIC = "diagnostic"
    PRODUCT = "product"
    EDITORIAL_POLICY = "editorial_policy"


# Terminal dispositions of one v2 proposal row (one per selected candidate).
DISPOSITION_NOT_A_REPOSITORY_DEFECT = "not_a_repository_defect"
DISPOSITION_UNSUPPORTED = "unsupported_or_unrepairable"
DISPOSITION_BUDGET_DEFERRED = "budget_deferred"
DISPOSITION_MECHANICALLY_REJECTED = "mechanically_rejected"
DISPOSITION_SEMANTIC_REJECTED = "semantic_rejected"
DISPOSITION_WITHDRAWN = "withdrawn"
DISPOSITION_ACCEPTED = "accept_recommended"
DISPOSITIONS = (
    DISPOSITION_NOT_A_REPOSITORY_DEFECT, DISPOSITION_UNSUPPORTED, DISPOSITION_BUDGET_DEFERRED,
    DISPOSITION_MECHANICALLY_REJECTED, DISPOSITION_SEMANTIC_REJECTED, DISPOSITION_WITHDRAWN,
    DISPOSITION_ACCEPTED,
)
# Reason codes (preparer, mechanical checks, negotiation).
REASON_FINDING_TYPE_OUT_OF_SCOPE = "finding_type_out_of_scope"
# S051: the docstyle preparer's outcomes (a control sample with no object; no action yet).
REASON_NO_OBJECT = "no_object"
REASON_NO_ACTION_REGISTERED = "no_action_registered"
REASON_NO_DIAGNOSABLE_OCCURRENCE = "no_diagnosable_occurrence"
REASON_DESTINATION_UNSUPPORTED = "destination_unsupported"
REASON_DESTINATION_AMBIGUOUS = "destination_ambiguous"
REASON_ANCHOR_AMBIGUOUS = "anchor_ambiguous"
REASON_ANCHOR_CONVENTION_UNSUPPORTED = "anchor_convention_unsupported"
REASON_ANCHOR_TARGET_UNSUPPORTED = "anchor_target_unsupported"
REASON_TARGET_IN_PROTECTED_SPAN = "target_in_protected_span"
REASON_REFERENCE_NOT_ISOLABLE = "reference_not_isolable"
REASON_CONFLICTING_EVIDENCE = "conflicting_evidence"
REASON_CONTEXT_LIMIT = "context_limit"
REASON_REVISION_EXHAUSTED = "revision_exhausted"
REASON_AUTHOR_REFUSED = "author_refused"
REASON_OUTPUT_UNPARSABLE = "output_unparsable"
REASON_TARGET_MISMATCH = "target_mismatch"
REASON_EVIDENCE_ID_UNKNOWN = "evidence_id_unknown"
REASON_EDITORIAL_AS_CONTENT_EVIDENCE = "editorial_as_content_evidence"
REASON_CONTENT_EVIDENCE_REQUIRED = "content_evidence_required"
REASON_DESCRIPTION_TOO_LONG = "description_too_long"
REASON_ACTION_NOT_ADMITTED = "action_not_admitted"
REASON_ACTION_INCOMPATIBLE = "action_incompatible"
REASON_OPERAND_OVER_CAP = "operand_over_cap"
REASON_OPERAND_FORBIDDEN = "operand_forbidden"
REASON_TARGET_STALE = "target_stale"
REASON_REPLACEMENT_UNCHANGED = "replacement_unchanged"
REASON_DESTINATION_NOT_EVIDENCED = "destination_not_evidenced"
# S051a: the docstyle preparer's and constructors' reason codes (mechanism
# rates; each a fixed code, checked before the editor).
REASON_CONTENT_EVIDENCE_MISSING = "content_evidence_missing"      # preparer: no kept excerpt for the unit
REASON_UNIT_OUTSIDE_SECTION = "unit_outside_section"              # constructor: no preceding heading
REASON_MARKER_REMOVED_WITHOUT_EVIDENCED_TOKEN = "marker_removed_without_evidenced_token"
REASON_TOKEN_NOT_IN_CONTENT_EVIDENCE = "token_not_in_content_evidence"
REASON_DIFF_OUTSIDE_UNIT = "diff_outside_unit"
REASON_SENTENCE_COUNT_CHANGED = "sentence_count_changed"
REASON_LITERAL_CHANGED = "literal_changed"
REASON_LINK_OR_MARKER_ADDED = "link_or_marker_added"
REASON_TOKEN_SEQUENCE_CHANGED = "token_sequence_changed"
REASON_SENTENCE_DROPPED_OR_ADDED = "sentence_dropped_or_added"
REASON_DIFF_OUTSIDE_SECTION = "diff_outside_section"
REASON_PROTECTED_BLOCK_CHANGED = "protected_block_changed"
DOCSTYLE_REASONS = (
    REASON_CONTENT_EVIDENCE_MISSING, REASON_UNIT_OUTSIDE_SECTION, REASON_MARKER_REMOVED_WITHOUT_EVIDENCED_TOKEN,
    REASON_TOKEN_NOT_IN_CONTENT_EVIDENCE, REASON_DIFF_OUTSIDE_UNIT, REASON_SENTENCE_COUNT_CHANGED,
    REASON_LITERAL_CHANGED, REASON_LINK_OR_MARKER_ADDED, REASON_TOKEN_SEQUENCE_CHANGED,
    REASON_SENTENCE_DROPPED_OR_ADDED, REASON_DIFF_OUTSIDE_SECTION, REASON_PROTECTED_BLOCK_CHANGED,
)


class LinkTargetObject(ContractModel):
    """The prepared object: one internal link occurrence on the selected page (spec §4)."""

    object_id: str
    path: str
    source_line: int = Field(ge=1)
    occurrence: int = Field(ge=1)
    original_text: str
    href: str | None = None
    reference_label: str | None = None
    fragment: str | None = None
    classification: LinkOccurrenceClass
    resolved_destination: str | None = None
    source_identity: str
    reason: str | None = None

    @model_validator(mode="after")
    def validate_object(self) -> "LinkTargetObject":
        if not self.original_text.strip():
            raise ValueError("a link target object records the occurrence as written")
        if self.classification is LinkOccurrenceClass.MISSING_REFERENCE and self.href is not None:
            raise ValueError("a missing reference has no href")
        return self


class DocstyleTargetObject(ContractModel):
    """S051a: the prepared docstyle object -- one paragraph unit (specify) or one section (enumerate).

    The line range is the identity (``line_start``..``line_end``, 1-based,
    inclusive, in the indexed source); ``source_line`` = ``line_start`` and
    ``original_text`` = the unit's (section's) text as written, so the
    fields the v2 row, the target context and the observation read from a
    link object read the same here.
    """

    object_id: str
    path: str
    target_type: str
    target_id: str
    rule_id: str
    source_line: int = Field(ge=1)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    original_text: str
    heading_text: str = ""
    heading_line: int | None = Field(default=None, ge=1)
    source_identity: str
    reason: str | None = None

    @model_validator(mode="after")
    def validate_object(self) -> "DocstyleTargetObject":
        if self.target_type not in ("text_unit", "section"):
            raise ValueError("a docstyle object is a text unit or a section")
        if self.line_end < self.line_start or self.source_line != self.line_start:
            raise ValueError("a docstyle object's source_line is its first line")
        if not self.original_text.strip():
            raise ValueError("a docstyle object records the text as written")
        return self


CONTENT_EXCERPT_SUBTYPE = "documentation_cross_reference"
CONTENT_EXCERPT_MAX_CHARS = 200


class ContentExcerptEvidence(ContractModel):
    """S051a: product evidence of subtype ``documentation_cross_reference`` -- one matching line of
    another tracked file (Measurement 2's unit-scoped search), the excerpt at most 200 characters as stored."""

    evidence_id: str
    role: EvidenceRole = EvidenceRole.PRODUCT
    subtype: str = CONTENT_EXCERPT_SUBTYPE
    source_path: str
    line: int = Field(ge=1)
    excerpt: str = Field(max_length=CONTENT_EXCERPT_MAX_CHARS)
    matched_tokens: list[str] = Field(default_factory=list)
    path_class: str = ""

    @model_validator(mode="after")
    def validate_excerpt(self) -> "ContentExcerptEvidence":
        if self.subtype != CONTENT_EXCERPT_SUBTYPE:
            raise ValueError("a content excerpt is a documentation_cross_reference")
        if not self.excerpt.strip() or not self.matched_tokens:
            raise ValueError("a content excerpt carries text and the tokens it matched")
        return self


class StructuralEvidence(ContractModel):
    """Product evidence of subtype ``corpus_structure`` (spec §5), from graph and source."""

    evidence_id: str
    role: EvidenceRole = EvidenceRole.PRODUCT
    subtype: str = "corpus_structure"
    destination_path: str
    destination_node_id: str | None = None
    destination_title: str = ""
    destination_fragment: str | None = None
    relationship: str
    detail: str = ""

    @model_validator(mode="after")
    def validate_relationship(self) -> "StructuralEvidence":
        if self.relationship not in STRUCTURAL_RELATIONSHIPS:
            raise ValueError(f"unknown corpus-structure relationship: {self.relationship}")
        return self


# Spec §5 / Fixed decisions: the destination exists and one of these holds.
STRUCTURAL_RELATIONSHIPS = (
    "exact_path_match",      # the written path matches a corpus page after normalization (root-relative)
    "exact_route_match",     # the written route key names exactly one corpus page
    "reference_definition",  # the page's own reference definition names the destination
    "page_links_elsewhere",  # the page already links the destination in another occurrence
    "destination_backlinks", # the destination links back with the same anchor text
    "fragment_slug_unique",  # the page resolves and exactly one heading slug matches the fragment
)


class RoutedEvidence(ContractModel):
    """One researcher evidence record routed by path class (spec §5)."""

    evidence_id: str
    role: EvidenceRole
    source_path: str
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    excerpt: str = ""
    claim: str = ""


class TargetContext(ContractModel):
    """The exact object and its bounded surroundings the model sees (spec §10).

    S051a: ``docstyle_object`` carries the docstyle object (its line range,
    rule and text) under the target context; serialized only when set, so
    every link-repair context is byte-identical to before.
    """

    object_id: str
    path: str
    source_line: int = Field(ge=1)
    original_text: str
    context_start_line: int = Field(ge=1)
    context_end_line: int = Field(ge=1)
    context_text: str = Field(max_length=TARGET_CONTEXT_MAX_CHARS)
    docstyle_object: DocstyleTargetObject | None = None

    @model_serializer(mode="wrap")
    def serialize_without_docstyle_default(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, ("docstyle_object",))  # type: ignore[operator]


class AuthorDiagnosis(ContractModel):
    outcome: DiagnosisOutcome
    deficiency_type: DeficiencyType
    target_object_id: str
    description: str = Field(max_length=DIAGNOSIS_DESCRIPTION_MAX_CHARS)
    diagnostic_evidence_ids: list[str] = Field(default_factory=list)
    content_evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_shape(self) -> "AuthorDiagnosis":
        repairable = self.outcome is DiagnosisOutcome.REPAIRABLE
        if repairable == (self.deficiency_type is DeficiencyType.UNSUPPORTED_OR_UNREPAIRABLE):
            raise ValueError("a repairable diagnosis names a link deficiency; an unrepairable one does not")
        for name in ("diagnostic_evidence_ids", "content_evidence_ids"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        return self


class InterventionOperands(ContractModel):
    """Existing operation operands only (spec §5); empty strings when unused.

    S051a: ``items`` (the ordered list items of ``enumerate_procedure_v1``)
    serializes only when set; ``specify_unit_v1`` reuses ``text``.
    """

    link_target: str = Field(default="", max_length=OPERAND_MAX_CHARS)
    fragment: str = Field(default="", max_length=OPERAND_MAX_CHARS)
    anchor_text: str = Field(default="", max_length=OPERAND_MAX_CHARS)
    anchor_line: str = Field(default="", max_length=16)
    target_heading: str = Field(default="", max_length=OPERAND_MAX_CHARS)
    text: str = Field(default="", max_length=REPLACEMENT_TEXT_MAX_CHARS)
    items: list[str] = Field(default=[])

    @model_serializer(mode="wrap")
    def serialize_without_default_items(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, ("items",))  # type: ignore[operator]

    @model_validator(mode="after")
    def validate_items(self) -> "InterventionOperands":
        if sum(len(item) for item in self.items) > REPLACEMENT_TEXT_MAX_CHARS:
            raise ValueError("items exceed the replacement text cap")
        return self


class AuthorIntervention(ContractModel):
    action: InterventionAction
    target_object_id: str
    operands: InterventionOperands = Field(default_factory=InterventionOperands)

    @model_validator(mode="after")
    def validate_shape(self) -> "AuthorIntervention":
        if self.action is InterventionAction.NONE and self.operands != InterventionOperands():
            raise ValueError("an action of none carries empty operands")
        return self


class BeforeAfter(ContractModel):
    """The exact local change the semantic editor judges (spec §7)."""

    path: str
    line: int = Field(ge=1)
    before: str
    after: str


class RoundDecision(ContractModel):
    round_number: int = Field(ge=1, le=3)
    role: str
    decision: str
    objections: list[str] = Field(default_factory=list)
    record_id: str


class RefinementProposalV2(ContractModel):
    """One final row per selected candidate in ``refinement_proposals.v2.jsonl`` (spec §9)."""

    schema_version: str = "docspectra.refinement_proposal.v2"
    candidate_id: str
    corpus_id: str
    path: str
    finding_ids: list[str]
    refinement_policy: str = REFINEMENT_POLICY_V2
    policy_id: str
    disposition: str
    reason: str | None = None
    occurrence_classes: dict[str, int] = Field(default_factory=dict)
    primary_object: LinkTargetObject | DocstyleTargetObject | None = None
    deferred_same_page: list[str] = Field(default_factory=list)
    deferred_same_page_count: int = Field(default=0, ge=0)
    # S050b D1: diagnosable occurrences scanned before the primary whose
    # destination the corpus does not support (object id -> refusal reason).
    skipped_unsupported_same_page: dict[str, str] = Field(default_factory=dict)
    skipped_site_routes: int = Field(default=0, ge=0)
    routed_evidence: list[RoutedEvidence] = Field(default_factory=list)
    product_evidence: list[StructuralEvidence | ContentExcerptEvidence] = Field(default_factory=list)
    diagnosis: AuthorDiagnosis | None = None
    intervention: AuthorIntervention | None = None
    round_decisions: list[RoundDecision] = Field(default_factory=list)
    model_calls: int = Field(default=0, ge=0)
    patch_id: str | None = None
    applied_patch_id: str | None = None
    revision_response_id: str | None = None
    negotiation_id: str | None = None

    @model_validator(mode="after")
    def validate_row(self) -> "RefinementProposalV2":
        if self.refinement_policy != REFINEMENT_POLICY_V2:
            raise ValueError("a v2 proposal row names refinement_policy v2")
        if self.disposition not in DISPOSITIONS:
            raise ValueError(f"unknown v2 disposition: {self.disposition}")
        if self.deferred_same_page_count != len(self.deferred_same_page):
            raise ValueError("deferred_same_page count disagrees with its ids")
        if (self.primary_object is not None and self.primary_object.object_id in self.skipped_unsupported_same_page
                and self.disposition != DISPOSITION_UNSUPPORTED):
            raise ValueError("an authored primary object is not a skipped occurrence")
        if set(self.deferred_same_page) & set(self.skipped_unsupported_same_page):
            raise ValueError("a skipped occurrence is not deferred")
        if self.disposition in (DISPOSITION_NOT_A_REPOSITORY_DEFECT, DISPOSITION_UNSUPPORTED,
                                DISPOSITION_BUDGET_DEFERRED) and self.patch_id is not None:
            raise ValueError("a skipped candidate has no patch")
        if self.disposition != DISPOSITION_ACCEPTED and self.applied_patch_id is not None:
            raise ValueError("only an accepted proposal can be applied")
        return self


TRIGGER_REPAIR_MEASURE = "link_resolution_v2"
# S051a: the docstyle measures of the local observation (spec §9).
TRIGGER_MEASURE_VAGUENESS = "vagueness_count_v1"
TRIGGER_MEASURE_LIST_ITEMS = "list_item_count_v1"
TRIGGER_MEASURES = (TRIGGER_REPAIR_MEASURE, TRIGGER_MEASURE_VAGUENESS, TRIGGER_MEASURE_LIST_ITEMS)
TRIGGER_OUTCOME_REPAIRED = "repaired"
TRIGGER_OUTCOME_NOT_REPAIRED = "not_repaired"
TRIGGER_OUTCOME_NOT_MEASURABLE = "not_measurable"
TRIGGER_OUTCOMES = (TRIGGER_OUTCOME_REPAIRED, TRIGGER_OUTCOME_NOT_REPAIRED, TRIGGER_OUTCOME_NOT_MEASURABLE)


class TriggerRepairObservation(ContractModel):
    """One row per applied v2 patch in ``trigger_repair_observations.jsonl`` (spec §9)."""

    schema_version: str = "docspectra.trigger_repair_observation.v1"
    candidate_id: str
    finding_ids: list[str]
    patch_id: str
    path: str
    object_id: str
    measure: str = TRIGGER_REPAIR_MEASURE
    locator: dict[str, int | float | str | None]
    before: str
    after: str | None = None
    outcome: str
    reason: str
    duration_ms: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_outcome(self) -> "TriggerRepairObservation":
        if self.outcome not in TRIGGER_OUTCOMES:
            raise ValueError(f"unknown trigger outcome: {self.outcome}")
        if self.measure not in TRIGGER_MEASURES:
            raise ValueError("the v2 measure is link_resolution_v2, vagueness_count_v1 or list_item_count_v1")
        return self
