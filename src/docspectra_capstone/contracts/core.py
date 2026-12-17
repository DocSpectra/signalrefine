"""Core typed artifacts from the DocSpectra scientific and governance spine."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from enum import Enum
from pathlib import PurePosixPath
from typing import Any

from pydantic import Field, JsonValue, model_serializer, model_validator

from .base import ContractModel, omit_default_fields
from .ingestion import FileInventoryEntry


class StringEnum(str, Enum):
    """JSON-friendly enum base."""


class NodeType(StringEnum):
    PAGE = "page"
    SECTION = "section"


class EdgeType(StringEnum):
    MARKDOWN_LINK = "markdown_link"
    HIERARCHY = "hierarchy"
    INFERRED = "inferred"


class TextUnitType(StringEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    CODE_BLOCK = "code_block"


class MetricFamily(StringEnum):
    LIGHTWEIGHT = "lightweight"
    STRUCTURAL = "structural"
    SPECIFICITY = "specificity"
    RETRIEVAL = "retrieval"
    # S051: the DocEng 2026 metric families as measurements (metrics/docstyle.py).
    DOCSTYLE = "docstyle"


class SignalFamily(StringEnum):
    LIGHTWEIGHT = "lightweight"
    STRUCTURAL = "structural"
    SPECIFICITY = "specificity"
    # S051: a lane added after the v1 inventory; every every-lane site admits
    # its absence (0 in memory, omitted on serialization -- LATER_SIGNAL_FAMILIES).
    DOCSTYLE = "docstyle"


# S051: the lanes of the v1 inventory, which every tracked historical config
# and report defines; a lane added later (docstyle) is optional everywhere and
# serializes only when non-zero, so historical identities are unchanged.
V1_SIGNAL_FAMILIES = (SignalFamily.LIGHTWEIGHT, SignalFamily.STRUCTURAL, SignalFamily.SPECIFICITY)
LATER_SIGNAL_FAMILIES = (SignalFamily.DOCSTYLE,)


def omit_zero_later_lanes(data: Any, field: str) -> Any:
    """Drop later-inventory lanes (``docstyle``) whose value is 0 from a serialized lane mapping."""
    if not isinstance(data, dict) or not isinstance(data.get(field), dict):
        return data
    mapping = data[field]
    for lane in LATER_SIGNAL_FAMILIES:
        key = lane.value
        if key in mapping and mapping[key] == 0:
            del mapping[key]
    return data


class TargetType(StringEnum):
    CORPUS = "corpus"
    PAGE = "page"
    SECTION = "section"
    TEXT_UNIT = "text_unit"
    EDGE = "edge"


class TargetScope(StringEnum):
    DOCUMENT = "document"
    REPOSITORY = "repository"


class MetricValueType(StringEnum):
    INTEGER = "int"
    FLOAT = "float"
    BOOLEAN = "bool"
    STRING = "string"
    OBJECT = "object"


class SourceBasis(StringEnum):
    LITERATURE = "literature"
    PRIOR_EMPIRICAL = "prior_empirical"
    ENGINEERING = "engineering"
    RETRIEVAL_ARENA = "retrieval_arena"


class Severity(StringEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SeverityFunctionType(StringEnum):
    CONSTANT = "constant"
    # S051 (spec 004 amendment): a constant severity label plus a rank within
    # the rule by one named metric of the rule's family.
    METRIC_RANK = "metric_rank"


class MetricRankDirection(StringEnum):
    HIGHER_IS_WORSE = "higher_is_worse"
    LOWER_IS_WORSE = "lower_is_worse"


class CandidateStatus(StringEnum):
    PENDING = "pending"
    RESEARCHING = "researching"
    READY = "ready"
    PROPOSED = "proposed"
    DEFERRED = "deferred"
    REJECTED = "rejected"
    COMPLETED = "completed"


class EvidenceSourceType(StringEnum):
    DOC = "doc"
    CODE = "code"
    CONFIG = "config"
    TEST = "test"
    CHANGELOG = "changelog"
    ISSUE = "issue"
    EXTERNAL = "external"


class EvidenceRelation(StringEnum):
    SUPPORTS = "supports"
    REFUTES = "refutes"
    CONTEXT = "context"


class ResearchMode(StringEnum):
    CONFIRMATORY = "confirmatory"
    EXPLORATORY = "exploratory"


class ResearchOutcome(StringEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"


class RiskLevel(StringEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PatchType(StringEnum):
    """The bounded refinement actions (S027 / EXP-3).

    ``append_v1`` is the EXP-1 behaviour and the default for every existing
    proposal; the three in-place actions never change document identity.
    """

    APPEND_V1 = "append_v1"
    INSERT_AFTER_HEADING_V1 = "insert_after_heading_v1"
    REPLACE_SECTION_V1 = "replace_section_v1"
    ADD_LINK_V1 = "add_link_v1"
    # S038 (EXP-4): the mentioned phrase on one line of the source becomes a
    # link to the page it names; one line modified, identity unchanged.
    LINK_MENTION_V1 = "link_mention_v1"
    # S050 (refinement pipeline v2): one existing link occurrence's
    # destination (or fragment) is replaced by its supported corpus target;
    # anchor text, prose and the rest of the line are preserved.
    REPLACE_LINK_V1 = "replace_link_v1"


APPEND_ONLY_ACTION_SPACE = "append_only_v1"
IN_PLACE_ACTION_SPACE = "in_place_v1"
LINK_ONLY_ACTION_SPACE = "link_only_v1"
# S050: the v2 link-repair space (``refinement_policy: v2`` is a policy file
# bound to this id); the deficiency-to-action map lives in authoring.
LINK_REPAIR_ACTION_SPACE = "link_repair_v2"
# S051a: the docstyle family's action space -- ``specify_unit_v1`` (a unit-
# bounded ``replace_section_v1``) and ``enumerate_procedure_v1`` (a section-
# bounded one); the wire patch type is ``replace_section_v1`` for both (spec
# §6: keep existing wire names). Every v2 gate tests membership of
# ``V2_ACTION_SPACES``, never equality on ``LINK_REPAIR_ACTION_SPACE``.
DOCSTYLE_ACTION_SPACE = "docstyle_v1"
V2_ACTION_SPACES = (LINK_REPAIR_ACTION_SPACE, DOCSTYLE_ACTION_SPACE)
ACTION_SPACES: dict[str, tuple[PatchType, ...]] = {
    APPEND_ONLY_ACTION_SPACE: (PatchType.APPEND_V1,),
    IN_PLACE_ACTION_SPACE: (
        PatchType.APPEND_V1,
        PatchType.INSERT_AFTER_HEADING_V1,
        PatchType.REPLACE_SECTION_V1,
        PatchType.ADD_LINK_V1,
    ),
    # S038: the link arms of EXP-4 admit exactly the mention link.
    LINK_ONLY_ACTION_SPACE: (PatchType.LINK_MENTION_V1,),
    LINK_REPAIR_ACTION_SPACE: (
        PatchType.REPLACE_LINK_V1,
        PatchType.LINK_MENTION_V1,
        PatchType.ADD_LINK_V1,
        PatchType.REPLACE_SECTION_V1,
    ),
    DOCSTYLE_ACTION_SPACE: (PatchType.REPLACE_SECTION_V1,),
}


class EditTarget(ContractModel):
    """Where an in-place action landed, so every removed line is attributable.

    ``heading_text``/``heading_level`` name the unique heading the action
    resolved; ``replaced_line_start``..``replaced_line_end`` (1-based,
    inclusive, in the indexed source) and ``replaced_text_sha256`` describe
    the body a ``replace_section_v1`` removed; ``link_target`` is the
    corpus-relative POSIX path an ``add_link_v1`` linked to.

    S038: a ``link_mention_v1`` target names no heading. It records the
    anchor (``anchor_line``, 1-based, and ``anchor_text`` as written), the
    one line it replaced (``replaced_line_start = replaced_line_end =
    anchor_line`` with that line's sha256) and ``link_target``. The two
    anchor fields serialize only when set, so every S027 target and its
    v2 identity hash are byte-identical to before.
    """

    heading_text: str = ""
    heading_level: int | None = Field(default=None, ge=1, le=6)
    replaced_line_start: int | None = Field(default=None, ge=1)
    replaced_line_end: int | None = Field(default=None, ge=1)
    replaced_text_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    link_target: str | None = None
    anchor_line: int | None = Field(default=None, ge=1)
    anchor_text: str | None = None

    @property
    def is_mention_anchor(self) -> bool:
        return self.anchor_line is not None or self.anchor_text is not None

    @model_serializer(mode="wrap")
    def serialize_without_default_anchor(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, ("anchor_line", "anchor_text"))  # type: ignore[operator]

    @model_validator(mode="after")
    def validate_shape(self) -> "EditTarget":
        if self.is_mention_anchor:
            if (self.anchor_line is None or not (self.anchor_text or "").strip()
                    or self.heading_text.strip() or self.heading_level is not None
                    or self.link_target is None
                    or self.replaced_line_start != self.anchor_line
                    or self.replaced_line_end != self.anchor_line):
                raise ValueError("mention anchor names its line, text, link and replaced line only")
        elif not self.heading_text.strip() or self.heading_level is None:
            raise ValueError("edit target requires a heading")
        replaced = (self.replaced_line_start, self.replaced_line_end, self.replaced_text_sha256)
        if any(value is None for value in replaced) != all(value is None for value in replaced):
            raise ValueError("replaced-body fields must be jointly present")
        if (self.replaced_line_start is not None and self.replaced_line_end is not None
                and self.replaced_line_end < self.replaced_line_start):
            raise ValueError("replaced_line_end cannot precede replaced_line_start")
        if self.link_target is not None and (
            not self.link_target.endswith(".md") or self.link_target.startswith("/")
            or ".." in PurePosixPath(self.link_target).parts
        ):
            raise ValueError("link_target must be a corpus-relative .md path")
        return self


class EditorDecisionType(StringEnum):
    ACCEPT_RECOMMENDED = "accept_recommended"
    REJECT_RECOMMENDED = "reject_recommended"
    REVISE_RECOMMENDED = "revise_recommended"
    REQUEST_MORE_RESEARCH = "request_more_research"
    ESCALATE_TO_HUMAN = "escalate_to_human"


class EditorObjectionType(StringEnum):
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    PATCH_TOO_LARGE = "patch_too_large"
    UNNECESSARY_CHANGE = "unnecessary_change"
    STYLE_MISMATCH = "style_mismatch"
    UNCLEAR_LANGUAGE = "unclear_language"
    SECURITY_RISK = "security_risk"
    WORKFLOW_RISK = "workflow_risk"
    MAINTAINER_RISK = "maintainer_risk"
    # S050: the semantic editor's five v2 distinctions (spec §7).
    DIAGNOSIS_NOT_SUPPORTED = "diagnosis_not_supported"
    TARGET_MISMATCH = "target_mismatch"
    INTERVENTION_NOT_ALIGNED = "intervention_not_aligned"
    READER_FACING_POLICY_PROSE = "reader_facing_policy_prose"
    SMALLER_ACTION_AVAILABLE = "smaller_action_available"


class RevisionResponseType(StringEnum):
    REVISE_PATCH = "revise_patch"
    DEFEND_PATCH = "defend_patch"
    WITHDRAW_PATCH = "withdraw_patch"


class SupervisorDecisionType(StringEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    REQUEST_REVISION = "request_revision"
    REQUEST_RESEARCH = "request_research"
    DEFER = "defer"
    ESCALATE_TO_HUMAN = "escalate_to_human"


class RetrievalCondition(StringEnum):
    BASELINE = "baseline"
    LIGHTWEIGHT_ONLY = "lightweight_only"
    STRUCTURAL_ONLY = "structural_only"
    STRUCTURAL_TOPOLOGY_ONLY = "structural_topology_only"
    STRUCTURAL_FULL = "structural_full"
    SPECIFICITY_ONLY = "specificity_only"
    COMBINED = "combined"
    FRONTIER_DIRECT = "frontier_direct"
    FRONTIER_DIRECT_REFINEMENT = "frontier_direct_refinement"
    UNGUIDED = "unguided"
    GOVERNED_UNGUIDED = "governed_unguided"


class RunStatus(StringEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class BudgetDecisionType(StringEnum):
    ALLOW = "allow"
    SHRINK_CONTEXT = "shrink_context"
    USE_CHEAPER_MODEL = "use_cheaper_model"
    DEFER_ISSUE = "defer_issue"
    ESCALATE_MODEL = "escalate_model"
    ESCALATE_HUMAN = "escalate_human"


class PolicyDecisionType(StringEnum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


class CorpusSnapshot(ContractModel):
    schema_version: str
    corpus_id: str
    snapshot_id: str
    repo_path: str
    repo_url: str | None = None
    git_commit: str | None = None
    source_identity_id: str | None = None
    source_identity_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    source_git_dag_manifest_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    upstream_source_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    upstream_source_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_execution_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_execution_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    prepared_baseline_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    prepared_baseline_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    upstream_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    upstream_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translated_tree: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40,64}$"
    )
    translation_policy_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    docs_root: str
    created_at: datetime
    ingestion_version: str
    source_descriptor_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    ingestion_config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    file_inventory: list[FileInventoryEntry]
    artifact_hashes: dict[str, str]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_hashes_and_inventory(self) -> "CorpusSnapshot":
        paths = [entry.path for entry in self.file_inventory]
        if paths != sorted(paths) or len(paths) != len(set(paths)):
            raise ValueError("file_inventory must be path-sorted and unique")
        if any(
            not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in self.artifact_hashes.values()
        ):
            raise ValueError("artifact hashes must be full lowercase SHA-256")
        if self.source_git_dag_manifest_hash is not None:
            required = (
                self.source_identity_id,
                self.source_identity_manifest_hash,
                self.upstream_source_commit,
                self.upstream_source_tree,
                self.translated_execution_commit,
                self.translated_execution_tree,
                self.prepared_baseline_commit,
                self.prepared_baseline_tree,
            )
            if any(value is None for value in required):
                raise ValueError(
                    "typed source snapshot requires complete role bindings"
                )
            if (
                self.git_commit != self.translated_execution_commit
                or self.upstream_commit != self.upstream_source_commit
                or self.upstream_tree != self.upstream_source_tree
                or self.translated_tree != self.translated_execution_tree
                or self.prepared_baseline_commit
                != self.translated_execution_commit
                or self.prepared_baseline_tree != self.translated_execution_tree
            ):
                raise ValueError(
                    "legacy aliases must preserve their declared source roles"
                )
        return self


class GraphProjectionEdge(ContractModel):
    """One directed page-to-page edge in a deterministic graph projection."""

    source_page_node_id: str
    target_page_node_id: str

    @model_validator(mode="after")
    def validate_endpoints(self) -> "GraphProjectionEdge":
        if not self.source_page_node_id or not self.target_page_node_id:
            raise ValueError("graph projection edge endpoints must be non-empty")
        if self.source_page_node_id == self.target_page_node_id:
            raise ValueError("graph projection edges cannot be self-loops")
        return self


class TargetPathProvenance(ContractModel):
    """Canonical target-to-path binding carried into authoring."""

    schema_version: str = "docspectra.target_path_provenance.v2"
    scope: TargetScope
    target_type: TargetType
    target_id: str
    target_entity_id: str | None = None
    target_binding_id: str | None = None
    path: str | None = None
    corpus_snapshot_id: str
    graph_snapshot_id: str | None = None
    source_artifact_name: str
    source_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_scope_and_path(self) -> "TargetPathProvenance":
        if not self.target_id or not self.corpus_snapshot_id:
            raise ValueError("target provenance identities must be non-empty")
        if not self.source_artifact_name:
            raise ValueError("target provenance source artifact must be named")
        if self.target_entity_id is not None and self.target_entity_id != self.target_id:
            raise ValueError("target_entity_id must preserve the stable target_id")
        if self.scope == TargetScope.REPOSITORY:
            if self.target_type != TargetType.CORPUS or self.path is not None:
                raise ValueError(
                    "repository target provenance requires a corpus target "
                    "without an authored path"
                )
            return self
        if self.target_type == TargetType.CORPUS or self.path is None:
            raise ValueError(
                "document target provenance requires a non-corpus target and path"
            )
        if "\\" in self.path:
            raise ValueError("target provenance path must use POSIX separators")
        parts = self.path.split("/")
        pure = PurePosixPath(self.path)
        if (
            not self.path
            or pure.is_absolute()
            or self.path != pure.as_posix()
            or any(part in {"", ".", ".."} for part in parts)
        ):
            raise ValueError("target provenance path must be normalized and relative")
        return self


class GraphSnapshot(ContractModel):
    """Versioned, content-addressed graph view derived from ingestion."""

    schema_version: str
    graph_snapshot_id: str
    corpus_id: str
    corpus_snapshot_id: str
    transformation_version: str
    projection: str
    source_artifact_hashes: dict[str, str]
    node_ids: list[str]
    page_targets: list[TargetPathProvenance]
    edges: list[GraphProjectionEdge]
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_graph(self) -> "GraphSnapshot":
        if not self.node_ids or any(not node_id for node_id in self.node_ids):
            raise ValueError("node_ids must contain non-empty page node IDs")
        if len(self.node_ids) != len(set(self.node_ids)):
            raise ValueError("node_ids must be unique")
        if any(
            target.scope != TargetScope.DOCUMENT
            or target.target_type != TargetType.PAGE
            or target.graph_snapshot_id is not None
            for target in self.page_targets
        ):
            raise ValueError(
                "graph page_targets must be document-scoped page bindings "
                "without a circular graph_snapshot_id"
            )
        target_ids = [target.target_id for target in self.page_targets]
        if target_ids != self.node_ids:
            raise ValueError("graph page_targets must align exactly with node_ids")
        target_order = [
            (target.path or "", target.target_id) for target in self.page_targets
        ]
        if target_order != sorted(target_order):
            raise ValueError("graph page_targets must be path-sorted")
        required_hashes = {"doc_nodes.jsonl", "doc_edges.jsonl"}
        if set(self.source_artifact_hashes) != required_hashes:
            raise ValueError(
                "source_artifact_hashes must contain doc_nodes.jsonl "
                "and doc_edges.jsonl"
            )
        if any(
            not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in self.source_artifact_hashes.values()
        ):
            raise ValueError("source artifact hashes must be full lowercase SHA-256")
        edge_pairs = [
            (edge.source_page_node_id, edge.target_page_node_id)
            for edge in self.edges
        ]
        if edge_pairs != sorted(edge_pairs) or len(edge_pairs) != len(set(edge_pairs)):
            raise ValueError("graph projection edges must be sorted and unique")
        known_nodes = set(self.node_ids)
        if any(
            source not in known_nodes or target not in known_nodes
            for source, target in edge_pairs
        ):
            raise ValueError("graph projection edge endpoint is not in node_ids")
        return self


class DocNode(ContractModel):
    node_id: str
    corpus_id: str
    path: str
    node_type: NodeType
    title: str
    heading_level: int | None = Field(default=None, ge=1)
    parent_node_id: str | None = None
    text_unit_ids: list[str] = Field(default_factory=list)


class DocEdge(ContractModel):
    edge_id: str
    corpus_id: str
    source_node_id: str
    target_node_id: str | None = None
    edge_type: EdgeType
    source_path: str
    target_path: str
    anchor: str | None = None
    raw_target: str | None = None
    resolved: bool = True
    external: bool = False

    @model_validator(mode="after")
    def validate_resolution_state(self) -> "DocEdge":
        if self.external and (self.resolved or self.target_node_id is not None):
            raise ValueError("external edges cannot resolve to an internal node")
        if self.resolved and self.target_node_id is None:
            raise ValueError("resolved edges require target_node_id")
        if self.external and self.raw_target is None:
            raise ValueError("external edges require the authored raw target")
        if self.edge_type == EdgeType.HIERARCHY and (
            self.target_node_id is None
            or not self.resolved
            or self.external
            or self.raw_target is not None
        ):
            raise ValueError("hierarchy edges require a resolved internal target")
        return self


class TextUnit(ContractModel):
    text_unit_id: str
    corpus_id: str
    path: str
    node_id: str
    unit_type: TextUnitType
    text: str
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class MetricRecord(ContractModel):
    metric_id: str
    metric_definition_id: str | None = None
    metric_observation_id: str | None = None
    corpus_id: str
    metric_family: MetricFamily
    metric_name: str
    target_type: TargetType
    target_id: str
    value: int | float | bool | str | dict[str, JsonValue]
    value_type: MetricValueType
    evaluator_version: str
    created_at: datetime
    target_provenance: TargetPathProvenance | None = None

    @model_validator(mode="after")
    def validate_target_provenance(self) -> "MetricRecord":
        if self.target_provenance is not None and (
            self.target_provenance.target_type != self.target_type
            or self.target_provenance.target_id != self.target_id
        ):
            raise ValueError("metric target provenance does not match its target")
        return self


class RuleCondition(ContractModel):
    """One strict comparison against a named metric."""

    eq: int | float | bool | str | None = None
    ne: int | float | bool | str | None = None
    lt: int | float | None = None
    lte: int | float | None = None
    gt: int | float | None = None
    gte: int | float | None = None

    @model_validator(mode="after")
    def validate_single_operator(self) -> "RuleCondition":
        populated = [
            name
            for name in ("eq", "ne", "lt", "lte", "gt", "gte")
            if getattr(self, name) is not None
        ]
        if len(populated) != 1:
            raise ValueError("rule condition must declare exactly one comparator")
        return self


class SeverityFunction(ContractModel):
    """Version-one deterministic severity function.

    S051: ``metric_rank`` keeps ``value`` as the constant label and ranks the
    rule's findings by ``metric`` in ``direction``, ties by ``tie_breaker``
    (a second metric of the rule) then the target id; the rank is written to
    ``SignalFinding.priority``. The three new fields serialize only when set
    (S027 pattern), so every ``constant`` rule hashes as before.
    """

    type: SeverityFunctionType
    value: Severity
    metric: str | None = None
    direction: MetricRankDirection | None = None
    tie_breaker: str | None = None

    @model_validator(mode="after")
    def validate_rank_fields(self) -> "SeverityFunction":
        if self.type == SeverityFunctionType.METRIC_RANK:
            if not self.metric or self.direction is None:
                raise ValueError("metric_rank requires metric and direction")
            if self.tie_breaker == self.metric:
                raise ValueError("metric_rank tie_breaker must differ from metric")
        elif self.metric is not None or self.direction is not None or self.tie_breaker is not None:
            raise ValueError("constant severity functions carry no rank fields")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler):  # type: ignore[no-untyped-def]
        return omit_default_fields(handler(self), self, ("metric", "direction", "tie_breaker"))  # type: ignore[operator]


class FindingRule(ContractModel):
    rule_id: str
    rule_version: str
    signal_family: SignalFamily
    finding_type: str
    target_type: TargetType
    description: str
    source_basis: SourceBasis
    enabled: bool
    conditions: dict[str, RuleCondition]
    severity_function: SeverityFunction
    rationale: str

    @model_validator(mode="after")
    def validate_rule(self) -> "FindingRule":
        if not self.conditions:
            raise ValueError("finding rule must declare at least one condition")
        if any(not name for name in self.conditions):
            raise ValueError("rule condition metric names must be non-empty")
        return self


class SignalFinding(ContractModel):
    finding_id: str
    metric_observation_set_id: str | None = None
    finding_set_input_id: str | None = None
    corpus_id: str
    rule_id: str
    rule_version: str
    finding_type: str
    signal_family: SignalFamily
    target_type: TargetType
    target_id: str
    path: str | None = None
    severity: Severity
    source_metric_ids: list[str]
    rationale: str
    created_at: datetime
    target_provenance: TargetPathProvenance | None = None
    # S051: the 0-based rank within the rule under a ``metric_rank`` severity
    # function (0 = worst by the rule's metric); absent for constant rules and
    # omitted on serialization while absent, so historical findings are unchanged.
    priority: int | None = Field(default=None, ge=0)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):  # type: ignore[no-untyped-def]
        return omit_default_fields(handler(self), self, ("priority",))  # type: ignore[operator]

    @model_validator(mode="after")
    def validate_target_provenance(self) -> "SignalFinding":
        if self.target_provenance is not None and (
            self.target_provenance.target_type != self.target_type
            or self.target_provenance.target_id != self.target_id
            or self.target_provenance.path != self.path
        ):
            raise ValueError("finding target provenance does not match its target")
        return self


class CandidateFindingProvenance(ContractModel):
    """Immutable finding provenance copied into one selected candidate."""

    finding_id: str
    rule_id: str
    rule_version: str
    finding_type: str
    target_type: TargetType
    target_id: str
    source_metric_ids: list[str]
    rule_catalog_id: str
    rule_catalog_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    rule_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    metric_observation_set_id: str | None = None
    finding_set_id: str | None = None
    target_provenance: TargetPathProvenance | None = None

    @model_validator(mode="after")
    def validate_provenance(self) -> "CandidateFindingProvenance":
        if self.source_metric_ids != sorted(self.source_metric_ids):
            raise ValueError("source_metric_ids must be sorted")
        if self.target_provenance is not None and (
            self.target_provenance.target_type != self.target_type
            or self.target_provenance.target_id != self.target_id
        ):
            raise ValueError(
                "candidate finding target provenance does not match its target"
            )
        return self


class ImprovementCandidate(ContractModel):
    candidate_id: str
    finding_ids: list[str]
    finding_provenance: list[CandidateFindingProvenance]
    corpus_id: str
    lane: SignalFamily
    path: str
    target_id: str
    issue_type: str
    objective: str
    required_evidence: list[str]
    priority: int = Field(ge=0)
    selection_reason: str
    selection_policy_id: str
    selection_policy_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    finding_set_id: str | None = None
    selection_set_input_id: str | None = None
    all_target_ids: list[str] = Field(default_factory=list)
    all_target_binding_ids: list[str] = Field(default_factory=list)
    status: CandidateStatus
    target_provenance: TargetPathProvenance | None = None

    @model_validator(mode="after")
    def validate_findings(self) -> "ImprovementCandidate":
        if not self.finding_ids:
            raise ValueError("candidate must reference at least one finding")
        if self.finding_ids != sorted(self.finding_ids):
            raise ValueError("finding_ids must be sorted")
        provenance_ids = [item.finding_id for item in self.finding_provenance]
        if provenance_ids != self.finding_ids:
            raise ValueError(
                "finding_provenance must be ordered exactly like finding_ids"
            )
        if self.all_target_ids and self.all_target_ids != sorted(
            set(self.all_target_ids)
        ):
            raise ValueError("all_target_ids must be sorted and unique")
        if self.all_target_binding_ids and self.all_target_binding_ids != sorted(
            set(self.all_target_binding_ids)
        ):
            raise ValueError("all_target_binding_ids must be sorted and unique")
        provenance_targets = sorted(
            {
                item.target_id
                for item in self.finding_provenance
                if item.target_provenance is not None
            }
        )
        provenance_bindings = sorted(
            {
                item.target_provenance.target_binding_id
                for item in self.finding_provenance
                if item.target_provenance is not None
                and item.target_provenance.target_binding_id is not None
            }
        )
        if self.all_target_ids and self.all_target_ids != provenance_targets:
            raise ValueError("all_target_ids must preserve every finding target")
        if (
            self.all_target_binding_ids
            and self.all_target_binding_ids != provenance_bindings
        ):
            raise ValueError(
                "all_target_binding_ids must preserve every finding target binding"
            )
        if self.target_provenance is not None and (
            self.target_provenance.target_id != self.target_id
            or self.target_provenance.path != self.path
            or all(
                item.target_provenance != self.target_provenance
                for item in self.finding_provenance
            )
        ):
            raise ValueError(
                "candidate target provenance must match the selected target, "
                "path, and one finding provenance record"
            )
        return self


class WorkflowProvenance(ContractModel):
    """Shared finding-to-workflow provenance for every signal lane."""

    lane: SignalFamily
    candidate_id: str
    finding_ids: list[str]
    selection_policy_id: str
    selection_policy_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    lane_protocol_id: str
    lane_protocol_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_finding_ids(self) -> "WorkflowProvenance":
        if not self.finding_ids:
            raise ValueError("workflow provenance requires finding IDs")
        if self.finding_ids != sorted(self.finding_ids):
            raise ValueError("workflow provenance finding_ids must be sorted")
        return self


class DirectWorkflowProvenance(ContractModel):
    """Finding-free provenance for the matched Frontier Direct condition."""

    condition_id: str = "frontier_direct"
    candidate_id: str
    finding_ids: list[str] = Field(default_factory=list)
    lane: None = None
    direct_task_id: str
    direct_task_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope_policy_id: str
    scope_policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    match_record_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_direct_provenance(self) -> "DirectWorkflowProvenance":
        if self.condition_id != "frontier_direct":
            raise ValueError("direct provenance requires frontier_direct")
        if self.finding_ids:
            raise ValueError("direct provenance cannot carry finding IDs")
        return self


class EvidenceRecord(ContractModel):
    evidence_id: str
    source_type: EvidenceSourceType
    source_path: str
    repository_commit: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{40,64}$",
    )
    source_content_hash: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    excerpt: str | None = None
    excerpt_hash: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    claim_supported: str
    relation: EvidenceRelation = EvidenceRelation.SUPPORTS
    confidence: float = Field(ge=0.0, le=1.0)
    research_id: str | None = None
    candidate_id: str | None = None

    @model_validator(mode="after")
    def validate_evidence_location(self) -> "EvidenceRecord":
        if (self.start_line is None) != (self.end_line is None):
            raise ValueError("evidence line range must provide both endpoints")
        if (
            self.start_line is not None
            and self.end_line is not None
            and self.end_line < self.start_line
        ):
            raise ValueError("evidence end_line cannot precede start_line")
        if self.excerpt_hash is not None:
            if self.excerpt is None:
                raise ValueError("excerpt_hash requires an excerpt")
            actual = hashlib.sha256(self.excerpt.encode("utf-8")).hexdigest()
            if actual != self.excerpt_hash:
                raise ValueError("excerpt_hash does not match excerpt")
        return self


class ResearchFinding(ContractModel):
    research_id: str
    candidate_id: str
    corpus_id: str
    schema_version: str = "docspectra.research_finding.v1"
    research_mode: ResearchMode = ResearchMode.CONFIRMATORY
    outcome: ResearchOutcome = ResearchOutcome.SUPPORTED
    claims: list[str]
    evidence_records: list[EvidenceRecord]
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    limitations: list[str]
    sources_searched: list[str] = Field(default_factory=list)
    artifacts_read: list[str] = Field(default_factory=list)
    repository_commit: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{40,64}$",
    )
    researcher_policy_id: str | None = None
    researcher_policy_content_hash: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    context_units_consumed: int = Field(default=0, ge=0)
    context_unit_budget: int = Field(default=0, ge=0)
    created_by: str
    created_at: datetime
    workflow_provenance: WorkflowProvenance | DirectWorkflowProvenance | None = None

    @model_validator(mode="after")
    def validate_research_packet(self) -> "ResearchFinding":
        record_ids = [record.evidence_id for record in self.evidence_records]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("research evidence IDs must be unique")
        if self.evidence_ids and self.evidence_ids != sorted(record_ids):
            raise ValueError("evidence_ids must match sorted evidence records")
        if self.context_units_consumed > self.context_unit_budget:
            raise ValueError("research context consumption exceeds budget")
        if self.outcome in {
            ResearchOutcome.SUPPORTED,
            ResearchOutcome.UNSUPPORTED,
            ResearchOutcome.CONFLICTING_EVIDENCE,
        } and (not self.claims or not self.evidence_records):
            raise ValueError("evidence-bearing research outcomes require claims")
        if (
            self.outcome == ResearchOutcome.INSUFFICIENT_EVIDENCE
            and self.evidence_records
        ):
            raise ValueError("insufficient_evidence cannot carry evidence records")
        return self


class PatchProposal(ContractModel):
    patch_id: str
    candidate_id: str
    corpus_id: str
    author_id: str
    path: str
    summary: str
    rationale: str
    unified_diff: str
    evidence_ids: list[str]
    risk_level: RiskLevel
    expected_effect: str
    created_at: datetime
    workflow_provenance: WorkflowProvenance | DirectWorkflowProvenance | None = None
    patch_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    patch_revision_id: str | None = None
    prior_patch_id: str | None = None
    # S027: the action that constructed ``unified_diff`` and, for an in-place
    # action, where it landed. An ``append_v1`` proposal without a target is
    # a v1 proposal: its identity payload and hash are unchanged.
    patch_type: PatchType = PatchType.APPEND_V1
    edit_target: EditTarget | None = None

    @property
    def is_in_place(self) -> bool:
        return self.patch_type is not PatchType.APPEND_V1 or self.edit_target is not None

    @model_serializer(mode="wrap")
    def serialize_without_default_action(self, handler: object) -> object:
        return omit_default_fields(handler(self), self, ("patch_type", "edit_target"))  # type: ignore[operator]

    def identity_payload(self) -> dict:
        """The final-patch identity payload (v1 for appends, v2 for in-place)."""
        payload = {
            "schema_version": "docspectra.final_patch_identity.v1",
            "candidate_id": self.candidate_id,
            "corpus_id": self.corpus_id,
            "author_id": self.author_id,
            "path": self.path,
            "summary": self.summary,
            "rationale": self.rationale,
            "unified_diff": self.unified_diff,
            "evidence_ids": self.evidence_ids,
            "risk_level": self.risk_level.value,
            "expected_effect": self.expected_effect,
            "workflow_provenance": (
                self.workflow_provenance.model_dump(mode="json")
                if self.workflow_provenance is not None
                else None
            ),
        }
        if self.is_in_place:
            payload["schema_version"] = "docspectra.final_patch_identity.v2"
            payload["patch_type"] = self.patch_type.value
            payload["edit_target"] = (
                self.edit_target.model_dump(mode="json", exclude={"metadata"})
                if self.edit_target is not None
                else None
            )
        return payload

    @model_validator(mode="after")
    def validate_evidence_backed_patch(self) -> "PatchProposal":
        if not self.unified_diff.strip():
            raise ValueError("patch proposal requires a non-empty unified diff")
        if not self.evidence_ids:
            raise ValueError("patch proposal requires evidence IDs")
        if self.evidence_ids != sorted(set(self.evidence_ids)):
            raise ValueError("patch evidence_ids must be sorted and unique")
        target = self.edit_target
        if self.patch_type is PatchType.APPEND_V1:
            if target is not None:
                raise ValueError("append_v1 carries no edit target")
        elif target is None:
            raise ValueError(f"{self.patch_type.value} requires an edit target")
        elif self.patch_type not in (PatchType.LINK_MENTION_V1, PatchType.REPLACE_LINK_V1) and target.is_mention_anchor:
            raise ValueError(f"{self.patch_type.value} target names a heading, not a mention anchor")
        elif self.patch_type is PatchType.REPLACE_LINK_V1:
            # S050: the replaced occurrence's line and link text, the one
            # replaced line and the supported destination (the mention shape).
            if not target.is_mention_anchor or target.replaced_text_sha256 is None:
                raise ValueError("replace_link_v1 target names the occurrence, its line and the link")
        elif self.patch_type is PatchType.REPLACE_SECTION_V1:
            if target.replaced_text_sha256 is None or target.link_target is not None:
                raise ValueError("replace_section_v1 target names the replaced body only")
        elif self.patch_type is PatchType.ADD_LINK_V1:
            if target.link_target is None or target.replaced_text_sha256 is not None:
                raise ValueError("add_link_v1 target names the link only")
        elif self.patch_type is PatchType.LINK_MENTION_V1:
            if not target.is_mention_anchor or target.replaced_text_sha256 is None:
                raise ValueError("link_mention_v1 target names the anchor, its line and the link")
        elif target.link_target is not None or target.replaced_text_sha256 is not None:
            raise ValueError("insert_after_heading_v1 target names the heading only")
        if (self.patch_hash is None) != (self.patch_revision_id is None):
            raise ValueError(
                "patch_hash and patch_revision_id must be jointly present"
            )
        if self.patch_hash is not None:
            payload = self.identity_payload()
            encoded = json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            expected_hash = hashlib.sha256(encoded).hexdigest()
            if self.patch_hash != expected_hash:
                raise ValueError("patch_hash does not bind the final patch content")
            if self.patch_id != f"patch_{expected_hash[:24]}":
                raise ValueError("patch_id does not bind patch_hash")
            revision_payload = json.dumps(
                {
                    "patch_hash": expected_hash,
                    "prior_patch_id": self.prior_patch_id,
                    "schema_version": "docspectra.patch_revision_identity.v1",
                },
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            expected_revision = (
                "patch_revision_"
                + hashlib.sha256(revision_payload).hexdigest()[:24]
            )
            if self.patch_revision_id != expected_revision:
                raise ValueError("patch_revision_id does not match patch content")
        return self


class EditorDecision(ContractModel):
    editor_decision_id: str
    patch_id: str
    editor_id: str
    round_number: int = Field(default=1, ge=1, le=3)
    decision: EditorDecisionType
    objections: list[EditorObjectionType]
    required_changes: list[str]
    evidence_assessment: str
    risk_assessment: str
    created_at: datetime
    workflow_provenance: WorkflowProvenance | DirectWorkflowProvenance | None = None


class AuthorRevisionResponse(ContractModel):
    revision_response_id: str
    patch_id: str
    editor_decision_id: str
    round_number: int = Field(ge=1)
    response_type: RevisionResponseType
    changes_made: list[str]
    new_unified_diff: str | None = None
    response_rationale: str
    created_at: datetime
    workflow_provenance: WorkflowProvenance | DirectWorkflowProvenance | None = None


class MergeDecision(ContractModel):
    merge_decision_id: str
    input_patch_ids: list[str]
    accepted_patch_ids: list[str]
    rejected_patch_ids: list[str]
    merged_patch_ids: list[str]
    conflicts: list[str]
    requires_human_review: bool
    rationale: str
    created_at: datetime


class SupervisorDecision(ContractModel):
    supervisor_decision_id: str
    patch_id: str
    decision: SupervisorDecisionType
    rationale: str
    policy_decision_ids: list[str]
    budget_decision_ids: list[str]
    created_at: datetime


class RevisionPlan(ContractModel):
    revision_plan_id: str
    corpus_id: str
    baseline_commit: str | None = None
    candidate_branch: str
    accepted_patch_ids: list[str]
    deferred_patch_ids: list[str]
    rejected_patch_ids: list[str]
    summary: str
    created_at: datetime


class RetrievalArenaRun(ContractModel):
    retrieval_run_id: str
    experiment_id: str
    corpus_id: str
    condition: RetrievalCondition
    repo_path: str
    git_commit: str | None = None
    config_path: str
    started_at: datetime
    completed_at: datetime | None = None
    status: RunStatus
    metrics: dict[str, float | None]
    unavailable_metrics: dict[str, str] = Field(default_factory=dict)
    artifact_paths: list[str]
    retrieval_arena_repo: str
    retrieval_arena_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    retrieval_arena_ref: str | None = None
    retrieval_arena_dirty: bool
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    scoring_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    query_set_id: str
    query_set_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    corpus_snapshot_id: str
    graph_snapshot_id: str | None = None
    graph_transformation_version: str | None = None
    support_surface_id: str | None = None
    resolved_run_identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    replay_manifest_path: str
    replay_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    metric_schema_version: str
    dataset_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    ordered_query_ids: list[str] = Field(default_factory=list)
    question_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    answer_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    support_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    exporter_policy_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    evaluator_policy_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    immutable_evaluator_policy_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    retained_baseline_lock_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    graph_policy_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )

    @model_validator(mode="after")
    def validate_retrieval_run(self) -> "RetrievalArenaRun":
        if self.retrieval_arena_dirty:
            raise ValueError(
                "normalized primary retrieval runs require a clean evaluator"
            )
        numeric_metrics = {
            name for name, value in self.metrics.items() if value is not None
        }
        if numeric_metrics & set(self.unavailable_metrics):
            raise ValueError("metrics cannot be both numeric and unavailable")
        declared_none = {
            name for name, value in self.metrics.items() if value is None
        }
        if declared_none != set(self.unavailable_metrics):
            raise ValueError(
                "null metric values must exactly match unavailable_metrics"
            )
        if self.artifact_paths != sorted(set(self.artifact_paths)):
            raise ValueError("retrieval artifact paths must be sorted and unique")
        if len(self.ordered_query_ids) != len(set(self.ordered_query_ids)):
            raise ValueError("ordered retrieval query IDs must be unique")
        identity_fields = (
            self.question_hash,
            self.answer_hash,
            self.support_hash,
            self.exporter_policy_hash,
            self.evaluator_policy_hash,
            self.graph_policy_hash,
        )
        if self.ordered_query_ids and any(value is None for value in identity_fields):
            raise ValueError(
                "ordered query IDs require complete development evaluation identity"
            )
        if (self.graph_snapshot_id is None) != (
            self.graph_transformation_version is None
        ):
            raise ValueError(
                "graph snapshot and transformation version must be jointly available"
            )
        return self


class ModelInvocation(ContractModel):
    invocation_id: str
    session_id: str
    step_name: str
    agent_role: str
    model_provider: str
    model_name: str
    model_tier: int = Field(ge=0)
    input_token_estimate: int = Field(ge=0)
    output_token_count: int | None = Field(default=None, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    declared_model_identity_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    observed_model_identity_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    observed_model_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    status: RunStatus
    created_at: datetime


class TokenUsage(ContractModel):
    usage_id: str
    invocation_id: str
    session_id: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    budget_limit_tokens: int = Field(ge=0)
    created_at: datetime


class BudgetDecision(ContractModel):
    budget_decision_id: str
    session_id: str
    step_name: str
    decision: BudgetDecisionType
    reason: str
    estimated_tokens: int = Field(ge=0)
    remaining_budget: int = Field(ge=0)
    created_at: datetime


class PolicyDecision(ContractModel):
    policy_decision_id: str
    session_id: str
    actor: str
    action: str
    resource: str
    decision: PolicyDecisionType
    reason: str
    created_at: datetime


class AuditEvent(ContractModel):
    audit_event_id: str
    session_id: str
    trace_id: str
    actor: str
    action: str
    resource: str
    result: str
    timestamp: datetime


class TraceEvent(ContractModel):
    trace_event_id: str
    trace_id: str
    parent_span_id: str | None = None
    span_id: str
    name: str
    event_type: str
    started_at: datetime
    ended_at: datetime | None = None
    status: RunStatus
    attributes: dict[str, JsonValue]


class PatchProvenance(ContractModel):
    provenance_id: str
    patch_id: str
    finding_id: str
    candidate_id: str
    research_ids: list[str]
    editor_decision_ids: list[str]
    merge_decision_id: str | None = None
    supervisor_decision_id: str
    applied: bool
    applied_commit: str | None = None
    created_at: datetime
