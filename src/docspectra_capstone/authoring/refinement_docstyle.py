"""The docstyle preparer and the two family actions (S051 object check; S051a actions).

Spec §4's discipline for the docstyle lane: before any model call the
preparer establishes, from the unit's own text and the S051 catalogs,
whether the candidate's object exists -- a vagueness marker for
``DOCSTYLE_VAGUE_UNIT``, a pronoun for ``DOCSTYLE_UNGROUNDED_UNIT``, an
imperative sentence in a list-free section for ``DOCSTYLE_PROSE_PROCEDURE``.
A candidate with no object (a control sample of the ``corpus`` frame lands
here most of the time) terminates ``unsupported_or_unrepairable:no_object``
with zero calls, no ``model_calls/`` entry, no proposal and no candidate
branch: spec §12's no-defect outcome, counted as a row.

S051a registers the two actions Measurement 2 authorised (S051 record §5):

* ``specify_unit_v1`` for ``DOCSTYLE_VAGUE_UNIT`` -- one paragraph unit
  rewritten through a unit-bounded ``replace_section_v1`` target. Its product
  evidence is the unit-scoped content-excerpt search of Measurement 2
  (``content_evidence.ContentEvidenceSearch``; evidence class
  ``documentation_cross_reference`` on VS Code), run here with zero calls; a
  unit with no kept excerpt terminates ``content_evidence_missing``. The
  invariant: every hedge removed is replaced by content whose new content
  tokens all occur in a cited excerpt (an added literal, identifier or code
  span is a new content token). Mechanical refusals before the editor, in
  order: ``content_evidence_required``, ``editorial_as_content_evidence``,
  ``marker_removed_without_evidenced_token``, ``token_not_in_content_evidence``,
  ``diff_outside_unit``, ``sentence_count_changed``, ``literal_changed``,
  ``link_or_marker_added``.
* ``enumerate_procedure_v1`` for ``DOCSTYLE_PROSE_PROCEDURE`` -- the section's
  own prose turned into an ordered list (every item ``1.``, Markdown's
  auto-numbering) through ``replace_section_v1`` on the section body located
  by its heading line; fenced blocks, tables and blockquotes byte-identical;
  sentence boundaries the only admitted split points; the ordered
  content-token sequence preserved. No external evidence
  (``content_evidence_required`` waived for this action only; the patch cites
  the finding's diagnostic record). Refusals: ``token_sequence_changed``,
  ``sentence_dropped_or_added``, ``diff_outside_section``,
  ``protected_block_changed``, ``link_or_marker_added``; a body over 120
  lines is ``replacement_too_large`` at preparation.

``ground_pronoun_v1`` (``DOCSTYLE_UNGROUNDED_UNIT``) is deferred to Tier 2;
its candidates terminate ``no_action_registered``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from docspectra_capstone.artifacts import read_jsonl, stable_id
from docspectra_capstone.contracts import (
    ACTION_SPACES,
    AuthorRolePayload,
    EvidenceCitation,
    EvidenceRecord,
    ImprovementCandidate,
    PatchType,
    TextUnit,
    TextUnitType,
)
from docspectra_capstone.contracts.core import EvidenceRelation, EvidenceSourceType, SignalFamily, TargetType
from docspectra_capstone.contracts.refinement_v2 import (
    DISPOSITION_UNSUPPORTED,
    EVIDENCE_RECORD_MAX_CHARS,
    PATCH_TYPE_BY_ACTION,
    REASON_ACTION_INCOMPATIBLE,
    REASON_ACTION_NOT_ADMITTED,
    REASON_AUTHOR_REFUSED,
    REASON_CONTENT_EVIDENCE_MISSING,
    REASON_CONTENT_EVIDENCE_REQUIRED,
    REASON_CONTEXT_LIMIT,
    REASON_DIFF_OUTSIDE_SECTION,
    REASON_DIFF_OUTSIDE_UNIT,
    REASON_EDITORIAL_AS_CONTENT_EVIDENCE,
    REASON_EVIDENCE_ID_UNKNOWN,
    REASON_FINDING_TYPE_OUT_OF_SCOPE,
    REASON_LINK_OR_MARKER_ADDED,
    REASON_LITERAL_CHANGED,
    REASON_MARKER_REMOVED_WITHOUT_EVIDENCED_TOKEN,
    REASON_NO_ACTION_REGISTERED,
    REASON_NO_OBJECT,
    REASON_OPERAND_FORBIDDEN,
    REASON_PROTECTED_BLOCK_CHANGED,
    REASON_SENTENCE_COUNT_CHANGED,
    REASON_SENTENCE_DROPPED_OR_ADDED,
    REASON_TARGET_MISMATCH,
    REASON_TARGET_STALE,
    REASON_TOKEN_NOT_IN_CONTENT_EVIDENCE,
    REASON_TOKEN_SEQUENCE_CHANGED,
    TARGET_CONTEXT_MAX_CHARS,
    ACTIONS_BY_DEFICIENCY,
    AuthorDiagnosis,
    AuthorIntervention,
    ContentExcerptEvidence,
    DiagnosisOutcome,
    DocstyleTargetObject,
    EvidenceRole,
    InterventionAction,
    RoutedEvidence,
    TargetContext,
)
from docspectra_capstone.ingestion.markdown import ATX_HEADING_RE, REFERENCE_DEFINITION_RE
from docspectra_capstone.metrics.docstyle import DocstyleMatchers, _normalized_text, measure_unit
from docspectra_capstone.metrics.docstyle_catalogs import load_docstyle_catalogs

from .content_evidence import (
    ContentEvidenceSearch,
    Excerpt,
    choose_excerpts,
    content_tokens,
    literal_tokens,
    ordered_token_sequence,
    path_class,
    token_occurs,
)
from .edit_constructor import (
    FENCE_RE,
    INLINE_LINK_RE,
    REPLACE_BODY_LINE_CAP,
    REASON_REPLACEMENT_TOO_LARGE,
    EditTargetError,
    build_replace_section_at_line_diff,
    build_replace_unit_diff,
    scan_headings,
)
from .refinement_v2 import (
    ConstructedRepair,
    LinkRepairRefused,
    LinkRepairRejected,
    Preparation,
    route_evidence,
)

DOCSTYLE_RULE_OBJECTS = {
    "DOCSTYLE_VAGUE_UNIT": "vagueness_marker",
    "DOCSTYLE_UNGROUNDED_UNIT": "pronoun",
    "DOCSTYLE_PROSE_PROCEDURE": "imperative_sentence",
}
# S051a: the action each rule runs; a rule without an entry terminates ``no_action_registered``.
DOCSTYLE_RULE_ACTIONS = {
    "DOCSTYLE_VAGUE_UNIT": InterventionAction.SPECIFY_UNIT_V1,
    "DOCSTYLE_PROSE_PROCEDURE": InterventionAction.ENUMERATE_PROCEDURE_V1,
}
DOCSTYLE_CONTEXT_RADIUS = 2
ITEM_MARKER = "1. "
_LEADING_ITEM_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+")
_TABLE_LINE = re.compile(r"^\s*\|")
_QUOTE_LINE = re.compile(r"^\s*>")
_REFERENCE_LINK = re.compile(r"\[[^\]]+\]\s*\[[^\]]*\]")
_MATCHERS: dict[str, DocstyleMatchers] = {}


def docstyle_matchers() -> DocstyleMatchers:
    if "default" not in _MATCHERS:
        _MATCHERS["default"] = DocstyleMatchers.build(load_docstyle_catalogs())
    return _MATCHERS["default"]


def candidate_rule_id(candidate: ImprovementCandidate) -> str | None:
    rule_id = candidate.metadata.get("rule_id")
    if isinstance(rule_id, str) and rule_id:
        return rule_id
    return candidate.finding_provenance[0].rule_id if candidate.finding_provenance else None


def candidate_target_type(candidate: ImprovementCandidate) -> TargetType:
    return TargetType(str(candidate.metadata.get("target_type", candidate.finding_provenance[0].target_type.value)))


@dataclass
class DocstyleIngestion:
    """The slot's text units and section nodes, read once per lane (S051a)."""

    units: list[TextUnit]
    nodes: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, ingestion_dir: str | Path) -> "DocstyleIngestion":
        root = Path(ingestion_dir)
        nodes: dict[str, dict[str, Any]] = {}
        for line in (root / "doc_nodes.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                nodes[record["node_id"]] = record
        return cls(units=read_jsonl(root / "text_units.jsonl", TextUnit), nodes=nodes)

    def prose_units(self, candidate: ImprovementCandidate) -> list[TextUnit]:
        prose = (TextUnitType.PARAGRAPH, TextUnitType.LIST_ITEM)
        target_type = candidate_target_type(candidate)
        if target_type is TargetType.TEXT_UNIT:
            return [unit for unit in self.units if unit.text_unit_id == candidate.target_id and unit.unit_type in prose]
        if target_type is TargetType.SECTION:
            return [unit for unit in self.units if unit.node_id == candidate.target_id and unit.unit_type in prose]
        return [unit for unit in self.units if unit.path == candidate.path and unit.unit_type in prose]


def target_units(candidate: ImprovementCandidate, *, ingestion_dir: Path) -> list[TextUnit]:
    """The paragraph/list-item units the candidate's object is read from (the unit itself, or the section's)."""
    return DocstyleIngestion.load(ingestion_dir).prose_units(candidate)


@dataclass(frozen=True)
class ObjectCheck:
    rule_id: str | None
    units: list[TextUnit]
    counts: dict[str, int]
    has_object: bool
    action: InterventionAction | None

    @property
    def reason(self) -> str:
        if not self.has_object:
            return REASON_NO_OBJECT
        return REASON_NO_ACTION_REGISTERED if self.action is None else ""


def check_docstyle_object(candidate: ImprovementCandidate, *, ingestion: DocstyleIngestion,
                          matchers: DocstyleMatchers | None = None) -> ObjectCheck:
    """S051: the zero-call object check of one docstyle candidate, and the action its rule registers."""
    rule_id = candidate_rule_id(candidate)
    object_kind = DOCSTYLE_RULE_OBJECTS.get(rule_id or "")
    if object_kind is None:
        return ObjectCheck(rule_id, [], {}, False, None)
    matchers = matchers or docstyle_matchers()
    units = ingestion.prose_units(candidate)
    measurements = [measure_unit(unit.text, unit.unit_type, matchers) for unit in units]
    counts = {
        "vagueness_marker": sum(m.vagueness_count for m in measurements),
        "pronoun": sum(m.pronoun_count for m in measurements),
        "imperative_sentence": sum(m.imperative_sentence_count for m in measurements),
        "list_item": sum(m.list_item_count for m in measurements),
        "unit": len(units),
    }
    has_object = counts[object_kind] >= 1
    if rule_id == "DOCSTYLE_PROSE_PROCEDURE":
        has_object = has_object and counts["list_item"] == 0
    return ObjectCheck(rule_id, units, {k: v for k, v in counts.items() if v}, has_object,
                       DOCSTYLE_RULE_ACTIONS.get(rule_id or "") if has_object else None)


# ---------------------------------------------------------------------------
# The section body (enumerate) and the unit lines (specify) as written
# ---------------------------------------------------------------------------


def section_body_range(lines: list[str], heading_line: int) -> tuple[int, int] | None:
    """The section's own body: 1-based inclusive lines after ``heading_line`` up to the next heading of any level."""
    headings = scan_headings(lines)
    if not any(index == heading_line - 1 for index, _level, _title in headings):
        return None
    end = len(lines)
    for index, _level, _title in headings:
        if index > heading_line - 1:
            end = index
            break
    start, stop = heading_line + 1, end
    while start <= stop and not lines[start - 1].strip():
        start += 1
    while stop >= start and not lines[stop - 1].strip():
        stop -= 1
    if start > stop:
        return None
    return start, stop


def _protected_block_lines(lines: list[str]) -> list[tuple[str, list[str]]]:
    """The body segmented in order: ``("prose", lines)`` runs and protected ``("block", lines)`` (fences, tables, quotes)."""
    segments: list[tuple[str, list[str]]] = []
    index = 0
    while index < len(lines):
        raw = lines[index].rstrip("\r\n")
        fence = FENCE_RE.match(raw.lstrip())
        if fence:
            marker = fence.group(1)
            block = [raw]
            index += 1
            while index < len(lines):
                block.append(lines[index].rstrip("\r\n"))
                closed = lines[index].lstrip().startswith(marker)
                index += 1
                if closed:
                    break
            segments.append(("block", block))
            continue
        if _TABLE_LINE.match(raw) or _QUOTE_LINE.match(raw):
            pattern = _TABLE_LINE if _TABLE_LINE.match(raw) else _QUOTE_LINE
            block = []
            while index < len(lines) and pattern.match(lines[index].rstrip("\r\n")):
                block.append(lines[index].rstrip("\r\n"))
                index += 1
            segments.append(("block", block))
            continue
        if REFERENCE_DEFINITION_RE.match(raw):
            segments.append(("block", [raw]))
            index += 1
            continue
        if not raw.strip():
            index += 1
            continue
        run = []
        while index < len(lines):
            current = lines[index].rstrip("\r\n")
            if (FENCE_RE.match(current.lstrip()) or _TABLE_LINE.match(current) or _QUOTE_LINE.match(current)
                    or REFERENCE_DEFINITION_RE.match(current)):
                break
            run.append(current)
            index += 1
        run_lines = [line for line in run if line.strip()]
        if segments and segments[-1][0] == "prose":
            segments[-1][1].extend(run_lines)
        elif run_lines:
            segments.append(("prose", run_lines))
    return segments


# ---------------------------------------------------------------------------
# Preparation (zero calls)
# ---------------------------------------------------------------------------


def _evidence_record(*, evidence_id: str, source_path: str, line_start: int, line_end: int, excerpt: str,
                     claim: str, research_id: str, candidate_id: str, source_identity: str,
                     metadata: dict[str, Any]) -> EvidenceRecord:
    excerpt = excerpt[:EVIDENCE_RECORD_MAX_CHARS]
    suffix = source_path.rsplit(".", 1)[-1].lower() if "." in source_path else ""
    source_type = (EvidenceSourceType.DOC if suffix in ("md", "markdown")
                   else EvidenceSourceType.CONFIG if suffix in ("json", "yml", "yaml", "toml", "ini")
                   else EvidenceSourceType.CODE)
    return EvidenceRecord(
        evidence_id=evidence_id, source_type=source_type, source_path=source_path,
        repository_commit=source_identity or None, start_line=line_start, end_line=line_end, excerpt=excerpt,
        excerpt_hash=hashlib.sha256(excerpt.encode("utf-8")).hexdigest(), claim_supported=claim,
        relation=EvidenceRelation.SUPPORTS, confidence=1.0, research_id=research_id, candidate_id=candidate_id,
        metadata=metadata,
    )


def _target_context(target: DocstyleTargetObject, lines: list[str]) -> TargetContext | None:
    start = max(1, target.line_start - DOCSTYLE_CONTEXT_RADIUS)
    end = min(len(lines), target.line_end + DOCSTYLE_CONTEXT_RADIUS)
    text = "\n".join(line.rstrip("\r\n") for line in lines[start - 1:end])
    if len(text) > TARGET_CONTEXT_MAX_CHARS:
        start, end = target.line_start, target.line_end
        text = "\n".join(line.rstrip("\r\n") for line in lines[start - 1:end])
        if len(text) > TARGET_CONTEXT_MAX_CHARS:
            return None
    return TargetContext(object_id=target.object_id, path=target.path, source_line=target.line_start,
                         original_text=target.original_text, context_start_line=start, context_end_line=end,
                         context_text=text, docstyle_object=target)


@dataclass(frozen=True)
class DocstyleTarget:
    """The prepared object, its bounded context and its finding record (the preparer's and the calibration's)."""

    target: DocstyleTargetObject
    context: TargetContext | None
    finding: RoutedEvidence
    claim: str


def docstyle_target_of(*, path: str, source_context: str, rule_id: str, target_type: str, target_id: str,
                       line_start: int, line_end: int, heading_line: int | None, heading_text: str,
                       finding_ids: list[str], counts: dict[str, int], source_identity: str = "") -> DocstyleTarget:
    """Build the docstyle object for the given lines of the page as written (shared by the preparer and ``--cases``)."""
    lines = source_context.splitlines(keepends=True)
    original_text = "\n".join(line.rstrip("\r\n") for line in lines[line_start - 1:line_end])
    target = DocstyleTargetObject(
        object_id=stable_id("docstyle_object", {"path": path, "target_type": target_type, "target_id": target_id,
                                                 "rule_id": rule_id, "line_start": line_start, "line_end": line_end}),
        path=path, target_type=target_type, target_id=target_id, rule_id=rule_id,
        source_line=line_start, line_start=line_start, line_end=line_end, original_text=original_text,
        heading_text=heading_text, heading_line=heading_line, source_identity=source_identity,
    )
    kind = "unit" if target_type == "text_unit" else "section"
    claim = (f"{rule_id}: the {kind} on lines {line_start}-{line_end} carries "
             + (f"{counts.get('vagueness_marker', 0)} vagueness markers" if rule_id == "DOCSTYLE_VAGUE_UNIT"
                else f"{counts.get('imperative_sentence', 0)} imperative sentences and no list item"))
    finding = RoutedEvidence(
        evidence_id="finding:" + ":".join(finding_ids), role=EvidenceRole.DIAGNOSTIC,
        source_path=path, start_line=line_start, end_line=line_end,
        excerpt=original_text[:EVIDENCE_RECORD_MAX_CHARS], claim=claim,
    )
    return DocstyleTarget(target, _target_context(target, lines), finding, claim)


def prepare_docstyle_candidate(
    candidate: ImprovementCandidate,
    *,
    ingestion_dir: str | Path | None = None,
    ingestion: DocstyleIngestion | None = None,
    matchers: DocstyleMatchers | None = None,
    source_context: str | None = None,
    citations: list[EvidenceCitation] | None = None,
    editorial_globs: tuple[str, ...] | list[str] | None = None,
    source_identity: str = "",
    research_id: str = "",
    evidence_search: ContentEvidenceSearch | None = None,
) -> Preparation:
    """Spec §4-§5 for one docstyle candidate; zero model calls.

    The object check first (S051); then the rule's action, the docstyle
    object, its bounded context, the finding's diagnostic record and -- for
    ``specify_unit_v1`` -- the content excerpts (``evidence_search``; a unit
    with none terminates ``content_evidence_missing``). A candidate whose
    rule registers no action terminates ``no_action_registered``. Without
    ``source_context`` only the object check runs (a candidate with an
    action is then reported non-terminal with an empty context, which the
    Negotiator never does).
    """
    if candidate.lane is not SignalFamily.DOCSTYLE:
        return Preparation([], {}, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_FINDING_TYPE_OUT_OF_SCOPE)
    matchers = matchers or docstyle_matchers()
    if ingestion is None:
        if ingestion_dir is None:
            raise ValueError("the docstyle preparer needs the ingestion (text units and nodes)")
        ingestion = DocstyleIngestion.load(ingestion_dir)
    check = check_docstyle_object(candidate, ingestion=ingestion, matchers=matchers)
    if check.rule_id is None or check.rule_id not in DOCSTYLE_RULE_OBJECTS:
        return Preparation([], {}, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_FINDING_TYPE_OUT_OF_SCOPE)
    if not check.has_object or check.action is None:
        return Preparation([], check.counts, 0, disposition=DISPOSITION_UNSUPPORTED, reason=check.reason)
    if source_context is None:
        return Preparation([], check.counts, 0)
    lines = source_context.splitlines(keepends=True)
    path = candidate.path
    target_type = candidate_target_type(candidate)
    if check.action is InterventionAction.SPECIFY_UNIT_V1:
        unit = check.units[0]
        if unit.start_line is None or unit.end_line is None or unit.end_line > len(lines):
            return Preparation([], check.counts, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_TARGET_STALE)
        line_start, line_end = unit.start_line, unit.end_line
        written = " ".join(" ".join(line.strip() for line in lines[line_start - 1:line_end]).split())
        if written != " ".join(unit.text.split()):
            # the page moved under the ingestion (the unit is not at its lines): zero calls, one row
            return Preparation([], check.counts, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_TARGET_STALE)
        heading = None
        for index, _level, title in scan_headings(lines):
            if index < line_start - 1:
                heading = (index + 1, title)
        heading_line, heading_text = heading if heading is not None else (None, "")
    else:
        node = ingestion.nodes.get(candidate.target_id) if target_type is TargetType.SECTION else None
        heading_line = (node or {}).get("metadata", {}).get("start_line")
        if node is None or not isinstance(heading_line, int):
            return Preparation([], check.counts, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_TARGET_STALE)
        heading_written = next((title for index, _level, title in scan_headings(lines) if index == heading_line - 1), None)
        if heading_written is None or heading_written != " ".join(str(node.get("title", "")).split()):
            return Preparation([], check.counts, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_TARGET_STALE)
        body = section_body_range(lines, heading_line)
        if body is None:
            return Preparation([], check.counts, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_TARGET_STALE)
        line_start, line_end = body
        heading_text = str(node.get("title", ""))
        if line_end - line_start + 1 > REPLACE_BODY_LINE_CAP:
            return Preparation([], check.counts, 0, disposition=DISPOSITION_UNSUPPORTED,
                               reason=REASON_REPLACEMENT_TOO_LARGE)
    if not any(line.strip() for line in lines[line_start - 1:line_end]):
        return Preparation([], check.counts, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_TARGET_STALE)
    built = docstyle_target_of(
        path=path, source_context=source_context, rule_id=check.rule_id, target_type=target_type.value,
        target_id=candidate.target_id, line_start=line_start, line_end=line_end, heading_line=heading_line,
        heading_text=heading_text, finding_ids=list(candidate.finding_ids), counts=check.counts,
        source_identity=source_identity)
    target, context, finding, claim = built.target, built.context, built.finding, built.claim
    preparation = Preparation([target], check.counts, 0, primary=target)
    if context is None:
        preparation.disposition, preparation.reason = DISPOSITION_UNSUPPORTED, REASON_CONTEXT_LIMIT
        return preparation
    evidence_records = [_evidence_record(
        evidence_id=finding.evidence_id, source_path=path, line_start=line_start, line_end=line_end,
        excerpt=target.original_text, claim=claim, research_id=research_id, candidate_id=candidate.candidate_id,
        source_identity=source_identity, metadata={"subtype": "finding", "rule_id": check.rule_id})]
    if check.action is InterventionAction.SPECIFY_UNIT_V1:
        if evidence_search is None:
            preparation.disposition, preparation.reason = DISPOSITION_UNSUPPORTED, REASON_CONTENT_EVIDENCE_MISSING
            return preparation
        excerpts, kept, dropped = evidence_search.excerpts_for(target.original_text, own_path=path)
        chosen = choose_excerpts(excerpts)
        preparation.occurrence_classes = {**preparation.occurrence_classes,
                                          "content_tokens_kept": len(kept), "content_tokens_dropped": len(dropped),
                                          "content_excerpts_found": len(excerpts)}
        preparation.occurrence_classes = {k: v for k, v in preparation.occurrence_classes.items() if v}
        if not chosen:
            preparation.disposition, preparation.reason = DISPOSITION_UNSUPPORTED, REASON_CONTENT_EVIDENCE_MISSING
            return preparation
        for item in chosen:
            record = ContentExcerptEvidence(
                evidence_id=stable_id("content_excerpt", {"path": path, "object": target.object_id,
                                                          "source_path": item.path, "line": item.line}),
                source_path=item.path, line=item.line, excerpt=item.text, matched_tokens=list(item.tokens),
                path_class=path_class(item.path))
            preparation.product_evidence.append(record)
            evidence_records.append(_evidence_record(
                evidence_id=record.evidence_id, source_path=item.path, line_start=item.line, line_end=item.line,
                excerpt=item.text,
                claim=f"documentation_cross_reference: line {item.line} of {item.path} names {', '.join(item.tokens)}",
                research_id=research_id, candidate_id=candidate.candidate_id, source_identity=source_identity,
                metadata={"subtype": record.subtype, "path_class": record.path_class,
                          "matched_tokens": list(item.tokens)}))
    preparation.diagnostic_evidence, preparation.editorial_policy = route_evidence(
        list(citations or []), editorial_globs=tuple(editorial_globs or ()) or (".github/**",), finding=finding)
    preparation.target_context = context
    preparation.evidence_records = evidence_records
    return preparation


# ---------------------------------------------------------------------------
# Mechanical checks and construction (spec §8, the S051a refusal lists)
# ---------------------------------------------------------------------------


def marker_counts(text: str, matchers: DocstyleMatchers) -> tuple[Counter, Counter]:
    """Per-entry occurrence counts of the vagueness and the constraint catalogs in ``text``."""
    normalized = _normalized_text(text)
    return Counter(matchers.vagueness.findall(normalized)), Counter(matchers.constraint.findall(normalized))


def link_count(text: str) -> int:
    return len(INLINE_LINK_RE.findall(text)) + len(_REFERENCE_LINK.findall(text))


def _added_entries(before: Counter, after: Counter) -> list[str]:
    return sorted(entry for entry, count in after.items() if count > before.get(entry, 0))


def _strip_item_marker(item: str) -> str:
    return " ".join(_LEADING_ITEM_MARKER.sub("", item, count=1).split())


def _check_specify(payload: AuthorRolePayload, diagnosis: AuthorDiagnosis, intervention: AuthorIntervention,
                   target: DocstyleTargetObject, content: list[ContentExcerptEvidence], *, matchers: DocstyleMatchers,
                   fail: Callable[..., LinkRepairRejected]) -> str:
    """The specify checks in the prompt's order; returns the replacement text."""
    replacement = intervention.operands.text
    if not replacement.strip():
        raise fail(REASON_OPERAND_FORBIDDEN, "specify_unit_v1 requires text")
    if intervention.operands.items:
        raise fail(REASON_OPERAND_FORBIDDEN, "specify_unit_v1 carries no items")
    unit_text = target.original_text
    vague_before, constraint_before = marker_counts(unit_text, matchers)
    vague_after, constraint_after = marker_counts(replacement, matchers)
    removed = max(0, sum(vague_before.values()) - sum(vague_after.values()))
    new_tokens = sorted({token.text for token in [*content_tokens(replacement), *literal_tokens(replacement)]
                         if not token_occurs(token.text, unit_text)})
    if removed >= 1 and not new_tokens:
        raise fail(REASON_MARKER_REMOVED_WITHOUT_EVIDENCED_TOKEN, f"{removed} marker(s) removed, no new content token")
    excerpts = [record.excerpt for record in content]
    unevidenced = [token for token in new_tokens if not any(token_occurs(token, excerpt) for excerpt in excerpts)]
    if unevidenced:
        raise fail(REASON_TOKEN_NOT_IN_CONTENT_EVIDENCE, ", ".join(unevidenced[:5]))
    context = payload.target_context
    assert context is not None
    outside = {line.strip() for number, line in enumerate(context.context_text.splitlines(), start=context.context_start_line)
               if line.strip() and not (target.line_start <= number <= target.line_end)}
    replacement_lines = [line.strip() for line in replacement.splitlines() if line.strip()]
    if any(line in outside for line in replacement_lines) or any(ATX_HEADING_RE.match(line) for line in replacement_lines):
        raise fail(REASON_DIFF_OUTSIDE_UNIT)
    before_measure = measure_unit(unit_text, TextUnitType.PARAGRAPH, matchers)
    after_measure = measure_unit(replacement, TextUnitType.PARAGRAPH, matchers)
    if before_measure.sentence_count != after_measure.sentence_count:
        raise fail(REASON_SENTENCE_COUNT_CHANGED, f"{before_measure.sentence_count} -> {after_measure.sentence_count}")
    dropped = [token.text for token in literal_tokens(unit_text) if not token_occurs(token.text, replacement)]
    if dropped:
        raise fail(REASON_LITERAL_CHANGED, ", ".join(dropped[:5]))
    added_markers = _added_entries(vague_before, vague_after) + _added_entries(constraint_before, constraint_after)
    if link_count(replacement) > link_count(unit_text) or added_markers:
        raise fail(REASON_LINK_OR_MARKER_ADDED, ", ".join(added_markers[:5]) or "link")
    return replacement


def _check_enumerate(intervention: AuthorIntervention, target: DocstyleTargetObject, source_lines: list[str], *,
                     matchers: DocstyleMatchers, fail: Callable[..., LinkRepairRejected]) -> str:
    """The enumerate checks; returns the constructed replacement body (items and the protected blocks in order)."""
    if intervention.operands.text.strip():
        raise fail(REASON_OPERAND_FORBIDDEN, "enumerate_procedure_v1 carries items, not text")
    raw_items = list(intervention.operands.items)
    if not raw_items:
        raise fail(REASON_OPERAND_FORBIDDEN, "enumerate_procedure_v1 requires items")
    body = source_lines[target.line_start - 1:target.line_end]
    segments = _protected_block_lines(body)
    items: list[str] = []
    for raw in raw_items:
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if FENCE_RE.match(stripped) or _TABLE_LINE.match(stripped) or _QUOTE_LINE.match(stripped):
                raise fail(REASON_PROTECTED_BLOCK_CHANGED, "an item reproduces a protected block line")
            if ATX_HEADING_RE.match(stripped):
                raise fail(REASON_DIFF_OUTSIDE_SECTION, "an item is a heading")
        items.append(_strip_item_marker(" ".join(raw.split())))
    items = [item for item in items if item]
    if not items:
        raise fail(REASON_OPERAND_FORBIDDEN, "enumerate_procedure_v1 requires items")
    prose_runs = [" ".join(lines) for kind, lines in segments if kind == "prose"]
    prose_text = " ".join(prose_runs)
    items_text = " ".join(items)
    before_sentences = sum(measure_unit(run, TextUnitType.PARAGRAPH, matchers).sentence_count for run in prose_runs)
    item_sentences = [measure_unit(item, TextUnitType.PARAGRAPH, matchers).sentence_count for item in items]
    if before_sentences != sum(item_sentences) or any(count == 0 for count in item_sentences):
        raise fail(REASON_SENTENCE_DROPPED_OR_ADDED, f"{before_sentences} sentences -> {sum(item_sentences)} in {len(items)} items")
    tokens = {token.text for token in [*content_tokens(prose_text), *literal_tokens(prose_text),
                                       *content_tokens(items_text), *literal_tokens(items_text)]}
    if ordered_token_sequence(prose_text, tokens) != ordered_token_sequence(items_text, tokens):
        raise fail(REASON_TOKEN_SEQUENCE_CHANGED)
    vague_before, constraint_before = marker_counts(prose_text, matchers)
    vague_after, constraint_after = marker_counts(items_text, matchers)
    added_markers = _added_entries(vague_before, vague_after) + _added_entries(constraint_before, constraint_after)
    if link_count(items_text) > link_count(prose_text) or added_markers:
        raise fail(REASON_LINK_OR_MARKER_ADDED, ", ".join(added_markers[:5]) or "link")
    # items are assigned to the prose runs in order by sentence count (a run's items cover exactly its sentences)
    out: list[str] = []
    cursor = 0
    for kind, lines in segments:
        if out:
            out.append("")
        if kind == "block":
            out.extend(lines)
            continue
        need = measure_unit(" ".join(lines), TextUnitType.PARAGRAPH, matchers).sentence_count
        taken = 0
        while taken < need and cursor < len(items):
            out.append(f"{ITEM_MARKER}{items[cursor]}")
            taken += item_sentences[cursor]
            cursor += 1
        if taken != need:
            raise fail(REASON_SENTENCE_DROPPED_OR_ADDED, "an item spans a protected block")
    if cursor != len(items):
        raise fail(REASON_SENTENCE_DROPPED_OR_ADDED, "items beyond the section's prose")
    # byte identity of the protected blocks in the constructed body
    constructed_blocks = [lines for kind, lines in _protected_block_lines([f"{line}\n" for line in out]) if kind == "block"]
    original_blocks = [lines for kind, lines in segments if kind == "block"]
    if constructed_blocks != original_blocks:
        raise fail(REASON_PROTECTED_BLOCK_CHANGED)
    return "\n".join(out)


def construct_docstyle_repair(
    payload: AuthorRolePayload,
    diagnosis: AuthorDiagnosis,
    intervention: AuthorIntervention,
    *,
    admitted: tuple[PatchType, ...],
    matchers: DocstyleMatchers | None = None,
) -> ConstructedRepair:
    """The docstyle mechanical checks in the prompt's order, then the deterministic construction."""
    matchers = matchers or docstyle_matchers()
    context = payload.target_context
    assert context is not None and context.docstyle_object is not None
    target = context.docstyle_object
    fail = lambda reason, detail="": LinkRepairRejected(reason, detail, diagnosis=diagnosis, intervention=intervention)  # noqa: E731
    if diagnosis.target_object_id != context.object_id or intervention.target_object_id != context.object_id:
        raise fail(REASON_TARGET_MISMATCH, "diagnosis, intervention and the prepared object differ")
    if diagnosis.outcome is DiagnosisOutcome.UNSUPPORTED_OR_UNREPAIRABLE:
        if intervention.action is not InterventionAction.NONE:
            raise fail(REASON_ACTION_INCOMPATIBLE, "an unrepairable diagnosis carries no action")
        raise LinkRepairRefused(REASON_AUTHOR_REFUSED, diagnosis.description, diagnosis=diagnosis,
                                intervention=intervention)
    diagnostic_ids = {item.evidence_id for item in payload.diagnostic_evidence or []}
    product_ids = {item.evidence_id for item in payload.product_evidence or []}
    editorial_ids = {item.evidence_id for item in payload.editorial_policy or []}
    known = diagnostic_ids | product_ids | editorial_ids
    for name, ids in (("diagnostic_evidence_ids", diagnosis.diagnostic_evidence_ids),
                      ("content_evidence_ids", diagnosis.content_evidence_ids)):
        unknown = sorted(set(ids) - known)
        if unknown:
            raise fail(REASON_EVIDENCE_ID_UNKNOWN, f"{name}: {', '.join(unknown)}")
    if set(diagnosis.content_evidence_ids) & editorial_ids:
        raise fail(REASON_EDITORIAL_AS_CONTENT_EVIDENCE)
    content = [item for item in payload.product_evidence or []
               if item.evidence_id in diagnosis.content_evidence_ids and isinstance(item, ContentExcerptEvidence)]
    expected_action = DOCSTYLE_RULE_ACTIONS.get(target.rule_id)
    if intervention.action is InterventionAction.SPECIFY_UNIT_V1 and not content:
        raise fail(REASON_CONTENT_EVIDENCE_REQUIRED)
    if intervention.action not in ACTIONS_BY_DEFICIENCY[diagnosis.deficiency_type]:
        raise fail(REASON_ACTION_INCOMPATIBLE, f"{intervention.action.value} for {diagnosis.deficiency_type.value}")
    if intervention.action is not expected_action:
        raise fail(REASON_ACTION_INCOMPATIBLE, f"{intervention.action.value} for {target.rule_id}")
    patch_type = PATCH_TYPE_BY_ACTION[intervention.action]
    if patch_type not in admitted:
        raise fail(REASON_ACTION_NOT_ADMITTED, patch_type.value)
    source_lines = payload.source_context.splitlines(keepends=True)
    written = "\n".join(line.rstrip("\r\n") for line in source_lines[target.line_start - 1:target.line_end])
    if target.line_end > len(source_lines) or written != target.original_text:
        raise fail(REASON_TARGET_STALE, f"lines {target.line_start}-{target.line_end}")
    finding_ids = tuple(sorted(item for item in diagnostic_ids if item.startswith("finding:")))
    try:
        if intervention.action is InterventionAction.SPECIFY_UNIT_V1:
            replacement = _check_specify(payload, diagnosis, intervention, target, content, matchers=matchers, fail=fail)
            diff, edit_target = build_replace_unit_diff(
                source_context=payload.source_context, path=payload.path, line_start=target.line_start,
                line_end=target.line_end, replacement=replacement)
            return ConstructedRepair(patch_type, diff, edit_target, replacement, "",
                                     sorted(item.evidence_id for item in content))
        replacement = _check_enumerate(intervention, target, source_lines, matchers=matchers, fail=fail)
        assert target.heading_line is not None
        diff, edit_target = build_replace_section_at_line_diff(
            source_context=payload.source_context, path=payload.path, heading_line=target.heading_line,
            text=replacement, any_level=True)
        if (edit_target.replaced_line_start is None or edit_target.replaced_line_end is None
                or not (edit_target.replaced_line_start <= target.line_start
                        and target.line_end <= edit_target.replaced_line_end)):
            raise fail(REASON_TARGET_MISMATCH, "the replaced section does not contain the diagnosed body")
        # the finding record is the enumerate patch's evidence (content evidence waived for this action)
        return ConstructedRepair(patch_type, diff, edit_target, replacement, "", [], finding_ids)
    except EditTargetError as error:
        raise LinkRepairRejected(error.reason, str(error), diagnosis=diagnosis, intervention=intervention) from error


def split_sentences_written(text: str) -> list[str]:
    """Sentences of the text as written: a ``. ! ?`` run followed by whitespace or the end, outside code spans.

    A dot inside a dotted identifier or a code span is not a boundary here
    (``measure_unit``'s ``regex_v1`` count still splits there on the visible
    text, on both sides of the check alike); the items keep code spans whole.
    """
    items: list[str] = []
    start, index, in_code = 0, 0, False
    while index < len(text):
        char = text[index]
        if char == "`":
            in_code = not in_code
        elif char in ".!?" and not in_code:
            end = index
            while end < len(text) and text[end] in ".!?":
                end += 1
            if end >= len(text) or text[end].isspace():
                sentence = text[start:end].strip()
                if sentence:
                    items.append(sentence)
                start = end
                index = end
                continue
        index += 1
    tail = text[start:].strip()
    if tail:
        items.append(tail)
    return items


def enumerate_items_of(section_text: str) -> list[str]:
    """The deterministic enumeration: one item per written sentence of the section's prose, in order (the stub author)."""
    segments = _protected_block_lines([f"{line}\n" for line in section_text.splitlines()])
    items: list[str] = []
    for kind, lines in segments:
        if kind == "prose":
            items.extend(split_sentences_written(" ".join(lines)))
    return items
