"""S050: refinement pipeline v2 -- deterministic link preparation, the author's
diagnosis contract, the mechanical pre-editor checks and the v2 proposal row.

Spec: ``docs/design/E-EXP2L-refinement-pipeline-v2-spec-2026-09-18.md`` §4-§9,
prompt ``S050`` Fixed decisions. The preparer re-parses every internal link
occurrence of the selected page from the pinned source, classifies each
(``missing_reference``, ``anchor_missing``, resolved, ``site_route``,
``relative_missing``, protected, unknown), picks the primary object (the first
diagnosable occurrence by source line then occurrence index whose
``corpus_structure`` product evidence the ingestion graph and the source
support -- S050b D1: a diagnosable occurrence with no supported destination
is recorded as ``skipped_unsupported_same_page`` with its reason and the
scan moves to the next one; a page with none terminates on its first),
routes the researcher's text evidence by path class (editorial policy
never supports content) and either terminates the candidate with zero model
calls or hands the author a bounded payload. After the author answers, the
mechanical checks (identity, evidence roles, action compatibility, operand
caps, exact-target revalidation, duplication) construct the diff through the
existing constructors; nothing here writes a diff by hand.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import posixpath
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from urllib.parse import urlsplit

from pydantic import ValidationError

from docspectra_capstone.artifacts import stable_id
from docspectra_capstone.contracts import (
    ACTION_SPACES,
    AuthorRolePayload,
    EditTarget,
    EvidenceCitation,
    EvidenceRecord,
    ImprovementCandidate,
    PatchType,
    ResearchFinding,
)
from docspectra_capstone.contracts.core import EvidenceRelation, EvidenceSourceType, ResearchOutcome
from docspectra_capstone.contracts.refinement_v2 import (
    ACTIONS_BY_DEFICIENCY,
    DEFAULT_EDITORIAL_POLICY_GLOBS,
    DIAGNOSABLE_CLASSES,
    DIAGNOSIS_DESCRIPTION_MAX_CHARS,
    DISPOSITION_NOT_A_REPOSITORY_DEFECT,
    DISPOSITION_UNSUPPORTED,
    EDITORIAL_RULE_MAX,
    EDITORIAL_RULE_MAX_CHARS,
    EVIDENCE_RECORD_MAX,
    EVIDENCE_RECORD_MAX_CHARS,
    PATCH_TYPE_BY_ACTION,
    REASON_ACTION_INCOMPATIBLE,
    REASON_ACTION_NOT_ADMITTED,
    REASON_ANCHOR_AMBIGUOUS,
    REASON_ANCHOR_CONVENTION_UNSUPPORTED,
    REASON_ANCHOR_TARGET_UNSUPPORTED,
    REASON_AUTHOR_REFUSED,
    REASON_CONFLICTING_EVIDENCE,
    REASON_CONTENT_EVIDENCE_REQUIRED,
    REASON_DESCRIPTION_TOO_LONG,
    REASON_DESTINATION_AMBIGUOUS,
    REASON_DESTINATION_NOT_EVIDENCED,
    REASON_DESTINATION_UNSUPPORTED,
    REASON_EDITORIAL_AS_CONTENT_EVIDENCE,
    REASON_EVIDENCE_ID_UNKNOWN,
    REASON_FINDING_TYPE_OUT_OF_SCOPE,
    REASON_NO_DIAGNOSABLE_OCCURRENCE,
    REASON_OPERAND_FORBIDDEN,
    REASON_OPERAND_OVER_CAP,
    REASON_OUTPUT_UNPARSABLE,
    REASON_TARGET_IN_PROTECTED_SPAN,
    REASON_TARGET_MISMATCH,
    REASON_TARGET_STALE,
    REFINEMENT_POLICY_V2,
    TARGET_CONTEXT_MAX_CHARS,
    AuthorDiagnosis,
    AuthorIntervention,
    BeforeAfter,
    DeficiencyType,
    DiagnosisOutcome,
    EvidenceRole,
    InterventionAction,
    LinkOccurrenceClass,
    LinkTargetObject,
    RoutedEvidence,
    StructuralEvidence,
    TargetContext,
)
from docspectra_capstone.ingestion.link_fragments import (
    FRAGMENT_AMBIGUOUS,
    FRAGMENT_CONVENTION_UNSUPPORTED,
    FRAGMENT_MATCHED,
    FRAGMENT_MISSING,
    page_anchors,
    resolve_fragment,
)
from docspectra_capstone.ingestion.links import (
    _candidate_paths,
    _is_external,
    _normalized_path,
    route_key,
)
from docspectra_capstone.ingestion.markdown import (
    ATX_HEADING_RE,
    INLINE_LINK_RE,
    REFERENCE_DEFINITION_RE,
    REFERENCE_LINK_RE,
    SHORTCUT_REFERENCE_RE,
    _fenced_lines,
    _front_matter,
    _overlaps,
)

from .edit_constructor import (
    CODE_SPAN_RE,
    EditTargetError,
    _inside,
    build_edit_diff,
    build_replace_link_diff,
)

LINK_FINDING_TYPE = "BROKEN_LINK_CLUSTER"
TARGET_CONTEXT_RADIUS = 6
V2_SKIP_PREFIX = "Refinement v2 candidate skipped: "
V2_METADATA_KEY = "refinement_v2"
MARKDOWN_SUFFIXES = (".md", ".markdown")


class LinkRepairRejected(ValueError):
    """An author output failed a mechanical pre-editor check; ``reason`` is a fixed code."""

    def __init__(self, reason: str, detail: str = "", *, diagnosis: AuthorDiagnosis | None = None,
                 intervention: AuthorIntervention | None = None) -> None:
        self.reason = reason
        self.diagnosis = diagnosis
        self.intervention = intervention
        super().__init__(reason if not detail else f"{reason}: {detail}")


class LinkRepairRefused(LinkRepairRejected):
    """The author diagnosed the object as unsupported or unrepairable (a valid outcome)."""


# ---------------------------------------------------------------------------
# Corpus index (destination existence, titles, route keys, page text)
# ---------------------------------------------------------------------------


@dataclass
class CorpusIndex:
    """The pages the preparer may name as destinations, and how to read them."""

    pages: dict[str, str]
    titles: dict[str, str]
    read_page: Callable[[str], str | None]
    route_pages: dict[str, list[str]] = field(default_factory=dict)
    _anchors: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.route_pages:
            for path in self.pages:
                key = route_key(path)
                if key:
                    self.route_pages.setdefault(key, []).append(path)
        self._basenames: dict[str, list[str]] = {}
        for path in self.pages:
            self._basenames.setdefault(posixpath.basename(path).lower(), []).append(path)

    def has(self, path: str) -> bool:
        return path in self.pages

    def anchors(self, path: str):
        if path not in self._anchors:
            text = self.read_page(path)
            self._anchors[path] = page_anchors(text or "", path=path)
        return self._anchors[path]

    def by_basename(self, name: str) -> list[str]:
        return sorted(self._basenames.get(name.lower(), []))

    @classmethod
    def from_ingestion(cls, ingestion_dir: str | Path, read_page: Callable[[str], str | None]) -> "CorpusIndex":
        nodes_path = Path(ingestion_dir) / "doc_nodes.jsonl"
        pages: dict[str, str] = {}
        titles: dict[str, str] = {}
        for line in nodes_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("node_type") == "page":
                pages[record["path"]] = record["node_id"]
                titles[record["path"]] = record.get("title", "")
        return cls(pages=pages, titles=titles, read_page=read_page)

    @classmethod
    def from_paths(cls, paths: list[str], read_page: Callable[[str], str | None]) -> "CorpusIndex":
        pages = {path: "" for path in paths if path.lower().endswith(MARKDOWN_SUFFIXES)}
        titles: dict[str, str] = {}
        for path in pages:
            text = read_page(path) or ""
            for line in text.splitlines():
                heading = ATX_HEADING_RE.match(line)
                if heading and len(heading.group(1)) == 1:
                    titles[path] = " ".join(heading.group(2).split())
                    break
            titles.setdefault(path, PurePosixPath(path).stem)
        return cls(pages=pages, titles=titles, read_page=read_page)


# ---------------------------------------------------------------------------
# Occurrence scan and classification (spec §4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Occurrence:
    line: int
    occurrence: int
    text: str
    anchor_text: str
    raw_target: str | None
    reference_label: str | None
    protected: bool


def scan_link_occurrences(text: str, *, path: str) -> list[_Occurrence]:
    """Every link usage of the page as written, in source order, with protection flags.

    The grammar is the ingester's (inline, full-reference and defined
    shortcut usages; reference definitions are not usages). Unlike the
    ingester, fenced lines and heading lines are scanned too and flagged
    protected, and so is a usage inside an inline code span, so a broken
    link there terminates as ``target_in_protected_span`` instead of being
    invisible.
    """
    lines = text.splitlines()
    ignored, _front, _warnings = _front_matter(lines, corpus_id="corpus", path=path)
    fenced = _fenced_lines(lines, ignored)
    definitions: dict[str, str] = {}
    for number, line in enumerate(lines, start=1):
        if number in ignored or number in fenced:
            continue
        definition = REFERENCE_DEFINITION_RE.match(line)
        if definition:
            label = " ".join(definition.group(1).lower().split())
            definitions[label] = (definition.group(2) or definition.group(3)).strip()
    found: list[_Occurrence] = []
    counts: dict[tuple[int, str | None, str | None], int] = {}
    for number, line in enumerate(lines, start=1):
        if number in ignored or REFERENCE_DEFINITION_RE.match(line):
            continue
        line_protected = number in fenced or ATX_HEADING_RE.match(line) is not None
        code_spans = [m.span() for m in CODE_SPAN_RE.finditer(line)]
        occupied: list[tuple[int, int]] = []
        candidates: list[tuple[int, str, str, str | None, str | None]] = []
        for match in INLINE_LINK_RE.finditer(line):
            occupied.append(match.span())
            candidates.append((match.start(), match.group(0), match.group(1), match.group(2).strip("<>"), None))
        for match in REFERENCE_LINK_RE.finditer(line):
            occupied.append(match.span())
            label = " ".join((match.group(2) or match.group(1)).lower().split())
            candidates.append((match.start(), match.group(0), match.group(1), definitions.get(label), label))
        for match in SHORTCUT_REFERENCE_RE.finditer(line):
            if _overlaps(match.span(), occupied):
                continue
            label = " ".join(match.group(1).lower().split())
            if label not in definitions:
                continue
            candidates.append((match.start(), match.group(0), match.group(1), definitions[label], label))
        for start, markup, anchor_text, raw_target, label in sorted(candidates, key=lambda item: item[0]):
            key = (number, raw_target, label)
            counts[key] = counts.get(key, 0) + 1
            protected = line_protected or _inside(code_spans, start, start + len(markup))
            found.append(_Occurrence(number, counts[key], markup, anchor_text, raw_target, label, protected))
    return found


@dataclass
class _Classified:
    occurrence: _Occurrence
    classification: LinkOccurrenceClass
    destination: str | None = None
    fragment: str | None = None
    reason: str | None = None
    repair_fragment: str | None = None


def classify_occurrence(item: _Occurrence, *, path: str, index: CorpusIndex) -> _Classified | None:
    """Apply the spec §4 rules in order; ``None`` for an external link (not an object)."""
    if item.protected:
        return _Classified(item, LinkOccurrenceClass.PROTECTED, reason=REASON_TARGET_IN_PROTECTED_SPAN)
    if item.raw_target is None:
        return _Classified(item, LinkOccurrenceClass.MISSING_REFERENCE)
    raw = item.raw_target
    if _is_external(raw):
        return None
    parsed = urlsplit(raw)
    fragment = parsed.fragment or None
    normalized = _normalized_path(parsed.path, path)
    if normalized is None:
        return _Classified(item, LinkOccurrenceClass.UNKNOWN, fragment=fragment,
                           reason=REASON_DESTINATION_UNSUPPORTED)
    matched: str | None = None
    for candidate in _candidate_paths(normalized):
        if index.has(candidate):
            matched = candidate
            break
    if matched is None:
        routes = index.route_pages.get(route_key(normalized), [])
        if len(routes) == 1:
            matched = routes[0]
        elif len(routes) > 1:
            return _Classified(item, LinkOccurrenceClass.UNKNOWN, fragment=fragment,
                               reason=REASON_DESTINATION_AMBIGUOUS)
    if matched is None:
        if raw.startswith("/"):
            return _Classified(item, LinkOccurrenceClass.SITE_ROUTE, fragment=fragment)
        return _Classified(item, LinkOccurrenceClass.RELATIVE_MISSING, fragment=fragment)
    if not fragment:
        return _Classified(item, LinkOccurrenceClass.RESOLVED, destination=matched)
    resolution = resolve_fragment(index.anchors(matched), fragment)
    if resolution.status == FRAGMENT_MATCHED:
        return _Classified(item, LinkOccurrenceClass.RESOLVED, destination=matched, fragment=fragment)
    if resolution.status == FRAGMENT_AMBIGUOUS:
        return _Classified(item, LinkOccurrenceClass.ANCHOR_MISSING, destination=matched, fragment=fragment,
                           reason=REASON_ANCHOR_AMBIGUOUS)
    if resolution.status == FRAGMENT_CONVENTION_UNSUPPORTED:
        return _Classified(item, LinkOccurrenceClass.ANCHOR_MISSING, destination=matched, fragment=fragment,
                           reason=REASON_ANCHOR_CONVENTION_UNSUPPORTED)
    assert resolution.status == FRAGMENT_MISSING
    if resolution.repair_slug is not None:
        return _Classified(item, LinkOccurrenceClass.ANCHOR_MISSING, destination=matched, fragment=fragment,
                           repair_fragment=resolution.repair_slug)
    reason = REASON_ANCHOR_AMBIGUOUS if len(resolution.candidates) > 1 else REASON_ANCHOR_TARGET_UNSUPPORTED
    return _Classified(item, LinkOccurrenceClass.ANCHOR_MISSING, destination=matched, fragment=fragment, reason=reason)


# ---------------------------------------------------------------------------
# Product evidence (spec §5: corpus_structure)
# ---------------------------------------------------------------------------


def _root_relative(raw_path: str) -> str | None:
    value = raw_path.replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    value = posixpath.normpath(value.lstrip("/")) if value else ""
    if value in ("", ".") or value == ".." or value.startswith("../"):
        return None
    return value


def _page_links(index: CorpusIndex, page: str) -> list[tuple[str, str]]:
    """(anchor_text, destination) of every resolving inline/reference link on ``page``."""
    text = index.read_page(page) or ""
    links: list[tuple[str, str]] = []
    for item in scan_link_occurrences(text, path=page):
        if item.protected or item.raw_target is None or _is_external(item.raw_target):
            continue
        normalized = _normalized_path(urlsplit(item.raw_target).path, page)
        if normalized is None:
            continue
        for candidate in _candidate_paths(normalized):
            if index.has(candidate):
                links.append((item.anchor_text, candidate))
                break
    return links


def product_evidence_for(classified: _Classified, *, path: str, index: CorpusIndex,
                         same_page: list[_Classified]) -> tuple[list[StructuralEvidence], str | None]:
    """Derive the supported destination(s) of the primary object, or a refusal reason.

    Exact path or route match after normalization, the page's own reference
    definition, an explicit relationship (the page links the destination
    elsewhere; the destination links back with the same anchor text) or a
    unique heading slug for a fragment. A similar title, a unique fuzzy
    match or a grep hit never counts.
    """
    item = classified.occurrence
    found: dict[str, tuple[str, str, str | None]] = {}

    def add(destination: str, relationship: str, detail: str, fragment: str | None = None) -> None:
        found.setdefault(destination, (relationship, detail, fragment))

    if classified.classification is LinkOccurrenceClass.ANCHOR_MISSING:
        if classified.reason is not None:
            return [], classified.reason
        assert classified.destination is not None and classified.repair_fragment is not None
        add(classified.destination, "fragment_slug_unique",
            f"fragment #{classified.fragment} matches exactly one heading slug #{classified.repair_fragment}",
            classified.repair_fragment)
    else:
        written = item.raw_target if classified.classification is LinkOccurrenceClass.RELATIVE_MISSING else item.reference_label
        raw_path = urlsplit(written or "").path if written else ""
        root_relative = _root_relative(raw_path) if raw_path else None
        if root_relative is not None:
            for candidate in _candidate_paths(root_relative):
                if index.has(candidate) and candidate != path:
                    add(candidate, "exact_path_match", f"{written!r} names {candidate} from the corpus root")
                    break
            routes = index.route_pages.get(route_key(root_relative), [])
            if len(routes) == 1 and routes[0] != path:
                add(routes[0], "exact_route_match", f"route {route_key(root_relative)!r} names {routes[0]}")
        basename = posixpath.basename(raw_path) if raw_path else ""
        same_basename = [p for p in index.by_basename(basename) if p != path] if basename else []
        for anchor_text, destination in _page_links(index, path):
            if destination == path:
                continue
            same_text = anchor_text.casefold() == item.anchor_text.casefold()
            if destination in same_basename or (
                    classified.classification is LinkOccurrenceClass.MISSING_REFERENCE and same_text):
                add(destination, "page_links_elsewhere",
                    f"the page already links {destination} as [{anchor_text}]")
        candidates = same_basename
        if classified.classification is LinkOccurrenceClass.MISSING_REFERENCE:
            candidates = [p for p, title in index.titles.items()
                          if p != path and title.casefold() == item.anchor_text.casefold()]
        for destination in candidates:
            if any(back == path for _, back in _page_links(index, destination)) and (
                    index.titles.get(destination, "").casefold() == item.anchor_text.casefold()):
                add(destination, "destination_backlinks",
                    f"{destination} (titled {index.titles.get(destination)!r}) links back to this page")
    if not found:
        return [], REASON_DESTINATION_UNSUPPORTED
    records = [
        StructuralEvidence(
            evidence_id=stable_id("corpus_structure", {"path": path, "object": item.text, "line": item.line,
                                                       "destination": destination, "relationship": relationship}),
            destination_path=destination,
            destination_node_id=index.pages.get(destination) or None,
            destination_title=index.titles.get(destination, ""),
            destination_fragment=fragment,
            relationship=relationship,
            detail=detail,
        )
        for destination, (relationship, detail, fragment) in sorted(found.items())
    ]
    if len(records) > 1:
        return records, REASON_DESTINATION_AMBIGUOUS
    return records, None


# ---------------------------------------------------------------------------
# Evidence routing (spec §5) and target context (spec §10)
# ---------------------------------------------------------------------------


def _matches_glob(path: str, patterns: tuple[str, ...] | list[str]) -> bool:
    for pattern in patterns:
        normalized = pattern.replace("\\", "/")
        if fnmatch.fnmatchcase(path, normalized):
            return True
        if normalized.endswith("/**") and path.startswith(normalized[:-2]):
            return True
        if normalized.startswith("**/") and fnmatch.fnmatchcase(path, normalized[3:]):
            return True
    return False


def route_evidence(citations: list[EvidenceCitation], *, editorial_globs: tuple[str, ...] | list[str],
                   finding: RoutedEvidence) -> tuple[list[RoutedEvidence], list[RoutedEvidence]]:
    """Split the researcher's citations into diagnostic context and editorial policy, capped."""
    diagnostic: list[RoutedEvidence] = [finding]
    editorial: list[RoutedEvidence] = []
    for citation in citations:
        role = EvidenceRole.EDITORIAL_POLICY if _matches_glob(citation.source_path, editorial_globs) else EvidenceRole.DIAGNOSTIC
        limit = EDITORIAL_RULE_MAX_CHARS if role is EvidenceRole.EDITORIAL_POLICY else EVIDENCE_RECORD_MAX_CHARS
        record = RoutedEvidence(
            evidence_id=citation.evidence_id, role=role, source_path=citation.source_path,
            start_line=citation.start_line, end_line=citation.end_line,
            excerpt=citation.excerpt[:limit], claim=citation.claim_supported[:limit],
        )
        (editorial if role is EvidenceRole.EDITORIAL_POLICY else diagnostic).append(record)
    return diagnostic[:EVIDENCE_RECORD_MAX], editorial[:EDITORIAL_RULE_MAX]


def target_context_for(source_context: str, target: LinkTargetObject) -> TargetContext:
    lines = source_context.splitlines()
    start = max(1, target.source_line - TARGET_CONTEXT_RADIUS)
    end = min(len(lines), target.source_line + TARGET_CONTEXT_RADIUS)
    text = "\n".join(lines[start - 1:end])
    while len(text) > TARGET_CONTEXT_MAX_CHARS and (end - start) > 0:
        if end - target.source_line >= target.source_line - start:
            end -= 1
        else:
            start += 1
        text = "\n".join(lines[start - 1:end])
    if len(text) > TARGET_CONTEXT_MAX_CHARS:
        text = text[:TARGET_CONTEXT_MAX_CHARS]
    return TargetContext(object_id=target.object_id, path=target.path, source_line=target.source_line,
                         original_text=target.original_text, context_start_line=start, context_end_line=end,
                         context_text=text)


# ---------------------------------------------------------------------------
# Preparation result
# ---------------------------------------------------------------------------


@dataclass
class Preparation:
    objects: list[LinkTargetObject]
    occurrence_classes: dict[str, int]
    skipped_site_routes: int
    primary: LinkTargetObject | None = None
    deferred: list[str] = field(default_factory=list)
    # S050b D1: diagnosable occurrences scanned before the primary whose
    # destination the corpus does not support (object id -> refusal reason).
    skipped_unsupported: dict[str, str] = field(default_factory=dict)
    product_evidence: list[StructuralEvidence] = field(default_factory=list)
    diagnostic_evidence: list[RoutedEvidence] = field(default_factory=list)
    editorial_policy: list[RoutedEvidence] = field(default_factory=list)
    target_context: TargetContext | None = None
    disposition: str | None = None
    reason: str | None = None
    # The corpus-structure records as lane evidence (``evidence_index.jsonl``):
    # a v2 patch cites its content evidence by these ids.
    evidence_records: list[EvidenceRecord] = field(default_factory=list)

    @property
    def terminal(self) -> bool:
        return self.disposition is not None

    def payload_fields(self) -> dict[str, Any]:
        assert self.target_context is not None
        return {
            "refinement_policy": REFINEMENT_POLICY_V2,
            "target_context": self.target_context,
            "diagnostic_evidence": self.diagnostic_evidence,
            "product_evidence": self.product_evidence,
            "editorial_policy": self.editorial_policy,
        }


def _finding_types(candidate: ImprovementCandidate) -> set[str]:
    return {item.finding_type for item in candidate.finding_provenance}


def prepare_link_candidate(
    candidate: ImprovementCandidate,
    research: ResearchFinding,
    *,
    source_context: str,
    citations: list[EvidenceCitation],
    index: CorpusIndex,
    editorial_globs: tuple[str, ...] | list[str] | None,
    source_identity: str,
) -> Preparation:
    """Spec §4-§5 for one selected candidate; zero model calls."""
    globs = tuple(editorial_globs) if editorial_globs else DEFAULT_EDITORIAL_POLICY_GLOBS
    path = candidate.path
    if LINK_FINDING_TYPE not in _finding_types(candidate):
        return Preparation([], {}, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_FINDING_TYPE_OUT_OF_SCOPE)
    if research.outcome is ResearchOutcome.CONFLICTING_EVIDENCE:
        return Preparation([], {}, 0, disposition=DISPOSITION_UNSUPPORTED, reason=REASON_CONFLICTING_EVIDENCE)
    classified: list[_Classified] = []
    for item in scan_link_occurrences(source_context, path=path):
        result = classify_occurrence(item, path=path, index=index)
        if result is not None:
            classified.append(result)
    objects: list[LinkTargetObject] = []
    by_object: dict[str, _Classified] = {}
    for entry in classified:
        item = entry.occurrence
        object_id = stable_id("link_occurrence", {"path": path, "line": item.line, "text": item.text,
                                                  "occurrence": item.occurrence})
        objects.append(LinkTargetObject(
            object_id=object_id, path=path, source_line=item.line, occurrence=item.occurrence,
            original_text=item.text, href=item.raw_target, reference_label=item.reference_label,
            fragment=entry.fragment, classification=entry.classification, resolved_destination=entry.destination,
            source_identity=source_identity, reason=entry.reason,
        ))
        by_object[object_id] = entry
    counts: dict[str, int] = {}
    for entry in classified:
        counts[entry.classification.value] = counts.get(entry.classification.value, 0) + 1
    site_routes = counts.get(LinkOccurrenceClass.SITE_ROUTE.value, 0)
    diagnosable = [obj for obj in objects if obj.classification in DIAGNOSABLE_CLASSES]
    preparation = Preparation(objects, counts, site_routes)
    if not diagnosable:
        unresolved = [obj for obj in objects if obj.classification is not LinkOccurrenceClass.RESOLVED]
        if unresolved and all(obj.classification is LinkOccurrenceClass.SITE_ROUTE for obj in unresolved):
            preparation.disposition, preparation.reason = DISPOSITION_NOT_A_REPOSITORY_DEFECT, None
            return preparation
        protected = [obj for obj in objects if obj.classification is LinkOccurrenceClass.PROTECTED]
        preparation.disposition = DISPOSITION_UNSUPPORTED
        preparation.reason = (REASON_TARGET_IN_PROTECTED_SPAN if protected and len(protected) == len(
            [o for o in unresolved if o.classification is not LinkOccurrenceClass.SITE_ROUTE])
            else REASON_NO_DIAGNOSABLE_OCCURRENCE)
        return preparation
    # S050b D1: the primary is the first diagnosable occurrence (source line,
    # then occurrence index) with supported product evidence; the diagnosable
    # occurrences scanned before it are recorded with their refusal reason. A
    # page with no supported occurrence terminates on its first diagnosable
    # occurrence's reason, every one of them recorded as skipped, none deferred.
    evidence_by_object: dict[str, tuple[list[StructuralEvidence], str | None]] = {}
    primary: LinkTargetObject | None = None
    for obj in diagnosable:
        evidence_by_object[obj.object_id] = product_evidence_for(by_object[obj.object_id], path=path, index=index,
                                                                 same_page=classified)
        if evidence_by_object[obj.object_id][1] is None:
            primary = obj
            break
        preparation.skipped_unsupported[obj.object_id] = str(evidence_by_object[obj.object_id][1])
    if primary is None:
        first = diagnosable[0]
        preparation.primary = first
        preparation.product_evidence, preparation.reason = evidence_by_object[first.object_id]
        preparation.disposition = DISPOSITION_UNSUPPORTED
        return preparation
    preparation.primary = primary
    preparation.deferred = [obj.object_id for obj in diagnosable[diagnosable.index(primary) + 1:]]
    preparation.product_evidence = evidence_by_object[primary.object_id][0]
    finding_record = RoutedEvidence(
        evidence_id="finding:" + ":".join(candidate.finding_ids), role=EvidenceRole.DIAGNOSTIC,
        source_path=path, start_line=primary.source_line, end_line=primary.source_line,
        excerpt=primary.original_text[:EVIDENCE_RECORD_MAX_CHARS],
        claim=(f"{LINK_FINDING_TYPE}: the page carries unresolved internal links; the inspected object on line "
               f"{primary.source_line} is classified {primary.classification.value}"
               + (f" (written destination {primary.href!r})" if primary.href else
                  f" (reference label {primary.reference_label!r} has no definition)")),
    )
    preparation.diagnostic_evidence, preparation.editorial_policy = route_evidence(
        citations, editorial_globs=globs, finding=finding_record)
    preparation.target_context = target_context_for(source_context, primary)
    preparation.evidence_records = [
        _structural_evidence_record(record, index=index, research_id=research.research_id,
                                    candidate_id=candidate.candidate_id, source_identity=source_identity)
        for record in preparation.product_evidence
    ]
    return preparation


def _structural_evidence_record(record: StructuralEvidence, *, index: CorpusIndex, research_id: str,
                                candidate_id: str, source_identity: str) -> EvidenceRecord:
    """The corpus-structure record as lane evidence: located on the destination's title line.

    The excerpt is the destination page's first heading line as written (or
    its first line), never an invented line; the relationship and its detail
    are the claim.
    """
    text = index.read_page(record.destination_path) or ""
    lines = text.splitlines() or [""]
    line_number, excerpt = 1, lines[0]
    for number, line in enumerate(lines, start=1):
        if ATX_HEADING_RE.match(line):
            line_number, excerpt = number, line
            break
    excerpt = excerpt[:EVIDENCE_RECORD_MAX_CHARS]
    return EvidenceRecord(
        evidence_id=record.evidence_id,
        source_type=EvidenceSourceType.DOC,
        source_path=record.destination_path,
        repository_commit=source_identity or None,
        start_line=line_number,
        end_line=line_number,
        excerpt=excerpt,
        excerpt_hash=hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
        claim_supported=f"corpus_structure/{record.relationship}: {record.detail}",
        relation=EvidenceRelation.SUPPORTS,
        confidence=1.0,
        research_id=research_id,
        candidate_id=candidate_id,
        metadata={"subtype": record.subtype, "destination_node_id": record.destination_node_id,
                  "destination_fragment": record.destination_fragment},
    )


# ---------------------------------------------------------------------------
# Mechanical pre-editor checks and construction (spec §8)
# ---------------------------------------------------------------------------


def parse_link_repair_output(payload: dict[str, Any]) -> tuple[AuthorDiagnosis, AuthorIntervention]:
    """Type the model's ``diagnosis``/``intervention`` objects; a shape error is a fixed reason."""
    try:
        diagnosis = AuthorDiagnosis.model_validate_json(json.dumps(_canonical_ids(payload.get("diagnosis"))))
    except (ValidationError, AttributeError, TypeError) as error:
        description = (payload.get("diagnosis") or {}).get("description", "") if isinstance(payload.get("diagnosis"), dict) else ""
        if isinstance(description, str) and len(description) > DIAGNOSIS_DESCRIPTION_MAX_CHARS:
            raise LinkRepairRejected(REASON_DESCRIPTION_TOO_LONG, str(len(description))) from error
        raise LinkRepairRejected(REASON_OUTPUT_UNPARSABLE, "diagnosis") from error
    try:
        intervention = AuthorIntervention.model_validate_json(json.dumps(payload.get("intervention")))
    except (ValidationError, AttributeError, TypeError) as error:
        operands = payload.get("intervention", {}).get("operands") if isinstance(payload.get("intervention"), dict) else None
        if isinstance(operands, dict) and any(isinstance(v, str) and len(v) > 512 for v in operands.values()):
            raise LinkRepairRejected(REASON_OPERAND_OVER_CAP, diagnosis=diagnosis) from error
        raise LinkRepairRejected(REASON_OUTPUT_UNPARSABLE, "intervention", diagnosis=diagnosis) from error
    return diagnosis, intervention


def _canonical_ids(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    result = dict(value)
    for name in ("diagnostic_evidence_ids", "content_evidence_ids"):
        ids = result.get(name)
        if isinstance(ids, list) and all(isinstance(item, str) for item in ids):
            result[name] = sorted(set(ids))
    return result


def _relative_href(path: str, destination: str) -> str:
    source_dir = posixpath.dirname(path.replace("\\", "/"))
    return posixpath.relpath(destination, source_dir) if source_dir else destination


@dataclass(frozen=True)
class ConstructedRepair:
    patch_type: PatchType
    unified_diff: str
    edit_target: EditTarget | None
    addition: str
    destination: str
    content_evidence_ids: list[str]
    # S051a: the diagnostic record(s) the patch cites beside its content
    # evidence (``enumerate_procedure_v1`` cites the finding record alone).
    diagnostic_evidence_ids: tuple[str, ...] = ()


def construct_link_repair(
    payload: AuthorRolePayload,
    diagnosis: AuthorDiagnosis,
    intervention: AuthorIntervention,
    *,
    admitted: tuple[PatchType, ...],
    corpus_has: Callable[[str], bool] | None = None,
    anchors_of: Callable[[str], Any] | None = None,
) -> ConstructedRepair:
    """The mechanical checks in the prompt's order, then the deterministic construction.

    ``anchors_of`` (S050b D3, review finding 5) returns the destination page's
    anchors (``CorpusIndex.anchors``); a fragment the author supplies on a
    destination whose evidence carries none must resolve ``matched`` against
    them, or the output is ``destination_not_evidenced`` before the editor.
    """
    context = payload.target_context
    assert context is not None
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
    content = [item for item in payload.product_evidence or [] if item.evidence_id in diagnosis.content_evidence_ids]
    if not content:
        raise fail(REASON_CONTENT_EVIDENCE_REQUIRED)
    if intervention.action not in ACTIONS_BY_DEFICIENCY[diagnosis.deficiency_type]:
        raise fail(REASON_ACTION_INCOMPATIBLE, f"{intervention.action.value} for {diagnosis.deficiency_type.value}")
    patch_type = PATCH_TYPE_BY_ACTION[intervention.action]
    if patch_type not in admitted:
        raise fail(REASON_ACTION_NOT_ADMITTED, patch_type.value)
    operands = intervention.operands
    destination = operands.link_target.strip().replace("\\", "/")
    evidenced = {item.destination_path: item for item in content}
    if intervention.action is not InterventionAction.REPLACE_SECTION_V1:
        if not destination:
            raise fail(REASON_DESTINATION_NOT_EVIDENCED, "link_target required")
        if destination not in evidenced:
            raise fail(REASON_DESTINATION_NOT_EVIDENCED, destination)
        if operands.text.strip():
            raise fail(REASON_OPERAND_FORBIDDEN, "text on a link action")
    else:
        if not operands.text.strip():
            raise fail(REASON_OPERAND_FORBIDDEN, "replace_section_v1 requires text")
        destination = next(iter(evidenced))
        if not any(posixpath.basename(item) in operands.text or item in operands.text for item in evidenced):
            raise fail(REASON_DESTINATION_NOT_EVIDENCED, "the replacement does not name the evidenced destination")
    lines = payload.source_context.splitlines()
    if context.source_line > len(lines) or context.original_text not in lines[context.source_line - 1]:
        raise fail(REASON_TARGET_STALE, f"line {context.source_line}")
    href = _relative_href(payload.path, destination)
    fragment_operand = operands.fragment.strip().lstrip("#") or None
    evidence_fragment = evidenced[destination].destination_fragment if destination in evidenced else None
    if fragment_operand is not None and evidence_fragment is not None and fragment_operand != evidence_fragment:
        raise fail(REASON_DESTINATION_NOT_EVIDENCED, f"fragment #{fragment_operand}")
    if fragment_operand is not None and evidence_fragment is None:
        anchors = anchors_of(destination) if anchors_of is not None else None
        if anchors is None or resolve_fragment(anchors, fragment_operand).status != FRAGMENT_MATCHED:
            raise fail(REASON_DESTINATION_NOT_EVIDENCED, f"fragment #{fragment_operand} is not a heading of {destination}")
    fragment = fragment_operand if fragment_operand is not None else evidence_fragment
    try:
        if intervention.action is InterventionAction.REPLACE_LINK_V1:
            diff, target = build_replace_link_diff(
                source_context=payload.source_context, path=payload.path, anchor_line=context.source_line,
                occurrence_text=context.original_text, link_target=href, fragment=fragment, corpus_has=corpus_has)
            return ConstructedRepair(patch_type, diff, target, "", destination, [evidenced[destination].evidence_id])
        if intervention.action is InterventionAction.LINK_MENTION_V1:
            try:
                anchor_line = int(operands.anchor_line)
            except ValueError as error:
                raise fail(REASON_OPERAND_FORBIDDEN, "anchor_line must be an integer") from error
            diff, target = build_edit_diff(
                source_context=payload.source_context, patch_type=PatchType.LINK_MENTION_V1, target_heading=None,
                text="", path=payload.path, link_target=href, admitted=admitted, corpus_has=corpus_has,
                anchor_line=anchor_line, anchor_text=operands.anchor_text)
            return ConstructedRepair(patch_type, diff, target, "", destination, [evidenced[destination].evidence_id])
        if intervention.action is InterventionAction.ADD_LINK_V1:
            diff, target = build_edit_diff(
                source_context=payload.source_context, patch_type=PatchType.ADD_LINK_V1,
                target_heading=operands.target_heading, text="", path=payload.path, link_target=href,
                admitted=admitted, corpus_has=corpus_has)
            return ConstructedRepair(patch_type, diff, target, "", destination, [evidenced[destination].evidence_id])
        diff, target = build_edit_diff(
            source_context=payload.source_context, patch_type=PatchType.REPLACE_SECTION_V1,
            target_heading=operands.target_heading, text=operands.text, path=payload.path, admitted=admitted)
        assert target is not None and target.replaced_line_start is not None and target.replaced_line_end is not None
        if not (target.replaced_line_start <= context.source_line <= target.replaced_line_end):
            raise fail(REASON_TARGET_MISMATCH, "the replaced section does not contain the diagnosed object")
        return ConstructedRepair(patch_type, diff, target, operands.text, destination,
                                 sorted(item.evidence_id for item in content))
    except EditTargetError as error:
        raise LinkRepairRejected(error.reason, str(error), diagnosis=diagnosis, intervention=intervention) from error


def before_after_of(unified_diff: str, *, path: str, line: int) -> BeforeAfter:
    """The exact local change: the removed and added lines of the one hunk."""
    removed = [item[1:] for item in unified_diff.splitlines() if item.startswith("-") and not item.startswith("---")]
    added = [item[1:] for item in unified_diff.splitlines() if item.startswith("+") and not item.startswith("+++")]
    return BeforeAfter(path=path, line=line, before="\n".join(removed), after="\n".join(added))


def v2_metadata(diagnosis: AuthorDiagnosis, intervention: AuthorIntervention, repair: ConstructedRepair,
                target_object_id: str) -> dict[str, Any]:
    return {
        V2_METADATA_KEY: {
            "diagnosis": diagnosis.model_dump(mode="json", exclude={"metadata"}),
            "intervention": intervention.model_dump(mode="json", exclude={"metadata"}),
            "content_evidence_ids": list(repair.content_evidence_ids),
            "target_object_id": target_object_id,
            "destination": repair.destination,
        }
    }


def v2_metadata_of(patch: Any) -> dict[str, Any] | None:
    value = patch.metadata.get(V2_METADATA_KEY) if hasattr(patch, "metadata") else None
    return dict(value) if isinstance(value, dict) else None
