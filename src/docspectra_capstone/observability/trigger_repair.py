"""S050: the ``trigger_repair`` stage -- did the applied v2 patch repair its object?

Runs after governance materialized the candidate worktree and before the
condition's observability is finalized (spec §9). For every applied v2
patch it reads the baseline and the final worktree, locates the edited
occurrence by its original position plus the applied-edit information
(the line the diff added; lines and edge ids may have moved), re-parses
that occurrence with the same scanner and classifier the preparer used and
resolves it against the page inventory with changed destinations read from
the final worktree. ``link_resolution_v2``: ``repaired`` when the
occurrence now reaches the evidenced destination (and its fragment, when
one was diagnosed); ``not_repaired`` when it reaches nothing or another
page; ``not_measurable`` when the occurrence cannot be located (for
example a later ``replace_section_v1`` removed it). Deleting the occurrence
or lowering a page count is never a repair; site routes are never applied
and so never enter the denominator. No re-ingest, no model call; the rows
never feed selection, revision or application of the same run.

S051a (the docstyle branch): a row whose primary object is a docstyle object
is located by the patch's line range plus the applied diff's offset in the
final page text (no re-ingestion). ``vagueness_count_v1`` (specify): the
catalog count over the unit's lines before and after, ``repaired`` iff
strictly lower. ``list_item_count_v1`` (enumerate): n = the ``1.`` item
lines inside the located range of the final page, ``repaired`` iff n >= 2
(``measure_unit`` cannot count list items on raw page text: it sets the
count from the unit type); ``imperative_ratio_lexical`` over each item's
text with the marker stripped is reported beside it, never judged.
"""

from __future__ import annotations

import json
import time
from typing import Any
from pathlib import Path

from docspectra_capstone.artifacts import read_jsonl, write_jsonl
from docspectra_capstone.authoring.refinement_v2 import (
    CorpusIndex,
    classify_occurrence,
    scan_link_occurrences,
    v2_metadata_of,
)
from docspectra_capstone.contracts import PatchProposal
from docspectra_capstone.contracts.core import TextUnitType
from docspectra_capstone.contracts.refinement_v2 import (
    TRIGGER_MEASURE_LIST_ITEMS,
    TRIGGER_MEASURE_VAGUENESS,
    TRIGGER_OUTCOME_NOT_MEASURABLE,
    TRIGGER_OUTCOME_NOT_REPAIRED,
    TRIGGER_OUTCOME_REPAIRED,
    DocstyleTargetObject,
    LinkOccurrenceClass,
    RefinementProposalV2,
    TriggerRepairObservation,
)
from docspectra_capstone.ingestion.link_fragments import FRAGMENT_MATCHED, resolve_fragment

REFINEMENT_PROPOSALS_V2_FILE = "refinement_proposals.v2.jsonl"
TRIGGER_REPAIR_FILE = "trigger_repair_observations.jsonl"
LOCATE_WINDOW = 12


class TriggerRepairError(ValueError):
    """The stage's inputs are missing or inconsistent."""


def _read_text(root: Path, path: str) -> str | None:
    target = root / path
    try:
        return target.read_text(encoding="utf-8") if target.is_file() else None
    except (OSError, UnicodeDecodeError):
        return None


def _added_lines(unified_diff: str) -> list[str]:
    return [line[1:].rstrip("\r") for line in unified_diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")]


def _locate(final_lines: list[str], *, original_line: int, added: list[str], anchor_text: str | None
            ) -> tuple[int | None, str]:
    """The 1-based line of the edited occurrence in the final text, and how it was found."""
    if 1 <= original_line <= len(final_lines) and any(final_lines[original_line - 1].rstrip("\r") == line for line in added):
        return original_line, "original_position"
    for offset in range(1, LOCATE_WINDOW + 1):
        for candidate in (original_line - offset, original_line + offset):
            if 1 <= candidate <= len(final_lines) and any(final_lines[candidate - 1].rstrip("\r") == line for line in added):
                return candidate, f"applied_edit_shifted_{offset}"
    if anchor_text:
        marker = f"[{anchor_text}]"
        for offset in range(0, LOCATE_WINDOW + 1):
            for candidate in ((original_line - offset, original_line + offset) if offset else (original_line,)):
                if 1 <= candidate <= len(final_lines) and marker in final_lines[candidate - 1]:
                    return candidate, "anchor_text_window"
    return None, "occurrence_not_located"


def _choose_occurrence(occurrences: list, *, anchor_text: str | None, expected_destination: str,
                       path: str, index: CorpusIndex) -> tuple[Any, str | None]:
    """S050b D3 (review finding 4): the selected occurrence on the located line.

    Narrow by the patch's anchor text, then by the constructed destination;
    one survivor is the object. Several survivors are ``occurrence_ambiguous``
    (``not_measurable``), never "the first link on the line"; none is
    ``occurrence_removed``.
    """
    pool = list(occurrences)
    if anchor_text:
        same = [item for item in pool if item.anchor_text == anchor_text]
        if same:
            pool = same
    if len(pool) == 1:
        return pool[0], None
    if not pool:
        return None, "occurrence_removed"
    if expected_destination:
        matching = []
        for item in pool:
            classified = classify_occurrence(item, path=path, index=index)
            if classified is not None and classified.destination == expected_destination:
                matching.append(item)
        if len(matching) == 1:
            return matching[0], None
    return None, "occurrence_ambiguous"


def _diff_offset(unified_diff: str) -> int:
    """Lines the applied diff added minus the lines it removed (the shift of every later line)."""
    added = sum(1 for line in unified_diff.splitlines() if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in unified_diff.splitlines() if line.startswith("-") and not line.startswith("---"))
    return added - removed


def _locate_range(final_lines: list[str], *, line_start: int, line_end: int, added: list[str], offset: int,
                  preceding_offset: int = 0) -> tuple[tuple[int, int] | None, str]:
    """S051a: the replaced range in the final text -- the patch's range shifted by the offsets of the applied
    patches before it on the page and widened by its own diff's offset."""
    start = line_start + preceding_offset
    end = line_end + preceding_offset + offset
    if start < 1 or end < start or end > len(final_lines):
        return None, "range_outside_page"
    window = [line.rstrip("\r") for line in final_lines[start - 1:end]]
    if added and not any(line == candidate or (line.strip() and line in candidate) for line in added for candidate in window):
        return None, "applied_lines_not_located"
    return (start, end), "patch_range_plus_offset" if not preceding_offset else "patch_range_plus_offsets"


def _observe_docstyle(row: RefinementProposalV2, target: DocstyleTargetObject, patch: PatchProposal | None,
                      final_text: str | None, *, matchers, preceding_offset: int = 0
                      ) -> tuple[str, str, str | None, dict[str, Any], str]:
    """The docstyle measures; returns (measure, outcome, after, locator, reason)."""
    from docspectra_capstone.metrics.docstyle import measure_unit
    from docspectra_capstone.authoring.refinement_docstyle import ITEM_MARKER, _strip_item_marker

    specify = target.rule_id == "DOCSTYLE_VAGUE_UNIT"
    measure = TRIGGER_MEASURE_VAGUENESS if specify else TRIGGER_MEASURE_LIST_ITEMS
    before = measure_unit(target.original_text, TextUnitType.PARAGRAPH, matchers)
    locator: dict[str, Any] = {"original_line": target.line_start, "original_line_end": target.line_end,
                               "located_line": None, "located_line_end": None, "method": "none"}
    if final_text is None:
        return measure, TRIGGER_OUTCOME_NOT_MEASURABLE, None, locator, "page_missing_in_candidate"
    if patch is None or patch.edit_target is None or patch.edit_target.replaced_line_start is None:
        return measure, TRIGGER_OUTCOME_NOT_MEASURABLE, None, locator, "patch_record_missing"
    final_lines = final_text.splitlines()
    located, method = _locate_range(final_lines, line_start=patch.edit_target.replaced_line_start,
                                    line_end=patch.edit_target.replaced_line_end or patch.edit_target.replaced_line_start,
                                    added=_added_lines(patch.unified_diff), offset=_diff_offset(patch.unified_diff),
                                    preceding_offset=preceding_offset)
    locator["method"] = method
    if located is None:
        return measure, TRIGGER_OUTCOME_NOT_MEASURABLE, None, locator, method
    locator["located_line"], locator["located_line_end"] = located
    after_lines = [line.rstrip("\r") for line in final_lines[located[0] - 1:located[1]]]
    after_text = "\n".join(after_lines)
    if specify:
        after = measure_unit(after_text, TextUnitType.PARAGRAPH, matchers)
        locator.update({"vagueness_before": before.vagueness_count, "vagueness_after": after.vagueness_count})
        if after.vagueness_count < before.vagueness_count:
            return measure, TRIGGER_OUTCOME_REPAIRED, after_text, locator, "vagueness_count_lower"
        return measure, TRIGGER_OUTCOME_NOT_REPAIRED, after_text, locator, "vagueness_count_not_lower"
    items = [line for line in after_lines if line.lstrip().startswith(ITEM_MARKER)]
    texts = [_strip_item_marker(line) for line in items]
    measured = [measure_unit(text, TextUnitType.PARAGRAPH, matchers) for text in texts]
    sentences = sum(item.sentence_count for item in measured)
    imperative = sum(item.imperative_sentence_count for item in measured)
    locator.update({"list_items_before": 0, "list_items_after": len(items),
                    "imperative_ratio_before": (round(before.imperative_sentence_count / before.sentence_count, 4)
                                                if before.sentence_count else None),
                    "imperative_ratio_after": round(imperative / sentences, 4) if sentences else None})
    if len(items) >= 2:
        return measure, TRIGGER_OUTCOME_REPAIRED, after_text, locator, "list_items_at_least_two"
    return measure, TRIGGER_OUTCOME_NOT_REPAIRED, after_text, locator, "list_items_under_two"


def observe_trigger_repair(
    *,
    lane_dir: str | Path,
    governance_dir: str | Path,
    baseline_root: str | Path,
    candidate_worktree: str | Path,
    output_dir: str | Path,
    baseline_pages: list[str] | None = None,
) -> list[TriggerRepairObservation]:
    """Write ``trigger_repair_observations.jsonl`` for the applied v2 patches of one condition."""
    lane = Path(lane_dir)
    governance = Path(governance_dir)
    baseline = Path(baseline_root)
    final = Path(candidate_worktree)
    output = Path(output_dir)
    rows_path = lane / REFINEMENT_PROPOSALS_V2_FILE
    if not rows_path.is_file():
        raise TriggerRepairError(f"lane has no v2 proposal rows: {rows_path}")
    rows = read_jsonl(rows_path, RefinementProposalV2)
    patches = {item.patch_id: item for item in read_jsonl(lane / "patch_proposals.jsonl", PatchProposal)}
    manifest = json.loads((governance / "candidate_branch_manifest.json").read_text(encoding="utf-8"))
    applied = list(manifest.get("applied_patch_ids", []))
    pages = baseline_pages
    if pages is None:
        pages = sorted(str(path.relative_to(baseline)).replace("\\", "/") for path in baseline.rglob("*.md")
                       if ".git" not in path.parts)
    # Destinations are read from the final worktree (a changed destination is
    # refreshed locally); a page absent there falls back to the baseline.
    index = CorpusIndex.from_paths(pages, lambda path: _read_text(final, path) or _read_text(baseline, path))
    observations: list[TriggerRepairObservation] = []
    matchers = None
    for row in sorted(rows, key=lambda item: item.candidate_id):
        if row.patch_id is None or row.patch_id not in applied or row.primary_object is None:
            continue
        started = time.perf_counter()
        patch = patches.get(row.patch_id)
        meta = v2_metadata_of(patch) if patch is not None else None
        target = row.primary_object
        if isinstance(target, DocstyleTargetObject):
            # S051a: the docstyle branch (no occurrence scan, no corpus index).
            if matchers is None:
                from docspectra_capstone.authoring.refinement_docstyle import docstyle_matchers

                matchers = docstyle_matchers()
            # the applied patches before this one on the same page shift its lines
            preceding = 0
            if patch is not None and patch.edit_target is not None and patch.edit_target.replaced_line_start is not None:
                for other_id in applied:
                    other = patches.get(other_id)
                    if (other is None or other.patch_id == patch.patch_id or other.path != row.path
                            or other.edit_target is None or other.edit_target.replaced_line_end is None):
                        continue
                    if other.edit_target.replaced_line_end < patch.edit_target.replaced_line_start:
                        preceding += _diff_offset(other.unified_diff)
            measure, outcome, after, locator, reason = _observe_docstyle(
                row, target, patch, _read_text(final, row.path), matchers=matchers, preceding_offset=preceding)
            observations.append(TriggerRepairObservation(
                candidate_id=row.candidate_id, finding_ids=list(row.finding_ids), patch_id=row.patch_id,
                path=row.path, object_id=target.object_id, measure=measure, locator=locator,
                before=target.original_text, after=after, outcome=outcome, reason=reason,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
            ))
            continue
        expected_destination = str((meta or {}).get("destination") or "")
        expected_fragment = None
        if row.intervention is not None:
            expected_fragment = row.intervention.operands.fragment.strip().lstrip("#") or None
        if expected_fragment is None:
            for record in row.product_evidence:
                if record.destination_path == expected_destination and record.destination_fragment:
                    expected_fragment = record.destination_fragment
        final_text = _read_text(final, row.path)
        outcome, reason, after, located = TRIGGER_OUTCOME_NOT_MEASURABLE, "page_missing_in_candidate", None, None
        method = "none"
        if final_text is not None and patch is not None:
            final_lines = final_text.splitlines()
            anchor_text = patch.edit_target.anchor_text if patch.edit_target is not None else None
            located, method = _locate(final_lines, original_line=target.source_line,
                                      added=_added_lines(patch.unified_diff), anchor_text=anchor_text)
            if located is None:
                reason = method
            else:
                occurrences = [item for item in scan_link_occurrences(final_text, path=row.path) if item.line == located]
                chosen, ambiguity = _choose_occurrence(occurrences, anchor_text=anchor_text,
                                                       expected_destination=expected_destination,
                                                       path=row.path, index=index)
                if chosen is None:
                    outcome, reason = TRIGGER_OUTCOME_NOT_MEASURABLE, ambiguity or "occurrence_removed"
                else:
                    after = chosen.text
                    classified = classify_occurrence(chosen, path=row.path, index=index)
                    if classified is None:
                        outcome, reason = TRIGGER_OUTCOME_NOT_REPAIRED, "occurrence_now_external"
                    elif classified.classification is not LinkOccurrenceClass.RESOLVED:
                        outcome, reason = TRIGGER_OUTCOME_NOT_REPAIRED, f"occurrence_{classified.classification.value}"
                    elif expected_destination and classified.destination != expected_destination:
                        outcome, reason = TRIGGER_OUTCOME_NOT_REPAIRED, "resolves_to_another_page"
                    elif expected_fragment and (classified.fragment or "").lower() != expected_fragment.lower():
                        outcome, reason = TRIGGER_OUTCOME_NOT_REPAIRED, "fragment_differs"
                    elif classified.fragment and resolve_fragment(index.anchors(classified.destination),
                                                                  classified.fragment).status != FRAGMENT_MATCHED:
                        outcome, reason = TRIGGER_OUTCOME_NOT_REPAIRED, "fragment_unresolved"
                    else:
                        outcome, reason = TRIGGER_OUTCOME_REPAIRED, "resolves_to_evidenced_destination"
        elif final_text is not None:
            reason = "patch_record_missing"
        observations.append(TriggerRepairObservation(
            candidate_id=row.candidate_id, finding_ids=list(row.finding_ids), patch_id=row.patch_id,
            path=row.path, object_id=target.object_id,
            locator={"original_line": target.source_line, "located_line": located, "method": method,
                     "expected_destination": expected_destination or None, "expected_fragment": expected_fragment},
            before=target.original_text, after=after, outcome=outcome, reason=reason,
            duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        ))
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / TRIGGER_REPAIR_FILE, observations)
    return observations
