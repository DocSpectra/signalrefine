"""Conservative Markdown block parsing with exact source-line provenance.

Front-matter delimiter handling follows the observed behavior of CIKM
DocSpectra ``retrieval_arena_export.py`` at
f706a194065ab2d840bf735431e3eb3796fb05af (MIT). Page/section/text-unit
contracts and occurrence identities are Capstone-native.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from docspectra_capstone.artifacts import stable_id
from docspectra_capstone.contracts import (
    DocNode,
    IngestionWarning,
    NodeType,
    TextUnit,
    WarningCode,
)
from docspectra_capstone.contracts.core import TextUnitType

ATX_HEADING_RE = re.compile(
    r"^\s{0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$"
)
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+(.+?)\s*$")
REFERENCE_DEFINITION_RE = re.compile(
    r"^\s{0,3}\[([^\]]+)\]:\s*(?:<([^>]+)>|(\S+))(?:\s+.*)?$"
)
INLINE_LINK_RE = re.compile(
    r"(?<!!)\[([^\]]+)\]\(\s*(<[^>]+>|[^)\s]+)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)"
)
REFERENCE_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\[([^\]]*)\]")
SHORTCUT_REFERENCE_RE = re.compile(r"(?<!!)\[([^\]]+)\]")
RAW_HTML_LINK_RE = re.compile(r"<a\b[^>]*\bhref\s*=", re.IGNORECASE)


@dataclass(frozen=True)
class LinkOccurrence:
    """One occurrence-level Markdown link awaiting graph resolution."""

    source_node_id: str
    source_path: str
    line: int
    raw_target: str | None
    occurrence: int
    reference_label: str | None = None


@dataclass
class ParsedPage:
    """Typed records extracted from one Markdown page."""

    page: DocNode
    sections: list[DocNode]
    text_units: list[TextUnit]
    links: list[LinkOccurrence]
    warnings: list[IngestionWarning]


def normalize_heading_text(text: str) -> str:
    """Remove common inline heading adornments conservatively."""

    value = re.sub(r"\s*\{#[^}]+\}\s*$", "", text.strip())
    value = re.sub(r"\s*\{/\*.*?\*/\}\s*$", "", value)
    value = re.sub(r"[`*_~]", "", value)
    return " ".join(value.split())


def heading_slug(text: str) -> str:
    """Create a deterministic, GitHub-like ASCII heading key."""

    value = normalize_heading_text(text).lower()
    value = re.sub(r"[^\w\s-]", "", value, flags=re.UNICODE)
    value = re.sub(r"[\s_-]+", "-", value).strip("-")
    return value or "section"


def _warning(
    *,
    corpus_id: str,
    path: str,
    line: int | None,
    code: WarningCode,
    message: str,
    raw_value: str | None = None,
    occurrence: int = 1,
) -> IngestionWarning:
    return IngestionWarning(
        warning_id=stable_id(
            "warning",
            {
                "corpus_id": corpus_id,
                "path": path,
                "line": line,
                "code": code.value,
                "raw_value": raw_value,
                "occurrence": occurrence,
            },
        ),
        corpus_id=corpus_id,
        path=path,
        line=line,
        code=code,
        message=message,
        raw_value=raw_value,
        occurrence=occurrence,
    )


def _front_matter(
    lines: list[str], *, corpus_id: str, path: str
) -> tuple[set[int], dict[str, object], list[IngestionWarning]]:
    if not lines or lines[0].strip() not in {"---", "+++"}:
        return set(), {}, []
    delimiter = lines[0].strip()
    for index in range(1, len(lines)):
        if lines[index].strip() == delimiter:
            raw = "\n".join(lines[: index + 1])
            return (
                set(range(1, index + 2)),
                {
                    "delimiter": delimiter,
                    "line_count": index + 1,
                    "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                },
                [],
            )
    return (
        set(),
        {},
        [
            _warning(
                corpus_id=corpus_id,
                path=path,
                line=1,
                code=WarningCode.FRONT_MATTER_UNTERMINATED,
                message="leading front-matter delimiter is not terminated",
                raw_value=delimiter,
            )
        ],
    )


def _fenced_lines(lines: list[str], ignored: set[int]) -> set[int]:
    fenced: set[int] = set()
    index = 0
    while index < len(lines):
        line_number = index + 1
        if line_number in ignored:
            index += 1
            continue
        match = FENCE_RE.match(lines[index])
        if not match:
            index += 1
            continue
        marker = match.group(1)
        fence_character = marker[0]
        minimum = len(marker)
        end = index + 1
        while end < len(lines):
            stripped = lines[end].lstrip()
            close = re.match(
                rf"^{re.escape(fence_character)}{{{minimum},}}\s*$", stripped
            )
            if close:
                break
            end += 1
        last_line = end + 1 if end < len(lines) else len(lines)
        fenced.update(range(index + 1, last_line + 1))
        index = min(end + 1, len(lines))
    return fenced


def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in occupied)


def parse_markdown_page(
    path: Path,
    *,
    relative_path: str,
    corpus_id: str,
) -> ParsedPage:
    """Parse one UTF-8 Markdown file into typed deterministic records."""

    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    page_id = stable_id(
        "node", {"corpus_id": corpus_id, "type": "page", "path": relative_path}
    )
    ignored, front_matter, warnings = _front_matter(
        lines, corpus_id=corpus_id, path=relative_path
    )
    fenced_lines = _fenced_lines(lines, ignored)

    section_stack: list[tuple[int, str, str]] = []
    section_occurrences: Counter[tuple[str, ...]] = Counter()
    unit_occurrences: Counter[tuple[str, str, int, int]] = Counter()
    sections: list[DocNode] = []
    text_units: list[TextUnit] = []
    line_owner = {line_number: page_id for line_number in range(1, len(lines) + 1)}
    first_h1: str | None = None
    previous_heading_level: int | None = None
    active_node_id = page_id

    index = 0
    while index < len(lines):
        line_number = index + 1
        if line_number in ignored:
            index += 1
            continue
        fence_match = FENCE_RE.match(lines[index])
        if fence_match:
            marker = fence_match.group(1)
            language = fence_match.group(2).strip().split(maxsplit=1)
            end = index + 1
            while end < len(lines):
                if re.match(
                    rf"^\s{{0,3}}{re.escape(marker[0])}{{{len(marker)},}}\s*$",
                    lines[end],
                ):
                    break
                end += 1
            end_index = min(end, len(lines) - 1)
            body_end = end if end < len(lines) else len(lines)
            body = "\n".join(lines[index + 1 : body_end])
            start_line = line_number
            end_line = end_index + 1
            occurrence_key = (
                active_node_id,
                TextUnitType.CODE_BLOCK.value,
                start_line,
                end_line,
            )
            unit_occurrences[occurrence_key] += 1
            occurrence = unit_occurrences[occurrence_key]
            text_unit_id = stable_id(
                "unit",
                {
                    "node_id": active_node_id,
                    "unit_type": TextUnitType.CODE_BLOCK.value,
                    "start_line": start_line,
                    "end_line": end_line,
                    "occurrence": occurrence,
                },
            )
            text_units.append(
                TextUnit(
                    text_unit_id=text_unit_id,
                    corpus_id=corpus_id,
                    path=relative_path,
                    node_id=active_node_id,
                    unit_type=TextUnitType.CODE_BLOCK,
                    text=body,
                    start_line=start_line,
                    end_line=end_line,
                    metadata={
                        "language": language[0] if language else "",
                        "occurrence": occurrence,
                    },
                )
            )
            for owned_line in range(start_line, end_line + 1):
                line_owner[owned_line] = active_node_id
            index = end + 1 if end < len(lines) else len(lines)
            continue

        heading_match = ATX_HEADING_RE.match(lines[index])
        if heading_match:
            level = len(heading_match.group(1))
            title = normalize_heading_text(heading_match.group(2))
            slug = heading_slug(title)
            while section_stack and section_stack[-1][0] >= level:
                section_stack.pop()
            parent_id = section_stack[-1][1] if section_stack else page_id
            ancestry = tuple(item[2] for item in section_stack) + (slug,)
            section_occurrences[ancestry] += 1
            occurrence = section_occurrences[ancestry]
            section_id = stable_id(
                "node",
                {
                    "page_node_id": page_id,
                    "heading_ancestry": list(ancestry),
                    "occurrence": occurrence,
                },
            )
            if first_h1 is None and level == 1:
                first_h1 = title
            if (
                (previous_heading_level is None and level > 1)
                or (
                    previous_heading_level is not None
                    and level > previous_heading_level + 1
                )
            ):
                warnings.append(
                    _warning(
                        corpus_id=corpus_id,
                        path=relative_path,
                        line=line_number,
                        code=WarningCode.HEADING_LEVEL_JUMP,
                        message="heading level jumps over an intermediate level",
                        raw_value=heading_match.group(1),
                    )
                )
            previous_heading_level = level
            section = DocNode(
                node_id=section_id,
                corpus_id=corpus_id,
                path=relative_path,
                node_type=NodeType.SECTION,
                title=title,
                heading_level=level,
                parent_node_id=parent_id,
                text_unit_ids=[],
                metadata={
                    "slug": slug,
                    "occurrence": occurrence,
                    "start_line": line_number,
                    "heading_ancestry": list(ancestry),
                },
            )
            sections.append(section)
            section_stack.append((level, section_id, slug))
            active_node_id = section_id
            line_owner[line_number] = section_id
            occurrence_key = (
                section_id,
                TextUnitType.HEADING.value,
                line_number,
                line_number,
            )
            unit_occurrences[occurrence_key] += 1
            occurrence_unit = unit_occurrences[occurrence_key]
            unit_id = stable_id(
                "unit",
                {
                    "node_id": section_id,
                    "unit_type": TextUnitType.HEADING.value,
                    "start_line": line_number,
                    "end_line": line_number,
                    "occurrence": occurrence_unit,
                },
            )
            text_units.append(
                TextUnit(
                    text_unit_id=unit_id,
                    corpus_id=corpus_id,
                    path=relative_path,
                    node_id=section_id,
                    unit_type=TextUnitType.HEADING,
                    text=title,
                    start_line=line_number,
                    end_line=line_number,
                    metadata={"occurrence": occurrence_unit, "slug": slug},
                )
            )
            index += 1
            continue

        list_match = LIST_ITEM_RE.match(lines[index])
        if list_match:
            occurrence_key = (
                active_node_id,
                TextUnitType.LIST_ITEM.value,
                line_number,
                line_number,
            )
            unit_occurrences[occurrence_key] += 1
            occurrence = unit_occurrences[occurrence_key]
            unit_id = stable_id(
                "unit",
                {
                    "node_id": active_node_id,
                    "unit_type": TextUnitType.LIST_ITEM.value,
                    "start_line": line_number,
                    "end_line": line_number,
                    "occurrence": occurrence,
                },
            )
            text_units.append(
                TextUnit(
                    text_unit_id=unit_id,
                    corpus_id=corpus_id,
                    path=relative_path,
                    node_id=active_node_id,
                    unit_type=TextUnitType.LIST_ITEM,
                    text=" ".join(list_match.group(1).split()),
                    start_line=line_number,
                    end_line=line_number,
                    metadata={"occurrence": occurrence},
                )
            )
            line_owner[line_number] = active_node_id
            index += 1
            continue

        stripped = lines[index].strip()
        if (
            not stripped
            or REFERENCE_DEFINITION_RE.match(lines[index])
            or RAW_HTML_LINK_RE.search(lines[index])
        ):
            index += 1
            continue
        paragraph_start = index
        paragraph_lines: list[str] = []
        while index < len(lines):
            current_number = index + 1
            current = lines[index]
            if (
                current_number in ignored
                or not current.strip()
                or FENCE_RE.match(current)
                or ATX_HEADING_RE.match(current)
                or LIST_ITEM_RE.match(current)
                or REFERENCE_DEFINITION_RE.match(current)
                or RAW_HTML_LINK_RE.search(current)
            ):
                break
            paragraph_lines.append(current.strip())
            line_owner[current_number] = active_node_id
            index += 1
        if not paragraph_lines:
            index += 1
            continue
        start_line = paragraph_start + 1
        end_line = paragraph_start + len(paragraph_lines)
        occurrence_key = (
            active_node_id,
            TextUnitType.PARAGRAPH.value,
            start_line,
            end_line,
        )
        unit_occurrences[occurrence_key] += 1
        occurrence = unit_occurrences[occurrence_key]
        unit_id = stable_id(
            "unit",
            {
                "node_id": active_node_id,
                "unit_type": TextUnitType.PARAGRAPH.value,
                "start_line": start_line,
                "end_line": end_line,
                "occurrence": occurrence,
            },
        )
        text_units.append(
            TextUnit(
                text_unit_id=unit_id,
                corpus_id=corpus_id,
                path=relative_path,
                node_id=active_node_id,
                unit_type=TextUnitType.PARAGRAPH,
                text=" ".join(" ".join(paragraph_lines).split()),
                start_line=start_line,
                end_line=end_line,
                metadata={"occurrence": occurrence},
            )
        )

    if not sections:
        warnings.append(
            _warning(
                corpus_id=corpus_id,
                path=relative_path,
                line=None,
                code=WarningCode.MISSING_HEADING,
                message="page contains no ATX heading",
            )
        )

    title = first_h1 or path.stem
    units_by_node: dict[str, list[str]] = {}
    for unit in text_units:
        units_by_node.setdefault(unit.node_id, []).append(unit.text_unit_id)
    page = DocNode(
        node_id=page_id,
        corpus_id=corpus_id,
        path=relative_path,
        node_type=NodeType.PAGE,
        title=title,
        text_unit_ids=units_by_node.get(page_id, []),
        metadata={"front_matter": front_matter},
    )
    for section in sections:
        section.text_unit_ids = units_by_node.get(section.node_id, [])

    definitions: dict[str, tuple[str, int]] = {}
    for line_number, line in enumerate(lines, start=1):
        if line_number in ignored or line_number in fenced_lines:
            continue
        definition = REFERENCE_DEFINITION_RE.match(line)
        if definition:
            label = " ".join(definition.group(1).lower().split())
            definitions[label] = (
                (definition.group(2) or definition.group(3)).strip(),
                line_number,
            )
        elif line.lstrip().startswith("[") and "]:" in line:
            warnings.append(
                _warning(
                    corpus_id=corpus_id,
                    path=relative_path,
                    line=line_number,
                    code=WarningCode.MALFORMED_REFERENCE_DEFINITION,
                    message="reference definition is malformed",
                    raw_value=line.strip(),
                )
            )

    links: list[LinkOccurrence] = []
    link_occurrences: Counter[tuple[int, str | None, str | None]] = Counter()
    raw_html_occurrences = 0
    for line_number, line in enumerate(lines, start=1):
        if line_number in ignored or line_number in fenced_lines:
            continue
        if RAW_HTML_LINK_RE.search(line):
            raw_html_occurrences += 1
            warnings.append(
                _warning(
                    corpus_id=corpus_id,
                    path=relative_path,
                    line=line_number,
                    code=WarningCode.RAW_HTML_LINK,
                    message="raw HTML links are unsupported",
                    raw_value=line.strip(),
                    occurrence=raw_html_occurrences,
                )
            )
        if REFERENCE_DEFINITION_RE.match(line):
            continue
        occupied: list[tuple[int, int]] = []
        candidates: list[tuple[int, str | None, str | None]] = []
        for match in INLINE_LINK_RE.finditer(line):
            occupied.append(match.span())
            candidates.append(
                (match.start(), match.group(2).strip("<>"), None)
            )
        for match in REFERENCE_LINK_RE.finditer(line):
            occupied.append(match.span())
            label = match.group(2) or match.group(1)
            normalized_label = " ".join(label.lower().split())
            target = definitions.get(normalized_label)
            candidates.append(
                (
                    match.start(),
                    target[0] if target else None,
                    normalized_label,
                )
            )
        for match in SHORTCUT_REFERENCE_RE.finditer(line):
            if _overlaps(match.span(), occupied):
                continue
            normalized_label = " ".join(match.group(1).lower().split())
            if normalized_label not in definitions:
                continue
            target = definitions[normalized_label]
            candidates.append((match.start(), target[0], normalized_label))
        for _, raw_target, label in sorted(candidates, key=lambda item: item[0]):
            key = (line_number, raw_target, label)
            link_occurrences[key] += 1
            links.append(
                LinkOccurrence(
                    source_node_id=line_owner.get(line_number, page_id),
                    source_path=relative_path,
                    line=line_number,
                    raw_target=raw_target,
                    occurrence=link_occurrences[key],
                    reference_label=label,
                )
            )
            if raw_target is None:
                warnings.append(
                    _warning(
                        corpus_id=corpus_id,
                        path=relative_path,
                        line=line_number,
                        code=WarningCode.MISSING_REFERENCE_DEFINITION,
                        message="reference link has no matching definition",
                        raw_value=label,
                        occurrence=link_occurrences[key],
                    )
                )

    return ParsedPage(
        page=page,
        sections=sections,
        text_units=text_units,
        links=links,
        warnings=warnings,
    )
