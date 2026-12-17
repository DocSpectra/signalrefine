"""S055: the enclosing section of a natural pair's change (the unit the identifier metrics are read on).

For an episode's target page at Dpre and D1 (two working files; the checkouts are shallow, so the
hunks are the unified diff of the two texts, never ``HEAD~1``), the D1 section is the smallest
heading-delimited section that contains every hunk; the Dpre section is the section with the same
*heading path* (the ancestor chain of heading texts), so a heading repeated under distinct parents
still resolves. Headings are read with the structure parser's fence state (a ``#`` line inside a
fence never opens a section); text before the first heading is the ``(preamble)`` section; a section
runs to the next heading of the same or higher level or to the end of the file.

Statuses, frozen by the S055 prompt before any measurement: ``section`` (the ordinary case),
``page`` (the hunks span every section, so the unit degenerates to the page), ``absent_at_dpre``
(no section with that path at Dpre: an empty Dpre document), ``not_mappable`` (the path is
duplicated at D1 or Dpre), ``no_change`` (no hunk). Standard library only.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADER = re.compile(r"^ {0,3}(#{1,6})(?:\s|$)")
PREAMBLE = "(preamble)"


@dataclass(frozen=True)
class Section:
    path: tuple[str, ...]
    level: int
    start: int  # first line index, inclusive (the heading line)
    end: int  # last line index, exclusive

    def text(self, lines: list[str]) -> str:
        return "\n".join(lines[self.start:self.end])


@dataclass
class SectionUnit:
    status: str
    path: tuple[str, ...] = ()
    d1_lines: tuple[int, int] | None = None
    dpre_lines: tuple[int, int] | None = None
    d1_text: str = ""
    dpre_text: str = ""
    hunks: list[tuple[int, int]] = field(default_factory=list)

    def as_record(self) -> dict:
        return {"status": self.status, "path": list(self.path), "d1_lines": self.d1_lines, "dpre_lines": self.dpre_lines,
                "hunks": [list(h) for h in self.hunks], "d1_chars": len(self.d1_text), "dpre_chars": len(self.dpre_text)}


def headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """(line index, level, heading text) of every ATX heading outside a fence."""
    found = []
    in_fence = False
    fence_char = ""
    for index, line in enumerate(lines):
        fence = _FENCE.match(line)
        if in_fence:
            if fence and fence.group(1)[0] == fence_char:
                in_fence = False
            continue
        if fence:
            in_fence = True
            fence_char = fence.group(1)[0]
            continue
        header = _HEADER.match(line)
        if header:
            level = len(header.group(1))
            found.append((index, level, line[header.end():].strip().rstrip("#").strip()))
    return found


def fence_mask(lines: list[str]) -> list[bool]:
    """True for every line inside a fenced block, the fence lines included (S056: the fence-only rule)."""
    mask = []
    in_fence = False
    fence_char = ""
    for line in lines:
        fence = _FENCE.match(line)
        if in_fence:
            mask.append(True)
            if fence and fence.group(1)[0] == fence_char:
                in_fence = False
            continue
        if fence:
            in_fence = True
            fence_char = fence.group(1)[0]
        mask.append(in_fence)
    return mask


def sections(text: str) -> list[Section]:
    """Every section of the page (the preamble first when the page has text before its first heading)."""
    lines = text.split("\n")
    heads = headings(lines)
    result: list[Section] = []
    first = heads[0][0] if heads else len(lines)
    if first > 0:
        result.append(Section((PREAMBLE,), 0, 0, first))
    stack: list[tuple[int, str]] = []
    for position, (index, level, title) in enumerate(heads):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        end = len(lines)
        for later_index, later_level, _ in heads[position + 1:]:
            if later_level <= level:
                end = later_index
                break
        result.append(Section(tuple(title for _, title in stack), level, index, end))
    return result


def hunks(dpre_text: str, d1_text: str) -> list[tuple[int, int]]:
    """D1 line ranges [j1, j2) inserted or replaced relative to Dpre (difflib over lines)."""
    a, b = dpre_text.split("\n"), d1_text.split("\n")
    return [(j1, j2) for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes()
            if tag in ("insert", "replace") and j2 > j1]


def enclosing_section(text: str, ranges: list[tuple[int, int]]) -> Section | None:
    """The deepest section containing every range (ties to the earliest); None when only the page does."""
    low = min(j1 for j1, _ in ranges)
    high = max(j2 for _, j2 in ranges)
    covering = [s for s in sections(text) if s.start <= low and high <= s.end]
    if not covering:
        return None
    return max(covering, key=lambda s: (s.level, -s.start))


def section_unit(dpre_text: str, d1_text: str) -> SectionUnit:
    """The frozen S055 section rule applied to one target page at its two snapshots."""
    ranges = hunks(dpre_text, d1_text)
    if not ranges:
        return SectionUnit("no_change")
    d1_sections = sections(d1_text)
    chosen = enclosing_section(d1_text, ranges)
    line_count = len(d1_text.split("\n"))
    first_heading = min((s.start for s in d1_sections if s.level > 0), default=line_count)
    if chosen is None or (chosen.start <= first_heading and chosen.end == line_count):
        # the smallest enclosing section is the whole page (S055: `section = page`)
        return SectionUnit("page", (), (1, line_count), (1, len(dpre_text.split("\n"))), d1_text, dpre_text, ranges)
    if sum(1 for s in d1_sections if s.path == chosen.path) > 1:
        return SectionUnit("not_mappable", chosen.path, (chosen.start + 1, chosen.end), None, "", "", ranges)
    d1_lines = d1_text.split("\n")
    matches = [s for s in sections(dpre_text) if s.path == chosen.path]
    if len(matches) > 1:
        return SectionUnit("not_mappable", chosen.path, (chosen.start + 1, chosen.end), None, "", "", ranges)
    if not matches:
        return SectionUnit("absent_at_dpre", chosen.path, (chosen.start + 1, chosen.end), None, chosen.text(d1_lines), "", ranges)
    before = matches[0]
    return SectionUnit("section", chosen.path, (chosen.start + 1, chosen.end), (before.start + 1, before.end),
                       chosen.text(d1_lines), before.text(dpre_text.split("\n")), ranges)
