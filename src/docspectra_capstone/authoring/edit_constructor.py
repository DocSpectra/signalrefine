"""Deterministic in-place edit constructor for the EXP-3 action space (S027).

The model never writes a diff. It names a heading and supplies text (or a
link target), and :func:`build_edit_diff` produces the unified diff from the
indexed source, so an applicability failure is a construction bug, not a
model error. ``append_v1`` delegates to the EXP-1 append constructor
unchanged; the three in-place actions resolve one unique ATX heading and
edit inside its section without changing document identity.

Every refusal carries a fixed ``reason`` code so the lane record can count
rejected author outputs per reason.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
from typing import Callable
from urllib.parse import unquote, urlparse

from docspectra_capstone.contracts import EditTarget, PatchType

REPLACE_BODY_LINE_CAP = 120
"""The most lines a ``replace_section_v1`` may remove (S027 Fixed decisions)."""

SEE_ALSO_PREFIX = "See also: "

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*$")
FENCE_RE = re.compile(r"^(```|~~~)")
# The same inline/reference link grammar RA's ``extract_markdown_link_edges``
# resolves, so "already linked" agrees with the graph the retrievers see.
INLINE_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
REFERENCE_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)

REASON_PATCH_TYPE_NOT_ADMITTED = "patch_type_not_admitted"
REASON_HEADING_NOT_FOUND = "heading_not_found"
REASON_HEADING_AMBIGUOUS = "heading_ambiguous"
REASON_TEXT_REQUIRED = "text_required"
REASON_TEXT_FORBIDDEN = "text_forbidden"
REASON_REPLACED_BODY_EMPTY = "replaced_body_empty"
REASON_REPLACEMENT_TOO_LARGE = "replacement_too_large"
# S023 (E-EXP2 D3): a replacement whose lines equal the replaced body changes
# nothing; it is refused here (a withdrawn proposal) instead of reaching the
# proposal contract as an empty diff and failing the condition.
REASON_REPLACEMENT_UNCHANGED = "replacement_unchanged"
REASON_LINK_TARGET_REQUIRED = "link_target_required"
REASON_LINK_TARGET_INVALID = "link_target_invalid"
REASON_LINK_TARGET_NOT_IN_CORPUS = "link_target_not_in_corpus"
REASON_LINK_ALREADY_PRESENT = "link_already_present"
# S038 (``link_mention_v1``): the planned anchor is not where the plan says,
# or it sits inside an existing link or a code span.
REASON_ANCHOR_NOT_FOUND = "anchor_not_found"
REASON_ANCHOR_INSIDE_LINK_OR_CODE = "anchor_inside_link_or_code"
# S050 (``replace_link_v1``): the occurrence is not where the preparer said
# (the source moved under it), or it sits in a heading, a fence or a code span.
REASON_OCCURRENCE_NOT_FOUND = "occurrence_not_found"
REASON_TARGET_IN_PROTECTED_SPAN = "target_in_protected_span"
# S051a (``specify_unit_v1``): the unit has no preceding heading to name, or
# its lines are not where the preparer said.
REASON_UNIT_OUTSIDE_SECTION = "unit_outside_section"
REASON_UNIT_NOT_FOUND = "unit_not_found"
REJECTION_REASONS = (
    REASON_PATCH_TYPE_NOT_ADMITTED, REASON_HEADING_NOT_FOUND, REASON_HEADING_AMBIGUOUS,
    REASON_TEXT_REQUIRED, REASON_TEXT_FORBIDDEN, REASON_REPLACED_BODY_EMPTY,
    REASON_REPLACEMENT_TOO_LARGE, REASON_REPLACEMENT_UNCHANGED, REASON_LINK_TARGET_REQUIRED, REASON_LINK_TARGET_INVALID,
    REASON_LINK_TARGET_NOT_IN_CORPUS, REASON_LINK_ALREADY_PRESENT,
    REASON_ANCHOR_NOT_FOUND, REASON_ANCHOR_INSIDE_LINK_OR_CODE,
    REASON_OCCURRENCE_NOT_FOUND, REASON_TARGET_IN_PROTECTED_SPAN,
    REASON_UNIT_OUTSIDE_SECTION, REASON_UNIT_NOT_FOUND,
)
# Spans of a line the mention constructor never edits: inline code, inline
# links and images (text and href), reference-style link text and labels.
CODE_SPAN_RE = re.compile(r"`+[^`]*`+")
INLINE_LINK_SPAN_RE = re.compile(r"!?\[[^\]]*\]\([^)]*\)")
REFERENCE_LINK_SPAN_RE = re.compile(r"\[[^\]]*\]\s*\[[^\]]*\]")


class EditTargetError(ValueError):
    """An in-place action could not be constructed; ``reason`` is a fixed code."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in REJECTION_REASONS:
            raise ValueError(f"unknown edit rejection reason: {reason}")
        self.reason = reason
        super().__init__(reason if not detail else f"{reason}: {detail}")


def _newline_of(source_context: str) -> str:
    last_lf = source_context.rfind("\n")
    return "\r\n" if last_lf > 0 and source_context[last_lf - 1] == "\r" else "\n"


def _normalize_heading(text: str) -> str:
    stripped = text.strip()
    stripped = re.sub(r"^#{1,6}[ \t]+", "", stripped)
    stripped = re.sub(r"[ \t]+#+[ \t]*$", "", stripped)
    return " ".join(stripped.split())


def scan_headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """Return ``(line_index, level, normalized_title)`` for every ATX heading outside fences."""
    headings: list[tuple[int, int, str]] = []
    fence: str | None = None
    for index, raw in enumerate(lines):
        line = raw.rstrip("\r\n")
        fence_match = FENCE_RE.match(line.lstrip())
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            continue
        if fence is not None:
            continue
        match = HEADING_RE.match(line)
        if match:
            headings.append((index, len(match.group(1)), _normalize_heading(match.group(2))))
    return headings


def resolve_heading(lines: list[str], target_heading: str) -> tuple[int, int, str]:
    """Locate the one heading named by ``target_heading`` or refuse with a reason."""
    wanted = _normalize_heading(target_heading)
    if not wanted:
        raise EditTargetError(REASON_HEADING_NOT_FOUND, "empty heading")
    matches = [item for item in scan_headings(lines) if item[2] == wanted]
    if not matches:
        raise EditTargetError(REASON_HEADING_NOT_FOUND)
    if len(matches) > 1:
        raise EditTargetError(REASON_HEADING_AMBIGUOUS)
    return matches[0]


def _section_end(lines: list[str], heading_index: int, level: int, *, any_level: bool) -> int:
    """Index of the first line after the section body (the next heading or EOF)."""
    for index, next_level, _ in scan_headings(lines):
        if index > heading_index and (any_level or next_level <= level):
            return index
    return len(lines)


def _is_blank(line: str) -> bool:
    return not line.strip()


def _paragraph_block_end(lines: list[str], heading_index: int, section_end: int) -> int:
    """Index after the heading's own paragraph block (a fence counts as one block)."""
    index = heading_index + 1
    while index < section_end and _is_blank(lines[index]):
        index += 1
    if index >= section_end:
        return heading_index + 1
    fence_match = FENCE_RE.match(lines[index].lstrip())
    if fence_match:
        marker = fence_match.group(1)
        index += 1
        while index < section_end and not lines[index].lstrip().startswith(marker):
            index += 1
        return min(index + 1, section_end)
    while index < section_end and not _is_blank(lines[index]):
        index += 1
    return index


def _text_lines(text: str) -> list[str]:
    return [line for line in text.replace("\r\n", "\n").split("\n")]


def _strip_outer_blank(lines: list[str]) -> list[str]:
    start, end = 0, len(lines)
    while start < end and _is_blank(lines[start]):
        start += 1
    while end > start and _is_blank(lines[end - 1]):
        end -= 1
    return lines[start:end]


def _serialize(original: list[str], revised: list[str], path: str) -> str:
    from docspectra_capstone.authoring.engine import _serialize_unified_diff

    return _serialize_unified_diff(original, revised, path=path)


def _with_endings(lines: list[str], newline: str) -> list[str]:
    return [f"{line}{newline}" for line in lines]


def _ensure_terminated(lines: list[str], newline: str) -> list[str]:
    revised = list(lines)
    if revised and not revised[-1].endswith("\n"):
        revised[-1] += newline
    return revised


def resolve_link_target(path: str, link_target: str) -> tuple[str, str]:
    """Resolve a model-supplied href relative to ``path`` the way RA's resolver does.

    Returns ``(corpus_relative_posix_path, href_for_the_diff)``; refuses a
    non-relative, non-``.md``, escaping, or self link.
    """
    href = (link_target or "").strip().strip("<>")
    parsed = urlparse(href)
    if not href or parsed.scheme or parsed.netloc or href.startswith(("mailto:", "tel:", "#", "/")):
        raise EditTargetError(REASON_LINK_TARGET_INVALID, "not a corpus-relative link")
    raw = unquote(parsed.path)
    if not raw or parsed.fragment or parsed.query:
        raise EditTargetError(REASON_LINK_TARGET_INVALID, "fragment or query not admitted")
    source_dir = posixpath.dirname(path.replace("\\", "/"))
    joined = posixpath.normpath(posixpath.join(source_dir, raw)) if source_dir else posixpath.normpath(raw)
    if joined.startswith("../") or joined == ".." or joined.startswith("/"):
        raise EditTargetError(REASON_LINK_TARGET_INVALID, "escapes the corpus")
    if not joined.lower().endswith(".md"):
        raise EditTargetError(REASON_LINK_TARGET_INVALID, "not a Markdown document")
    if joined == path.replace("\\", "/"):
        raise EditTargetError(REASON_LINK_TARGET_INVALID, "links to itself")
    href_out = posixpath.relpath(joined, source_dir) if source_dir else joined
    return joined, href_out


HTML_EXTENSIONS = (".html", ".htm")


def _existing_href_candidates(path: str, href: str) -> list[str]:
    """The corpus-relative ``.md`` documents an existing href may resolve to.

    Mirrors RA's ``_resolve_link`` + ``_candidate_paths``: the fragment and
    query are dropped, ``.html``/``.htm`` maps to ``.md``, and an
    extensionless href tries ``<base>.md`` and ``<base>/index.md``. Without
    the corpus at hand every candidate counts as linked (the conservative
    reading: a duplicate of any existing edge is refused).
    """
    href = (href or "").strip().strip("<>")
    parsed = urlparse(href)
    if not href or parsed.scheme or parsed.netloc or href.startswith(("mailto:", "tel:", "#")):
        return []
    raw = unquote(parsed.path)
    for template in ("{{ page.lang }}", "{{page.lang}}", "{{ site.lang }}", "{{site.lang}}"):
        raw = raw.replace(template, "")
    raw = raw.strip("/")
    if not raw:
        return []
    source_dir = posixpath.dirname(path.replace("\\", "/"))
    joined = raw if href.startswith("/") else (posixpath.join(source_dir, raw) if source_dir else raw)
    base = posixpath.normpath(joined).strip("/")
    if base.startswith("../") or base in ("..", "."):
        return []
    suffix = posixpath.splitext(base)[1].lower()
    candidates = [base]
    if suffix in HTML_EXTENSIONS:
        candidates.append(posixpath.splitext(base)[0] + ".md")
    elif suffix == "":
        candidates.extend([f"{base}.md", f"{base}/index.md"])
    return [item for item in dict.fromkeys(candidates) if item.lower().endswith(".md")]


def linked_targets(path: str, source_context: str,
                   corpus_has: Callable[[str], bool] | None = None) -> set[str]:
    """Corpus-relative ``.md`` targets already linked from ``path`` (RA's grammar).

    With ``corpus_has`` an href resolves to its first existing candidate as
    RA does; without it every candidate form is treated as linked.
    """
    found: set[str] = set()
    hrefs = [m.group(1).strip("<>") for m in INLINE_LINK_RE.finditer(source_context)]
    hrefs += [m.group(1).strip("<>") for m in REFERENCE_DEF_RE.finditer(source_context)]
    for href in hrefs:
        candidates = _existing_href_candidates(path, href)
        if corpus_has is not None:
            existing = next((item for item in candidates if corpus_has(item)), None)
            if existing is not None:
                found.add(existing)
        else:
            found.update(candidates)
    return found


def _protected_spans(line: str) -> list[tuple[int, int]]:
    spans = [m.span() for m in CODE_SPAN_RE.finditer(line)]
    spans += [m.span() for m in INLINE_LINK_SPAN_RE.finditer(line)]
    spans += [m.span() for m in REFERENCE_LINK_SPAN_RE.finditer(line)]
    return spans


def _inside(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    return any(a < end and start < b for a, b in spans)


def _line_in_fence_or_heading(lines: list[str], index: int) -> bool:
    fence: str | None = None
    for i, raw in enumerate(lines[: index + 1]):
        line = raw.rstrip("\r\n")
        fence_match = FENCE_RE.match(line.lstrip())
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            if i == index:
                return True
    if fence is not None:
        return True
    return HEADING_RE.match(lines[index].rstrip("\r\n")) is not None


def find_mention(line: str, anchor_text: str) -> tuple[int, int] | None:
    """The first whole-word occurrence of ``anchor_text`` on ``line`` outside code and links.

    Returns ``(start, end)``; ``None`` when the text is absent altogether;
    raises ``anchor_inside_link_or_code`` when every occurrence is protected.
    """
    wanted = anchor_text.strip()
    if not wanted:
        return None
    pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(wanted) + r"(?![A-Za-z0-9])", re.IGNORECASE)
    spans = _protected_spans(line)
    protected_hit = False
    for match in pattern.finditer(line):
        if _inside(spans, match.start(), match.end()):
            protected_hit = True
            continue
        return match.span()
    if protected_hit:
        raise EditTargetError(REASON_ANCHOR_INSIDE_LINK_OR_CODE)
    return None


def build_mention_link_diff(
    *,
    source_context: str,
    path: str,
    anchor_line: int,
    anchor_text: str,
    link_target: str,
    corpus_has: Callable[[str], bool] | None = None,
) -> tuple[str, EditTarget]:
    """S038 ``link_mention_v1``: the mention on one line becomes ``[mention](href)``.

    ``anchor_line`` is 1-based in the indexed source; ``anchor_text`` is the
    phrase as written there. Only that line changes. Refused when the line
    or the phrase is not where the plan says (``anchor_not_found``), when
    the line is a heading or inside a fence, when every occurrence sits in
    an existing link or code span (``anchor_inside_link_or_code``), and by
    the S027 link rules (invalid target, not in corpus, already linked).
    """
    newline = _newline_of(source_context)
    original = source_context.splitlines(keepends=True)
    resolved, href = resolve_link_target(path, link_target)
    if corpus_has is not None and not corpus_has(resolved):
        raise EditTargetError(REASON_LINK_TARGET_NOT_IN_CORPUS, resolved)
    if resolved in linked_targets(path, source_context, corpus_has):
        raise EditTargetError(REASON_LINK_ALREADY_PRESENT, resolved)
    index = anchor_line - 1
    if index < 0 or index >= len(original):
        raise EditTargetError(REASON_ANCHOR_NOT_FOUND, f"line {anchor_line}")
    if _line_in_fence_or_heading(original, index):
        raise EditTargetError(REASON_ANCHOR_INSIDE_LINK_OR_CODE, "fenced block or heading")
    raw_line = original[index]
    body = raw_line.rstrip("\r\n")
    ending = raw_line[len(body):]
    span = find_mention(body, anchor_text)
    if span is None:
        raise EditTargetError(REASON_ANCHOR_NOT_FOUND, f"line {anchor_line}")
    start, end = span
    written = body[start:end]
    # The one rewritten line drops its trailing horizontal whitespace (the
    # S027 whitespace policy's rule for a model-authored line; S029 review of
    # S038, NEW-FIX-4): otherwise ``git apply --whitespace=error-all`` refuses
    # a line the source already carried with trailing spaces.
    tail = body[end:].rstrip(" \t")
    revised_line = f"{body[:start]}[{written}]({href}){tail}{ending or newline}"
    revised = list(original)
    revised[index] = revised_line
    if not ending:
        # The anchor sat on an unterminated last line; keep the file terminated.
        revised = _ensure_terminated(revised, newline)
    target = EditTarget(
        anchor_line=anchor_line,
        anchor_text=written,
        link_target=resolved,
        replaced_line_start=anchor_line,
        replaced_line_end=anchor_line,
        replaced_text_sha256=hashlib.sha256(raw_line.encode("utf-8")).hexdigest(),
    )
    return _serialize(original, revised, path), target


# S050: the three usage forms ``replace_link_v1`` rewrites; the markup of the
# occurrence is matched exactly as the preparer recorded it.
_INLINE_OCCURRENCE_RE = re.compile(
    r"^\[(?P<text>[^\]]+)\]\(\s*(?P<href><[^>]+>|[^)\s]+)(?P<title>\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)$"
)
_FULL_REFERENCE_RE = re.compile(r"^\[(?P<text>[^\]]+)\]\[(?P<label>[^\]]*)\]$")
_SHORTCUT_REFERENCE_RE = re.compile(r"^\[(?P<text>[^\]]+)\]$")
# The reference-definition form of ``ingestion.markdown`` (label, <target> or target).
_REFERENCE_DEFINITION_RE = re.compile(r"^\s{0,3}\[([^\]]+)\]:\s*(?:<([^>]+)>|(\S+))(?:\s+.*)?$")


def build_replace_link_diff(
    *,
    source_context: str,
    path: str,
    anchor_line: int,
    occurrence_text: str,
    link_target: str,
    fragment: str | None = None,
    corpus_has: Callable[[str], bool] | None = None,
) -> tuple[str, EditTarget]:
    """S050 ``replace_link_v1``: one link occurrence's destination becomes its supported target.

    ``occurrence_text`` is the occurrence exactly as written on ``anchor_line``
    (``[text](href)``, ``[text][label]`` or ``[label]``); ``link_target`` is
    the corpus-relative ``.md`` destination (a fragment is passed separately
    and never through the target); the anchor text, an inline title and the
    query of the original href are preserved, the original fragment is kept
    unless ``fragment`` names another. A reference usage becomes one inline
    link; its definition and every other usage are untouched. Refused when
    the occurrence is absent from the line (``occurrence_not_found``), when
    the line is a heading or fenced or the occurrence sits in a code span
    (``target_in_protected_span``), by the S027 target rules and when the
    rewrite changes nothing (``replacement_unchanged``).
    """
    newline = _newline_of(source_context)
    original = source_context.splitlines(keepends=True)
    resolved, href = resolve_link_target(path, link_target)
    if corpus_has is not None and not corpus_has(resolved):
        raise EditTargetError(REASON_LINK_TARGET_NOT_IN_CORPUS, resolved)
    index = anchor_line - 1
    if index < 0 or index >= len(original):
        raise EditTargetError(REASON_OCCURRENCE_NOT_FOUND, f"line {anchor_line}")
    if _line_in_fence_or_heading(original, index):
        raise EditTargetError(REASON_TARGET_IN_PROTECTED_SPAN, "fenced block or heading")
    raw_line = original[index]
    body = raw_line.rstrip("\r\n")
    ending = raw_line[len(body):]
    wanted = occurrence_text.strip()
    if not wanted:
        raise EditTargetError(REASON_OCCURRENCE_NOT_FOUND, "empty occurrence")
    code_spans = [m.span() for m in CODE_SPAN_RE.finditer(body)]
    start = body.find(wanted)
    protected_hit = False
    while start >= 0:
        if _inside(code_spans, start, start + len(wanted)):
            protected_hit = True
            start = body.find(wanted, start + 1)
            continue
        break
    if start < 0:
        if protected_hit:
            raise EditTargetError(REASON_TARGET_IN_PROTECTED_SPAN, "code span")
        raise EditTargetError(REASON_OCCURRENCE_NOT_FOUND, f"line {anchor_line}")
    end = start + len(wanted)
    inline = _INLINE_OCCURRENCE_RE.match(wanted)
    full_reference = _FULL_REFERENCE_RE.match(wanted)
    shortcut = _SHORTCUT_REFERENCE_RE.match(wanted)
    query = ""
    original_fragment = ""
    title = ""
    if inline:
        text = inline.group("text")
        old_href = inline.group("href").strip("<>")
        parsed = urlparse(old_href)
        query = f"?{parsed.query}" if parsed.query else ""
        original_fragment = parsed.fragment
        title = inline.group("title") or ""
    elif full_reference or shortcut:
        # S050b D3 (review finding 3): a reference usage inherits the query
        # and fragment of its definition, as an inline occurrence keeps its own.
        match = full_reference or shortcut
        assert match is not None
        text = match.group("text")
        label = " ".join((match.group("label") if full_reference and full_reference.group("label") else text).lower().split())
        # S050b D5 (second review NOTE-4): a look-alike inside a fence is not a definition.
        fenced = False
        for candidate_line in original:
            stripped = candidate_line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                fenced = not fenced
                continue
            if fenced:
                continue
            definition = _REFERENCE_DEFINITION_RE.match(candidate_line.rstrip("\r\n"))
            if definition and " ".join(definition.group(1).lower().split()) == label:
                parsed = urlparse((definition.group(2) or definition.group(3)).strip())
                query = f"?{parsed.query}" if parsed.query else ""
                original_fragment = parsed.fragment
                break
    else:
        raise EditTargetError(REASON_OCCURRENCE_NOT_FOUND, "occurrence is not a link usage")
    chosen_fragment = (fragment or "").strip().lstrip("#") if fragment is not None else original_fragment
    new_href = f"{href}{query}" + (f"#{chosen_fragment}" if chosen_fragment else "")
    replacement = f"[{text}]({new_href}{title})"
    if replacement == wanted:
        raise EditTargetError(REASON_REPLACEMENT_UNCHANGED, "the rewritten occurrence equals the original")
    tail = body[end:].rstrip(" \t")
    revised_line = f"{body[:start]}{replacement}{tail}{ending or newline}"
    revised = list(original)
    revised[index] = revised_line
    if not ending:
        revised = _ensure_terminated(revised, newline)
    target = EditTarget(
        anchor_line=anchor_line,
        anchor_text=text,
        link_target=resolved,
        replaced_line_start=anchor_line,
        replaced_line_end=anchor_line,
        replaced_text_sha256=hashlib.sha256(raw_line.encode("utf-8")).hexdigest(),
    )
    return _serialize(original, revised, path), target


def build_edit_diff(
    *,
    source_context: str,
    patch_type: PatchType,
    target_heading: str | None,
    text: str,
    path: str,
    link_target: str | None = None,
    admitted: tuple[PatchType, ...] | None = None,
    corpus_has: Callable[[str], bool] | None = None,
    max_removed_lines: int = REPLACE_BODY_LINE_CAP,
    anchor_line: int | None = None,
    anchor_text: str | None = None,
) -> tuple[str, EditTarget | None]:
    """Construct the unified diff for one action; return it with its edit target.

    ``text`` is the already-normalized addition/replacement. ``corpus_has``
    answers whether a corpus-relative ``.md`` path exists in the candidate
    corpus (``add_link_v1``); without it only the link's shape is checked and
    the caller resolves existence against the repository. S038: a
    ``link_mention_v1`` names ``anchor_line``/``anchor_text`` and
    ``link_target`` and no heading (:func:`build_mention_link_diff`).
    """
    if admitted is not None and patch_type not in admitted:
        raise EditTargetError(REASON_PATCH_TYPE_NOT_ADMITTED, patch_type.value)
    if patch_type is PatchType.APPEND_V1:
        from docspectra_capstone.authoring.engine import _build_append_diff

        if not text.strip():
            raise EditTargetError(REASON_TEXT_REQUIRED)
        return _build_append_diff(source_context=source_context, addition=text, path=path), None

    if patch_type is PatchType.LINK_MENTION_V1:
        if text.strip():
            raise EditTargetError(REASON_TEXT_FORBIDDEN, "link_mention_v1 carries no text")
        if target_heading and target_heading.strip():
            raise EditTargetError(REASON_HEADING_NOT_FOUND, "link_mention_v1 names no heading")
        if not link_target or not link_target.strip():
            raise EditTargetError(REASON_LINK_TARGET_REQUIRED)
        if anchor_line is None or not (anchor_text or "").strip():
            raise EditTargetError(REASON_ANCHOR_NOT_FOUND, "anchor required")
        return build_mention_link_diff(
            source_context=source_context, path=path, anchor_line=anchor_line,
            anchor_text=str(anchor_text), link_target=link_target, corpus_has=corpus_has,
        )

    newline = _newline_of(source_context)
    original = source_context.splitlines(keepends=True)
    heading_index, level, title = resolve_heading(original, target_heading or "")

    if patch_type is PatchType.INSERT_AFTER_HEADING_V1:
        if not text.strip():
            raise EditTargetError(REASON_TEXT_REQUIRED)
        if link_target:
            raise EditTargetError(REASON_LINK_TARGET_INVALID, "insert_after_heading_v1 carries no link")
        section_end = _section_end(original, heading_index, level, any_level=True)
        insert_at = _paragraph_block_end(original, heading_index, section_end)
        revised = _ensure_terminated(original[:insert_at], newline)
        revised += _with_endings(["", *_strip_outer_blank(_text_lines(text))], newline)
        tail = original[insert_at:]
        if tail and not _is_blank(tail[0]):
            revised.append(newline)
        revised += tail
        target = EditTarget(heading_text=title, heading_level=level)
        return _serialize(original, revised, path), target

    if patch_type is PatchType.REPLACE_SECTION_V1:
        if not text.strip():
            raise EditTargetError(REASON_TEXT_REQUIRED)
        if link_target:
            raise EditTargetError(REASON_LINK_TARGET_INVALID, "replace_section_v1 carries no link")
        return _replace_section_body(original, heading_index, level, title, text=text, path=path, newline=newline,
                                     max_removed_lines=max_removed_lines)

    if patch_type is PatchType.ADD_LINK_V1:
        if text.strip():
            raise EditTargetError(REASON_TEXT_FORBIDDEN, "add_link_v1 carries no text")
        if not link_target or not link_target.strip():
            raise EditTargetError(REASON_LINK_TARGET_REQUIRED)
        resolved, href = resolve_link_target(path, link_target)
        if corpus_has is not None and not corpus_has(resolved):
            raise EditTargetError(REASON_LINK_TARGET_NOT_IN_CORPUS, resolved)
        if resolved in linked_targets(path, source_context, corpus_has):
            raise EditTargetError(REASON_LINK_ALREADY_PRESENT, resolved)
        anchor = posixpath.basename(resolved)[:-3]
        line = f"{SEE_ALSO_PREFIX}[{anchor}]({href})"
        section_end = _section_end(original, heading_index, level, any_level=False)
        insert_at = section_end
        while insert_at > heading_index + 1 and _is_blank(original[insert_at - 1]):
            insert_at -= 1
        revised = _ensure_terminated(original[:insert_at], newline)
        revised += _with_endings(["", line], newline)
        tail = original[insert_at:]
        if tail and not _is_blank(tail[0]):
            revised.append(newline)
        revised += tail
        target = EditTarget(heading_text=title, heading_level=level, link_target=resolved)
        return _serialize(original, revised, path), target

    raise EditTargetError(REASON_PATCH_TYPE_NOT_ADMITTED, str(patch_type))


def _replace_section_body(original: list[str], heading_index: int, level: int, title: str, *, text: str, path: str,
                          newline: str, max_removed_lines: int, any_level: bool = False) -> tuple[str, EditTarget]:
    """The ``replace_section_v1`` construction over one resolved heading (shared by the title and line paths).

    ``any_level`` (S051a enumerate) bounds the body at the next heading of
    any level -- the section's own prose, the body the rule measured.
    """
    section_end = _section_end(original, heading_index, level, any_level=any_level)
    body = original[heading_index + 1:section_end]
    if not any(line.strip() for line in body):
        raise EditTargetError(REASON_REPLACED_BODY_EMPTY)
    if len(body) > max_removed_lines:
        raise EditTargetError(REASON_REPLACEMENT_TOO_LARGE, f"{len(body)} > {max_removed_lines}")
    replaced_text = "".join(body)
    new_body = ["", *_strip_outer_blank(_text_lines(text))]
    if section_end < len(original):
        new_body.append("")
    revised = _ensure_terminated(original[:heading_index + 1], newline)
    revised += _with_endings(new_body, newline)
    revised += original[section_end:]
    if revised == original:
        raise EditTargetError(REASON_REPLACEMENT_UNCHANGED, "the replacement equals the section body")
    target = EditTarget(
        heading_text=title,
        heading_level=level,
        replaced_line_start=heading_index + 2,
        replaced_line_end=section_end,
        replaced_text_sha256=hashlib.sha256(replaced_text.encode("utf-8")).hexdigest(),
    )
    return _serialize(original, revised, path), target


def build_replace_section_at_line_diff(
    *,
    source_context: str,
    path: str,
    heading_line: int,
    text: str,
    max_removed_lines: int = REPLACE_BODY_LINE_CAP,
    any_level: bool = False,
) -> tuple[str, EditTarget]:
    """S051a ``enumerate_procedure_v1``: ``replace_section_v1`` on the section whose heading is on ``heading_line``.

    The same body computation, cap and edit target as the title path of
    :func:`build_edit_diff`; the section is identified by its heading line
    (1-based, from the ingestion node) so a repeated heading title is no
    refusal, and ``any_level`` bounds the body at the section's own prose
    (before its first subsection). ``heading_not_found`` when that line is
    not an ATX heading outside a fence.
    """
    newline = _newline_of(source_context)
    original = source_context.splitlines(keepends=True)
    match = next((item for item in scan_headings(original) if item[0] == heading_line - 1), None)
    if match is None:
        raise EditTargetError(REASON_HEADING_NOT_FOUND, f"line {heading_line} is not a heading")
    heading_index, level, title = match
    if not text.strip():
        raise EditTargetError(REASON_TEXT_REQUIRED)
    return _replace_section_body(original, heading_index, level, title, text=text, path=path, newline=newline,
                                 max_removed_lines=max_removed_lines, any_level=any_level)


def nearest_preceding_heading(lines: list[str], line_start: int) -> tuple[int, int, str] | None:
    """The last ATX heading (outside fences) before 1-based ``line_start``: ``(line_index, level, title)``."""
    preceding = [item for item in scan_headings(lines) if item[0] < line_start - 1]
    return preceding[-1] if preceding else None


def build_replace_unit_diff(
    *,
    source_context: str,
    path: str,
    line_start: int,
    line_end: int,
    replacement: str,
    max_removed_lines: int = REPLACE_BODY_LINE_CAP,
) -> tuple[str, EditTarget]:
    """S051a ``specify_unit_v1``: replace exactly the unit's lines ``line_start``..``line_end`` (1-based, inclusive).

    A ``replace_section_v1`` construction whose target is unit-bounded: the
    edit target carries the unit's line range and the sha256 of the replaced
    lines, and names the nearest preceding heading (no uniqueness
    requirement -- the line range is the identity). A unit with no preceding
    heading is ``unit_outside_section``; an empty range or one past the end
    of the page is ``unit_not_found``; a replacement equal to the unit's
    lines is ``replacement_unchanged``.
    """
    newline = _newline_of(source_context)
    original = source_context.splitlines(keepends=True)
    if line_start < 1 or line_end < line_start or line_end > len(original):
        raise EditTargetError(REASON_UNIT_NOT_FOUND, f"lines {line_start}-{line_end} of {len(original)}")
    heading = nearest_preceding_heading(original, line_start)
    if heading is None:
        raise EditTargetError(REASON_UNIT_OUTSIDE_SECTION, f"no heading precedes line {line_start}")
    _heading_index, level, title = heading
    if not replacement.strip():
        raise EditTargetError(REASON_TEXT_REQUIRED)
    body = original[line_start - 1:line_end]
    if not any(line.strip() for line in body):
        raise EditTargetError(REASON_REPLACED_BODY_EMPTY)
    if len(body) > max_removed_lines:
        raise EditTargetError(REASON_REPLACEMENT_TOO_LARGE, f"{len(body)} > {max_removed_lines}")
    replaced_text = "".join(body)
    revised = _ensure_terminated(original[:line_start - 1], newline)
    revised += _with_endings(_strip_outer_blank(_text_lines(replacement)), newline)
    revised += original[line_end:]
    if revised == original:
        raise EditTargetError(REASON_REPLACEMENT_UNCHANGED, "the replacement equals the unit's lines")
    target = EditTarget(
        heading_text=title,
        heading_level=level,
        replaced_line_start=line_start,
        replaced_line_end=line_end,
        replaced_text_sha256=hashlib.sha256(replaced_text.encode("utf-8")).hexdigest(),
    )
    return _serialize(original, revised, path), target


def removed_lines(unified_diff: str) -> int:
    return sum(1 for line in unified_diff.splitlines()
               if line.startswith("-") and not line.startswith("---"))


def added_lines(unified_diff: str) -> int:
    return sum(1 for line in unified_diff.splitlines()
               if line.startswith("+") and not line.startswith("+++"))


def replaced_body_text(source_context: str, target: EditTarget) -> str | None:
    """Return the exact body a ``replace_section_v1`` target names, or None."""
    if target.replaced_line_start is None or target.replaced_line_end is None:
        return None
    lines = source_context.splitlines(keepends=True)
    body = "".join(lines[target.replaced_line_start - 1:target.replaced_line_end])
    if hashlib.sha256(body.encode("utf-8")).hexdigest() != target.replaced_text_sha256:
        raise ValueError("replaced body does not match its recorded hash")
    return body
