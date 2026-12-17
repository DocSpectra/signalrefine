"""Bounded occurrence-level Markdown link and hierarchy graph construction.

Candidate generation adapts the Markdown subset of CIKM DocSpectra
``retrieval_arena_export.py`` at
f706a194065ab2d840bf735431e3eb3796fb05af and Retrieval Arena
``retrieval_arena/graph/links.py`` at
f67c53c44f90189f952b7886ec6de5ab3c96799c (both MIT).
"""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

from docspectra_capstone.artifacts import stable_id
from docspectra_capstone.contracts import (
    DocEdge,
    DocNode,
    EdgeType,
    IngestionWarning,
    NodeType,
    WarningCode,
)

from .markdown import LinkOccurrence, _warning

MARKDOWN_SUFFIXES = {".md", ".markdown"}
HTML_SUFFIXES = {".htm", ".html"}
LOCALE_RE = re.compile(r"^[a-z]{2}(?:-[a-z]{2})?$", re.IGNORECASE)
ORDER_PREFIX_RE = re.compile(r"^\d+(?:[.\-_ ]+)?")


def _normalized_path(raw_path: str, source_path: str) -> str | None:
    path = unquote(raw_path).replace("\\", "/")
    if not path:
        return source_path
    if path.startswith("/"):
        candidate = path.lstrip("/")
    else:
        candidate = posixpath.join(
            PurePosixPath(source_path).parent.as_posix(), path
        )
    normalized = posixpath.normpath(candidate)
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if normalized in {"", "."}:
        return source_path
    if normalized == ".." or normalized.startswith("../"):
        return None
    return normalized


def _candidate_paths(path: str) -> list[str]:
    suffix = PurePosixPath(path).suffix.lower()
    candidates = [path]
    if suffix in HTML_SUFFIXES:
        stem = path[: -len(suffix)]
        candidates.extend(
            [
                f"{stem}.md",
                f"{stem}.markdown",
                f"{stem}/index.md",
                f"{stem}/README.md",
            ]
        )
    elif suffix == "":
        candidates.extend(
            [
                f"{path}.md",
                f"{path}.markdown",
                f"{path}/index.md",
                f"{path}/README.md",
            ]
        )
    return list(dict.fromkeys(posixpath.normpath(item) for item in candidates))


def route_key(path: str) -> str:
    """Create a bounded static-site route key for Markdown paths."""

    normalized = unquote(urlsplit(path).path).replace("\\", "/").strip("/")
    parts = [part for part in normalized.split("/") if part]
    if parts and (
        parts[0].lower() in {"content", "docs"}
        or LOCALE_RE.fullmatch(parts[0])
    ):
        parts = parts[1:]
    cleaned: list[str] = []
    for part in parts:
        suffix = PurePosixPath(part).suffix.lower()
        if suffix in MARKDOWN_SUFFIXES | HTML_SUFFIXES:
            part = part[: -len(suffix)]
        part = ORDER_PREFIX_RE.sub("", part)
        if part.lower() in {"index", "readme"}:
            continue
        if part:
            cleaned.append(part.lower())
    return "/".join(cleaned)


def _is_external(raw_target: str) -> bool:
    parsed = urlsplit(raw_target)
    return bool(parsed.scheme or parsed.netloc or raw_target.startswith("//"))


def _section_target(
    page: DocNode,
    anchor: str | None,
    sections_by_page_slug: dict[tuple[str, str], list[DocNode]],
) -> tuple[str, bool]:
    if not anchor:
        return page.node_id, False
    slug = unquote(anchor).strip().lower()
    matching = sections_by_page_slug.get((page.path, slug), [])
    if len(matching) == 1:
        return matching[0].node_id, False
    return page.node_id, len(matching) > 1


def build_markdown_edges(
    *,
    corpus_id: str,
    pages: list[DocNode],
    sections: list[DocNode],
    occurrences: list[LinkOccurrence],
) -> tuple[list[DocEdge], list[IngestionWarning]]:
    """Resolve every authored Markdown link into one typed edge."""

    pages_by_path = {page.path: page for page in pages}
    route_pages: dict[str, list[DocNode]] = defaultdict(list)
    for page in pages:
        key = route_key(page.path)
        if key:
            route_pages[key].append(page)
    sections_by_page_slug: dict[tuple[str, str], list[DocNode]] = defaultdict(list)
    for section in sections:
        slug = section.metadata.get("slug")
        if isinstance(slug, str):
            sections_by_page_slug[(section.path, slug.lower())].append(section)

    edges: list[DocEdge] = []
    warnings: list[IngestionWarning] = []
    for occurrence in occurrences:
        raw = occurrence.raw_target
        if raw is None:
            edge_id = stable_id(
                "edge",
                {
                    "source_node_id": occurrence.source_node_id,
                    "edge_type": EdgeType.MARKDOWN_LINK.value,
                    "raw_target": None,
                    "source_line": occurrence.line,
                    "occurrence": occurrence.occurrence,
                    "resolution": "missing_reference",
                },
            )
            edges.append(
                DocEdge(
                    edge_id=edge_id,
                    corpus_id=corpus_id,
                    source_node_id=occurrence.source_node_id,
                    target_node_id=None,
                    edge_type=EdgeType.MARKDOWN_LINK,
                    source_path=occurrence.source_path,
                    target_path="",
                    raw_target=None,
                    resolved=False,
                    external=False,
                    metadata={
                        "source_line": occurrence.line,
                        "occurrence": occurrence.occurrence,
                        "reference_label": occurrence.reference_label,
                    },
                )
            )
            continue

        parsed = urlsplit(raw)
        anchor = unquote(parsed.fragment) or None
        if _is_external(raw):
            edges.append(
                DocEdge(
                    edge_id=stable_id(
                        "edge",
                        {
                            "source_node_id": occurrence.source_node_id,
                            "edge_type": EdgeType.MARKDOWN_LINK.value,
                            "raw_target": raw,
                            "source_line": occurrence.line,
                            "occurrence": occurrence.occurrence,
                            "resolution": "external",
                        },
                    ),
                    corpus_id=corpus_id,
                    source_node_id=occurrence.source_node_id,
                    target_node_id=None,
                    edge_type=EdgeType.MARKDOWN_LINK,
                    source_path=occurrence.source_path,
                    target_path=raw,
                    anchor=anchor,
                    raw_target=raw,
                    resolved=False,
                    external=True,
                    metadata={
                        "source_line": occurrence.line,
                        "occurrence": occurrence.occurrence,
                    },
                )
            )
            continue

        normalized = _normalized_path(parsed.path, occurrence.source_path)
        matched_page: DocNode | None = None
        ambiguous = False
        if normalized is not None:
            for candidate in _candidate_paths(normalized):
                matched_page = pages_by_path.get(candidate)
                if matched_page is not None:
                    break
            if matched_page is None:
                route_matches = route_pages.get(route_key(normalized), [])
                if len(route_matches) == 1:
                    matched_page = route_matches[0]
                elif len(route_matches) > 1:
                    ambiguous = True

        target_node_id: str | None = None
        if matched_page is not None:
            target_node_id, ambiguous_anchor = _section_target(
                matched_page, anchor, sections_by_page_slug
            )
            ambiguous = ambiguous or ambiguous_anchor
        resolved = matched_page is not None and not ambiguous
        if ambiguous:
            matched_page = None
            target_node_id = None

        target_path = normalized if normalized is not None else parsed.path
        resolution = (
            "resolved"
            if resolved
            else "ambiguous"
            if ambiguous
            else "unresolved"
        )
        edges.append(
            DocEdge(
                edge_id=stable_id(
                    "edge",
                    {
                        "source_node_id": occurrence.source_node_id,
                        "edge_type": EdgeType.MARKDOWN_LINK.value,
                        "raw_target": raw,
                        "source_line": occurrence.line,
                        "occurrence": occurrence.occurrence,
                        "resolution": resolution,
                    },
                ),
                corpus_id=corpus_id,
                source_node_id=occurrence.source_node_id,
                target_node_id=target_node_id,
                edge_type=EdgeType.MARKDOWN_LINK,
                source_path=occurrence.source_path,
                target_path=matched_page.path if matched_page else target_path,
                anchor=anchor,
                raw_target=raw,
                resolved=resolved,
                external=False,
                metadata={
                    "source_line": occurrence.line,
                    "occurrence": occurrence.occurrence,
                    "reference_label": occurrence.reference_label,
                },
            )
        )
        if not resolved:
            code = (
                WarningCode.AMBIGUOUS_LINK
                if ambiguous
                else WarningCode.UNRESOLVED_LINK
            )
            warnings.append(
                _warning(
                    corpus_id=corpus_id,
                    path=occurrence.source_path,
                    line=occurrence.line,
                    code=code,
                    message=(
                        "internal Markdown link is ambiguous"
                        if ambiguous
                        else "internal Markdown link could not be resolved"
                    ),
                    raw_value=raw,
                    occurrence=occurrence.occurrence,
                )
            )
    return edges, warnings


def build_hierarchy_edges(
    *, corpus_id: str, sections: list[DocNode]
) -> list[DocEdge]:
    """Create parent-to-child hierarchy edges for every section."""

    edges: list[DocEdge] = []
    for section in sections:
        assert section.parent_node_id is not None
        edges.append(
            DocEdge(
                edge_id=stable_id(
                    "edge",
                    {
                        "source_node_id": section.parent_node_id,
                        "target_node_id": section.node_id,
                        "edge_type": EdgeType.HIERARCHY.value,
                    },
                ),
                corpus_id=corpus_id,
                source_node_id=section.parent_node_id,
                target_node_id=section.node_id,
                edge_type=EdgeType.HIERARCHY,
                source_path=section.path,
                target_path=section.path,
                resolved=True,
                external=False,
                metadata={
                    "target_line": section.metadata.get("start_line"),
                },
            )
        )
    return edges
