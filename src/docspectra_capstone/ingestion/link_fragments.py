"""S050: fragment (anchor) resolution for one Markdown page, beside ``links.py``.

``_section_target`` returns the page node when a fragment matches nothing, so
an edge's ``resolved`` flag cannot establish that its fragment reaches a
heading (spec §4). This helper answers that question for the v2 preparer and
the ``trigger_repair`` stage from the page text alone: the supported anchors
are the ingested heading slugs (``heading_slug`` over ATX headings outside
fences, the same rule ``parse_markdown_page`` applies) and explicit HTML
anchors (``<a id="...">`` / ``<a name="...">``). A ``{#custom}`` attribute on
a heading is a convention the ingester strips and never indexes; a fragment
that names one is ``anchor_convention_unsupported``. Historical ingestion
metrics do not read this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import unquote

from .markdown import ATX_HEADING_RE, _fenced_lines, _front_matter, heading_slug

HTML_ANCHOR_RE = re.compile(r"<a\b[^>]*\b(?:id|name)\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
HEADING_ID_ATTRIBUTE_RE = re.compile(r"\{#([^}\s]+)\}\s*$")

FRAGMENT_MATCHED = "matched"
FRAGMENT_MISSING = "missing"
FRAGMENT_AMBIGUOUS = "ambiguous"
FRAGMENT_CONVENTION_UNSUPPORTED = "convention_unsupported"


@dataclass(frozen=True)
class PageAnchors:
    """The anchors one page supports: heading slugs (with counts) and explicit ids."""

    heading_slugs: dict[str, int]
    explicit_ids: frozenset[str]
    heading_attribute_ids: frozenset[str]

    def supports(self, slug: str) -> bool:
        return self.heading_slugs.get(slug, 0) == 1 or slug in self.explicit_ids


@dataclass(frozen=True)
class FragmentResolution:
    status: str
    slug: str
    candidates: tuple[str, ...] = ()

    @property
    def repair_slug(self) -> str | None:
        return self.candidates[0] if self.status == FRAGMENT_MISSING and len(self.candidates) == 1 else None


def page_anchors(text: str, *, corpus_id: str = "corpus", path: str = "page.md") -> PageAnchors:
    """Collect the supported anchors of ``text`` (LF- or CRLF-terminated Markdown)."""

    lines = text.splitlines()
    ignored, _front, _warnings = _front_matter(lines, corpus_id=corpus_id, path=path)
    fenced = _fenced_lines(lines, ignored)
    slugs: dict[str, int] = {}
    explicit: set[str] = set()
    attributes: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if number in ignored or number in fenced:
            continue
        heading = ATX_HEADING_RE.match(line)
        if heading:
            title = heading.group(2)
            attribute = HEADING_ID_ATTRIBUTE_RE.search(title)
            if attribute:
                attributes.add(attribute.group(1).strip().lower())
            slug = heading_slug(title)
            slugs[slug] = slugs.get(slug, 0) + 1
        for match in HTML_ANCHOR_RE.finditer(line):
            explicit.add(match.group(1).strip().lower())
    return PageAnchors(heading_slugs=slugs, explicit_ids=frozenset(explicit),
                       heading_attribute_ids=frozenset(attributes))


def normalize_fragment(fragment: str) -> str:
    return unquote(fragment or "").strip().lstrip("#").lower()


def resolve_fragment(anchors: PageAnchors, fragment: str) -> FragmentResolution:
    """Resolve one fragment against a page's anchors.

    ``matched``: exactly one heading carries the slug, or an explicit id
    names it. ``ambiguous``: several headings share the slug (the edge the
    ingester also marks ambiguous). ``convention_unsupported``: the fragment
    names a ``{#id}`` heading attribute the ingester does not index.
    ``missing``: nothing matches; ``candidates`` lists the near slugs (the
    fragment re-slugged, or a heading slug that starts with the fragment or
    that the fragment starts with) -- one candidate is a repair, several are
    ``anchor_ambiguous``, none is ``anchor_target_unsupported``.
    """

    slug = normalize_fragment(fragment)
    if not slug:
        return FragmentResolution(FRAGMENT_MATCHED, slug)
    count = anchors.heading_slugs.get(slug, 0)
    if count == 1 or slug in anchors.explicit_ids:
        return FragmentResolution(FRAGMENT_MATCHED, slug)
    if count > 1:
        return FragmentResolution(FRAGMENT_AMBIGUOUS, slug)
    if slug in anchors.heading_attribute_ids:
        return FragmentResolution(FRAGMENT_CONVENTION_UNSUPPORTED, slug)
    reslugged = heading_slug(slug)
    near: list[str] = []
    for candidate, occurrences in anchors.heading_slugs.items():
        if occurrences != 1:
            continue
        if candidate == reslugged or candidate.startswith(slug) or slug.startswith(candidate):
            near.append(candidate)
    return FragmentResolution(FRAGMENT_MISSING, slug, tuple(sorted(near)))
