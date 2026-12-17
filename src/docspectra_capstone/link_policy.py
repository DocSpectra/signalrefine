"""Named link policies (S038, EXP-4): ``mention_inline_v1``.

Links can be added for similar, related and unrelated goals, so every
experiment that adds links declares which policy it runs as four fixed
choices -- ``target_rule`` (which pages deserve an inbound link),
``source_rule`` (which page the link goes into), ``placement`` (where in
the source, with what anchor) and ``ordering`` (which pairs spend the
budget first) -- and every artifact of a link arm carries the policy name.

``mention_inline_v1`` is the reading-flow repair: a page's *names* are its
H1 title and its file-stem phrase (kept when >= 2 words, >= 8 characters and
unique in the corpus); ``(S, P)`` is a pair when a name of P occurs as a
whole word in S's prose -- outside fenced code, headings, inline code and
existing links -- and S does not already link P under RA's link grammar;
the first such occurrence, as written, becomes the anchor of an inline
``[mention](href)``; pairs are ordered by mention count, then source path,
then target path, and the first ``cap`` are the plan. The plan is a pure
function of the start snapshot: corpus text and the ingestion's link graph
only -- no support id, question or answer enters it, and a run given both a
link policy and oracle targets is refused (``link-policy-oracle-forbidden``).

The selection stage (``selection.engine.run_selection``) replaces the
structural lane's ranked candidate list with the plan's pairs when given a
plan; without one every run path is unchanged.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from docspectra_capstone.artifacts import sha256_json
from docspectra_capstone.authoring.edit_constructor import (
    CODE_SPAN_RE,
    EditTargetError,
    FENCE_RE,
    HEADING_RE,
    INLINE_LINK_SPAN_RE,
    REFERENCE_LINK_SPAN_RE,
    find_mention,
    linked_targets,
)

LINK_POLICY_NAME = "mention_inline_v1"
LINK_POLICY_BLOCK = {
    "policy": LINK_POLICY_NAME,
    "target_rule": "mentioned_unlinked",
    "source_rule": "mention_site",
    "placement": "inline_at_mention",
    "ordering": "mention_count",
    "cap": 60,
}
LINK_POLICY_LABEL = {"link_policy": LINK_POLICY_NAME}
PLAN_RECORD_FILE = "link_pair_plan.v1.json"
PLAN_RECORD_SCHEMA = "docspectra.link_pair_plan.v1"
MIN_NAME_WORDS = 2
MIN_NAME_CHARS = 8
# S029 review of S038, FIX-1: two single-line edits on one page apply only when
# their unified-diff contexts (3 lines each side) do not touch; a later-ranked
# pair whose anchor lies within this distance of a kept pair's anchor on the
# same page is skipped (`context_collision`) so every planned pair can apply.
HUNK_CONTEXT_LINES = 3
# S029 review of S038, BLOCKER-1: the target page's title and first prose
# paragraph travel with the pair (corpus text only) so the model arms judge the
# reference against the page itself, not its path alone.
TARGET_EXCERPT_CHARS = 400
ROOT_DOCUMENT = "index.md"
# The alternative policy the S038 record defines and does not run.
HUB_TOC_POLICY_NAME = "hub_toc_v1"


class LinkPolicyError(ValueError):
    pass


@dataclass(frozen=True)
class LinkPolicy:
    """The validated ``link_policy`` block of an experiment configuration."""

    block: Mapping[str, object]

    @property
    def name(self) -> str:
        return str(self.block["policy"])

    @property
    def cap(self) -> int:
        return int(self.block["cap"])

    @property
    def identity(self) -> dict:
        return {**LINK_POLICY_LABEL, "link_policy_block": dict(self.block)}


def validate_link_policy_block(block) -> LinkPolicy:
    """Exactly the fixed ``mention_inline_v1`` block, nothing else admitted."""
    if type(block) is not dict or block != LINK_POLICY_BLOCK:
        raise LinkPolicyError("link-policy-block")
    return LinkPolicy(block=dict(block))


# --- page names -------------------------------------------------------------

_MARKS_RE = re.compile(r"[`*_\[\]()]")
_H1_RE = re.compile(r"^#[ \t]+(.+?)[ \t]*$")


def h1_title(text: str) -> str | None:
    """The first ATX level-1 heading outside fences, Markdown marks stripped."""
    fence: str | None = None
    for raw in text.splitlines():
        line = raw.rstrip("\r\n")
        fence_match = FENCE_RE.match(line.lstrip())
        if fence_match:
            marker = fence_match.group(1)
            fence = marker if fence is None else (None if marker == fence else fence)
            continue
        if fence is not None:
            continue
        match = _H1_RE.match(line)
        if match:
            title = _MARKS_RE.sub("", match.group(1))
            return " ".join(title.split()) or None
    return None


def stem_phrase(path: str) -> str:
    stem = posixpath.splitext(posixpath.basename(path))[0]
    return " ".join(re.split(r"[-_]+", stem)).strip()


def page_names(path: str, text: str) -> set[str]:
    """The lower-cased names of one page that pass the specificity guard."""
    names = set()
    title = h1_title(text)
    if title:
        names.add(" ".join(title.lower().split()))
    names.add(" ".join(stem_phrase(path).lower().split()))
    return {name for name in names
            if len(name.split()) >= MIN_NAME_WORDS and len(name) >= MIN_NAME_CHARS}


def corpus_names(documents: Mapping[str, str]) -> dict[str, str]:
    """``name -> path`` for every name that belongs to exactly one page."""
    owners: dict[str, list[str]] = {}
    for path in sorted(documents):
        for name in page_names(path, documents[path]):
            owners.setdefault(name, []).append(path)
    return {name: paths[0] for name, paths in owners.items() if len(paths) == 1}


# --- prose lines and mentions ------------------------------------------------

def prose_lines(text: str) -> list[tuple[int, str]]:
    """``(line_number, line)`` for every line outside fences that is not a heading."""
    out: list[tuple[int, str]] = []
    fence: str | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip("\r\n")
        fence_match = FENCE_RE.match(line.lstrip())
        if fence_match:
            marker = fence_match.group(1)
            fence = marker if fence is None else (None if marker == fence else fence)
            continue
        if fence is not None or HEADING_RE.match(line):
            continue
        out.append((number, line))
    return out


def _unprotected(line: str) -> str:
    """The line with code spans, inline links and reference links blanked out."""
    blank = lambda m: " " * (m.end() - m.start())  # noqa: E731
    line = CODE_SPAN_RE.sub(blank, line)
    line = INLINE_LINK_SPAN_RE.sub(blank, line)
    return REFERENCE_LINK_SPAN_RE.sub(blank, line)


def _name_pattern(name: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])")


def mention_count(lines: Iterable[tuple[int, str]], name: str) -> int:
    pattern = _name_pattern(name)
    return sum(len(pattern.findall(_unprotected(line).lower())) for _, line in lines)


def target_excerpt(text: str) -> str:
    """The target page's first prose paragraph (outside fences and headings), capped."""
    paragraph: list[str] = []
    for _, line in prose_lines(text):
        if line.strip():
            paragraph.append(line.strip())
        elif paragraph:
            break
    excerpt = " ".join(paragraph)
    return excerpt[:TARGET_EXCERPT_CHARS].rstrip() if excerpt else ""


def first_anchor(lines: Iterable[tuple[int, str]], name: str) -> tuple[int, str] | None:
    """The first unprotected whole-word occurrence: ``(line_number, text as written)``."""
    for number, line in lines:
        try:
            span = find_mention(line, name)
        except EditTargetError:  # every occurrence on this line is protected
            continue
        if span is not None:
            return number, line[span[0]:span[1]]
    return None


# --- the link graph ------------------------------------------------------------

def reachable_from_root(graph_snapshot: Mapping[str, object], root: str = ROOT_DOCUMENT) -> set[str]:
    """Paths reachable from the root document by directed edges of the ingestion graph."""
    path_of = {entry["target_id"]: entry["path"] for entry in graph_snapshot["page_targets"]}  # type: ignore[index]
    root_ids = [node for node, path in path_of.items() if path == root]
    if not root_ids:
        return set()
    out: dict[str, list[str]] = {}
    for edge in graph_snapshot["edges"]:  # type: ignore[union-attr]
        out.setdefault(edge["source_page_node_id"], []).append(edge["target_page_node_id"])  # type: ignore[index]
    seen = {root_ids[0]}
    queue = deque(root_ids[:1])
    while queue:
        node = queue.popleft()
        for target in out.get(node, ()):
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return {path_of[node] for node in seen if node in path_of}


# --- the plan --------------------------------------------------------------------

@dataclass(frozen=True)
class LinkPair:
    source: str
    target: str
    name: str
    mention_count: int
    anchor_line: int
    anchor_text: str
    href: str
    target_title: str = ""
    target_excerpt: str = ""

    def record(self, rank: int, reachable: set[str] | None) -> dict:
        return {"rank": rank, "source": self.source, "target": self.target, "name": self.name,
                "mention_count": self.mention_count, "anchor_line": self.anchor_line,
                "anchor_text": self.anchor_text, "href": self.href,
                "target_title": self.target_title, "target_excerpt": self.target_excerpt,
                "target_reachable_from_root": (self.target in reachable) if reachable is not None else None}


def _href(source: str, target: str) -> str:
    source_dir = posixpath.dirname(source)
    return posixpath.relpath(target, source_dir) if source_dir else target


def detect_pairs(documents: Mapping[str, str]) -> list[LinkPair]:
    """Every ``(S, P)`` of ``mention_inline_v1`` over the corpus, in plan order."""
    names = corpus_names(documents)
    by_target: dict[str, list[str]] = {}
    for name, path in names.items():
        by_target.setdefault(path, []).append(name)
    corpus_has = documents.__contains__
    pairs: list[LinkPair] = []
    for source in sorted(documents):
        text = documents[source]
        lines = prose_lines(text)
        if not lines:
            continue
        lowered = _unprotected("\n".join(line for _, line in lines)).lower()
        linked = linked_targets(source, text, corpus_has)
        for target in sorted(by_target):
            if target == source or target in linked:
                continue
            best: tuple[int, str] | None = None
            for name in sorted(by_target[target]):
                if name not in lowered:
                    continue
                count = mention_count(lines, name)
                if count and (best is None or count > best[0]):
                    best = (count, name)
            if best is None:
                continue
            anchor = first_anchor(lines, best[1])
            if anchor is None:
                continue
            pairs.append(LinkPair(source=source, target=target, name=best[1], mention_count=best[0],
                                  anchor_line=anchor[0], anchor_text=anchor[1], href=_href(source, target),
                                  target_title=h1_title(documents[target]) or "",
                                  target_excerpt=target_excerpt(documents[target])))
    pairs.sort(key=lambda pair: (-pair.mention_count, pair.source, pair.target))
    return pairs


def plan_pairs(pairs: Sequence[LinkPair], cap: int) -> tuple[list[LinkPair], list[dict]]:
    """The first ``cap`` pairs whose anchors do not collide; the skipped collisions with their rank."""
    kept: list[LinkPair] = []
    skipped: list[dict] = []
    anchors: dict[str, list[tuple[int, int]]] = {}
    for rank, pair in enumerate(pairs, start=1):
        if len(kept) >= cap:
            break
        collision = next((kept_rank for line, kept_rank in anchors.get(pair.source, [])
                          if abs(line - pair.anchor_line) <= HUNK_CONTEXT_LINES), None)
        if collision is not None:
            skipped.append({"rank": rank, "source": pair.source, "target": pair.target, "anchor_line": pair.anchor_line,
                            "reason": "context_collision", "collides_with_rank": collision})
            continue
        kept.append(pair)
        anchors.setdefault(pair.source, []).append((pair.anchor_line, len(kept)))
    return kept, skipped


@dataclass(frozen=True)
class LinkPairPlan:
    policy: LinkPolicy
    pairs: tuple[LinkPair, ...]
    all_pairs: int
    reachable: frozenset[str] | None
    document_count: int
    skipped: tuple[dict, ...] = ()

    def record(self) -> dict:
        reachable = set(self.reachable) if self.reachable is not None else None
        rows = [pair.record(rank, reachable) for rank, pair in enumerate(self.pairs, start=1)]
        body = {"schema_version": PLAN_RECORD_SCHEMA, **self.policy.identity,
                "document_count": self.document_count, "pairs_detected": self.all_pairs,
                "pairs_planned": len(rows), "cap": self.policy.cap,
                "sources_distinct": len({row["source"] for row in rows}),
                "targets_distinct": len({row["target"] for row in rows}),
                "targets_unreachable_from_root": (sum(1 for row in rows if row["target_reachable_from_root"] is False)
                                                  if reachable is not None else None),
                "reachable_from_root": len(reachable) if reachable is not None else None,
                "hunk_context_lines": HUNK_CONTEXT_LINES, "context_collisions_skipped": list(self.skipped),
                "pairs": rows}
        return {**body, "plan_hash": sha256_json(body)}


def build_link_pair_plan(documents: Mapping[str, str], policy: LinkPolicy,
                         graph_snapshot: Mapping[str, object] | None = None) -> LinkPairPlan:
    """The plan for one start snapshot; byte-identical for identical inputs."""
    pairs = detect_pairs(documents)
    kept, skipped = plan_pairs(pairs, policy.cap)
    reachable = frozenset(reachable_from_root(graph_snapshot)) if graph_snapshot is not None else None
    return LinkPairPlan(policy=policy, pairs=tuple(kept), all_pairs=len(pairs),
                        reachable=reachable, document_count=len(documents), skipped=tuple(skipped))


def read_documents(docs_root: Path, paths: Iterable[str]) -> dict[str, str]:
    """The Markdown text of the ingested pages, keyed by corpus-relative path."""
    documents: dict[str, str] = {}
    root = Path(docs_root)
    for relative in sorted(set(paths)):
        file = root / relative
        if file.is_file():
            documents[relative] = file.read_text(encoding="utf-8", errors="replace")
    return documents


def ingested_page_paths(ingestion_dir: Path) -> list[str]:
    paths = []
    with (Path(ingestion_dir) / "doc_nodes.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            node = json.loads(line)
            if node.get("node_type") == "page" and node.get("path"):
                paths.append(str(node["path"]))
    return sorted(set(paths))


def load_graph_snapshot(metrics_dir: Path) -> dict:
    return json.loads((Path(metrics_dir) / "graph_snapshot.json").read_bytes())
