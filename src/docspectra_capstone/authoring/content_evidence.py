"""S051a: the unit-scoped content-evidence search of ``specify_unit_v1`` (Measurement 2's rule, run by the preparer).

Measurement 2 (``s051_measurements.measure_evidence_reach``, S051 record §5)
established the evidence class of the vague units on VS Code as
``documentation_cross_reference``: what another tracked file of the same
documentation says about the unit's own identifiers, code spans, numeric
literals and capitalised terms. The preparer runs the same search per
candidate, with zero model calls: the unit's content tokens (the same
extraction as the measurement), every class under the document-frequency
cap ``max(1, floor(0.05 x pages))`` computed once per slot over the
ingestion's pages, matched line by line over every tracked file outside the
editorial globs and the unit's own page, at most 20 excerpts in path order,
each excerpt at most 200 characters as the measurement stores it. From the
kept excerpts six are chosen greedily (the excerpt adding the most
not-yet-covered kept tokens, the earliest path on ties, until six or no
gain); the chosen records keep path order. The researcher never runs this
search; it is the preparer's product evidence.
"""

from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

DF_CAP = 0.05
MAX_EXCERPTS_PER_UNIT = 20
CHOSEN_EXCERPTS_MAX = 6
EXCERPT_MAX_CHARS = 200
NUMERIC_UNITS = ("ms", "s", "KB", "MB", "px", "%")
PATH_CLASSES = (("docs/", "docs"), ("api/", "api"), ("release-notes/", "release_notes"), ("blogs/", "blogs"))
DOCUMENTATION_CLASSES = {"docs", "api", "release_notes", "blogs"}

_CAMEL = re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]+)+\b")
_SNAKE = re.compile(r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b")
_DOTTED = re.compile(r"\b[a-z][A-Za-z0-9]*(?:\.[a-z][A-Za-z0-9]*)+\b")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_NUMERIC = re.compile(r"\b\d+(?:\.\d+)?\s?(?:" + "|".join(re.escape(unit) for unit in NUMERIC_UNITS) + r")(?![A-Za-z])")
_CAPITALISED = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_SENTENCE_START = re.compile(r"(?:^|[.!?]\s+)([A-Z][a-z]+)")
# The constructors' widened literal rule: a bare number added by a replacement is a content token too.
_BARE_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)")


@dataclass(frozen=True)
class ContentToken:
    text: str
    token_class: str


def content_tokens(text: str) -> list[ContentToken]:
    """The unit's content tokens by class (identifiers, code spans, numeric literals with a unit, capitalised terms)."""
    found: dict[str, ContentToken] = {}
    for match in _CODE_SPAN.finditer(text):
        span = match.group(1).strip()
        if span and len(span) <= 80:
            found.setdefault(span, ContentToken(span, "code_span"))
    stripped = _CODE_SPAN.sub(" ", text)
    # longer identifier forms first; a matched span is blanked so ``editor.fontSize`` does not also yield ``fontSize``
    for pattern, label in ((_DOTTED, "identifier"), (_CAMEL, "identifier"), (_SNAKE, "identifier")):
        for match in pattern.finditer(stripped):
            found.setdefault(match.group(0), ContentToken(match.group(0), label))
        stripped = pattern.sub(lambda m: " " * len(m.group(0)), stripped)
    for match in _NUMERIC.finditer(stripped):
        found.setdefault(match.group(0), ContentToken(match.group(0), "numeric_literal"))
    starts = {m.group(1) for m in _SENTENCE_START.finditer(stripped)}
    for match in _CAPITALISED.finditer(stripped):
        term = match.group(0)
        if term in starts or len(term) < 3:
            continue
        found.setdefault(term, ContentToken(term, "capitalised_term"))
    return sorted(found.values(), key=lambda item: item.text)


def literal_tokens(text: str) -> list[ContentToken]:
    """The constructors' literal rule: identifiers, code spans, unit-bearing literals and bare numbers (no capitalised terms)."""
    tokens = [token for token in content_tokens(text) if token.token_class != "capitalised_term"]
    seen = {token.text for token in tokens}
    stripped = _CODE_SPAN.sub(" ", text)
    for match in _BARE_NUMBER.finditer(stripped):
        if match.group(0) not in seen:
            seen.add(match.group(0))
            tokens.append(ContentToken(match.group(0), "numeric_literal"))
    return sorted(tokens, key=lambda item: item.text)


def token_pattern(tokens: Iterable[str]) -> re.Pattern[str] | None:
    ordered = sorted({token for token in tokens if token}, key=lambda item: (-len(item), item))
    if not ordered:
        return None
    return re.compile(r"(?<![A-Za-z0-9_.])(?:" + "|".join(re.escape(token) for token in ordered) + r")(?![A-Za-z0-9_])")


def ordered_token_sequence(text: str, tokens: Iterable[str]) -> list[str]:
    """The occurrences of ``tokens`` in ``text`` in order (longest match first, non-overlapping)."""
    pattern = token_pattern(tokens)
    return pattern.findall(text) if pattern is not None else []


def token_occurs(token: str, text: str) -> bool:
    pattern = token_pattern([token])
    return pattern is not None and pattern.search(text) is not None


def path_class(path: str) -> str:
    for prefix, label in PATH_CLASSES:
        if path.startswith(prefix):
            return label
    return "build_ci"


def matches_glob(path: str, globs: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(path, glob) or (glob.endswith("/**") and path.startswith(glob[:-2])) for glob in globs)


def tracked_files(ingestion_dir: Path, source_root: Path) -> list[str]:
    """The pinned source's tracked files: the ingestion's source identity inventory, else the tree without .git."""
    identity_path = Path(ingestion_dir) / "source_identity.json"
    if identity_path.is_file():
        identity = json.loads(identity_path.read_bytes())
        inventory = identity.get("prepared_worktree_inventory") or identity.get("translated_inventory") or []
        return sorted(entry["path"] for entry in inventory if entry.get("entry_type") == "blob")
    root = Path(source_root)
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*")
                  if path.is_file() and ".git" not in path.relative_to(root).parts)


def ingestion_pages(ingestion_dir: Path) -> list[str]:
    """The page paths of one ingestion (``doc_nodes.jsonl`` page nodes)."""
    pages: set[str] = set()
    for line in (Path(ingestion_dir) / "doc_nodes.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("node_type") == "page":
                pages.add(record["path"])
    return sorted(pages)


@dataclass(frozen=True)
class Excerpt:
    path: str
    line: int
    text: str
    tokens: tuple[str, ...]


@dataclass
class ContentEvidenceSearch:
    """Measurement 2's search bound to one slot: the pages, the searchable files and the caches."""

    source_root: Path
    page_paths: list[str]
    searchable: list[str]
    df_cap_pages: int
    _texts: dict[str, list[str] | None] = field(default_factory=dict)
    _df: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(cls, *, source_root: Path, ingestion_dir: Path, editorial_globs: Iterable[str] | None,
              tracked: list[str] | None = None, df_cap: float = DF_CAP) -> "ContentEvidenceSearch":
        pages = ingestion_pages(ingestion_dir)
        files = tracked if tracked is not None else tracked_files(ingestion_dir, source_root)
        globs = tuple(editorial_globs or ())
        searchable = [path for path in files if not matches_glob(path, globs)]
        return cls(source_root=Path(source_root), page_paths=pages, searchable=searchable,
                   df_cap_pages=max(1, int(df_cap * len(pages))))

    def lines_of(self, path: str) -> list[str] | None:
        if path not in self._texts:
            try:
                self._texts[path] = (self.source_root / path).read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError, ValueError):
                self._texts[path] = None
        return self._texts[path]

    def document_frequency(self, token: str) -> int:
        """The number of corpus pages whose whole text carries ``token`` (cached per token)."""
        if token not in self._df:
            pattern = token_pattern([token])
            count = 0
            if pattern is not None:
                for path in self.page_paths:
                    lines = self.lines_of(path)
                    if lines is not None and any(pattern.search(line) for line in lines):
                        count += 1
            self._df[token] = count
        return self._df[token]

    def kept_tokens(self, unit_text: str) -> tuple[list[ContentToken], list[str]]:
        """The unit's tokens under the document-frequency cap, and the tokens the cap dropped."""
        tokens = content_tokens(unit_text)
        kept = [token for token in tokens if self.document_frequency(token.text) <= self.df_cap_pages]
        dropped = [token.text for token in tokens if self.document_frequency(token.text) > self.df_cap_pages]
        return kept, dropped

    def excerpts_for(self, unit_text: str, *, own_path: str, max_excerpts: int = MAX_EXCERPTS_PER_UNIT
                     ) -> tuple[list[Excerpt], list[str], list[str]]:
        """At most ``max_excerpts`` matching lines in path order, the kept tokens and the dropped ones."""
        kept, dropped = self.kept_tokens(unit_text)
        pattern = token_pattern(token.text for token in kept)
        found: list[Excerpt] = []
        if pattern is None:
            return found, [token.text for token in kept], dropped
        for path in self.searchable:
            if path == own_path:
                continue
            lines = self.lines_of(path)
            if lines is None:
                continue
            for number, line in enumerate(lines, start=1):
                matched = sorted(set(pattern.findall(line)))
                if matched:
                    found.append(Excerpt(path, number, line.strip()[:EXCERPT_MAX_CHARS], tuple(matched)))
                    if len(found) >= max_excerpts:
                        return found, [token.text for token in kept], dropped
        return found, [token.text for token in kept], dropped


def choose_excerpts(excerpts: list[Excerpt], *, limit: int = CHOSEN_EXCERPTS_MAX) -> list[Excerpt]:
    """Greedy cover: repeatedly the excerpt adding the most uncovered tokens (earliest path on ties); path order."""
    covered: set[str] = set()
    chosen: list[Excerpt] = []
    remaining = list(excerpts)
    while remaining and len(chosen) < limit:
        best, best_gain = None, 0
        for item in remaining:
            gain = len(set(item.tokens) - covered)
            if gain > best_gain:
                best, best_gain = item, gain
        if best is None:
            break
        chosen.append(best)
        covered |= set(best.tokens)
        remaining.remove(best)
    return sorted(chosen, key=lambda item: (item.path, item.line))
