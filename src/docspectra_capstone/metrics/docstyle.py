"""The DocEng 2026 metric families as measurements (S051, family ``docstyle``).

The paper ("Operational Runbooks as Living Documents", D'Antonio, Xie, Guo,
DOI 10.1145/3820755.3821485) defines 39 metrics as monitoring signals. This
family computes, per paragraph / list-item text unit and as zero-safe
aggregates per section and page, the Tier-1 subset that needs no trained
model:

* ``vagueness_count`` / ``vagueness_density`` and ``constraint_count`` /
  ``constraint_density`` -- the paper's Appendix B definitions (occurrences
  per 1 000 words) over the catalogs transcribed verbatim from Appendix B
  (``catalogs/docstyle_vagueness_v1.json``, ``docstyle_constraint_v1.json``);
* ``pronoun_count_lexical`` / ``pronoun_density_lexical`` -- a closed
  pronoun list with a following-word heuristic for the demonstratives, a
  declared approximation of the paper's POS-tagged ``pronoun_density``
  (per 1 000 ``regex_v1`` words where the paper's is per 1 000 spaCy tokens);
* ``imperative_sentence_count`` / ``imperative_ratio_lexical`` -- sentences
  whose first word is one of a hand-authored list of documentation verbs,
  **per sentence**; a different denominator from the paper's per-verb
  ``imperative_verb_ratio`` and never reported under that name;
* ``list_item_count``, ``code_fence_count`` -- the paper's Markdown
  structure metrics;
* ``word_count``, ``sentence_count``, ``type_token_ratio_lexical``,
  ``avg_sentence_len_lexical`` -- the ``regex_v1`` tokenizer's approximations
  of the paper's spaCy-tokenized Text Volume / Basic NLP metrics.

Every record carries ``tokenizer: regex_v1``, its ``source_basis``
(``paper_appendix_b`` / ``approximation`` / ``engineering``) and the paper's
DOI in ``metadata.source``. The family is emitted only when a metric
configuration enables it (``enabled_families`` naming ``docstyle``); no
historical configuration does, so no historical ``metrics.jsonl`` changes.
Tier 2 (``entity_density``, POS ``imperative_verb_ratio`` and
``pronoun_density``) needs spaCy in the capsule and is a named follow-up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from docspectra_capstone.contracts import DocNode, MetricRecord, NodeType, TextUnit, TextUnitType
from docspectra_capstone.contracts.core import MetricFamily, MetricValueType, TargetType
from docspectra_capstone.metrics.docstyle_catalogs import (
    DOCSTYLE_CATALOG_FILES,
    DocstyleCatalog,
    DocstyleCatalogs,
    load_docstyle_catalog,
    load_docstyle_catalogs,
)
from docspectra_capstone.metrics.provenance import document_target_provenance
from docspectra_capstone.metrics.text_metrics import (
    SENTENCE_PATTERN,
    WORD_PATTERN,
    EffectiveMetricConfiguration,
    _make_record,
    _visible_text,
)

__all__ = [
    "DOCSTYLE_CATALOG_FILES", "DOCSTYLE_EVALUATOR_VERSION", "DOCSTYLE_METRICS", "DOCSTYLE_SOURCE_BASIS",
    "DocstyleCatalog", "DocstyleCatalogs", "DocstyleMatchers", "DocstyleMeasurement", "count_markers",
    "count_pronouns", "docstyle_values", "evaluate_docstyle_metrics", "load_docstyle_catalog",
    "load_docstyle_catalogs", "measure_unit",
]

DOCSTYLE_EVALUATOR_VERSION = "docstyle-metrics-v1"
DOCSTYLE_TOKENIZER = "regex_v1"
PAPER_DOI = "10.1145/3820755.3821485"
SOURCE_BASIS_PAPER = "paper_appendix_b"
SOURCE_BASIS_APPROXIMATION = "approximation"
SOURCE_BASIS_ENGINEERING = "engineering"

DOCSTYLE_METRICS = (
    "word_count",
    "sentence_count",
    "vagueness_count",
    "vagueness_density",
    "constraint_count",
    "constraint_density",
    "pronoun_count_lexical",
    "pronoun_density_lexical",
    "imperative_sentence_count",
    "imperative_ratio_lexical",
    "list_item_count",
    "code_fence_count",
    "type_token_ratio_lexical",
    "avg_sentence_len_lexical",
)
DOCSTYLE_SOURCE_BASIS = {
    "word_count": SOURCE_BASIS_APPROXIMATION,
    "sentence_count": SOURCE_BASIS_APPROXIMATION,
    "vagueness_count": SOURCE_BASIS_PAPER,
    "vagueness_density": SOURCE_BASIS_PAPER,
    "constraint_count": SOURCE_BASIS_PAPER,
    "constraint_density": SOURCE_BASIS_PAPER,
    "pronoun_count_lexical": SOURCE_BASIS_APPROXIMATION,
    "pronoun_density_lexical": SOURCE_BASIS_APPROXIMATION,
    "imperative_sentence_count": SOURCE_BASIS_ENGINEERING,
    "imperative_ratio_lexical": SOURCE_BASIS_ENGINEERING,
    "list_item_count": SOURCE_BASIS_PAPER,
    "code_fence_count": SOURCE_BASIS_PAPER,
    "type_token_ratio_lexical": SOURCE_BASIS_APPROXIMATION,
    "avg_sentence_len_lexical": SOURCE_BASIS_APPROXIMATION,
}
# The paper metric each approximation stands in for (reported beside it, never under its name).
DOCSTYLE_PAPER_COUNTERPART = {
    "word_count": "word_count", "sentence_count": "sentence_count_basic",
    "vagueness_count": "vagueness_density", "vagueness_density": "vagueness_density",
    "constraint_count": "constraint_density", "constraint_density": "constraint_density",
    "pronoun_count_lexical": "pronoun_count", "pronoun_density_lexical": "pronoun_density",
    "imperative_sentence_count": "imperative_verb_ratio", "imperative_ratio_lexical": "imperative_verb_ratio",
    "list_item_count": "list_item_count", "code_fence_count": "code_fence_count",
    "type_token_ratio_lexical": "type_token_ratio", "avg_sentence_len_lexical": "avg_sentence_len_tokens",
}
# The pronouns the following-word heuristic applies to (determiner readings excluded).
HEURISTIC_PRONOUNS = frozenset({"this", "that", "these", "those", "one"})
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'"})
_LEADING_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


@dataclass(frozen=True)
class DocstyleMeasurement:
    word_count: int
    sentence_count: int
    vagueness_count: int
    constraint_count: int
    pronoun_count: int
    imperative_sentence_count: int
    list_item_count: int
    code_fence_count: int
    word_types: frozenset[str]


def _marker_pattern(entries: tuple[str, ...]) -> re.Pattern[str]:
    """Longest-match-first, non-overlapping, word-boundary alternation over normalized text."""
    ordered = sorted(entries, key=lambda item: (-len(item), item))
    alternatives = "|".join(r"\s+".join(re.escape(piece) for piece in entry.split()) for entry in ordered)
    return re.compile(r"(?<![a-z0-9_'])(?:" + alternatives + r")(?![a-z0-9_'])")


def _normalized_text(text: str) -> str:
    return " ".join(_visible_text(text).translate(_APOSTROPHES).casefold().split())


def count_markers(text: str, pattern: re.Pattern[str]) -> int:
    """Occurrences of a catalog in ``text`` (the matching rule of the catalog metadata)."""
    return len(pattern.findall(_normalized_text(text)))


def _sentences(visible: str) -> list[str]:
    return [sentence for sentence in SENTENCE_PATTERN.findall(visible) if WORD_PATTERN.search(sentence)]


def _first_word(sentence: str) -> str:
    stripped = _LEADING_LIST_MARKER.sub("", sentence)
    match = WORD_PATTERN.search(stripped)
    return match.group(0).casefold() if match else ""


def count_pronouns(words: list[str], catalog: DocstyleCatalog) -> int:
    """Closed-list pronouns, with the demonstrative following-word heuristic of the catalog."""
    pronouns = set(catalog.entries)
    followers = set(catalog.metadata.get("demonstrative_followers", []))
    total = 0
    for index, word in enumerate(words):
        if word not in pronouns:
            continue
        if word in HEURISTIC_PRONOUNS:
            following = words[index + 1] if index + 1 < len(words) else None
            if following is not None and following not in followers:
                continue
        total += 1
    return total


@dataclass(frozen=True)
class DocstyleMatchers:
    catalogs: DocstyleCatalogs
    vagueness: re.Pattern[str]
    constraint: re.Pattern[str]
    imperatives: frozenset[str]

    @classmethod
    def build(cls, catalogs: DocstyleCatalogs) -> "DocstyleMatchers":
        return cls(catalogs=catalogs, vagueness=_marker_pattern(catalogs.vagueness.entries),
                   constraint=_marker_pattern(catalogs.constraint.entries),
                   imperatives=frozenset(catalogs.imperative.entries))


def measure_unit(text: str, unit_type: TextUnitType, matchers: DocstyleMatchers) -> DocstyleMeasurement:
    """The docstyle measurement of one paragraph or list-item text unit."""
    visible = _visible_text(text).translate(_APOSTROPHES)
    words = [word.casefold() for word in WORD_PATTERN.findall(visible)]
    # Pronoun and marker matching see the same visible text; word positions
    # follow the casefolded regex_v1 words (apostrophes normalized).
    sentences = _sentences(visible)
    return DocstyleMeasurement(
        word_count=len(words),
        sentence_count=len(sentences),
        vagueness_count=count_markers(text, matchers.vagueness),
        constraint_count=count_markers(text, matchers.constraint),
        pronoun_count=count_pronouns(words, matchers.catalogs.pronoun),
        imperative_sentence_count=sum(_first_word(sentence) in matchers.imperatives for sentence in sentences),
        list_item_count=1 if unit_type == TextUnitType.LIST_ITEM else 0,
        code_fence_count=0,
        word_types=frozenset(words),
    )


def combine(measurements: list[DocstyleMeasurement], *, code_fence_count: int) -> DocstyleMeasurement:
    types: set[str] = set()
    for item in measurements:
        types |= item.word_types
    return DocstyleMeasurement(
        word_count=sum(item.word_count for item in measurements),
        sentence_count=sum(item.sentence_count for item in measurements),
        vagueness_count=sum(item.vagueness_count for item in measurements),
        constraint_count=sum(item.constraint_count for item in measurements),
        pronoun_count=sum(item.pronoun_count for item in measurements),
        imperative_sentence_count=sum(item.imperative_sentence_count for item in measurements),
        list_item_count=sum(item.list_item_count for item in measurements),
        code_fence_count=code_fence_count,
        word_types=frozenset(types),
    )


def docstyle_values(m: DocstyleMeasurement) -> dict[str, tuple[int | float, MetricValueType]]:
    per_thousand = (1000.0 / m.word_count) if m.word_count else 0.0
    return {
        "word_count": (m.word_count, MetricValueType.INTEGER),
        "sentence_count": (m.sentence_count, MetricValueType.INTEGER),
        "vagueness_count": (m.vagueness_count, MetricValueType.INTEGER),
        "vagueness_density": (m.vagueness_count * per_thousand, MetricValueType.FLOAT),
        "constraint_count": (m.constraint_count, MetricValueType.INTEGER),
        "constraint_density": (m.constraint_count * per_thousand, MetricValueType.FLOAT),
        "pronoun_count_lexical": (m.pronoun_count, MetricValueType.INTEGER),
        "pronoun_density_lexical": (m.pronoun_count * per_thousand, MetricValueType.FLOAT),
        "imperative_sentence_count": (m.imperative_sentence_count, MetricValueType.INTEGER),
        "imperative_ratio_lexical": (
            m.imperative_sentence_count / m.sentence_count if m.sentence_count else 0.0, MetricValueType.FLOAT),
        "list_item_count": (m.list_item_count, MetricValueType.INTEGER),
        "code_fence_count": (m.code_fence_count, MetricValueType.INTEGER),
        "type_token_ratio_lexical": (len(m.word_types) / m.word_count if m.word_count else 0.0, MetricValueType.FLOAT),
        "avg_sentence_len_lexical": (m.word_count / m.sentence_count if m.sentence_count else 0.0, MetricValueType.FLOAT),
    }


def evaluate_docstyle_metrics(
    *,
    corpus_id: str,
    nodes: list[DocNode],
    text_units: list[TextUnit],
    config: EffectiveMetricConfiguration,
    created_at: datetime,
    corpus_snapshot_id: str,
    graph_snapshot_id: str,
    source_artifact_hashes: dict[str, str],
) -> list[MetricRecord]:
    """Compute the docstyle family over paragraph/list-item units, sections and pages."""

    if MetricFamily.DOCSTYLE not in config.record.enabled_families or config.docstyle is None:
        return []
    matchers = DocstyleMatchers.build(config.docstyle)
    candidates = sorted(
        (unit for unit in text_units if unit.unit_type in (TextUnitType.PARAGRAPH, TextUnitType.LIST_ITEM)),
        key=lambda unit: (unit.path, unit.start_line or 0, unit.text_unit_id),
    )
    unit_measurements = {unit.text_unit_id: measure_unit(unit.text, unit.unit_type, matchers) for unit in candidates}
    units_by_path: dict[str, list[TextUnit]] = {}
    units_by_node: dict[str, list[TextUnit]] = {}
    code_by_path: dict[str, int] = {}
    code_by_node: dict[str, int] = {}
    for unit in text_units:
        if unit.unit_type == TextUnitType.CODE_BLOCK:
            code_by_path[unit.path] = code_by_path.get(unit.path, 0) + 1
            code_by_node[unit.node_id] = code_by_node.get(unit.node_id, 0) + 1
        if unit.text_unit_id in unit_measurements:
            units_by_path.setdefault(unit.path, []).append(unit)
            units_by_node.setdefault(unit.node_id, []).append(unit)

    targets: list[tuple[TargetType, str, str, DocstyleMeasurement]] = [
        (TargetType.TEXT_UNIT, unit.text_unit_id, unit.path, unit_measurements[unit.text_unit_id])
        for unit in candidates
    ]
    for page in sorted((n for n in nodes if n.node_type == NodeType.PAGE), key=lambda n: (n.path, n.node_id)):
        targets.append((TargetType.PAGE, page.node_id, page.path, combine(
            [unit_measurements[u.text_unit_id] for u in units_by_path.get(page.path, [])],
            code_fence_count=code_by_path.get(page.path, 0))))
    for section in sorted((n for n in nodes if n.node_type == NodeType.SECTION),
                          key=lambda n: (n.path, n.heading_level or 0, n.node_id)):
        targets.append((TargetType.SECTION, section.node_id, section.path, combine(
            [unit_measurements[u.text_unit_id] for u in units_by_node.get(section.node_id, [])],
            code_fence_count=code_by_node.get(section.node_id, 0))))

    catalog_versions = {
        "vagueness_catalog_version": config.docstyle.vagueness.version,
        "constraint_catalog_version": config.docstyle.constraint.version,
        "pronoun_catalog_version": config.docstyle.pronoun.version,
        "imperative_catalog_version": config.docstyle.imperative.version,
    }
    records: list[MetricRecord] = []
    for target_type, target_id, path, measurement in targets:
        values = docstyle_values(measurement)
        artifact = "text_units.jsonl" if target_type == TargetType.TEXT_UNIT else "doc_nodes.jsonl"
        provenance = document_target_provenance(
            target_type=target_type, target_id=target_id, path=path, corpus_snapshot_id=corpus_snapshot_id,
            graph_snapshot_id=graph_snapshot_id, source_artifact_name=artifact,
            source_artifact_hash=source_artifact_hashes[artifact])
        for metric_name in DOCSTYLE_METRICS:
            if config.record.enabled_metrics is not None and metric_name not in config.record.enabled_metrics:
                continue
            value, value_type = values[metric_name]
            records.append(_make_record(
                corpus_id=corpus_id, family=MetricFamily.DOCSTYLE, evaluator_version=DOCSTYLE_EVALUATOR_VERSION,
                metric_name=metric_name, target_type=target_type, target_id=target_id, value=value,
                value_type=value_type, created_at=created_at, configuration_id=config.record.configuration_id,
                target_provenance=provenance,
                metadata={
                    "path": path,
                    "tokenizer": DOCSTYLE_TOKENIZER,
                    "source_basis": DOCSTYLE_SOURCE_BASIS[metric_name],
                    "source": {"doi": PAPER_DOI, "paper_metric": DOCSTYLE_PAPER_COUNTERPART[metric_name]},
                    "candidate_word_count": measurement.word_count,
                    **catalog_versions,
                },
            ))
    return records
