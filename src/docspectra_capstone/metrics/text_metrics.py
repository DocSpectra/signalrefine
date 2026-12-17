"""Deterministic lightweight and specificity proxy measurements."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from docspectra_capstone.artifacts import sha256_json, stable_id
from docspectra_capstone.representation import load_portable_yaml
from docspectra_capstone.derivation import metric_observation_id
from docspectra_capstone.contracts import (
    DocEdge,
    DocNode,
    EdgeType,
    MetricCatalogIdentity,
    MetricConfiguration,
    MetricRecord,
    NodeType,
    StructuralCondition,
    TargetPathProvenance,
    TextUnit,
    TextUnitType,
)
from docspectra_capstone.contracts.core import (
    MetricFamily,
    MetricValueType,
    TargetType,
)
from docspectra_capstone.metrics.structural_metrics import (
    SPECTRAL_POLICY_ID,
    STAGE2_METRICS,
    STAGE3_METRICS,
)
from docspectra_capstone.metrics.docstyle_catalogs import (
    DocstyleCatalogError,
    DocstyleCatalogs,
    load_docstyle_catalogs,
)
from docspectra_capstone.metrics.provenance import document_target_provenance

METRIC_CONFIGURATION_SCHEMA_VERSION = "docspectra.metric_configuration.v2"
METRIC_CONFIGURATION_VERSION = "query-independent-metrics-v3"
LIGHTWEIGHT_EVALUATOR_VERSION = "lightweight-v1"
SPECIFICITY_EVALUATOR_VERSION = "specificity-proxy-v1"
DEFAULT_SHORT_SECTION_MAX_WORDS = 20
DEFAULT_LONG_SECTION_MIN_WORDS = 200

LIGHTWEIGHT_METRICS = (
    "page_word_count",
    "page_text_unit_count",
    "heading_count",
    "max_heading_depth",
    "code_block_count",
    "code_block_density",
    "link_count",
    "link_density",
    "broken_link_count",
    "paragraph_count",
    "avg_paragraph_length",
    "duplicate_heading_count",
    "short_section_count",
    "long_section_count",
)
SPECIFICITY_METRICS = (
    "vague_phrase_count",
    "vague_phrase_density",
    "generic_verb_count",
    "missing_numeric_detail_indicator",
    "missing_code_reference_indicator",
    "sentence_length",
    "specificity_proxy_score",
)
# S051: the docstyle family's metric names (metrics/docstyle.py) and the
# link-diagnosis metrics (metrics/link_diagnosis.py); both are emitted only
# when a configuration names them, so every historical configuration is
# unchanged. Declared here so the configuration loader needs no evaluator import.
DOCSTYLE_METRICS = (
    "word_count", "sentence_count", "vagueness_count", "vagueness_density", "constraint_count",
    "constraint_density", "pronoun_count_lexical", "pronoun_density_lexical", "imperative_sentence_count",
    "imperative_ratio_lexical", "list_item_count", "code_fence_count", "type_token_ratio_lexical",
    "avg_sentence_len_lexical",
)
LINK_DIAGNOSIS_METRICS = ("broken_link_count_v2", "site_route_count")
SUPPORTED_CONFIG_KEYS = {
    "enabled_families",
    "enabled_metrics",
    "link_diagnosis",
    "short_section_max_words",
    "long_section_min_words",
    "short_section_threshold",
    "long_section_threshold",
    "specificity_vague_phrases",
    "specificity_vague_phrase_catalog_version",
    "specificity_generic_verbs",
    "specificity_generic_verb_catalog_version",
    "structural_condition",
    "spectral_dense_threshold",
    "spectral_solver_tolerance",
    "spectral_max_iterations",
    "magnetic_charge",
    "dispersion_k",
    "phase_k",
}
WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['_-][A-Za-z0-9]+)*")
SENTENCE_PATTERN = re.compile(r"[^.!?]+(?:[.!?]+|$)")
NUMERIC_PATTERN = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?%?")
INLINE_CODE_PATTERN = re.compile(r"`[^`\n]+`")
INLINE_LINK_PATTERN = re.compile(r"!?\[([^\]]+)\]\([^)]+\)")
REFERENCE_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


class TextMetricConfigError(ValueError):
    """Raised when metric configuration or catalogs are invalid."""


@dataclass(frozen=True)
class EffectiveMetricConfiguration:
    """Validated persisted configuration plus its catalog entries."""

    record: MetricConfiguration
    vague_phrases: tuple[str, ...]
    generic_verbs: tuple[str, ...]
    # S051: the docstyle catalogs, loaded only when the family is enabled.
    docstyle: DocstyleCatalogs | None = None


@dataclass(frozen=True)
class _TextMeasurement:
    word_count: int
    sentence_count: int
    vague_phrase_count: int
    generic_verb_count: int
    has_numeric_detail: bool
    has_code_reference: bool


def _catalog_path(name: str) -> Path:
    return Path(__file__).resolve().parent / "catalogs" / name


def _normalize_entries(values: list[Any], *, field_name: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not values:
        raise TextMetricConfigError(f"{field_name} must be a non-empty list")
    normalized = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise TextMetricConfigError(
                f"{field_name} must contain non-empty strings"
            )
        normalized.append(" ".join(value.casefold().split()))
    if len(set(normalized)) != len(normalized):
        raise TextMetricConfigError(f"{field_name} must not contain duplicates")
    return tuple(sorted(normalized))


def _load_catalog(path: Path) -> tuple[str, str, tuple[str, ...]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TextMetricConfigError(f"invalid metric catalog: {path}") from error
    if not isinstance(payload, dict) or set(payload) != {
        "catalog_name",
        "catalog_version",
        "entries",
    }:
        raise TextMetricConfigError(f"invalid metric catalog shape: {path}")
    name = payload["catalog_name"]
    version = payload["catalog_version"]
    if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
        raise TextMetricConfigError(f"invalid metric catalog identity: {path}")
    entries = _normalize_entries(payload["entries"], field_name=f"{name}.entries")
    return name, version, entries


def _catalog_identity(
    *,
    name: str,
    version: str,
    entries: tuple[str, ...],
) -> MetricCatalogIdentity:
    payload = {
        "catalog_name": name,
        "catalog_version": version,
        "entries": list(entries),
    }
    return MetricCatalogIdentity(
        catalog_name=name,
        catalog_version=version,
        content_hash=sha256_json(payload),
        entry_count=len(entries),
    )


def _load_config_payload(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        payload = load_portable_yaml(path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise TextMetricConfigError(f"invalid metric configuration: {path}") from error
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise TextMetricConfigError("metric configuration must be a mapping")
    unknown = sorted(set(payload) - SUPPORTED_CONFIG_KEYS)
    if unknown:
        raise TextMetricConfigError(
            "unsupported metric configuration fields: " + ", ".join(unknown)
        )
    return payload


def load_metric_configuration(
    config_path: str | Path | None = None,
) -> EffectiveMetricConfiguration:
    """Load defaults and optional YAML overrides into one stable identity."""

    vague_name, vague_version, vague_entries = _load_catalog(
        _catalog_path("vague_phrases_v1.json")
    )
    verb_name, verb_version, verb_entries = _load_catalog(
        _catalog_path("generic_verbs_v1.json")
    )
    path = Path(config_path).resolve() if config_path is not None else None
    payload = _load_config_payload(path)

    if "specificity_vague_phrases" in payload:
        vague_entries = _normalize_entries(
            payload["specificity_vague_phrases"],
            field_name="specificity_vague_phrases",
        )
        vague_version = payload.get(
            "specificity_vague_phrase_catalog_version",
            "custom-v1",
        )
    elif "specificity_vague_phrase_catalog_version" in payload:
        raise TextMetricConfigError(
            "specificity_vague_phrase_catalog_version requires "
            "specificity_vague_phrases"
        )
    if "specificity_generic_verbs" in payload:
        verb_entries = _normalize_entries(
            payload["specificity_generic_verbs"],
            field_name="specificity_generic_verbs",
        )
        verb_version = payload.get(
            "specificity_generic_verb_catalog_version",
            "custom-v1",
        )
    elif "specificity_generic_verb_catalog_version" in payload:
        raise TextMetricConfigError(
            "specificity_generic_verb_catalog_version requires "
            "specificity_generic_verbs"
        )
    if not isinstance(vague_version, str) or not vague_version:
        raise TextMetricConfigError("vague phrase catalog version must be a string")
    if not isinstance(verb_version, str) or not verb_version:
        raise TextMetricConfigError("generic verb catalog version must be a string")

    family_values = payload.get(
        "enabled_families",
        [
            MetricFamily.STRUCTURAL.value,
            MetricFamily.LIGHTWEIGHT.value,
            MetricFamily.SPECIFICITY.value,
        ],
    )
    if not isinstance(family_values, list):
        raise TextMetricConfigError("enabled_families must be a list")
    try:
        enabled_families = [MetricFamily(value) for value in family_values]
    except (TypeError, ValueError) as error:
        raise TextMetricConfigError("enabled_families contains an unknown family") from error
    if MetricFamily.RETRIEVAL in enabled_families:
        raise TextMetricConfigError(
            "retrieval metrics are outside the query-independent metrics command"
        )
    family_order = {
        MetricFamily.STRUCTURAL: 0,
        MetricFamily.LIGHTWEIGHT: 1,
        MetricFamily.SPECIFICITY: 2,
        MetricFamily.DOCSTYLE: 3,
    }
    enabled_families.sort(key=family_order.__getitem__)
    link_diagnosis = payload.get("link_diagnosis", False)
    if not isinstance(link_diagnosis, bool):
        raise TextMetricConfigError("link_diagnosis must be a boolean")

    enabled_metrics = payload.get("enabled_metrics")
    if enabled_metrics is not None and (
        not isinstance(enabled_metrics, list)
        or any(not isinstance(value, str) or not value for value in enabled_metrics)
    ):
        raise TextMetricConfigError("enabled_metrics must be a list of names")
    known_metrics = {
        *LIGHTWEIGHT_METRICS,
        *SPECIFICITY_METRICS,
        *DOCSTYLE_METRICS,
        *LINK_DIAGNOSIS_METRICS,
        *STAGE2_METRICS,
        *STAGE3_METRICS,
        "in_degree",
        "out_degree",
        "is_orphan",
        "is_sink",
        "is_source",
        "weak_component_id",
        "weak_component_size",
        "corpus_weak_component_count",
        "largest_component_ratio",
    }
    if enabled_metrics is not None:
        unknown_metrics = sorted(set(enabled_metrics) - known_metrics)
        if unknown_metrics:
            raise TextMetricConfigError(
                "enabled_metrics contains unknown names: "
                + ", ".join(unknown_metrics)
            )
        enabled_metrics = sorted(set(enabled_metrics))

    try:
        structural_condition = StructuralCondition(
            payload.get(
                "structural_condition",
                StructuralCondition.FULL.value,
            )
        )
    except (TypeError, ValueError) as error:
        raise TextMetricConfigError(
            "structural_condition must be structural_topology_only or "
            "structural_full"
        ) from error
    if (
        structural_condition == StructuralCondition.TOPOLOGY_ONLY
        and enabled_metrics is not None
        and set(enabled_metrics).intersection(STAGE3_METRICS)
    ):
        raise TextMetricConfigError(
            "structural_topology_only cannot enable Stage 3 spectral metrics"
        )

    short_words = payload.get(
        "short_section_max_words",
        payload.get("short_section_threshold", DEFAULT_SHORT_SECTION_MAX_WORDS),
    )
    long_words = payload.get(
        "long_section_min_words",
        payload.get("long_section_threshold", DEFAULT_LONG_SECTION_MIN_WORDS),
    )
    if not isinstance(short_words, int) or isinstance(short_words, bool):
        raise TextMetricConfigError("short section threshold must be an integer")
    if not isinstance(long_words, int) or isinstance(long_words, bool):
        raise TextMetricConfigError("long section threshold must be an integer")
    dense_threshold = payload.get("spectral_dense_threshold", 1200)
    solver_tolerance = payload.get("spectral_solver_tolerance", 1e-7)
    max_iterations = payload.get("spectral_max_iterations", 10000)
    magnetic_charge = payload.get("magnetic_charge", 0.25)
    dispersion_k = payload.get("dispersion_k", 10)
    phase_k = payload.get("phase_k", 10)
    if (
        not isinstance(dense_threshold, int)
        or isinstance(dense_threshold, bool)
        or dense_threshold < 2
    ):
        raise TextMetricConfigError(
            "spectral_dense_threshold must be an integer >= 2"
        )
    if (
        not isinstance(solver_tolerance, (int, float))
        or isinstance(solver_tolerance, bool)
        or solver_tolerance <= 0.0
    ):
        raise TextMetricConfigError(
            "spectral_solver_tolerance must be positive"
        )
    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations < 1
    ):
        raise TextMetricConfigError(
            "spectral_max_iterations must be a positive integer"
        )
    if (
        not isinstance(magnetic_charge, (int, float))
        or isinstance(magnetic_charge, bool)
        or not 0.0 <= magnetic_charge <= 0.5
    ):
        raise TextMetricConfigError("magnetic_charge must be between 0 and 0.5")
    if (
        not isinstance(dispersion_k, int)
        or isinstance(dispersion_k, bool)
        or dispersion_k < 1
    ):
        raise TextMetricConfigError("dispersion_k must be a positive integer")
    if (
        not isinstance(phase_k, int)
        or isinstance(phase_k, bool)
        or phase_k < 1
    ):
        raise TextMetricConfigError("phase_k must be a positive integer")

    vague_identity = _catalog_identity(
        name=vague_name,
        version=vague_version,
        entries=vague_entries,
    )
    verb_identity = _catalog_identity(
        name=verb_name,
        version=verb_version,
        entries=verb_entries,
    )
    docstyle_catalogs: DocstyleCatalogs | None = None
    if MetricFamily.DOCSTYLE in enabled_families:
        try:
            docstyle_catalogs = load_docstyle_catalogs()
        except DocstyleCatalogError as error:
            raise TextMetricConfigError(str(error)) from error
    identity_payload = {
        "schema_version": METRIC_CONFIGURATION_SCHEMA_VERSION,
        "evaluator_version": METRIC_CONFIGURATION_VERSION,
        "enabled_families": [family.value for family in enabled_families],
        "enabled_metrics": enabled_metrics,
        "short_section_max_words": short_words,
        "long_section_min_words": long_words,
        "vague_phrase_catalog": vague_identity.model_dump(mode="json"),
        "generic_verb_catalog": verb_identity.model_dump(mode="json"),
        "structural_condition": structural_condition.value,
        "spectral_policy_id": SPECTRAL_POLICY_ID,
        "spectral_dense_threshold": dense_threshold,
        "spectral_solver_tolerance": float(solver_tolerance),
        "spectral_max_iterations": max_iterations,
        "magnetic_charge": float(magnetic_charge),
        "dispersion_k": dispersion_k,
        "phase_k": phase_k,
        # S051: the docstyle catalog identities join the identity payload only
        # when the family is enabled, and the link-diagnosis switch only when
        # set, so every historical configuration_id is unchanged.
        **({key: identity.model_dump(mode="json") for key, identity in docstyle_catalogs.identities.items()}
           if docstyle_catalogs is not None else {}),
        **({"link_diagnosis": True} if link_diagnosis else {}),
    }
    configuration = MetricConfiguration(
        **{
            **identity_payload,
            "enabled_families": enabled_families,
            "structural_condition": structural_condition,
        },
        configuration_id=stable_id("metric_config", identity_payload),
    )
    return EffectiveMetricConfiguration(
        record=configuration,
        vague_phrases=vague_entries,
        generic_verbs=verb_entries,
        docstyle=docstyle_catalogs,
    )


def _visible_text(text: str) -> str:
    visible = INLINE_LINK_PATTERN.sub(r"\1", text)
    visible = REFERENCE_LINK_PATTERN.sub(r"\1", visible)
    visible = INLINE_CODE_PATTERN.sub(lambda match: match.group(0).strip("`"), visible)
    visible = HTML_TAG_PATTERN.sub(" ", visible)
    return visible.translate(str.maketrans("", "", "*_~"))


def _words(text: str) -> list[str]:
    return WORD_PATTERN.findall(_visible_text(text))


def _entry_count(text: str, entries: tuple[str, ...]) -> int:
    normalized = " ".join(_visible_text(text).casefold().split())
    total = 0
    for entry in entries:
        pieces = [re.escape(piece) for piece in entry.split()]
        pattern = r"(?<![A-Za-z0-9_])" + r"\s+".join(pieces) + r"(?![A-Za-z0-9_])"
        total += len(re.findall(pattern, normalized))
    return total


def _measure_text(
    text: str,
    *,
    vague_phrases: tuple[str, ...],
    generic_verbs: tuple[str, ...],
    has_code_block: bool = False,
) -> _TextMeasurement:
    visible = _visible_text(text)
    words = WORD_PATTERN.findall(visible)
    sentences = [
        sentence
        for sentence in SENTENCE_PATTERN.findall(visible)
        if WORD_PATTERN.search(sentence)
    ]
    return _TextMeasurement(
        word_count=len(words),
        sentence_count=len(sentences),
        vague_phrase_count=_entry_count(text, vague_phrases),
        generic_verb_count=_entry_count(text, generic_verbs),
        has_numeric_detail=bool(NUMERIC_PATTERN.search(visible)),
        has_code_reference=has_code_block or bool(INLINE_CODE_PATTERN.search(text)),
    )


def _combine_measurements(
    measurements: list[_TextMeasurement],
    *,
    has_code_block: bool,
) -> _TextMeasurement:
    return _TextMeasurement(
        word_count=sum(item.word_count for item in measurements),
        sentence_count=sum(item.sentence_count for item in measurements),
        vague_phrase_count=sum(item.vague_phrase_count for item in measurements),
        generic_verb_count=sum(item.generic_verb_count for item in measurements),
        has_numeric_detail=any(item.has_numeric_detail for item in measurements),
        has_code_reference=has_code_block
        or any(item.has_code_reference for item in measurements),
    )


def _metric_enabled(config: MetricConfiguration, name: str) -> bool:
    return config.enabled_metrics is None or name in config.enabled_metrics


def _make_record(
    *,
    corpus_id: str,
    family: MetricFamily,
    evaluator_version: str,
    metric_name: str,
    target_type: TargetType,
    target_id: str,
    value: int | float | bool,
    value_type: MetricValueType,
    created_at: datetime,
    configuration_id: str,
    target_provenance: TargetPathProvenance,
    metadata: dict[str, object] | None = None,
) -> MetricRecord:
    definition_id = stable_id(
        "metric_definition",
        {
            "metric_family": family.value,
            "metric_name": metric_name,
            "target_type": target_type.value,
            "evaluator_version": evaluator_version,
        },
    )
    observation_id = metric_observation_id(
        metric_family=family.value,
        metric_name=metric_name,
        target_type=target_type.value,
        target_id=target_id,
        value=value,
        value_type=value_type.value,
        evaluator_version=evaluator_version,
        metric_configuration_id=configuration_id,
        corpus_snapshot_id=target_provenance.corpus_snapshot_id,
        graph_snapshot_id=target_provenance.graph_snapshot_id,
        target_binding_id=target_provenance.target_binding_id or "",
    )
    return MetricRecord(
        metric_id=observation_id,
        metric_definition_id=definition_id,
        metric_observation_id=observation_id,
        corpus_id=corpus_id,
        metric_family=family,
        metric_name=metric_name,
        target_type=target_type,
        target_id=target_id,
        value=value,
        value_type=value_type,
        evaluator_version=evaluator_version,
        created_at=created_at,
        target_provenance=target_provenance,
        metadata={
            "metric_configuration_id": configuration_id,
            **(metadata or {}),
        },
    )


def evaluate_lightweight_metrics(
    *,
    corpus_id: str,
    nodes: list[DocNode],
    edges: list[DocEdge],
    text_units: list[TextUnit],
    config: EffectiveMetricConfiguration,
    created_at: datetime,
    corpus_snapshot_id: str,
    graph_snapshot_id: str,
    source_artifact_hashes: dict[str, str],
) -> list[MetricRecord]:
    """Compute the version-one page hygiene measurements."""

    if MetricFamily.LIGHTWEIGHT not in config.record.enabled_families:
        return []
    pages = sorted(
        (node for node in nodes if node.node_type == NodeType.PAGE),
        key=lambda node: (node.path, node.node_id),
    )
    sections_by_path: dict[str, list[DocNode]] = {}
    for node in nodes:
        if node.node_type == NodeType.SECTION:
            sections_by_path.setdefault(node.path, []).append(node)
    units_by_path: dict[str, list[TextUnit]] = {}
    units_by_node: dict[str, list[TextUnit]] = {}
    for unit in text_units:
        units_by_path.setdefault(unit.path, []).append(unit)
        units_by_node.setdefault(unit.node_id, []).append(unit)

    links_by_path: dict[str, list[DocEdge]] = {}
    for edge in edges:
        if edge.edge_type == EdgeType.MARKDOWN_LINK:
            links_by_path.setdefault(edge.source_path, []).append(edge)

    records: list[MetricRecord] = []
    for page in pages:
        page_units = units_by_path.get(page.path, [])
        prose_units = [
            unit for unit in page_units if unit.unit_type != TextUnitType.CODE_BLOCK
        ]
        word_count = sum(len(_words(unit.text)) for unit in prose_units)
        heading_units = [
            unit for unit in page_units if unit.unit_type == TextUnitType.HEADING
        ]
        code_units = [
            unit for unit in page_units if unit.unit_type == TextUnitType.CODE_BLOCK
        ]
        paragraph_units = [
            unit for unit in page_units if unit.unit_type == TextUnitType.PARAGRAPH
        ]
        page_links = links_by_path.get(page.path, [])
        heading_counts: dict[str, int] = {}
        for heading in heading_units:
            key = " ".join(heading.text.casefold().split())
            heading_counts[key] = heading_counts.get(key, 0) + 1
        section_word_counts = []
        page_sections = sorted(
            sections_by_path.get(page.path, []),
            key=lambda node: (node.heading_level or 0, node.node_id),
        )
        for section in page_sections:
            units = units_by_node.get(section.node_id, [])
            section_word_counts.append(
                sum(
                    len(_words(unit.text))
                    for unit in units
                    if unit.unit_type
                    in (TextUnitType.PARAGRAPH, TextUnitType.LIST_ITEM)
                )
            )
        values: dict[str, tuple[int | float, MetricValueType]] = {
            "page_word_count": (word_count, MetricValueType.INTEGER),
            "page_text_unit_count": (len(page_units), MetricValueType.INTEGER),
            "heading_count": (len(heading_units), MetricValueType.INTEGER),
            "max_heading_depth": (
                max(
                    (
                        section.heading_level or 0
                        for section in page_sections
                    ),
                    default=0,
                ),
                MetricValueType.INTEGER,
            ),
            "code_block_count": (len(code_units), MetricValueType.INTEGER),
            "code_block_density": (
                len(code_units) / len(page_units) if page_units else 0.0,
                MetricValueType.FLOAT,
            ),
            "link_count": (len(page_links), MetricValueType.INTEGER),
            "link_density": (
                len(page_links) / word_count if word_count else 0.0,
                MetricValueType.FLOAT,
            ),
            "broken_link_count": (
                sum(not edge.resolved and not edge.external for edge in page_links),
                MetricValueType.INTEGER,
            ),
            "paragraph_count": (len(paragraph_units), MetricValueType.INTEGER),
            "avg_paragraph_length": (
                (
                    sum(len(_words(unit.text)) for unit in paragraph_units)
                    / len(paragraph_units)
                    if paragraph_units
                    else 0.0
                ),
                MetricValueType.FLOAT,
            ),
            "duplicate_heading_count": (
                sum(count - 1 for count in heading_counts.values() if count > 1),
                MetricValueType.INTEGER,
            ),
            "short_section_count": (
                sum(
                    count <= config.record.short_section_max_words
                    for count in section_word_counts
                ),
                MetricValueType.INTEGER,
            ),
            "long_section_count": (
                sum(
                    count >= config.record.long_section_min_words
                    for count in section_word_counts
                ),
                MetricValueType.INTEGER,
            ),
        }
        for metric_name in LIGHTWEIGHT_METRICS:
            if not _metric_enabled(config.record, metric_name):
                continue
            value, value_type = values[metric_name]
            records.append(
                _make_record(
                    corpus_id=corpus_id,
                    family=MetricFamily.LIGHTWEIGHT,
                    evaluator_version=LIGHTWEIGHT_EVALUATOR_VERSION,
                    metric_name=metric_name,
                    target_type=TargetType.PAGE,
                    target_id=page.node_id,
                    value=value,
                    value_type=value_type,
                    created_at=created_at,
                    configuration_id=config.record.configuration_id,
                    target_provenance=document_target_provenance(
                        target_type=TargetType.PAGE,
                        target_id=page.node_id,
                        path=page.path,
                        corpus_snapshot_id=corpus_snapshot_id,
                        graph_snapshot_id=graph_snapshot_id,
                        source_artifact_name="doc_nodes.jsonl",
                        source_artifact_hash=source_artifact_hashes[
                            "doc_nodes.jsonl"
                        ],
                    ),
                    metadata={
                        "path": page.path,
                        "short_section_max_words": (
                            config.record.short_section_max_words
                        ),
                        "long_section_min_words": (
                            config.record.long_section_min_words
                        ),
                    },
                )
            )
    return records


def _specificity_values(
    measurement: _TextMeasurement,
) -> dict[str, tuple[int | float | bool, MetricValueType]]:
    has_text = measurement.word_count > 0
    missing_numeric = has_text and not measurement.has_numeric_detail
    missing_code = has_text and not measurement.has_code_reference
    penalty_count = (
        measurement.vague_phrase_count
        + measurement.generic_verb_count
        + int(missing_numeric)
        + int(missing_code)
    )
    score = 0.0 if not has_text else 1.0 / (1.0 + penalty_count)
    return {
        "vague_phrase_count": (
            measurement.vague_phrase_count,
            MetricValueType.INTEGER,
        ),
        "vague_phrase_density": (
            (
                measurement.vague_phrase_count / measurement.word_count
                if has_text
                else 0.0
            ),
            MetricValueType.FLOAT,
        ),
        "generic_verb_count": (
            measurement.generic_verb_count,
            MetricValueType.INTEGER,
        ),
        "missing_numeric_detail_indicator": (
            missing_numeric,
            MetricValueType.BOOLEAN,
        ),
        "missing_code_reference_indicator": (
            missing_code,
            MetricValueType.BOOLEAN,
        ),
        "sentence_length": (
            (
                measurement.word_count / measurement.sentence_count
                if measurement.sentence_count
                else 0.0
            ),
            MetricValueType.FLOAT,
        ),
        "specificity_proxy_score": (score, MetricValueType.FLOAT),
    }


def evaluate_specificity_metrics(
    *,
    corpus_id: str,
    nodes: list[DocNode],
    text_units: list[TextUnit],
    config: EffectiveMetricConfiguration,
    created_at: datetime,
    corpus_snapshot_id: str,
    graph_snapshot_id: str,
    source_artifact_hashes: dict[str, str],
) -> tuple[list[MetricRecord], int]:
    """Compute transparent lexical proxies over paragraph and list-item text."""

    if MetricFamily.SPECIFICITY not in config.record.enabled_families:
        return [], 0
    candidates = sorted(
        (
            unit
            for unit in text_units
            if unit.unit_type in (TextUnitType.PARAGRAPH, TextUnitType.LIST_ITEM)
        ),
        key=lambda unit: (unit.path, unit.start_line or 0, unit.text_unit_id),
    )
    unit_measurements = {
        unit.text_unit_id: _measure_text(
            unit.text,
            vague_phrases=config.vague_phrases,
            generic_verbs=config.generic_verbs,
        )
        for unit in candidates
    }
    units_by_path: dict[str, list[TextUnit]] = {}
    units_by_node: dict[str, list[TextUnit]] = {}
    code_by_path: set[str] = set()
    code_by_node: set[str] = set()
    for unit in text_units:
        if unit.unit_type == TextUnitType.CODE_BLOCK:
            code_by_path.add(unit.path)
            code_by_node.add(unit.node_id)
        if unit.text_unit_id in unit_measurements:
            units_by_path.setdefault(unit.path, []).append(unit)
            units_by_node.setdefault(unit.node_id, []).append(unit)

    targets: list[tuple[TargetType, str, str, _TextMeasurement]] = []
    for unit in candidates:
        targets.append(
            (
                TargetType.TEXT_UNIT,
                unit.text_unit_id,
                unit.path,
                unit_measurements[unit.text_unit_id],
            )
        )
    pages = sorted(
        (node for node in nodes if node.node_type == NodeType.PAGE),
        key=lambda node: (node.path, node.node_id),
    )
    for page in pages:
        measurements = [
            unit_measurements[unit.text_unit_id]
            for unit in units_by_path.get(page.path, [])
        ]
        targets.append(
            (
                TargetType.PAGE,
                page.node_id,
                page.path,
                _combine_measurements(
                    measurements,
                    has_code_block=page.path in code_by_path,
                ),
            )
        )
    sections = sorted(
        (node for node in nodes if node.node_type == NodeType.SECTION),
        key=lambda node: (node.path, node.heading_level or 0, node.node_id),
    )
    for section in sections:
        measurements = [
            unit_measurements[unit.text_unit_id]
            for unit in units_by_node.get(section.node_id, [])
        ]
        targets.append(
            (
                TargetType.SECTION,
                section.node_id,
                section.path,
                _combine_measurements(
                    measurements,
                    has_code_block=section.node_id in code_by_node,
                ),
            )
        )

    records: list[MetricRecord] = []
    for target_type, target_id, path, measurement in targets:
        values = _specificity_values(measurement)
        for metric_name in SPECIFICITY_METRICS:
            if not _metric_enabled(config.record, metric_name):
                continue
            value, value_type = values[metric_name]
            records.append(
                _make_record(
                    corpus_id=corpus_id,
                    family=MetricFamily.SPECIFICITY,
                    evaluator_version=SPECIFICITY_EVALUATOR_VERSION,
                    metric_name=metric_name,
                    target_type=target_type,
                    target_id=target_id,
                    value=value,
                    value_type=value_type,
                    created_at=created_at,
                    configuration_id=config.record.configuration_id,
                    target_provenance=document_target_provenance(
                        target_type=target_type,
                        target_id=target_id,
                        path=path,
                        corpus_snapshot_id=corpus_snapshot_id,
                        graph_snapshot_id=graph_snapshot_id,
                        source_artifact_name=(
                            "text_units.jsonl"
                            if target_type == TargetType.TEXT_UNIT
                            else "doc_nodes.jsonl"
                        ),
                        source_artifact_hash=source_artifact_hashes[
                            "text_units.jsonl"
                            if target_type == TargetType.TEXT_UNIT
                            else "doc_nodes.jsonl"
                        ],
                    ),
                    metadata={
                        "path": path,
                        "candidate_word_count": measurement.word_count,
                        "vague_phrase_catalog_version": (
                            config.record.vague_phrase_catalog.catalog_version
                        ),
                        "generic_verb_catalog_version": (
                            config.record.generic_verb_catalog.catalog_version
                        ),
                    },
                )
            )
    return records, len(candidates)
