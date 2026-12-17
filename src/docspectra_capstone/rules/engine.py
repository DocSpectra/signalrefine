"""Deterministic, fail-closed metric-to-finding rule execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from docspectra_capstone.artifacts import (
    read_jsonl,
    sha256_json,
    sha256_jsonl,
    stable_id,
    write_json,
    write_jsonl,
)
from docspectra_capstone.representation import load_portable_yaml
from docspectra_capstone.contracts import (
    AuditEvent,
    FindingRule,
    MetricRecord,
    RuleCatalogIdentity,
    RuleCatalogSource,
    RuleExecutionLog,
    RunStatus,
    SignalFinding,
    TargetPathProvenance,
    TraceEvent,
)
from docspectra_capstone.contracts.core import (
    MetricFamily,
    MetricRankDirection,
    MetricValueType,
    Severity,
    SeverityFunctionType,
    SignalFamily,
    SourceBasis,
    TargetType,
)
from docspectra_capstone.metrics import (
    DOCSTYLE_EVALUATOR_VERSION,
    DOCSTYLE_METRICS,
    LIGHTWEIGHT_METRICS,
    LIGHTWEIGHT_EVALUATOR_VERSION,
    LINK_DIAGNOSIS_EVALUATOR_VERSION,
    LINK_DIAGNOSIS_METRICS,
    METRIC_EVALUATOR_VERSION,
    SPECIFICITY_METRICS,
    SPECIFICITY_EVALUATOR_VERSION,
    STAGE2_EVALUATOR_VERSION,
    STAGE2_METRICS,
    STAGE3_EVALUATOR_VERSION,
    STAGE3_METRICS,
)
from docspectra_capstone.metrics.engine import STAGE1_PAGE_METRICS
from docspectra_capstone.derivation import (
    DerivationValidationError,
    compile_finding_derivation,
    validate_metric_observation_set,
)

RULE_CATALOG_SCHEMA_VERSION = "docspectra.rule_catalog.v1"
RULE_ENGINE_VERSION = "deterministic-rule-engine-v2"
_REQUIRED_INPUT = "metrics.jsonl"
_FORBIDDEN_FIELD_TOKENS = {
    "audit_label",
    "gold_answer",
    "held_out",
    "outcome",
    "llm",
    "model_output",
    "model_prompt",
    "prompt_payload",
    "query_id",
    "question_id",
    "retrieval_context",
    "retrieval_score",
    "retrieved_context",
    "support_mapping",
    "support_membership",
}
_STAGE1_CORPUS_METRICS = {
    "corpus_weak_component_count",
    "largest_component_ratio",
}
_METRIC_FAMILY_BY_NAME = {
    **{name: MetricFamily.STRUCTURAL for name in STAGE1_PAGE_METRICS},
    **{name: MetricFamily.STRUCTURAL for name in _STAGE1_CORPUS_METRICS},
    **{name: MetricFamily.STRUCTURAL for name in STAGE2_METRICS},
    **{name: MetricFamily.STRUCTURAL for name in STAGE3_METRICS},
    **{name: MetricFamily.LIGHTWEIGHT for name in LIGHTWEIGHT_METRICS},
    **{name: MetricFamily.SPECIFICITY for name in SPECIFICITY_METRICS},
    # S051: the docstyle family and the structural link diagnosis.
    **{name: MetricFamily.DOCSTYLE for name in DOCSTYLE_METRICS},
    **{name: MetricFamily.STRUCTURAL for name in LINK_DIAGNOSIS_METRICS},
}
_TARGET_TYPES_BY_METRIC = {
    **{
        name: {TargetType.PAGE}
        for name in (*STAGE1_PAGE_METRICS, *STAGE2_METRICS, *LIGHTWEIGHT_METRICS, *LINK_DIAGNOSIS_METRICS)
    },
    **{name: {TargetType.CORPUS} for name in (*_STAGE1_CORPUS_METRICS, *STAGE3_METRICS)},
    **{
        name: {TargetType.PAGE, TargetType.SECTION, TargetType.TEXT_UNIT}
        for name in (*SPECIFICITY_METRICS, *DOCSTYLE_METRICS)
    },
}
_EVALUATOR_VERSION_BY_METRIC = {
    **{name: METRIC_EVALUATOR_VERSION for name in STAGE1_PAGE_METRICS},
    **{name: METRIC_EVALUATOR_VERSION for name in _STAGE1_CORPUS_METRICS},
    **{name: STAGE2_EVALUATOR_VERSION for name in STAGE2_METRICS},
    **{name: STAGE3_EVALUATOR_VERSION for name in STAGE3_METRICS},
    **{name: LIGHTWEIGHT_EVALUATOR_VERSION for name in LIGHTWEIGHT_METRICS},
    **{name: SPECIFICITY_EVALUATOR_VERSION for name in SPECIFICITY_METRICS},
    **{name: DOCSTYLE_EVALUATOR_VERSION for name in DOCSTYLE_METRICS},
    **{name: LINK_DIAGNOSIS_EVALUATOR_VERSION for name in LINK_DIAGNOSIS_METRICS},
}


class RuleEngineError(ValueError):
    """Raised when a catalog, metric input, or execution is invalid."""


@dataclass(frozen=True)
class LoadedRuleCatalog:
    """Validated source plus content-addressed identity."""

    source: RuleCatalogSource
    identity: RuleCatalogIdentity
    rule_hashes: dict[tuple[str, str], str]


@dataclass(frozen=True)
class RuleEvaluationResult:
    """Typed records and paths from one deterministic rule execution."""

    catalog: RuleCatalogIdentity
    findings: list[SignalFinding]
    executions: list[RuleExecutionLog]
    output_dir: Path


def _normalize_field_name(value: str) -> str:
    return "_".join(value.casefold().replace("-", "_").split())


def _validate_no_evaluation_fields(value: Any, *, location: str) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = _normalize_field_name(str(key))
            if any(token in normalized for token in _FORBIDDEN_FIELD_TOKENS):
                raise RuleEngineError(
                    f"forbidden evaluation-bearing field at {location}: {key}"
                )
            _validate_no_evaluation_fields(
                nested,
                location=f"{location}.{key}",
            )
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            _validate_no_evaluation_fields(
                nested,
                location=f"{location}[{index}]",
            )


def _validate_catalog_semantics(source: RuleCatalogSource) -> None:
    if source.schema_version != RULE_CATALOG_SCHEMA_VERSION:
        raise RuleEngineError(
            f"unsupported rule catalog schema: {source.schema_version}"
        )
    for rule in source.rules:
        if rule.enabled and rule.source_basis == SourceBasis.RETRIEVAL_ARENA:
            raise RuleEngineError(
                f"enabled retrieval_arena rule is not authorized: {rule.rule_id}"
            )
        expected_family = MetricFamily(rule.signal_family.value)
        for metric_name in rule.conditions:
            family = _METRIC_FAMILY_BY_NAME.get(metric_name)
            if family is None:
                raise RuleEngineError(
                    f"unknown condition metric in {rule.rule_id}: {metric_name}"
                )
            if family != expected_family:
                raise RuleEngineError(
                    f"condition metric family mismatch in {rule.rule_id}: "
                    f"{metric_name}"
                )
            if rule.target_type not in _TARGET_TYPES_BY_METRIC[metric_name]:
                raise RuleEngineError(
                    f"condition metric target mismatch in {rule.rule_id}: "
                    f"{metric_name} cannot target {rule.target_type.value}"
                )
        # S051: a metric_rank severity function ranks by registered metrics
        # of the rule's own family and target type (ranking never crosses rules).
        for metric_name in _rank_metrics(rule):
            family = _METRIC_FAMILY_BY_NAME.get(metric_name)
            if family is None or family != expected_family:
                raise RuleEngineError(f"unknown or foreign rank metric in {rule.rule_id}: {metric_name}")
            if rule.target_type not in _TARGET_TYPES_BY_METRIC[metric_name]:
                raise RuleEngineError(f"rank metric target mismatch in {rule.rule_id}: {metric_name}")


def _rank_metrics(rule: FindingRule) -> tuple[str, ...]:
    """The metrics a ``metric_rank`` rule ranks by (empty for ``constant``)."""
    function = rule.severity_function
    if function.type != SeverityFunctionType.METRIC_RANK:
        return ()
    assert function.metric is not None
    return (function.metric,) if function.tie_breaker is None else (function.metric, function.tie_breaker)


def _rank_key(rule: FindingRule, by_name: dict[str, MetricRecord], target_id: str) -> tuple[Any, ...]:
    """Worst first: the metric in its direction, the tie-breaker likewise, then the stable target id."""
    function = rule.severity_function
    sign = -1.0 if function.direction == MetricRankDirection.HIGHER_IS_WORSE else 1.0
    key: list[Any] = []
    for metric_name in _rank_metrics(rule):
        value = by_name[metric_name].value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuleEngineError(f"rank metric must be numeric in {rule.rule_id}: {metric_name}")
        key.append(sign * float(value))
    key.append(target_id)
    return tuple(key)


def load_rule_catalog(path: str | Path) -> LoadedRuleCatalog:
    """Load and content-address one strict YAML catalog."""

    catalog_path = Path(path).resolve()
    if not catalog_path.is_file():
        raise RuleEngineError(f"rule catalog is missing: {catalog_path}")
    try:
        raw = load_portable_yaml(catalog_path)
    except (ValueError, yaml.YAMLError) as error:
        raise RuleEngineError(f"invalid rule catalog YAML: {error}") from error
    if not isinstance(raw, dict):
        raise RuleEngineError("rule catalog must be a YAML mapping")
    _validate_no_evaluation_fields(raw, location="rule_catalog")
    adapted = dict(raw)
    raw_rules = raw.get("rules")
    if isinstance(raw_rules, list):
        adapted_rules: list[Any] = []
        try:
            for raw_rule in raw_rules:
                if not isinstance(raw_rule, dict):
                    adapted_rules.append(raw_rule)
                    continue
                rule = dict(raw_rule)
                rule["signal_family"] = SignalFamily(rule.get("signal_family"))
                rule["target_type"] = TargetType(rule.get("target_type"))
                rule["source_basis"] = SourceBasis(rule.get("source_basis"))
                severity = rule.get("severity_function")
                if isinstance(severity, dict):
                    rule["severity_function"] = {
                        **severity,
                        "type": SeverityFunctionType(severity.get("type")),
                        "value": Severity(severity.get("value")),
                        # S051: the metric_rank direction (absent for constant rules).
                        **({"direction": MetricRankDirection(severity.get("direction"))}
                           if "direction" in severity else {}),
                    }
                adapted_rules.append(rule)
        except (TypeError, ValueError) as error:
            raise RuleEngineError(f"invalid rule catalog enum: {error}") from error
        adapted["rules"] = adapted_rules
    try:
        source = RuleCatalogSource.model_validate(adapted)
    except ValueError as error:
        raise RuleEngineError(f"invalid rule catalog: {error}") from error
    _validate_catalog_semantics(source)
    content_hash = sha256_json(source)
    identity = RuleCatalogIdentity(
        schema_version=RULE_CATALOG_SCHEMA_VERSION,
        catalog_id=stable_id(
            "rule_catalog",
            {
                "catalog_name": source.catalog_name,
                "catalog_version": source.catalog_version,
                "content_hash": content_hash,
            },
        ),
        catalog_name=source.catalog_name,
        catalog_version=source.catalog_version,
        content_hash=content_hash,
        rule_count=len(source.rules),
    )
    rule_hashes = {
        (rule.rule_id, rule.rule_version): sha256_json(rule)
        for rule in source.rules
    }
    return LoadedRuleCatalog(
        source=source,
        identity=identity,
        rule_hashes=rule_hashes,
    )


def _validate_metric_value(record: MetricRecord) -> None:
    value = record.value
    valid = {
        MetricValueType.INTEGER: (
            isinstance(value, int) and not isinstance(value, bool)
        ),
        MetricValueType.FLOAT: (
            isinstance(value, float) and not isinstance(value, bool)
        ),
        MetricValueType.BOOLEAN: isinstance(value, bool),
        MetricValueType.STRING: isinstance(value, str),
        MetricValueType.OBJECT: isinstance(value, dict),
    }[record.value_type]
    if not valid:
        raise RuleEngineError(
            f"metric value_type does not match value: {record.metric_id}"
        )


def _validate_metrics(records: list[MetricRecord]) -> str:
    if not records:
        raise RuleEngineError("metrics.jsonl must contain at least one record")
    corpus_ids = {record.corpus_id for record in records}
    if len(corpus_ids) != 1:
        raise RuleEngineError("metrics.jsonl must contain exactly one corpus")
    metric_ids = [record.metric_id for record in records]
    if len(metric_ids) != len(set(metric_ids)):
        raise RuleEngineError("metrics.jsonl contains duplicate metric_id values")
    keys: set[tuple[MetricFamily, TargetType, str, str]] = set()
    for record in records:
        _validate_no_evaluation_fields(
            record.model_dump(mode="json"),
            location=f"metric[{record.metric_id}]",
        )
        if record.metric_family == MetricFamily.RETRIEVAL:
            raise RuleEngineError(
                "retrieval-family metrics are disabled at the S004 boundary"
            )
        expected_family = _METRIC_FAMILY_BY_NAME.get(record.metric_name)
        if expected_family is None:
            raise RuleEngineError(
                f"unsupported metric at the S004 boundary: {record.metric_name}"
            )
        if record.metric_family != expected_family:
            raise RuleEngineError(
                f"metric family does not match registered metric: {record.metric_id}"
            )
        if record.target_type not in _TARGET_TYPES_BY_METRIC[record.metric_name]:
            raise RuleEngineError(
                f"metric target does not match registered metric: {record.metric_id}"
            )
        if (
            record.evaluator_version
            != _EVALUATOR_VERSION_BY_METRIC[record.metric_name]
        ):
            raise RuleEngineError(
                f"metric evaluator is not authorized: {record.metric_id}"
            )
        _validate_metric_value(record)
        key = (
            record.metric_family,
            record.target_type,
            record.target_id,
            record.metric_name,
        )
        if key in keys:
            raise RuleEngineError(
                "duplicate metric name for family/target: "
                f"{record.metric_name}/{record.target_id}"
            )
        keys.add(key)
    return next(iter(corpus_ids))


def _compare(value: Any, condition: Any) -> bool:
    operator = next(
        name
        for name in ("eq", "ne", "lt", "lte", "gt", "gte")
        if getattr(condition, name) is not None
    )
    threshold = getattr(condition, operator)
    if operator in {"eq", "ne"}:
        if isinstance(value, bool) or isinstance(threshold, bool):
            equal = type(value) is type(threshold) and value == threshold
        elif (
            isinstance(value, (int, float))
            and isinstance(threshold, (int, float))
        ):
            equal = float(value) == float(threshold)
        else:
            equal = type(value) is type(threshold) and value == threshold
        return equal if operator == "eq" else not equal
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
    ):
        raise RuleEngineError(
            f"ordered comparator {operator} requires numeric values"
        )
    if operator == "lt":
        return value < threshold
    if operator == "lte":
        return value <= threshold
    if operator == "gt":
        return value > threshold
    return value >= threshold


def _finding_target_provenance(
    records: list[MetricRecord],
) -> TargetPathProvenance:
    provenances = [record.target_provenance for record in records]
    if not provenances or any(item is None for item in provenances):
        raise RuleEngineError(
            "source metrics lack canonical target path provenance"
        )
    first = provenances[0]
    assert first is not None
    if any(item != first for item in provenances[1:]):
        raise RuleEngineError("source metrics disagree on target path provenance")
    return first


def _observability(
    *,
    catalog: RuleCatalogIdentity,
    corpus_id: str,
    metrics_artifact_hash: str,
    finding_count: int,
    execution_count: int,
    created_at: datetime,
) -> tuple[AuditEvent, list[TraceEvent]]:
    identity = {
        "corpus_id": corpus_id,
        "rule_catalog_id": catalog.catalog_id,
        "metrics_artifact_hash": metrics_artifact_hash,
        "stage": "finding_generation",
    }
    trace_id = stable_id("trace", identity)
    session_id = stable_id("session", identity)
    audit = AuditEvent(
        audit_event_id=stable_id(
            "audit",
            {**identity, "action": "execute_deterministic_rules"},
        ),
        session_id=session_id,
        trace_id=trace_id,
        actor="deterministic_rule_engine",
        action="execute_deterministic_rules",
        resource=catalog.catalog_id,
        result="completed",
        timestamp=created_at,
        metadata={
            "finding_count": finding_count,
            "execution_count": execution_count,
            "metrics_artifact_hash": metrics_artifact_hash,
            "rule_catalog_content_hash": catalog.content_hash,
        },
    )
    names = (
        "finding_generation.start",
        "finding_generation.rules",
        "finding_generation.write_artifacts",
        "finding_generation.complete",
    )
    root_span_id = stable_id("span", {**identity, "name": names[0]})
    traces = [
        TraceEvent(
            trace_event_id=stable_id(
                "trace_event",
                {"trace_id": trace_id, "name": name},
            ),
            trace_id=trace_id,
            parent_span_id=None if name == names[0] else root_span_id,
            span_id=stable_id("span", {**identity, "name": name}),
            name=name,
            event_type="span",
            started_at=created_at,
            ended_at=created_at,
            status=RunStatus.COMPLETED,
            attributes={
                "rule_catalog_id": catalog.catalog_id,
                "finding_count": finding_count,
                "execution_count": execution_count,
            },
        )
        for name in names
    ]
    return audit, traces


def _append_by_id(existing: list[Any], additions: list[Any], field: str) -> list[Any]:
    result = list(existing)
    known = {getattr(record, field) for record in existing}
    for record in additions:
        identifier = getattr(record, field)
        if identifier not in known:
            result.append(record)
            known.add(identifier)
    return result


def run_rules(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    catalog_path: str | Path,
    created_at: datetime | None = None,
) -> RuleEvaluationResult:
    """Execute a validated rule catalog over deterministic metric records."""

    observation_time = created_at or datetime.now(UTC).replace(microsecond=0)
    if observation_time.tzinfo is None:
        raise RuleEngineError("created_at must include a timezone")
    source = Path(input_dir).resolve()
    destination = Path(output_dir).resolve()
    metrics_path = source / _REQUIRED_INPUT
    if not metrics_path.is_file():
        raise RuleEngineError(f"required rule input is missing: {_REQUIRED_INPUT}")
    records = read_jsonl(metrics_path, MetricRecord)
    corpus_id = _validate_metrics(records)
    try:
        metric_set = validate_metric_observation_set(source)
    except DerivationValidationError as error:
        raise RuleEngineError(str(error)) from error
    catalog = load_rule_catalog(catalog_path)
    metrics_artifact_hash = sha256_jsonl(metrics_path)

    grouped: dict[
        tuple[MetricFamily, TargetType, str],
        dict[str, MetricRecord],
    ] = {}
    for record in records:
        grouped.setdefault(
            (record.metric_family, record.target_type, record.target_id),
            {},
        )[record.metric_name] = record

    findings: list[SignalFinding] = []
    executions: list[RuleExecutionLog] = []
    for rule in catalog.source.rules:
        family = MetricFamily(rule.signal_family.value)
        targets = sorted(
            (
                (target_type, target_id, by_name)
                for (metric_family, target_type, target_id), by_name in grouped.items()
                if metric_family == family and target_type == rule.target_type
            ),
            key=lambda item: (item[0].value, item[1]),
        )
        rule_hash = catalog.rule_hashes[(rule.rule_id, rule.rule_version)]
        # S051: the metrics one rule/target evaluation uses are the conditions'
        # and, for a metric_rank rule, the rank metrics; the rank of every
        # matched target within the rule is computed before its finding is built.
        used_metrics = sorted({*rule.conditions, *_rank_metrics(rule)})
        rank_by_target: dict[str, int] = {}
        if rule.severity_function.type == SeverityFunctionType.METRIC_RANK:
            matched_targets = [
                (target_id, by_name) for _target_type, target_id, by_name in targets
                if rule.enabled and not set(used_metrics) - set(by_name)
                and all(_compare(by_name[name].value, condition) for name, condition in rule.conditions.items())
            ]
            matched_targets.sort(key=lambda item: _rank_key(rule, item[1], item[0]))
            rank_by_target = {target_id: rank for rank, (target_id, _by_name) in enumerate(matched_targets)}
        for target_type, target_id, by_name in targets:
            missing = sorted(set(used_metrics) - set(by_name))
            source_records = [
                by_name[name] for name in used_metrics if name in by_name
            ]
            source_metric_ids = sorted(
                record.metric_id for record in source_records
            )
            matched = (
                rule.enabled
                and not missing
                and all(
                    _compare(by_name[name].value, condition)
                    for name, condition in rule.conditions.items()
                )
            )
            generated_ids: list[str] = []
            if matched:
                target_provenance = _finding_target_provenance(source_records)
                finding_id = stable_id(
                    "finding",
                    {
                        "corpus_id": corpus_id,
                        "metric_observation_set_id": metric_set.set_id,
                        "rule_catalog_id": catalog.identity.catalog_id,
                        "rule_content_hash": rule_hash,
                        "target_type": target_type.value,
                        "target_id": target_id,
                        "source_metric_ids": source_metric_ids,
                        "target_provenance": target_provenance.model_dump(
                            mode="json"
                        ),
                    },
                )
                finding = SignalFinding(
                    finding_id=finding_id,
                    metric_observation_set_id=metric_set.set_id,
                    finding_set_input_id=metric_set.set_id,
                    corpus_id=corpus_id,
                    rule_id=rule.rule_id,
                    rule_version=rule.rule_version,
                    finding_type=rule.finding_type,
                    signal_family=rule.signal_family,
                    target_type=target_type,
                    target_id=target_id,
                    path=target_provenance.path,
                    severity=rule.severity_function.value,
                    source_metric_ids=source_metric_ids,
                    rationale=rule.rationale,
                    created_at=observation_time,
                    target_provenance=target_provenance,
                    priority=rank_by_target.get(target_id),
                    metadata={
                        "rule_catalog_id": catalog.identity.catalog_id,
                        "rule_catalog_content_hash": catalog.identity.content_hash,
                        "rule_content_hash": rule_hash,
                        "metrics_artifact_hash": metrics_artifact_hash,
                        "metric_observation_set_id": metric_set.set_id,
                        "rule_engine_version": RULE_ENGINE_VERSION,
                    },
                )
                findings.append(finding)
                generated_ids.append(finding_id)
            executions.append(
                RuleExecutionLog(
                    rule_execution_id=stable_id(
                        "rule_execution",
                        {
                            "corpus_id": corpus_id,
                            "rule_catalog_id": catalog.identity.catalog_id,
                            "rule_content_hash": rule_hash,
                            "target_type": target_type.value,
                            "target_id": target_id,
                            "source_metric_ids": source_metric_ids,
                        },
                    ),
                    corpus_id=corpus_id,
                    rule_catalog_id=catalog.identity.catalog_id,
                    rule_catalog_content_hash=catalog.identity.content_hash,
                    metrics_artifact_hash=metrics_artifact_hash,
                    rule_id=rule.rule_id,
                    rule_version=rule.rule_version,
                    rule_content_hash=rule_hash,
                    target_type=target_type,
                    target_id=target_id,
                    enabled=rule.enabled,
                    matched=matched,
                    source_metric_ids=source_metric_ids,
                    missing_metric_names=missing,
                    execution_time_ms=0.0,
                    generated_finding_ids=generated_ids,
                    created_at=observation_time,
                    metadata={
                        "rule_engine_version": RULE_ENGINE_VERSION,
                        "timing_mode": "deterministic_not_measured",
                    },
                )
            )

    findings.sort(
        key=lambda item: (
            item.rule_id,
            item.rule_version,
            item.target_type.value,
            item.target_id,
            item.finding_id,
        )
    )
    executions.sort(
        key=lambda item: (
            item.rule_id,
            item.rule_version,
            item.target_type.value,
            item.target_id,
            item.rule_execution_id,
        )
    )
    audit_path = source / "audit_log.jsonl"
    trace_path = source / "trace_events.jsonl"
    existing_audits = (
        read_jsonl(audit_path, AuditEvent) if audit_path.is_file() else []
    )
    existing_traces = (
        read_jsonl(trace_path, TraceEvent) if trace_path.is_file() else []
    )
    audit, traces = _observability(
        catalog=catalog.identity,
        corpus_id=corpus_id,
        metrics_artifact_hash=metrics_artifact_hash,
        finding_count=len(findings),
        execution_count=len(executions),
        created_at=observation_time,
    )

    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "rule_catalog_identity.json", catalog.identity)
    write_jsonl(destination / "signal_findings.jsonl", findings)
    write_jsonl(destination / "rule_execution_log.jsonl", executions)
    write_jsonl(
        destination / "audit_log.jsonl",
        _append_by_id(existing_audits, [audit], "audit_event_id"),
    )
    write_jsonl(
        destination / "trace_events.jsonl",
        _append_by_id(existing_traces, traces, "trace_event_id"),
    )
    compile_finding_derivation(
        input_dir=source,
        output_dir=destination,
        catalog=catalog.identity,
        findings=findings,
        created_at=observation_time,
        rule_engine_version=RULE_ENGINE_VERSION,
    )
    return RuleEvaluationResult(
        catalog=catalog.identity,
        findings=findings,
        executions=executions,
        output_dir=destination,
    )
