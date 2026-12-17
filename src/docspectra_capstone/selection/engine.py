"""Deterministic, fail-closed finding selection."""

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
    CandidateFindingProvenance,
    CandidateSelectionReport,
    ImprovementCandidate,
    RunStatus,
    SelectionConfigSource,
    SelectionPolicyIdentity,
    SignalFinding,
    TargetScope,
    TraceEvent,
)
from docspectra_capstone.contracts.core import (
    CandidateStatus,
    Severity,
    SignalFamily,
    TargetType,
)
from docspectra_capstone.contracts.selection import (
    DEDUPLICATION_SCOPE_LANE_UNIT_V1,
    FILL_POLICY_PER_RULE_QUOTA,
)
from docspectra_capstone.derivation import (
    DerivationValidationError,
    compile_selection_derivation,
    validate_finding_set,
)
from docspectra_capstone.link_policy import (
    PLAN_RECORD_FILE,
    LinkPair,
    LinkPairPlan,
)
from docspectra_capstone.selection_control import (
    CONTROL_RECORD_FILE,
    CONTROL_RECORD_FILE_V2,
    SelectionControl,
    SelectionControlV2,
    apply_selection_control,
    apply_selection_control_v2,
)
from docspectra_capstone.selection.lightweight_density import (
    DIAGNOSTICS_FILE,
    MODEL_NAME,
    MODEL_VERSION,
    POLICY,
    SPACY_VERSION,
    DensitySource,
    rank_lightweight,
)
from docspectra_capstone.oracle_support import (
    FILTER_RECORD_FILE,
    OracleSupportTargets,
    oracle_support_filter,
)

SELECTION_CONFIG_SCHEMA_VERSION = "docspectra.selection_config.v1"
SELECTION_REPORT_SCHEMA_VERSION = "docspectra.candidate_selection_report.v1"
SELECTION_ENGINE_VERSION = "deterministic-finding-selection-v2"
_REQUIRED_INPUT = "signal_findings.jsonl"
_FORBIDDEN_FIELD_TOKENS = {
    "audit_label",
    "gold_answer",
    "held_out",
    "outcome",
    "query",
    "question",
    "retrieval",
    "retrieved_context",
    "score",
    "support_mapping",
    "support_membership",
}
_REQUIRED_FINDING_METADATA = {
    "rule_catalog_id",
    "rule_catalog_content_hash",
    "rule_content_hash",
    "metrics_artifact_hash",
}


class FindingSelectionError(ValueError):
    """Raised when selection policy, input, or execution is invalid."""


@dataclass(frozen=True)
class LoadedSelectionPolicy:
    source: SelectionConfigSource
    identity: SelectionPolicyIdentity


@dataclass(frozen=True)
class FindingSelectionResult:
    policy: SelectionPolicyIdentity
    candidates: list[ImprovementCandidate]
    report: CandidateSelectionReport
    output_dir: Path


def _normalized_field(value: str) -> str:
    return "_".join(value.casefold().replace("-", "_").split())


def _validate_no_evaluation_fields(value: Any, *, location: str) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = _normalized_field(str(key))
            if any(token in normalized for token in _FORBIDDEN_FIELD_TOKENS):
                raise FindingSelectionError(
                    f"forbidden evaluation-bearing field at {location}: {key}"
                )
            _validate_no_evaluation_fields(nested, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            _validate_no_evaluation_fields(
                nested,
                location=f"{location}[{index}]",
            )


def load_selection_policy(path: str | Path) -> LoadedSelectionPolicy:
    """Load, validate, and content-address one strict selection policy."""

    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FindingSelectionError(f"selection config is missing: {config_path}")
    try:
        raw = load_portable_yaml(config_path)
    except (ValueError, yaml.YAMLError) as error:
        raise FindingSelectionError(f"invalid selection config YAML: {error}") from error
    if not isinstance(raw, dict):
        raise FindingSelectionError("selection config must be a YAML mapping")
    adapted = dict(raw)
    try:
        adapted["minimum_severity"] = Severity(raw.get("minimum_severity"))
        weights = raw.get("severity_weights")
        if isinstance(weights, dict):
            adapted["severity_weights"] = {
                Severity(key): value for key, value in weights.items()
            }
        lane_budgets = raw.get("max_candidates_per_lane")
        if isinstance(lane_budgets, dict):
            adapted["max_candidates_per_lane"] = {
                SignalFamily(key): value for key, value in lane_budgets.items()
            }
        source = SelectionConfigSource.model_validate(adapted)
    except (TypeError, ValueError) as error:
        raise FindingSelectionError(f"invalid selection config: {error}") from error
    if source.schema_version != SELECTION_CONFIG_SCHEMA_VERSION:
        raise FindingSelectionError(
            f"unsupported selection config schema: {source.schema_version}"
        )
    content_hash = sha256_json(source)
    identity = SelectionPolicyIdentity(
        schema_version=SELECTION_CONFIG_SCHEMA_VERSION,
        policy_id=stable_id(
            "selection_policy",
            {
                "policy_name": source.policy_name,
                "policy_version": source.policy_version,
                "content_hash": content_hash,
            },
        ),
        policy_name=source.policy_name,
        policy_version=source.policy_version,
        content_hash=content_hash,
    )
    return LoadedSelectionPolicy(source=source, identity=identity)


def _validate_findings(findings: list[SignalFinding]) -> str | None:
    corpus_ids = {finding.corpus_id for finding in findings}
    if len(corpus_ids) > 1:
        raise FindingSelectionError(
            "signal_findings.jsonl must contain at most one corpus"
        )
    finding_ids = [finding.finding_id for finding in findings]
    if len(finding_ids) != len(set(finding_ids)):
        raise FindingSelectionError(
            "signal_findings.jsonl contains duplicate finding_id values"
        )
    for finding in findings:
        payload = finding.model_dump(mode="json")
        _validate_no_evaluation_fields(
            payload,
            location=f"finding[{finding.finding_id}]",
        )
        missing = sorted(_REQUIRED_FINDING_METADATA - set(finding.metadata))
        if missing:
            raise FindingSelectionError(
                f"finding provenance is incomplete for {finding.finding_id}: "
                + ", ".join(missing)
            )
        if finding.source_metric_ids != sorted(finding.source_metric_ids):
            raise FindingSelectionError(
                f"finding source_metric_ids are not sorted: {finding.finding_id}"
            )
        if finding.target_provenance is None:
            raise FindingSelectionError(
                f"finding target provenance is missing: {finding.finding_id}"
            )
    return next(iter(corpus_ids), None)


def _deduplication_key(finding: SignalFinding, scope_policy: str = "lane_path_v1") -> tuple[str, ...]:
    if scope_policy == DEDUPLICATION_SCOPE_LANE_UNIT_V1:
        # S051 lane_unit_v1: one candidate per (lane, rule, object) -- page
        # rules by authored path, unit and section rules by their target id.
        scope = (finding.path or "") if finding.target_type is TargetType.PAGE \
            else f"{finding.target_type.value}:{finding.target_id}"
        return finding.signal_family.value, finding.rule_id, scope
    scope = finding.path or f"{finding.target_type.value}:{finding.target_id}"
    return finding.signal_family.value, scope


def _priority(
    findings: list[SignalFinding],
    policy: SelectionConfigSource,
) -> int:
    return max(policy.severity_weights[finding.severity] for finding in findings)


def _provenance(
    finding: SignalFinding,
    *,
    finding_set_id: str,
) -> CandidateFindingProvenance:
    metadata = finding.metadata
    try:
        return CandidateFindingProvenance(
            finding_id=finding.finding_id,
            rule_id=finding.rule_id,
            rule_version=finding.rule_version,
            finding_type=finding.finding_type,
            target_type=finding.target_type,
            target_id=finding.target_id,
            source_metric_ids=finding.source_metric_ids,
            rule_catalog_id=str(metadata["rule_catalog_id"]),
            rule_catalog_content_hash=str(metadata["rule_catalog_content_hash"]),
            rule_content_hash=str(metadata["rule_content_hash"]),
            metrics_artifact_hash=str(metadata["metrics_artifact_hash"]),
            metric_observation_set_id=finding.metric_observation_set_id,
            finding_set_id=finding_set_id,
            target_provenance=finding.target_provenance,
        )
    except ValueError as error:
        raise FindingSelectionError(
            f"invalid finding provenance for {finding.finding_id}: {error}"
        ) from error


def _candidate_from_group(
    findings: list[SignalFinding],
    *,
    policy: LoadedSelectionPolicy,
    finding_set_id: str,
) -> ImprovementCandidate:
    ordered = sorted(
        findings,
        key=lambda item: (
            -policy.source.severity_weights[item.severity],
            item.finding_type,
            item.target_type.value,
            item.target_id,
            item.finding_id,
        ),
    )
    primary = ordered[0]
    finding_ids = sorted(finding.finding_id for finding in findings)
    finding_by_id = {finding.finding_id: finding for finding in findings}
    issue_type = policy.source.candidate_type_by_finding_type.get(
        primary.finding_type
    )
    if issue_type is None:
        raise FindingSelectionError(
            f"selection policy has no candidate type for {primary.finding_type}"
        )
    if (
        primary.target_provenance is None
        or primary.target_provenance.scope != TargetScope.DOCUMENT
        or not primary.path
    ):
        raise FindingSelectionError(
            "non-authorable target reached candidate construction"
        )
    scope = primary.path
    identity = {
        "corpus_id": primary.corpus_id,
        "selection_policy_id": policy.identity.policy_id,
        "finding_set_id": finding_set_id,
        "lane": primary.signal_family.value,
        "scope": scope,
        "finding_ids": finding_ids,
    }
    return ImprovementCandidate(
        candidate_id=stable_id("candidate", identity),
        finding_ids=finding_ids,
        finding_provenance=[
            _provenance(
                finding_by_id[finding_id],
                finding_set_id=finding_set_id,
            )
            for finding_id in finding_ids
        ],
        corpus_id=primary.corpus_id,
        lane=primary.signal_family,
        path=primary.path,
        target_id=primary.target_id,
        issue_type=issue_type,
        objective=policy.source.objective_by_candidate_type[issue_type],
        required_evidence=policy.source.required_evidence_by_candidate_type[
            issue_type
        ],
        priority=_priority(findings, policy.source),
        selection_reason=(
            "Selected by severity-only priority after lane/path deduplication "
            "and deterministic candidate budgets."
        ),
        selection_policy_id=policy.identity.policy_id,
        selection_policy_content_hash=policy.identity.content_hash,
        finding_set_id=finding_set_id,
        selection_set_input_id=finding_set_id,
        all_target_ids=sorted(
            {finding.target_id for finding in findings}
        ),
        all_target_binding_ids=sorted(
            {
                finding.target_provenance.target_binding_id
                for finding in findings
                if finding.target_provenance is not None
                and finding.target_provenance.target_binding_id is not None
            }
        ),
        status=CandidateStatus.PENDING,
        target_provenance=primary.target_provenance,
        metadata={
            "selection_engine_version": SELECTION_ENGINE_VERSION,
            "deduplication_scope": policy.source.deduplication_scope,
            "primary_finding_id": primary.finding_id,
        },
    )


LINK_PAIR_ISSUE_TYPE = "navigation_improvement"
LINK_PAIR_PRIORITY_BASE = 10_000
UNFOUNDED_PAIR = "unfounded_pair"


def _candidate_for_link_pair(
    pair: LinkPair,
    rank: int,
    findings: list[SignalFinding],
    *,
    policy: LoadedSelectionPolicy,
    finding_set_id: str,
    policy_name: str,
) -> ImprovementCandidate:
    """S038: one candidate per planned pair, on the source page's own findings.

    The findings are the source page's (structural family first, else any
    family on the page) so authorability's path/provenance binding holds;
    the lane is the structural lane the arms run; the priority descends with
    the plan rank so the lane's own ordering keeps plan order; the pair
    travels in ``metadata.link_pair`` and joins the candidate identity, so
    two pairs of one source page are two candidates.
    """
    base = _candidate_from_group(findings, policy=policy, finding_set_id=finding_set_id)
    if base.path != pair.source:
        raise FindingSelectionError("link pair findings are not on the source page")
    link_pair = {
        "policy": policy_name,
        "source": pair.source, "target": pair.target, "name": pair.name,
        "mention_count": pair.mention_count, "anchor_line": pair.anchor_line,
        "anchor_text": pair.anchor_text, "href": pair.href, "plan_rank": rank,
        "target_title": pair.target_title, "target_excerpt": pair.target_excerpt,
    }
    identity = {
        "corpus_id": base.corpus_id,
        "selection_policy_id": policy.identity.policy_id,
        "finding_set_id": finding_set_id,
        "lane": SignalFamily.STRUCTURAL.value,
        "scope": pair.source,
        "finding_ids": base.finding_ids,
        "link_pair": {"target": pair.target, "anchor_line": pair.anchor_line, "name": pair.name},
    }
    return ImprovementCandidate.model_validate({
        **base.model_dump(),
        "candidate_id": stable_id("candidate", identity),
        "lane": SignalFamily.STRUCTURAL,
        "issue_type": LINK_PAIR_ISSUE_TYPE,
        "objective": (f"Link the mention of `{pair.name}` on this page to the page it names, "
                      f"`{pair.target}`."),
        "required_evidence": policy.source.required_evidence_by_candidate_type[LINK_PAIR_ISSUE_TYPE],
        "priority": LINK_PAIR_PRIORITY_BASE - rank,
        "selection_reason": "Selected by the experiment's link policy plan (S038); plan rank sets the priority.",
        "metadata": {**base.metadata, "link_pair": link_pair},
    })


def link_pair_candidates(
    plan: LinkPairPlan,
    findings: list[SignalFinding],
    *,
    policy: LoadedSelectionPolicy,
    finding_set_id: str,
) -> tuple[list[ImprovementCandidate], list[dict]]:
    """The plan's pairs as candidates in plan order, and the pairs no finding founds."""
    by_path: dict[str, list[SignalFinding]] = {}
    for finding in findings:
        if finding.path:
            by_path.setdefault(finding.path, []).append(finding)
    candidates: list[ImprovementCandidate] = []
    unfounded: list[dict] = []
    for rank, pair in enumerate(plan.pairs, start=1):
        on_page = by_path.get(pair.source, [])
        structural = [item for item in on_page if item.signal_family is SignalFamily.STRUCTURAL]
        chosen = structural or on_page
        if not chosen:
            unfounded.append({"rank": rank, "source": pair.source, "target": pair.target, "reason": UNFOUNDED_PAIR})
            continue
        candidates.append(_candidate_for_link_pair(pair, rank, chosen, policy=policy, finding_set_id=finding_set_id,
                                                   policy_name=plan.policy.name))
    return candidates, unfounded


def _candidate_order(candidate: ImprovementCandidate) -> tuple[Any, ...]:
    return (
        -candidate.priority,
        candidate.lane.value,
        candidate.path,
        candidate.target_id,
        candidate.candidate_id,
    )


def _within_rule_order(candidate: ImprovementCandidate, finding_by_id: dict[str, SignalFinding]) -> tuple[Any, ...]:
    """S051: the rule engine's rank (metric_rank rules), then the stable id order."""
    primary = finding_by_id[str(candidate.metadata["primary_finding_id"])]
    rank = primary.priority if primary.priority is not None else 0
    return (rank, candidate.path, candidate.target_id, candidate.candidate_id)


def per_rule_quota_candidates(
    ranked: list[ImprovementCandidate],
    findings: list[SignalFinding],
    *,
    quotas: dict[str, int | None],
) -> tuple[list[ImprovementCandidate], list[ImprovementCandidate]]:
    """S051 ``per_rule_quota``: re-prioritize within each rule and fill every rule to its quota.

    Within a rule the order is the finding's ``priority`` (the metric rank,
    0 = worst) then the stable id order; the candidate's ``priority`` becomes
    ``max(quota - rank, 0)``, so the lane's existing ``-priority`` ordering
    reproduces the selector's order and every selected candidate has
    priority >= 1. Ranking never crosses rules; a rule absent from the quota
    map has quota 0 and contributes nothing; a rule with quota ``null`` has
    no quota -- every one of its candidates is selected (its effective quota
    is its candidate count, so priorities stay >= 1) and only the lane cap
    bounds it. Returns (re-prioritized ranked list, selected list) in
    candidate order.
    """
    finding_by_id = {finding.finding_id: finding for finding in findings}
    by_rule: dict[str, list[ImprovementCandidate]] = {}
    for candidate in ranked:
        primary = finding_by_id[str(candidate.metadata["primary_finding_id"])]
        by_rule.setdefault(primary.rule_id, []).append(candidate)
    reprioritized: list[ImprovementCandidate] = []
    selected: list[ImprovementCandidate] = []
    for rule_id in sorted(by_rule):
        ordered = sorted(by_rule[rule_id], key=lambda item: _within_rule_order(item, finding_by_id))
        configured = quotas.get(rule_id, 0)
        quota = len(ordered) if configured is None else configured
        for rank, candidate in enumerate(ordered):
            primary = finding_by_id[str(candidate.metadata["primary_finding_id"])]
            updated = ImprovementCandidate.model_validate({
                **candidate.model_dump(),
                "priority": max(quota - rank, 0),
                "selection_reason": (
                    "Selected by per-rule quota (S051): ranked within its rule by the finding's metric rank, "
                    "then stable id; filled to the rule's quota."),
                "metadata": {**candidate.metadata, "rule_id": rule_id, "target_type": primary.target_type.value,
                             "rank_within_rule": rank, "rule_quota": configured},
            })
            reprioritized.append(updated)
            if rank < quota:
                selected.append(updated)
    reprioritized.sort(key=_candidate_order)
    selected.sort(key=_candidate_order)
    return reprioritized, selected


def _observability(
    *,
    policy: SelectionPolicyIdentity,
    corpus_id: str | None,
    findings_hash: str,
    findings_count: int,
    candidate_count: int,
    created_at: datetime,
) -> tuple[AuditEvent, list[TraceEvent]]:
    identity = {
        "corpus_id": corpus_id,
        "selection_policy_id": policy.policy_id,
        "findings_artifact_hash": findings_hash,
        "stage": "candidate_selection",
    }
    trace_id = stable_id("trace", identity)
    session_id = stable_id("session", identity)
    audit = AuditEvent(
        audit_event_id=stable_id(
            "audit",
            {**identity, "action": "select_improvement_candidates"},
        ),
        session_id=session_id,
        trace_id=trace_id,
        actor="deterministic_finding_selector",
        action="select_improvement_candidates",
        resource=policy.policy_id,
        result="completed",
        timestamp=created_at,
        metadata={
            "finding_count": findings_count,
            "candidate_count": candidate_count,
            "selection_policy_content_hash": policy.content_hash,
        },
    )
    names = (
        "candidate_selection.start",
        "candidate_selection.deduplicate",
        "candidate_selection.rank",
        "candidate_selection.budget",
        "candidate_selection.write_artifacts",
        "candidate_selection.complete",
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
                "selection_policy_id": policy.policy_id,
                "finding_count": findings_count,
                "candidate_count": candidate_count,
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


def run_selection(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    created_at: datetime | None = None,
    oracle_targets: OracleSupportTargets | None = None,
    link_plan: LinkPairPlan | None = None,
    selection_control: SelectionControl | SelectionControlV2 | None = None,
    density_source: DensitySource | None = None,
) -> FindingSelectionResult:
    """Deduplicate, rank, and budget typed findings deterministically.

    S023c: with ``selection_control`` (the ``random_selection_control``
    condition of EXP-2L only; never together with the oracle filter or a
    link plan) the severity selection is made as usual and then the control
    lane's selected candidates are replaced by a seeded uniform sample of
    the same size from that lane's whole ranked pool
    (``apply_selection_control``); the control record goes to the output
    directory and the report metadata carries the label.

    S037: with ``oracle_targets`` (the oracle ceiling arm only) the ranked
    candidate list is filtered to the support target documents before the
    budget cut; the filter record and the oracle label go to the output
    directory and the report metadata. Without it this path is unchanged.

    S038: with ``link_plan`` (EXP-4 only; never together with
    ``oracle_targets``) the structural lane's ranked candidates are replaced
    by the plan's pairs in plan order (``link_pair_candidates``); the other
    lanes' candidates are kept; the plan record goes to the output directory
    and the report metadata carries the policy name.

    S051: a policy with ``fill_policy: per_rule_quota`` fills every rule to
    its quota by the within-rule order (``per_rule_quota_candidates``)
    instead of the global severity fill, and ``deduplication_scope:
    lane_unit_v1`` groups unit and section findings by object; a
    ``SelectionControlV2`` (E-EXP5 control conditions) replaces the control
    lane's selection rule by rule under its frame
    (``apply_selection_control_v2``). Without these the stage is
    byte-identical to before.
    """
    if oracle_targets is not None and link_plan is not None:
        raise FindingSelectionError("link-policy-oracle-forbidden")
    if selection_control is not None and (oracle_targets is not None or link_plan is not None):
        raise FindingSelectionError("selection-control-arm-forbidden")

    observation_time = created_at or datetime.now(UTC).replace(microsecond=0)
    if observation_time.tzinfo is None:
        raise FindingSelectionError("created_at must include a timezone")
    source = Path(input_dir).resolve()
    destination = Path(output_dir).resolve()
    findings_path = source / _REQUIRED_INPUT
    if not findings_path.is_file():
        raise FindingSelectionError(
            f"required selection input is missing: {_REQUIRED_INPUT}"
        )
    policy = load_selection_policy(config_path)
    if density_source is not None and (
        oracle_targets is not None
        or link_plan is not None
        or selection_control is not None
        or policy.source.fill_policy == FILL_POLICY_PER_RULE_QUOTA
        or policy.source.deduplication_scope != "lane_path_v1"
        or policy.source.priority_factors != ["severity"]
    ):
        raise FindingSelectionError("lightweight-density-requires-historical-severity-policy")
    findings = read_jsonl(findings_path, SignalFinding)
    corpus_id = _validate_findings(findings)
    try:
        finding_set = validate_finding_set(source)
    except DerivationValidationError as error:
        raise FindingSelectionError(str(error)) from error
    findings_hash = sha256_jsonl(findings_path)
    threshold = policy.source.severity_weights[policy.source.minimum_severity]
    eligible = [
        finding
        for finding in findings
        if policy.source.severity_weights[finding.severity] >= threshold
    ]
    authorable_eligible = [
        finding
        for finding in eligible
        if finding.target_provenance is not None
        and finding.target_provenance.scope == TargetScope.DOCUMENT
    ]
    non_authorable = len(eligible) - len(authorable_eligible)
    groups: dict[tuple[str, ...], list[SignalFinding]] = {}
    for finding in authorable_eligible:
        groups.setdefault(_deduplication_key(finding, policy.source.deduplication_scope), []).append(finding)
    ranked = sorted(
        (
            _candidate_from_group(
                group,
                policy=policy,
                finding_set_id=finding_set.set_id,
            )
            for group in groups.values()
        ),
        key=_candidate_order,
    )
    density_record = None
    if density_source is not None:
        if density_source.snapshot.snapshot_id != finding_set.corpus_snapshot_id:
            raise FindingSelectionError("lightweight-density-finding-snapshot")
        paths = {item.path for item in ranked if item.lane == SignalFamily.LIGHTWEIGHT}
        scores = density_source.score(paths)
        ranked, rows = rank_lightweight(ranked, scores)
        density_record = {
            "policy": POLICY,
            "snapshot_id": finding_set.corpus_snapshot_id,
            "source_commit": density_source.snapshot.upstream_source_commit,
            "spacy_version": SPACY_VERSION,
            "model": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "zero_token_pages": sum(score.token_count == 0 for score in scores.values()),
            "zero_verb_pages": sum(score.verb_count == 0 for score in scores.values()),
            "rows": rows,
        }
    oracle_record = None
    oracle_dropped_finding_ids: set[str] = set()
    if oracle_targets is not None:
        filtered = oracle_support_filter(ranked, oracle_targets.target_ids)
        oracle_record = filtered.record(oracle_targets)
        kept_ids = {candidate.candidate_id for candidate in filtered.kept}
        oracle_dropped_finding_ids = {
            finding_id
            for candidate in ranked
            if candidate.candidate_id not in kept_ids
            for finding_id in candidate.finding_ids
        }
        ranked = filtered.kept
    link_record = None
    link_dropped_finding_ids: set[str] = set()
    if link_plan is not None:
        structural_ranked = [item for item in ranked if item.lane is SignalFamily.STRUCTURAL]
        link_candidates, unfounded = link_pair_candidates(
            link_plan, authorable_eligible, policy=policy, finding_set_id=finding_set.set_id)
        link_finding_ids = {fid for item in link_candidates for fid in item.finding_ids}
        link_dropped_finding_ids = {
            fid for item in structural_ranked for fid in item.finding_ids if fid not in link_finding_ids}
        ranked = link_candidates + [item for item in ranked if item.lane is not SignalFamily.STRUCTURAL]
        link_record = {**link_plan.record(), "structural_candidates_replaced": len(structural_ranked),
                       "pairs_replaced": len(link_candidates), "unfounded_pairs": unfounded}
    selected: list[ImprovementCandidate] = []
    lane_counts = {lane: 0 for lane in SignalFamily}
    quotas = policy.source.max_candidates_per_rule or {}
    if policy.source.fill_policy == FILL_POLICY_PER_RULE_QUOTA:
        if oracle_targets is not None or link_plan is not None:
            raise FindingSelectionError("per-rule-quota-arm-forbidden")
        ranked, quota_selected = per_rule_quota_candidates(ranked, authorable_eligible, quotas=quotas)
    else:
        quota_selected = ranked
    for candidate in quota_selected:
        if len(selected) >= policy.source.max_candidates:
            continue
        if (
            lane_counts[candidate.lane]
            >= policy.source.max_candidates_per_lane[candidate.lane]
        ):
            continue
        selected.append(candidate)
        lane_counts[candidate.lane] += 1
    control_record = None
    if isinstance(selection_control, SelectionControlV2):
        if policy.source.fill_policy != FILL_POLICY_PER_RULE_QUOTA:
            raise FindingSelectionError("selection-control-v2-requires-per-rule-quota")
        metrics_hashes = {str(finding.metadata["metrics_artifact_hash"]) for finding in findings}
        if len(metrics_hashes) != 1:
            raise FindingSelectionError("selection-control-v2-metrics-artifact")
        controlled_v2 = apply_selection_control_v2(
            selection_control, ranked=ranked, selected=selected, policy=policy, finding_set=finding_set,
            quotas=quotas, metrics_artifact_hash=next(iter(metrics_hashes)), corpus_id=str(corpus_id),
            engine_version=SELECTION_ENGINE_VERSION)
        control_record = controlled_v2.record(selection_control)
        selected = controlled_v2.selected
        lane_counts = {lane: 0 for lane in SignalFamily}
        for candidate in selected:
            lane_counts[candidate.lane] += 1
    elif selection_control is not None:
        controlled = apply_selection_control(selection_control, ranked=ranked, selected=selected)
        control_record = controlled.record(selection_control)
        selected = controlled.selected
        lane_counts = {lane: 0 for lane in SignalFamily}
        for candidate in selected:
            lane_counts[candidate.lane] += 1
    if density_source is None:
        selected.sort(key=_candidate_order)
    known_finding_ids = {finding.finding_id for finding in findings}
    # S051: a corpus-frame control candidate carries a synthetic finding that
    # is not in the finding set; the report's finding arithmetic counts the
    # set's findings only (the candidate ids and the control record carry the rest).
    selected_finding_ids = {
        finding_id
        for candidate in selected
        for finding_id in candidate.finding_ids
        if finding_id in known_finding_ids
    }
    below_threshold = len(findings) - len(eligible)
    budget_discarded = (
        len(findings)
        - below_threshold
        - non_authorable
        - len(oracle_dropped_finding_ids)
        - len(link_dropped_finding_ids - selected_finding_ids)
        - len(selected_finding_ids)
    )
    selected_ids = sorted(candidate.candidate_id for candidate in selected)
    selected_candidate_ids = set(selected_ids)
    report_identity = {
        "corpus_id": corpus_id,
        "selection_policy_id": policy.identity.policy_id,
        "findings_artifact_hash": findings_hash,
        "selected_candidate_ids": selected_ids,
    }
    report = CandidateSelectionReport(
        schema_version=SELECTION_REPORT_SCHEMA_VERSION,
        selection_report_id=stable_id("candidate_selection_report", report_identity),
        corpus_id=corpus_id,
        selection_policy_id=policy.identity.policy_id,
        selection_policy_version=policy.identity.policy_version,
        selection_policy_content_hash=policy.identity.content_hash,
        findings_artifact_hash=findings_hash,
        findings_generated=len(findings),
        findings_selected=len(selected_finding_ids),
        findings_discarded=len(findings) - len(selected_finding_ids),
        duplicate_findings_collapsed=max(
            0, len(authorable_eligible) - len(groups)
        ),
        candidate_groups_ranked=len(ranked),
        candidates_created=len(selected),
        # S051: ranked candidates not selected (a corpus-frame control adds
        # synthetic candidates outside ``ranked``; every other path selects a subset).
        candidates_deferred_by_budget=len({item.candidate_id for item in ranked} - selected_candidate_ids),
        candidate_distribution_by_lane=lane_counts,
        discarded_findings_by_reason={
            "below_severity_threshold": below_threshold,
            "non_authorable_scope": non_authorable,
            "candidate_budget": budget_discarded,
            **({"oracle_support_filter": len(oracle_dropped_finding_ids)} if oracle_record is not None else {}),
            **({"link_policy_plan": len(link_dropped_finding_ids - selected_finding_ids)} if link_record is not None else {}),
        },
        selected_candidate_ids=selected_ids,
        created_at=observation_time,
        metadata={"selection_engine_version": SELECTION_ENGINE_VERSION,
                  **({"oracle": True, "leakage": oracle_record["leakage"],
                      "candidate_filter": oracle_record["candidate_filter"],
                      "oracle_candidates_dropped": oracle_record["candidates_dropped"],
                      "oracle_pool_size": oracle_record["pool_size"]} if oracle_record is not None else {}),
                  **({"link_policy": link_record["link_policy"], "pairs_replaced": link_record["pairs_replaced"],
                      "pairs_planned": link_record["pairs_planned"]} if link_record is not None else {}),
                  **({**selection_control.identity,
                      "control_pool_size": control_record.get("pool_size", control_record.get("frame_size")),
                      "control_sample_size": control_record["sample_size"],
                      "control_overlap_with_severity_selection": control_record["overlap_with_severity_selection"]}
                     if control_record is not None else {}),
                  **({"fill_policy": policy.source.fill_policy, "rule_quotas": dict(sorted(quotas.items()))}
                     if policy.source.fill_policy is not None else {})},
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
        policy=policy.identity,
        corpus_id=corpus_id,
        findings_hash=findings_hash,
        findings_count=len(findings),
        candidate_count=len(selected),
        created_at=observation_time,
    )
    destination.mkdir(parents=True, exist_ok=True)
    write_jsonl(destination / "improvement_candidates.jsonl", selected)
    write_json(destination / "candidate_selection_report.json", report)
    if density_record is not None:
        write_json(destination / DIAGNOSTICS_FILE, {
            **density_record,
            "selected_candidate_ids": [candidate.candidate_id for candidate in selected],
        })
    if oracle_record is not None:
        write_json(destination / FILTER_RECORD_FILE, oracle_record)
    if link_record is not None:
        write_json(destination / PLAN_RECORD_FILE, link_record)
    if control_record is not None:
        write_json(destination / (CONTROL_RECORD_FILE_V2 if isinstance(selection_control, SelectionControlV2)
                                  else CONTROL_RECORD_FILE), control_record)
    write_jsonl(
        destination / "audit_log.jsonl",
        _append_by_id(existing_audits, [audit], "audit_event_id"),
    )
    write_jsonl(
        destination / "trace_events.jsonl",
        _append_by_id(existing_traces, traces, "trace_event_id"),
    )
    compile_selection_derivation(
        input_dir=source,
        output_dir=destination,
        policy=policy.identity,
        findings=findings,
        candidates=selected,
        report=report,
        created_at=observation_time,
        selection_engine_version=SELECTION_ENGINE_VERSION,
    )
    return FindingSelectionResult(
        policy=policy.identity,
        candidates=selected,
        report=report,
        output_dir=destination,
    )
