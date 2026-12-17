"""Shared lane protocol with bounded repository-grounded research."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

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
from docspectra_capstone.authoring import (
    AuthorEditorAdapter,
    AuthoringError,
    Negotiator,
    load_authoring_policy,
)
from docspectra_capstone.contracts import (
    AuditEvent,
    AuthoringPolicyIdentity,
    AuthorTransformationManifest,
    AuthorRevisionResponse,
    EditorDecision,
    EvidenceRecord,
    ImprovementCandidate,
    LaneBudgetConfig,
    LaneMetrics,
    LaneMetricTotals,
    LaneMode,
    LaneProtocolConfigSource,
    LaneProtocolIdentity,
    LaneRevisionPlan,
    ModelInvocation,
    PatchWhitespaceNormalizationAudit,
    PatchRevisionAudit,
    NegotiationOutcome,
    NegotiationStatus,
    PatchProposal,
    ResearchFinding,
    ResearcherPolicyIdentity,
    RunStatus,
    TraceEvent,
    WorkflowProvenance,
)
from docspectra_capstone.contracts.core import (
    EditorDecisionType,
    RiskLevel,
    SignalFamily,
)
from docspectra_capstone.contracts.refinement_v2 import RefinementProposalV2
from docspectra_capstone.contracts.metrics import StructuralCondition
from docspectra_capstone.researcher import (
    DeterministicRepositoryResearcher,
    ResearcherError,
    load_researcher_policy,
)
from docspectra_capstone.leakage import (
    RoleLeakageError,
    default_policy_identity,
    validate_no_evaluation_leakage,
    validate_role_artifact,
)
from docspectra_capstone.derivation import (
    DerivationValidationError,
    SELECTION_SET_FILE,
    validate_selection_set,
)

LANE_CONFIG_SCHEMA_VERSION = "docspectra.lane_protocol_config.v1"
LANE_METRICS_SCHEMA_VERSION = "docspectra.lane_metrics.v1"
LANE_REVISION_PLAN_SCHEMA_VERSION = "docspectra.lane_revision_plan.v1"
LANE_ENGINE_VERSION = "repository-research-lane-protocol-v2"
_REQUIRED_INPUT = "improvement_candidates.jsonl"


class LaneExecutionError(ValueError):
    """Raised when a lane config, candidate payload, or run is invalid."""


@dataclass(frozen=True)
class LoadedLaneProtocol:
    source: LaneProtocolConfigSource
    identity: LaneProtocolIdentity


@dataclass(frozen=True)
class LaneExecutionResult:
    protocol: LaneProtocolIdentity
    researcher_policy: ResearcherPolicyIdentity
    authoring_policy: AuthoringPolicyIdentity
    research_findings: list[ResearchFinding]
    evidence_records: list[EvidenceRecord]
    patch_proposals: list[PatchProposal]
    editor_decisions: list[EditorDecision]
    revision_responses: list[AuthorRevisionResponse]
    negotiation_outcomes: list[NegotiationOutcome]
    model_invocations: list[ModelInvocation]
    author_transformations: list[AuthorTransformationManifest]
    patch_revision_audits: list[PatchRevisionAudit]
    revision_plan: LaneRevisionPlan
    metrics: LaneMetrics
    output_dir: Path
    # S050: the v2 proposal rows (``refinement_proposals.v2.jsonl``), empty under v1.
    refinement_proposals_v2: list[RefinementProposalV2] = field(default_factory=list)


REFINEMENT_PROPOSALS_V2_FILE = "refinement_proposals.v2.jsonl"


def load_lane_protocol(path: str | Path) -> LoadedLaneProtocol:
    """Load, strictly validate, and content-address one lane protocol."""

    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise LaneExecutionError(f"lane config is missing: {config_path}")
    try:
        raw = load_portable_yaml(config_path)
    except (ValueError, yaml.YAMLError) as error:
        raise LaneExecutionError(f"invalid lane config YAML: {error}") from error
    if not isinstance(raw, dict):
        raise LaneExecutionError("lane config must be a YAML mapping")
    adapted = dict(raw)
    try:
        adapted["mode"] = LaneMode(raw.get("mode"))
        order = raw.get("combined_order")
        if isinstance(order, list):
            adapted["combined_order"] = [SignalFamily(item) for item in order]
        condition = raw.get("structural_condition")
        if condition is not None:
            adapted["structural_condition"] = StructuralCondition(condition)
        lane_payloads = raw.get("lanes")
        if isinstance(lane_payloads, dict):
            adapted["lanes"] = {
                SignalFamily(name): LaneBudgetConfig.model_validate(payload)
                for name, payload in lane_payloads.items()
            }
        source = LaneProtocolConfigSource.model_validate(adapted)
    except (TypeError, ValueError) as error:
        raise LaneExecutionError(f"invalid lane config: {error}") from error
    if source.schema_version != LANE_CONFIG_SCHEMA_VERSION:
        raise LaneExecutionError(
            f"unsupported lane config schema: {source.schema_version}"
        )
    content_hash = sha256_json(source)
    identity = LaneProtocolIdentity(
        schema_version=LANE_CONFIG_SCHEMA_VERSION,
        protocol_id=stable_id(
            "lane_protocol",
            {
                "protocol_name": source.protocol_name,
                "protocol_version": source.protocol_version,
                "mode": source.mode.value,
                "content_hash": content_hash,
            },
        ),
        protocol_name=source.protocol_name,
        protocol_version=source.protocol_version,
        mode=source.mode,
        content_hash=content_hash,
    )
    return LoadedLaneProtocol(source=source, identity=identity)


def _candidate_order(candidate: ImprovementCandidate) -> tuple[Any, ...]:
    return (
        -candidate.priority,
        candidate.lane.value,
        candidate.path,
        candidate.target_id,
        candidate.candidate_id,
    )


def _validate_candidates(
    candidates: list[ImprovementCandidate],
) -> str | None:
    corpus_ids = {candidate.corpus_id for candidate in candidates}
    if len(corpus_ids) > 1:
        raise LaneExecutionError(
            "improvement_candidates.jsonl must contain at most one corpus"
        )
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise LaneExecutionError(
            "improvement_candidates.jsonl contains duplicate candidate_id values"
        )
    for candidate in candidates:
        try:
            validate_role_artifact(
                "investigator",
                "improvement_candidate",
                candidate,
                location=f"candidate[{candidate.candidate_id}]",
            )
        except RoleLeakageError as error:
            raise LaneExecutionError(str(error)) from error
    return next(iter(corpus_ids), None)


def evaluate_lane_candidates(
    lane: SignalFamily,
    budget: LaneBudgetConfig,
    candidates: list[ImprovementCandidate],
    *,
    preserve_selection_order: bool = False,
) -> tuple[list[ImprovementCandidate], list[ImprovementCandidate]]:
    """Split one family's eligible candidates into processed and deferred.

    The lane's pre-model pick: the family's candidates in priority order, cut
    at the smaller of the candidate cap and the token capacity. No model is
    involved; the S036 coverage stage reads the same split without a lane run.
    """
    eligible = [candidate for candidate in candidates if candidate.lane == lane]
    if not preserve_selection_order:
        eligible.sort(key=_candidate_order)
    token_capacity = budget.token_budget // budget.stub_tokens_per_candidate
    capacity = min(budget.max_candidates, token_capacity)
    return eligible[:capacity], eligible[capacity:]


def plan_lane_candidates(
    protocol: LoadedLaneProtocol,
    candidates: list[ImprovementCandidate],
    *,
    preserve_selection_order: bool = False,
) -> dict[SignalFamily, tuple[list[ImprovementCandidate], list[ImprovementCandidate]]]:
    """The per-family (processed, deferred) split ``run_lane`` would make.

    Follows the protocol's lane order (``combined_order`` for the combined
    composition, the single declared lane otherwise) and each family's own
    budget, exactly as ``run_lane`` iterates before any research or model call.
    """
    lane_order = (
        protocol.source.combined_order
        if protocol.source.mode == LaneMode.COMBINED
        else list(protocol.source.lanes)
    )
    return {
        lane: evaluate_lane_candidates(
            lane, protocol.source.lanes[lane], candidates,
            preserve_selection_order=preserve_selection_order,
        )
        for lane in lane_order
    }


class RepositoryResearchLane:
    """One signal-family lane using the shared repository researcher."""

    def __init__(
        self,
        *,
        lane: SignalFamily,
        budget: LaneBudgetConfig,
        protocol: LoadedLaneProtocol,
        corpus_id: str | None,
        candidates_artifact_hash: str,
        created_at: datetime,
        researcher: DeterministicRepositoryResearcher,
        negotiator: Negotiator,
    ) -> None:
        self.lane = lane
        self.budget = budget
        self.protocol = protocol
        self.corpus_id = corpus_id
        self.candidates_artifact_hash = candidates_artifact_hash
        self.created_at = created_at
        self.researcher = researcher
        self.negotiator = negotiator

    def evaluate_candidates(
        self,
        candidates: list[ImprovementCandidate],
        *,
        preserve_selection_order: bool = False,
    ) -> tuple[list[ImprovementCandidate], list[ImprovementCandidate]]:
        return evaluate_lane_candidates(
            self.lane, self.budget, candidates, preserve_selection_order=preserve_selection_order,
        )

    def investigate(
        self,
        candidate: ImprovementCandidate,
    ) -> ImprovementCandidate:
        if candidate.lane != self.lane:
            raise LaneExecutionError("candidate lane does not match lane protocol")
        return candidate

    def _provenance(self, candidate: ImprovementCandidate) -> WorkflowProvenance:
        return WorkflowProvenance(
            lane=self.lane,
            candidate_id=candidate.candidate_id,
            finding_ids=candidate.finding_ids,
            selection_policy_id=candidate.selection_policy_id,
            selection_policy_content_hash=(
                candidate.selection_policy_content_hash
            ),
            lane_protocol_id=self.protocol.identity.protocol_id,
            lane_protocol_content_hash=self.protocol.identity.content_hash,
        )

    def research(self, candidate: ImprovementCandidate) -> ResearchFinding:
        return self.researcher.research(
            candidate,
            provenance=self._provenance(candidate),
            created_at=self.created_at,
        )

    def negotiate(
        self,
        candidate: ImprovementCandidate,
        research: ResearchFinding,
    ):
        return self.negotiator.run(
            candidate,
            research,
            provenance=self._provenance(candidate),
            created_at=self.created_at,
        )

    def produce_revision_plan(
        self,
        *,
        processed: list[ImprovementCandidate],
        deferred: list[ImprovementCandidate],
        research_findings: list[ResearchFinding],
        patch_proposals: list[PatchProposal],
        editor_decisions: list[EditorDecision],
    ) -> LaneRevisionPlan:
        patch_ids = sorted(item.patch_id for item in patch_proposals)
        identity = {
            "corpus_id": self.corpus_id,
            "lane_protocol_id": self.protocol.identity.protocol_id,
            "candidates_artifact_hash": self.candidates_artifact_hash,
            "candidate_ids_processed": sorted(item.candidate_id for item in processed),
            "candidate_ids_deferred": sorted(item.candidate_id for item in deferred),
        }
        return LaneRevisionPlan(
            schema_version=LANE_REVISION_PLAN_SCHEMA_VERSION,
            lane_revision_plan_id=stable_id("lane_revision_plan", identity),
            corpus_id=self.corpus_id,
            mode=LaneMode(self.lane.value),
            lanes=[self.lane],
            structural_condition=(
                self.protocol.source.structural_condition
                if self.lane == SignalFamily.STRUCTURAL
                else None
            ),
            lane_protocol_id=self.protocol.identity.protocol_id,
            lane_protocol_version=self.protocol.identity.protocol_version,
            lane_protocol_content_hash=self.protocol.identity.content_hash,
            candidates_artifact_hash=self.candidates_artifact_hash,
            candidate_ids_processed=sorted(
                item.candidate_id for item in processed
            ),
            candidate_ids_deferred_by_budget=sorted(
                item.candidate_id for item in deferred
            ),
            research_finding_ids=sorted(
                item.research_id for item in research_findings
            ),
            patch_proposal_ids=patch_ids,
            editor_decision_ids=sorted(
                item.editor_decision_id for item in editor_decisions
            ),
            accepted_patch_ids=[],
            rejected_patch_ids=[],
            deferred_patch_ids=patch_ids,
            summary=(
                f"Repository researcher for {self.lane.value} processed "
                f"{len(processed)} candidates and deferred all proposals "
                "to S008 author/editor negotiation."
            ),
            created_at=self.created_at,
            metadata={"lane_engine_version": LANE_ENGINE_VERSION},
        )


AUTHOR_REJECTION_PREFIX = "Author output rejected; candidate withdrawn: "
# E-EXP2L D3: a withheld request (the source page tripped the canary) is
# counted beside the output rejections under its own reason.
AUTHOR_WITHHELD_PREFIX = "Author request withheld; candidate withdrawn: "


def _rejection_counts(outcomes: list[NegotiationOutcome]) -> dict[str, int]:
    """Count withdrawn-by-gate negotiations per rejection reason."""
    counts: Counter[str] = Counter(
        item.reason[len(AUTHOR_REJECTION_PREFIX):] if item.reason.startswith(AUTHOR_REJECTION_PREFIX)
        else item.reason[len(AUTHOR_WITHHELD_PREFIX):]
        for item in outcomes
        if item.status is NegotiationStatus.WITHDRAWN
        and (item.reason.startswith(AUTHOR_REJECTION_PREFIX) or item.reason.startswith(AUTHOR_WITHHELD_PREFIX))
    )
    return dict(sorted(counts.items()))


def _lane_totals(
    *,
    available: int,
    processed: int,
    proposed: int,
    budget: LaneBudgetConfig,
) -> LaneMetricTotals:
    consumed = processed * budget.stub_tokens_per_candidate
    return LaneMetricTotals(
        candidates_available=available,
        candidates_processed=processed,
        candidates_deferred_by_budget=available - processed,
        patches_proposed=proposed,
        patches_accepted=0,
        patches_rejected=0,
        patches_deferred=proposed,
        tokens_consumed=consumed,
        token_budget=budget.token_budget,
        cost_estimate_usd=0.0,
        runtime_ms=0.0,
        metadata={"timing_mode": "deterministic_not_measured"},
    )


def _aggregate_totals(
    per_lane: dict[SignalFamily, LaneMetricTotals],
) -> LaneMetricTotals:
    integer_fields = (
        "candidates_available",
        "candidates_processed",
        "candidates_deferred_by_budget",
        "patches_proposed",
        "patches_accepted",
        "patches_rejected",
        "patches_deferred",
        "tokens_consumed",
        "token_budget",
    )
    values = {
        field: sum(getattr(item, field) for item in per_lane.values())
        for field in integer_fields
    }
    return LaneMetricTotals(
        **values,
        cost_estimate_usd=0.0,
        runtime_ms=0.0,
        metadata={"timing_mode": "deterministic_not_measured"},
    )


def _append_by_id(existing: list[Any], additions: list[Any], field: str) -> list[Any]:
    result = list(existing)
    known = {getattr(record, field) for record in existing}
    for record in additions:
        identifier = getattr(record, field)
        if identifier not in known:
            result.append(record)
            known.add(identifier)
    return result


def _observability(
    *,
    protocol: LoadedLaneProtocol,
    corpus_id: str | None,
    candidates_hash: str,
    lane_counts: dict[SignalFamily, int],
    researcher_policy: ResearcherPolicyIdentity,
    repository_commit: str,
    created_at: datetime,
) -> tuple[AuditEvent, list[TraceEvent]]:
    identity = {
        "corpus_id": corpus_id,
        "lane_protocol_id": protocol.identity.protocol_id,
        "candidates_artifact_hash": candidates_hash,
        "stage": "lane_refinement",
    }
    trace_id = stable_id("trace", identity)
    session_id = stable_id("session", identity)
    audit = AuditEvent(
        audit_event_id=stable_id(
            "audit",
            {**identity, "action": "run_repository_research_lane"},
        ),
        session_id=session_id,
        trace_id=trace_id,
        actor="deterministic_lane_coordinator",
        action="run_repository_research_lane",
        resource=protocol.identity.protocol_id,
        result="completed",
        timestamp=created_at,
        metadata={
            "mode": protocol.source.mode.value,
            "lane_counts": {
                lane.value: count for lane, count in lane_counts.items()
            },
            "lane_protocol_content_hash": protocol.identity.content_hash,
            "researcher_policy_id": researcher_policy.policy_id,
            "repository_commit": repository_commit,
        },
    )
    traces: list[TraceEvent] = []
    names = (
        "lane.start",
        "lane.investigate",
        "lane.research",
        "lane.author",
        "lane.edit",
        "lane.complete",
    )
    for lane, count in lane_counts.items():
        root_span_id = stable_id("span", {**identity, "lane": lane.value, "name": names[0]})
        for name in names:
            traces.append(
                TraceEvent(
                    trace_event_id=stable_id(
                        "trace_event",
                        {"trace_id": trace_id, "lane": lane.value, "name": name},
                    ),
                    trace_id=trace_id,
                    parent_span_id=None if name == names[0] else root_span_id,
                    span_id=stable_id(
                        "span",
                        {**identity, "lane": lane.value, "name": name},
                    ),
                    name=name,
                    event_type="span",
                    started_at=created_at,
                    ended_at=created_at,
                    status=RunStatus.COMPLETED,
                    attributes={
                        "lane": lane.value,
                        "mode": protocol.source.mode.value,
                        "candidate_count": count,
                        "lane_protocol_id": protocol.identity.protocol_id,
                        "researcher_policy_id": researcher_policy.policy_id,
                        "repository_commit": repository_commit,
                    },
                )
            )
    return audit, traces


def run_lane(
    *,
    mode: LaneMode | str,
    input_dir: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    repo_path: str | Path,
    researcher_config_path: str | Path,
    authoring_config_path: str | Path,
    author_editor_adapter: AuthorEditorAdapter | None = None,
    created_at: datetime | None = None,
    failure_injector: Callable[[str], None] | None = None,
    editorial_policy_globs: list[str] | tuple[str, ...] | None = None,
    ingestion_dir: str | Path | None = None,
    preserve_selection_order: bool = False,
) -> LaneExecutionResult:
    """Run one lane or the canonical combined composition.

    S050: ``editorial_policy_globs`` (the corpus's writing-policy paths) and
    ``ingestion_dir`` (the baseline graph) feed the v2 preparer when the
    authoring policy's action space is ``link_repair_v2``; a v1 policy
    ignores both and writes no v2 row.
    """

    try:
        selected_mode = mode if isinstance(mode, LaneMode) else LaneMode(mode)
    except ValueError as error:
        raise LaneExecutionError(f"unsupported lane mode: {mode}") from error
    observation_time = created_at or datetime.now(UTC).replace(microsecond=0)
    inject = failure_injector or (lambda _point: None)
    if observation_time.tzinfo is None:
        raise LaneExecutionError("created_at must include a timezone")
    source = Path(input_dir).resolve()
    destination = Path(output_dir).resolve()
    candidates_path = source / _REQUIRED_INPUT
    if not candidates_path.is_file():
        raise LaneExecutionError(
            f"required lane input is missing: {_REQUIRED_INPUT}"
        )
    protocol = load_lane_protocol(config_path)
    try:
        researcher_policy = load_researcher_policy(researcher_config_path)
        researcher = DeterministicRepositoryResearcher(
            repo_path=repo_path,
            policy=researcher_policy,
        )
        authoring_policy = load_authoring_policy(authoring_config_path)
        negotiator = Negotiator(
            repo_path=repo_path,
            policy=authoring_policy,
            adapter=author_editor_adapter,
            editorial_policy_globs=editorial_policy_globs,
            ingestion_dir=ingestion_dir,
        )
    except (ResearcherError, AuthoringError) as error:
        raise LaneExecutionError(str(error)) from error
    if protocol.source.mode != selected_mode:
        raise LaneExecutionError(
            "command mode does not match the lane config mode"
        )
    if preserve_selection_order and selected_mode != LaneMode.LIGHTWEIGHT:
        raise LaneExecutionError("lightweight-density-queue-requires-lightweight-mode")
    candidates = read_jsonl(candidates_path, ImprovementCandidate)
    if (source / SELECTION_SET_FILE).is_file() or any(
        candidate.finding_set_id is not None for candidate in candidates
    ):
        try:
            validate_selection_set(source)
        except DerivationValidationError as error:
            raise LaneExecutionError(
                f"selection derivation rejected before authoring: {error}"
            ) from error
    corpus_id = _validate_candidates(candidates)
    candidates_hash = sha256_jsonl(candidates_path)
    lane_order = (
        protocol.source.combined_order
        if selected_mode == LaneMode.COMBINED
        else list(protocol.source.lanes)
    )

    processed_all: list[ImprovementCandidate] = []
    deferred_all: list[ImprovementCandidate] = []
    research_all: list[ResearchFinding] = []
    patches_all: list[PatchProposal] = []
    decisions_all: list[EditorDecision] = []
    revisions_all: list[AuthorRevisionResponse] = []
    outcomes_all: list[NegotiationOutcome] = []
    invocations_all: list[ModelInvocation] = []
    normalization_audits: list[PatchWhitespaceNormalizationAudit] = []
    author_transformations: list[AuthorTransformationManifest] = []
    patch_revision_audits: list[PatchRevisionAudit] = []
    v2_rows: list[RefinementProposalV2] = []
    structural_evidence: list[EvidenceRecord] = []
    per_lane: dict[SignalFamily, LaneMetricTotals] = {}
    for lane in lane_order:
        implementation = RepositoryResearchLane(
            lane=lane,
            budget=protocol.source.lanes[lane],
            protocol=protocol,
            corpus_id=corpus_id,
            candidates_artifact_hash=candidates_hash,
            created_at=observation_time,
            researcher=researcher,
            negotiator=negotiator,
        )
        processed, deferred = implementation.evaluate_candidates(
            candidates, preserve_selection_order=preserve_selection_order,
        )
        lane_research: list[ResearchFinding] = []
        lane_patches: list[PatchProposal] = []
        lane_decisions: list[EditorDecision] = []
        budget_deferred: list[ImprovementCandidate] = []
        for candidate in processed:
            investigated = implementation.investigate(candidate)
            try:
                validate_role_artifact(
                    "researcher",
                    "improvement_candidate",
                    investigated,
                    location=f"researcher_input[{candidate.candidate_id}]",
                    validated_at=observation_time,
                )
            except RoleLeakageError as error:
                raise LaneExecutionError(str(error)) from error
            research = implementation.research(investigated)
            try:
                validate_role_artifact(
                    "researcher",
                    "research_finding",
                    research,
                    location=f"researcher_output[{candidate.candidate_id}]",
                    validated_at=observation_time,
                )
                validate_role_artifact(
                    "researcher",
                    "evidence_record",
                    research.evidence_records,
                    location=f"researcher_evidence[{candidate.candidate_id}]",
                    validated_at=observation_time,
                )
            except RoleLeakageError as error:
                raise LaneExecutionError(str(error)) from error
            inject(f"lane.before_model_and_parse:{candidate.candidate_id}")
            negotiation = implementation.negotiate(investigated, research)
            inject(f"lane.after_model_and_parse:{candidate.candidate_id}")
            lane_research.append(research)
            if negotiation.v2_row is not None:
                v2_rows.append(negotiation.v2_row)
            if negotiation.structural_evidence:
                structural_evidence.extend(negotiation.structural_evidence)
            if negotiation.budget_deferred:
                # S050: the pair reservation refused the candidate; it is
                # deferred by budget (re-offered by a resume), never applied.
                budget_deferred.append(candidate)
            if negotiation.patch is not None:
                lane_patches.append(negotiation.patch)
            lane_decisions.extend(negotiation.editor_decisions)
            revisions_all.extend(negotiation.revision_responses)
            outcomes_all.append(negotiation.outcome)
            invocations_all.extend(negotiation.model_invocations)
            if negotiation.normalization_audit is not None:
                normalization_audits.append(negotiation.normalization_audit)
            if negotiation.transformation_manifest is not None:
                author_transformations.append(negotiation.transformation_manifest)
            patch_revision_audits.extend(negotiation.revision_audits or [])
        deferred_ids = {item.candidate_id for item in budget_deferred}
        processed = [item for item in processed if item.candidate_id not in deferred_ids]
        deferred = [*deferred, *budget_deferred]
        processed_all.extend(processed)
        deferred_all.extend(deferred)
        research_all.extend(lane_research)
        patches_all.extend(lane_patches)
        decisions_all.extend(lane_decisions)
        per_lane[lane] = _lane_totals(
            available=len(processed) + len(deferred),
            processed=len(processed),
            proposed=len(lane_patches),
            budget=protocol.source.lanes[lane],
        )

    inject("lane.before_aggregation")
    processed_all.sort(key=_candidate_order)
    deferred_all.sort(key=_candidate_order)
    research_all.sort(key=lambda item: item.research_id)
    evidence_by_id = {
        evidence.evidence_id: evidence
        for research in research_all
        for evidence in research.evidence_records
    }
    for evidence in structural_evidence:
        # S050: the v2 preparer's corpus-structure records (one per supported
        # destination) join the evidence index the governance stage checks.
        evidence_by_id.setdefault(evidence.evidence_id, evidence)
    evidence_all = [evidence_by_id[key] for key in sorted(evidence_by_id)]
    patches_all.sort(key=lambda item: item.patch_id)
    decisions_all.sort(key=lambda item: item.editor_decision_id)
    revisions_all.sort(key=lambda item: item.revision_response_id)
    outcomes_all.sort(key=lambda item: item.negotiation_id)
    invocations_all.sort(key=lambda item: item.invocation_id)
    normalization_audits.sort(key=lambda item: item.normalization_id)
    author_transformations.sort(key=lambda item: item.transformation_id)
    patch_revision_audits.sort(key=lambda item: item.audit_hash)
    revision_targets = {
        item.prior_patch_id: item.revised_patch_id
        for item in patch_revision_audits
    }
    if len(revision_targets) != len(patch_revision_audits):
        raise LaneExecutionError("patch revision lineage has duplicate prior IDs")

    def resolve_patch_id(patch_id: str) -> str:
        seen: set[str] = set()
        while patch_id in revision_targets:
            if patch_id in seen:
                raise LaneExecutionError("patch revision lineage contains a cycle")
            seen.add(patch_id)
            patch_id = revision_targets[patch_id]
        return patch_id

    if author_transformations and (
        len(author_transformations) != len(patches_all)
        or len(normalization_audits) != len(patches_all)
        or len({item.request_id for item in author_transformations})
        != len(author_transformations)
        or {resolve_patch_id(item.patch_id) for item in author_transformations}
        != {item.patch_id for item in patches_all}
        or {resolve_patch_id(item.patch_id) for item in normalization_audits}
        != {item.patch_id for item in patches_all}
    ):
        raise LaneExecutionError(
            "author request/response/proposal/audit relationships are not one-to-one"
        )
    patch_ids = sorted(item.patch_id for item in patches_all)
    plan_identity = {
        "corpus_id": corpus_id,
        "lane_protocol_id": protocol.identity.protocol_id,
        "candidates_artifact_hash": candidates_hash,
        "candidate_ids_processed": sorted(
            item.candidate_id for item in processed_all
        ),
        "candidate_ids_deferred": sorted(
            item.candidate_id for item in deferred_all
        ),
    }
    plan = LaneRevisionPlan(
        schema_version=LANE_REVISION_PLAN_SCHEMA_VERSION,
        lane_revision_plan_id=stable_id("lane_revision_plan", plan_identity),
        corpus_id=corpus_id,
        mode=selected_mode,
        lanes=lane_order,
        structural_condition=protocol.source.structural_condition,
        lane_protocol_id=protocol.identity.protocol_id,
        lane_protocol_version=protocol.identity.protocol_version,
        lane_protocol_content_hash=protocol.identity.content_hash,
        candidates_artifact_hash=candidates_hash,
        candidate_ids_processed=sorted(
            item.candidate_id for item in processed_all
        ),
        candidate_ids_deferred_by_budget=sorted(
            item.candidate_id for item in deferred_all
        ),
        research_finding_ids=sorted(item.research_id for item in research_all),
        patch_proposal_ids=patch_ids,
        editor_decision_ids=sorted(
            item.editor_decision_id for item in decisions_all
        ),
        revision_response_ids=sorted(
            item.revision_response_id for item in revisions_all
        ),
        negotiation_outcome_ids=sorted(
            item.negotiation_id for item in outcomes_all
        ),
        accepted_patch_ids=[],
        rejected_patch_ids=[],
        deferred_patch_ids=patch_ids,
        summary=(
            f"Author/editor negotiation for {selected_mode.value} processed "
            f"{len(processed_all)} candidates and left all proposed patches "
            "for later supervisor review."
        ),
        created_at=observation_time,
        metadata={
            "lane_engine_version": LANE_ENGINE_VERSION,
            # S027: rejected author outputs counted per reason (the withdrawn
            # negotiation outcomes carry the reason verbatim) and applied
            # actions counted per patch type.
            "author_output_rejections": _rejection_counts(outcomes_all),
            "patches_by_type": dict(sorted(Counter(
                item.patch_type.value for item in patches_all
            ).items())),
        },
    )
    totals = _aggregate_totals(per_lane)
    metrics_identity = {
        **plan_identity,
        "lane_revision_plan_id": plan.lane_revision_plan_id,
    }
    metrics = LaneMetrics(
        schema_version=LANE_METRICS_SCHEMA_VERSION,
        lane_metrics_id=stable_id("lane_metrics", metrics_identity),
        corpus_id=corpus_id,
        mode=selected_mode,
        lanes=lane_order,
        structural_condition=protocol.source.structural_condition,
        lane_protocol_id=protocol.identity.protocol_id,
        lane_protocol_content_hash=protocol.identity.content_hash,
        candidates_artifact_hash=candidates_hash,
        totals=totals,
        per_lane=per_lane,
        created_at=observation_time,
        metadata={"lane_engine_version": LANE_ENGINE_VERSION},
    )
    lane_counts = {
        lane: per_lane[lane].candidates_processed for lane in lane_order
    }
    audit, lane_traces = _observability(
        protocol=protocol,
        corpus_id=corpus_id,
        candidates_hash=candidates_hash,
        lane_counts=lane_counts,
        researcher_policy=researcher_policy.identity,
        repository_commit=researcher.source.head_commit,
        created_at=observation_time,
    )
    inject("lane.after_aggregation")
    audit_path = source / "audit_log.jsonl"
    trace_path = source / "trace_events.jsonl"
    existing_audits = (
        read_jsonl(audit_path, AuditEvent) if audit_path.is_file() else []
    )
    existing_traces = (
        read_jsonl(trace_path, TraceEvent) if trace_path.is_file() else []
    )
    try:
        for role, artifact_class, payload, location in (
            ("author", "patch_proposal", patches_all, "lane.patch_proposals"),
            ("editor", "editor_decision", decisions_all, "lane.editor_decisions"),
            ("author", "revision_response", revisions_all, "lane.revision_responses"),
            ("merge", "negotiation_outcome", outcomes_all, "lane.negotiation_outcomes"),
            ("logging", "model_invocation", invocations_all, "lane.model_invocations"),
            ("merge", "lane_revision_plan", plan, "lane.revision_plan"),
            ("logging", "audit_event", [*existing_audits, audit], "lane.audit"),
            ("logging", "trace_event", [*existing_traces, *lane_traces], "lane.trace"),
        ):
            validate_role_artifact(
                role,
                artifact_class,
                payload,
                location=location,
                validated_at=observation_time,
            )
    except RoleLeakageError as error:
        raise LaneExecutionError(str(error)) from error
    inject("lane.before_artifact_publication")
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "lane_protocol_identity.json", protocol.identity)
    write_json(
        destination / "researcher_policy_identity.json",
        researcher_policy.identity,
    )
    write_json(
        destination / "authoring_policy_identity.json",
        authoring_policy.identity,
    )
    write_json(
        destination / "role_leakage_policy_identity.json",
        default_policy_identity(),
    )
    write_jsonl(destination / "research_findings.jsonl", research_all)
    write_jsonl(destination / "evidence_index.jsonl", evidence_all)
    write_jsonl(destination / "patch_proposals.jsonl", patches_all)
    write_jsonl(destination / "editor_decisions.jsonl", decisions_all)
    write_jsonl(destination / "revision_responses.jsonl", revisions_all)
    write_jsonl(destination / "negotiation_outcomes.jsonl", outcomes_all)
    write_jsonl(destination / "model_invocations.jsonl", invocations_all)
    write_jsonl(
        destination / "patch_whitespace_normalization.jsonl",
        normalization_audits,
    )
    write_jsonl(
        destination / "author_transformations.jsonl",
        author_transformations,
    )
    write_jsonl(
        destination / "patch_revision_audits.jsonl",
        patch_revision_audits,
    )
    write_json(destination / "lane_revision_plan.json", plan)
    write_json(destination / "lane_metrics.json", metrics)
    # S050b D5 (first review NOTE-2): under a v2 policy the row file exists
    # even when no candidate was offered, so trigger_repair and the report
    # read an empty lane instead of failing the condition.
    if v2_rows or negotiator.is_refinement_v2:
        v2_rows.sort(key=lambda item: item.candidate_id)
        try:
            validate_no_evaluation_leakage([row.model_dump(mode="json") for row in v2_rows],
                                           location="lane.refinement_proposals_v2")
        except RoleLeakageError as error:
            raise LaneExecutionError(str(error)) from error
        write_jsonl(destination / REFINEMENT_PROPOSALS_V2_FILE, v2_rows)
    write_jsonl(
        destination / "audit_log.jsonl",
        _append_by_id(existing_audits, [audit], "audit_event_id"),
    )
    write_jsonl(destination / "lane_trace.jsonl", lane_traces)
    write_jsonl(
        destination / "trace_events.jsonl",
        _append_by_id(existing_traces, lane_traces, "trace_event_id"),
    )
    return LaneExecutionResult(
        protocol=protocol.identity,
        researcher_policy=researcher_policy.identity,
        authoring_policy=authoring_policy.identity,
        research_findings=research_all,
        evidence_records=evidence_all,
        patch_proposals=patches_all,
        editor_decisions=decisions_all,
        revision_responses=revisions_all,
        negotiation_outcomes=outcomes_all,
        model_invocations=invocations_all,
        author_transformations=author_transformations,
        patch_revision_audits=patch_revision_audits,
        revision_plan=plan,
        metrics=metrics,
        output_dir=destination,
        refinement_proposals_v2=v2_rows,
    )
