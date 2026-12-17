"""Development-only orchestration for pinned CIKM candidate evaluation."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import yaml

from docspectra_capstone.artifacts import (
    directory_inventory,
    finalize_manifest,
    read_json,
    sha256_file,
    sha256_json,
    sha256_jsonl,
    stable_id,
    validate_manifest_hash,
    write_json,
)
from docspectra_capstone.representation import (
    load_portable_yaml,
    sha256_portable_file,
)
from docspectra_capstone.contracts.core import (
    RetrievalArenaRun,
    RetrievalCondition,
    RunStatus,
)
from docspectra_capstone.contracts.development_evaluation import (
    CandidateEvaluationBinding,
    DevelopmentCandidateEvaluationRequest,
    DevelopmentEvaluationBlockSummary,
    DevelopmentEvaluationPublicationIdentity,
    DevelopmentEvaluationReplayManifest,
    DevelopmentEvaluationStatus,
    DevelopmentEvaluationSummary,
    DevelopmentEvaluatorPolicy,
    DevelopmentTerminalStatus,
    EvaluationInputIdentity,
    EvaluationJournalState,
    EvaluationJournalTransition,
    EvaluationPublicationArtifact,
    EvaluationPublicationLock,
    EvaluationPublicationManifest,
    EvaluationRequestIdentity,
    EvaluationRequestOperationalAudit,
    EvaluationTransactionJournal,
    PinnedCikmDatasetManifest,
    PinnedCikmExporterPolicy,
    RetainedDevelopmentBaseline,
)
from docspectra_capstone.retrieval.candidate_binding import (
    validate_candidate_evaluation_binding,
)
from docspectra_capstone.contracts.immutable_evaluation import (
    ImmutableEvaluatorExecutionManifest,
    RetainedBaselineLock,
)
from docspectra_capstone.contracts.governance import CandidateBranchManifest
from docspectra_capstone.contracts.ingestion import SourceSnapshotIdentity
from docspectra_capstone.contracts.execution import (
    ExecutionManifest,
    InferenceBackendId,
)
from docspectra_capstone.contracts.freeze import BranchFreezeManifest
from docspectra_capstone.contracts.call_provenance import (
    ConditionCallSemantics,
    ConditionCallSetManifest,
)
from docspectra_capstone.contracts.observability import ObservabilityManifest
from docspectra_capstone.contracts.retrieval import (
    FrozenCorpusBinding,
    ReplayStatus,
    RetrievalComparison,
    RetrievalReplayManifest,
    RetrievalRunnerOutput,
)
from docspectra_capstone.contracts.workflow import (
    AuthoringIsolationScan,
    WorkflowConditionId,
    WorkflowConditionRecord,
    WorkflowConformanceManifest,
)
from docspectra_capstone.retrieval.engine import (
    DECLARED_METRICS,
    RetrievalAdapterError,
    _validate_cikm_dataset,
    _validate_cikm_runner_artifacts,
    compare_retrieval_runs,
)
from docspectra_capstone.retrieval.immutable import (
    RUNTIME_ARTIFACTS,
    ImmutableEvaluationError,
    ProcessRunner,
    execute_immutable_evaluator,
    load_immutable_evaluator_policy,
)
from docspectra_capstone.retrieval.frozen_binding import (
    FrozenBindingError,
    materialize_exact_git_corpus,
    materialize_frozen_corpus,
    resolve_frozen_corpus_binding,
)
from docspectra_capstone.retrieval.pinned_cikm import (
    PINNED_CIKM_EXPORTER_COMMIT,
    assert_core_dataset_parity,
    core_dataset_hash,
    core_dataset_inventory,
    document_id_map_hash,
    export_pinned_cikm_dataset,
    graph_policy_hash,
    query_ids,
)


class DevelopmentEvaluationError(ValueError):
    """Raised when the development-only control plane cannot be admitted."""


@dataclass(frozen=True)
class DevelopmentEvaluationResult:
    output_dir: Path
    oracle_manifest: PinnedCikmDatasetManifest
    candidate_manifest: PinnedCikmDatasetManifest
    baseline_run: RetrievalArenaRun
    candidate_run: RetrievalArenaRun
    status: DevelopmentEvaluationStatus
    summary: DevelopmentEvaluationSummary
    replay_manifest: DevelopmentEvaluationReplayManifest


FailureInjector = Callable[[str], None]


def _inject(failure_injector: FailureInjector | None, stage: str) -> None:
    if failure_injector is not None:
        failure_injector(stage)


def _request_identity(
    request: DevelopmentCandidateEvaluationRequest,
) -> EvaluationRequestIdentity:
    if request.candidate_evaluation_binding is None:
        raise DevelopmentEvaluationError(
            "candidate evaluation binding is required before reservation"
        )
    binding = validate_candidate_evaluation_binding(
        request.candidate_evaluation_binding
    )
    payload = request.model_dump(mode="json")
    scientific_payload = {
        key: value
        for key, value in payload.items()
        if not key.endswith("_path")
        and key
        not in {
            "candidate_evaluation_binding",
            "evaluator_repository_path",
            "frozen_oracle_dataset_dir",
            "metadata",
            "source_repository_path",
            "workflow_root",
        }
    }
    scientific_payload["candidate_evaluation_binding_hash"] = binding.binding_hash
    request_payload_hash = sha256_json(scientific_payload)
    identity_closure_hash = sha256_json(
        {
            "request_payload_hash": request_payload_hash,
            "candidate_evaluation_binding_hash": binding.binding_hash,
        }
    )
    identity_payload = {
        "schema_version": "docspectra.evaluation_request_identity.v2",
        "request_id": stable_id(
            "evaluation_request",
            {"identity_closure_hash": identity_closure_hash},
        ),
        "evaluation_id": request.evaluation_id,
        "request_payload_hash": request_payload_hash,
        "inputs": [],
        "identity_closure_hash": identity_closure_hash,
        "candidate_evaluation_binding_hash": binding.binding_hash,
        "metadata": {},
    }
    return EvaluationRequestIdentity.model_validate(finalize_manifest(identity_payload))


def _request_operational_audit(
    request: DevelopmentCandidateEvaluationRequest,
) -> EvaluationRequestOperationalAudit:
    payload = request.model_dump(mode="json")
    inputs: list[EvaluationInputIdentity] = []
    locations: dict[str, str] = {}
    physical_names = {
        "evaluator_repository_path",
        "frozen_oracle_dataset_dir",
        "source_repository_path",
        "workflow_root",
    }
    for name, value in sorted(payload.items()):
        if not isinstance(value, str):
            continue
        if name.endswith("_path") or name in physical_names:
            locations[name] = value
        if not name.endswith("_path"):
            continue
        path = _resolve(value)
        if path.is_file():
            inputs.append(
                EvaluationInputIdentity(
                    path_class=name.removesuffix("_path"),
                    logical_name=name,
                    sha256=sha256_file(path),
                    size_bytes=path.stat().st_size,
                )
            )
    values = {
        "schema_version": "docspectra.evaluation_request_operational_audit.v1",
        "locations": locations,
        "inputs": inputs,
    }
    return EvaluationRequestOperationalAudit.model_validate(
        {**values, "audit_hash": sha256_json(values)}
    )


def _canonical_dataset_hash(
    dataset: PinnedCikmDatasetManifest,
    *,
    candidate_binding_hash: str | None,
) -> str:
    payload = dataset.model_dump(
        mode="json",
        exclude={
            "candidate_evaluation_binding_hash",
            "created_at",
            "frozen_corpus_binding_hash",
            "manifest_hash",
            "metadata",
        },
    )
    payload["canonical_candidate_binding_hash"] = candidate_binding_hash
    return sha256_json(
        {
            "schema_version": "docspectra.canonical_dataset_result.v1",
            **payload,
        }
    )


def _canonical_retrieval_run_hash(
    run: RetrievalArenaRun,
    *,
    dataset_content_hash: str,
) -> str:
    return sha256_json(
        {
            "schema_version": "docspectra.canonical_retrieval_result.v1",
            "experiment_id": run.experiment_id,
            "corpus_id": run.corpus_id,
            "condition": run.condition,
            "git_commit": run.git_commit,
            "status": run.status,
            "metrics": run.metrics,
            "unavailable_metrics": run.unavailable_metrics,
            "retrieval_arena_commit": run.retrieval_arena_commit,
            "retrieval_arena_ref": run.retrieval_arena_ref,
            "retrieval_arena_dirty": run.retrieval_arena_dirty,
            "config_hash": run.config_hash,
            "scoring_hash": run.scoring_hash,
            "query_set_id": run.query_set_id,
            "query_set_hash": run.query_set_hash,
            "corpus_snapshot_id": run.corpus_snapshot_id,
            "graph_snapshot_id": run.graph_snapshot_id,
            "graph_transformation_version": run.graph_transformation_version,
            "support_surface_id": run.support_surface_id,
            "metric_schema_version": run.metric_schema_version,
            "ordered_query_ids": run.ordered_query_ids,
            "question_hash": run.question_hash,
            "answer_hash": run.answer_hash,
            "support_hash": run.support_hash,
            "exporter_policy_hash": run.exporter_policy_hash,
            "evaluator_policy_hash": run.evaluator_policy_hash,
            "immutable_evaluator_policy_hash": (
                run.immutable_evaluator_policy_hash
            ),
            "retained_baseline_lock_hash": run.retained_baseline_lock_hash,
            "graph_policy_hash": run.graph_policy_hash,
            "dataset_content_hash": dataset_content_hash,
        }
    )


def _canonical_comparison_hash(comparison: RetrievalComparison) -> str:
    return sha256_json(
        {
            "schema_version": "docspectra.canonical_retrieval_comparison.v1",
            "experiment_id": comparison.experiment_id,
            "corpus_id": comparison.corpus_id,
            "candidate_condition": comparison.candidate_condition,
            "status": comparison.status,
            "comparability": comparison.comparability,
            "mismatch_reasons": comparison.mismatch_reasons,
            "snapshot_comparison": comparison.snapshot_comparison,
            "replay_fidelity": comparison.replay_fidelity,
            "retrieval_drift": comparison.retrieval_drift,
        }
    )


def _canonical_status_hash(status: DevelopmentEvaluationStatus) -> str:
    return sha256_json(
        {
            "schema_version": "docspectra.canonical_evaluation_status.v1",
            "evaluation_id": status.evaluation_id,
            "candidate_evaluation_binding_hash": (
                status.candidate_evaluation_binding_hash
            ),
            "terminal_status": status.terminal_status,
            "failure_classification": status.failure_classification,
            "failure_stage": status.failure_stage,
            "failure_reason": status.failure_reason,
            "process_exit_status": status.process_exit_status,
            "timed_out": status.timed_out,
            "comparison_status": status.comparison_status,
            "candidate_run_status": status.candidate_run_status,
        }
    )


def _canonical_summary_hash(summary: DevelopmentEvaluationSummary) -> str:
    blocks = [
        {
            "block_id": item.block_id,
            "condition": item.condition,
            "status": item.status,
            "comparison_status": item.comparison_status,
            "candidate_branch": item.candidate_branch,
            "candidate_commit": item.candidate_commit,
            "candidate_tree": item.candidate_tree,
            "corpus_changed": item.corpus_changed,
            "available_metric_count": item.available_metric_count,
            "nonzero_delta_count": item.nonzero_delta_count,
        }
        for item in summary.blocks
    ]
    return sha256_json(
        {
            "schema_version": "docspectra.canonical_evaluation_summary.v1",
            "evaluation_id": summary.evaluation_id,
            "candidate_evaluation_binding_hash": (
                summary.candidate_evaluation_binding_hash
            ),
            "development_only": summary.development_only,
            "blocks": blocks,
            "aggregate": summary.aggregate,
            "ordered_query_ids": summary.ordered_query_ids,
            "question_hash": summary.question_hash,
            "answer_hash": summary.answer_hash,
            "support_hash": summary.support_hash,
            "exporter_policy_hash": summary.exporter_policy_hash,
            "evaluator_policy_hash": summary.evaluator_policy_hash,
            "immutable_evaluator_policy_hash": (
                summary.immutable_evaluator_policy_hash
            ),
            "baseline_lock_hash": summary.baseline_lock_hash,
            "config_hash": summary.config_hash,
            "scoring_hash": summary.scoring_hash,
            "metric_schema_version": summary.metric_schema_version,
        }
    )


def _transition(
    journal: EvaluationTransactionJournal,
    state: EvaluationJournalState,
    *,
    observed_at: datetime,
    detail: str,
    artifact_hash: str | None = None,
) -> EvaluationTransactionJournal:
    previous = journal.transitions[-1].transition_hash if journal.transitions else None
    transition_payload = {
        "sequence": len(journal.transitions),
        "state": state,
        "detail": detail,
        "artifact_hash": artifact_hash,
        "observed_at": observed_at,
        "metadata": {},
    }
    transition_payload["transition_hash"] = sha256_json(
        {"previous": previous, **transition_payload}
    )
    transitions = [
        *journal.transitions,
        EvaluationJournalTransition.model_validate(transition_payload),
    ]
    payload = {
        "schema_version": "docspectra.evaluation_transaction_journal.v1",
        "request_identity": journal.request_identity,
        "transitions": transitions,
        "metadata": {},
    }
    payload["journal_hash"] = sha256_json(payload)
    return EvaluationTransactionJournal.model_validate(payload)


def _write_transition(
    destination: Path,
    journal: EvaluationTransactionJournal,
    state: EvaluationJournalState,
    *,
    observed_at: datetime,
    detail: str,
    artifact_hash: str | None = None,
    failure_injector: FailureInjector | None = None,
) -> EvaluationTransactionJournal:
    updated = _transition(
        journal,
        state,
        observed_at=observed_at,
        detail=detail,
        artifact_hash=artifact_hash,
    )
    write_json(destination / "evaluation_transaction_journal.json", updated)
    _inject(failure_injector, state.value)
    return updated


def _read_result(destination: Path) -> DevelopmentEvaluationResult:
    return DevelopmentEvaluationResult(
        output_dir=destination,
        oracle_manifest=read_json(
            destination / "unchanged_source_oracle/pinned_cikm_dataset_manifest.json",
            PinnedCikmDatasetManifest,
        ),
        candidate_manifest=read_json(
            destination / "candidate_dataset/pinned_cikm_dataset_manifest.json",
            PinnedCikmDatasetManifest,
        ),
        baseline_run=read_json(
            destination / "baseline_retrieval_arena_run.json", RetrievalArenaRun
        ),
        candidate_run=read_json(
            destination / "candidate_run/retrieval_arena_run.json", RetrievalArenaRun
        ),
        status=read_json(
            destination / "development_evaluation_status.json",
            DevelopmentEvaluationStatus,
        ),
        summary=read_json(
            destination / "development_evaluation_summary.json",
            DevelopmentEvaluationSummary,
        ),
        replay_manifest=read_json(
            destination / "development_evaluation_replay_manifest.json",
            DevelopmentEvaluationReplayManifest,
        ),
    )


def verify_development_evaluation_publication(
    output_dir: str | Path,
    *,
    expected_request: EvaluationRequestIdentity | None = None,
) -> EvaluationPublicationManifest:
    root = _resolve(output_dir)
    lock = read_json(root / "evaluation_publication_lock.json", EvaluationPublicationLock)
    validate_manifest_hash(lock)
    manifest = read_json(
        root / "evaluation_publication_manifest.json",
        EvaluationPublicationManifest,
    )
    validate_manifest_hash(manifest)
    if lock.publication_manifest_hash != manifest.manifest_hash:
        raise DevelopmentEvaluationError("publication lock and manifest differ")
    if expected_request is not None and (
        lock.request_identity_hash != expected_request.manifest_hash
        or manifest.request_identity_hash != expected_request.manifest_hash
        or lock.candidate_evaluation_binding_hash
        != expected_request.candidate_evaluation_binding_hash
        or manifest.candidate_evaluation_binding_hash
        != expected_request.candidate_evaluation_binding_hash
    ):
        raise DevelopmentEvaluationError("publication request identity mismatch")
    status = read_json(
        root / "development_evaluation_status.json",
        DevelopmentEvaluationStatus,
    )
    summary = read_json(
        root / "development_evaluation_summary.json",
        DevelopmentEvaluationSummary,
    )
    replay = read_json(
        root / "development_evaluation_replay_manifest.json",
        DevelopmentEvaluationReplayManifest,
    )
    canonical_publication = read_json(
        root / "development_evaluation_publication_identity.json",
        DevelopmentEvaluationPublicationIdentity,
    )
    for artifact in (status, summary, replay):
        validate_manifest_hash(artifact)
        if (
            artifact.candidate_evaluation_binding_hash
            != lock.candidate_evaluation_binding_hash
        ):
            raise DevelopmentEvaluationError(
                "publication candidate evaluation binding mismatch"
            )
    if (
        lock.terminal_status_hash != status.manifest_hash
        or lock.summary_hash != summary.manifest_hash
        or lock.replay_manifest_hash != replay.manifest_hash
    ):
        raise DevelopmentEvaluationError(
            "publication lock terminal artifact binding differs"
        )
    if (
        replay.canonical_replay_hash
        != canonical_publication.canonical_replay_hash
        or replay.canonical_identity_hashes
        != canonical_publication.canonical_identity_hashes
        or canonical_publication.candidate_evaluation_binding_hash
        != lock.candidate_evaluation_binding_hash
    ):
        raise DevelopmentEvaluationError(
            "canonical publication identity differs from replay or lock"
        )
    expected_paths = {item.path for item in manifest.artifacts} | {
        "evaluation_publication_manifest.json",
        "evaluation_publication_lock.json",
    }
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    if actual_paths != expected_paths:
        raise DevelopmentEvaluationError("publication contains missing or extra artifacts")
    for item in manifest.artifacts:
        path = root / item.path
        if path.stat().st_size != item.size_bytes or sha256_file(path) != item.sha256:
            raise DevelopmentEvaluationError(
                f"publication artifact hash mismatch: {item.path}"
            )
    return manifest


def replay_development_evaluation_publication(
    publication_root: str | Path,
    output_dir: str | Path,
) -> DevelopmentEvaluationResult:
    """Reconstruct scientific artifacts from one verified publication."""

    source = _resolve(publication_root)
    destination = _resolve(output_dir)
    verify_development_evaluation_publication(source)
    if destination.exists() and any(destination.iterdir()):
        raise DevelopmentEvaluationError("replay output directory must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    original = _read_result(source)
    binding = read_json(
        source / "candidate_evaluation_binding.json",
        CandidateEvaluationBinding,
    )
    validate_candidate_evaluation_binding(binding)
    comparison = compare_retrieval_runs(
        baseline=original.baseline_run,
        candidate=original.candidate_run,
        output_dir=destination / "comparison",
        created_at=original.status.started_at,
    )
    if comparison.manifest_hash != (
        original.replay_manifest.comparison_hash
    ):
        raise DevelopmentEvaluationError("replayed comparison hash differs")
    summary = reconstruct_development_evaluation_summary(source)
    if summary != original.summary:
        raise DevelopmentEvaluationError("replayed evaluation summary differs")
    write_json(destination / "development_evaluation_status.json", original.status)
    write_json(destination / "candidate_evaluation_binding.json", binding)
    write_json(destination / "development_evaluation_summary.json", summary)
    write_json(
        destination / "development_evaluation_replay_manifest.json",
        original.replay_manifest,
    )
    for relative in (
        "comparison/retrieval_comparison.json",
        "comparison/retrieval_delta_report.md",
        "comparison/retrieval_arena_runs.jsonl",
        "comparison/retrieval_experiment_manifest.json",
        "development_evaluation_status.json",
        "candidate_evaluation_binding.json",
        "development_evaluation_summary.json",
        "development_evaluation_replay_manifest.json",
    ):
        if (source / relative).read_bytes() != (destination / relative).read_bytes():
            raise DevelopmentEvaluationError(
                f"replayed artifact is not byte-identical: {relative}"
            )
    return DevelopmentEvaluationResult(
        output_dir=destination,
        oracle_manifest=original.oracle_manifest,
        candidate_manifest=original.candidate_manifest,
        baseline_run=original.baseline_run,
        candidate_run=original.candidate_run,
        status=original.status,
        summary=summary,
        replay_manifest=original.replay_manifest,
    )


def _publish_transaction(
    destination: Path,
    request_identity: EvaluationRequestIdentity,
    result: DevelopmentEvaluationResult,
) -> EvaluationPublicationLock:
    excluded = {
        "evaluation_publication_manifest.json",
        "evaluation_publication_lock.json",
    }
    artifacts: list[EvaluationPublicationArtifact] = []
    for item in directory_inventory(destination):
        if item["path"] in excluded:
            continue
        suffix = Path(item["path"]).suffix
        schema_version: str | None = None
        if suffix == ".json":
            try:
                value = json.loads(
                    (destination / item["path"]).read_text(encoding="utf-8")
                )
                if isinstance(value, dict) and isinstance(
                    value.get("schema_version"), str
                ):
                    schema_version = value["schema_version"]
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                schema_version = None
        artifacts.append(
            EvaluationPublicationArtifact(
                path=item["path"],
                artifact_class={
                    ".json": "json",
                    ".jsonl": "jsonl",
                    ".txt": "text",
                    ".md": "text",
                    ".csv": "text",
                }.get(suffix, "raw_runner_artifact"),
                schema_version=schema_version,
                size_bytes=item["size_bytes"],
                sha256=item["sha256"],
                parent_identity=request_identity.request_id,
                derivation_edge="evaluation_request_to_published_artifact",
                publication_state="published",
            )
        )
    manifest_payload = {
        "schema_version": "docspectra.evaluation_publication_manifest.v1",
        "publication_id": stable_id(
            "evaluation_publication",
            {
                "request_identity_hash": request_identity.manifest_hash,
                "artifacts": [item.model_dump(mode="json") for item in artifacts],
            },
        ),
        "request_identity_hash": request_identity.manifest_hash,
        "candidate_evaluation_binding_hash": (
            request_identity.candidate_evaluation_binding_hash
        ),
        "artifacts": artifacts,
        "optional_missing": {},
        "publication_state": "prepared",
        "metadata": {},
    }
    manifest = EvaluationPublicationManifest.model_validate(
        finalize_manifest(manifest_payload)
    )
    write_json(destination / "evaluation_publication_manifest.json", manifest)
    lock_payload = {
        "schema_version": "docspectra.evaluation_publication_lock.v1",
        "publication_id": manifest.publication_id,
        "request_identity_hash": request_identity.manifest_hash,
        "candidate_evaluation_binding_hash": (
            request_identity.candidate_evaluation_binding_hash
        ),
        "publication_manifest_hash": manifest.manifest_hash,
        "terminal_status_hash": result.status.manifest_hash,
        "summary_hash": result.summary.manifest_hash,
        "replay_manifest_hash": result.replay_manifest.manifest_hash,
        "publication_state": "completed",
        "metadata": {},
    }
    lock = EvaluationPublicationLock.model_validate(finalize_manifest(lock_payload))
    write_json(destination / "evaluation_publication_lock.json", lock)
    return lock


def _write_canonical_publication_identity(
    destination: Path,
    request_identity: EvaluationRequestIdentity,
    replay: DevelopmentEvaluationReplayManifest,
) -> DevelopmentEvaluationPublicationIdentity:
    if (
        replay.canonical_replay_hash is None
        or replay.canonical_identity_hashes is None
    ):
        raise DevelopmentEvaluationError(
            "canonical publication requires v3 evaluation replay identity"
        )
    excluded = {
        "development_evaluation_publication_identity.json",
        "evaluation_publication_manifest.json",
        "evaluation_publication_lock.json",
    }
    inventory = [
        item
        for item in directory_inventory(destination)
        if item["path"] not in excluded
    ]
    values = {
        "schema_version": (
            "docspectra.development_evaluation_publication_identity.v1"
        ),
        "request_identity_hash": request_identity.manifest_hash,
        "candidate_evaluation_binding_hash": (
            request_identity.candidate_evaluation_binding_hash
        ),
        "canonical_replay_hash": replay.canonical_replay_hash,
        "canonical_identity_hashes": replay.canonical_identity_hashes,
        "published_paths": sorted(item["path"] for item in inventory),
        "metadata": {},
    }
    canonical_payload = {
        key: value for key, value in values.items() if key != "metadata"
    }
    canonical_publication_hash = sha256_json(canonical_payload)
    lock_payload = {
        "schema_version": "docspectra.canonical_publication_lock.v1",
        "canonical_publication_hash": canonical_publication_hash,
        "canonical_replay_hash": replay.canonical_replay_hash,
        "status_hash": replay.canonical_identity_hashes["status"],
        "summary_hash": replay.canonical_identity_hashes["summary"],
    }
    complete = {
        **values,
        "canonical_publication_hash": canonical_publication_hash,
        "canonical_lock_hash": sha256_json(lock_payload),
        "operational_publication_audit_hash": sha256_json(
            {
                "schema_version": (
                    "docspectra.operational_publication_inventory.v1"
                ),
                "artifacts": inventory,
            }
        ),
    }
    identity = DevelopmentEvaluationPublicationIdentity.model_validate(
        {
            **complete,
            "record_hash": sha256_json(
                {
                    key: value
                    for key, value in complete.items()
                    if key != "metadata"
                }
            ),
        }
    )
    write_json(
        destination / "development_evaluation_publication_identity.json",
        identity,
    )
    return identity


def _now(value: datetime | None) -> datetime:
    observed = value or datetime.now(UTC)
    if observed.tzinfo is None or observed.utcoffset() is None:
        raise DevelopmentEvaluationError("timestamps must be timezone-aware")
    return observed


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _load_policy(path: str | Path, model_type: type[Any], expected_hash: str) -> Any:
    source = _resolve(path)
    if sha256_portable_file(source) != expected_hash:
        raise DevelopmentEvaluationError(f"policy file hash mismatch: {source}")
    try:
        payload = load_portable_yaml(source)
        return model_type.model_validate(payload)
    except (OSError, yaml.YAMLError, ValueError) as error:
        raise DevelopmentEvaluationError(f"invalid policy {source}: {error}") from error


def _authoring_hash(root: Path) -> str:
    return sha256_json(directory_inventory(root))


def validate_candidate_observed_identity(
    workflow_root: str | Path,
    condition: WorkflowConditionRecord,
) -> ExecutionManifest | None:
    """Admit candidate identity only from matching condition execution evidence."""

    condition_root = _resolve(workflow_root) / condition.artifact_root
    lane_call_set_path = condition_root / "lane" / "condition_call_set_manifest.json"
    if not lane_call_set_path.is_file():
        lane_call_set_path = condition_root / "condition_call_set_manifest.json"
    call_set: ConditionCallSetManifest | None = None
    if lane_call_set_path.is_file() and condition.call_set_manifest_hash is not None:
        call_set = read_json(lane_call_set_path, ConditionCallSetManifest)
        if (
            call_set.manifest_hash != condition.call_set_manifest_hash
            or call_set.condition_id != condition.condition_id.value
            or call_set.condition_execution_id != condition.run_id
        ):
            raise DevelopmentEvaluationError(
                "candidate condition call-set differs from workflow evidence"
            )
    elif condition.schema_version == "docspectra.workflow_condition.v2":
        raise DevelopmentEvaluationError(
            "candidate admission lacks exact condition call-set evidence"
        )
    execution_path = condition_root / "observability" / "execution_manifest.json"
    if not execution_path.is_file():
        if (
            condition.observed_model_identity_hash is not None
            or condition.observed_model_digest is not None
            or (
                call_set is not None
                and (
                    call_set.semantics
                    is not ConditionCallSemantics.BASELINE_NO_MODEL
                    or call_set.expected_request_count != 0
                )
            )
        ):
            raise DevelopmentEvaluationError(
                "candidate admission lacks observed model identity evidence"
            )
        return None
    execution = read_json(execution_path, ExecutionManifest)
    observability_path = condition_root / "observability" / "observability_manifest.json"
    if not observability_path.is_file():
        raise DevelopmentEvaluationError(
            "candidate admission lacks observability publication evidence"
        )
    observability = read_json(observability_path, ObservabilityManifest)
    validate_manifest_hash(observability)
    if (
        observability.manifest_hash != condition.observability_manifest_hash
        or (
            call_set is not None
            and observability.condition_call_set_manifest_hash
            != call_set.manifest_hash
        )
    ):
        raise DevelopmentEvaluationError(
            "candidate observability publication differs from condition call-set"
        )
    if (
        execution.inference_parameters.get("backend")
        == InferenceBackendId.OLLAMA.value
    ):
        observed = execution.observed_model_identity
        observed_post = execution.observed_model_identity_post
        if (
            observed is None
            or observed_post is None
            or condition.observed_model_identity_hash is None
            or condition.observed_model_digest is None
        ):
            raise DevelopmentEvaluationError(
                "candidate admission lacks observed model identity"
            )
        if (
            observed.identity_hash != observed_post.identity_hash
            or observed.model_digest != observed_post.model_digest
            or condition.observed_model_identity_hash != observed.identity_hash
            or condition.observed_model_digest != observed.model_digest
            or (
                call_set is not None
                and (
                    call_set.observed_model_identity_hash
                    != observed.identity_hash
                    or call_set.observed_model_digest != observed.model_digest
                )
            )
        ):
            raise DevelopmentEvaluationError(
                "candidate observed model identity does not match condition evidence"
            )
    elif (
        condition.observed_model_identity_hash is not None
        or condition.observed_model_digest is not None
    ):
        raise DevelopmentEvaluationError(
            "candidate condition substitutes observed identity for a non-Ollama execution"
        )
    return execution


def _validate_workflow_boundary(
    request: DevelopmentCandidateEvaluationRequest,
) -> tuple[
    WorkflowConformanceManifest,
    WorkflowConditionRecord,
    CandidateBranchManifest,
    SourceSnapshotIdentity,
]:
    workflow = read_json(
        request.workflow_manifest_path, WorkflowConformanceManifest
    )
    validate_manifest_hash(workflow)
    if not workflow.development_only:
        raise DevelopmentEvaluationError("candidate workflow must be development-only")
    condition = read_json(request.condition_record_path, WorkflowConditionRecord)
    expected_condition = WorkflowConditionId(request.condition.value)
    if condition.condition_id is not expected_condition:
        raise DevelopmentEvaluationError("condition record differs from request")
    if condition.status is not RunStatus.COMPLETED:
        raise DevelopmentEvaluationError("candidate condition is not completed")
    embedded = next(
        (
            item
            for item in workflow.condition_records
            if item.condition_id is expected_condition
        ),
        None,
    )
    if embedded != condition:
        raise DevelopmentEvaluationError(
            "workflow and condition-record identities differ"
        )
    workflow_root = _resolve(request.workflow_root)
    validate_candidate_observed_identity(workflow_root, condition)
    branch = read_json(
        request.candidate_branch_manifest_path, CandidateBranchManifest
    )
    validate_manifest_hash(branch)
    if (
        branch.manifest_hash != condition.candidate_manifest_hash
        or branch.candidate_branch != condition.candidate_branch
        or branch.candidate_commit != condition.candidate_commit
        or branch.candidate_tree != condition.candidate_tree
        or branch.corpus_id != request.corpus_id
    ):
        raise DevelopmentEvaluationError(
            "candidate branch manifest differs from completed workflow condition"
        )
    source = read_json(request.source_identity_path, SourceSnapshotIdentity)
    validate_manifest_hash(source)
    if (
        workflow.source_identity_id != source.source_identity_id
        or workflow.corpus_id != source.corpus_id
        or workflow.upstream_commit != source.upstream_commit
        or workflow.upstream_tree != source.upstream_tree
        or workflow.translated_tree != source.translated_tree
        or request.corpus_id != source.corpus_id
        or branch.source_commit != workflow.source_commit
    ):
        raise DevelopmentEvaluationError(
            "source, corpus, workflow, and branch identities differ"
        )
    scan_path = workflow_root / "authoring_isolation_scan.json"
    scan = read_json(scan_path, AuthoringIsolationScan)
    if not scan.passed or scan.forbidden_fields:
        raise DevelopmentEvaluationError(
            "workflow authoring isolation scan did not pass"
        )
    return workflow, condition, branch, source


def _corpus_hash(inventory: list[Any]) -> str:
    return sha256_json(
        [
            item.model_dump(mode="json")
            for item in inventory
            if item.path.startswith("corpus/")
        ]
    )


def _dataset_manifest(
    *,
    role: str,
    export: Any,
    dataset_root: Path,
    corpus_id: str,
    source: SourceSnapshotIdentity,
    branch: CandidateBranchManifest | None,
    materialized_commit: str,
    materialized_tree: str,
    materialized_inventory_hash: str,
    frozen_binding: FrozenCorpusBinding | None,
    candidate_evaluation_binding: CandidateEvaluationBinding | None,
    exporter_policy: PinnedCikmExporterPolicy,
    exporter_policy_hash: str,
    support_hash: str,
    created_at: datetime,
) -> PinnedCikmDatasetManifest:
    inventory = core_dataset_inventory(dataset_root)
    graph_hash_value = sha256_file(dataset_root / "graph_edges.csv")
    policy_graph_hash = graph_policy_hash(
        exporter_policy.graph_policy_id, exporter_policy_hash
    )
    payload = {
        "schema_version": "docspectra.pinned_cikm_dataset_manifest.v2",
        "dataset_id": stable_id(
            "pinned_cikm_dataset",
            {
                "role": role,
                "corpus_id": corpus_id,
                "core_dataset_hash": core_dataset_hash(dataset_root),
                "candidate_commit": (
                    branch.candidate_commit if branch is not None else None
                ),
            },
        ),
        "corpus_id": corpus_id,
        "role": role,
        "source_identity_id": source.source_identity_id,
        "source_commit": source.upstream_commit,
        "source_tree": source.upstream_tree,
        "translated_execution_commit": source.translated_commit,
        "translated_execution_tree": source.translated_tree,
        "materialized_commit": materialized_commit,
        "materialized_tree": materialized_tree,
        "materialized_inventory_hash": materialized_inventory_hash,
        "frozen_corpus_binding_hash": (
            frozen_binding.binding_hash if frozen_binding is not None else None
        ),
        "candidate_evaluation_binding_hash": (
            candidate_evaluation_binding.binding_hash
            if candidate_evaluation_binding is not None
            else None
        ),
        "candidate_branch": (
            branch.candidate_branch if branch is not None else None
        ),
        "candidate_commit": (
            branch.candidate_commit if branch is not None else None
        ),
        "candidate_tree": branch.candidate_tree if branch is not None else None,
        "exporter_source_commit": exporter_policy.exporter_source_commit,
        "exporter_policy_hash": exporter_policy_hash,
        "graph_policy_hash": policy_graph_hash,
        "source_page_count": export.source_page_count,
        "corpus_document_count": export.corpus_document_count,
        "faq_page_count": export.faq_page_count,
        "question_count": export.question_count,
        "answer_count": export.answer_count,
        "graph_edge_count": export.graph_edge_count,
        "ordered_query_ids": export.ordered_query_ids,
        "question_hash": sha256_file(dataset_root / "questions.jsonl"),
        "answer_hash": sha256_file(dataset_root / "answers.jsonl"),
        "graph_hash": graph_hash_value,
        "support_hash": support_hash,
        "corpus_hash": _corpus_hash(inventory),
        "core_dataset_hash": core_dataset_hash(dataset_root),
        "document_id_map_hash": document_id_map_hash(
            dataset_root / "document_id_map.jsonl"
        ),
        "core_inventory": inventory,
        "created_at": created_at,
        "metadata": {},
    }
    return PinnedCikmDatasetManifest.model_validate(finalize_manifest(payload))


def _baseline_run(
    baseline: RetainedDevelopmentBaseline, baseline_path: Path
) -> RetrievalArenaRun:
    return RetrievalArenaRun(
        retrieval_run_id=stable_id(
            "retrieval_run",
            {"baseline_id": baseline.baseline_id, "role": "retained"},
        ),
        experiment_id=baseline.experiment_id,
        corpus_id=baseline.corpus_id,
        condition=RetrievalCondition.BASELINE,
        repo_path="retained-development-baseline",
        git_commit=baseline.source_commit,
        config_path="retained-development-config",
        started_at=baseline.started_at,
        completed_at=baseline.completed_at,
        status=RunStatus.COMPLETED,
        metrics=dict(sorted(baseline.metrics.items())),
        unavailable_metrics=dict(sorted(baseline.unavailable_metrics.items())),
        artifact_paths=[],
        retrieval_arena_repo="retained-development-evaluator",
        retrieval_arena_commit=baseline.retrieval_arena_commit,
        retrieval_arena_ref=None,
        retrieval_arena_dirty=False,
        config_hash=baseline.config_hash,
        scoring_hash=baseline.scoring_hash,
        query_set_id=baseline.query_set_id,
        query_set_hash=baseline.query_set_hash,
        corpus_snapshot_id=baseline.corpus_snapshot_id,
        graph_snapshot_id=baseline.graph_snapshot_id,
        graph_transformation_version=baseline.graph_transformation_version,
        support_surface_id=baseline.support_surface_id,
        resolved_run_identity_hash=baseline.manifest_hash,
        replay_manifest_path=str(baseline_path),
        replay_manifest_hash=baseline.manifest_hash,
        metric_schema_version=baseline.metric_schema_version,
        dataset_manifest_hash=baseline.dataset_manifest_hash,
        ordered_query_ids=baseline.ordered_query_ids,
        question_hash=baseline.question_hash,
        answer_hash=baseline.answer_hash,
        support_hash=baseline.support_hash,
        exporter_policy_hash=baseline.exporter_policy_hash,
        evaluator_policy_hash=baseline.evaluator_policy_hash,
        immutable_evaluator_policy_hash=baseline.immutable_evaluator_policy_hash,
        retained_baseline_lock_hash=baseline.baseline_lock_hash,
        graph_policy_hash=baseline.graph_policy_hash,
    )


def _candidate_run(
    *,
    request: DevelopmentCandidateEvaluationRequest,
    branch: CandidateBranchManifest,
    dataset: PinnedCikmDatasetManifest,
    baseline: RetainedDevelopmentBaseline,
    evaluator_policy: DevelopmentEvaluatorPolicy,
    evaluator_policy_hash: str,
    immutable_evaluator_policy_hash: str,
    output_dir: Path,
    started_at: datetime,
    completed_at: datetime,
    process_status: RunStatus,
    runner: RetrievalRunnerOutput | None,
    unavailable_reason: str | None,
) -> RetrievalArenaRun:
    output_hashes = {
        path.relative_to(output_dir).as_posix(): sha256_file(path)
        for path in sorted(output_dir.rglob("*"))
        if path.is_file()
    }
    metrics: dict[str, float | None]
    unavailable: dict[str, str]
    artifact_paths: list[str]
    if runner is None:
        metrics = {name: None for name in evaluator_policy.declared_metrics}
        unavailable = {
            name: unavailable_reason or "candidate_evaluation_incomplete"
            for name in evaluator_policy.declared_metrics
        }
        artifact_paths = sorted(output_hashes)
    else:
        metrics = dict(runner.metrics)
        metrics.update({name: None for name in runner.unavailable_metrics})
        unavailable = dict(runner.unavailable_metrics)
        artifact_paths = sorted(runner.artifact_paths)
    corpus_snapshot_id = stable_id(
        "retrieval_corpus_snapshot",
        {"corpus_hash": dataset.corpus_hash, "candidate_tree": branch.candidate_tree},
    )
    graph_snapshot_id = stable_id(
        "retrieval_graph_snapshot",
        {"graph_hash": dataset.graph_hash, "graph_policy_hash": dataset.graph_policy_hash},
    )
    resolved_identity = sha256_json(
        {
            "candidate_branch_manifest_hash": branch.manifest_hash,
            "candidate_dataset_manifest_hash": dataset.manifest_hash,
            "retrieval_arena_commit": evaluator_policy.retrieval_arena_commit,
            "exporter_policy_hash": dataset.exporter_policy_hash,
            "evaluator_policy_hash": evaluator_policy_hash,
            "immutable_evaluator_policy_hash": (
                immutable_evaluator_policy_hash
            ),
            "retained_baseline_lock_hash": baseline.baseline_lock_hash,
            "config_hash": request.retrieval_config_hash,
            "scoring_hash": request.scoring_hash,
            "ordered_query_ids": dataset.ordered_query_ids,
            "question_hash": dataset.question_hash,
            "answer_hash": dataset.answer_hash,
            "support_hash": dataset.support_hash,
            "graph_policy_hash": dataset.graph_policy_hash,
            "metric_schema_version": evaluator_policy.metric_schema_version,
        }
    )
    run_id = stable_id(
        "retrieval_run",
        {
            "evaluation_id": request.evaluation_id,
            "condition": request.condition.value,
            "resolved_run_identity_hash": resolved_identity,
        },
    )
    replay_payload = {
        "schema_version": "docspectra.retrieval_replay_manifest.v1",
        "retrieval_run_id": run_id,
        "experiment_id": request.experiment_id,
        "dataset_id": dataset.dataset_id,
        "corpus_id": request.corpus_id,
        "condition": request.condition,
        "query_set_id": baseline.query_set_id,
        "query_set_hash": baseline.query_set_hash,
        "corpus_snapshot_id": corpus_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "graph_transformation_version": baseline.graph_transformation_version,
        "support_surface_id": baseline.support_surface_id,
        "retrieval_arena_commit": evaluator_policy.retrieval_arena_commit,
        "config_hash": request.retrieval_config_hash,
        "scoring_hash": request.scoring_hash,
        "metric_schema_version": evaluator_policy.metric_schema_version,
        "resolved_run_identity_hash": resolved_identity,
        "status": process_status,
        "output_artifact_hashes": dict(sorted(output_hashes.items())),
        "execution_manifest_hash": sha256_json(
            {"development_only": True, "evaluation_id": request.evaluation_id}
        ),
        "started_at": started_at,
        "completed_at": completed_at,
        "metadata": {"development_only": True},
    }
    replay = RetrievalReplayManifest.model_validate(finalize_manifest(replay_payload))
    replay_path = output_dir / "retrieval_replay_manifest.json"
    write_json(replay_path, replay)
    run = RetrievalArenaRun(
        retrieval_run_id=run_id,
        experiment_id=request.experiment_id,
        corpus_id=request.corpus_id,
        condition=request.condition,
        repo_path=request.source_repository_path,
        git_commit=branch.candidate_commit,
        config_path=request.retrieval_config_path,
        started_at=started_at,
        completed_at=completed_at,
        status=process_status,
        metrics=dict(sorted(metrics.items())),
        unavailable_metrics=dict(sorted(unavailable.items())),
        artifact_paths=artifact_paths,
        retrieval_arena_repo="injected-development-evaluator",
        retrieval_arena_commit=evaluator_policy.retrieval_arena_commit,
        retrieval_arena_ref=None,
        retrieval_arena_dirty=False,
        config_hash=request.retrieval_config_hash,
        scoring_hash=request.scoring_hash,
        query_set_id=baseline.query_set_id,
        query_set_hash=baseline.query_set_hash,
        corpus_snapshot_id=corpus_snapshot_id,
        graph_snapshot_id=graph_snapshot_id,
        graph_transformation_version=baseline.graph_transformation_version,
        support_surface_id=baseline.support_surface_id,
        resolved_run_identity_hash=resolved_identity,
        replay_manifest_path=str(replay_path),
        replay_manifest_hash=replay.manifest_hash,
        metric_schema_version=evaluator_policy.metric_schema_version,
        dataset_manifest_hash=dataset.manifest_hash,
        ordered_query_ids=dataset.ordered_query_ids,
        question_hash=dataset.question_hash,
        answer_hash=dataset.answer_hash,
        support_hash=dataset.support_hash,
        exporter_policy_hash=dataset.exporter_policy_hash,
        evaluator_policy_hash=evaluator_policy_hash,
        immutable_evaluator_policy_hash=(
            immutable_evaluator_policy_hash
        ),
        retained_baseline_lock_hash=baseline.baseline_lock_hash,
        graph_policy_hash=dataset.graph_policy_hash,
    )
    write_json(output_dir / "retrieval_arena_run.json", run)
    return run


def _build_summary(
    *,
    evaluation_id: str,
    status: DevelopmentEvaluationStatus,
    comparison: RetrievalComparison,
    baseline_run: RetrievalArenaRun,
    candidate_run: RetrievalArenaRun,
    oracle_manifest: PinnedCikmDatasetManifest,
    candidate_manifest: PinnedCikmDatasetManifest,
    created_at: datetime,
) -> DevelopmentEvaluationSummary:
    available = [item for item in comparison.retrieval_drift if item.available]
    nonzero = [item for item in available if item.delta != 0]
    terminal = status.terminal_status
    block = DevelopmentEvaluationBlockSummary(
        block_id=evaluation_id,
        condition=candidate_run.condition,
        status=terminal,
        baseline_run_id=baseline_run.retrieval_run_id,
        candidate_run_id=candidate_run.retrieval_run_id,
        comparison_id=comparison.comparison_id,
        comparison_status=comparison.status,
        candidate_branch=candidate_manifest.candidate_branch or "",
        candidate_commit=candidate_manifest.candidate_commit or "",
        candidate_tree=candidate_manifest.candidate_tree or "",
        corpus_changed=(
            candidate_manifest.corpus_hash != oracle_manifest.corpus_hash
        ),
        available_metric_count=len(available),
        nonzero_delta_count=len(nonzero),
    )
    payload = {
        "schema_version": "docspectra.development_evaluation_summary.v1",
        "evaluation_id": evaluation_id,
        "candidate_evaluation_binding_hash": (
            candidate_manifest.candidate_evaluation_binding_hash
        ),
        "development_only": True,
        "blocks": [block],
        "aggregate": {
            "block_count": 1,
            "completed_count": int(
                terminal is DevelopmentTerminalStatus.COMPLETED
            ),
            "failed_count": int(terminal is DevelopmentTerminalStatus.FAILED),
            "incomplete_count": int(
                terminal is DevelopmentTerminalStatus.INCOMPLETE
            ),
            "mismatched_count": int(
                terminal is DevelopmentTerminalStatus.MISMATCHED
            ),
            "available_metric_count": len(available),
            "nonzero_delta_count": len(nonzero),
        },
        "ordered_query_ids": candidate_manifest.ordered_query_ids,
        "question_hash": candidate_manifest.question_hash,
        "answer_hash": candidate_manifest.answer_hash,
        "support_hash": candidate_manifest.support_hash,
        "exporter_policy_hash": candidate_run.exporter_policy_hash,
        "evaluator_policy_hash": candidate_run.evaluator_policy_hash,
        "immutable_evaluator_policy_hash": (
            candidate_run.immutable_evaluator_policy_hash
        ),
        "baseline_lock_hash": candidate_run.retained_baseline_lock_hash,
        "config_hash": candidate_run.config_hash,
        "scoring_hash": candidate_run.scoring_hash,
        "metric_schema_version": candidate_run.metric_schema_version,
        "created_at": created_at,
        "metadata": {},
    }
    return DevelopmentEvaluationSummary.model_validate(finalize_manifest(payload))


def reconstruct_development_evaluation_summary(
    output_dir: str | Path,
) -> DevelopmentEvaluationSummary:
    """Reconstruct the published aggregate summary from normalized raw artifacts."""

    root = _resolve(output_dir)
    status = read_json(
        root / "development_evaluation_status.json",
        DevelopmentEvaluationStatus,
    )
    comparison = read_json(
        root / "comparison" / "retrieval_comparison.json",
        RetrievalComparison,
    )
    baseline_run = read_json(
        root / "baseline_retrieval_arena_run.json",
        RetrievalArenaRun,
    )
    candidate_run = read_json(
        root / "candidate_run" / "retrieval_arena_run.json",
        RetrievalArenaRun,
    )
    oracle_manifest = read_json(
        root / "unchanged_source_oracle" / "pinned_cikm_dataset_manifest.json",
        PinnedCikmDatasetManifest,
    )
    candidate_manifest = read_json(
        root / "candidate_dataset" / "pinned_cikm_dataset_manifest.json",
        PinnedCikmDatasetManifest,
    )
    return _build_summary(
        evaluation_id=status.evaluation_id,
        status=status,
        comparison=comparison,
        baseline_run=baseline_run,
        candidate_run=candidate_run,
        oracle_manifest=oracle_manifest,
        candidate_manifest=candidate_manifest,
        created_at=status.started_at,
    )


def evaluate_pinned_development_candidate(
    *,
    request: DevelopmentCandidateEvaluationRequest,
    output_dir: str | Path,
    started_at: datetime | None = None,
    process_runner: ProcessRunner | None = None,
    failure_injector: FailureInjector | None = None,
) -> DevelopmentEvaluationResult:
    """Run the exact development-only candidate path and publish replay artifacts."""

    start = _now(started_at)
    destination = _resolve(output_dir)
    workflow_root = _resolve(request.workflow_root)
    if destination == workflow_root or workflow_root in destination.parents:
        raise DevelopmentEvaluationError(
            "evaluation output must remain outside the authoring/workflow root"
        )
    destination.mkdir(parents=True, exist_ok=True)
    request_identity = _request_identity(request)
    request_operational_audit = _request_operational_audit(request)
    request_path = destination / "evaluation_request_identity.json"
    request_audit_path = destination / "evaluation_request_operational_audit.json"
    binding_path = destination / "candidate_evaluation_binding.json"
    journal_path = destination / "evaluation_transaction_journal.json"
    lock_path = destination / "evaluation_publication_lock.json"
    if lock_path.is_file():
        verify_development_evaluation_publication(
            destination,
            expected_request=request_identity,
        )
        return _read_result(destination)
    adopt_raw = False
    if journal_path.is_file():
        retained_audit = read_json(
            request_audit_path, EvaluationRequestOperationalAudit
        )
        if retained_audit != request_operational_audit:
            raise DevelopmentEvaluationError(
                "conflicting operational request evidence cannot be adopted"
            )
        retained_binding = read_json(binding_path, CandidateEvaluationBinding)
        validate_candidate_evaluation_binding(retained_binding)
        if (
            retained_binding
            != request.candidate_evaluation_binding
            or retained_binding.binding_hash
            != request_identity.candidate_evaluation_binding_hash
        ):
            raise DevelopmentEvaluationError(
                "durable candidate evaluation binding differs on resume"
            )
        journal = read_json(journal_path, EvaluationTransactionJournal)
        if journal.request_identity != request_identity:
            raise DevelopmentEvaluationError(
                "conflicting evaluation request identity cannot be adopted"
            )
        validate_manifest_hash(read_json(request_path, EvaluationRequestIdentity))
        last_state = journal.transitions[-1].state
        raw_manifest = destination / "candidate_run/immutable_evaluator_execution.json"
        if last_state in {
            EvaluationJournalState.DISPATCHED,
            EvaluationJournalState.RAW_RESULT_RECEIVED,
            EvaluationJournalState.POST_OBSERVED,
            EvaluationJournalState.NORMALIZED,
            EvaluationJournalState.COMPARED,
            EvaluationJournalState.SUMMARIZED,
            EvaluationJournalState.PUBLICATION_PREPARED,
            EvaluationJournalState.COMPLETED,
        }:
            if not raw_manifest.is_file():
                journal = _write_transition(
                    destination,
                    journal,
                    EvaluationJournalState.INCOMPLETE,
                    observed_at=start,
                    detail="ambiguous post-dispatch state lacks durable raw result",
                )
                raise DevelopmentEvaluationError(
                    "ambiguous post-dispatch state refuses a second evaluator call"
                )
            if last_state is EvaluationJournalState.COMPLETED:
                result = _read_result(destination)
                _write_canonical_publication_identity(
                    destination,
                    request_identity,
                    result.replay_manifest,
                )
                _publish_transaction(destination, request_identity, result)
                verify_development_evaluation_publication(
                    destination,
                    expected_request=request_identity,
                )
                return result
            adopt_raw = True
            for derived_name in (
                "retrieval_arena_run.json",
                "retrieval_replay_manifest.json",
                "adapter_invocation.json",
            ):
                (destination / "candidate_run" / derived_name).unlink(missing_ok=True)
            for child in list(destination.iterdir()):
                if child.name in {
                    "evaluation_request_identity.json",
                    "evaluation_request_operational_audit.json",
                    "evaluation_transaction_journal.json",
                    "candidate_evaluation_binding.json",
                    "candidate_run",
                }:
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        elif last_state in {
            EvaluationJournalState.RESERVED,
            EvaluationJournalState.PRE_DISPATCH,
        }:
            for child in list(destination.iterdir()):
                if child.name in {
                    "evaluation_request_identity.json",
                    "evaluation_request_operational_audit.json",
                    "evaluation_transaction_journal.json",
                    "candidate_evaluation_binding.json",
                }:
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        else:
            raise DevelopmentEvaluationError(
                f"terminal evaluation transaction cannot resume: {last_state.value}"
            )
    else:
        if any(destination.iterdir()):
            raise DevelopmentEvaluationError(
                "unreserved evaluation output directory must be empty"
            )
        write_json(request_path, request_identity)
        write_json(request_audit_path, request_operational_audit)
        assert request.candidate_evaluation_binding is not None
        write_json(binding_path, request.candidate_evaluation_binding)
        initial_payload = {
            "schema_version": "docspectra.evaluation_transaction_journal.v1",
            "request_identity": request_identity,
            "transitions": [],
            "metadata": {},
        }
        initial_payload["journal_hash"] = sha256_json(initial_payload)
        journal = EvaluationTransactionJournal.model_construct(**initial_payload)
        journal = _write_transition(
            destination,
            journal,
            EvaluationJournalState.RESERVED,
            observed_at=start,
            detail="durable evaluation request reservation",
            failure_injector=failure_injector,
        )
    authoring_before = _authoring_hash(workflow_root)
    workflow, _, branch, source = _validate_workflow_boundary(request)
    evaluation_binding = request.candidate_evaluation_binding
    if evaluation_binding is None:
        raise DevelopmentEvaluationError("candidate evaluation binding is missing")
    validate_candidate_evaluation_binding(evaluation_binding)
    if (
        evaluation_binding.evaluation_transaction_id != request.evaluation_id
        or evaluation_binding.experiment_id != request.experiment_id
        or evaluation_binding.condition != request.condition
        or evaluation_binding.execution_id != request.freeze_execution_id
        or evaluation_binding.seed != request.freeze_seed
        or evaluation_binding.source_identity_id != source.source_identity_id
        or evaluation_binding.source_identity_manifest_hash != source.manifest_hash
        or evaluation_binding.upstream_commit != source.upstream_commit
        or evaluation_binding.upstream_tree != source.upstream_tree
        or evaluation_binding.translated_commit != source.translated_commit
        or evaluation_binding.translated_tree != source.translated_tree
        or evaluation_binding.candidate_commit != branch.candidate_commit
        or evaluation_binding.candidate_tree != branch.candidate_tree
    ):
        raise DevelopmentEvaluationError(
            "candidate evaluation binding differs from the admitted request"
        )
    exporter_policy = _load_policy(
        request.exporter_policy_path,
        PinnedCikmExporterPolicy,
        request.exporter_policy_hash,
    )
    evaluator_policy = _load_policy(
        request.evaluator_policy_path,
        DevelopmentEvaluatorPolicy,
        request.evaluator_policy_hash,
    )
    immutable_policy = load_immutable_evaluator_policy(
        request.immutable_evaluator_policy_path,
        expected_file_hash=request.immutable_evaluator_policy_file_hash,
    )
    if exporter_policy.exporter_source_commit != PINNED_CIKM_EXPORTER_COMMIT:
        raise DevelopmentEvaluationError("exporter source commit is not pinned")
    if evaluator_policy.declared_metrics != list(DECLARED_METRICS):
        raise DevelopmentEvaluationError("development metric inventory is not canonical")
    if evaluator_policy.metric_schema_version != "retrieval_metrics.v1":
        raise DevelopmentEvaluationError("development metric schema is not canonical")
    if (
        evaluator_policy.immutable_evaluator_policy_hash
        != immutable_policy.manifest_hash
        or evaluation_binding.exporter_source_commit
        != exporter_policy.exporter_source_commit
        or evaluation_binding.exporter_policy_hash != request.exporter_policy_hash
        or evaluation_binding.evaluator_policy_hash != request.evaluator_policy_hash
        or evaluation_binding.immutable_evaluator_policy_hash
        != immutable_policy.manifest_hash
        or evaluation_binding.evaluator_container_identity_hash
        != sha256_json(immutable_policy.image)
    ):
        raise DevelopmentEvaluationError(
            "development and immutable evaluator policies differ"
        )
    if (
        sha256_portable_file(request.retrieval_config_path)
        != request.retrieval_config_hash
    ):
        raise DevelopmentEvaluationError("retrieval configuration hash mismatch")
    baseline_path = _resolve(request.baseline_manifest_path)
    baseline = read_json(baseline_path, RetainedDevelopmentBaseline)
    validate_manifest_hash(baseline)
    baseline_lock = read_json(request.baseline_lock_path, RetainedBaselineLock)
    validate_manifest_hash(baseline_lock)
    if (
        baseline.baseline_lock_hash != baseline_lock.manifest_hash
        or evaluation_binding.baseline_lock_hash != baseline_lock.manifest_hash
        or baseline_lock.immutable_evaluator_policy_hash
        != immutable_policy.manifest_hash
        or baseline_lock.immutable_evaluator_policy != immutable_policy
        or baseline_lock.evaluator_commit != immutable_policy.retrieval_arena_commit
        or baseline_lock.evaluator_tree != immutable_policy.retrieval_arena_tree
        or baseline_lock.image != immutable_policy.image
    ):
        raise DevelopmentEvaluationError(
            "retained baseline lock and immutable evaluator policy differ"
        )
    support_hash = sha256_file(request.frozen_support_path)

    oracle_dir = destination / "unchanged_source_oracle"
    oracle_materialization = destination / "materialized_source_oracle"
    if source.translated_commit is None:
        raise DevelopmentEvaluationError(
            "development evaluation requires typed translated Git identity"
        )
    try:
        freeze = read_json(
            request.branch_freeze_manifest_path,
            BranchFreezeManifest,
        )
        validate_manifest_hash(freeze)
        if (
            freeze.source_identity_id != source.source_identity_id
            or freeze.source_identity_manifest_hash != source.manifest_hash
            or freeze.upstream_source_commit != source.upstream_commit
            or freeze.upstream_source_tree != source.upstream_tree
            or freeze.translated_execution_commit != source.translated_commit
            or freeze.translated_execution_tree != source.translated_tree
            or freeze.source_commit != source.translated_commit
            or freeze.source_tree != source.translated_tree
        ):
            raise DevelopmentEvaluationError(
                "branch freeze lacks the exact typed source lineage"
            )
        materialize_exact_git_corpus(
            repository=request.source_repository_path,
            commit=source.translated_commit,
            tree=source.translated_tree,
            docs_root=request.source_docs_root,
            expected_inventory=source.translated_inventory,
            output_dir=oracle_materialization,
        )
        candidate_binding = resolve_frozen_corpus_binding(
            branch_freeze_manifest_path=request.branch_freeze_manifest_path,
            experiment_id=request.experiment_id,
            condition_id=request.condition.value,
            source_repo=request.source_repository_path,
            docs_root=request.source_docs_root,
            corpus_id=request.corpus_id,
            candidate_branch_manifest_path=request.candidate_branch_manifest_path,
            execution_id=request.freeze_execution_id,
            seed=request.freeze_seed,
        )
        if (
            candidate_binding.commit != branch.candidate_commit
            or candidate_binding.tree != branch.candidate_tree
            or candidate_binding.source_identity_id
            != stable_id(
                "frozen_source",
                {
                    "source_commit": source.translated_commit,
                    "source_tree": source.translated_tree,
                    "docs_root": request.source_docs_root,
                },
            )
        ):
            raise DevelopmentEvaluationError(
                "frozen candidate binding differs from workflow candidate"
            )
        if (
            evaluation_binding.candidate_commit != candidate_binding.commit
            or evaluation_binding.candidate_tree != candidate_binding.tree
            or evaluation_binding.candidate_ref != candidate_binding.branch_ref
            or evaluation_binding.candidate_inventory_hash
            != candidate_binding.tracked_inventory_hash
            or evaluation_binding.materialization_inventory_hash
            != candidate_binding.tracked_inventory_hash
            or evaluation_binding.freeze_manifest_hash
            != candidate_binding.branch_freeze_manifest_hash
            or evaluation_binding.supervisor_approval_hash
            != candidate_binding.supervisor_approval_hash
            or evaluation_binding.candidate_manifest_hash
            != sha256_file(request.candidate_branch_manifest_path)
            or evaluation_binding.freeze_request_hash != freeze.freeze_request_hash
            or evaluation_binding.frozen_branch_hash
            != next(
                item.branch_hash
                for item in freeze.condition_branches
                if item.execution_id == request.freeze_execution_id
                and item.seed == request.freeze_seed
                and item.condition_id == request.condition.value
            )
        ):
            raise DevelopmentEvaluationError(
                "candidate evaluation binding differs from exact frozen Git materialization"
            )
        candidate_materialization = destination / "materialized_candidate"
        materialize_frozen_corpus(candidate_binding, candidate_materialization)
    except FrozenBindingError as error:
        raise DevelopmentEvaluationError(
            f"frozen Git materialization failed: {error}"
        ) from error
    oracle_export = export_pinned_cikm_dataset(
        docs_root=oracle_materialization,
        output_dir=oracle_dir,
        corpus_name=request.corpus_id,
        faq_patterns=exporter_policy.faq_patterns,
    )
    assert_core_dataset_parity(oracle_dir, request.frozen_oracle_dataset_dir)
    oracle_manifest = _dataset_manifest(
        role="unchanged_source_oracle",
        export=oracle_export,
        dataset_root=oracle_dir,
        corpus_id=request.corpus_id,
        source=source,
        branch=None,
        materialized_commit=source.translated_commit,
        materialized_tree=source.translated_tree,
        materialized_inventory_hash=sha256_json(
            [item.model_dump(mode="json") for item in source.translated_inventory]
        ),
        frozen_binding=None,
        candidate_evaluation_binding=None,
        exporter_policy=exporter_policy,
        exporter_policy_hash=request.exporter_policy_hash,
        support_hash=support_hash,
        created_at=start,
    )
    write_json(oracle_dir / "pinned_cikm_dataset_manifest.json", oracle_manifest)

    candidate_dir = destination / "candidate_dataset"
    candidate_export = export_pinned_cikm_dataset(
        docs_root=candidate_materialization,
        output_dir=candidate_dir,
        corpus_name=request.corpus_id,
        faq_patterns=exporter_policy.faq_patterns,
    )
    candidate_manifest = _dataset_manifest(
        role="candidate",
        export=candidate_export,
        dataset_root=candidate_dir,
        corpus_id=request.corpus_id,
        source=source,
        branch=branch,
        materialized_commit=candidate_binding.commit,
        materialized_tree=candidate_binding.tree,
        materialized_inventory_hash=candidate_binding.tracked_inventory_hash,
        frozen_binding=candidate_binding,
        candidate_evaluation_binding=request.candidate_evaluation_binding,
        exporter_policy=exporter_policy,
        exporter_policy_hash=request.exporter_policy_hash,
        support_hash=support_hash,
        created_at=start,
    )
    observed_dataset_identity_hash = sha256_json(
        {
            "schema_version": "docspectra.bound_candidate_dataset_identity.v1",
            "candidate_commit": candidate_binding.commit,
            "candidate_tree": candidate_binding.tree,
            "candidate_inventory_hash": candidate_binding.tracked_inventory_hash,
            "exporter_source_commit": exporter_policy.exporter_source_commit,
            "exporter_policy_hash": request.exporter_policy_hash,
        }
    )
    if (
        observed_dataset_identity_hash != evaluation_binding.dataset_identity_hash
        or candidate_manifest.candidate_evaluation_binding_hash
        != evaluation_binding.binding_hash
    ):
        raise DevelopmentEvaluationError(
            "candidate export differs from candidate evaluation binding"
        )
    write_json(
        candidate_dir / "pinned_cikm_dataset_manifest.json", candidate_manifest
    )
    _validate_cikm_dataset(candidate_dir)
    candidate_query_hash = sha256_jsonl(candidate_dir / "questions.jsonl")
    frozen_query_hash = sha256_jsonl(
        _resolve(request.frozen_oracle_dataset_dir) / "questions.jsonl"
    )
    identity_mismatches: list[str] = []
    equality_checks = {
        "experiment_id": baseline.experiment_id == request.experiment_id,
        "corpus_id": baseline.corpus_id == request.corpus_id,
        "source_identity_id": baseline.source_identity_id == source.source_identity_id,
        "source_commit": baseline.source_commit == source.upstream_commit,
        "source_tree": baseline.source_tree == source.upstream_tree,
        "exporter_source_commit": (
            baseline.exporter_source_commit == exporter_policy.exporter_source_commit
        ),
        "exporter_policy_hash": (
            baseline.exporter_policy_hash == request.exporter_policy_hash
        ),
        "evaluator_policy_hash": (
            baseline.evaluator_policy_hash == request.evaluator_policy_hash
        ),
        "immutable_evaluator_policy_hash": (
            baseline.immutable_evaluator_policy_hash
            == evaluator_policy.immutable_evaluator_policy_hash
            == immutable_policy.manifest_hash
        ),
        "baseline_lock_hash": baseline.baseline_lock_hash == baseline_lock.manifest_hash,
        "retrieval_arena_commit": (
            baseline.retrieval_arena_commit
            == evaluator_policy.retrieval_arena_commit
        ),
        "config_hash": baseline.config_hash == request.retrieval_config_hash,
        "scoring_hash": baseline.scoring_hash == request.scoring_hash,
        "metric_schema": (
            baseline.metric_schema_version == evaluator_policy.metric_schema_version
        ),
        "ordered_query_ids": (
            baseline.ordered_query_ids == candidate_manifest.ordered_query_ids
        ),
        "query_set_hash": (
            baseline.query_set_hash == candidate_query_hash == frozen_query_hash
        ),
        "question_hash": (
            baseline.question_hash
            == candidate_manifest.question_hash
            == oracle_manifest.question_hash
        ),
        "answer_hash": (
            baseline.answer_hash
            == candidate_manifest.answer_hash
            == oracle_manifest.answer_hash
        ),
        "support_hash": (
            baseline.support_hash
            == candidate_manifest.support_hash
            == oracle_manifest.support_hash
        ),
        "graph_policy_hash": (
            baseline.graph_policy_hash
            == candidate_manifest.graph_policy_hash
            == oracle_manifest.graph_policy_hash
        ),
    }
    identity_mismatches.extend(
        name for name, matched in equality_checks.items() if not matched
    )

    runner_dir = destination / "candidate_run"
    runner_dir.mkdir(exist_ok=True)
    runner: RetrievalRunnerOutput | None = None
    process_status = RunStatus.FAILED
    failure_classification: str | None = None
    failure_stage: str | None = None
    failure_reason: str | None = None
    exit_status: int | None = None
    timed_out = False
    if identity_mismatches:
        failure_classification = "identity_mismatch"
        failure_stage = "identity_propagation"
        failure_reason = ", ".join(sorted(identity_mismatches))
    else:
        try:
            if adopt_raw:
                execution = SimpleNamespace(
                    manifest=read_json(
                        runner_dir / "immutable_evaluator_execution.json",
                        ImmutableEvaluatorExecutionManifest,
                    )
                )
                validate_manifest_hash(execution.manifest)
            else:
                journal = _write_transition(
                    destination,
                    journal,
                    EvaluationJournalState.PRE_DISPATCH,
                    observed_at=start,
                    detail="all evaluator inputs validated before dispatch",
                    failure_injector=failure_injector,
                )
                journal = _write_transition(
                    destination,
                    journal,
                    EvaluationJournalState.DISPATCHED,
                    observed_at=start,
                    detail="outer evaluator process dispatch committed",
                    failure_injector=failure_injector,
                )
                execution = execute_immutable_evaluator(
                    policy=immutable_policy,
                    evaluator_repository=request.evaluator_repository_path,
                    dataset_dir=candidate_dir,
                    config_path=request.retrieval_config_path,
                    output_dir=runner_dir,
                    invocation_id=request.evaluation_id,
                    process_runner=process_runner,
                    started_at=start,
                )
                journal = _write_transition(
                    destination,
                    journal,
                    EvaluationJournalState.RAW_RESULT_RECEIVED,
                    observed_at=start,
                    detail="durable raw evaluator result inventory received",
                    artifact_hash=execution.manifest.manifest_hash,
                    failure_injector=failure_injector,
                )
            exit_status = execution.manifest.process_exit_status
            timed_out = execution.manifest.timed_out
            if not adopt_raw:
                journal = _write_transition(
                    destination,
                    journal,
                    EvaluationJournalState.POST_OBSERVED,
                    observed_at=start,
                    detail="evaluator repository, image, and cleanup post-observed",
                    artifact_hash=execution.manifest.manifest_hash,
                    failure_injector=failure_injector,
                )
            if timed_out:
                failure_classification = "timeout"
                failure_stage = "evaluator_process"
                failure_reason = execution.manifest.failure_reason
            elif not execution.manifest.observations_match:
                failure_classification = "runtime_identity_mismatch"
                failure_stage = "runtime_identity"
                failure_reason = execution.manifest.failure_reason
            elif exit_status != 0:
                failure_classification = "evaluator_failure"
                failure_stage = "evaluator_process"
                failure_reason = execution.manifest.failure_reason
            elif execution.manifest.failure_reason:
                failure_classification = "cleanup_failure"
                failure_stage = "owned_container_cleanup"
                failure_reason = execution.manifest.failure_reason
            else:
                observed_artifacts = {
                    path.relative_to(runner_dir).as_posix()
                    for path in runner_dir.rglob("*")
                    if path.is_file()
                }
                expected_artifacts = (
                    set(evaluator_policy.required_runner_artifacts)
                    | RUNTIME_ARTIFACTS
                )
                missing = [
                    relative
                    for relative in evaluator_policy.required_runner_artifacts
                    if not (runner_dir / relative).is_file()
                ]
                extra = sorted(observed_artifacts - expected_artifacts)
                if missing or extra:
                    failure_classification = (
                        "missing_output" if missing else "extra_output"
                    )
                    failure_stage = "runner_artifact_validation"
                    failure_reason = ", ".join(
                        [
                            *(f"missing:{item}" for item in sorted(missing)),
                            *(f"extra:{item}" for item in extra),
                        ]
                    )
                else:
                    try:
                        _validate_cikm_runner_artifacts(
                            runner_dir,
                            [
                                {"question_id": item, "question": question}
                                for item, question in _question_rows(candidate_dir)
                            ],
                        )
                        runner = read_json(
                            runner_dir / "retrieval_runner_output.json",
                            RetrievalRunnerOutput,
                        )
                        if (
                            runner.metric_schema_version
                            != evaluator_policy.metric_schema_version
                        ):
                            raise RetrievalAdapterError(
                                "runner metric schema differs from policy"
                            )
                        if (
                            set(runner.metrics) | set(runner.unavailable_metrics)
                        ) != set(evaluator_policy.declared_metrics):
                            raise RetrievalAdapterError(
                                "runner metric inventory differs from policy"
                            )
                        if runner.status is RunStatus.COMPLETED:
                            process_status = RunStatus.COMPLETED
                        else:
                            failure_classification = "evaluator_incomplete"
                            failure_stage = "runner_normalization"
                            failure_reason = (
                                f"runner status was {runner.status.value}"
                            )
                    except (OSError, ValueError, RetrievalAdapterError) as error:
                        failure_classification = "malformed_output"
                        failure_stage = "runner_normalization"
                        failure_reason = str(error)
        except (ImmutableEvaluationError, OSError) as error:
            failure_classification = "evaluator_failure"
            failure_stage = "immutable_evaluator_preflight"
            failure_reason = str(error)
    completed_at = datetime.now(UTC)
    baseline_run = _baseline_run(baseline, baseline_path)
    candidate_run = _candidate_run(
        request=request,
        branch=branch,
        dataset=candidate_manifest,
        baseline=baseline,
        evaluator_policy=evaluator_policy,
        evaluator_policy_hash=request.evaluator_policy_hash,
        immutable_evaluator_policy_hash=immutable_policy.manifest_hash,
        output_dir=runner_dir,
        started_at=start,
        completed_at=completed_at,
        process_status=process_status,
        runner=runner if process_status is RunStatus.COMPLETED else None,
        unavailable_reason=failure_classification,
    )
    journal = _write_transition(
        destination,
        journal,
        EvaluationJournalState.NORMALIZED,
        observed_at=start,
        detail="production retrieval runner normalization completed",
        artifact_hash=sha256_json(candidate_run),
        failure_injector=failure_injector,
    )
    write_json(destination / "baseline_retrieval_arena_run.json", baseline_run)
    comparison = compare_retrieval_runs(
        baseline=baseline_run,
        candidate=candidate_run,
        output_dir=destination / "comparison",
        created_at=start,
    )
    journal = _write_transition(
        destination,
        journal,
        EvaluationJournalState.COMPARED,
        observed_at=start,
        detail="production baseline/candidate comparison completed",
        artifact_hash=comparison.manifest_hash,
        failure_injector=failure_injector,
    )
    if comparison.status is ReplayStatus.MISMATCHED:
        terminal = DevelopmentTerminalStatus.MISMATCHED
        failure_classification = failure_classification or "comparison_mismatch"
        failure_stage = failure_stage or "comparison"
        failure_reason = failure_reason or ", ".join(comparison.mismatch_reasons)
    elif comparison.status is ReplayStatus.INCOMPLETE:
        terminal = DevelopmentTerminalStatus.INCOMPLETE
        failure_classification = failure_classification or "incomplete_comparison"
        failure_stage = failure_stage or "comparison"
        failure_reason = failure_reason or "candidate comparison is incomplete"
    elif process_status is RunStatus.COMPLETED:
        terminal = DevelopmentTerminalStatus.COMPLETED
    else:
        terminal = DevelopmentTerminalStatus.FAILED
    status_payload = {
        "schema_version": "docspectra.development_evaluation_status.v1",
        "evaluation_id": request.evaluation_id,
        "candidate_evaluation_binding_hash": evaluation_binding.binding_hash,
        "terminal_status": terminal,
        "failure_classification": failure_classification,
        "failure_stage": failure_stage,
        "failure_reason": failure_reason,
        "process_exit_status": exit_status,
        "timed_out": timed_out,
        "comparison_status": comparison.status,
        "candidate_run_status": candidate_run.status,
        "started_at": start,
        "completed_at": completed_at,
        "metadata": {},
    }
    status = DevelopmentEvaluationStatus.model_validate(
        finalize_manifest(status_payload)
    )
    write_json(destination / "development_evaluation_status.json", status)
    summary = _build_summary(
        evaluation_id=request.evaluation_id,
        status=status,
        comparison=comparison,
        baseline_run=baseline_run,
        candidate_run=candidate_run,
        oracle_manifest=oracle_manifest,
        candidate_manifest=candidate_manifest,
        created_at=start,
    )
    write_json(destination / "development_evaluation_summary.json", summary)
    journal = _write_transition(
        destination,
        journal,
        EvaluationJournalState.SUMMARIZED,
        observed_at=start,
        detail="terminal status and deterministic condition summary completed",
        artifact_hash=summary.manifest_hash,
        failure_injector=failure_injector,
    )
    authoring_after = _authoring_hash(workflow_root)
    if authoring_after != authoring_before:
        raise DevelopmentEvaluationError(
            "evaluation mutated the authoring/workflow artifact root"
        )
    oracle_content_hash = _canonical_dataset_hash(
        oracle_manifest,
        candidate_binding_hash=None,
    )
    candidate_dataset_content_hash = _canonical_dataset_hash(
        candidate_manifest,
        candidate_binding_hash=evaluation_binding.binding_hash,
    )
    canonical_identity_hashes = {
        "authoring": authoring_before,
        "baseline_result": _canonical_retrieval_run_hash(
            baseline_run,
            dataset_content_hash=oracle_content_hash,
        ),
        "candidate_dataset": candidate_dataset_content_hash,
        "candidate": (
            evaluation_binding.candidate_content_hash
            or evaluation_binding.candidate_manifest_hash
        ),
        "candidate_result": _canonical_retrieval_run_hash(
            candidate_run,
            dataset_content_hash=candidate_dataset_content_hash,
        ),
        "comparison": _canonical_comparison_hash(comparison),
        "freeze_manifest": (
            evaluation_binding.freeze_manifest_content_hash
            or evaluation_binding.freeze_manifest_hash
        ),
        "frozen_branch": (
            evaluation_binding.frozen_branch_content_hash
            or evaluation_binding.frozen_branch_hash
        ),
        "oracle_dataset": oracle_content_hash,
        "request": request_identity.manifest_hash,
        "status": _canonical_status_hash(status),
        "summary": _canonical_summary_hash(summary),
        "workflow": (
            evaluation_binding.workflow_content_hash
            or evaluation_binding.artifact_hashes["workflow_manifest"]
        ),
    }
    canonical_replay_payload = {
        "schema_version": "docspectra.canonical_development_evaluation_replay.v1",
        "evaluation_id": request.evaluation_id,
        "candidate_evaluation_binding_hash": evaluation_binding.binding_hash,
        "experiment_id": request.experiment_id,
        "corpus_id": request.corpus_id,
        "condition": request.condition,
        "candidate_commit": branch.candidate_commit,
        "candidate_tree": branch.candidate_tree,
        "immutable_evaluator_policy_hash": immutable_policy.manifest_hash,
        "baseline_lock_hash": baseline_lock.manifest_hash,
        "canonical_identity_hashes": canonical_identity_hashes,
    }
    canonical_replay_hash = sha256_json(canonical_replay_payload)
    operational_replay_payload = {
        "schema_version": "docspectra.development_evaluation_replay_audit.v1",
        "request_operational_audit_hash": request_operational_audit.audit_hash,
        "workflow_manifest_hash": workflow.manifest_hash,
        "candidate_branch_manifest_hash": branch.manifest_hash,
        "branch_freeze_manifest_hash": (
            candidate_binding.branch_freeze_manifest_hash
        ),
        "frozen_corpus_binding_hash": candidate_binding.binding_hash,
        "oracle_manifest_hash": oracle_manifest.manifest_hash,
        "candidate_dataset_manifest_hash": candidate_manifest.manifest_hash,
        "baseline_run_hash": sha256_json(baseline_run),
        "candidate_run_hash": sha256_json(candidate_run),
        "comparison_hash": comparison.manifest_hash,
        "status_hash": status.manifest_hash,
        "summary_hash": summary.manifest_hash,
        "authoring_root_before_hash": authoring_before,
        "authoring_root_after_hash": authoring_after,
    }
    replay_payload = {
        "schema_version": "docspectra.development_evaluation_replay_manifest.v3",
        "evaluation_id": request.evaluation_id,
        "candidate_evaluation_binding_hash": evaluation_binding.binding_hash,
        "experiment_id": request.experiment_id,
        "corpus_id": request.corpus_id,
        "condition": request.condition,
        "workflow_manifest_hash": workflow.manifest_hash,
        "source_identity_hash": source.manifest_hash,
        "candidate_branch_manifest_hash": branch.manifest_hash,
        "candidate_commit": branch.candidate_commit,
        "candidate_tree": branch.candidate_tree,
        "branch_freeze_manifest_hash": (
            candidate_binding.branch_freeze_manifest_hash
        ),
        "frozen_corpus_binding_hash": candidate_binding.binding_hash,
        "oracle_manifest_hash": oracle_manifest.manifest_hash,
        "candidate_dataset_manifest_hash": candidate_manifest.manifest_hash,
        "immutable_evaluator_policy_hash": immutable_policy.manifest_hash,
        "baseline_lock_hash": baseline_lock.manifest_hash,
        "baseline_run_hash": sha256_json(baseline_run),
        "candidate_run_hash": sha256_json(candidate_run),
        "comparison_hash": comparison.manifest_hash,
        "status_hash": status.manifest_hash,
        "summary_hash": summary.manifest_hash,
        "authoring_root_before_hash": authoring_before,
        "authoring_root_after_hash": authoring_after,
        "request_operational_audit_hash": request_operational_audit.audit_hash,
        "canonical_identity_hashes": canonical_identity_hashes,
        "canonical_replay_hash": canonical_replay_hash,
        "operational_audit_hash": sha256_json(operational_replay_payload),
        "created_at": start,
        "metadata": {},
    }
    replay = DevelopmentEvaluationReplayManifest.model_validate(
        finalize_manifest(replay_payload)
    )
    write_json(destination / "development_evaluation_replay_manifest.json", replay)
    result = DevelopmentEvaluationResult(
        output_dir=destination,
        oracle_manifest=oracle_manifest,
        candidate_manifest=candidate_manifest,
        baseline_run=baseline_run,
        candidate_run=candidate_run,
        status=status,
        summary=summary,
        replay_manifest=replay,
    )
    journal = _write_transition(
        destination,
        journal,
        EvaluationJournalState.PUBLICATION_PREPARED,
        observed_at=start,
        detail="complete publication inventory ready",
        artifact_hash=replay.manifest_hash,
        failure_injector=failure_injector,
    )
    journal = _write_transition(
        destination,
        journal,
        EvaluationJournalState.COMPLETED,
        observed_at=start,
        detail="evaluation transaction terminally completed",
        artifact_hash=summary.manifest_hash,
        failure_injector=failure_injector,
    )
    _write_canonical_publication_identity(
        destination,
        request_identity,
        replay,
    )
    _publish_transaction(destination, request_identity, result)
    _inject(failure_injector, "terminal_publication")
    verify_development_evaluation_publication(
        destination,
        expected_request=request_identity,
    )
    return result


def _question_rows(dataset_dir: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with (dataset_dir / "questions.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                rows.append((str(value["question_id"]), str(value["question"])))
    return rows
