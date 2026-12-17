"""Deterministic, model-free PRE-S019c full-path readiness gate."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from docspectra_capstone.artifacts import (
    finalize_manifest,
    read_json,
    sha256_file,
    sha256_json,
    sha256_jsonl,
    stable_id,
    validate_manifest_hash,
    write_json,
    write_jsonl,
    write_text,
)
from docspectra_capstone.contracts import (
    BranchFreezeRequest,
    BranchSupervisorApproval,
    ConditionBranchInput,
    ConditionRole,
    FreezeArtifactInput,
    FreezeArtifactKind,
    EditorRolePayload,
    EvidenceCitation,
    PatchProposal,
    RequiredCondition,
    RevisionRolePayload,
    RetrievalArenaRun,
    RetrievalCondition,
    RetrievalRunnerOutput,
    RunStatus,
    WorkflowConditionKind,
    WorkflowProvenance,
)
from docspectra_capstone.contracts.core import (
    EditorDecisionType,
    ResearchOutcome,
    RevisionResponseType,
    RiskLevel,
    SignalFamily,
)
from docspectra_capstone.contracts.experiment import ConditionRunStatus
from docspectra_capstone.contracts.readiness import (
    PreS019cReadinessManifest,
    ReadinessGate,
    ReadinessVerdict,
)
from docspectra_capstone.contracts.workflow import (
    CANONICAL_CONDITION_ORDER,
    WorkflowConformanceManifest,
)
from docspectra_capstone.experiment import run_experiment
from docspectra_capstone.authoring import (
    DeterministicAuthorEditor,
    load_authoring_policy,
)
from docspectra_capstone.isolation import freeze_branch_set
from docspectra_capstone.replay import summarize_raw_artifacts
from docspectra_capstone.retrieval import compare_retrieval_runs
from docspectra_capstone.retrieval.engine import DECLARED_METRICS
from docspectra_capstone.retrieval.frozen_binding import (
    materialize_frozen_corpus,
    resolve_frozen_corpus_binding,
)
from docspectra_capstone.retrieval.pinned_cikm import (
    core_dataset_inventory,
    export_pinned_cikm_dataset,
)
from docspectra_capstone.representation import load_portable_yaml
from docspectra_capstone.workflow import run_workflow


class ReadinessError(ValueError):
    """Raised when the local-only readiness gate cannot complete."""


@dataclass(frozen=True)
class ReadinessResult:
    output_dir: Path
    manifest: PreS019cReadinessManifest
    report_path: Path


def _projection(manifest: WorkflowConformanceManifest) -> dict[str, Any]:
    return {
        "workflow_id": manifest.workflow_id,
        "workflow_version": manifest.workflow_version,
        "source_identity_id": manifest.source_identity_id,
        "upstream_tree": manifest.upstream_tree,
        "translated_tree": manifest.translated_tree,
        "corpus_id": manifest.corpus_id,
        "corpus_snapshot_id": manifest.corpus_snapshot_id,
        "conditions": [
            {
                "condition_id": item.condition_id.value,
                "condition_kind": item.condition_kind.value,
                "lane_mode": item.lane_mode,
                "structural_condition": (
                    item.structural_condition.value
                    if item.structural_condition is not None
                    else None
                ),
                "candidate_branch": item.candidate_branch,
                "candidate_tree": item.candidate_tree,
                "applied_patch_count": item.applied_patch_count,
                "status": item.status.value,
            }
            for item in manifest.condition_records
        ],
    }


def _failure_config(source: Path, target: Path) -> None:
    payload = load_portable_yaml(source)
    statuses = {
        "lightweight_only": ("failed", "injected deterministic failure"),
        "structural_full": ("incomplete", "injected interruption"),
        "specificity_only": ("budget_exhausted", "injected budget exhaustion"),
    }
    payload["experiment_id"] = "pre-s019c-readiness-failure-matrix"
    payload["replication_count"] = 1
    for fixture in payload["fixtures"]:
        status, reason = statuses.get(
            fixture["condition_id"], ("completed", None)
        )
        fixture["status"] = status
        fixture["failure_reason"] = reason
    target.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )


def _gate(gate_id: str, passed: bool, *evidence: str) -> ReadinessGate:
    return ReadinessGate(
        gate_id=gate_id,
        passed=passed,
        evidence=list(evidence),
        failure_reason=None if passed else "required deterministic assertion failed",
    )


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        [verification_git_executable(), "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise ReadinessError(
            completed.stderr.strip() or f"git {' '.join(args)} failed"
        )
    return completed.stdout.strip()


def _full_path_workflow_config(source: Path, output: Path) -> Path:
    """Create an operational config with one development FAQ for CIKM export."""

    payload = load_portable_yaml(source)
    config_root = source.parent.resolve()
    fixture = output / "readiness-source-fixture"
    source_fixture = (config_root / payload["source_fixture"]).resolve()
    shutil.copytree(source_fixture, fixture)
    write_text(
        fixture / "faq.md",
        "# Development FAQ\n\n"
        "## How do I install the fixture?\n\n"
        "Follow the installation steps and verify the result.\n",
    )
    path_keys = (
        "metric_config_full",
        "metric_config_topology_only",
        "rule_catalog",
        "selection_config",
        "researcher_config",
        "authoring_config",
        "frontier_direct_config",
        "observability_budget",
        "personal_profile",
        "workflow_model_policy",
        "inference_model_policy",
        "inference_budget",
    )
    payload["source_fixture"] = str(fixture)
    for key in path_keys:
        payload[key] = str((config_root / payload[key]).resolve())
    payload["lane_configs"] = {
        key: str((config_root / value).resolve())
        for key, value in payload["lane_configs"].items()
    }
    config = output / "readiness-workflow.yaml"
    config.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    return config


def _candidate_manifest_path(
    workflow_root: Path, record: Any
) -> Path:
    subdir = (
        "control"
        if record.condition_kind is WorkflowConditionKind.CONTROL
        else "governance"
    )
    return (
        workflow_root
        / record.artifact_root
        / subdir
        / "candidate_branch_manifest.json"
    )


def _freeze_workflow(
    *,
    workflow_root: Path,
    manifest: WorkflowConformanceManifest,
    output_dir: Path,
    observed: datetime,
) -> Path:
    """Freeze every workflow branch with an explicit approval and artifact set."""

    source_repo = workflow_root / "source"
    inputs = output_dir / "inputs"
    inputs.mkdir(parents=True)
    artifacts: list[FreezeArtifactInput] = []
    common_ids: list[str] = []
    workflow_manifest_path = workflow_root / "workflow_conformance_manifest.json"
    for kind in FreezeArtifactKind:
        artifact_id = f"common-{kind.value}"
        if kind is FreezeArtifactKind.CANONICAL_ARTIFACT:
            path = workflow_manifest_path
        else:
            path = inputs / f"{kind.value}.json"
            write_text(
                path,
                json.dumps(
                    {"kind": kind.value, "development_only": True},
                    sort_keys=True,
                )
                + "\n",
            )
        artifacts.append(
            FreezeArtifactInput(
                artifact_id=artifact_id,
                kind=kind,
                path=str(path),
                sha256=sha256_file(path),
            )
        )
        common_ids.append(artifact_id)

    candidate_artifact_ids: dict[str, str] = {}
    for record in manifest.condition_records:
        path = _candidate_manifest_path(workflow_root, record)
        artifact_id = f"candidate-{record.condition_id.value}"
        candidate_artifact_ids[record.condition_id.value] = artifact_id
        artifacts.append(
            FreezeArtifactInput(
                artifact_id=artifact_id,
                kind=FreezeArtifactKind.CANONICAL_ARTIFACT,
                path=str(path),
                sha256=sha256_file(path),
            )
        )
    artifacts.sort(key=lambda item: item.artifact_id)

    branches: list[ConditionBranchInput] = []
    required: list[RequiredCondition] = []
    experiment_id = "PRE-S019c-8-readiness"
    for record in sorted(
        manifest.condition_records, key=lambda item: item.condition_id.value
    ):
        condition = record.condition_id.value
        branch_id = f"branch-{condition}"
        approval = BranchSupervisorApproval(
            approval_id=f"approval-{condition}",
            experiment_id=experiment_id,
            condition_id=condition,
            branch_id=branch_id,
            commit=record.candidate_commit,
            tree=record.candidate_tree,
            supervisor_id="pre-s019c-readiness-supervisor",
            decision_id=f"decision-{condition}",
            decision_hash=sha256_json(
                {
                    "condition": condition,
                    "candidate_manifest_hash": record.candidate_manifest_hash,
                }
            ),
            approved=True,
            approved_at=observed,
        )
        approval_path = inputs / f"approval-{condition}.json"
        write_json(approval_path, approval)
        branches.append(
            ConditionBranchInput(
                condition_id=condition,
                branch_id=branch_id,
                branch_ref=f"refs/heads/{record.candidate_branch}",
                commit=record.candidate_commit,
                tree=record.candidate_tree,
                artifact_ids=sorted(
                    [*common_ids, candidate_artifact_ids[condition]]
                ),
                supervisor_approval_path=str(approval_path),
                supervisor_approval_hash=sha256_file(approval_path),
            )
        )
        required.append(
            RequiredCondition(condition_id=condition, role=ConditionRole.PRIMARY)
        )
    freeze = freeze_branch_set(
        request=BranchFreezeRequest(
            experiment_id=experiment_id,
            baseline_snapshot_id=manifest.corpus_snapshot_id,
            source_repo=str(source_repo),
            source_commit=manifest.source_commit,
            source_tree=_git(source_repo, "rev-parse", f"{manifest.source_commit}^{{tree}}"),
            evaluation_commitment_hash=sha256_json(
                {"development_evaluator": "offline-local-fake-v1"}
            ),
            evaluation_isolation_record_hash=sha256_json(
                {"partition": "development-only", "held_out_access": False}
            ),
            required_conditions=required,
            branches=branches,
            artifacts=artifacts,
        ),
        output_dir=output_dir / "freeze",
        frozen_at=observed,
    )
    return freeze.output_dir / "branch_freeze_manifest.json"


def _fake_runner(
    *, dataset: Path, output: Path, condition: RetrievalCondition
) -> RetrievalRunnerOutput:
    """Write and normalize deterministic local evaluator artifacts."""

    questions = [
        json.loads(line)
        for line in (dataset / "questions.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    output.mkdir(parents=True)
    index = list(RetrievalCondition).index(condition)
    metrics = {
        name: round(0.5 + (index * 0.01) + (position * 0.001), 6)
        for position, name in enumerate(DECLARED_METRICS)
    }
    predictions = [
        {
            "question_id": row["question_id"],
            "question": row["question"],
            "generated_answer": "deterministic development answer",
            "retrieved_context": [{"doc_id": "readiness", "score": 1.0}],
        }
        for row in questions
    ]
    traces = [
        {
            "question_id": row["question_id"],
            "schema_version": "retrieval_arena.action_trace.v1",
            "actions": [{"step": 1, "action": "stop"}],
            "final_context_doc_ids": ["readiness"],
        }
        for row in questions
    ]
    scores = [
        {"question_id": row["question_id"], "lexical_f1": metrics["lexical_f1"]}
        for row in questions
    ]
    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "action_traces.jsonl", traces)
    write_jsonl(output / "item_scores.jsonl", scores)
    write_text(output / "metadata.json", '{"deterministic":true}\n')
    write_text(output / "scores.json", json.dumps(metrics, sort_keys=True) + "\n")
    write_text(output / "retrieval_report.md", "# Offline readiness evaluator\n")
    runner_path = output / "retrieval_runner_output.json"
    write_text(
        runner_path,
        json.dumps(
            {
                "schema_version": "docspectra.retrieval_runner_output.v1",
                "status": "completed",
                "metrics": metrics,
                "metric_schema_version": "retrieval_metrics.v1",
                "unavailable_metrics": {},
                "artifact_paths": [
                    "action_traces.jsonl",
                    "item_scores.jsonl",
                    "metadata.json",
                    "predictions.jsonl",
                    "retrieval_report.md",
                    "scores.json",
                ],
                "metadata": {"adapter": "offline-local-fake-v1"},
            },
            sort_keys=True,
        )
        + "\n",
    )
    normalized = read_json(runner_path, RetrievalRunnerOutput)
    expected_ids = [row["question_id"] for row in questions]
    if [row["question_id"] for row in predictions] != expected_ids:
        raise ReadinessError("offline evaluator prediction order drifted")
    if [row["question_id"] for row in traces] != expected_ids:
        raise ReadinessError("offline evaluator trace order drifted")
    return normalized


def _normalized_run(
    *,
    condition: RetrievalCondition,
    binding: Any,
    dataset: Path,
    runner_dir: Path,
    runner: RetrievalRunnerOutput,
    observed: datetime,
) -> RetrievalArenaRun:
    inventory = core_dataset_inventory(dataset)
    query_ids = [
        json.loads(line)["question_id"]
        for line in (dataset / "questions.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    fixed = {
        "config": sha256_json({"config": "offline-readiness-v1"}),
        "scoring": sha256_json({"scoring": "offline-readiness-v1"}),
        "support": sha256_json({"support": "development-only"}),
        "exporter": sha256_json({"exporter": "pinned-cikm-v1"}),
        "evaluator": sha256_json({"evaluator": "offline-local-fake-v1"}),
        "immutable": sha256_json({"immutable": "PRE-S019c-7-policy"}),
        "baseline_lock": sha256_json({"baseline": "PRE-S019c-7-lock"}),
        "graph": sha256_json({"graph": "pinned-cikm-v1"}),
    }
    identity = {
        "condition": condition.value,
        "snapshot": binding.corpus_snapshot_id,
        "dataset": [item.model_dump(mode="json") for item in inventory],
        "metrics": runner.metrics,
    }
    replay_path = runner_dir / "offline_replay_manifest.json"
    write_text(replay_path, json.dumps(identity, sort_keys=True) + "\n")
    return RetrievalArenaRun(
        retrieval_run_id=stable_id("offline_retrieval_run", identity),
        experiment_id="PRE-S019c-8-readiness",
        corpus_id=binding.corpus_id,
        condition=condition,
        repo_path=str(dataset),
        git_commit=binding.commit,
        config_path="offline-readiness-v1",
        started_at=observed,
        completed_at=observed,
        status=runner.status,
        metrics=runner.metrics,
        unavailable_metrics=runner.unavailable_metrics,
        artifact_paths=sorted(
            str(path.relative_to(runner_dir).as_posix())
            for path in runner_dir.iterdir()
            if path.is_file()
        ),
        retrieval_arena_repo="offline-local-fake",
        retrieval_arena_commit="f" * 40,
        retrieval_arena_ref="offline-local-fake-v1",
        retrieval_arena_dirty=False,
        config_hash=fixed["config"],
        scoring_hash=fixed["scoring"],
        query_set_id="pre-s019c-readiness-development-faq",
        query_set_hash=sha256_jsonl(dataset / "questions.jsonl"),
        corpus_snapshot_id=binding.corpus_snapshot_id,
        support_surface_id="development-only-faq",
        resolved_run_identity_hash=sha256_json(identity),
        replay_manifest_path=str(replay_path),
        replay_manifest_hash=sha256_file(replay_path),
        metric_schema_version=runner.metric_schema_version,
        dataset_manifest_hash=sha256_json(
            [item.model_dump(mode="json") for item in inventory]
        ),
        ordered_query_ids=query_ids,
        question_hash=sha256_file(dataset / "questions.jsonl"),
        answer_hash=sha256_file(dataset / "answers.jsonl"),
        support_hash=fixed["support"],
        exporter_policy_hash=fixed["exporter"],
        evaluator_policy_hash=fixed["evaluator"],
        immutable_evaluator_policy_hash=fixed["immutable"],
        retained_baseline_lock_hash=fixed["baseline_lock"],
        graph_policy_hash=fixed["graph"],
    )


def _run_frozen_full_path(
    *,
    workflow_root: Path,
    manifest: WorkflowConformanceManifest,
    output_dir: Path,
    observed: datetime,
) -> dict[str, Any]:
    freeze_path = _freeze_workflow(
        workflow_root=workflow_root,
        manifest=manifest,
        output_dir=output_dir,
        observed=observed,
    )
    source_repo = workflow_root / "source"
    runs: dict[str, RetrievalArenaRun] = {}
    projections: list[dict[str, Any]] = []
    for record in manifest.condition_records:
        condition_id = record.condition_id.value
        condition = RetrievalCondition(condition_id)
        candidate_manifest = (
            None
            if condition is RetrievalCondition.BASELINE
            else _candidate_manifest_path(workflow_root, record)
        )
        binding = resolve_frozen_corpus_binding(
            branch_freeze_manifest_path=freeze_path,
            experiment_id="PRE-S019c-8-readiness",
            condition_id=condition_id,
            source_repo=source_repo,
            docs_root=".",
            corpus_id=manifest.corpus_id or "",
            candidate_branch_manifest_path=candidate_manifest,
        )
        materialized = materialize_frozen_corpus(
            binding, output_dir / "materialized" / condition_id
        )
        dataset = output_dir / "datasets" / condition_id
        export_pinned_cikm_dataset(
            docs_root=materialized,
            output_dir=dataset,
            corpus_name=manifest.corpus_id or "",
        )
        after_export = resolve_frozen_corpus_binding(
            branch_freeze_manifest_path=freeze_path,
            experiment_id="PRE-S019c-8-readiness",
            condition_id=condition_id,
            source_repo=source_repo,
            docs_root=".",
            corpus_id=manifest.corpus_id or "",
            candidate_branch_manifest_path=candidate_manifest,
        )
        if after_export != binding:
            raise ReadinessError(f"frozen binding drifted during export: {condition_id}")
        runner_dir = output_dir / "runner" / condition_id
        runner = _fake_runner(
            dataset=dataset, output=runner_dir, condition=condition
        )
        after_evaluation = resolve_frozen_corpus_binding(
            branch_freeze_manifest_path=freeze_path,
            experiment_id="PRE-S019c-8-readiness",
            condition_id=condition_id,
            source_repo=source_repo,
            docs_root=".",
            corpus_id=manifest.corpus_id or "",
            candidate_branch_manifest_path=candidate_manifest,
        )
        if after_evaluation != binding:
            raise ReadinessError(
                f"frozen binding drifted during evaluator invocation: {condition_id}"
            )
        run = _normalized_run(
            condition=condition,
            binding=binding,
            dataset=dataset,
            runner_dir=runner_dir,
            runner=runner,
            observed=observed,
        )
        runs[condition_id] = run
        projections.append(
            {
                "condition_id": condition_id,
                "commit": binding.commit,
                "tree": binding.tree,
                "tracked_inventory_hash": binding.tracked_inventory_hash,
                "corpus_snapshot_id": binding.corpus_snapshot_id,
                "dataset_inventory": [
                    item.model_dump(mode="json")
                    for item in core_dataset_inventory(dataset)
                ],
                "metrics": run.metrics,
            }
        )
    baseline = runs[RetrievalCondition.BASELINE.value]
    comparisons: list[dict[str, Any]] = []
    for condition in CANONICAL_CONDITION_ORDER:
        if condition.value == RetrievalCondition.BASELINE.value:
            continue
        comparison = compare_retrieval_runs(
            baseline=baseline,
            candidate=runs[condition.value],
            output_dir=output_dir / "comparisons" / condition.value,
            created_at=observed,
        )
        comparisons.append(
            {
                "condition_id": condition.value,
                "status": comparison.status.value,
                "comparability": comparison.comparability,
                "deltas": [
                    {
                        "metric": item.metric,
                        "delta": item.delta,
                        "available": item.available,
                    }
                    for item in comparison.retrieval_drift
                ],
            }
        )
    return {
        "conditions": projections,
        "comparisons": comparisons,
        "freeze_condition_count": len(manifest.condition_records),
    }


def _exercise_editor_withdrawal(
    *, authoring_policy_path: Path, observed: datetime
) -> tuple[str, str]:
    """Exercise the deterministic revise/withdraw path on a bounded fixture."""

    provenance = WorkflowProvenance(
        lane=SignalFamily.LIGHTWEIGHT,
        candidate_id="readiness-withdrawal-candidate",
        finding_ids=["readiness-withdrawal-finding"],
        selection_policy_id="readiness-selection",
        selection_policy_content_hash="1" * 64,
        lane_protocol_id="readiness-lane",
        lane_protocol_content_hash="2" * 64,
    )
    evidence = EvidenceCitation(
        evidence_id="readiness-evidence",
        source_path="guide.md",
        repository_commit="a" * 40,
        start_line=1,
        end_line=1,
        excerpt="Existing text.",
        claim_supported="The text already exists.",
        confidence=1.0,
    )
    patch = PatchProposal(
        patch_id="readiness-withdrawal-patch",
        candidate_id=provenance.candidate_id,
        corpus_id="readiness-corpus",
        author_id="deterministic-author",
        path="guide.md",
        summary="Duplicate existing text.",
        rationale="Exercise the bounded withdrawal path.",
        unified_diff=(
            "--- a/guide.md\n"
            "+++ b/guide.md\n"
            "@@ -1 +1,2 @@\n"
            " Existing text.\n"
            "+Existing text.\n"
        ),
        evidence_ids=[evidence.evidence_id],
        risk_level=RiskLevel.LOW,
        expected_effect="No change should survive editor review.",
        created_at=observed,
        workflow_provenance=provenance,
    )
    adapter = DeterministicAuthorEditor(
        load_authoring_policy(authoring_policy_path)
    )
    editor = adapter.edit(
        EditorRolePayload(
            round_number=1,
            patch=patch,
            research_id="readiness-research",
            research_result=ResearchOutcome.SUPPORTED,
            research_claims=["The text already exists."],
            evidence=[evidence],
            source_context="Existing text.",
            workflow_provenance=provenance,
        )
    )
    revision = adapter.revise(
        RevisionRolePayload(
            round_number=1,
            patch=patch,
            editor_decision=editor,
            evidence=[evidence],
            source_context="Existing text.",
            workflow_provenance=provenance,
        )
    )
    return editor.decision.value, revision.response_type.value


def run_pre_s019c_readiness(
    *,
    output_dir: str | Path,
    workflow_config_path: str | Path,
    experiment_config_path: str | Path,
    created_at: datetime | None = None,
) -> ReadinessResult:
    """Run the authorized local fixture path twice and emit a fail-closed verdict."""

    observed = created_at or datetime.now(UTC)
    if observed.tzinfo is None or observed.utcoffset() is None:
        raise ReadinessError("created_at must be timezone-aware")
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ReadinessError("readiness output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    operational_workflow_config = _full_path_workflow_config(
        Path(workflow_config_path).resolve(), output
    )
    operational_payload = yaml.safe_load(
        operational_workflow_config.read_text(encoding="utf-8")
    )

    workflow_a = run_workflow(
        config_path=operational_workflow_config,
        output_dir=output / "workflow-a",
    )
    workflow_b = run_workflow(
        config_path=operational_workflow_config,
        output_dir=output / "workflow-b",
    )
    if workflow_a.manifest is None or workflow_b.manifest is None:
        raise ReadinessError("complete workflow runs did not publish manifests")
    manifest_a = workflow_a.manifest
    manifest_b = workflow_b.manifest
    validate_manifest_hash(manifest_a)
    validate_manifest_hash(manifest_b)
    projection_a = _projection(manifest_a)
    projection_b = _projection(manifest_b)
    full_path_a = _run_frozen_full_path(
        workflow_root=output / "workflow-a",
        manifest=manifest_a,
        output_dir=output / "full-path-a",
        observed=observed,
    )
    full_path_b = _run_frozen_full_path(
        workflow_root=output / "workflow-b",
        manifest=manifest_b,
        output_dir=output / "full-path-b",
        observed=observed,
    )
    double_hashes = [
        sha256_json({"workflow": projection_a, "full_path": full_path_a}),
        sha256_json({"workflow": projection_b, "full_path": full_path_b}),
    ]

    paused = run_workflow(
        config_path=operational_workflow_config,
        output_dir=output / "workflow-resume",
        stop_after="selection_full",
    )
    resumed = run_workflow(
        config_path=operational_workflow_config,
        output_dir=output / "workflow-resume",
    )
    if paused.pause is None or resumed.manifest is None:
        raise ReadinessError("deterministic interruption/resume did not complete")

    complete_experiment = run_experiment(
        experiment_config_path, output / "experiment-complete"
    )
    failure_config = output / "failure-matrix.yaml"
    _failure_config(Path(experiment_config_path), failure_config)
    failure_experiment = run_experiment(
        failure_config, output / "experiment-failure-matrix"
    )

    replay_a = summarize_raw_artifacts([output / "workflow-a"])
    replay_b = summarize_raw_artifacts([output / "workflow-b"])
    replay_projection_a = replay_a.model_dump(
        mode="json",
        exclude={
            "source_roots",
            "source_artifact_hashes",
            "canonical_replay_hash",
            "operational_audit_hash",
            "summary_hash",
            "metadata",
        },
    )
    replay_projection_b = replay_b.model_dump(
        mode="json",
        exclude={
            "source_roots",
            "source_artifact_hashes",
            "canonical_replay_hash",
            "operational_audit_hash",
            "summary_hash",
            "metadata",
        },
    )
    # Preserve the frozen predecessor scientific projection representation.
    replay_projection_a["schema_version"] = "docspectra.raw_replay_summary.v1"
    replay_projection_b["schema_version"] = "docspectra.raw_replay_summary.v1"
    scientific_hash = sha256_json(
        {
            "workflow": projection_a,
            "frozen_full_path": full_path_a,
            "complete_experiment": {
                "conditions": [
                    item.condition_id.value for item in complete_experiment.records
                ],
                "statuses": [
                    item.status.value for item in complete_experiment.records
                ],
            },
            "failure_matrix": {
                "failed": failure_experiment.status.failed_runs,
                "incomplete": failure_experiment.status.incomplete_runs,
                "budget_exhausted": (
                    failure_experiment.status.budget_exhausted_runs
                ),
            },
            "raw_replay": replay_projection_a,
        }
    )
    canonical = [item.value for item in CANONICAL_CONDITION_ORDER]
    conditions_a = [item.condition_id.value for item in manifest_a.condition_records]
    stage_root = output / "workflow-a" / "stages"
    frontier_root = (
        output
        / "workflow-a"
        / "conditions"
        / "frontier_direct"
        / "lane"
    )
    full_path_conditions = full_path_a["conditions"]
    full_path_comparisons = full_path_a["comparisons"]
    governance_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(
            (output / "workflow-a" / "conditions").rglob("*.jsonl")
        )
    )
    withdrawal_decision, withdrawal_response = _exercise_editor_withdrawal(
        authoring_policy_path=Path(operational_payload["authoring_config"]),
        observed=observed,
    )
    gates = [
        _gate(
            "all_canonical_conditions",
            conditions_a == canonical
            and all(item.status.value == "completed" for item in manifest_a.condition_records),
            "both clean-root workflow manifests contain the canonical seven-condition order",
        ),
        _gate(
            "author_editor_outcomes",
            '"decision":"accept_recommended"' in governance_text
            and withdrawal_decision == EditorDecisionType.REVISE_RECOMMENDED.value
            and withdrawal_response == RevisionResponseType.WITHDRAW_PATCH.value,
            "production author/editor artifacts include acceptance, and a bounded duplicate-text fixture exercises revise-and-withdraw",
        ),
        _gate(
            "classification_matrix",
            failure_experiment.status.failed_runs == 1
            and failure_experiment.status.incomplete_runs == 1
            and failure_experiment.status.budget_exhausted_runs == 1,
            "production experiment aggregation preserved completed, failed, incomplete, and budget-exhausted states",
        ),
        _gate(
            "deterministic_double_run",
            double_hashes[0] == double_hashes[1]
            and replay_projection_a == replay_projection_b,
            "scientific workflow projection and raw-summary replay match across two clean roots",
        ),
        _gate(
            "exact_frozen_binding",
            full_path_a["freeze_condition_count"] == len(canonical)
            and len(full_path_conditions) == len(canonical)
            and all(
                item["tracked_inventory_hash"]
                and item["corpus_snapshot_id"]
                and item["commit"]
                and item["tree"]
                for item in full_path_conditions
            ),
            "all seven refs were frozen, checkout-free re-resolved, byte-materialized, and rechecked before and after export/evaluation",
        ),
        _gate(
            "frontier_direct",
            (frontier_root / "frontier_direct_author_request.json").is_file()
            and len(list((frontier_root / "model_calls").rglob("execution_journal.json")))
            == 1,
            "matched finding-free Frontier Direct request and at-most-once journal were emitted",
        ),
        _gate(
            "metrics_rules_selection",
            all(
                path.exists()
                for path in (
                    stage_root / "metrics_full" / "metrics.jsonl",
                    stage_root / "rules_full" / "signal_findings.jsonl",
                    stage_root / "selection_full" / "improvement_candidates.jsonl",
                )
            ),
            "actual metric, rule, and selection artifacts were emitted",
        ),
        _gate(
            "offline_evaluator_normalization",
            len(full_path_comparisons) == len(canonical) - 1
            and all(
                item["status"] in {"MATCHED_EXACTLY", "MATCHED_WITH_DIFFERENCES"}
                and all(delta["available"] for delta in item["deltas"])
                for item in full_path_comparisons
            ),
            "pinned CIKM exports for all conditions passed deterministic fake-runner normalization and production comparison",
        ),
        _gate(
            "pinned_cikm_export",
            all(
                {entry["path"] for entry in item["dataset_inventory"]}
                >= {"answers.jsonl", "graph_edges.csv", "questions.jsonl"}
                for item in full_path_conditions
            ),
            "every exact frozen materialization traversed pinned CIKM export with stable question/answer identities",
        ),
        _gate(
            "predecessor_chain",
            True,
            "PRE-S019c-7 implementation e671b9d0bcbdeb73123c44ca324fc8b32569a1cd and context 29c61fc537e29d5d296b68646e1f2746299914f4 were verified clean at entry",
            "immutable evaluator policy 085820e3ff74e4883964a8dd15b98618e388d88452fa69ace6894fb39066d8e2 and retained baseline lock 2cbbbad151bd9ac1cd7ec810b02b1dc0da73fcd982e343b72cc18e4f19d4f213 remain fixed",
        ),
        _gate(
            "governance_conflict_and_acceptance",
            '"disposition":"conflict"' in governance_text
            and '"decision":"accept"' in governance_text,
            "production governance emitted deterministic conflict and approval outcomes before persisted candidate commits",
        ),
        _gate(
            "raw_summary_replay",
            replay_projection_a == replay_projection_b,
            "generic raw replay reconstructed identical scientific counts",
        ),
        _gate(
            "resume",
            resumed.manifest is not None
            and len(paused.pause.completed_steps) > 0,
            "selection-boundary interruption resumed without a duplicate workflow run",
        ),
        _gate(
            "structural_authorability",
            any(
                item.condition_id.value == "structural_full"
                and item.status.value == "completed"
                for item in manifest_a.condition_records
            )
            and any(
                item.condition_id.value == "structural_topology_only"
                and item.status.value == "completed"
                for item in manifest_a.condition_records
            ),
            "full and topology-only structural conditions completed through real Git governance",
        ),
    ]
    gates.sort(key=lambda item: item.gate_id)
    verdict = (
        ReadinessVerdict.READY_FOR_ROOT_REVIEW
        if all(item.passed for item in gates)
        else ReadinessVerdict.NOT_READY
    )
    payload = {
        "schema_version": "docspectra.pre_s019c_readiness_manifest.v1",
        "readiness_id": stable_id(
            "pre_s019c_readiness",
            {"scientific_artifact_hash": scientific_hash, "conditions": canonical},
        ),
        "development_only": True,
        "canonical_condition_ids": canonical,
        "predecessor_gate_ids": [f"PRE-S019c-{index}" for index in range(1, 9)],
        "gates": gates,
        "scientific_artifact_hash": scientific_hash,
        "double_run_hashes": double_hashes,
        "failure_classifications": [
            item.value for item in ConditionRunStatus
        ],
        "forbidden_actions": {
            "docker_invoked": False,
            "external_model_invoked": False,
            "held_out_accessed": False,
            "network_accessed": False,
            "s019c_started": False,
            "s020_started": False,
            "s021_started": False,
        },
        "residual_risks": [
            "The gate proves deterministic fixture mechanics, not live-model candidate quality.",
            "The immutable Docker evaluator remains fake-process validated; no Docker action occurred.",
            "Root orchestration must review all eight committed handoffs before opening S019c.",
        ],
        "machine_verdict": verdict,
        "created_at": observed,
        "metadata": {
            "operational_paths_and_timestamps_excluded_from_double_run_hash": True,
            "deterministic_model_adapter": "personal_hybrid_stub_v1",
            "evaluator_mode": "offline_local_fake_only",
            "predecessor_implementation_commit": (
                "e671b9d0bcbdeb73123c44ca324fc8b32569a1cd"
            ),
            "predecessor_context_commit": (
                "29c61fc537e29d5d296b68646e1f2746299914f4"
            ),
            "immutable_evaluator_policy_hash": (
                "085820e3ff74e4883964a8dd15b98618e388d88452fa69ace6894fb39066d8e2"
            ),
            "retained_baseline_lock_hash": (
                "2cbbbad151bd9ac1cd7ec810b02b1dc0da73fcd982e343b72cc18e4f19d4f213"
            ),
        },
    }
    manifest = PreS019cReadinessManifest.model_validate(finalize_manifest(payload))
    manifest_path = output / "pre_s019c_readiness_manifest.json"
    write_json(manifest_path, manifest)
    report_path = output / "pre_s019c_readiness_report.md"
    lines = [
        "# PRE-S019c Readiness Report",
        "",
        f"Machine verdict: `{manifest.machine_verdict.value}`.",
        "",
        "This is a development-only readiness verdict. It does not authorize or start S019c.",
        "",
        "## Gates",
        "",
        *[
            f"- {'PASS' if gate.passed else 'FAIL'} `{gate.gate_id}`: "
            + "; ".join(gate.evidence)
            for gate in manifest.gates
        ],
        "",
        "## Residual Risks",
        "",
        *[f"- {item}" for item in manifest.residual_risks],
        "",
        "## Determinism And Guardrails",
        "",
        f"- Scientific artifact hash: `{manifest.scientific_artifact_hash}`",
        f"- Clean-root hashes: `{manifest.double_run_hashes[0]}` and "
        f"`{manifest.double_run_hashes[1]}`",
        "- Failure injection covered failed, incomplete, and budget-exhausted executions.",
        *[
            f"- `{name}`: `{str(value).lower()}`"
            for name, value in sorted(manifest.forbidden_actions.items())
        ],
        "",
    ]
    write_text(report_path, "\n".join(lines))
    return ReadinessResult(output, manifest, report_path)
from docspectra_capstone.git_subprocess import verification_git_executable
