"""Command-line entry point for the DocSpectra Capstone harness."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from docspectra_capstone import __version__
from docspectra_capstone.ingestion import IngestionError, ingest_markdown
from docspectra_capstone.artifacts import read_json, read_jsonl, write_json
from docspectra_capstone.contracts.freeze import (
    BranchFreezeRequest,
    RevealAuthorization,
)
from docspectra_capstone.contracts.isolation import SupportRecord
from docspectra_capstone.contracts.core import RetrievalArenaRun
from docspectra_capstone.contracts.leakage import AuthoringRole, RoleArtifactClass
from docspectra_capstone.contracts.retrieval import (
    DatasetPreparationRequest,
    RetrievalArenaInvocationRequest,
)
from docspectra_capstone.contracts.development_evaluation import (
    DevelopmentCandidateEvaluationRequest,
)
from docspectra_capstone.contracts.immutable_evaluation import RetainedBaselineLock
from docspectra_capstone.contracts.execution import (
    DataClassification,
    InferenceRequest,
)
from docspectra_capstone.contracts.ingestion import SourceSnapshotIdentity
from docspectra_capstone.contracts import AuthorCallContext
from docspectra_capstone.contracts.workflow import WorkflowConditionId
from docspectra_capstone.execution import (
    InferenceRuntimeError,
    PersonalInferenceError,
    load_model_policy,
    load_personal_profile,
    run_personal_inference,
    verify_ollama_identity_to_dir,
)
from docspectra_capstone.execution.structured_probe import (
    run_ollama_structured_output_probe,
)
from docspectra_capstone.governance import GovernanceError, apply_revision
from docspectra_capstone.lanes import LaneExecutionError, run_lane
from docspectra_capstone.isolation import (
    BranchFreezeError,
    IsolationError,
    authorize_evaluator_reveal,
    freeze_branch_set,
    partition_evaluation,
)
from docspectra_capstone.metrics import MetricsError, run_metrics
from docspectra_capstone.observability import (
    ObservabilityError,
    finalize_observability,
)
from docspectra_capstone.rules import RuleEngineError, run_rules
from docspectra_capstone.selection import FindingSelectionError, run_selection
from docspectra_capstone.workflow import WorkflowError, run_workflow
from docspectra_capstone.leakage import RoleLeakageError, validate_role_artifact
from docspectra_capstone.retrieval import (
    DevelopmentEvaluationError,
    ImmutableEvaluationError,
    RetrievalAdapterError,
    build_retained_s019_baseline_lock,
    compare_retrieval_runs,
    evaluate_pinned_development_candidate,
    replay_development_evaluation_publication,
    load_immutable_evaluator_policy,
    prepare_cikm_dataset,
    run_retrieval_adapter,
    verify_retained_baseline_lock,
    verify_development_evaluation_publication,
)
from docspectra_capstone.experiment import ExperimentRunnerError, run_experiment
from docspectra_capstone.readiness import ReadinessError, run_pre_s019c_readiness
from docspectra_capstone.experiment_identity import (
    IdentityPlanError,
    compile_experiment_identity_plan,
)
from docspectra_capstone.experiment_readiness import run_experiment_readiness
from docspectra_capstone.pre_s019d_replay import (
    PreS019dReplayError,
    replay_retained_s019c_proposals,
)
from docspectra_capstone.authoring import verify_author_transformation
from docspectra_capstone.s051_measurements import (
    MeasurementError,
    measure_evidence_reach,
    measure_selector_reach,
)
from docspectra_capstone.exp6_identifiers_run import (
    Exp6IdentifiersError,
    analyze as exp6_identifiers_analyze,
    prepare_full as exp6_identifiers_prepare_full,
    prepare_units as exp6_identifiers_prepare_units,
)
from docspectra_capstone.exp7_baseline import (
    collect as exp7_baseline_collect, landing_ranks as exp7_landing_ranks, plan as exp7_baseline_plan,
)
from docspectra_capstone.exp7_candidates import candidates as exp7_candidates
from docspectra_capstone.exp7_analyze import analyze as exp7_analyze
from docspectra_capstone.exp7_evaluate import (
    bertscore_plan as exp7_bertscore_plan, collect as exp7_evaluate_collect, metrics_plan as exp7_metrics_plan,
    reader_plan as exp7_reader_plan,
)
from docspectra_capstone.exp7_project import Exp7Error, project as exp7_project
from docspectra_capstone.source_governance import (
    RepositoryPath,
    RepositorySource,
    SourceCommit,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docspectra-capstone",
        description=(
            "Signal-guided documentation refinement harness. "
            "Deterministic stages emit typed, replayable artifacts."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    commands = parser.add_subparsers(dest="command")
    ingest = commands.add_parser(
        "ingest",
        help="ingest Markdown from one clean local Git worktree",
    )
    ingest.add_argument("--repo-path", required=True)
    ingest.add_argument("--docs-root", required=True)
    ingest.add_argument("--output-dir", required=True)
    ingest.add_argument("--corpus-id")
    ingest.add_argument("--repo-url")
    ingest.add_argument("--requested-ref")
    ingest.add_argument(
        "--include",
        action="append",
        dest="include_globs",
        help="include glob; may be repeated",
    )
    ingest.add_argument(
        "--exclude",
        action="append",
        dest="exclude_globs",
        help="exclude glob; may be repeated",
    )
    ingest.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    metrics = commands.add_parser(
        "metrics",
        help=(
            "compute query-independent structural, spectral, lightweight, "
            "and specificity metrics"
        ),
    )
    metrics.add_argument("--input-dir", required=True)
    metrics.add_argument("--output-dir", required=True)
    metrics.add_argument(
        "--config",
        help="optional metric_config.yaml; defaults to INPUT_DIR/metric_config.yaml",
    )
    metrics.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    rules = commands.add_parser(
        "rules",
        help="convert deterministic metrics into typed findings",
    )
    rules.add_argument("--input-dir", required=True)
    rules.add_argument("--output-dir", required=True)
    rules.add_argument("--catalog", required=True)
    rules.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    select = commands.add_parser(
        "select",
        help="deduplicate, rank, and budget typed findings",
    )
    select.add_argument("--input-dir", required=True)
    select.add_argument("--output-dir", required=True)
    select.add_argument("--config", required=True)
    select.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    run_lane_parser = commands.add_parser(
        "run-lane",
        help="run one deterministic signal lane or canonical combined composition",
    )
    run_lane_parser.add_argument(
        "mode",
        choices=("lightweight", "structural", "specificity", "combined"),
    )
    run_lane_parser.add_argument("--input-dir", required=True)
    run_lane_parser.add_argument("--output-dir", required=True)
    run_lane_parser.add_argument("--config", required=True)
    run_lane_parser.add_argument(
        "--repo-path",
        required=True,
        help="clean local Git worktree used for repository evidence",
    )
    run_lane_parser.add_argument(
        "--researcher-config",
        required=True,
        help="versioned repository source allowlist and context budget",
    )
    run_lane_parser.add_argument(
        "--authoring-config",
        required=True,
        help="versioned prompt bundle and bounded negotiation policy",
    )
    run_lane_parser.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    apply_revision_parser = commands.add_parser(
        "apply-revision",
        help="govern lane proposals and create an isolated candidate branch",
    )
    apply_revision_parser.add_argument("--input-dir", required=True)
    apply_revision_parser.add_argument(
        "--candidate-file",
        required=True,
        help="typed improvement_candidates.jsonl used for priority and provenance",
    )
    apply_revision_parser.add_argument("--output-dir", required=True)
    apply_revision_parser.add_argument("--repo-path", required=True)
    apply_revision_parser.add_argument(
        "--source-identity",
        help=(
            "PRE-S019e-2 source_identity.json; required when the prepared "
            "repository was translated from an upstream source"
        ),
    )
    apply_revision_parser.add_argument("--candidate-worktree", required=True)
    apply_revision_parser.add_argument("--run-id", required=True)
    apply_revision_parser.add_argument(
        "--max-approved-patches",
        required=True,
        type=int,
        help="explicit per-run supervisor approval budget",
    )
    apply_revision_parser.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    finalize_parser = commands.add_parser(
        "finalize-observability",
        help="validate and summarize one complete governed run",
    )
    finalize_parser.add_argument("--run-id", required=True)
    finalize_parser.add_argument("--ingestion-dir", required=True)
    finalize_parser.add_argument("--metrics-dir", required=True)
    finalize_parser.add_argument("--rules-dir", required=True)
    finalize_parser.add_argument("--selection-dir", required=True)
    finalize_parser.add_argument("--lane-dir", required=True)
    finalize_parser.add_argument("--governance-dir", required=True)
    finalize_parser.add_argument("--experiment-manifest", required=True)
    finalize_parser.add_argument("--execution-manifest", required=True)
    finalize_parser.add_argument("--budget-policy", required=True)
    finalize_parser.add_argument("--output-dir", required=True)
    finalize_parser.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    inference_parser = commands.add_parser(
        "run-inference",
        help="run one S010-admitted personal_hybrid inference request",
    )
    inference_parser.add_argument("--profile", required=True)
    inference_parser.add_argument("--model-policy", required=True)
    inference_parser.add_argument("--budget-policy", required=True)
    inference_parser.add_argument("--prompt", required=True)
    inference_parser.add_argument("--request-id", required=True)
    inference_parser.add_argument("--output-dir", required=True)
    inference_parser.add_argument("--estimated-input-tokens", type=int, required=True)
    inference_parser.add_argument("--max-output-tokens", type=int, required=True)
    inference_parser.add_argument(
        "--data-classification",
        choices=tuple(item.value for item in DataClassification),
        default=DataClassification.REPOSITORY_INTERNAL.value,
    )
    inference_parser.add_argument(
        "--allow-live-ollama",
        action="store_true",
        help="permit an already-installed local Ollama model; never pulls a model",
    )
    inference_parser.add_argument(
        "--allow-cloud",
        action="store_true",
        help="satisfy only the run-level cloud gate; all other gates still apply",
    )
    inference_parser.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    identity_parser = commands.add_parser(
        "verify-ollama-identity",
        help="verify declared Ollama identity over loopback without generation",
    )
    identity_parser.add_argument("--model-policy", required=True)
    identity_parser.add_argument("--output-dir", required=True)
    identity_parser.add_argument(
        "--observed-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    structured_probe = commands.add_parser(
        "probe-ollama-structured-output",
        help="development-only raw capture of retained structured-output requests",
    )
    structured_probe.add_argument("--model-policy", required=True)
    structured_probe.add_argument("--request", action="append", required=True)
    structured_probe.add_argument("--output-dir", required=True)
    structured_probe.add_argument(
        "--mode",
        choices=(
            "exact-json",
            "frontier-schema",
            "status-schema",
            "status-schema-instructed",
        ),
        default="exact-json",
    )
    structured_probe.add_argument(
        "--observed-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    author_replay = commands.add_parser(
        "verify-author-transformation",
        help=(
            "replay one retained request-to-final-patch transformation "
            "without model inference"
        ),
    )
    author_replay.add_argument(
        "--call-dir",
        required=True,
        help="per-call directory containing the typed retained artifacts",
    )
    author_replay.add_argument(
        "--output",
        required=True,
        help="path for the self-hashed replay summary JSON",
    )
    author_replay.add_argument(
        "--expected-context",
        help="optional typed AuthorCallContext JSON that must match exactly",
    )
    author_replay.add_argument(
        "--expected-candidate-id",
        help="optional exact candidate identity",
    )
    author_replay.add_argument(
        "--expected-observed-model-identity-hash",
        help="optional exact observed-model SHA-256 identity",
    )
    workflow_parser = commands.add_parser(
        "run-workflow",
        help="run or resume the S012 development-only governed conformance workflow",
    )
    workflow_parser.add_argument("--config", required=True)
    workflow_parser.add_argument("--output-dir", required=True)
    workflow_parser.add_argument(
        "--condition",
        choices=tuple(item.value for item in WorkflowConditionId),
        help="execute exactly one canonical condition from the unchanged full config",
    )
    workflow_parser.add_argument(
        "--inference-model-policy",
        help="optional already-installed local-model policy override; never pulls",
    )
    workflow_parser.add_argument(
        "--allow-live-ollama",
        action="store_true",
        help="permit only an already-installed local Ollama model; never pulls",
    )
    workflow_parser.add_argument(
        "--source-repo",
        help=(
            "optional clean local Git source override; tracked objects are "
            "reconstructed without network access"
        ),
    )
    workflow_parser.add_argument(
        "--expected-source-commit",
        help="required exact HEAD when --source-repo is supplied",
    )
    workflow_parser.add_argument(
        "--stop-after",
        help="explicit conformance hook that pauses after one completed step",
    )
    partition_parser = commands.add_parser(
        "partition-evaluation",
        help="create deterministic development and sealed held-out partitions",
    )
    partition_parser.add_argument(
        "--records",
        required=True,
        help="typed support_records.jsonl",
    )
    partition_parser.add_argument("--authoring-root", required=True)
    partition_parser.add_argument("--evaluation-root", required=True)
    partition_parser.add_argument("--corpus-snapshot-id", required=True)
    partition_parser.add_argument("--graph-snapshot-id", required=True)
    partition_parser.add_argument("--split-seed", required=True)
    partition_parser.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 observation timestamp",
    )
    leakage_parser = commands.add_parser(
        "validate-role-payload",
        help="validate one JSON role payload against S014 fail-closed allowlists",
    )
    leakage_parser.add_argument(
        "--role",
        required=True,
        choices=tuple(item.value for item in AuthoringRole),
    )
    leakage_parser.add_argument(
        "--artifact-class",
        required=True,
        choices=tuple(item.value for item in RoleArtifactClass),
    )
    leakage_parser.add_argument("--payload", required=True, help="JSON payload file")
    leakage_parser.add_argument(
        "--validated-at",
        help="timezone-aware ISO-8601 validation timestamp",
    )
    freeze_parser = commands.add_parser(
        "freeze-branch-set",
        help="freeze one complete, approved, content-addressed branch inventory",
    )
    freeze_parser.add_argument("--request", required=True)
    freeze_parser.add_argument("--output-dir", required=True)
    freeze_parser.add_argument(
        "--frozen-at",
        help="timezone-aware ISO-8601 freeze timestamp",
    )
    reveal_parser = commands.add_parser(
        "authorize-evaluator-reveal",
        help="advance an unchanged complete branch freeze to revealed",
    )
    reveal_parser.add_argument("--request", required=True)
    reveal_parser.add_argument("--manifest", required=True)
    reveal_parser.add_argument("--state", required=True)
    reveal_parser.add_argument("--authorization", required=True)
    reveal_parser.add_argument(
        "--observed-at",
        help="timezone-aware ISO-8601 reveal timestamp",
    )
    prepare_retrieval = commands.add_parser(
        "prepare-retrieval-dataset",
        help="export one evaluator-gated dataset in the pinned CIKM shape",
    )
    prepare_retrieval.add_argument("--request", required=True)
    prepare_retrieval.add_argument("--output-dir", required=True)
    prepare_retrieval.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 preparation timestamp",
    )
    run_retrieval = commands.add_parser(
        "run-retrieval-adapter",
        help="invoke a pin-verified external Retrieval Arena process",
    )
    run_retrieval.add_argument("--request", required=True)
    run_retrieval.add_argument("--output-dir", required=True)
    run_retrieval.add_argument(
        "--started-at",
        help="timezone-aware ISO-8601 invocation timestamp",
    )
    compare_retrieval = commands.add_parser(
        "compare-retrieval-runs",
        help="compare normalized baseline and candidate Retrieval Arena runs",
    )
    compare_retrieval.add_argument("--baseline-run", required=True)
    compare_retrieval.add_argument("--candidate-run", required=True)
    compare_retrieval.add_argument("--output-dir", required=True)
    compare_retrieval.add_argument(
        "--created-at",
        help="timezone-aware ISO-8601 comparison timestamp",
    )
    development_evaluation = commands.add_parser(
        "evaluate-development-candidate",
        help=(
            "run the development-only pinned CIKM workflow-candidate "
            "evaluation path"
        ),
    )
    development_evaluation.add_argument("--request", required=True)
    development_evaluation.add_argument("--output-dir", required=True)
    development_evaluation.add_argument(
        "--started-at",
        help="timezone-aware ISO-8601 development evaluation timestamp",
    )
    verify_evaluation = commands.add_parser(
        "verify-development-evaluation",
        help="verify a complete content-addressed evaluation publication",
    )
    verify_evaluation.add_argument("--publication-root", required=True)
    replay_evaluation = commands.add_parser(
        "replay-development-evaluation",
        help="reconstruct comparison, status, and summary from verified evidence",
    )
    replay_evaluation.add_argument("--publication-root", required=True)
    replay_evaluation.add_argument("--output-dir", required=True)
    reconstruct_baseline = commands.add_parser(
        "reconstruct-s019-baseline-lock",
        help="reconstruct the immutable S019 baseline lock from retained evidence",
    )
    reconstruct_baseline.add_argument("--artifact-root", required=True)
    reconstruct_baseline.add_argument("--policy", required=True)
    reconstruct_baseline.add_argument("--output", required=True)
    verify_baseline = commands.add_parser(
        "verify-s019-baseline-lock",
        help="verify retained S019 baseline evidence without rewriting it",
    )
    verify_baseline.add_argument("--lock", required=True)
    verify_baseline.add_argument("--artifact-root", required=True)
    verify_baseline.add_argument("--policy", required=True)
    verify_baseline.add_argument("--evaluator-repo")
    experiment = commands.add_parser(
        "run-experiment",
        help="run and aggregate the complete development-only condition inventory",
    )
    experiment.add_argument("--config", required=True)
    experiment.add_argument("--output-dir", required=True)
    readiness = commands.add_parser(
        "run-pre-s019c-readiness",
        help="run the deterministic model-free PRE-S019c full-path readiness gate",
    )
    readiness.add_argument("--workflow-config", required=True)
    readiness.add_argument("--experiment-config", required=True)
    readiness.add_argument("--output-dir", required=True)
    readiness.add_argument("--created-at")
    identity_plan = commands.add_parser(
        "compile-experiment-identity-plan",
        help="compile frozen workflow configs into a no-side-effect identity plan",
    )
    identity_plan.add_argument("--config", action="append", required=True)
    identity_plan.add_argument("--output", required=True)
    experiment_readiness = commands.add_parser(
        "run-experiment-readiness",
        help="run the compiled local-only production readiness gate",
    )
    experiment_readiness.add_argument("--config", action="append", required=True)
    experiment_readiness.add_argument("--output-dir", required=True)
    pre_s019d_replay = commands.add_parser(
        "replay-pre-s019d",
        help=(
            "replay retained S019c proposals through PRE-S019d normalization "
            "without model calls"
        ),
    )
    pre_s019d_replay.add_argument("--raw-root", required=True)
    pre_s019d_replay.add_argument("--output", required=True)
    # S055: the E-EXP6b identifier-metrics retrospective (no model, no bridge, no reader).
    exp6b_prepare = commands.add_parser(
        "exp6-identifiers-prepare",
        help="S055: author the measure-docstyle request roots and the RA plan over campaign-1's frozen artifacts",
    )
    exp6b_prepare.add_argument("--campaign", required=True, help="the mounted campaign root (read-write)")
    exp6b_prepare.add_argument("--capsule-root", required=True, help="the campaign root's path inside this container")
    exp6b_prepare.add_argument("--phase", choices=["full", "units"], required=True)
    exp6b_prepare.add_argument("--receipt-name", default="ra_s055_image_receipt.json")
    exp6b_analyze = commands.add_parser(
        "exp6-identifiers-analyze",
        help="S055: Q1a/Q1b/Q2/Q3 over the remeasured rows; writes identifiers/analysis.json",
    )
    exp6b_analyze.add_argument("--campaign", required=True)
    exp6b_analyze.add_argument("--fence-only-issue", action="append", default=[],
                               help="an issue whose fix sits entirely inside a fenced block (excluded by construction)")
    # S056: E-EXP7 step 0 (projection, reader plan, collection and screen; no model called from here).
    exp7_project_parser = commands.add_parser(
        "exp7-project",
        help="S056: project the pooled episodes (hash-bound inputs, eligibility, span resolver) and clone each episode",
    )
    exp7_project_parser.add_argument("--config", required=True, help="the tracked exp7 experiment config")
    exp7_project_parser.add_argument("--campaign", required=True, help="the mounted campaign root (read-write)")
    exp7_project_parser.add_argument("--inputs-root", required=True, help="the directory holding the run roots (read-only)")
    exp7_project_parser.add_argument("--mirrors-root", required=True, help="the directory holding the mirrors (read-only)")
    exp7_project_parser.add_argument("--no-clone", action="store_true", help="write the projection only")
    exp7_baseline_parser = commands.add_parser(
        "exp7-baseline",
        help="S056: step 0 -- plan the reader runs for one snapshot, or collect the runs and compute the screen",
    )
    exp7_baseline_parser.add_argument("phase", choices=["plan", "collect", "landing-ranks"])
    exp7_baseline_parser.add_argument("--config", required=True)
    exp7_baseline_parser.add_argument("--campaign", required=True)
    exp7_baseline_parser.add_argument("--capsule-root", help="the campaign root's path inside this container (plan)")
    exp7_baseline_parser.add_argument("--snapshot", choices=["dpre", "d1"], help="plan: which snapshot to check out and plan")
    exp7_baseline_parser.add_argument("--parser", help="collect: the pinned search_navigation_metrics.py (read-only mount)")
    exp7_baseline_parser.add_argument("--output", help="landing-ranks (S058b): the output file; the campaign is only read")
    exp7_candidates_parser = commands.add_parser(
        "exp7-candidates",
        help="S056: the five style-directed candidates per screened episode (Gemma through the capsule bridge)",
    )
    exp7_candidates_parser.add_argument("--config", required=True)
    exp7_candidates_parser.add_argument("--campaign", required=True)
    exp7_candidates_parser.add_argument("--repo-root", required=True, help="this repository's mount (the prompt bundle)")
    exp7_evaluate_parser = commands.add_parser(
        "exp7-evaluate",
        help="S056: the candidate reader plans, the measurement plans, the BERTScore request, and the collection",
    )
    exp7_evaluate_parser.add_argument("phase", choices=["reader-plan", "metrics-plan", "bertscore-plan", "collect"])
    exp7_evaluate_parser.add_argument("--config", required=True)
    exp7_evaluate_parser.add_argument("--campaign", required=True)
    exp7_evaluate_parser.add_argument("--capsule-root")
    exp7_evaluate_parser.add_argument("--style")
    exp7_evaluate_parser.add_argument("--metrics-phase", choices=["full-dpre", "full-d1", "units"])
    exp7_evaluate_parser.add_argument("--parser")
    exp7_evaluate_parser.add_argument("--provider-source", help="bertscore-plan: the scoring provider root (read-only mount)")
    review_judge_parser = commands.add_parser(
        "review-judge", help="S058b: a local review judge (judge B or the calibration-only qwen3) through the capsule bridge")
    review_judge_parser.add_argument("--config", required=True, help="configs/review/review_stage_v1.json")
    review_judge_parser.add_argument("--repo-root", required=True, help="this repository's mount (the judge prompt)")
    review_judge_parser.add_argument("--stage-root", required=True, help="the stage root holding bundles.jsonl (read-write)")
    review_judge_parser.add_argument("--role", required=True, choices=["judge_b", "calibration_qwen3"])
    review_judge_parser.add_argument("--items", help="a JSON file {items: [...]}: judge only these (the calibration batch)")
    exp7_analyze_parser = commands.add_parser("exp7-analyze", help="S056: the prespecified E-EXP7 tables (analysis.json)")
    exp7_analyze_parser.add_argument("--config", required=True)
    exp7_analyze_parser.add_argument("--campaign", required=True)
    exp7_analyze_parser.add_argument("--comparison-campaign", help="S057: E-EXP7's campaign, read-only, for the E-EXP7b comparison")
    # S051: the two read-only reach measurements (tooling; no model, no bridge).
    reach = commands.add_parser(
        "measure-selector-reach",
        help="S051 Measurement 1: selector reach and the control's object rate under both frames (read-only)",
    )
    reach.add_argument("--ingestion-dir", required=True)
    reach.add_argument("--source-root", required=True)
    reach.add_argument("--output-dir", required=True)
    reach.add_argument("--metric-config", required=True)
    reach.add_argument("--rule-catalog", required=True)
    reach.add_argument("--selection-config", required=True)
    reach.add_argument("--seed", type=int, required=True)
    reach.add_argument("--support", help="projected support.json (ids only; labelled evaluator_target_ids)")
    reach.add_argument("--reference-candidates", action="append", default=[],
                       help="label=path of an improvement_candidates.jsonl to report page overlap against")
    reach.add_argument("--report-page", action="append", default=[],
                       help="a page path whose v1/v2 link counts the report names (S51-2)")
    reach.add_argument("--created-at", help="timezone-aware ISO-8601 observation timestamp")
    evidence = commands.add_parser(
        "measure-evidence-reach",
        help="S051 Measurement 2: unit-scoped content-evidence reach of the selected docstyle units (read-only)",
    )
    evidence.add_argument("--selection-dir", required=True)
    evidence.add_argument("--ingestion-dir", required=True)
    evidence.add_argument("--source-root", required=True)
    evidence.add_argument("--output-dir", required=True)
    evidence.add_argument("--editorial-glob", action="append", default=[])
    evidence.add_argument("--df-cap", type=float, default=0.05)
    evidence.add_argument("--max-excerpts", type=int, default=20)
    evidence.add_argument("--floor", type=int, default=12)
    return parser


def _parse_created_at(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def main(argv: Sequence[str] | None = None) -> int:
    raw_arguments = tuple(sys.argv[1:] if argv is None else argv)
    if raw_arguments and raw_arguments[0] == "run-direct-exp1":
        # Thin EXP-1 direct lane: capsule-owned, no registry or launcher
        # consumption. See git/context/prompts/S020B-exp1-thin-capsule-runner.md.
        from docspectra_capstone.direct_exp1_runner import main as direct_exp1_main
        return direct_exp1_main(list(raw_arguments[1:]))
    if raw_arguments and raw_arguments[0] == "report-direct-exp1":
        from docspectra_capstone.direct_exp1_report import main as direct_exp1_report_main
        return direct_exp1_report_main(list(raw_arguments[1:]))
    if raw_arguments and raw_arguments[0] == "analyze-paired-contrasts":
        # S034: paired contrasts with calibration over per-query score tables.
        from docspectra_capstone.analysis.cli import main as paired_contrasts_main
        return paired_contrasts_main(list(raw_arguments[1:]))
    if raw_arguments and raw_arguments[0] == "synthesize-direct-exp1":
        from docspectra_capstone.direct_exp1_synthesis import main as direct_exp1_synthesis_main
        return direct_exp1_synthesis_main(list(raw_arguments[1:]))
    if raw_arguments and raw_arguments[0] == "replay-semantic-editor":
        # S050: the v2 semantic editor's development calibration over retained
        # proposals; editor calls only, no authoring, application or evaluator data.
        from docspectra_capstone.semantic_editor_calibration import main as semantic_editor_calibration_main
        return semantic_editor_calibration_main(list(raw_arguments[1:]))
    if raw_arguments and raw_arguments[0] == "convert-exp2-carrier":
        # S023: one CIKM processed corpus into a direct-lane evaluator carrier; no model, no network.
        from docspectra_capstone.exp2_corpus import main as exp2_corpus_main
        return exp2_corpus_main(list(raw_arguments[1:]))
    if raw_arguments and raw_arguments[0] == "dataset-maker":
        # S053: the dataset maker's capsule stages (discover, fetch plans, link graph, classify, pair,
        # validate, export, the question-set adapter); no model, no network -- the host fetches separately.
        from docspectra_capstone.dataset_maker.cli import main as dataset_maker_main
        return dataset_maker_main(list(raw_arguments[1:]))
    if raw_arguments and raw_arguments[0] == "signal-support-coverage":
        # S036: reachability QA; candidate generation and selection only, no model.
        from docspectra_capstone.signal_support_coverage import main as signal_support_coverage_main
        return signal_support_coverage_main(list(raw_arguments[1:]))
    parser = build_parser()
    arguments = parser.parse_args(raw_arguments)
    if arguments.command is None:
        if argv:
            return 0
        parser.print_help()
        return 0
    if arguments.command == "ingest":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            result = ingest_markdown(
                repo_path=arguments.repo_path,
                docs_root=arguments.docs_root,
                output_dir=arguments.output_dir,
                corpus_id=arguments.corpus_id,
                repo_url=arguments.repo_url,
                requested_ref=arguments.requested_ref,
                include_globs=arguments.include_globs,
                exclude_globs=arguments.exclude_globs,
                created_at=created_at,
            )
        except (IngestionError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            "ingested "
            f"{len(result.snapshot.file_inventory)} files, "
            f"{len(result.nodes)} nodes, "
            f"{len(result.edges)} edges, "
            f"{len(result.text_units)} text units, "
            f"{len(result.warnings)} warnings "
            f"into {result.output_dir}"
        )
    if arguments.command == "metrics":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            result = run_metrics(
                input_dir=arguments.input_dir,
                output_dir=arguments.output_dir,
                config_path=arguments.config,
                created_at=created_at,
            )
        except (MetricsError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            "evaluated "
            f"{len(result.graph_snapshot.node_ids)} pages, "
            f"{len(result.graph_snapshot.edges)} projected edges, "
            f"{len(result.metrics)} metrics, "
            f"{len(result.warnings)} warnings "
            f"into {result.output_dir}"
        )
    if arguments.command == "rules":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            result = run_rules(
                input_dir=arguments.input_dir,
                output_dir=arguments.output_dir,
                catalog_path=arguments.catalog,
                created_at=created_at,
            )
        except (RuleEngineError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            "executed "
            f"{len(result.executions)} rule-target evaluations, "
            f"generated {len(result.findings)} findings "
            f"with catalog {result.catalog.catalog_id} "
            f"into {result.output_dir}"
        )
    if arguments.command == "select":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            result = run_selection(
                input_dir=arguments.input_dir,
                output_dir=arguments.output_dir,
                config_path=arguments.config,
                created_at=created_at,
            )
        except (FindingSelectionError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"selected {len(result.candidates)} candidates from "
            f"{result.report.findings_generated} findings "
            f"with policy {result.policy.policy_id} "
            f"into {result.output_dir}"
        )
    if arguments.command in ("exp6-identifiers-prepare", "exp6-identifiers-analyze"):
        try:
            if arguments.command == "exp6-identifiers-prepare":
                stage = exp6_identifiers_prepare_full if arguments.phase == "full" else exp6_identifiers_prepare_units
                result = stage(Path(arguments.campaign), arguments.capsule_root, arguments.receipt_name)
            else:
                result = exp6_identifiers_analyze(Path(arguments.campaign), tuple(arguments.fence_only_issue))
        except (Exp6IdentifiersError, OSError, ValueError, KeyError) as error:
            print(f"error: exp6-identifiers: {error}", file=sys.stderr)
            return 2
        print(json.dumps({key: value for key, value in result.items() if key not in ("q1", "q2", "q3", "families")}, sort_keys=True))
        return 0
    if arguments.command == "review-judge":
        from docspectra_capstone.dataset_maker._io import DatasetMakerError, read_json as dm_read_json
        from docspectra_capstone.dataset_maker.review.judges import load_stage_config, run_local_judge
        try:
            config = load_stage_config(Path(arguments.config), Path(arguments.repo_root))
            items = dm_read_json(Path(arguments.items))["items"] if arguments.items else None
            result = run_local_judge(config, Path(arguments.stage_root), arguments.role, items)
        except (DatasetMakerError, OSError, KeyError) as error:
            print(f"error: review-judge: {error}", file=sys.stderr)
            return 2
        print(json.dumps(result, sort_keys=True))
        return 0
    if arguments.command in ("exp7-project", "exp7-baseline", "exp7-candidates", "exp7-evaluate", "exp7-analyze"):
        try:
            if arguments.command == "exp7-analyze":
                result = exp7_analyze(Path(arguments.config), Path(arguments.campaign),
                                      Path(arguments.comparison_campaign) if arguments.comparison_campaign else None)
            elif arguments.command == "exp7-evaluate":
                config, campaign = Path(arguments.config), Path(arguments.campaign)
                if arguments.phase == "reader-plan":
                    result = exp7_reader_plan(config, campaign, arguments.capsule_root, arguments.style)
                elif arguments.phase == "metrics-plan":
                    result = exp7_metrics_plan(config, campaign, arguments.capsule_root, arguments.metrics_phase)
                elif arguments.phase == "bertscore-plan":
                    result = exp7_bertscore_plan(config, campaign, arguments.capsule_root, Path(arguments.provider_source))
                else:
                    result = exp7_evaluate_collect(config, campaign, Path(arguments.parser))
            elif arguments.command == "exp7-candidates":
                result = exp7_candidates(Path(arguments.config), Path(arguments.campaign), Path(arguments.repo_root))
            elif arguments.command == "exp7-project":
                result = exp7_project(Path(arguments.config), Path(arguments.campaign), Path(arguments.inputs_root),
                                      Path(arguments.mirrors_root), clone=not arguments.no_clone)
                result = {"counts": result["counts"], "repositories": result["repositories"]}
            elif arguments.phase == "landing-ranks":
                if not arguments.output:
                    raise ValueError("landing-ranks needs --output")
                result = exp7_landing_ranks(Path(arguments.campaign), Path(arguments.output))
            elif arguments.phase == "plan":
                if not arguments.capsule_root or not arguments.snapshot:
                    raise ValueError("plan needs --capsule-root and --snapshot")
                result = exp7_baseline_plan(Path(arguments.config), Path(arguments.campaign), arguments.capsule_root, arguments.snapshot)
            else:
                if not arguments.parser:
                    raise ValueError("collect needs --parser")
                result = exp7_baseline_collect(Path(arguments.config), Path(arguments.campaign), Path(arguments.parser))
        except (Exp7Error, OSError, ValueError, KeyError) as error:
            print(f"error: {arguments.command}: {error}", file=sys.stderr)
            return 2
        print(json.dumps(result, sort_keys=True))
        return 0
    if arguments.command == "measure-selector-reach":
        try:
            created_at = _parse_created_at(arguments.created_at)
            references = {}
            for item in arguments.reference_candidates:
                label, _sep, value = item.partition("=")
                if not label or not value:
                    raise ValueError("--reference-candidates takes label=path")
                references[label] = Path(value)
            report = measure_selector_reach(
                ingestion_dir=Path(arguments.ingestion_dir), source_root=Path(arguments.source_root),
                output_dir=Path(arguments.output_dir), metric_config=Path(arguments.metric_config),
                rule_catalog=Path(arguments.rule_catalog), selection_config=Path(arguments.selection_config),
                seed=arguments.seed, support_path=Path(arguments.support) if arguments.support else None,
                reference_candidates=references, report_pages=arguments.report_page, created_at=created_at)
        except (MeasurementError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"selector reach: {report['selection']['candidates']} candidates; "
              f"report {Path(arguments.output_dir) / 'selector-reach.json'}")
        return 0
    if arguments.command == "measure-evidence-reach":
        try:
            report = measure_evidence_reach(
                selection_dir=Path(arguments.selection_dir), ingestion_dir=Path(arguments.ingestion_dir),
                source_root=Path(arguments.source_root), output_dir=Path(arguments.output_dir),
                editorial_globs=arguments.editorial_glob, df_cap=arguments.df_cap,
                max_excerpts=arguments.max_excerpts, floor=arguments.floor)
        except (MeasurementError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        decisions = {rule: item["decision"] for rule, item in report["rules"].items()}
        print(f"evidence reach: {decisions}; report {Path(arguments.output_dir) / 'evidence-reach.json'}")
        return 0
    if arguments.command == "run-lane":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            result = run_lane(
                mode=arguments.mode,
                input_dir=arguments.input_dir,
                output_dir=arguments.output_dir,
                config_path=arguments.config,
                repo_path=arguments.repo_path,
                researcher_config_path=arguments.researcher_config,
                authoring_config_path=arguments.authoring_config,
                created_at=created_at,
            )
        except (LaneExecutionError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"ran {result.revision_plan.mode.value} lane protocol over "
            f"{result.metrics.totals.candidates_processed} candidates; "
            f"indexed {len(result.evidence_records)} evidence records and "
            f"completed {len(result.negotiation_outcomes)} bounded negotiations "
            f"with protocol {result.protocol.protocol_id} "
            f"into {result.output_dir}"
        )
    if arguments.command == "apply-revision":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            result = apply_revision(
                input_dir=arguments.input_dir,
                candidate_file=arguments.candidate_file,
                output_dir=arguments.output_dir,
                repo_path=arguments.repo_path,
                candidate_worktree=arguments.candidate_worktree,
                run_id=arguments.run_id,
                max_approved_patches=arguments.max_approved_patches,
                source_identity=(
                    read_json(arguments.source_identity, SourceSnapshotIdentity)
                    if arguments.source_identity
                    else None
                ),
                created_at=created_at,
            )
        except (GovernanceError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"created {result.manifest.candidate_branch} at "
            f"{result.manifest.candidate_commit} with "
            f"{len(result.revision_plan.accepted_patch_ids)} approved patches "
            f"and provenance in {result.output_dir}"
        )
    if arguments.command == "finalize-observability":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            result = finalize_observability(
                run_id=arguments.run_id,
                ingestion_dir=arguments.ingestion_dir,
                metrics_dir=arguments.metrics_dir,
                rules_dir=arguments.rules_dir,
                selection_dir=arguments.selection_dir,
                lane_dir=arguments.lane_dir,
                governance_dir=arguments.governance_dir,
                experiment_manifest_path=arguments.experiment_manifest,
                execution_manifest_path=arguments.execution_manifest,
                budget_policy_path=arguments.budget_policy,
                output_dir=arguments.output_dir,
                created_at=created_at,
            )
        except (ObservabilityError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"finalized run {result.status.run_id} as "
            f"{result.status.validity.value} with "
            f"{result.cost.total_tokens} admitted tokens and "
            f"${result.cost.estimated_cost_usd:.6f} estimated cost "
            f"into {result.output_dir}"
        )
        if result.status.validity.value == "invalid":
            return 2
    if arguments.command == "run-inference":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            profile = load_personal_profile(arguments.profile)
            policy = load_model_policy(arguments.model_policy)
            result = run_personal_inference(
                profile=profile,
                policy=policy,
                budget_policy_path=arguments.budget_policy,
                request=InferenceRequest(
                    request_id=arguments.request_id,
                    prompt=arguments.prompt,
                    model_policy_id=policy.policy_id,
                    estimated_input_tokens=arguments.estimated_input_tokens,
                    max_output_tokens=arguments.max_output_tokens,
                    data_classification=DataClassification(
                        arguments.data_classification
                    ),
                ),
                output_dir=arguments.output_dir,
                allow_live_ollama=arguments.allow_live_ollama,
                run_allows_cloud=arguments.allow_cloud,
                created_at=created_at,
            )
        except (PersonalInferenceError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"completed {result.response.provider} inference request "
            f"{result.response.request_id} in {result.attempts} attempt(s) "
            f"into {result.output_dir}"
        )
    if arguments.command == "verify-ollama-identity":
        try:
            observed_at = _parse_created_at(arguments.observed_at)
            policy = load_model_policy(arguments.model_policy)
            if policy.backend.value != "ollama":
                raise ValueError(
                    "verify-ollama-identity requires an Ollama model policy"
                )
            verification = verify_ollama_identity_to_dir(
                policy,
                arguments.output_dir,
                observed_at=observed_at,
            )
        except (
            InferenceRuntimeError,
            PersonalInferenceError,
            OSError,
            ValueError,
        ) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"verified loopback Ollama identity for {verification.policy_id}: "
            f"{verification.observed_model_identity_hash}"
        )
    if arguments.command == "probe-ollama-structured-output":
        try:
            observed_at = _parse_created_at(arguments.observed_at)
            policy = load_model_policy(arguments.model_policy)
            result = run_ollama_structured_output_probe(
                policy=policy,
                request_paths=arguments.request,
                output_dir=arguments.output_dir,
                mode=arguments.mode,
                observed_at=observed_at,
            )
        except (InferenceRuntimeError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            "completed structured-output probe: "
            f"requests={result['request_count']} "
            f"valid={result['valid_object_count']} "
            f"output={arguments.output_dir}"
        )
    if arguments.command == "verify-author-transformation":
        try:
            replay = verify_author_transformation(
                arguments.call_dir,
                expected_context=(
                    read_json(arguments.expected_context, AuthorCallContext)
                    if arguments.expected_context
                    else None
                ),
                expected_candidate_id=arguments.expected_candidate_id,
                expected_observed_model_identity_hash=(
                    arguments.expected_observed_model_identity_hash
                ),
            )
            write_json(arguments.output, replay)
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            "verified author transformation "
            f"{replay.transformation_id} through final patch "
            f"{replay.final_patch_id}; summary {replay.summary_hash}"
        )
    if arguments.command == "run-workflow":
        try:
            if (arguments.source_repo is None) != (
                arguments.expected_source_commit is None
            ):
                raise ValueError(
                    "--source-repo and --expected-source-commit are required together"
                )
            workflow_config = arguments.config
            workflow_output = arguments.output_dir
            workflow_condition = (
                WorkflowConditionId(arguments.condition)
                if arguments.condition is not None
                else None
            )
            inference_policy = arguments.inference_model_policy
            allow_live_ollama = arguments.allow_live_ollama
            source_input = (
                RepositorySource(
                    repository_path=RepositoryPath(
                        Path(arguments.source_repo).resolve()
                    ),
                    expected_commit=SourceCommit(
                        arguments.expected_source_commit
                    ),
                )
                if arguments.source_repo is not None
                and arguments.expected_source_commit is not None
                else None
            )
            result = run_workflow(
                config_path=workflow_config,
                output_dir=workflow_output,
                selected_condition=workflow_condition,
                inference_model_policy_path=inference_policy,
                allow_live_ollama=allow_live_ollama,
                source_input=source_input,
                stop_after=arguments.stop_after,
            )
        except (WorkflowError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if result.pause is not None:
            print(
                f"paused workflow {result.pause.run_id} after "
                f"{len(result.pause.completed_steps)} completed steps "
                f"in {result.output_dir}"
            )
        else:
            assert result.manifest is not None
            print(
                f"completed development-only workflow {result.manifest.run_id} "
                f"with {len(result.manifest.condition_records)} conditions "
                f"in {result.output_dir}"
            )
    if arguments.command == "partition-evaluation":
        try:
            created_at = _parse_created_at(arguments.created_at)
        except ValueError:
            print(
                "error: --created-at must be valid ISO-8601",
                file=sys.stderr,
            )
            return 2
        try:
            records = read_jsonl(arguments.records, SupportRecord)
            result = partition_evaluation(
                records=records,
                authoring_root=arguments.authoring_root,
                evaluation_root=arguments.evaluation_root,
                source_corpus_snapshot_id=arguments.corpus_snapshot_id,
                diagnostic_graph_snapshot_id=arguments.graph_snapshot_id,
                split_seed=arguments.split_seed,
                created_at=created_at,
            )
        except (IsolationError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"partitioned {len(records)} support records into "
            f"{result.commitment.development_count} development, "
            f"{result.commitment.held_out_count} held-out, and "
            f"{result.commitment.ineligible_count} ineligible records; "
            f"sealed evaluation artifacts in {result.evaluation_root}"
        )
    if arguments.command == "validate-role-payload":
        try:
            validated_at = _parse_created_at(arguments.validated_at)
            payload = json.loads(Path(arguments.payload).read_text(encoding="utf-8"))
            record = validate_role_artifact(
                arguments.role,
                arguments.artifact_class,
                payload,
                location=str(Path(arguments.payload)),
                validated_at=validated_at,
            )
        except (RoleLeakageError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"validated {record.role.value}/{record.artifact_class.value} "
            f"with {record.validator_version}: {record.validation_id}"
        )
    if arguments.command == "freeze-branch-set":
        try:
            frozen_at = _parse_created_at(arguments.frozen_at)
            request = read_json(arguments.request, BranchFreezeRequest)
            result = freeze_branch_set(
                request=request,
                output_dir=arguments.output_dir,
                frozen_at=frozen_at,
            )
        except (BranchFreezeError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"froze {len(result.manifest.required_condition_ids)} conditions "
            f"for {result.manifest.experiment_id} as "
            f"{result.manifest.manifest_hash} in {result.output_dir}"
        )
    if arguments.command == "authorize-evaluator-reveal":
        try:
            observed_at = _parse_created_at(arguments.observed_at)
            request = read_json(arguments.request, BranchFreezeRequest)
            authorization = read_json(
                arguments.authorization,
                RevealAuthorization,
            )
            state = authorize_evaluator_reveal(
                request=request,
                manifest_path=arguments.manifest,
                state_path=arguments.state,
                authorization=authorization,
                observed_at=observed_at,
            )
        except (BranchFreezeError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"authorized evaluator reveal for {state.experiment_id} "
            f"at immutable freeze {state.branch_freeze_manifest_hash}"
        )
    if arguments.command == "prepare-retrieval-dataset":
        try:
            created_at = _parse_created_at(arguments.created_at)
            request = read_json(arguments.request, DatasetPreparationRequest)
            result = prepare_cikm_dataset(
                request=request,
                output_dir=arguments.output_dir,
                created_at=created_at,
            )
        except (RetrievalAdapterError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"prepared CIKM dataset {result.manifest.dataset_id} "
            f"as {result.manifest.manifest_hash} in {result.output_dir}"
        )
    if arguments.command == "run-retrieval-adapter":
        try:
            started_at = _parse_created_at(arguments.started_at)
            request = read_json(
                arguments.request,
                RetrievalArenaInvocationRequest,
            )
            result = run_retrieval_adapter(
                request=request,
                output_dir=arguments.output_dir,
                started_at=started_at,
            )
        except (RetrievalAdapterError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"normalized Retrieval Arena run {result.run.retrieval_run_id} "
            f"as {result.replay_manifest.manifest_hash}"
        )
    if arguments.command == "compare-retrieval-runs":
        try:
            created_at = _parse_created_at(arguments.created_at)
            baseline = read_json(arguments.baseline_run, RetrievalArenaRun)
            candidate = read_json(arguments.candidate_run, RetrievalArenaRun)
            comparison = compare_retrieval_runs(
                baseline=baseline,
                candidate=candidate,
                output_dir=arguments.output_dir,
                created_at=created_at,
            )
        except (RetrievalAdapterError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"compared {comparison.baseline_run_id} and "
            f"{comparison.candidate_run_id}: {comparison.status.value}"
        )
    if arguments.command == "evaluate-development-candidate":
        try:
            started_at = _parse_created_at(arguments.started_at)
            request = read_json(
                arguments.request,
                DevelopmentCandidateEvaluationRequest,
            )
            result = evaluate_pinned_development_candidate(
                request=request,
                output_dir=arguments.output_dir,
                started_at=started_at,
            )
        except (DevelopmentEvaluationError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"evaluated development candidate {request.evaluation_id}: "
            f"{result.status.terminal_status.value} "
            f"({result.status.comparison_status.value})"
        )
    if arguments.command == "verify-development-evaluation":
        try:
            manifest = verify_development_evaluation_publication(
                arguments.publication_root
            )
        except (DevelopmentEvaluationError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"verified evaluation publication {manifest.publication_id}: "
            f"{len(manifest.artifacts)} artifacts"
        )
    if arguments.command == "replay-development-evaluation":
        try:
            result = replay_development_evaluation_publication(
                arguments.publication_root,
                arguments.output_dir,
            )
        except (DevelopmentEvaluationError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"replayed development evaluation {result.status.evaluation_id}: "
            f"{result.status.terminal_status.value}"
        )
    if arguments.command == "reconstruct-s019-baseline-lock":
        try:
            policy = load_immutable_evaluator_policy(arguments.policy)
            lock = build_retained_s019_baseline_lock(
                retained_root=arguments.artifact_root,
                policy=policy,
            )
            write_json(arguments.output, lock)
        except (ImmutableEvaluationError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"reconstructed retained baseline lock {lock.manifest_hash}")
    if arguments.command == "verify-s019-baseline-lock":
        try:
            policy = load_immutable_evaluator_policy(arguments.policy)
            lock = read_json(arguments.lock, RetainedBaselineLock)
            verify_retained_baseline_lock(
                lock=lock,
                retained_root=arguments.artifact_root,
                policy=policy,
                evaluator_repository=arguments.evaluator_repo,
            )
        except (ImmutableEvaluationError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"verified retained baseline lock {lock.manifest_hash}")
    if arguments.command == "run-experiment":
        try:
            result = run_experiment(arguments.config, arguments.output_dir)
        except (ExperimentRunnerError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"ran {len(result.records)} condition replications for "
            f"{result.status.experiment_id}; "
            f"{result.status.completed_runs} completed and "
            f"{result.status.failed_runs + result.status.incomplete_runs + result.status.budget_exhausted_runs} non-completed"
        )
    if arguments.command == "run-pre-s019c-readiness":
        try:
            result = run_pre_s019c_readiness(
                output_dir=arguments.output_dir,
                workflow_config_path=arguments.workflow_config,
                experiment_config_path=arguments.experiment_config,
                created_at=_parse_created_at(arguments.created_at),
            )
        except (ReadinessError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"PRE-S019c readiness verdict: {result.manifest.machine_verdict.value} "
            f"({result.manifest.manifest_hash})"
        )
    if arguments.command == "compile-experiment-identity-plan":
        try:
            plan = compile_experiment_identity_plan(
                arguments.config,
                arguments.output,
            )
        except (IdentityPlanError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"compiled {len(plan.blocks)} blocks and {len(plan.executions)} "
            f"executions ({plan.manifest_hash})"
        )
    if arguments.command == "run-experiment-readiness":
        try:
            result = run_experiment_readiness(
                config_paths=arguments.config,
                output_dir=arguments.output_dir,
            )
        except (IdentityPlanError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"experiment readiness verdict: {result.manifest.machine_verdict} "
            f"({result.manifest.manifest_hash})"
        )
    if arguments.command == "replay-pre-s019d":
        try:
            result = replay_retained_s019c_proposals(
                arguments.raw_root,
                output_path=arguments.output,
            )
        except (PreS019dReplayError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"replayed {result.proposal_count} retained S019c proposals "
            f"without model calls ({result.summary_hash})"
        )
    return 0
