"""Checkpointed S012 development-only governed workflow orchestration."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, assert_never

import yaml

from docspectra_capstone.artifacts import (
    directory_inventory,
    finalize_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_id,
    validate_manifest_hash,
    write_json,
    write_jsonl,
)
from docspectra_capstone.contracts import (
    AuditEvent,
    AuthorCallContext,
    AuthoringIsolationScan,
    CandidateBranchManifest,
    CostSummary,
    ExecutionManifest,
    ExperimentManifest,
    MergeDecisionArtifact,
    ModelInvocation,
    RevisionPlanArtifact,
    RunStatus,
    TraceEvent,
    WorkflowCheckpoint,
    WorkflowConditionId,
    WorkflowConditionKind,
    WorkflowConditionRecord,
    WorkflowConfigSource,
    WorkflowConformanceManifest,
    WorkflowPause,
    WorkflowRunSummary,
    WorkflowStepRecord,
    WorkflowStepStatus,
    SourceSnapshotIdentity,
    ObservedModelIdentity,
)
from docspectra_capstone.contracts.workflow import CANONICAL_CONDITION_ORDER
from docspectra_capstone.execution import (
    InferenceRuntimeError,
    build_execution_manifest,
    load_model_policy,
    load_personal_profile,
    run_personal_inference,
    observe_and_verify_ollama_identity,
    verify_ollama_block_closeout,
)
from docspectra_capstone.authoring import (
    PersonalOllamaAuthorEditor,
    load_authoring_policy,
)
from docspectra_capstone.contracts.execution import (
    DataClassification,
    InferenceBackendId,
    InferenceRequest,
    ModelPolicyConfig,
    StructuredOutputObjectSchema,
    StructuredOutputStringProperty,
)
from docspectra_capstone.contracts.metrics import StructuralCondition
from docspectra_capstone.governance import apply_revision
from docspectra_capstone.contracts.core import CorpusSnapshot, V2_ACTION_SPACES
from docspectra_capstone.observability.trigger_repair import TRIGGER_REPAIR_FILE, observe_trigger_repair
from docspectra_capstone.ingestion import (
    ingest_markdown,
    materialize_source_snapshot,
    verify_materialized_source,
)
from docspectra_capstone.lanes import run_lane
from docspectra_capstone.frontier_direct import (
    FrontierDirectAdapter,
    FrontierDirectError,
    load_frontier_direct_policy,
    run_frontier_direct,
)
from docspectra_capstone.metrics import run_metrics
from docspectra_capstone.observability import finalize_observability, load_budget_policy
from docspectra_capstone.rules import run_rules
from docspectra_capstone.selection_control import SelectionControl, SelectionControlV2
from docspectra_capstone.link_policy import (
    LinkPairPlan,
    LinkPolicy,
    build_link_pair_plan,
    ingested_page_paths,
    load_graph_snapshot,
    read_documents,
)
from docspectra_capstone.oracle_support import OracleSupportTargets
from docspectra_capstone.selection import run_selection
from docspectra_capstone.selection.lightweight_density import POLICY as DENSITY_POLICY, DensitySource
from docspectra_capstone.leakage import (
    RoleLeakageError,
    validate_no_evaluation_leakage,
    validate_role_artifact,
)
from docspectra_capstone.source_git import compile_candidate_source_dag
from docspectra_capstone.representation import (
    RepresentationError,
    load_portable_yaml,
    sha256_portable_file,
)
from docspectra_capstone.call_provenance import compile_condition_call_set
from docspectra_capstone.contracts import (
    ConditionCallSemantics,
    ConditionCallSetManifest,
    LaneRevisionPlan,
)
from docspectra_capstone.source_governance import RepositorySource

_CONFORMANCE_OUTPUT_SCHEMA = StructuredOutputObjectSchema(
    properties={
        "status": StructuredOutputStringProperty(enum=["ok"]),
    },
    required=["status"],
)


class WorkflowError(RuntimeError):
    """Raised when the S012 orchestration contract fails closed."""


@dataclass(frozen=True)
class LoadedWorkflowConfig:
    source: WorkflowConfigSource
    config_path: Path
    config_hash: str

    def resolve(self, value: str) -> Path:
        return (self.config_path.parent / value).resolve()


@dataclass(frozen=True)
class WorkflowRunResult:
    output_dir: Path
    manifest: WorkflowConformanceManifest | None = None
    pause: WorkflowPause | None = None


_GUIDED = {
    WorkflowConditionId.LIGHTWEIGHT_ONLY: ("lightweight", None),
    WorkflowConditionId.STRUCTURAL_FULL: ("structural", "structural_full"),
    WorkflowConditionId.SPECIFICITY_ONLY: ("specificity", None),
    WorkflowConditionId.COMBINED: ("combined", "structural_full"),
    WorkflowConditionId.STRUCTURAL_TOPOLOGY_ONLY: (
        "structural",
        "structural_topology_only",
    ),
    # S051: the EXP-5 conditions run on the full metric stage (the S051 metric
    # config enables docstyle and the link diagnosis there).
    WorkflowConditionId.DOCSTYLE_ONLY: ("docstyle", None),
    WorkflowConditionId.STRUCTURAL_ONLY: ("structural", "structural_full"),
}
_CONTROL = {
    WorkflowConditionId.BASELINE,
}
_FORBIDDEN_AUTHORING_KEYS = (
    "audit_label",
    "evaluation_outcome",
    "gold_answer",
    "held_out",
    "heldout",
    "query_id",
    "query_text",
    "question_text",
    "retrieval_outcome",
    "retrieval_score",
    "retrieved_context",
    "support_mapping",
    "support_membership",
)
_AUTHORING_FILES = (
    "research_findings.jsonl",
    "evidence_index.jsonl",
    "patch_proposals.jsonl",
    "editor_decisions.jsonl",
    "revision_responses.jsonl",
    "negotiation_outcomes.jsonl",
    "merge_decisions.jsonl",
    "supervisor_decisions.jsonl",
    "patch_provenance.jsonl",
    "revision_plan.json",
    "frontier_direct_author_request.json",
    # S050: the v2 proposal rows are scanned like every authoring artifact.
    "refinement_proposals.v2.jsonl",
)


def _editorial_policy_globs(config: Any) -> list[str] | None:
    """S050: the ``editorial_policy_globs`` list of the workflow metadata, or None."""
    value = config.metadata.get("editorial_policy_globs")
    if value is None:
        return None
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item.strip() for item in value):
        raise WorkflowError("workflow metadata editorial_policy_globs must be a non-empty list of strings")
    return list(value)
_WORKFLOW_STEPS = {
    "prepare_source",
    "ingestion",
    "metrics_full",
    "rules_full",
    "selection_full",
    "metrics_topology_only",
    "rules_topology_only",
    "selection_topology_only",
    "local_inference",
    "condition.baseline",
    "lane.frontier_direct",
    "governance.frontier_direct",
    "observability.frontier_direct",
    "authoring_isolation_scan",
    "finalize_workflow",
    *{
        f"{stage}.{condition.value}"
        for condition in _GUIDED
        for stage in ("lane", "governance", "trigger_repair", "observability")
    },
}


def load_workflow_config(path: str | Path) -> LoadedWorkflowConfig:
    config_path = Path(path).resolve()
    try:
        payload = load_portable_yaml(config_path)
        source = WorkflowConfigSource.model_validate(payload, strict=False)
    except (OSError, ValueError, yaml.YAMLError, RepresentationError) as error:
        raise WorkflowError(f"invalid workflow configuration: {error}") from error
    return LoadedWorkflowConfig(
        source=source,
        config_path=config_path,
        config_hash=sha256_json(source),
    )


def _git(repo: Path, *arguments: str, env: dict[str, str] | None = None) -> str:
    try:
        completed = subprocess.run(
            [verification_git_executable(), "-C", str(repo), *arguments],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        detail = (
            error.stderr.strip()
            if isinstance(error, subprocess.CalledProcessError) and error.stderr
            else str(error)
        )
        raise WorkflowError(f"git {' '.join(arguments)} failed: {detail}") from error
    return completed.stdout.strip()


def _directory_hash(path: Path) -> str:
    if not path.is_dir():
        raise WorkflowError(f"required step output directory is missing: {path}")
    return sha256_json(directory_inventory(path))


def _file_hash(path: Path) -> str:
    if not path.is_file():
        raise WorkflowError(f"required step output file is missing: {path}")
    return sha256_file(path)


def _write_checkpoint(path: Path, checkpoint: WorkflowCheckpoint) -> None:
    payload = checkpoint.model_dump(
        mode="json",
        exclude={"manifest_hash", "metadata"},
    )
    finalized = checkpoint.model_copy(
        update={"manifest_hash": sha256_json(payload)}
    )
    write_json(path, finalized)


def _step_record(**values: Any) -> WorkflowStepRecord:
    provisional = WorkflowStepRecord.model_construct(
        **values,
        record_hash=None,
        metadata={},
    )
    record_hash = sha256_json(
        provisional.model_dump(
            mode="json",
            exclude={"record_hash", "metadata"},
        )
    )
    return WorkflowStepRecord(**values, record_hash=record_hash)


class _Runner:
    def __init__(
        self,
        *,
        output: Path,
        config: LoadedWorkflowConfig,
        effective_hash: str,
        stop_after: str | None,
        failure_injector: Callable[[str], None] | None,
    ) -> None:
        self.output = output
        self.config = config
        self.stop_after = stop_after
        self.failure_injector = failure_injector
        self.checkpoint_path = output / "workflow_checkpoint.json"
        if self.checkpoint_path.is_file():
            self.checkpoint = read_json(
                self.checkpoint_path, WorkflowCheckpoint
            )
            if self.checkpoint.config_hash != effective_hash:
                raise WorkflowError(
                    "output directory belongs to a conflicting workflow input"
                )
            if (
                self.checkpoint.run_id != config.source.run_id
                or self.checkpoint.workflow_id != config.source.workflow_id
            ):
                raise WorkflowError("checkpoint identity does not match configuration")
        else:
            if output.exists() and any(output.iterdir()):
                raise WorkflowError(
                    "non-empty output directory has no workflow checkpoint"
                )
            output.mkdir(parents=True, exist_ok=True)
            self.checkpoint = WorkflowCheckpoint(
                run_id=config.source.run_id,
                workflow_id=config.source.workflow_id,
                config_hash=effective_hash,
                steps=[],
                created_at=config.source.created_at,
            )
            _write_checkpoint(self.checkpoint_path, self.checkpoint)

    @property
    def completed(self) -> dict[str, WorkflowStepRecord]:
        return {item.step_name: item for item in self.checkpoint.steps}

    def inject(self, point: str) -> None:
        if self.failure_injector is not None:
            self.failure_injector(point)

    def _replace_step(self, record: WorkflowStepRecord) -> None:
        steps = [
            record if item.step_name == record.step_name else item
            for item in self.checkpoint.steps
        ]
        if all(item.step_name != record.step_name for item in self.checkpoint.steps):
            steps.append(record)
        self.checkpoint = self.checkpoint.model_copy(update={"steps": steps})
        _write_checkpoint(self.checkpoint_path, self.checkpoint)

    def step(
        self,
        *,
        name: str,
        input_payload: dict[str, Any],
        action: Callable[[], dict[str, str]],
        verify: Callable[[], dict[str, str]],
        condition_id: WorkflowConditionId | None = None,
    ) -> bool:
        input_hash = sha256_json(input_payload)
        prior = self.completed.get(name)
        if prior is not None:
            if prior.input_hash != input_hash:
                raise WorkflowError(f"conflicting duplicate step input: {name}")
            if prior.status is WorkflowStepStatus.COMPLETED:
                current = verify()
                if current != prior.output_hashes:
                    raise WorkflowError(f"completed step output changed: {name}")
                return self.stop_after == name
            if prior.status in {
                WorkflowStepStatus.FAILED,
                WorkflowStepStatus.INCOMPLETE,
            }:
                raise WorkflowError(
                    f"workflow step is terminal {prior.status.value}: {name}: "
                    f"{prior.failure_reason}"
                )
            if prior.status is WorkflowStepStatus.IN_PROGRESS:
                try:
                    adopted_hashes = verify()
                except Exception as error:
                    incomplete = _step_record(
                        **prior.model_dump(
                            exclude={
                                "record_hash",
                                "metadata",
                                "status",
                                "failure_stage",
                                "failure_reason",
                                "resume_decision",
                                "output_hashes",
                            }
                        ),
                        output_hashes={},
                        status=WorkflowStepStatus.INCOMPLETE,
                        failure_stage="resume_reconciliation",
                        failure_reason=f"{type(error).__name__}: {error}",
                        resume_decision="refuse_partial_output",
                    )
                    self._replace_step(incomplete)
                    raise WorkflowError(
                        f"in-progress step could not be reconciled: {name}: {error}"
                    ) from error
                completed = _step_record(
                    **prior.model_dump(
                        exclude={
                            "record_hash",
                            "metadata",
                            "status",
                            "failure_stage",
                            "failure_reason",
                            "resume_decision",
                            "output_hashes",
                        }
                    ),
                    output_hashes=adopted_hashes,
                    status=WorkflowStepStatus.COMPLETED,
                    failure_stage=None,
                    failure_reason=None,
                    resume_decision="adopt_complete_matching_output",
                )
                self._replace_step(completed)
                return self.stop_after == name
        in_progress = _step_record(
            step_id=stable_id(
                "workflow_step",
                {
                    "run_id": self.config.source.run_id,
                    "step_name": name,
                    "input_hash": input_hash,
                },
            ),
            step_name=name,
            condition_id=condition_id,
            input_hash=input_hash,
            output_hashes={},
            status=WorkflowStepStatus.IN_PROGRESS,
            attempt_number=1,
            created_at=self.config.source.created_at,
            failure_stage=None,
            failure_reason=None,
            resume_decision="new_execution",
        )
        self._replace_step(in_progress)
        try:
            self.inject(f"workflow.after_reservation:{name}")
            output_hashes = action()
            self.inject(f"workflow.after_action:{name}")
            if output_hashes != verify():
                raise WorkflowError(f"step output verification failed: {name}")
            completed = _step_record(
                **in_progress.model_dump(
                    exclude={
                        "record_hash",
                        "metadata",
                        "status",
                        "output_hashes",
                        "resume_decision",
                    }
                ),
                output_hashes=output_hashes,
                status=WorkflowStepStatus.COMPLETED,
                resume_decision="new_execution",
            )
            self.inject(f"workflow.before_checkpoint:{name}")
            self._replace_step(completed)
        except Exception as error:
            failed = _step_record(
                **in_progress.model_dump(
                    exclude={
                        "record_hash",
                        "metadata",
                        "status",
                        "failure_stage",
                        "failure_reason",
                        "resume_decision",
                    }
                ),
                status=WorkflowStepStatus.FAILED,
                failure_stage=name,
                failure_reason=f"{type(error).__name__}: {error}",
                resume_decision="terminal_failure_no_rerun",
            )
            try:
                self._replace_step(failed)
            except Exception:
                pass
            raise
        return self.stop_after == name

    def pause(self) -> WorkflowRunResult:
        return WorkflowRunResult(
            output_dir=self.output,
            pause=WorkflowPause(
                run_id=self.config.source.run_id,
                completed_steps=[
                    item.step_name
                    for item in self.checkpoint.steps
                    if item.status is WorkflowStepStatus.COMPLETED
                ],
                next_step=None,
                metadata={"explicit_stop_after": self.stop_after or ""},
            ),
        )


def _prepare_fixture(
    fixture: Path,
    source: Path,
    *,
    created_at: Any,
) -> dict[str, str]:
    if not fixture.is_dir():
        raise WorkflowError(f"source fixture is missing: {fixture}")
    if source.exists():
        raise WorkflowError(f"prepared source already exists: {source}")
    shutil.copytree(fixture, source)
    try:
        subprocess.run(
            [verification_git_executable(), "init", "-q", "-b", "main", str(source)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise WorkflowError(f"could not initialize fixture repository: {error}") from error
    files = sorted(
        path.relative_to(source).as_posix()
        for path in source.rglob("*")
        if path.is_file() and ".git" not in path.parts
    )
    _git(source, "-c", "core.autocrlf=false", "add", "--", *files)
    timestamp = created_at.isoformat()
    commit_env = os.environ.copy()
    commit_env.update(
        {
            "GIT_AUTHOR_NAME": "DocSpectra Fixture",
            "GIT_AUTHOR_EMAIL": "docspectra-fixture@example.invalid",
            "GIT_COMMITTER_NAME": "DocSpectra Fixture",
            "GIT_COMMITTER_EMAIL": "docspectra-fixture@example.invalid",
            "GIT_AUTHOR_DATE": timestamp,
            "GIT_COMMITTER_DATE": timestamp,
        }
    )
    _git(
        source,
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "Create S012 development-only fixture",
        env=commit_env,
    )
    _git(
        source,
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-q",
        "-m",
        "Bind translated S012 development-only fixture",
        env=commit_env,
    )
    return {
        "source_commit": _git(source, "rev-parse", "HEAD"),
        "source_tree": _git(source, "rev-parse", "HEAD^{tree}"),
    }


def _prepare_local_repository(
    repository: Path,
    source: Path,
    *,
    expected_commit: str,
    docs_root: str,
    source_subtree: str,
    created_at: Any,
    identity_path: Path,
) -> dict[str, str]:
    if not repository.is_dir():
        raise WorkflowError(f"local source repository is missing: {repository}")
    if source.exists():
        raise WorkflowError(f"prepared source already exists: {source}")
    observed = _git(repository, "rev-parse", "HEAD")
    if observed != expected_commit:
        raise WorkflowError(
            f"local source commit mismatch: expected {expected_commit}, observed {observed}"
        )
    if _git(repository, "status", "--porcelain"):
        raise WorkflowError("local source repository must be clean")
    if docs_root not in {"", "."}:
        raise WorkflowError(
            "content-addressed local source reconstruction requires docs_root='.'"
        )
    try:
        identity = materialize_source_snapshot(
            source_repository=repository,
            destination_repository=source,
            expected_commit=expected_commit,
            source_subtree=source_subtree,
            identity_path=identity_path,
            captured_at=created_at,
        )
    except ValueError as error:
        raise WorkflowError(str(error)) from error
    return {
        "source_commit": _git(source, "rev-parse", "HEAD"),
        "source_tree": _git(source, "rev-parse", "HEAD^{tree}"),
        "source_identity": identity.manifest_hash,
        "upstream_tree": identity.upstream_tree,
        "translated_tree": identity.translated_tree,
    }


def _verify_source(
    source: Path, identity_path: Path | None = None
) -> dict[str, str]:
    if _git(source, "status", "--porcelain"):
        raise WorkflowError("prepared S012 source repository is not clean")
    result = {
        "source_commit": _git(source, "rev-parse", "HEAD"),
        "source_tree": _git(source, "rev-parse", "HEAD^{tree}"),
    }
    if identity_path is not None:
        identity = read_json(identity_path, SourceSnapshotIdentity)
        try:
            verify_materialized_source(source, identity)
        except ValueError as error:
            raise WorkflowError(str(error)) from error
        result.update(
            {
                "source_identity": identity.manifest_hash,
                "upstream_tree": identity.upstream_tree,
                "translated_tree": identity.translated_tree,
            }
        )
    return result


def _stage_hash(directory: Path) -> dict[str, str]:
    return {"artifact_inventory": _directory_hash(directory)}


def _condition_paths(output: Path, condition: WorkflowConditionId) -> dict[str, Path]:
    root = output / "conditions" / condition.value
    return {
        "root": root,
        "lane": root / "lane",
        "rules": root / "rules",
        "selection": root / "selection",
        "governance": root / "governance",
        "trigger_repair": root / "trigger_repair",
        "observability": root / "observability",
        "manifests": root / "manifests",
        "worktree": root / "candidate-worktree",
        "status": root / "condition_status.json",
    }


def _condition_admitted_observed_identity(
    lane_dir: Path,
    policy: ModelPolicyConfig,
) -> ObservedModelIdentity:
    """Resolve admitted identity only from completed condition call artifacts."""

    call_set_path = lane_dir / "condition_call_set_manifest.json"
    if not call_set_path.is_file():
        raise WorkflowError("Ollama condition is missing its exact call set")
    call_set = read_json(call_set_path, ConditionCallSetManifest)
    model_calls = lane_dir / "model_calls"
    manifests = sorted(model_calls.glob("*/execution_manifest.json"))
    zero_completed = call_set.completed_count == 0 and not manifests
    if zero_completed:
        # S051a: a condition with zero completed calls (every candidate
        # terminal at preparation or rejected) admits the identity its
        # retired author calls and semantic calls observed; with no call of
        # any kind it observes the block's identity now -- the block closeout
        # re-observes and refuses a replacement either way.
        manifests = sorted(
            [*(lane_dir / "rejected_model_calls").glob("*/execution_manifest.json"),
             *(lane_dir / "semantic_calls").glob("*/execution_manifest.json")]
        )
        if not manifests:
            try:
                _declared, observed_now = observe_and_verify_ollama_identity(policy)
            except InferenceRuntimeError as error:
                raise WorkflowError(str(error)) from error
            return observed_now
    if not manifests:
        raise WorkflowError(
            "Ollama condition is missing admitted observed identity artifacts"
        )
    observed: list[ObservedModelIdentity] = []
    for manifest_path in manifests:
        manifest = read_json(manifest_path, ExecutionManifest)
        if (
            manifest.inference_policy_id != policy.policy_id
            or manifest.inference_parameters.get("backend")
            != InferenceBackendId.OLLAMA.value
        ):
            raise WorkflowError(
                "condition model-call execution manifest differs from workflow policy"
            )
        if (
            manifest.observed_model_identity is None
            or manifest.observed_model_identity_post is None
        ):
            raise WorkflowError(
                "condition model call lacks observed pre/post identity"
            )
        if (
            manifest.observed_model_identity.identity_hash
            != manifest.observed_model_identity_post.identity_hash
        ):
            raise WorkflowError(
                "condition model identity was replaced during a call"
            )
        observed.append(manifest.observed_model_identity)
    identity_hashes = {item.identity_hash for item in observed}
    digests = {item.model_digest for item in observed}
    if len(identity_hashes) != 1 or len(digests) != 1:
        raise WorkflowError(
            "condition model calls do not share one admitted observed identity"
        )
    if not zero_completed and (
        call_set.observed_model_identity_hash not in identity_hashes
        or call_set.observed_model_digest not in digests
        or call_set.completed_count != len(manifests)
    ):
        raise WorkflowError(
            "condition call set does not match admitted observed identity"
        )
    return observed[0]


def _control_branch(
    *,
    condition: WorkflowConditionId,
    source: Path,
    paths: dict[str, Path],
    run_id: str,
    workflow_id: str,
    seed: int,
    corpus_id: str,
    source_identity: SourceSnapshotIdentity | None,
    created_at: Any,
) -> dict[str, str]:
    root = paths["root"]
    artifacts = root / "control"
    worktree = paths["worktree"]
    if root.exists():
        raise WorkflowError(f"control condition output already exists: {root}")
    branch = f"candidate/docs-refinement-{run_id}-{condition.value}"
    source_commit = _git(source, "rev-parse", "HEAD")
    _git(source, "worktree", "add", "-b", branch, str(worktree), source_commit)
    candidate_commit = _git(worktree, "rev-parse", "HEAD")
    candidate_tree = _git(worktree, "rev-parse", "HEAD^{tree}")
    source_proof: dict[str, Any] = {}
    if source_identity is not None:
        candidate_identity = stable_id(
            "candidate",
            {
                "run_id": f"{run_id}-{condition.value}",
                "source_identity_id": source_identity.source_identity_id,
                "candidate_commit": candidate_commit,
                "candidate_tree": candidate_tree,
            },
        )
        candidate_dag = compile_candidate_source_dag(
            source_identity,
            condition_execution_id=f"{run_id}-{condition.value}",
            candidate_identity=candidate_identity,
            candidate_commit=candidate_commit,
            candidate_tree=candidate_tree,
            candidate_parent_commit=source_commit,
        )
        source_proof = {
            "source_identity_id": source_identity.source_identity_id,
            "source_identity_manifest_hash": source_identity.manifest_hash,
            "source_git_dag_manifest_hash": (
                source_identity.source_git_dag_manifest_hash
            ),
            "prepared_baseline_commit": source_commit,
            "prepared_baseline_tree": candidate_tree,
            "candidate_parent_commit": source_commit,
            "candidate_identity": candidate_identity,
            "candidate_identity_dag": candidate_dag.model_dump(mode="json"),
            "candidate_identity_dag_manifest_hash": candidate_dag.manifest_hash,
        }
    plan_identity = {
        "run_id": run_id,
        "condition_id": condition.value,
        "source_commit": source_commit,
        "candidate_branch": branch,
        "patch_ids": [],
    }
    plan_hash = sha256_json(plan_identity)
    plan = RevisionPlanArtifact(
        revision_plan_id=stable_id("revision_plan", plan_identity),
        corpus_id=corpus_id,
        source_commit=source_commit,
        candidate_branch=branch,
        merge_decision_id=stable_id("merge_decision", plan_identity),
        supervisor_decision_ids=[],
        accepted_patch_ids=[],
        deferred_patch_ids=[],
        rejected_patch_ids=[],
        escalated_patch_ids=[],
        non_authorable_negotiation_ids=[],
        max_approved_patches=0,
        plan_hash=plan_hash,
        summary=(
            "Development-only no-change control branch. No authoring payload or "
            "evaluation artifact was opened."
        ),
        created_at=created_at,
        metadata={"condition_id": condition.value, "development_only": True},
    )
    merge = MergeDecisionArtifact(
        merge_decision_id=plan.merge_decision_id,
        corpus_id=corpus_id,
        source_commit=source_commit,
        input_patch_ids=[],
        priority_order=[],
        resolutions=[],
        merge_input_hash=sha256_json([]),
        requires_human_review=False,
        rationale="No patches are permitted in this S012 control condition.",
        created_at=created_at,
        metadata={"condition_id": condition.value},
    )
    manifest_payload = finalize_manifest(
        {
            "schema_version": "docspectra.candidate_branch_manifest.v1",
            "run_id": f"{run_id}-{condition.value}",
            "corpus_id": corpus_id,
            "source_commit": source_commit,
            **source_proof,
            "source_branch": "main",
            "candidate_branch": branch,
            "candidate_commit": candidate_commit,
            "candidate_tree": candidate_tree,
            "revision_plan_id": plan.revision_plan_id,
            "revision_plan_hash": plan.plan_hash,
            "applied_patch_ids": [],
            "condition_lanes": [],
            "created_at": created_at,
            "metadata": {
                "condition_id": condition.value,
                "development_only": True,
                "control_no_change": True,
            },
        }
    )
    manifest_with_defaults = CandidateBranchManifest.model_validate(
        manifest_payload
    )
    manifest = CandidateBranchManifest.model_validate(
        finalize_manifest(
            manifest_with_defaults.model_dump(
                mode="python", exclude={"manifest_hash"}
            )
        )
    )
    trace_id = stable_id(
        "trace", {"run_id": run_id, "condition_id": condition.value}
    )
    span_id = stable_id(
        "span", {"trace_id": trace_id, "name": "control_branch_creation"}
    )
    audit = AuditEvent(
        audit_event_id=stable_id(
            "audit_event",
            {"run_id": run_id, "condition_id": condition.value, "action": "control"},
        ),
        session_id=run_id,
        trace_id=trace_id,
        actor="workflow-conformance-v1",
        action="create_control_branch",
        resource=branch,
        result="completed",
        timestamp=created_at,
        metadata={"development_only": True, "condition_id": condition.value},
    )
    trace = TraceEvent(
        trace_event_id=stable_id("trace_event", {"span_id": span_id}),
        trace_id=trace_id,
        parent_span_id=None,
        span_id=span_id,
        name="control_branch_creation",
        event_type="span",
        started_at=created_at,
        ended_at=created_at,
        status=RunStatus.COMPLETED,
        attributes={"condition_id": condition.value, "patch_count": 0},
    )
    status = WorkflowConditionRecord(
        schema_version="docspectra.workflow_condition.v2",
        condition_id=condition,
        condition_kind=WorkflowConditionKind.CONTROL,
        run_id=f"{run_id}-{condition.value}",
        source_commit=source_commit,
        source_identity_id=manifest.source_identity_id,
        source_identity_manifest_hash=manifest.source_identity_manifest_hash,
        source_git_dag_manifest_hash=manifest.source_git_dag_manifest_hash,
        prepared_baseline_commit=manifest.prepared_baseline_commit,
        prepared_baseline_tree=manifest.prepared_baseline_tree,
        candidate_identity=manifest.candidate_identity,
        candidate_identity_dag_manifest_hash=(
            manifest.candidate_identity_dag_manifest_hash
        ),
        candidate_branch=branch,
        candidate_commit=candidate_commit,
        candidate_tree=candidate_tree,
        candidate_manifest_hash=manifest.manifest_hash,
        call_set_manifest_hash=compile_condition_call_set(
            lane_dir=None,
            output_path=root / "condition_call_set_manifest.json",
            experiment_id=workflow_id,
            block_id=run_id,
            seed=seed,
            condition_id=condition.value,
            condition_execution_id=f"{run_id}-{condition.value}",
            semantics=ConditionCallSemantics.BASELINE_NO_MODEL,
            eligible_candidate_ids=[],
        ).manifest_hash,
        applied_patch_count=0,
        artifact_root=f"conditions/{condition.value}",
        status=RunStatus.COMPLETED,
    )
    artifacts.mkdir(parents=True)
    write_jsonl(artifacts / "merge_decisions.jsonl", [merge])
    write_jsonl(artifacts / "supervisor_decisions.jsonl", [])
    write_json(artifacts / "revision_plan.json", plan)
    write_jsonl(artifacts / "patch_provenance.jsonl", [])
    write_json(artifacts / "candidate_branch_manifest.json", manifest)
    write_jsonl(artifacts / "audit_log.jsonl", [audit])
    write_jsonl(artifacts / "trace_events.jsonl", [trace])
    write_json(
        artifacts / "budget_summary.json",
        CostSummary(
            invocation_count=0,
            admitted_invocation_count=0,
            deferred_invocation_count=0,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            model_runtime_ms=0.0,
            estimated_cost_usd=0.0,
            budget_exhausted=False,
        ),
    )
    write_json(paths["status"], status)
    return {
        "artifact_inventory": _directory_hash(artifacts),
        "condition_status": _file_hash(paths["status"]),
        "candidate_commit": candidate_commit,
        "candidate_tree": candidate_tree,
    }


def _verify_control(
    source: Path,
    condition: WorkflowConditionId,
    paths: dict[str, Path],
) -> dict[str, str]:
    artifacts = paths["root"] / "control"
    manifest = read_json(
        artifacts / "candidate_branch_manifest.json", CandidateBranchManifest
    )
    validate_manifest_hash(manifest)
    if _git(source, "rev-parse", manifest.candidate_branch) != manifest.candidate_commit:
        raise WorkflowError(f"control branch moved: {condition.value}")
    return {
        "artifact_inventory": _directory_hash(artifacts),
        "condition_status": _file_hash(paths["status"]),
        "candidate_commit": manifest.candidate_commit,
        "candidate_tree": manifest.candidate_tree,
    }


def _walk_keys(value: Any, *, location: str, findings: list[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            if any(term in normalized for term in _FORBIDDEN_AUTHORING_KEYS):
                findings.append(f"{location}:{key}")
            _walk_keys(child, location=f"{location}.{key}", findings=findings)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk_keys(child, location=f"{location}[{index}]", findings=findings)


def scan_authoring_artifacts(
    condition_roots: list[Path],
    *,
    created_at: Any,
) -> AuthoringIsolationScan:
    scanned: list[str] = []
    findings: list[str] = []
    for root in condition_roots:
        for filename in _AUTHORING_FILES:
            for path in sorted(root.rglob(filename)):
                relative = path.as_posix()
                scanned.append(relative)
                try:
                    if path.suffix == ".jsonl":
                        values = [
                            json.loads(line)
                            for line in path.read_text(encoding="utf-8").splitlines()
                            if line.strip()
                        ]
                    else:
                        values = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    raise WorkflowError(
                        f"could not scan authoring artifact {path}: {error}"
                    ) from error
                if filename == "frontier_direct_author_request.json":
                    try:
                        validate_role_artifact(
                            "model_adapter",
                            "frontier_direct_request",
                            values,
                            location=relative,
                            validated_at=created_at,
                        )
                    except RoleLeakageError as error:
                        findings.append(str(error))
                    continue
                _walk_keys(values, location=relative, findings=findings)
                try:
                    validate_no_evaluation_leakage(values, location=relative)
                except RoleLeakageError as error:
                    findings.append(str(error))
    if findings:
        raise WorkflowError(
            "forbidden evaluation fields found in authoring artifacts: "
            + ", ".join(sorted(findings))
        )
    return AuthoringIsolationScan(
        scanned_files=sorted(scanned),
        forbidden_fields=[],
        passed=True,
        created_at=created_at,
    )


def _global_observability(
    *,
    checkpoint: WorkflowCheckpoint,
    config: WorkflowConfigSource,
    condition_records: list[WorkflowConditionRecord],
    inference_dir: Path,
    scan: AuthoringIsolationScan,
    output: Path,
    selected_condition: WorkflowConditionId | None = None,
    oracle_targets: OracleSupportTargets | None = None,
    link_policy: LinkPolicy | None = None,
    selection_control: SelectionControl | None = None,
) -> WorkflowConformanceManifest:
    inference_response = json.loads(
        (inference_dir / "inference_response.json").read_text(encoding="utf-8")
    )
    inference_manifest = json.loads(
        (inference_dir / "execution_manifest.json").read_text(encoding="utf-8")
    )
    guided_costs = [
        json.loads(
            (
                output
                / record.artifact_root
                / "observability"
                / "cost_summary.json"
            ).read_text(encoding="utf-8")
        )
        for record in condition_records
        if record.condition_kind is WorkflowConditionKind.GOVERNED
    ]
    input_tokens = sum(item["input_tokens"] for item in guided_costs) + int(
        inference_response["input_tokens"]
    )
    output_tokens = sum(item["output_tokens"] for item in guided_costs) + int(
        inference_response["output_tokens"]
    )
    total_tokens = input_tokens + output_tokens
    cost = CostSummary(
        invocation_count=sum(item["invocation_count"] for item in guided_costs) + 1,
        admitted_invocation_count=(
            sum(item["admitted_invocation_count"] for item in guided_costs) + 1
        ),
        deferred_invocation_count=sum(
            item["deferred_invocation_count"] for item in guided_costs
        ),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        model_runtime_ms=(
            sum(item["model_runtime_ms"] for item in guided_costs)
            + float(inference_response["latency_ms"])
        ),
        estimated_cost_usd=sum(
            item["estimated_cost_usd"] for item in guided_costs
        ),
        budget_exhausted=any(item["budget_exhausted"] for item in guided_costs),
    )
    summary = WorkflowRunSummary(
        run_id=config.run_id,
        workflow_id=config.workflow_id,
        development_only=True,
        status=RunStatus.COMPLETED,
        completed_conditions=(
            [selected_condition]
            if selected_condition is not None
            else CANONICAL_CONDITION_ORDER
        ),
        failed_conditions=[],
        completed_steps=[item.step_name for item in checkpoint.steps],
        local_inference_backend=str(
            inference_manifest["inference_parameters"]["backend"]
        ),
        local_inference_policy_id=str(inference_manifest["inference_policy_id"]),
        authoring_isolation_passed=scan.passed,
        total_applied_patches=sum(
            item.applied_patch_count for item in condition_records
        ),
        observed_model_identity_hashes={
            item.condition_id.value: item.observed_model_identity_hash
            for item in condition_records
            if item.observed_model_identity_hash is not None
        },
        selected_condition=selected_condition,
        created_at=config.created_at,
    )
    trace_id = stable_id("trace", {"run_id": config.run_id, "scope": "workflow"})
    run_span = stable_id("span", {"trace_id": trace_id, "name": "workflow"})
    traces = [
        TraceEvent(
            trace_event_id=stable_id(
                "trace_event", {"trace_id": trace_id, "step": "workflow"}
            ),
            trace_id=trace_id,
            parent_span_id=None,
            span_id=run_span,
            name="workflow",
            event_type="span",
            started_at=config.created_at,
            ended_at=config.created_at,
            status=RunStatus.COMPLETED,
            attributes={
                "development_only": True,
                "condition_count": len(condition_records),
            },
        )
    ]
    audits: list[AuditEvent] = []
    for step in checkpoint.steps:
        span_id = stable_id(
            "span", {"trace_id": trace_id, "step_id": step.step_id}
        )
        traces.append(
            TraceEvent(
                trace_event_id=stable_id(
                    "trace_event", {"trace_id": trace_id, "step_id": step.step_id}
                ),
                trace_id=trace_id,
                parent_span_id=run_span,
                span_id=span_id,
                name=step.step_name,
                event_type="span",
                started_at=config.created_at,
                ended_at=config.created_at,
                status=RunStatus.COMPLETED,
                attributes={
                    "condition_id": (
                        step.condition_id.value if step.condition_id else ""
                    ),
                    "input_hash": step.input_hash,
                },
            )
        )
        audits.append(
            AuditEvent(
                audit_event_id=stable_id(
                    "audit_event", {"run_id": config.run_id, "step_id": step.step_id}
                ),
                session_id=config.run_id,
                trace_id=trace_id,
                actor="workflow-conformance-v1",
                action=step.step_name,
                resource=(
                    step.condition_id.value if step.condition_id else config.workflow_id
                ),
                result="completed",
                timestamp=config.created_at,
                metadata={"input_hash": step.input_hash},
            )
        )
    try:
        validate_role_artifact(
            "logging",
            "audit_event",
            audits,
            location="workflow.audit_log",
            validated_at=config.created_at,
        )
        validate_role_artifact(
            "logging",
            "trace_event",
            traces,
            location="workflow.trace_events",
            validated_at=config.created_at,
        )
    except RoleLeakageError as error:
        raise WorkflowError(str(error)) from error
    write_jsonl(output / "audit_log.jsonl", audits)
    write_jsonl(output / "trace_events.jsonl", traces)
    write_json(output / "budget_summary.json", cost)
    write_json(output / "workflow_run_status.json", summary)
    output_hashes = {
        "audit_log.jsonl": _file_hash(output / "audit_log.jsonl"),
        "trace_events.jsonl": _file_hash(output / "trace_events.jsonl"),
        "budget_summary.json": _file_hash(output / "budget_summary.json"),
        "workflow_run_status.json": _file_hash(output / "workflow_run_status.json"),
        "authoring_isolation_scan.json": _file_hash(
            output / "authoring_isolation_scan.json"
        ),
    }
    if selected_condition is not None:
        output_hashes["selected_condition_receipt.json"] = _file_hash(
            output / "selected_condition_receipt.json"
        )
    inference_hashes = {
        path.name: sha256_file(path)
        for path in sorted(inference_dir.iterdir())
        if path.is_file()
    }
    snapshot = json.loads(
        (output / "stages" / "ingestion" / "corpus_snapshot.json").read_text(
            encoding="utf-8"
        )
    )
    workflow_source_proof = (
        {
            "source_identity_manifest_hash": snapshot.get(
                "source_identity_manifest_hash"
            ),
            "source_git_dag_manifest_hash": snapshot.get(
                "source_git_dag_manifest_hash"
            ),
            "upstream_source_commit": snapshot.get("upstream_source_commit"),
            "upstream_source_tree": snapshot.get("upstream_source_tree"),
            "translated_execution_commit": snapshot.get(
                "translated_execution_commit"
            ),
            "translated_execution_tree": snapshot.get(
                "translated_execution_tree"
            ),
        }
        if snapshot.get("source_git_dag_manifest_hash") is not None
        else {}
    )
    manifest_payload = finalize_manifest(
        {
            "schema_version": "docspectra.workflow_conformance_manifest.v1",
            "workflow_id": config.workflow_id,
            "workflow_version": config.workflow_version,
            "run_id": config.run_id,
            "development_only": True,
            "source_commit": condition_records[0].source_commit,
            "source_identity_id": snapshot.get("source_identity_id"),
            **workflow_source_proof,
            "upstream_commit": snapshot.get("upstream_commit"),
            "upstream_tree": snapshot.get("upstream_tree"),
            "translated_tree": snapshot.get("translated_tree"),
            "corpus_id": snapshot["corpus_id"],
            "corpus_snapshot_id": snapshot["snapshot_id"],
            "config_hash": checkpoint.config_hash,
            "selected_condition": selected_condition,
            "condition_records": condition_records,
            "inference_artifact_hashes": dict(sorted(inference_hashes.items())),
            "output_artifact_hashes": dict(sorted(output_hashes.items())),
            "run_status_hash": sha256_json(summary),
            "created_at": config.created_at,
            "metadata": {
                "evaluation_access": "none",
                "retrieval_arena": "not_run",
                **({"oracle_support_targets": oracle_targets.identity} if oracle_targets is not None else {}),
                **(link_policy.identity if link_policy is not None else {}),
                **(selection_control.identity if selection_control is not None else {}),
            },
        }
    )
    manifest = WorkflowConformanceManifest.model_validate(manifest_payload)
    write_json(output / "workflow_conformance_manifest.json", manifest)
    return manifest


def workflow_invocation_hash(*, loaded, selected_inference_policy: Path,
        allow_live_ollama: bool, source_input: RepositorySource | None,
        frontier_direct_policy, selected_condition: WorkflowConditionId | None,
        oracle_targets: OracleSupportTargets | None = None,
        link_policy: LinkPolicy | None = None,
        selection_control: SelectionControl | None = None,
        lightweight_density: bool = False) -> str:
    """Canonical invocation identity shared by execution and component admission.

    S037: the oracle targets' identity joins the payload only when given, so
    every non-oracle ``effective_hash`` is unchanged. S038: so does the link
    policy's; S023c: so does the selection control's.
    """
    return sha256_json(
        {
            **({"oracle_support_targets": oracle_targets.identity} if oracle_targets is not None else {}),
            **(link_policy.identity if link_policy is not None else {}),
            **(selection_control.identity if selection_control is not None else {}),
            **({"lightweight_selection": DENSITY_POLICY} if lightweight_density else {}),
            "config_hash": loaded.config_hash,
            "inference_policy_hash": sha256_file(selected_inference_policy),
            "allow_live_ollama": allow_live_ollama,
            "source_repo_path": (
                str(source_input.repository_path.value)
                if isinstance(source_input, RepositorySource)
                else None
            ),
            "expected_source_commit": (
                source_input.expected_commit.value
                if isinstance(source_input, RepositorySource)
                else None
            ),
            "frontier_direct_config_hash": (
                frontier_direct_policy.identity.config_hash
            ),
            "selected_condition": (
                selected_condition.value if selected_condition is not None else None
            ),
        }
    )


def run_workflow(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    selected_condition: WorkflowConditionId | None = None,
    inference_model_policy_path: str | Path | None = None,
    allow_live_ollama: bool = False,
    source_input: RepositorySource | None = None,
    stop_after: str | None = None,
    failure_injector: Callable[[str], None] | None = None,
    frontier_direct_adapter: FrontierDirectAdapter | None = None,
    oracle_targets: OracleSupportTargets | None = None,
    link_policy: LinkPolicy | None = None,
    selection_control: SelectionControl | None = None,
    lightweight_density: bool = False,
) -> WorkflowRunResult:
    """Run or resume the canonical S012 development-only conformance workflow.

    S023c: ``selection_control`` (the ``random_selection_control`` condition
    of EXP-2L only; refused beside the oracle targets or a link policy)
    hands both selection stages the seeded control rule that replaces the
    lightweight selection by a same-size sample of the lane's pool; it
    enters the invocation identity and the manifest label.

    S037: ``oracle_targets`` (the oracle ceiling arm only, passed by the
    direct lane when the experiment configuration carries the ``oracle``
    block) restricts both selection stages' candidate pool to the support
    target documents; it enters the invocation identity, the selection stage
    payloads and the manifest label. Without it every path is unchanged.

    S038: ``link_policy`` (EXP-4 only, passed by the direct lane when the
    configuration carries the ``link_policy`` block; refused together with
    ``oracle_targets``) builds the link pair plan from the prepared source
    and the ingestion graph and hands it to both selection stages, which
    replace the structural lane's candidates with the plan's pairs; it
    enters the invocation identity and the manifest label. Without it every
    path is unchanged.
    """

    if oracle_targets is not None and link_policy is not None:
        raise WorkflowError("link-policy-oracle-forbidden")
    if selection_control is not None and (oracle_targets is not None or link_policy is not None):
        raise WorkflowError("selection-control-arm-forbidden")
    if lightweight_density and (
        source_input is None or selected_condition != WorkflowConditionId.LIGHTWEIGHT_ONLY
        or any(value is not None for value in (oracle_targets, link_policy, selection_control))
    ):
        raise WorkflowError("lightweight-density-requires-pinned-lightweight-condition")
    loaded = load_workflow_config(config_path)
    config = loaded.source
    if selected_condition is not None and selected_condition not in config.conditions:
        raise WorkflowError("selected condition is absent from the full config")
    active_conditions = (
        [selected_condition]
        if selected_condition is not None
        else CANONICAL_CONDITION_ORDER
    )
    if stop_after is not None and stop_after not in _WORKFLOW_STEPS:
        raise WorkflowError(f"unknown stop-after step: {stop_after}")
    selected_inference_policy = (
        Path(inference_model_policy_path).resolve()
        if inference_model_policy_path is not None
        else loaded.resolve(config.inference_model_policy)
    )
    if not selected_inference_policy.is_file():
        raise WorkflowError(
            f"inference model policy is missing: {selected_inference_policy}"
        )
    workflow_policy_path = loaded.resolve(config.workflow_model_policy)
    workflow_policy = load_model_policy(workflow_policy_path)
    # S027: the workflow declares its refinement action space and the
    # authoring policy (shared by the governed lanes and the frontier lane)
    # must admit exactly that space; a drift between the two files is refused
    # before any condition runs.
    declared_action_space = load_authoring_policy(
        loaded.resolve(config.authoring_config)
    ).source.action_space
    if declared_action_space != config.action_space:
        raise WorkflowError(
            "workflow action_space must equal the authoring policy's: "
            f"{config.action_space} != {declared_action_space}"
        )
    # S050: the refinement policy factor is the action space of the bound
    # authoring policy; a v2 space (``link_repair_v2``, S051a ``docstyle_v1``)
    # adds the trigger_repair stage.
    refinement_v2 = declared_action_space in V2_ACTION_SPACES
    frontier_direct_policy_path = loaded.resolve(config.frontier_direct_config)
    frontier_direct_policy = load_frontier_direct_policy(
        frontier_direct_policy_path
    )
    paired_seed = config.metadata.get("paired_seed")
    if paired_seed is not None and (
        not isinstance(paired_seed, int)
        or isinstance(paired_seed, bool)
        or paired_seed != workflow_policy.seed
    ):
        raise WorkflowError(
            "workflow paired_seed must equal the configured model-policy seed"
        )
    effective_hash = workflow_invocation_hash(loaded=loaded,
        selected_inference_policy=selected_inference_policy, allow_live_ollama=allow_live_ollama,
        source_input=source_input, frontier_direct_policy=frontier_direct_policy,
        selected_condition=selected_condition, oracle_targets=oracle_targets, link_policy=link_policy,
        selection_control=selection_control, lightweight_density=lightweight_density)
    output = Path(output_dir).resolve()
    if selected_condition is not None and output.exists() and any(output.iterdir()):
        raise WorkflowError("selected-condition output root must be fresh and empty")
    runner = _Runner(
        output=output,
        config=loaded,
        effective_hash=effective_hash,
        stop_after=stop_after,
        failure_injector=failure_injector,
    )
    if selected_condition is not None:
        selection_receipt = {
            "schema_version": "docspectra.workflow_selected_condition_receipt.v1",
            "full_config_file_hash": sha256_file(loaded.config_path),
            "full_config_semantic_hash": loaded.config_hash,
            "full_config_conditions": [item.value for item in config.conditions],
            "selected_condition": selected_condition.value,
            "selected_condition_index": config.conditions.index(selected_condition),
            "selected_condition_semantic_hash": sha256_json(
                {
                    "full_config_semantic_hash": loaded.config_hash,
                    "condition": selected_condition.value,
                    "index": config.conditions.index(selected_condition),
                }
            ),
        }
        selection_receipt["receipt_hash"] = sha256_json(selection_receipt)
        write_json(output / "selected_condition_receipt.json", selection_receipt)
    fixture = loaded.resolve(config.source_fixture)
    repository_source: RepositorySource | None
    if isinstance(source_input, RepositorySource):
        repository_source = source_input
    elif source_input is None:
        repository_source = None
    else:
        assert_never(source_input)
    external_source = source_input is not None
    source = output / "source"
    source_identity_path = output / "source_identity.json"
    stages = output / "stages"
    ingestion = stages / "ingestion"
    metrics_full = stages / "metrics_full"
    rules_full = stages / "rules_full"
    selection_full = stages / "selection_full"
    metrics_topology = stages / "metrics_topology_only"
    rules_topology = stages / "rules_topology_only"
    selection_topology = stages / "selection_topology_only"
    inference_dir = output / "inference"

    prepare_source_action: Callable[[], dict[str, str]]
    if repository_source is not None:
        prepare_source_action = lambda: _prepare_local_repository(
            repository_source.repository_path.value,
            source,
            expected_commit=repository_source.expected_commit.value,
            docs_root=config.docs_root,
            source_subtree=str(
                config.metadata.get("source_docs_path", config.docs_root)
            ),
            created_at=config.created_at,
            identity_path=source_identity_path,
        )
    else:
        prepare_source_action = lambda: _prepare_fixture(
            fixture, source, created_at=config.created_at
        )

    if runner.step(
        name="prepare_source",
        input_payload=(
            {
                "source_repository": str(repository_source.repository_path.value),
                "expected_source_commit": repository_source.expected_commit.value,
            }
            if repository_source is not None
            else {
                "fixture_hash": sha256_json(directory_inventory(fixture)),
                "created_at": config.created_at.isoformat(),
            }
        ),
        action=prepare_source_action,
        verify=lambda: _verify_source(
            source,
            source_identity_path if external_source else None,
        ),
    ):
        return runner.pause()
    source_commit = _git(source, "rev-parse", "HEAD")
    source_identity = (
        read_json(source_identity_path, SourceSnapshotIdentity)
        if external_source
        else None
    )

    if runner.step(
        name="ingestion",
        input_payload={
            "source_commit": source_commit,
            "docs_root": config.docs_root,
        },
        action=lambda: (
            ingest_markdown(
                repo_path=source,
                docs_root=config.docs_root,
                output_dir=ingestion,
                corpus_id=(
                    source_identity.corpus_id
                    if source_identity is not None
                    else None
                ),
                created_at=config.created_at,
                source_identity=source_identity,
            )
            and _stage_hash(ingestion)
        ),
        verify=lambda: _stage_hash(ingestion),
    ):
        return runner.pause()

    def stage_call(
        *,
        name: str,
        target: Path,
        payload: dict[str, Any],
        call: Callable[[], Any],
    ) -> WorkflowRunResult | None:
        paused = runner.step(
            name=name,
            input_payload=payload,
            action=lambda: (call() and _stage_hash(target)),
            verify=lambda: _stage_hash(target),
        )
        return runner.pause() if paused else None

    oracle_payload = (
        {"oracle_support_targets": oracle_targets.identity}
        if oracle_targets is not None
        else {}
    )
    if link_policy is not None:
        oracle_payload = {**oracle_payload, **link_policy.identity}
    if selection_control is not None:
        oracle_payload = {**oracle_payload, **selection_control.identity}
    link_plan_cache: dict[str, LinkPairPlan] = {}

    def bound_control() -> SelectionControl | SelectionControlV2 | None:
        # S051: a v2 control samples the slot's own ingestion under the
        # experiment's rule catalog; both exist once the selection stage runs.
        if isinstance(selection_control, SelectionControlV2):
            return selection_control.bind(rule_catalog_path=loaded.resolve(config.rule_catalog), frame_source=ingestion)
        return selection_control

    def link_plan() -> LinkPairPlan | None:
        # S038: one plan per slot from the prepared source's ingested pages
        # and the full metrics stage's graph snapshot (both exist once the
        # metrics_full step has run); built lazily and shared by both
        # selection stages so the two records are byte-identical.
        if link_policy is None:
            return None
        if "plan" not in link_plan_cache:
            documents = read_documents(source, ingested_page_paths(ingestion))
            link_plan_cache["plan"] = build_link_pair_plan(
                documents, link_policy, load_graph_snapshot(metrics_full))
        return link_plan_cache["plan"]
    paused_result = stage_call(
        name="metrics_full",
        target=metrics_full,
        payload={
            "ingestion": _directory_hash(ingestion),
            "config": sha256_file(loaded.resolve(config.metric_config_full)),
        },
        call=lambda: run_metrics(
            input_dir=ingestion,
            output_dir=metrics_full,
            config_path=loaded.resolve(config.metric_config_full),
            created_at=config.created_at,
            # S051: the page source for the link diagnosis (read only when
            # the configuration names it).
            source_root=source,
        ),
    )
    if paused_result:
        return paused_result
    paused_result = stage_call(
        name="rules_full",
        target=rules_full,
        payload={
            "metrics": _directory_hash(metrics_full),
            "catalog": sha256_file(loaded.resolve(config.rule_catalog)),
        },
        call=lambda: run_rules(
            input_dir=metrics_full,
            output_dir=rules_full,
            catalog_path=loaded.resolve(config.rule_catalog),
            created_at=config.created_at,
        ),
    )
    if paused_result:
        return paused_result
    paused_result = stage_call(
        name="selection_full",
        target=selection_full,
        payload={
            "rules": _directory_hash(rules_full),
            "selection": sha256_file(loaded.resolve(config.selection_config)),
            **oracle_payload,
            **({"lightweight_selection": DENSITY_POLICY} if lightweight_density else {}),
        },
        call=lambda: run_selection(
            input_dir=rules_full,
            output_dir=selection_full,
            config_path=loaded.resolve(config.selection_config),
            created_at=config.created_at,
            oracle_targets=oracle_targets,
            link_plan=link_plan(),
            selection_control=bound_control(),
            density_source=DensitySource(
                source, read_json(ingestion / "corpus_snapshot.json", CorpusSnapshot),
            ) if lightweight_density else None,
        ),
    )
    if paused_result:
        return paused_result
    paused_result = stage_call(
        name="metrics_topology_only",
        target=metrics_topology,
        payload={
            "ingestion": _directory_hash(ingestion),
            "config": sha256_file(
                loaded.resolve(config.metric_config_topology_only)
            ),
        },
        call=lambda: run_metrics(
            input_dir=ingestion,
            output_dir=metrics_topology,
            config_path=loaded.resolve(config.metric_config_topology_only),
            created_at=config.created_at,
        ),
    )
    if paused_result:
        return paused_result
    paused_result = stage_call(
        name="rules_topology_only",
        target=rules_topology,
        payload={
            "metrics": _directory_hash(metrics_topology),
            "catalog": sha256_file(loaded.resolve(config.rule_catalog)),
        },
        call=lambda: run_rules(
            input_dir=metrics_topology,
            output_dir=rules_topology,
            catalog_path=loaded.resolve(config.rule_catalog),
            created_at=config.created_at,
        ),
    )
    if paused_result:
        return paused_result
    paused_result = stage_call(
        name="selection_topology_only",
        target=selection_topology,
        payload={
            "rules": _directory_hash(rules_topology),
            "selection": sha256_file(loaded.resolve(config.selection_config)),
            **oracle_payload,
        },
        call=lambda: run_selection(
            input_dir=rules_topology,
            output_dir=selection_topology,
            config_path=loaded.resolve(config.selection_config),
            created_at=config.created_at,
            oracle_targets=oracle_targets,
            link_plan=link_plan(),
            # S051a: the v2 control is bound to the full metric stage (the
            # EXP-5 conditions run there; the topology-only rules carry none
            # of its rule catalog's findings); the v1 control applies as before.
            selection_control=None if isinstance(selection_control, SelectionControlV2) else bound_control(),
        ),
    )
    if paused_result:
        return paused_result

    profile_path = loaded.resolve(config.personal_profile)
    inference_budget = loaded.resolve(config.inference_budget)
    inference_policy = load_model_policy(selected_inference_policy)
    inference_snapshot = json.loads(
        (ingestion / "corpus_snapshot.json").read_text(encoding="utf-8")
    )
    if inference_policy.backend is InferenceBackendId.CLOUD:
        raise WorkflowError("S012 canonical inference path cannot use cloud")
    if (
        inference_policy.backend is InferenceBackendId.OLLAMA
        and not allow_live_ollama
    ):
        raise WorkflowError("local Ollama requires explicit allow_live_ollama")
    if runner.step(
        name="local_inference",
        input_payload={
            "profile": sha256_file(profile_path),
            "policy": sha256_file(selected_inference_policy),
            "budget": sha256_file(inference_budget),
            "prompt_hash": sha256_json({"prompt": config.inference_prompt}),
            "allow_live_ollama": allow_live_ollama,
        },
        action=lambda: (
            run_personal_inference(
                profile=load_personal_profile(profile_path),
                policy=inference_policy,
                budget_policy_path=inference_budget,
                request=InferenceRequest(
                    request_id=f"{config.run_id}-local-conformance",
                    prompt=config.inference_prompt,
                    model_policy_id=inference_policy.policy_id,
                    estimated_input_tokens=config.inference_estimated_input_tokens,
                    max_output_tokens=config.inference_max_output_tokens,
                    data_classification=DataClassification.REPOSITORY_INTERNAL,
                    structured_output_schema=_CONFORMANCE_OUTPUT_SCHEMA,
                ),
                output_dir=inference_dir,
                allow_live_ollama=allow_live_ollama,
                run_allows_cloud=False,
                created_at=config.created_at,
                request_identity_context={
                    "source_identity_id": (
                        str(inference_snapshot.get("source_identity_id"))
                        if inference_snapshot.get("source_identity_id") is not None
                        else f"git_commit:{source_commit}"
                    ),
                    "corpus_id": str(inference_snapshot["corpus_id"]),
                    "condition_id": "workflow_conformance",
                    "candidate_id": "not_applicable",
                    "role": "conformance_probe",
                    "workflow_config_hash": effective_hash,
                },
                failure_injector=runner.inject,
            )
            and _stage_hash(inference_dir)
        ),
        verify=lambda: _stage_hash(inference_dir),
    ):
        return runner.pause()

    snapshot = json.loads(
        (ingestion / "corpus_snapshot.json").read_text(encoding="utf-8")
    )
    corpus_id = str(snapshot["corpus_id"])
    workflow_profile = load_personal_profile(profile_path)
    if (
        workflow_policy.backend is not InferenceBackendId.DETERMINISTIC_STUB
        and not allow_live_ollama
    ):
        raise WorkflowError("live governed lanes require explicit Ollama opt-in")

    for condition in active_conditions:
        paths = _condition_paths(output, condition)
        condition_run_id = f"{config.run_id}-{condition.value}"
        if condition in _CONTROL:
            if runner.step(
                name=f"condition.{condition.value}",
                condition_id=condition,
                input_payload={
                    "source_commit": source_commit,
                    "condition_id": condition.value,
                    "control": True,
                },
                action=lambda condition=condition, paths=paths: _control_branch(
                    condition=condition,
                    source=source,
                    paths=paths,
                    run_id=config.run_id,
                    workflow_id=config.workflow_id,
                    seed=workflow_policy.seed,
                    corpus_id=corpus_id,
                    source_identity=source_identity,
                    created_at=config.created_at,
                ),
                verify=lambda condition=condition, paths=paths: _verify_control(
                    source, condition, paths
                ),
            ):
                return runner.pause()
            continue
        if condition is WorkflowConditionId.FRONTIER_DIRECT:
            mode = "frontier_direct"
            structural_condition = None
            metrics = paths["rules"]
            rules = paths["rules"]
            selection = paths["selection"]
            lane_config = frontier_direct_policy_path
            direct_source_identity = (
                str(snapshot.get("source_identity_id"))
                if snapshot.get("source_identity_id") is not None
                else f"git_commit:{source_commit}"
            )
            def direct_hashes(paths: dict[str, Path]) -> dict[str, str]:
                return {
                    "rules": _directory_hash(paths["rules"]),
                    "selection": _directory_hash(paths["selection"]),
                    "lane": _directory_hash(paths["lane"]),
                }

            if runner.step(
                name="lane.frontier_direct",
                condition_id=condition,
                input_payload={
                    "source_commit": source_commit,
                    "source_identity": direct_source_identity,
                    "corpus_id": corpus_id,
                    "paired_seed": workflow_policy.seed,
                    "frontier_direct_config": (
                        frontier_direct_policy.identity.config_hash
                    ),
                    "combined_lane_config": sha256_file(
                        loaded.resolve(
                            config.lane_configs[WorkflowConditionId.COMBINED]
                        )
                    ),
                    "selection_config": sha256_file(
                        loaded.resolve(config.selection_config)
                    ),
                    "authoring_config": sha256_file(
                        loaded.resolve(config.authoring_config)
                    ),
                    "researcher_config": sha256_file(
                        loaded.resolve(config.researcher_config)
                    ),
                    "observability_budget": sha256_file(
                        loaded.resolve(config.observability_budget)
                    ),
                    "model_policy": sha256_file(workflow_policy_path),
                },
                action=lambda paths=paths, direct_source_identity=direct_source_identity: (
                    run_frontier_direct(
                        repo_path=source,
                        ingestion_dir=ingestion,
                        output_dir=paths["root"],
                        config_path=frontier_direct_policy_path,
                        combined_lane_config_path=loaded.resolve(
                            config.lane_configs[WorkflowConditionId.COMBINED]
                        ),
                        selection_config_path=loaded.resolve(
                            config.selection_config
                        ),
                        researcher_config_path=loaded.resolve(
                            config.researcher_config
                        ),
                        authoring_config_path=loaded.resolve(
                            config.authoring_config
                        ),
                        observability_budget_path=loaded.resolve(
                            config.observability_budget
                        ),
                        inference_budget_path=loaded.resolve(
                            config.inference_budget
                        ),
                        profile=workflow_profile,
                        model_policy=workflow_policy,
                        paired_seed=workflow_policy.seed,
                        max_approved_patches=config.max_approved_patches,
                        max_wall_seconds=float(
                            config.metadata.get(
                                "max_wall_seconds_per_condition", 2700.0
                            )
                        ),
                        source_identity=direct_source_identity,
                        allow_live_ollama=allow_live_ollama,
                        created_at=config.created_at,
                        adapter=frontier_direct_adapter,
                        experiment_id=config.workflow_id,
                        block_id=config.run_id,
                        condition_execution_id=(
                            f"{config.run_id}-frontier_direct"
                        ),
                    )
                    and direct_hashes(paths)
                ),
                verify=lambda paths=paths: direct_hashes(paths),
            ):
                return runner.pause()
        else:
            mode, structural_condition = _GUIDED[condition]
            selection = (
                selection_topology
                if condition is WorkflowConditionId.STRUCTURAL_TOPOLOGY_ONLY
                else selection_full
            )
            metrics = (
                metrics_topology
                if condition is WorkflowConditionId.STRUCTURAL_TOPOLOGY_ONLY
                else metrics_full
            )
            rules = (
                rules_topology
                if condition is WorkflowConditionId.STRUCTURAL_TOPOLOGY_ONLY
                else rules_full
            )
            lane_config = loaded.resolve(config.lane_configs[condition])
            author_adapter = None
            if workflow_policy.backend is InferenceBackendId.OLLAMA:
                if source_identity is not None:
                    if source_identity.translated_commit is None:
                        raise WorkflowError(
                            "Ollama authoring requires a translated source commit"
                        )
                    author_source_identity_id = source_identity.source_identity_id
                    author_upstream_commit = source_identity.upstream_commit
                    author_upstream_tree = source_identity.upstream_tree
                    author_translated_commit = source_identity.translated_commit
                    author_translated_tree = source_identity.translated_tree
                    author_corpus_id = source_identity.corpus_id
                else:
                    author_upstream_commit = _git(source, "rev-parse", "HEAD^")
                    author_upstream_tree = _git(
                        source,
                        "rev-parse",
                        f"{author_upstream_commit}^{{tree}}",
                    )
                    author_translated_commit = _git(source, "rev-parse", "HEAD")
                    author_translated_tree = _git(
                        source, "rev-parse", "HEAD^{tree}"
                    )
                    author_source_identity_id = stable_id(
                        "fixture_source_identity",
                        {
                            "upstream_commit": author_upstream_commit,
                            "upstream_tree": author_upstream_tree,
                            "translated_commit": author_translated_commit,
                            "translated_tree": author_translated_tree,
                        },
                    )
                    author_corpus_id = corpus_id
                # The guided-lane author budget is the condition's inference
                # budget policy plus the workflow's wall budget, so a lifted
                # change budget (S024) scales every cap from the tracked
                # configuration instead of module literals.
                author_budget = load_budget_policy(
                    loaded.resolve(config.inference_budget)
                )
                author_adapter = PersonalOllamaAuthorEditor(
                    load_authoring_policy(loaded.resolve(config.authoring_config)),
                    profile=workflow_profile,
                    model_policy=workflow_policy,
                    budget_policy_path=loaded.resolve(config.inference_budget),
                    output_root=paths["lane"] / "model_calls",
                    created_at=config.created_at,
                    max_input_tokens=author_budget.max_input_tokens,
                    max_output_tokens=author_budget.max_output_tokens,
                    max_total_tokens=author_budget.max_total_tokens,
                    max_model_runtime_seconds=author_budget.max_model_runtime_ms / 1000.0,
                    max_wall_seconds=float(
                        config.metadata.get(
                            "max_wall_seconds_per_condition", 2700.0
                        )
                    ),
                    call_context=AuthorCallContext(
                        experiment_id=config.workflow_id,
                        block_id=config.run_id,
                        seed=workflow_policy.seed,
                        condition_id=condition.value,
                        condition_execution_id=condition_run_id,
                        source_identity_id=author_source_identity_id,
                        upstream_source_commit=author_upstream_commit,
                        upstream_source_tree=author_upstream_tree,
                        translated_execution_commit=author_translated_commit,
                        translated_execution_tree=author_translated_tree,
                        corpus_id=author_corpus_id,
                    ),
                )
            if runner.step(
                name=f"lane.{condition.value}",
                condition_id=condition,
                input_payload={
                    "selection": _directory_hash(selection),
                    "lane_config": sha256_file(lane_config),
                    "source_commit": source_commit,
                },
                action=lambda mode=mode, selection=selection, paths=paths, lane_config=lane_config, author_adapter=author_adapter: (
                    run_lane(
                        mode=mode,
                        input_dir=selection,
                        output_dir=paths["lane"],
                        config_path=lane_config,
                        repo_path=source,
                        researcher_config_path=loaded.resolve(
                            config.researcher_config
                        ),
                        authoring_config_path=loaded.resolve(
                            config.authoring_config
                        ),
                        author_editor_adapter=author_adapter,
                        created_at=config.created_at,
                        failure_injector=runner.inject,
                        # S050: the corpus's editorial-policy paths (workflow
                        # metadata) and the baseline graph feed the v2 preparer.
                        editorial_policy_globs=_editorial_policy_globs(config),
                        ingestion_dir=ingestion,
                        preserve_selection_order=lightweight_density,
                    )
                    and _stage_hash(paths["lane"])
                ),
                verify=lambda paths=paths: _stage_hash(paths["lane"]),
            ):
                return runner.pause()

        call_set = None
        if workflow_policy.backend is InferenceBackendId.OLLAMA:
            if condition is WorkflowConditionId.FRONTIER_DIRECT:
                eligible_call_candidates = ["direct_task_bundle"]
                call_semantics = ConditionCallSemantics.FRONTIER_DIRECT
            else:
                lane_plan = read_json(
                    paths["lane"] / "lane_revision_plan.json",
                    LaneRevisionPlan,
                )
                eligible_call_candidates = lane_plan.candidate_ids_processed
                call_semantics = ConditionCallSemantics.GOVERNED_AUTHOR
            call_set = compile_condition_call_set(
                lane_dir=paths["lane"],
                output_path=paths["lane"] / "condition_call_set_manifest.json",
                experiment_id=config.workflow_id,
                block_id=config.run_id,
                seed=workflow_policy.seed,
                condition_id=condition.value,
                condition_execution_id=condition_run_id,
                semantics=call_semantics,
                eligible_candidate_ids=eligible_call_candidates,
            )

        def governance_hashes(paths: dict[str, Path]) -> dict[str, str]:
            manifest = read_json(
                paths["governance"] / "candidate_branch_manifest.json",
                CandidateBranchManifest,
            )
            validate_manifest_hash(manifest)
            if _git(source, "rev-parse", manifest.candidate_branch) != (
                manifest.candidate_commit
            ):
                raise WorkflowError(
                    f"candidate branch moved for {manifest.run_id}"
                )
            return {
                "artifact_inventory": _directory_hash(paths["governance"]),
                "candidate_commit": manifest.candidate_commit,
                "candidate_tree": manifest.candidate_tree,
            }

        if runner.step(
            name=f"governance.{condition.value}",
            condition_id=condition,
            input_payload={
                "lane": _directory_hash(paths["lane"]),
                "candidates": sha256_file(
                    selection / "improvement_candidates.jsonl"
                ),
                "max_approved_patches": config.max_approved_patches,
            },
            action=lambda paths=paths, selection=selection, condition_run_id=condition_run_id: (
                apply_revision(
                    input_dir=paths["lane"],
                    candidate_file=selection / "improvement_candidates.jsonl",
                    output_dir=paths["governance"],
                    repo_path=source,
                    candidate_worktree=paths["worktree"],
                    run_id=condition_run_id,
                    max_approved_patches=config.max_approved_patches,
                    source_identity=source_identity,
                    created_at=config.created_at,
                    failure_injector=runner.inject,
                )
                and governance_hashes(paths)
            ),
            verify=lambda paths=paths: governance_hashes(paths),
        ):
            return runner.pause()

        # S050: the ``trigger_repair`` stage -- after governance materialized
        # the candidate worktree, before the condition's observability is
        # finalized; under a v2 policy only (a v1 run writes nothing here).
        if refinement_v2 and condition is not WorkflowConditionId.FRONTIER_DIRECT:
            def trigger_hashes(paths: dict[str, Path]) -> dict[str, str]:
                return {"trigger_repair": _file_hash(paths["trigger_repair"] / TRIGGER_REPAIR_FILE)}

            if runner.step(
                name=f"trigger_repair.{condition.value}",
                condition_id=condition,
                input_payload={
                    "lane": _directory_hash(paths["lane"]),
                    "governance": _directory_hash(paths["governance"]),
                },
                action=lambda paths=paths: (
                    observe_trigger_repair(
                        lane_dir=paths["lane"],
                        governance_dir=paths["governance"],
                        baseline_root=source,
                        candidate_worktree=paths["worktree"],
                        output_dir=paths["trigger_repair"],
                    )
                    and trigger_hashes(paths)
                ) or trigger_hashes(paths),
                verify=lambda paths=paths: trigger_hashes(paths),
            ):
                return runner.pause()

        def finalize_condition(
            *,
            condition: WorkflowConditionId,
            paths: dict[str, Path],
            metrics: Path,
            rules: Path,
            selection: Path,
            mode: str,
            structural_condition: str | None,
            condition_run_id: str,
        ) -> dict[str, str]:
            paths["manifests"].mkdir(parents=True, exist_ok=True)
            experiment_path = paths["manifests"] / "experiment_manifest.json"
            execution_path = paths["manifests"] / "execution_manifest.json"
            if condition is WorkflowConditionId.FRONTIER_DIRECT:
                direct_match = json.loads(
                    (
                        paths["lane"] / "frontier_direct_match.json"
                    ).read_text(encoding="utf-8")
                )
                direct_scope = json.loads(
                    (
                        paths["selection"] / "frontier_direct_scope.json"
                    ).read_text(encoding="utf-8")
                )
                metric_catalog_version = "not_applicable_frontier_direct"
                rule_catalog_version = "not_applicable_frontier_direct"
                selection_policy_version = (
                    frontier_direct_policy.identity.scope_policy_hash
                )
                prompt_bundle_version = (
                    frontier_direct_policy.identity.task_hash
                )
                canonical_input_hashes = {
                    "corpus": str(snapshot["content_hash"]),
                    "frontier_direct_config": (
                        frontier_direct_policy.identity.config_hash
                    ),
                    "frontier_direct_match": str(
                        direct_match["manifest_hash"]
                    ),
                    "frontier_direct_scope": str(
                        direct_scope["manifest_hash"]
                    ),
                    "frontier_direct_task": (
                        frontier_direct_policy.identity.task_hash
                    ),
                }
            else:
                metric_catalog_version = sha256_portable_file(
                    loaded.resolve(config.metric_config_full)
                )
                rule_catalog_version = sha256_portable_file(
                    loaded.resolve(config.rule_catalog)
                )
                selection_policy_version = sha256_portable_file(
                    loaded.resolve(config.selection_config)
                )
                prompt_bundle_version = sha256_portable_file(
                    loaded.resolve(config.authoring_config)
                )
                canonical_input_hashes = {
                    "corpus": str(snapshot["content_hash"]),
                    "lane_config": sha256_portable_file(
                        loaded.resolve(config.lane_configs[condition])
                    ),
                }
            write_json(
                experiment_path,
                ExperimentManifest(
                    experiment_id=f"{config.workflow_id}-{condition.value}",
                    condition_id=condition.value,
                    corpus_snapshot_id=str(snapshot["snapshot_id"]),
                    source_git_commit=(
                        source_identity.upstream_commit
                        if source_identity is not None
                        else source_commit
                    ),
                    source_identity_id=snapshot.get("source_identity_id"),
                    source_identity_manifest_hash=snapshot.get(
                        "source_identity_manifest_hash"
                    ),
                    source_git_dag_manifest_hash=snapshot.get(
                        "source_git_dag_manifest_hash"
                    ),
                    upstream_source_commit=snapshot.get(
                        "upstream_source_commit"
                    ),
                    upstream_source_tree=snapshot.get("upstream_source_tree"),
                    translated_execution_commit=snapshot.get(
                        "translated_execution_commit"
                    )
                    if snapshot.get("source_git_dag_manifest_hash")
                    else None,
                    translated_execution_tree=snapshot.get(
                        "translated_execution_tree"
                    )
                    if snapshot.get("source_git_dag_manifest_hash")
                    else None,
                    prepared_baseline_commit=snapshot.get(
                        "prepared_baseline_commit"
                    ),
                    prepared_baseline_tree=snapshot.get(
                        "prepared_baseline_tree"
                    ),
                    upstream_tree=snapshot.get("upstream_tree"),
                    translated_tree=snapshot.get("translated_tree"),
                    corpus_id=str(snapshot["corpus_id"]),
                    schema_version="pre-s019c5-development-only-v1",
                    metric_catalog_version=metric_catalog_version,
                    rule_catalog_version=rule_catalog_version,
                    selection_policy_version=selection_policy_version,
                    workflow_protocol_version=config.workflow_version,
                    prompt_bundle_version=prompt_bundle_version,
                    evaluation_config_version="not_applicable_development_only",
                    question_set_id="not_applicable_development_only",
                    seed_policy={
                        "kind": "configured_model_policy",
                        "seed": workflow_policy.seed,
                    },
                    actual_seed=workflow_policy.seed,
                    numerical_equivalence_policy_version=(
                        "spectral_solver_policy_v1"
                    ),
                    canonical_input_hashes=canonical_input_hashes,
                ),
            )
            execution_id = stable_id(
                "execution",
                {
                    "run_id": condition_run_id,
                    "policy_id": workflow_policy.policy_id,
                },
            )
            declared_identity = None
            condition_observed_identity = None
            block_observed_identity = None
            if workflow_policy.backend is InferenceBackendId.OLLAMA:
                condition_observed_identity = (
                    _condition_admitted_observed_identity(
                        paths["lane"],
                        workflow_policy,
                    )
                )
                try:
                    declared_identity, block_observed_identity = (
                        verify_ollama_block_closeout(
                            workflow_policy,
                            condition_observed_identity,
                            observed_at=config.created_at,
                        )
                    )
                except InferenceRuntimeError as error:
                    raise WorkflowError(str(error)) from error
            write_json(
                execution_path,
                build_execution_manifest(
                    workflow_profile,
                    workflow_policy,
                    execution_id=execution_id,
                    declared_identity=declared_identity,
                    observed_identity=condition_observed_identity,
                    observed_identity_post=block_observed_identity,
                ),
            )
            result = finalize_observability(
                run_id=condition_run_id,
                ingestion_dir=ingestion,
                metrics_dir=metrics,
                rules_dir=rules,
                selection_dir=selection,
                lane_dir=paths["lane"],
                governance_dir=paths["governance"],
                experiment_manifest_path=experiment_path,
                execution_manifest_path=execution_path,
                budget_policy_path=loaded.resolve(config.observability_budget),
                output_dir=paths["observability"],
                created_at=config.created_at,
            )
            if result.status.status is not RunStatus.COMPLETED:
                raise WorkflowError(
                    f"condition observability is invalid: {condition.value}: "
                    + ", ".join(result.status.invalid_reasons)
                )
            trigger_path = paths["trigger_repair"] / TRIGGER_REPAIR_FILE
            if trigger_path.is_file():
                # S050: the trigger observations live under the slot's
                # observability/ (spec §9); they are copied in after the
                # observability manifest is written because finalization
                # requires an empty directory, and they feed no decision.
                shutil.copyfile(trigger_path, paths["observability"] / TRIGGER_REPAIR_FILE)
            branch = read_json(
                paths["governance"] / "candidate_branch_manifest.json",
                CandidateBranchManifest,
            )
            record = WorkflowConditionRecord(
                schema_version=(
                    "docspectra.workflow_condition.v2"
                    if call_set is not None
                    else "docspectra.workflow_condition.v1"
                ),
                condition_id=condition,
                condition_kind=WorkflowConditionKind.GOVERNED,
                run_id=condition_run_id,
                lane_mode=mode,
                structural_condition=(
                    StructuralCondition(structural_condition)
                    if structural_condition is not None
                    else None
                ),
                source_commit=branch.source_commit,
                source_identity_id=branch.source_identity_id,
                source_identity_manifest_hash=(
                    branch.source_identity_manifest_hash
                ),
                source_git_dag_manifest_hash=(
                    branch.source_git_dag_manifest_hash
                ),
                prepared_baseline_commit=branch.prepared_baseline_commit,
                prepared_baseline_tree=branch.prepared_baseline_tree,
                candidate_identity=branch.candidate_identity,
                candidate_identity_dag_manifest_hash=(
                    branch.candidate_identity_dag_manifest_hash
                ),
                candidate_branch=branch.candidate_branch,
                candidate_commit=branch.candidate_commit,
                candidate_tree=branch.candidate_tree,
                candidate_manifest_hash=branch.manifest_hash,
                observability_manifest_hash=result.manifest.manifest_hash,
                call_set_manifest_hash=(
                    call_set.manifest_hash if call_set is not None else None
                ),
                observed_model_identity_hash=(
                    condition_observed_identity.identity_hash
                    if condition_observed_identity is not None
                    else None
                ),
                observed_model_digest=(
                    condition_observed_identity.model_digest
                    if condition_observed_identity is not None
                    else None
                ),
                applied_patch_count=len(branch.applied_patch_ids),
                artifact_root=f"conditions/{condition.value}",
                status=RunStatus.COMPLETED,
            )
            write_json(paths["status"], record)
            return {
                "artifact_inventory": _directory_hash(paths["observability"]),
                "manifest_inventory": _directory_hash(paths["manifests"]),
                "condition_status": _file_hash(paths["status"]),
            }

        def verify_condition(paths: dict[str, Path]) -> dict[str, str]:
            record = read_json(paths["status"], WorkflowConditionRecord)
            if record.status is not RunStatus.COMPLETED:
                raise WorkflowError("condition status is not complete")
            return {
                "artifact_inventory": _directory_hash(paths["observability"]),
                "manifest_inventory": _directory_hash(paths["manifests"]),
                "condition_status": _file_hash(paths["status"]),
            }

        if runner.step(
            name=f"observability.{condition.value}",
            condition_id=condition,
            input_payload={
                "governance": _directory_hash(paths["governance"]),
                "workflow_policy": sha256_portable_file(workflow_policy_path),
                "observability_budget": sha256_portable_file(
                    loaded.resolve(config.observability_budget)
                ),
            },
            action=lambda condition=condition, paths=paths, metrics=metrics, rules=rules, selection=selection, mode=mode, structural_condition=structural_condition, condition_run_id=condition_run_id: finalize_condition(
                condition=condition,
                paths=paths,
                metrics=metrics,
                rules=rules,
                selection=selection,
                mode=mode,
                structural_condition=structural_condition,
                condition_run_id=condition_run_id,
            ),
            verify=lambda paths=paths: verify_condition(paths),
        ):
            return runner.pause()

    condition_roots = [_condition_paths(output, item)["root"] for item in active_conditions]
    scan_path = output / "authoring_isolation_scan.json"
    if runner.step(
        name="authoring_isolation_scan",
        input_payload={
            "condition_artifacts": {
                item.value: _directory_hash(_condition_paths(output, item)["root"])
                for item in active_conditions
            }
        },
        action=lambda: (
            write_json(
                scan_path,
                scan_authoring_artifacts(
                    condition_roots, created_at=config.created_at
                ),
            )
            or {"authoring_isolation_scan": _file_hash(scan_path)}
        ),
        verify=lambda: {"authoring_isolation_scan": _file_hash(scan_path)},
    ):
        return runner.pause()

    final_manifest_path = output / "workflow_conformance_manifest.json"

    def final_hashes() -> dict[str, str]:
        return {
            "workflow_manifest": _file_hash(final_manifest_path),
            "workflow_status": _file_hash(output / "workflow_run_status.json"),
            "budget_summary": _file_hash(output / "budget_summary.json"),
            "audit_log": _file_hash(output / "audit_log.jsonl"),
            "trace_events": _file_hash(output / "trace_events.jsonl"),
        }

    def finalize_run() -> dict[str, str]:
        records = [
            read_json(
                _condition_paths(output, item)["status"],
                WorkflowConditionRecord,
            )
            for item in active_conditions
        ]
        scan = read_json(scan_path, AuthoringIsolationScan)
        _global_observability(
            checkpoint=runner.checkpoint,
            config=config,
            condition_records=records,
            inference_dir=inference_dir,
            scan=scan,
            output=output,
            selected_condition=selected_condition,
            oracle_targets=oracle_targets,
            link_policy=link_policy,
            selection_control=selection_control,
        )
        return final_hashes()

    if runner.step(
        name="finalize_workflow",
        input_payload={
            "condition_statuses": {
                item.value: _file_hash(_condition_paths(output, item)["status"])
                for item in active_conditions
            },
            "inference": _directory_hash(inference_dir),
            "scan": _file_hash(scan_path),
        },
        action=finalize_run,
        verify=final_hashes,
    ):
        return runner.pause()
    manifest = read_json(final_manifest_path, WorkflowConformanceManifest)
    validate_manifest_hash(manifest)
    return WorkflowRunResult(output_dir=output, manifest=manifest)
from docspectra_capstone.git_subprocess import verification_git_executable
