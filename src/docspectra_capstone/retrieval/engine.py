"""Pinned process adapter for Retrieval Arena.

The adapter validates and invokes an external evaluator. It does not import or
reimplement Retrieval Arena scoring or retrieval behavior.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import yaml

from docspectra_capstone.artifacts import (
    canonical_json,
    directory_inventory,
    finalize_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    sha256_jsonl,
    stable_id,
    validate_manifest_hash,
    write_json,
    write_jsonl,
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
from docspectra_capstone.contracts.execution import ExecutionManifest
from docspectra_capstone.contracts.freeze import (
    BranchFreezeManifest,
    EvaluationRevealState,
    FreezeState,
)
from docspectra_capstone.contracts.isolation import (
    AUTHORING_ROLES,
    EvaluationIsolationRecord,
    SealedEvaluationManifest,
    SupportRecord,
)
from docspectra_capstone.contracts.retrieval import (
    DatasetPreparationManifest,
    DatasetPreparationRequest,
    GraphTransformationManifest,
    ReplayStatus,
    RetrievalArenaInvocationRequest,
    RetrievalAdapterPolicy,
    RetrievalComparison,
    RetrievalExperimentManifest,
    RetrievalMetricDelta,
    RetrievalReplayManifest,
    RetrievalRunnerOutput,
    SupportSurfaceManifest,
)
from docspectra_capstone.retrieval.frozen_binding import (
    FrozenBindingError,
    materialize_frozen_corpus,
    resolve_frozen_corpus_binding,
)

CIKM_COMPATIBILITY_COMMIT = "89c90f847bb61cf2a86f76b8d20865061becd0e9"
REPLAY_LINEAGE_COMMIT = "f67c53c44f90189f952b7886ec6de5ab3c96799c"
DECLARED_METRICS = (
    "distance_to_support",
    "evidence_coverage",
    "full_evidence_coverage",
    "lexical_f1",
    "minilm_cosine",
    "retrieval_failure_rate",
    "support_recall",
    "unsupported_answer_rate",
)


class RetrievalAdapterError(ValueError):
    """Raised when the evaluator boundary fails closed."""


@dataclass(frozen=True)
class PreparedDataset:
    output_dir: Path
    manifest: DatasetPreparationManifest


@dataclass(frozen=True)
class RetrievalAdapterResult:
    output_dir: Path
    run: RetrievalArenaRun
    replay_manifest: RetrievalReplayManifest


def _now(value: datetime | None) -> datetime:
    observed = value or datetime.now(UTC)
    if observed.tzinfo is None or observed.utcoffset() is None:
        raise RetrievalAdapterError("timestamps must be timezone-aware")
    return observed


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _read_gate(
    *,
    experiment_id: str,
    condition: RetrievalCondition,
    isolation_record_path: str | Path,
    sealed_evaluation_manifest_path: str | Path,
    branch_freeze_manifest_path: str | Path,
    reveal_state_path: str | Path,
) -> tuple[
    EvaluationIsolationRecord,
    SealedEvaluationManifest,
    BranchFreezeManifest,
    EvaluationRevealState,
]:
    isolation_path = _resolve(isolation_record_path)
    sealed_path = _resolve(sealed_evaluation_manifest_path)
    freeze_path = _resolve(branch_freeze_manifest_path)
    reveal_path = _resolve(reveal_state_path)
    isolation = read_json(isolation_path, EvaluationIsolationRecord)
    sealed = read_json(sealed_path, SealedEvaluationManifest)
    freeze = read_json(freeze_path, BranchFreezeManifest)
    state = read_json(reveal_path, EvaluationRevealState)
    for manifest in (isolation, sealed, freeze, state):
        validate_manifest_hash(manifest)
    if isolation.sealed_manifest_id != sealed.sealed_manifest_id:
        raise RetrievalAdapterError("isolation record sealed manifest ID mismatch")
    if isolation.sealed_manifest_hash != sealed.manifest_hash:
        raise RetrievalAdapterError("isolation record sealed manifest hash mismatch")
    isolation_hashes = {isolation.manifest_hash, sha256_file(isolation_path)}
    if freeze.evaluation_isolation_record_hash not in isolation_hashes:
        raise RetrievalAdapterError("branch freeze isolation commitment mismatch")
    if state.state is not FreezeState.REVEALED:
        raise RetrievalAdapterError("evaluation invocation requires revealed state")
    if state.experiment_id != experiment_id or freeze.experiment_id != experiment_id:
        raise RetrievalAdapterError("experiment identity differs across evaluation gate")
    if state.branch_freeze_manifest_hash != freeze.manifest_hash:
        raise RetrievalAdapterError("reveal state does not reference the immutable freeze")
    if state.evaluation_isolation_record_hash != freeze.evaluation_isolation_record_hash:
        raise RetrievalAdapterError("reveal state isolation commitment mismatch")
    if condition.value not in freeze.required_condition_ids:
        raise RetrievalAdapterError(
            f"condition {condition.value} is absent from the complete branch freeze"
        )
    return isolation, sealed, freeze, state


def _validate_cikm_dataset(dataset_dir: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    corpus = dataset_dir / "corpus"
    questions_path = dataset_dir / "questions.jsonl"
    answers_path = dataset_dir / "answers.jsonl"
    for required in (corpus, questions_path, answers_path):
        if not required.exists():
            raise RetrievalAdapterError(f"dataset missing required path: {required}")
    if not corpus.is_dir():
        raise RetrievalAdapterError("dataset corpus must be a directory")
    questions_raw = _read_dict_jsonl(questions_path)
    answers_raw = _read_dict_jsonl(answers_path)
    questions: list[dict[str, str]] = []
    question_ids: set[str] = set()
    for row in questions_raw:
        question_id = row.get("question_id")
        question = row.get("question")
        if set(row) != {"question_id", "question"}:
            raise RetrievalAdapterError("question rows must use exact CIKM fields")
        if not isinstance(question_id, str) or not question_id:
            raise RetrievalAdapterError("question_id must be a non-empty string")
        if question_id in question_ids:
            raise RetrievalAdapterError(f"duplicate question_id: {question_id}")
        if not isinstance(question, str) or not question:
            raise RetrievalAdapterError(f"question {question_id} must be non-empty")
        question_ids.add(question_id)
        questions.append({"question_id": question_id, "question": question})
    answers: dict[str, str] = {}
    for row in answers_raw:
        question_id = row.get("question_id")
        answer = row.get("answer")
        if set(row) != {"question_id", "answer"}:
            raise RetrievalAdapterError("answer rows must use exact CIKM fields")
        if not isinstance(question_id, str) or question_id not in question_ids:
            raise RetrievalAdapterError("answer references an unknown question_id")
        if question_id in answers:
            raise RetrievalAdapterError(f"duplicate answer question_id: {question_id}")
        if not isinstance(answer, str):
            raise RetrievalAdapterError("answer must be a string")
        answers[question_id] = answer
    if question_ids != set(answers):
        raise RetrievalAdapterError("every question must have exactly one answer")
    graph_edges = dataset_dir / "graph_edges.csv"
    if graph_edges.exists():
        with graph_edges.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["source", "target"]:
                raise RetrievalAdapterError(
                    "graph_edges.csv header must be exactly source,target"
                )
            for row in reader:
                if not row["source"] or not row["target"]:
                    raise RetrievalAdapterError("graph edges require source and target")
    return questions, answers


def _validate_cikm_runner_artifacts(
    output_dir: Path, questions: list[dict[str, str]]
) -> None:
    expected = {item["question_id"]: item["question"] for item in questions}
    predictions = _read_dict_jsonl(output_dir / "predictions.jsonl")
    seen: set[str] = set()
    for row in predictions:
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or question_id not in expected:
            raise RetrievalAdapterError("prediction references an unknown question_id")
        if question_id in seen:
            raise RetrievalAdapterError(f"duplicate prediction: {question_id}")
        if row.get("question") != expected[question_id]:
            raise RetrievalAdapterError("prediction question differs from dataset")
        if not isinstance(row.get("generated_answer"), str):
            raise RetrievalAdapterError("prediction generated_answer must be a string")
        context = row.get("retrieved_context")
        if not isinstance(context, list) or any(
            not isinstance(item, dict) for item in context
        ):
            raise RetrievalAdapterError("prediction retrieved_context must be objects")
        seen.add(question_id)
    if seen != set(expected):
        raise RetrievalAdapterError("predictions do not cover the complete query set")
    metadata_path = output_dir / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RetrievalAdapterError("metadata.json is invalid JSON") from error
    if (
        not isinstance(metadata, dict)
        or not isinstance(metadata.get("name"), str)
        or not metadata["name"]
        or not isinstance(metadata.get("deterministic"), bool)
    ):
        raise RetrievalAdapterError(
            "metadata.json requires non-empty name and boolean deterministic"
        )
    traces = _read_dict_jsonl(output_dir / "action_traces.jsonl")
    trace_ids: set[str] = set()
    for trace in traces:
        question_id = trace.get("question_id")
        actions = trace.get("actions")
        if question_id not in expected or question_id in trace_ids:
            raise RetrievalAdapterError("action trace query identity is invalid")
        if not isinstance(trace.get("schema_version"), str):
            raise RetrievalAdapterError("action trace requires schema_version")
        if (
            not isinstance(actions, list)
            or not actions
            or not isinstance(actions[-1], dict)
            or actions[-1].get("action") != "stop"
        ):
            raise RetrievalAdapterError("action trace must end with stop")
        for index, action in enumerate(actions, start=1):
            if not isinstance(action, dict) or action.get("step") != index:
                raise RetrievalAdapterError(
                    "action trace steps must be contiguous objects"
                )
        trace_ids.add(question_id)
    if trace_ids != set(expected):
        raise RetrievalAdapterError("action traces do not cover the query set")
    scores = _read_dict_jsonl(output_dir / "item_scores.jsonl")
    score_ids = [row.get("question_id") for row in scores]
    if len(score_ids) != len(set(score_ids)) or set(score_ids) != set(expected):
        raise RetrievalAdapterError("item scores do not cover the query set")
    try:
        aggregate = json.loads(
            (output_dir / "scores.json").read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as error:
        raise RetrievalAdapterError("scores.json is invalid JSON") from error
    if not isinstance(aggregate, dict):
        raise RetrievalAdapterError("scores.json must be a JSON object")
    if not (output_dir / "retrieval_report.md").read_text(
        encoding="utf-8"
    ).strip():
        raise RetrievalAdapterError("retrieval report must be non-empty")


def _read_dict_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as error:
                raise RetrievalAdapterError(
                    f"invalid JSON in {path} line {line_number}"
                ) from error
            if not isinstance(value, dict):
                raise RetrievalAdapterError(f"{path} line {line_number} is not an object")
            rows.append(value)
    return rows


def _write_rows(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def prepare_cikm_dataset(
    *,
    request: DatasetPreparationRequest,
    output_dir: str | Path,
    created_at: datetime | None = None,
) -> PreparedDataset:
    """Export a tiny evaluator-only dataset in the pinned CIKM shape."""

    _, sealed, _, _ = _read_gate(
        experiment_id=request.experiment_id,
        condition=request.condition,
        isolation_record_path=request.isolation_record_path,
        sealed_evaluation_manifest_path=request.sealed_evaluation_manifest_path,
        branch_freeze_manifest_path=request.branch_freeze_manifest_path,
        reveal_state_path=request.reveal_state_path,
    )
    records_path = _resolve(request.held_out_records_path)
    destination = _resolve(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise RetrievalAdapterError("dataset output directory must be empty")
    try:
        frozen_binding = resolve_frozen_corpus_binding(
            branch_freeze_manifest_path=request.branch_freeze_manifest_path,
            experiment_id=request.experiment_id,
            condition_id=request.condition.value,
            source_repo=request.source_repo,
            docs_root=request.docs_root,
            corpus_id=request.corpus_id,
            candidate_branch_manifest_path=request.candidate_branch_manifest_path,
            execution_id=request.execution_id,
            seed=request.seed,
        )
    except FrozenBindingError as error:
        raise RetrievalAdapterError(str(error)) from error
    held_out_hash = sha256_file(records_path)
    if held_out_hash not in sealed.artifact_hashes.values():
        raise RetrievalAdapterError(
            "held-out records are not committed by the sealed evaluation manifest"
        )
    records = read_jsonl(records_path, SupportRecord)
    if not records:
        raise RetrievalAdapterError("held-out export requires at least one record")
    query_ids = [record.query_id for record in records]
    if query_ids != sorted(set(query_ids)):
        raise RetrievalAdapterError("held-out records must be query-ID sorted and unique")
    if any(record.gold_answer is None for record in records):
        raise RetrievalAdapterError("CIKM export requires a gold answer for every query")
    support_manifest = read_json(
        request.support_surface_manifest_path,
        SupportSurfaceManifest,
    )
    validate_manifest_hash(support_manifest)
    if (
        support_manifest.support_surface_id != request.support_surface_id
        or support_manifest.query_set_id != request.query_set_id
        or support_manifest.source_records_hash != held_out_hash
    ):
        raise RetrievalAdapterError(
            "support-surface manifest differs from the dataset request"
        )
    graph_manifest: GraphTransformationManifest | None = None
    if request.graph_snapshot_id is not None:
        if request.graph_transformation_manifest_path is None:
            raise RetrievalAdapterError(
                "graph snapshot requires a transformation manifest"
            )
        graph_manifest = read_json(
            request.graph_transformation_manifest_path,
            GraphTransformationManifest,
        )
        validate_manifest_hash(graph_manifest)
        if (
            graph_manifest.graph_snapshot_id != request.graph_snapshot_id
            or graph_manifest.corpus_snapshot_id
            != frozen_binding.corpus_snapshot_id
            or graph_manifest.transformation_version
            != request.graph_transformation_version
        ):
            raise RetrievalAdapterError(
                "graph-transformation manifest differs from the dataset request"
            )
    elif request.graph_transformation_manifest_path is not None:
        raise RetrievalAdapterError(
            "graph transformation manifest requires a graph snapshot"
        )
    destination.mkdir(parents=True, exist_ok=True)
    materialized = destination / ".frozen-source"
    try:
        materialize_frozen_corpus(frozen_binding, materialized)
    except FrozenBindingError as error:
        raise RetrievalAdapterError(str(error)) from error
    corpus_out = destination / "corpus"
    corpus_out.mkdir()
    mappings: list[dict[str, str]] = []
    source_files = sorted(
        (
            path
            for path in materialized.rglob("*")
            if path.is_file() and path.suffix.lower() in {".md", ".markdown"}
        ),
        key=lambda path: path.relative_to(materialized).as_posix(),
    )
    if not source_files:
        raise RetrievalAdapterError("corpus export contains no Markdown documents")
    for source in source_files:
        relative = source.relative_to(materialized)
        target = corpus_out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        mappings.append(
            {
                "internal_document_id": stable_id(
                    "retrieval_document", {"path": relative.as_posix()}
                ),
                "retrieval_document_id": relative.as_posix(),
                "source_path": relative.as_posix(),
            }
        )
    shutil.rmtree(materialized)
    _write_rows(
        destination / "questions.jsonl",
        (
            {"question_id": record.query_id, "question": record.question_text}
            for record in records
        ),
    )
    _write_rows(
        destination / "answers.jsonl",
        (
            {"question_id": record.query_id, "answer": record.gold_answer}
            for record in records
        ),
    )
    _write_rows(destination / "document_id_map.jsonl", mappings)
    if request.graph_edges_path is not None:
        graph_source = _resolve(request.graph_edges_path)
        with graph_source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["source", "target"]:
                raise RetrievalAdapterError(
                    "source graph_edges.csv header must be exactly source,target"
                )
            rows = list(reader)
        with (destination / "graph_edges.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=["source", "target"])
            writer.writeheader()
            writer.writerows(rows)
    _validate_cikm_dataset(destination)
    query_set_hash = sha256_jsonl(destination / "questions.jsonl")
    if support_manifest.query_set_hash != query_set_hash:
        raise RetrievalAdapterError(
            "support-surface query hash differs from the exported CIKM questions"
        )
    artifact_hashes = {
        "answers.jsonl": sha256_file(destination / "answers.jsonl"),
        "corpus": sha256_json(directory_inventory(corpus_out)),
        "document_id_map.jsonl": sha256_file(destination / "document_id_map.jsonl"),
        "questions.jsonl": sha256_file(destination / "questions.jsonl"),
    }
    if (destination / "graph_edges.csv").exists():
        artifact_hashes["graph_edges.csv"] = sha256_file(
            destination / "graph_edges.csv"
        )
    payload = {
        "schema_version": "docspectra.dataset_preparation_manifest.v1",
        "dataset_id": request.dataset_id,
        "experiment_id": request.experiment_id,
        "corpus_id": request.corpus_id,
        "condition": request.condition,
        "corpus_snapshot_id": frozen_binding.corpus_snapshot_id,
        "source_identity_id": frozen_binding.source_identity_id,
        "frozen_binding": frozen_binding,
        "frozen_binding_hash": frozen_binding.binding_hash,
        "graph_snapshot_id": request.graph_snapshot_id,
        "graph_transformation_version": request.graph_transformation_version,
        "query_set_id": request.query_set_id,
        "query_set_hash": query_set_hash,
        "support_surface_id": request.support_surface_id,
        "support_surface_manifest_hash": support_manifest.manifest_hash,
        "graph_transformation_manifest_hash": (
            graph_manifest.manifest_hash if graph_manifest is not None else None
        ),
        "held_out_records_hash": held_out_hash,
        "document_id_map_hash": artifact_hashes["document_id_map.jsonl"],
        "artifact_hashes": dict(sorted(artifact_hashes.items())),
        "created_at": _now(created_at),
        "metadata": {},
    }
    manifest = DatasetPreparationManifest.model_validate(finalize_manifest(payload))
    try:
        post_binding = resolve_frozen_corpus_binding(
            branch_freeze_manifest_path=request.branch_freeze_manifest_path,
            experiment_id=request.experiment_id,
            condition_id=request.condition.value,
            source_repo=request.source_repo,
            docs_root=request.docs_root,
            corpus_id=request.corpus_id,
            candidate_branch_manifest_path=request.candidate_branch_manifest_path,
            execution_id=request.execution_id,
            seed=request.seed,
        )
    except FrozenBindingError as error:
        raise RetrievalAdapterError(str(error)) from error
    if post_binding != frozen_binding:
        raise RetrievalAdapterError("frozen binding drifted during dataset export")
    write_json(destination / "dataset_preparation_manifest.json", manifest)
    return PreparedDataset(destination, manifest)


def _git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        [verification_git_executable(), "-C", str(repo), *arguments],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RetrievalAdapterError(
            f"git {' '.join(arguments)} failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def _git_optional(repo: Path, *arguments: str) -> str | None:
    result = subprocess.run(
        [verification_git_executable(), "-C", str(repo), *arguments],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _validate_evaluator_repo(request: RetrievalArenaInvocationRequest) -> dict[str, Any]:
    repo = _resolve(request.retrieval_arena_repo)
    if not repo.is_dir():
        raise RetrievalAdapterError(f"evaluator repository does not exist: {repo}")
    resolved = _git(repo, "rev-parse", f"{request.retrieval_arena_ref}^{{commit}}")
    if resolved != request.retrieval_arena_commit:
        raise RetrievalAdapterError(
            "configured evaluator ref does not resolve to the declared commit"
        )
    status = _git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    if status:
        raise RetrievalAdapterError("evaluator worktree must be clean")
    return {
        "repo": str(repo),
        "ref": request.retrieval_arena_ref,
        "commit": resolved,
        "branch": _git(repo, "branch", "--show-current") or None,
        "origin": _git_optional(repo, "config", "--get", "remote.origin.url"),
        "dirty": False,
        "diff_hash": sha256_json({"diff": ""}),
        "untracked_paths": [],
    }


def _validate_access_log(path: str | Path) -> None:
    records = _read_dict_jsonl(_resolve(path))
    authoring_values = {role.value for role in AUTHORING_ROLES}
    for record in records:
        if (
            record.get("role") in authoring_values
            and record.get("resource_class") == "evaluation_root"
        ):
            raise RetrievalAdapterError(
                "authoring access log contains evaluation-root access"
            )
    if not any(
        record.get("role") == "evaluator"
        and record.get("action") == "invoke_retrieval_arena"
        for record in records
    ):
        raise RetrievalAdapterError("access log lacks evaluator invocation record")


def _validate_dataset_manifest(
    dataset_dir: Path, path: str | Path
) -> DatasetPreparationManifest:
    manifest = read_json(path, DatasetPreparationManifest)
    validate_manifest_hash(manifest)
    expected = {
        "answers.jsonl": dataset_dir / "answers.jsonl",
        "corpus": dataset_dir / "corpus",
        "document_id_map.jsonl": dataset_dir / "document_id_map.jsonl",
        "questions.jsonl": dataset_dir / "questions.jsonl",
    }
    if (dataset_dir / "graph_edges.csv").exists():
        expected["graph_edges.csv"] = dataset_dir / "graph_edges.csv"
    if set(manifest.artifact_hashes) != set(expected):
        raise RetrievalAdapterError("dataset artifact inventory drifted")
    for name, path_value in expected.items():
        actual = (
            sha256_json(directory_inventory(path_value))
            if path_value.is_dir()
            else sha256_file(path_value)
        )
        if manifest.artifact_hashes[name] != actual:
            raise RetrievalAdapterError(f"dataset artifact hash mismatch: {name}")
    if manifest.query_set_hash != sha256_jsonl(dataset_dir / "questions.jsonl"):
        raise RetrievalAdapterError("dataset query-set hash mismatch")
    return manifest


def run_retrieval_adapter(
    *,
    request: RetrievalArenaInvocationRequest,
    output_dir: str | Path,
    started_at: datetime | None = None,
) -> RetrievalAdapterResult:
    """Validate the evaluator gate, invoke a pinned CLI, and normalize output."""

    start = _now(started_at)
    _read_gate(
        experiment_id=request.experiment_id,
        condition=request.condition,
        isolation_record_path=request.isolation_record_path,
        sealed_evaluation_manifest_path=request.sealed_evaluation_manifest_path,
        branch_freeze_manifest_path=request.branch_freeze_manifest_path,
        reveal_state_path=request.reveal_state_path,
    )
    policy_path = _resolve(request.adapter_policy_path)
    if sha256_portable_file(policy_path) != request.adapter_policy_hash:
        raise RetrievalAdapterError("retrieval adapter policy hash mismatch")
    try:
        policy_source = load_portable_yaml(policy_path)
        policy = RetrievalAdapterPolicy.model_validate(policy_source)
    except (OSError, yaml.YAMLError, ValueError) as error:
        raise RetrievalAdapterError(f"invalid retrieval adapter policy: {error}") from error
    if request.compatibility_commit != CIKM_COMPATIBILITY_COMMIT:
        raise RetrievalAdapterError("CIKM compatibility commit is not the pinned value")
    if request.replay_lineage_commit != REPLAY_LINEAGE_COMMIT:
        raise RetrievalAdapterError("replay lineage commit is not the pinned value")
    if (
        policy.compatibility_commit != request.compatibility_commit
        or policy.replay_lineage_commit != request.replay_lineage_commit
    ):
        raise RetrievalAdapterError("invocation lineage differs from adapter policy")
    if policy.metric_schema_version != request.metric_schema_version:
        raise RetrievalAdapterError("invocation metric schema differs from adapter policy")
    if policy.declared_metrics != list(DECLARED_METRICS):
        raise RetrievalAdapterError("adapter policy metric inventory is not canonical")
    config_path = _resolve(request.config_path)
    if sha256_portable_file(config_path) != request.config_hash:
        raise RetrievalAdapterError("Retrieval Arena configuration hash mismatch")
    provenance = _validate_evaluator_repo(request)
    _validate_access_log(request.evaluation_access_log_path)
    dataset_dir = _resolve(request.dataset_dir)
    questions, _ = _validate_cikm_dataset(dataset_dir)
    dataset = _validate_dataset_manifest(dataset_dir, request.dataset_manifest_path)
    if (
        dataset.experiment_id != request.experiment_id
        or dataset.corpus_id != request.corpus_id
        or dataset.condition != request.condition
    ):
        raise RetrievalAdapterError("dataset and invocation identities differ")
    try:
        pre_invocation_binding = resolve_frozen_corpus_binding(
            branch_freeze_manifest_path=request.branch_freeze_manifest_path,
            experiment_id=request.experiment_id,
            condition_id=request.condition.value,
            source_repo=dataset.frozen_binding.repository,
            docs_root=dataset.frozen_binding.docs_root,
            corpus_id=request.corpus_id,
            candidate_branch_manifest_path=(
                dataset.frozen_binding.candidate_branch_manifest_path
            ),
            execution_id=dataset.frozen_binding.execution_id,
            seed=dataset.frozen_binding.seed,
        )
    except FrozenBindingError as error:
        raise RetrievalAdapterError(str(error)) from error
    if pre_invocation_binding != dataset.frozen_binding:
        raise RetrievalAdapterError("frozen binding drifted before evaluator invocation")
    execution_path = _resolve(request.execution_manifest_path)
    read_json(execution_path, ExecutionManifest)
    destination = _resolve(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise RetrievalAdapterError("retrieval output directory must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    replacements = {
        "{dataset}": str(dataset_dir),
        "{config}": str(config_path),
        "{output}": str(destination),
    }
    argv = [replacements.get(value, value) for value in request.invocation_argv]
    completed = subprocess.run(
        argv,
        cwd=request.retrieval_arena_repo,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    completed_at = datetime.now(UTC)
    try:
        post_invocation_binding = resolve_frozen_corpus_binding(
            branch_freeze_manifest_path=request.branch_freeze_manifest_path,
            experiment_id=request.experiment_id,
            condition_id=request.condition.value,
            source_repo=dataset.frozen_binding.repository,
            docs_root=dataset.frozen_binding.docs_root,
            corpus_id=request.corpus_id,
            candidate_branch_manifest_path=(
                dataset.frozen_binding.candidate_branch_manifest_path
            ),
            execution_id=dataset.frozen_binding.execution_id,
            seed=dataset.frozen_binding.seed,
        )
    except FrozenBindingError as error:
        raise RetrievalAdapterError(str(error)) from error
    if post_invocation_binding != pre_invocation_binding:
        raise RetrievalAdapterError("frozen binding drifted during evaluator invocation")
    invocation_record = {
        "argv": argv,
        "cwd": str(_resolve(request.retrieval_arena_repo)),
        "exit_status": completed.returncode,
        "started_at": start.isoformat(),
        "completed_at": completed_at.isoformat(),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "git_provenance": provenance,
    }
    write_json(destination / "adapter_invocation.json", invocation_record)
    if completed.returncode != 0:
        raise RetrievalAdapterError(
            f"Retrieval Arena invocation failed with exit {completed.returncode}"
        )
    for relative in policy.required_runner_artifacts:
        required = (destination / relative).resolve()
        if destination not in required.parents or not required.is_file():
            raise RetrievalAdapterError(
                f"evaluator omitted required runner artifact: {relative}"
            )
    _validate_cikm_runner_artifacts(destination, questions)
    runner_output_path = destination / "retrieval_runner_output.json"
    runner = read_json(runner_output_path, RetrievalRunnerOutput)
    if runner.metric_schema_version != request.metric_schema_version:
        raise RetrievalAdapterError("retrieval metric schema version mismatch")
    unknown = (set(runner.metrics) | set(runner.unavailable_metrics)) - set(
        policy.declared_metrics
    )
    if unknown:
        raise RetrievalAdapterError(f"undeclared retrieval metrics: {sorted(unknown)}")
    for relative in runner.artifact_paths:
        artifact = (destination / relative).resolve()
        if destination not in artifact.parents or not artifact.is_file():
            raise RetrievalAdapterError(f"missing or unsafe evaluator artifact: {relative}")
    expected_declared_artifacts = set(policy.required_runner_artifacts) - {
        "retrieval_runner_output.json"
    }
    if set(runner.artifact_paths) != expected_declared_artifacts:
        raise RetrievalAdapterError(
            "runner artifact inventory differs from adapter policy"
        )
    output_hashes = {
        relative: sha256_file(destination / relative)
        for relative in sorted(runner.artifact_paths)
    }
    resolved_identity = sha256_json(
        {
            "dataset_manifest_hash": dataset.manifest_hash,
            "retrieval_arena_commit": request.retrieval_arena_commit,
            "config_hash": request.config_hash,
            "scoring_hash": request.scoring_hash,
            "query_set_hash": dataset.query_set_hash,
            "metric_schema_version": request.metric_schema_version,
        }
    )
    run_id = stable_id(
        "retrieval_run",
        {
            "experiment_id": request.experiment_id,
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
        "query_set_id": dataset.query_set_id,
        "query_set_hash": dataset.query_set_hash,
        "corpus_snapshot_id": dataset.corpus_snapshot_id,
        "graph_snapshot_id": dataset.graph_snapshot_id,
        "graph_transformation_version": dataset.graph_transformation_version,
        "support_surface_id": dataset.support_surface_id,
        "retrieval_arena_commit": request.retrieval_arena_commit,
        "config_hash": request.config_hash,
        "scoring_hash": request.scoring_hash,
        "metric_schema_version": request.metric_schema_version,
        "resolved_run_identity_hash": resolved_identity,
        "status": runner.status,
        "output_artifact_hashes": output_hashes,
        "execution_manifest_hash": sha256_file(execution_path),
        "started_at": start,
        "completed_at": completed_at,
        "metadata": {},
    }
    replay = RetrievalReplayManifest.model_validate(finalize_manifest(replay_payload))
    replay_path = destination / "retrieval_replay_manifest.json"
    write_json(replay_path, replay)
    metrics = dict(runner.metrics)
    metrics.update({name: None for name in runner.unavailable_metrics})
    run = RetrievalArenaRun(
        retrieval_run_id=run_id,
        experiment_id=request.experiment_id,
        corpus_id=request.corpus_id,
        condition=request.condition,
        repo_path=str(dataset_dir / "corpus"),
        git_commit=None,
        config_path=str(config_path),
        started_at=start,
        completed_at=completed_at,
        status=runner.status,
        metrics=dict(sorted(metrics.items())),
        unavailable_metrics=dict(sorted(runner.unavailable_metrics.items())),
        artifact_paths=sorted(runner.artifact_paths),
        retrieval_arena_repo=request.retrieval_arena_repo,
        retrieval_arena_commit=request.retrieval_arena_commit,
        retrieval_arena_ref=request.retrieval_arena_ref,
        retrieval_arena_dirty=False,
        config_hash=request.config_hash,
        scoring_hash=request.scoring_hash,
        query_set_id=dataset.query_set_id,
        query_set_hash=dataset.query_set_hash,
        corpus_snapshot_id=dataset.corpus_snapshot_id,
        graph_snapshot_id=dataset.graph_snapshot_id,
        graph_transformation_version=dataset.graph_transformation_version,
        support_surface_id=dataset.support_surface_id,
        resolved_run_identity_hash=resolved_identity,
        replay_manifest_path=str(replay_path),
        replay_manifest_hash=replay.manifest_hash,
        metric_schema_version=request.metric_schema_version,
        dataset_manifest_hash=dataset.manifest_hash,
    )
    write_json(destination / "retrieval_arena_run.json", run)
    return RetrievalAdapterResult(destination, run, replay)


def _metric_delta(
    name: str, baseline: RetrievalArenaRun, candidate: RetrievalArenaRun
) -> RetrievalMetricDelta:
    before = baseline.metrics.get(name)
    after = candidate.metrics.get(name)
    if before is None or after is None:
        reason = (
            candidate.unavailable_metrics.get(name)
            or baseline.unavailable_metrics.get(name)
            or "metric_unavailable"
        )
        return RetrievalMetricDelta(
            metric=name,
            baseline=None,
            candidate=None,
            delta=None,
            relative_delta=None,
            available=False,
            unavailable_reason=reason,
        )
    delta = after - before
    return RetrievalMetricDelta(
        metric=name,
        baseline=before,
        candidate=after,
        delta=delta,
        relative_delta=None if before == 0 else delta / abs(before),
        available=True,
    )


def compare_retrieval_runs(
    *,
    baseline: RetrievalArenaRun,
    candidate: RetrievalArenaRun,
    output_dir: str | Path,
    created_at: datetime | None = None,
) -> RetrievalComparison:
    """Compare two normalized runs without collapsing replay and drift semantics."""

    checks = {
        "experiment": baseline.experiment_id == candidate.experiment_id,
        "corpus": baseline.corpus_id == candidate.corpus_id,
        "condition": (
            baseline.condition is RetrievalCondition.BASELINE
            and candidate.condition is not RetrievalCondition.BASELINE
        ),
        "query_set": (
            baseline.query_set_id == candidate.query_set_id
            and baseline.query_set_hash == candidate.query_set_hash
        ),
        "support_surface": baseline.support_surface_id == candidate.support_surface_id,
        "graph_transformation": (
            baseline.graph_transformation_version
            == candidate.graph_transformation_version
        ),
        "retrieval_arena": (
            baseline.retrieval_arena_commit == candidate.retrieval_arena_commit
        ),
        "configuration": (
            baseline.config_hash == candidate.config_hash
            and baseline.scoring_hash == candidate.scoring_hash
        ),
        "metric_schema": (
            baseline.metric_schema_version == candidate.metric_schema_version
        ),
        "ordered_queries": (
            baseline.ordered_query_ids == candidate.ordered_query_ids
        ),
        "questions": baseline.question_hash == candidate.question_hash,
        "answers": baseline.answer_hash == candidate.answer_hash,
        "support": baseline.support_hash == candidate.support_hash,
        "exporter_policy": (
            baseline.exporter_policy_hash == candidate.exporter_policy_hash
        ),
        "evaluator_policy": (
            baseline.evaluator_policy_hash == candidate.evaluator_policy_hash
        ),
        "immutable_evaluator_policy": (
            baseline.immutable_evaluator_policy_hash
            == candidate.immutable_evaluator_policy_hash
        ),
        "retained_baseline_lock": (
            baseline.retained_baseline_lock_hash
            == candidate.retained_baseline_lock_hash
        ),
        "graph_policy": baseline.graph_policy_hash == candidate.graph_policy_hash,
    }
    reasons = sorted(name for name, comparable in checks.items() if not comparable)
    deltas = [_metric_delta(name, baseline, candidate) for name in DECLARED_METRICS]
    if reasons:
        status = ReplayStatus.MISMATCHED
        deltas = [
            RetrievalMetricDelta(
                metric=item.metric,
                baseline=None,
                candidate=None,
                delta=None,
                relative_delta=None,
                available=False,
                unavailable_reason="comparison_mismatched",
            )
            for item in deltas
        ]
    elif (
        baseline.status is not RunStatus.COMPLETED
        or candidate.status is not RunStatus.COMPLETED
        or any(not item.available for item in deltas)
    ):
        status = ReplayStatus.INCOMPLETE
    elif (
        baseline.corpus_snapshot_id == candidate.corpus_snapshot_id
        and baseline.graph_snapshot_id == candidate.graph_snapshot_id
        and all(item.delta == 0 for item in deltas)
    ):
        status = ReplayStatus.MATCHED_EXACTLY
    else:
        status = ReplayStatus.MATCHED_WITH_DIFFERENCES
    payload = {
        "schema_version": "docspectra.retrieval_comparison.v1",
        "comparison_id": stable_id(
            "retrieval_comparison",
            {
                "baseline_run_id": baseline.retrieval_run_id,
                "candidate_run_id": candidate.retrieval_run_id,
            },
        ),
        "experiment_id": baseline.experiment_id,
        "corpus_id": baseline.corpus_id,
        "baseline_run_id": baseline.retrieval_run_id,
        "candidate_run_id": candidate.retrieval_run_id,
        "candidate_condition": candidate.condition,
        "status": status,
        "comparability": checks,
        "mismatch_reasons": reasons,
        "snapshot_comparison": {
            "baseline_corpus_snapshot_id": baseline.corpus_snapshot_id,
            "candidate_corpus_snapshot_id": candidate.corpus_snapshot_id,
            "baseline_graph_snapshot_id": baseline.graph_snapshot_id,
            "candidate_graph_snapshot_id": candidate.graph_snapshot_id,
            "support_surface_id": baseline.support_surface_id
            if checks["support_surface"]
            else None,
        },
        "replay_fidelity": {
            "baseline_resolved_run_identity_hash": (
                baseline.resolved_run_identity_hash
            ),
            "candidate_resolved_run_identity_hash": (
                candidate.resolved_run_identity_hash
            ),
            "same_evaluator_and_policy": all(
                checks[name]
                for name in (
                    "retrieval_arena",
                    "configuration",
                    "metric_schema",
                    "exporter_policy",
                    "evaluator_policy",
                    "immutable_evaluator_policy",
                    "retained_baseline_lock",
                    "graph_policy",
                )
            ),
            "ordered_query_ids": (
                baseline.ordered_query_ids if checks["ordered_queries"] else []
            ),
            "question_hash": baseline.question_hash if checks["questions"] else None,
            "answer_hash": baseline.answer_hash if checks["answers"] else None,
            "support_hash": baseline.support_hash if checks["support"] else None,
        },
        "retrieval_drift": deltas,
        "created_at": _now(created_at),
        "metadata": {},
    }
    comparison = RetrievalComparison.model_validate(finalize_manifest(payload))
    destination = _resolve(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "retrieval_comparison.json", comparison)
    lines = [
        "# Retrieval Delta Report",
        "",
        f"Status: `{comparison.status.value}`",
        "",
        "| Metric | Baseline | Candidate | Delta | Relative delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in comparison.retrieval_drift:
        if item.available:
            relative = (
                "n/a"
                if item.relative_delta is None
                else f"{item.relative_delta:.6f}"
            )
            lines.append(
                f"| {item.metric} | {item.baseline:.6f} | "
                f"{item.candidate:.6f} | {item.delta:.6f} | {relative} |"
            )
        else:
            lines.append(
                f"| {item.metric} | n/a | n/a | n/a | "
                f"{item.unavailable_reason} |"
            )
    (destination / "retrieval_delta_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    write_jsonl(
        destination / "retrieval_arena_runs.jsonl",
        [baseline, candidate],
    )
    experiment_payload = {
        "schema_version": "docspectra.retrieval_experiment_manifest.v1",
        "experiment_id": comparison.experiment_id,
        "corpus_id": comparison.corpus_id,
        "query_set_id": baseline.query_set_id,
        "query_set_hash": baseline.query_set_hash,
        "retrieval_arena_commit": baseline.retrieval_arena_commit,
        "config_hash": baseline.config_hash,
        "scoring_hash": baseline.scoring_hash,
        "run_manifest_hashes": {
            "baseline": baseline.replay_manifest_hash,
            "candidate": candidate.replay_manifest_hash,
        },
        "comparison_manifest_hash": comparison.manifest_hash,
        "created_at": comparison.created_at,
        "metadata": {},
    }
    experiment_manifest = RetrievalExperimentManifest.model_validate(
        finalize_manifest(experiment_payload)
    )
    write_json(
        destination / "retrieval_experiment_manifest.json",
        experiment_manifest,
    )
    return comparison
from docspectra_capstone.git_subprocess import verification_git_executable
