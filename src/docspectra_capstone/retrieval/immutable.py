"""Immutable, offline Docker boundary and retained-baseline verification."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from docspectra_capstone.artifacts import (
    directory_inventory,
    finalize_manifest,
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
from docspectra_capstone.contracts.development_evaluation import DatasetFileIdentity
from docspectra_capstone.contracts.immutable_evaluation import (
    ContainerCleanupObservation,
    EvaluatorRepositoryObservation,
    ImmutableEvaluatorExecutionManifest,
    ImmutableEvaluatorPolicy,
    LocalImageObservation,
    RetainedBaselineLock,
)

RETRIEVAL_ARENA_COMMIT = "89c90f847bb61cf2a86f76b8d20865061becd0e9"
LEXICAL_IMAGE_DIGEST = (
    "sha256:af35a19b05c699e72f88ec96bf2b05270355e4043435e9304b1ff7ee1f8eeac3"
)
LEXICAL_IMAGE_REFERENCE = f"retrieval-arena/rag-lexical-topk@{LEXICAL_IMAGE_DIGEST}"
ARGO_SOURCE_COMMIT = "f8707f822736352ae557a2a3bd6589666b88402b"
ARGO_DOCS_TREE = "ccf648d676ed76f865c1bd23c735bba05edbb5d7"
PINNED_EXPORTER_COMMIT = "f706a194065ab2d840bf735431e3eb3796fb05af"
RUNTIME_ARTIFACTS = {
    "immutable_evaluator_execution.json",
    "container_stderr.txt",
    "container_stdout.txt",
}


class ImmutableEvaluationError(RuntimeError):
    """Raised when an immutable evaluator or retained lock fails closed."""


@dataclass(frozen=True)
class ProcessOutcome:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


ProcessRunner = Callable[
    [list[str], Path | None, Mapping[str, str], float, float, bool],
    ProcessOutcome,
]


@dataclass(frozen=True)
class ImmutableExecutionResult:
    manifest: ImmutableEvaluatorExecutionManifest
    output_dir: Path


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _default_process_runner(
    argv: list[str],
    cwd: Path | None,
    environment: Mapping[str, str],
    timeout_seconds: float,
    termination_grace_seconds: float,
    new_process_group: bool,
) -> ProcessOutcome:
    creationflags = 0
    start_new_session = False
    if new_process_group:
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            start_new_session = True
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=dict(environment),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        creationflags=creationflags,
        start_new_session=start_new_session,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
        return ProcessOutcome(process.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        if new_process_group and os.name != "nt":
            os.killpg(process.pid, signal.SIGTERM)
        elif new_process_group and os.name == "nt":
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT)
            except (OSError, ValueError):
                process.terminate()
        else:
            process.terminate()
        try:
            stdout, stderr = process.communicate(timeout=termination_grace_seconds)
        except subprocess.TimeoutExpired:
            if new_process_group and os.name != "nt":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            stdout, stderr = process.communicate()
        return ProcessOutcome(process.returncode, stdout, stderr, timed_out=True)


def load_immutable_evaluator_policy(
    path: str | Path,
    *,
    expected_file_hash: str | None = None,
) -> ImmutableEvaluatorPolicy:
    source = Path(path).expanduser().resolve()
    if expected_file_hash is not None and sha256_portable_file(source) != expected_file_hash:
        raise ImmutableEvaluationError("immutable evaluator policy file hash mismatch")
    try:
        payload = load_portable_yaml(source)
        policy = ImmutableEvaluatorPolicy.model_validate(payload)
        validate_manifest_hash(policy)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ImmutableEvaluationError(
            f"invalid immutable evaluator policy {source}: {error}"
        ) from error
    if policy.retrieval_arena_commit != RETRIEVAL_ARENA_COMMIT:
        raise ImmutableEvaluationError("immutable policy evaluator commit is not frozen")
    if policy.image.immutable_reference != LEXICAL_IMAGE_REFERENCE:
        raise ImmutableEvaluationError("immutable policy lexical image is not frozen")
    return policy


def _run_checked(
    runner: ProcessRunner,
    argv: list[str],
    *,
    cwd: Path | None,
    environment: Mapping[str, str],
    policy: ImmutableEvaluatorPolicy,
) -> ProcessOutcome:
    outcome = runner(
        argv,
        cwd,
        environment,
        policy.timeout_seconds,
        policy.termination_grace_seconds,
        policy.new_process_group,
    )
    if outcome.timed_out or outcome.returncode != 0:
        detail = outcome.stderr.strip() or outcome.stdout.strip()
        raise ImmutableEvaluationError(
            f"process failed for {argv[:3]}: {outcome.returncode}: {detail}"
        )
    return outcome


def _repository_observation(
    repository: Path,
    *,
    runner: ProcessRunner,
    environment: Mapping[str, str],
    policy: ImmutableEvaluatorPolicy,
) -> EvaluatorRepositoryObservation:
    commit = _run_checked(
        runner,
        [verification_git_executable(), "-C", str(repository), "rev-parse", "HEAD"],
        cwd=None,
        environment=environment,
        policy=policy,
    ).stdout.strip()
    tree = _run_checked(
        runner,
        [verification_git_executable(), "-C", str(repository), "rev-parse", "HEAD^{tree}"],
        cwd=None,
        environment=environment,
        policy=policy,
    ).stdout.strip()
    status = _run_checked(
        runner,
        [
            verification_git_executable(),
            "-C",
            str(repository),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        cwd=None,
        environment=environment,
        policy=policy,
    ).stdout
    return EvaluatorRepositoryObservation(
        commit=commit,
        tree=tree,
        clean=not bool(status.strip()),
        status_sha256=_sha256_text(status),
    )


def _validate_repository_observation(
    observation: EvaluatorRepositoryObservation,
    policy: ImmutableEvaluatorPolicy,
) -> None:
    if observation.commit != policy.retrieval_arena_commit:
        raise ImmutableEvaluationError("evaluator repository commit mismatch")
    if observation.tree != policy.retrieval_arena_tree:
        raise ImmutableEvaluationError("evaluator repository tree mismatch")
    if policy.require_clean_repository and not observation.clean:
        raise ImmutableEvaluationError("evaluator repository is dirty")


def _image_observation(
    reference: str,
    *,
    runner: ProcessRunner,
    environment: Mapping[str, str],
    policy: ImmutableEvaluatorPolicy,
) -> LocalImageObservation:
    outcome = _run_checked(
        runner,
        [
            policy.docker_executable,
            "image",
            "inspect",
            "--format",
            "{{json .}}",
            reference,
        ],
        cwd=None,
        environment=environment,
        policy=policy,
    )
    try:
        value = json.loads(outcome.stdout)
        image_id = str(value["Id"])
        operating_system = str(value["Os"])
        architecture = str(value["Architecture"])
        repo_digests = sorted(str(item) for item in value.get("RepoDigests") or [])
        repo_tags = sorted(str(item) for item in value.get("RepoTags") or [])
        descriptor = value["Descriptor"]
        descriptor_media_type = str(descriptor["mediaType"])
        descriptor_digest = str(descriptor["digest"])
        descriptor_size_bytes = int(descriptor["size"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ImmutableEvaluationError(
            f"malformed local image observation for {reference}"
        ) from error
    return LocalImageObservation(
        inspected_reference=reference,
        image_id=image_id,
        repository_digests=repo_digests,
        repository_tags=repo_tags,
        operating_system=operating_system,
        architecture=architecture,
        platform=f"{operating_system}/{architecture}",
        configuration_digest=image_id,
        descriptor_media_type=descriptor_media_type,
        descriptor_digest=descriptor_digest,
        descriptor_size_bytes=descriptor_size_bytes,
    )


def _validate_image_observation(
    observation: LocalImageObservation,
    policy: ImmutableEvaluatorPolicy,
) -> None:
    expected = policy.image
    if expected.immutable_reference not in observation.repository_digests:
        raise ImmutableEvaluationError("local image repository digest mismatch")
    if observation.image_id != expected.observed_image_id:
        raise ImmutableEvaluationError("local image ID mismatch")
    if observation.configuration_digest != expected.configuration_digest:
        raise ImmutableEvaluationError("local image configuration digest mismatch")
    if observation.platform != expected.platform:
        raise ImmutableEvaluationError("local image platform mismatch")
    if observation.descriptor_media_type != expected.descriptor_media_type:
        raise ImmutableEvaluationError("local image descriptor media type mismatch")
    if observation.descriptor_digest != expected.descriptor_digest:
        raise ImmutableEvaluationError("local image descriptor digest mismatch")
    if observation.descriptor_size_bytes != expected.descriptor_size_bytes:
        raise ImmutableEvaluationError("local image descriptor size mismatch")


def _sanitize_host_environment(
    policy: ImmutableEvaluatorPolicy,
    source_environment: Mapping[str, str] | None,
) -> dict[str, str]:
    source = os.environ if source_environment is None else source_environment
    if source_environment is not None:
        forbidden = tuple(item.upper() for item in policy.environment.forbidden_name_fragments)
        credentials = sorted(
            name
            for name in source
            if any(fragment in name.upper() for fragment in forbidden)
        )
        if credentials:
            raise ImmutableEvaluationError(
                f"credential-bearing environment is forbidden: {credentials}"
            )
    allowed = set(policy.environment.allowed_host_environment)
    return {
        name: str(value)
        for name, value in source.items()
        if name in allowed and value is not None
    }


def build_immutable_docker_command(
    *,
    policy: ImmutableEvaluatorPolicy,
    dataset_dir: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    container_name: str,
) -> list[str]:
    dataset = Path(dataset_dir).resolve()
    config = Path(config_path).resolve()
    output = Path(output_dir).resolve()
    for path in (dataset, config, output):
        if "," in str(path):
            raise ImmutableEvaluationError("Docker bind paths cannot contain commas")
    if not dataset.is_dir():
        raise ImmutableEvaluationError("immutable evaluator input is not a directory")
    if not config.is_file():
        raise ImmutableEvaluationError("immutable evaluator config is not a file")
    if not output.is_dir():
        raise ImmutableEvaluationError("immutable evaluator output is not a directory")
    if not container_name.startswith(policy.container_name_prefix):
        raise ImmutableEvaluationError("container name is not policy-owned")
    command = [
        policy.docker_executable,
        "run",
        "--pull",
        policy.pull_policy,
        "--network",
        policy.network_mode,
        "--name",
        container_name,
        "--label",
        policy.owner_label,
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=67108864",
        "--mount",
        f"type=bind,src={dataset},dst=/input,readonly",
        "--mount",
        f"type=bind,src={config},dst=/input/config.yaml,readonly",
        "--mount",
        f"type=bind,src={output},dst=/output",
    ]
    for name, value in sorted(policy.environment.fixed_container_environment.items()):
        command.extend(["--env", f"{name}={value}"])
    command.append(policy.image.immutable_reference)
    return command


def execute_immutable_evaluator(
    *,
    policy: ImmutableEvaluatorPolicy,
    evaluator_repository: str | Path,
    dataset_dir: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    invocation_id: str,
    process_runner: ProcessRunner | None = None,
    source_environment: Mapping[str, str] | None = None,
    started_at: datetime | None = None,
    container_nonce: str | None = None,
) -> ImmutableExecutionResult:
    """Execute one digest-qualified container under the frozen offline policy."""

    runner = process_runner or _default_process_runner
    start = started_at or datetime.now(UTC)
    if start.tzinfo is None or start.utcoffset() is None:
        raise ImmutableEvaluationError("execution timestamp must be timezone-aware")
    repository = Path(evaluator_repository).expanduser().resolve()
    dataset = Path(dataset_dir).expanduser().resolve()
    config = Path(config_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not repository.is_dir():
        raise ImmutableEvaluationError("evaluator repository is missing")
    if destination.exists() and any(destination.iterdir()):
        raise ImmutableEvaluationError("immutable evaluator output must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    environment = _sanitize_host_environment(policy, source_environment)
    nonce = (container_nonce or uuid4().hex)[:12].lower()
    if not nonce.isalnum():
        raise ImmutableEvaluationError("container nonce must be alphanumeric")
    identity = stable_id("immutable_evaluator", {"invocation_id": invocation_id})[-12:]
    container_name = f"{policy.container_name_prefix}{identity}-{nonce}"

    pre_repository = _repository_observation(
        repository, runner=runner, environment=environment, policy=policy
    )
    _validate_repository_observation(pre_repository, policy)
    pre_image = _image_observation(
        policy.image.immutable_reference,
        runner=runner,
        environment=environment,
        policy=policy,
    )
    pre_tag_image = _image_observation(
        policy.image.mutable_tag,
        runner=runner,
        environment=environment,
        policy=policy,
    )
    _validate_image_observation(pre_image, policy)
    _validate_image_observation(pre_tag_image, policy)

    command = build_immutable_docker_command(
        policy=policy,
        dataset_dir=dataset,
        config_path=config,
        output_dir=destination,
        container_name=container_name,
    )
    outcome = runner(
        command,
        repository,
        environment,
        policy.timeout_seconds,
        policy.termination_grace_seconds,
        policy.new_process_group,
    )
    stdout_path = destination / "container_stdout.txt"
    stderr_path = destination / "container_stderr.txt"
    stdout_path.write_text(outcome.stdout, encoding="utf-8")
    stderr_path.write_text(outcome.stderr, encoding="utf-8")

    cleanup_command = [
        policy.docker_executable,
        "rm",
        *(["--force"] if outcome.timed_out else []),
        container_name,
    ]
    cleanup_outcome = runner(
        cleanup_command,
        None,
        environment,
        policy.timeout_seconds,
        policy.termination_grace_seconds,
        policy.new_process_group,
    )
    cleanup = ContainerCleanupObservation(
        container_name=container_name,
        owned=True,
        attempted=True,
        removed=cleanup_outcome.returncode == 0 and not cleanup_outcome.timed_out,
        exit_status=cleanup_outcome.returncode,
        reason=(
            "removed_exact_owned_container"
            if cleanup_outcome.returncode == 0 and not cleanup_outcome.timed_out
            else "owned_container_cleanup_failed"
        ),
    )

    post_image = _image_observation(
        policy.image.immutable_reference,
        runner=runner,
        environment=environment,
        policy=policy,
    )
    post_tag_image = _image_observation(
        policy.image.mutable_tag,
        runner=runner,
        environment=environment,
        policy=policy,
    )
    post_repository = _repository_observation(
        repository, runner=runner, environment=environment, policy=policy
    )
    observation_failure: str | None = None
    try:
        _validate_image_observation(post_image, policy)
        _validate_image_observation(post_tag_image, policy)
        _validate_repository_observation(post_repository, policy)
        if (
            pre_image != post_image
            or pre_tag_image != post_tag_image
            or pre_repository != post_repository
        ):
            raise ImmutableEvaluationError("runtime identity changed across execution")
    except ImmutableEvaluationError as error:
        observation_failure = str(error)
    failure_reason = observation_failure
    if outcome.timed_out:
        failure_reason = f"container exceeded {policy.timeout_seconds} seconds"
    elif outcome.returncode != 0:
        failure_reason = f"container exited with {outcome.returncode}"
    elif not cleanup.removed:
        failure_reason = cleanup.reason
    observations_match = observation_failure is None
    completed_at = datetime.now(UTC)
    payload = {
        "schema_version": "docspectra.immutable_evaluator_execution.v1",
        "invocation_id": invocation_id,
        "policy_hash": policy.manifest_hash,
        "evaluator_repository": str(repository),
        "dataset_inventory_hash": sha256_json(directory_inventory(dataset)),
        "config_hash": sha256_portable_file(config),
        "command": command,
        "sanitized_host_environment_keys": sorted(environment),
        "container_environment": dict(
            sorted(policy.environment.fixed_container_environment.items())
        ),
        "container_name": container_name,
        "pre_repository": pre_repository,
        "post_repository": post_repository,
        "pre_image": pre_image,
        "post_image": post_image,
        "pre_tag_image": pre_tag_image,
        "post_tag_image": post_tag_image,
        "process_exit_status": outcome.returncode,
        "timed_out": outcome.timed_out,
        "observations_match": observations_match,
        "failure_reason": failure_reason,
        "stdout_sha256": sha256_file(stdout_path),
        "stderr_sha256": sha256_file(stderr_path),
        "cleanup": cleanup,
        "started_at": start,
        "completed_at": completed_at,
        "metadata": {},
    }
    manifest = ImmutableEvaluatorExecutionManifest.model_validate(
        finalize_manifest(payload)
    )
    write_json(destination / "immutable_evaluator_execution.json", manifest)
    return ImmutableExecutionResult(manifest=manifest, output_dir=destination)


def _identity(path: Path, root: Path) -> DatasetFileIdentity:
    return DatasetFileIdentity(
        path=path.relative_to(root).as_posix(),
        size_bytes=path.stat().st_size,
        sha256=sha256_file(path),
    )


def _identities(paths: list[Path], root: Path) -> list[DatasetFileIdentity]:
    return [_identity(path, root) for path in sorted(paths)]


def _nonblank_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def build_retained_s019_baseline_lock(
    *,
    retained_root: str | Path,
    policy: ImmutableEvaluatorPolicy,
) -> RetainedBaselineLock:
    """Reconstruct the S019 lock deterministically from retained evidence."""

    root = Path(retained_root).expanduser().resolve()
    if not root.is_dir():
        raise ImmutableEvaluationError("retained S019 baseline root is missing")
    invocation_path = root / "baseline_invocation.json"
    config_path = root / "retrieval_config.yaml"
    try:
        invocation = json.loads(invocation_path.read_text(encoding="utf-8"))
        config = load_portable_yaml(config_path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ImmutableEvaluationError("invalid retained S019 invocation") from error
    if invocation.get("return_code") != 0:
        raise ImmutableEvaluationError("retained S019 baseline did not complete")
    if invocation.get("retrieval_arena_commit") != RETRIEVAL_ARENA_COMMIT:
        raise ImmutableEvaluationError("retained evaluator commit mismatch")
    if invocation.get("image_digest") != LEXICAL_IMAGE_DIGEST:
        raise ImmutableEvaluationError("retained lexical image digest mismatch")
    if invocation.get("network_disabled") is not True:
        raise ImmutableEvaluationError("retained baseline network was not disabled")
    tests = config.get("tests") if isinstance(config, dict) else None
    scoring = config.get("scoring") if isinstance(config, dict) else None
    if (
        not isinstance(tests, list)
        or len(tests) != 1
        or tests[0].get("name") != "rag_lexical_topk"
        or tests[0].get("image") != policy.image.mutable_tag
        or tests[0].get("network_disabled") is not True
        or "build_context" in tests[0]
        or scoring != {"method": "lexical_baseline", "match_threshold": 0.5}
    ):
        raise ImmutableEvaluationError("retained baseline config is not canonical")

    experiment_roots = sorted((root / "results").glob("*"))
    if len(experiment_roots) != 1:
        raise ImmutableEvaluationError("retained baseline experiment root is ambiguous")
    run_roots = sorted((experiment_roots[0] / "runs").glob("*"))
    if len(run_roots) != 1:
        raise ImmutableEvaluationError("retained baseline run root is ambiguous")
    run_root = run_roots[0]
    dataset_root = run_root / "input"
    corpus_root = dataset_root / "corpus"
    required_dataset = {
        "answers.jsonl",
        "config.yaml",
        "faq_support_audit.jsonl",
        "graph_edges.csv",
        "questions.jsonl",
    }
    if {path.name for path in dataset_root.iterdir() if path.is_file()} != required_dataset:
        raise ImmutableEvaluationError("retained dataset file inventory is incomplete")
    corpus_files = sorted(path for path in corpus_root.iterdir() if path.is_file())
    if len(corpus_files) != 470:
        raise ImmutableEvaluationError("retained corpus document count is not 470")
    question_count = _nonblank_lines(dataset_root / "questions.jsonl")
    answer_count = _nonblank_lines(dataset_root / "answers.jsonl")
    graph_edge_count = max(_nonblank_lines(dataset_root / "graph_edges.csv") - 1, 0)
    if (question_count, answer_count, graph_edge_count) != (32, 32, 753):
        raise ImmutableEvaluationError("retained Argo oracle counts changed")

    scores = json.loads((run_root / "scores.json").read_text(encoding="utf-8"))
    if scores.get("num_questions") != 32:
        raise ImmutableEvaluationError("retained result question count changed")
    started_at = datetime.fromisoformat(str(scores["started_at"]))
    completed_at = datetime.fromisoformat(str(scores["completed_at"]))
    complete_files = sorted(path for path in root.rglob("*") if path.is_file())
    dataset_files = sorted(path for path in dataset_root.rglob("*") if path.is_file())
    raw_files = sorted(
        path for path in (run_root / "container_output").rglob("*") if path.is_file()
    )
    normalized_files = sorted(
        [
            experiment_roots[0] / "summary.csv",
            experiment_roots[0] / "summary.md",
            *(path for path in run_root.iterdir() if path.is_file()),
        ]
    )
    dataset_inventory = _identities(dataset_files, dataset_root)
    complete_inventory = _identities(complete_files, root)
    raw_inventory = _identities(raw_files, root)
    normalized_inventory = _identities(normalized_files, root)
    scoring_hash = sha256_json(scoring)
    payload = {
        "schema_version": "docspectra.retained_baseline_lock.v1",
        "lock_id": stable_id(
            "retained_baseline_lock",
            {
                "complete_inventory_hash": sha256_json(
                    [item.model_dump(mode="json") for item in complete_inventory]
                ),
                "policy_hash": policy.manifest_hash,
            },
        ),
        "baseline_id": "S019-argo-development-baseline-approved",
        "development_only": True,
        "retained_root_name": "dist/s019/development-baseline-approved",
        "source_commit": ARGO_SOURCE_COMMIT,
        "source_docs_tree": ARGO_DOCS_TREE,
        "exporter_source_commit": PINNED_EXPORTER_COMMIT,
        "evaluator_commit": policy.retrieval_arena_commit,
        "evaluator_tree": policy.retrieval_arena_tree,
        "evaluator_clean_required": True,
        "image": policy.image,
        "immutable_evaluator_policy": policy,
        "immutable_evaluator_policy_hash": policy.manifest_hash,
        "reuse_requires_pre_post_observations": True,
        "historical_pre_run_observation_available": False,
        "retained_command": [
            "<pinned-retrieval-arena-python>",
            "-m",
            "retrieval_arena.cli",
            "run",
            "--config",
            "retrieval_config.yaml",
        ],
        "retained_configuration_hash": sha256_portable_file(config_path),
        "scoring_hash": scoring_hash,
        "dataset_root": dataset_root.relative_to(root).as_posix(),
        "dataset_inventory": dataset_inventory,
        "dataset_inventory_hash": sha256_json(
            [item.model_dump(mode="json") for item in dataset_inventory]
        ),
        "corpus_document_count": len(corpus_files),
        "question_count": question_count,
        "answer_count": answer_count,
        "graph_edge_count": graph_edge_count,
        "questions_sha256": sha256_file(dataset_root / "questions.jsonl"),
        "questions_jsonl_sha256": sha256_jsonl(dataset_root / "questions.jsonl"),
        "answers_sha256": sha256_file(dataset_root / "answers.jsonl"),
        "support_sha256": sha256_file(dataset_root / "faq_support_audit.jsonl"),
        "graph_sha256": sha256_file(dataset_root / "graph_edges.csv"),
        "stdout_path": "runner_stdout.txt",
        "stdout_sha256": sha256_file(root / "runner_stdout.txt"),
        "stderr_path": "runner_stderr.txt",
        "stderr_sha256": sha256_file(root / "runner_stderr.txt"),
        "raw_result_inventory": raw_inventory,
        "normalized_result_inventory": normalized_inventory,
        "complete_inventory": complete_inventory,
        "complete_inventory_hash": sha256_json(
            [item.model_dump(mode="json") for item in complete_inventory]
        ),
        "terminal_status": "completed",
        "return_code": 0,
        "started_at": started_at,
        "completed_at": completed_at,
        "metadata": {
            "legacy_config_used_mutable_tag": True,
            "reuse_requires_immutable_policy": True,
            "registered_input": False,
        },
    }
    return RetainedBaselineLock.model_validate(finalize_manifest(payload))


def verify_retained_baseline_lock(
    *,
    lock: RetainedBaselineLock,
    retained_root: str | Path,
    policy: ImmutableEvaluatorPolicy,
    evaluator_repository: str | Path | None = None,
    process_runner: ProcessRunner | None = None,
    source_environment: Mapping[str, str] | None = None,
) -> RetainedBaselineLock:
    """Verify a retained baseline without modifying or refreshing it."""

    validate_manifest_hash(lock)
    if lock.immutable_evaluator_policy_hash != policy.manifest_hash:
        raise ImmutableEvaluationError("baseline lock and immutable policy differ")
    try:
        rebuilt = build_retained_s019_baseline_lock(
            retained_root=retained_root,
            policy=policy,
        )
    except (OSError, ValueError, KeyError) as error:
        raise ImmutableEvaluationError(
            f"retained baseline artifact verification failed: {error}"
        ) from error
    if rebuilt != lock:
        raise ImmutableEvaluationError(
            "retained baseline has a missing, extra, changed, or reclassified artifact"
        )
    if evaluator_repository is not None:
        runner = process_runner or _default_process_runner
        environment = _sanitize_host_environment(policy, source_environment)
        before = _repository_observation(
            Path(evaluator_repository).expanduser().resolve(),
            runner=runner,
            environment=environment,
            policy=policy,
        )
        _validate_repository_observation(before, policy)
        after = _repository_observation(
            Path(evaluator_repository).expanduser().resolve(),
            runner=runner,
            environment=environment,
            policy=policy,
        )
        _validate_repository_observation(after, policy)
        if before != after:
            raise ImmutableEvaluationError(
                "evaluator repository changed during baseline verification"
            )
    return lock
from docspectra_capstone.git_subprocess import verification_git_executable
