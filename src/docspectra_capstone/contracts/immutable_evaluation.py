"""Typed contracts for immutable development evaluator execution."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from .base import ContractModel
from .development_evaluation import DatasetFileIdentity

SHA256_PATTERN = r"^[0-9a-f]{64}$"
SHA256_PREFIX_PATTERN = r"^sha256:[0-9a-f]{64}$"
GIT_OBJECT_PATTERN = r"^[0-9a-f]{40,64}$"
IMMUTABLE_IMAGE_PATTERN = r"^[^:@\s]+(?:/[^:@\s]+)+@sha256:[0-9a-f]{64}$"


class LockedImageIdentity(ContractModel):
    repository: str
    mutable_tag: str
    repository_digest: str = Field(pattern=SHA256_PREFIX_PATTERN)
    immutable_reference: str = Field(pattern=IMMUTABLE_IMAGE_PATTERN)
    observed_image_id: str = Field(pattern=SHA256_PREFIX_PATTERN)
    platform: Literal["linux/amd64", "linux/arm64"]
    configuration_digest: str = Field(pattern=SHA256_PREFIX_PATTERN)
    descriptor_media_type: Literal["application/vnd.oci.image.index.v1+json"]
    descriptor_digest: str = Field(pattern=SHA256_PREFIX_PATTERN)
    descriptor_size_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_identity(self) -> "LockedImageIdentity":
        expected = f"{self.repository}@{self.repository_digest}"
        if self.immutable_reference != expected:
            raise ValueError("immutable image reference must bind the repository digest")
        if self.mutable_tag != f"{self.repository}:latest":
            raise ValueError("mutable tag must be the tracked repository latest tag")
        if self.observed_image_id != self.configuration_digest:
            raise ValueError("Docker image ID must equal the configuration digest")
        if self.descriptor_digest != self.repository_digest:
            raise ValueError("OCI descriptor must equal the repository digest")
        return self


class ImmutableEnvironmentPolicy(ContractModel):
    inherit_host_environment: Literal[False]
    fixed_container_environment: dict[str, str]
    allowed_host_environment: list[str]
    forbidden_name_fragments: list[str]

    @model_validator(mode="after")
    def validate_environment(self) -> "ImmutableEnvironmentPolicy":
        for name in ("allowed_host_environment", "forbidden_name_fragments"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        if set(self.fixed_container_environment) != {
            "HOME",
            "LANG",
            "LC_ALL",
            "PYTHONHASHSEED",
        }:
            raise ValueError("container environment must use the exact canonical keys")
        return self


class ImmutableEvaluatorPolicy(ContractModel):
    schema_version: str = "docspectra.immutable_evaluator_policy.v1"
    policy_id: str
    development_only: Literal[True]
    retrieval_arena_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    retrieval_arena_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    require_clean_repository: Literal[True]
    image: LockedImageIdentity
    docker_executable: Literal["docker"]
    allowed_docker_operations: list[str]
    forbidden_docker_operations: list[str]
    pull_policy: Literal["never"]
    network_mode: Literal["none"]
    root_filesystem_read_only: Literal[True]
    input_mount_read_only: Literal[True]
    config_mount_read_only: Literal[True]
    output_mount_read_only: Literal[False]
    container_name_prefix: str = Field(pattern=r"^docspectra-[a-z0-9-]+-$")
    owner_label: str = Field(pattern=r"^docspectra\.owner=[a-z0-9-]+$")
    timeout_seconds: float = Field(gt=0.0, le=3600.0)
    termination_grace_seconds: float = Field(gt=0.0, le=60.0)
    new_process_group: Literal[True]
    environment: ImmutableEnvironmentPolicy
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_policy(self) -> "ImmutableEvaluatorPolicy":
        if self.allowed_docker_operations != [
            "image inspect",
            "rm",
            "run",
        ]:
            raise ValueError("allowed Docker operations are not canonical")
        required_forbidden = {
            "build",
            "commit",
            "create",
            "import",
            "load",
            "login",
            "logout",
            "pull",
            "push",
            "rmi",
            "save",
            "tag",
            "system prune",
        }
        if set(self.forbidden_docker_operations) != required_forbidden:
            raise ValueError("forbidden Docker operations are not canonical")
        if self.forbidden_docker_operations != sorted(required_forbidden):
            raise ValueError("forbidden Docker operations must be sorted")
        return self


class EvaluatorRepositoryObservation(ContractModel):
    commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    clean: bool
    status_sha256: str = Field(pattern=SHA256_PATTERN)


class LocalImageObservation(ContractModel):
    inspected_reference: str
    image_id: str = Field(pattern=SHA256_PREFIX_PATTERN)
    repository_digests: list[str]
    repository_tags: list[str]
    operating_system: str
    architecture: str
    platform: str
    configuration_digest: str = Field(pattern=SHA256_PREFIX_PATTERN)
    descriptor_media_type: str
    descriptor_digest: str = Field(pattern=SHA256_PREFIX_PATTERN)
    descriptor_size_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_lists(self) -> "LocalImageObservation":
        for name in ("repository_digests", "repository_tags"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        if self.platform != f"{self.operating_system}/{self.architecture}":
            raise ValueError("image platform fields disagree")
        if self.image_id != self.configuration_digest:
            raise ValueError("observed image ID must equal configuration digest")
        return self


class ContainerCleanupObservation(ContractModel):
    container_name: str
    owned: bool
    attempted: bool
    removed: bool
    exit_status: int | None = None
    reason: str


class ImmutableEvaluatorExecutionManifest(ContractModel):
    schema_version: str = "docspectra.immutable_evaluator_execution.v1"
    invocation_id: str
    policy_hash: str = Field(pattern=SHA256_PATTERN)
    evaluator_repository: str
    dataset_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    config_hash: str = Field(pattern=SHA256_PATTERN)
    command: list[str]
    sanitized_host_environment_keys: list[str]
    container_environment: dict[str, str]
    container_name: str
    pre_repository: EvaluatorRepositoryObservation
    post_repository: EvaluatorRepositoryObservation
    pre_image: LocalImageObservation
    post_image: LocalImageObservation
    pre_tag_image: LocalImageObservation
    post_tag_image: LocalImageObservation
    process_exit_status: int | None
    timed_out: bool
    observations_match: bool
    failure_reason: str | None = None
    stdout_sha256: str = Field(pattern=SHA256_PATTERN)
    stderr_sha256: str = Field(pattern=SHA256_PATTERN)
    cleanup: ContainerCleanupObservation
    started_at: datetime
    completed_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_terminal(self) -> "ImmutableEvaluatorExecutionManifest":
        if self.sanitized_host_environment_keys != sorted(
            set(self.sanitized_host_environment_keys)
        ):
            raise ValueError("sanitized environment keys must be sorted and unique")
        failed = (
            self.process_exit_status != 0
            or self.timed_out
            or not self.observations_match
            or not self.cleanup.removed
        )
        if failed != bool(self.failure_reason):
            raise ValueError("failed execution requires exactly one failure reason")
        if not self.cleanup.owned:
            raise ValueError("cleanup observation must refer to an owned container")
        return self


class RetainedBaselineLock(ContractModel):
    schema_version: str = "docspectra.retained_baseline_lock.v1"
    lock_id: str
    baseline_id: str
    development_only: Literal[True]
    retained_root_name: str
    source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    source_docs_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    exporter_source_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    evaluator_commit: str = Field(pattern=GIT_OBJECT_PATTERN)
    evaluator_tree: str = Field(pattern=GIT_OBJECT_PATTERN)
    evaluator_clean_required: Literal[True]
    image: LockedImageIdentity
    immutable_evaluator_policy: ImmutableEvaluatorPolicy
    immutable_evaluator_policy_hash: str = Field(pattern=SHA256_PATTERN)
    reuse_requires_pre_post_observations: Literal[True]
    historical_pre_run_observation_available: Literal[False]
    retained_command: list[str]
    retained_configuration_hash: str = Field(pattern=SHA256_PATTERN)
    scoring_hash: str = Field(pattern=SHA256_PATTERN)
    dataset_root: str
    dataset_inventory: list[DatasetFileIdentity]
    dataset_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    corpus_document_count: int = Field(ge=0)
    question_count: int = Field(ge=0)
    answer_count: int = Field(ge=0)
    graph_edge_count: int = Field(ge=0)
    questions_sha256: str = Field(pattern=SHA256_PATTERN)
    questions_jsonl_sha256: str = Field(pattern=SHA256_PATTERN)
    answers_sha256: str = Field(pattern=SHA256_PATTERN)
    support_sha256: str = Field(pattern=SHA256_PATTERN)
    graph_sha256: str = Field(pattern=SHA256_PATTERN)
    stdout_path: str
    stdout_sha256: str = Field(pattern=SHA256_PATTERN)
    stderr_path: str
    stderr_sha256: str = Field(pattern=SHA256_PATTERN)
    raw_result_inventory: list[DatasetFileIdentity]
    normalized_result_inventory: list[DatasetFileIdentity]
    complete_inventory: list[DatasetFileIdentity]
    complete_inventory_hash: str = Field(pattern=SHA256_PATTERN)
    terminal_status: Literal["completed"]
    return_code: Literal[0]
    started_at: datetime
    completed_at: datetime
    manifest_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def validate_lock(self) -> "RetainedBaselineLock":
        for name in (
            "dataset_inventory",
            "raw_result_inventory",
            "normalized_result_inventory",
            "complete_inventory",
        ):
            values = getattr(self, name)
            paths = [item.path for item in values]
            if paths != sorted(set(paths)):
                raise ValueError(f"{name} must be path-sorted and unique")
        if self.question_count != self.answer_count:
            raise ValueError("question and answer counts must match")
        if (
            self.immutable_evaluator_policy.manifest_hash
            != self.immutable_evaluator_policy_hash
        ):
            raise ValueError("embedded immutable policy hash differs from lock")
        if self.image != self.immutable_evaluator_policy.image:
            raise ValueError("baseline image identity differs from immutable policy")
        if self.completed_at < self.started_at:
            raise ValueError("baseline completion precedes start")
        return self
