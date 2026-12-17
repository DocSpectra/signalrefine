"""Deterministic compiler for frozen S019d execution identities."""

from __future__ import annotations

import json
import os
import stat
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

import yaml

from docspectra_capstone.artifacts import (
    finalize_manifest,
    sha256_file,
    sha256_json,
    write_json,
)
from docspectra_capstone.contracts.experiment_identity import (
    ExperimentDependencyIdentity,
    ExperimentExecutionIdentity,
    ExperimentIdentityPlan,
    ExperimentReadinessFixtureProvenance,
    ExperimentSeedBlock,
    IdentityDerivationEdge,
)
from docspectra_capstone.contracts.workflow import CANONICAL_CONDITION_ORDER
from docspectra_capstone.representation import (
    RepresentationError,
    load_portable_json,
    load_portable_yaml,
    read_portable_artifact,
    sha256_portable_file,
)
from docspectra_capstone.workflow.engine import WorkflowError, load_workflow_config


CANONICAL_EXECUTION_CONDITIONS = tuple(
    condition.value for condition in CANONICAL_CONDITION_ORDER
)
_PATH_FIELDS = (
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
_GLOBAL_DEPENDENCIES = (
    "configs/development_evaluator_policy.yaml",
    "configs/immutable_development_evaluator_policy.yaml",
    "configs/pinned_cikm_exporter.yaml",
    "configs/baselines/s019_argo_development_baseline.lock.json",
)
_ALLOWLIST = (
    "run_id",
    "created_at",
    "metadata.paired_seed",
    "metadata.seed_ordinal",
    "metadata.seed_derivation_hash",
    "workflow_model_policy",
    "workflow_model_policy.policy_id",
    "workflow_model_policy.seed",
)


class IdentityPlanError(ValueError):
    """Raised when frozen inputs cannot compile to a safe identity plan."""


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = load_portable_yaml(path)
    except RepresentationError as error:
        raise IdentityPlanError(f"invalid UTF-8 YAML dependency {path}: {error}") from error
    if not isinstance(value, dict):
        raise IdentityPlanError(f"YAML dependency must contain an object: {path}")
    return value


def _project_root(config_path: Path) -> Path:
    for parent in (config_path.parent, *config_path.parents):
        if (parent / "pyproject.toml").is_file():
            return parent.resolve()
    for parent in config_path.parents:
        if parent.name == "configs":
            return parent.parent.resolve()
    raise IdentityPlanError(f"cannot identify project root for {config_path}")


def _has_reparse_point(path: Path) -> bool:
    attributes = getattr(path.stat(), "st_file_attributes", 0)
    marker = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(attributes & marker)


def _assert_safe_path(path: Path, root: Path) -> Path:
    unresolved = Path(os.path.abspath(path))
    try:
        unresolved.relative_to(root)
    except ValueError as error:
        raise IdentityPlanError(f"dependency escapes project root: {path}") from error
    current = root
    for part in unresolved.relative_to(root).parts:
        if not current.is_dir():
            break
        names = {item.name for item in current.iterdir()}
        if part not in names:
            raise IdentityPlanError(f"dependency path has missing or wrong-case component: {path}")
        current = current / part
        if current.is_symlink() or _has_reparse_point(current):
            raise IdentityPlanError(f"symlink/reparse dependencies are forbidden: {path}")
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise IdentityPlanError(f"resolved dependency escapes project root: {path}") from error
    return resolved


def _logical(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _dependency_files(
    config_path: Path,
    payload: dict[str, Any],
    root: Path,
    global_dependencies: tuple[str, ...] | None = None,
) -> list[tuple[Path, str, str]]:
    declared: list[tuple[Path, str, str]] = [
        (config_path, _logical(config_path, root), "workflow_config")
    ]
    declaring = _logical(config_path, root)
    for key in _PATH_FIELDS:
        candidate = _assert_safe_path(config_path.parent / str(payload[key]), root)
        declared.append((candidate, declaring, key))
    for condition, relative in payload["lane_configs"].items():
        candidate = _assert_safe_path(config_path.parent / str(relative), root)
        declared.append((candidate, declaring, f"lane_configs.{condition}"))
    source = _assert_safe_path(config_path.parent / str(payload["source_fixture"]), root)
    if not source.is_dir():
        raise IdentityPlanError(f"source_fixture is not a directory: {source}")
    for candidate in sorted(path for path in source.rglob("*") if path.is_file()):
        safe = _assert_safe_path(candidate, root)
        declared.append((safe, declaring, "source_fixture"))
    if global_dependencies is not None or (root / "pyproject.toml").is_file():
        for relative in (_GLOBAL_DEPENDENCIES if global_dependencies is None else global_dependencies):
            candidate = _assert_safe_path(root / relative, root)
            declared.append((candidate, declaring, "global_policy"))
    for candidate, _, _ in declared:
        if not candidate.is_file():
            raise IdentityPlanError(f"declared dependency is not a file: {candidate}")
    return declared


def _scrub_config(payload: dict[str, Any]) -> dict[str, Any]:
    value = deepcopy(payload)
    value.pop("run_id", None)
    value.pop("created_at", None)
    value.pop("workflow_model_policy", None)
    metadata = value.get("metadata", {})
    for field in ("paired_seed", "seed_ordinal", "seed_derivation_hash"):
        metadata.pop(field, None)
    return value


def _scrub_model_policy(payload: dict[str, Any]) -> dict[str, Any]:
    value = deepcopy(payload)
    value.pop("policy_id", None)
    value.pop("seed", None)
    return value


def _edge(
    *,
    edge_id: str,
    edge_kind: str,
    input_hashes: Iterable[str],
    output_identity: str,
) -> IdentityDerivationEdge:
    inputs = list(input_hashes)
    payload = {
        "edge_id": edge_id,
        "edge_kind": edge_kind,
        "input_hashes": inputs,
        "output_identity": output_identity,
    }
    return IdentityDerivationEdge(
        **payload,
        edge_hash=sha256_json(payload),
    )


def compile_experiment_identity_plan(
    config_paths: Iterable[str | Path],
    output_path: str | Path | None = None,
    *,
    expected_plan: ExperimentIdentityPlan | None = None,
    plan_id: str = "s019d-three-seed-seven-condition-identity-plan-v1",
    global_dependencies: tuple[str, ...] | None = None,
) -> ExperimentIdentityPlan:
    """Compile exact workflow sources into ordered, content-addressed identities."""

    paths = [Path(path).absolute() for path in config_paths]
    if not paths:
        raise IdentityPlanError("at least one workflow config is required")
    roots = {_project_root(path) for path in paths}
    if len(roots) != 1:
        raise IdentityPlanError("all workflow configs must share one project root")
    root = roots.pop()
    paths = [_assert_safe_path(path, root) for path in paths]

    sources: list[tuple[Path, dict[str, Any], Any, int, dict[str, Any]]] = []
    seen_seeds: set[int] = set()
    seen_run_ids: set[str] = set()
    invariant_config: dict[str, Any] | None = None
    invariant_policy: dict[str, Any] | None = None
    for path in paths:
        payload = _read_yaml(path)
        try:
            loaded = load_workflow_config(path)
        except WorkflowError as error:
            raise IdentityPlanError(str(error)) from error
        if [item.value for item in loaded.source.conditions] != list(
            CANONICAL_EXECUTION_CONDITIONS
        ):
            raise IdentityPlanError(f"noncanonical condition inventory: {path}")
        seed = payload.get("metadata", {}).get("paired_seed")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise IdentityPlanError(f"metadata.paired_seed must be a nonnegative integer: {path}")
        if seed in seen_seeds or loaded.source.run_id in seen_run_ids:
            raise IdentityPlanError("seed and run_id values must be unique across blocks")
        seen_seeds.add(seed)
        seen_run_ids.add(loaded.source.run_id)
        model_path = _assert_safe_path(
            path.parent / loaded.source.workflow_model_policy, root
        )
        model_policy = _read_yaml(model_path)
        if model_policy.get("seed") != seed:
            raise IdentityPlanError(f"workflow model policy seed mismatch: {model_path}")
        if str(seed) not in str(model_policy.get("policy_id", "")):
            raise IdentityPlanError(f"workflow model policy_id does not identify seed: {model_path}")
        scrubbed_config = _scrub_config(payload)
        scrubbed_policy = _scrub_model_policy(model_policy)
        if invariant_config is None:
            invariant_config = scrubbed_config
            invariant_policy = scrubbed_policy
        elif scrubbed_config != invariant_config or scrubbed_policy != invariant_policy:
            raise IdentityPlanError("unauthorized cross-seed scientific configuration drift")
        sources.append((path, payload, loaded, seed, model_policy))

    dependencies_by_path: dict[str, ExperimentDependencyIdentity] = {}
    block_dependencies: list[dict[str, str]] = []
    for path, payload, _, _, _ in sources:
        hashes: dict[str, str] = {}
        for candidate, declaring, kind in _dependency_files(path, payload, root, global_dependencies):
            logical = _logical(candidate, root)
            artifact = read_portable_artifact(candidate)
            digest = sha256_portable_file(candidate)
            hashes[logical] = digest
            identity = ExperimentDependencyIdentity(
                path=logical,
                declaring_path=declaring,
                kind=kind,
                size_bytes=len(artifact.data),
                sha256=digest,
            )
            previous = dependencies_by_path.get(logical)
            if previous is not None and previous.sha256 != digest:
                raise IdentityPlanError(f"dependency changed during compilation: {logical}")
            dependencies_by_path[logical] = identity
        block_dependencies.append(dict(sorted(hashes.items())))

    blocks: list[ExperimentSeedBlock] = []
    executions: list[ExperimentExecutionIdentity] = []
    for block_ordinal, ((path, _, loaded, seed, model_policy), dependency_hashes) in enumerate(
        zip(sources, block_dependencies, strict=True)
    ):
        block_id = f"seed-{seed}"
        model_path = _assert_safe_path(path.parent / loaded.source.workflow_model_policy, root)
        model_hash = sha256_portable_file(model_path)
        block_executions: list[ExperimentExecutionIdentity] = []
        common_inputs = [loaded.config_hash, model_hash, *dependency_hashes.values()]
        for ordinal, condition in enumerate(CANONICAL_EXECUTION_CONDITIONS):
            execution_id = f"{loaded.source.run_id}-{condition}"
            edges = [
                _edge(
                    edge_id=f"{execution_id}:config-to-block",
                    edge_kind="frozen_config_compilation",
                    input_hashes=common_inputs,
                    output_identity=block_id,
                ),
                _edge(
                    edge_id=f"{execution_id}:block-to-execution",
                    edge_kind="ordered_condition_specialization",
                    input_hashes=[sha256_json({"block_id": block_id, "ordinal": ordinal})],
                    output_identity=execution_id,
                ),
            ]
            identity_payload = {
                "execution_id": execution_id,
                "block_id": block_id,
                "seed": seed,
                "ordinal": ordinal,
                "condition": condition,
                "run_id": loaded.source.run_id,
                "config_hash": loaded.config_hash,
                "model_policy_hash": model_hash,
                "dependency_hashes": dependency_hashes,
                "derivation_edges": [item.model_dump(mode="json") for item in edges],
            }
            execution = ExperimentExecutionIdentity(
                **identity_payload,
                identity_hash=sha256_json(identity_payload),
            )
            block_executions.append(execution)
            executions.append(execution)
        blocks.append(
            ExperimentSeedBlock(
                block_id=block_id,
                seed=seed,
                run_id=loaded.source.run_id,
                config_path=_logical(path, root),
                config_hash=loaded.config_hash,
                workflow_model_policy_path=_logical(model_path, root),
                workflow_model_policy_hash=model_hash,
                executions=block_executions,
            )
        )

    payload = {
        "schema_version": "docspectra.experiment_identity_plan.v1",
        "plan_id": plan_id,
        "canonical_conditions": list(CANONICAL_EXECUTION_CONDITIONS),
        "cross_seed_invariance_allowlist": list(_ALLOWLIST),
        "dependencies": [
            dependencies_by_path[key] for key in sorted(dependencies_by_path)
        ],
        "blocks": blocks,
        "executions": executions,
        "metadata": {
            "compiler_mode": "no_side_effects_except_requested_plan_output",
            "block_count": len(blocks),
            "execution_count": len(executions),
        },
    }
    plan = ExperimentIdentityPlan.model_validate(finalize_manifest(payload))
    if expected_plan is not None and plan.manifest_hash != expected_plan.manifest_hash:
        raise IdentityPlanError(
            "compiled plan does not match the expected frozen plan "
            f"({plan.manifest_hash} != {expected_plan.manifest_hash})"
        )
    if output_path is not None:
        write_json(output_path, plan)
    return plan


def verify_fixture_provenance(
    provenance_path: str | Path,
    project_root: str | Path,
) -> ExperimentReadinessFixtureProvenance:
    """Verify every retained input named by the minimized readiness fixture."""

    path = Path(provenance_path)
    root = Path(project_root).resolve()
    try:
        payload = load_portable_json(path)
        provenance = ExperimentReadinessFixtureProvenance.model_validate(payload)
    except (OSError, ValueError, RepresentationError) as error:
        raise IdentityPlanError(f"invalid fixture provenance: {error}") from error
    if sha256_json(provenance.minimization_policy) != provenance.minimization_policy_hash:
        raise IdentityPlanError("fixture minimization policy hash mismatch")
    body = dict(payload)
    body.pop("provenance_hash", None)
    body.pop("metadata", None)
    if sha256_json(body) != provenance.provenance_hash:
        raise IdentityPlanError("fixture provenance self-hash mismatch")
    for source in provenance.retained_sources:
        candidate = _assert_safe_path(root / source.path, root)
        if (
            not candidate.is_file()
            or sha256_portable_file(candidate) != source.sha256
        ):
            raise IdentityPlanError(f"retained fixture source drift: {source.path}")
    identities = provenance.expected_typed_identities
    if identities.get("upstream_commit") == identities.get("translated_execution_commit"):
        raise IdentityPlanError("upstream and translated execution identities must remain unequal")
    return provenance
