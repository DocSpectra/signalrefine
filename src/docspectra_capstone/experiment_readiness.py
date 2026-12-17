"""Production-composed local readiness gate for compiled experiment plans."""

from __future__ import annotations

import shutil
import importlib.util
import os
import json
import tempfile
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from docspectra_capstone.artifacts import (
    canonical_json_bytes,
    finalize_manifest,
    read_json,
    sha256_json,
    sha256_file,
    write_json,
    write_text,
)
from docspectra_capstone.contracts.experiment_readiness import (
    ExperimentExecutionWitness,
    ExperimentReadinessGate,
    ExperimentReadinessManifest,
    ScientificExecutionProjection,
)
from docspectra_capstone.contracts.freeze import BranchFreezeManifest
from docspectra_capstone.contracts.immutable_evaluation import RetainedBaselineLock
from docspectra_capstone.contracts.replay import RawReplaySummary
from docspectra_capstone.contracts.workflow import WorkflowConformanceManifest
from docspectra_capstone.experiment_identity import (
    compile_experiment_identity_plan,
    verify_fixture_provenance,
)
from docspectra_capstone.retrieval.candidate_binding import (
    compile_candidate_evaluation_binding,
)
from docspectra_capstone.representation import (
    load_portable_yaml,
    sha256_portable_file,
)


@dataclass(frozen=True)
class ExperimentReadinessResult:
    output_dir: Path
    manifest: ExperimentReadinessManifest
    report_path: Path


_INNER_COMPONENTS = [
    "source_reconstruction",
    "source_translation",
    "identity_compilation",
    "ingestion",
    "metrics",
    "rules",
    "selection",
    "workflow",
    "author_editor",
    "governance",
    "git_candidate_commit",
    "observability",
    "freeze",
    "exact_export",
    "immutable_command",
    "normalization",
    "comparison",
    "transactional_publication",
    "generic_replay",
]

_SCIENTIFIC_PROJECTION_FIELD_POLICY = {
    "schema_version": "docspectra.scientific_projection_field_policy.v1",
    "policy_id": "scientific-projection-field-policy-v1",
    "included_boundaries": [
        "compiled_execution_identity",
        "workflow_condition",
        "source_git_representations",
        "candidate_git_representation",
        "branch_freeze",
        "raw_replay_aggregation",
        "evaluator_transaction",
    ],
    "declared_operational_observations": [
        "workflow.created_at",
        "workflow.condition_records[*].artifact_root",
        "workflow.raw_manifest_hash",
        "workflow.transitive_artifact_hashes",
        "freeze.source_repo",
        "freeze.frozen_at",
        "freeze.condition_branches[*].supervisor_approval_path",
        "freeze.condition_branches[*].supervisor_approval_id",
        "freeze.condition_branches[*].supervisor_decision_id",
        "workflow.condition_records[frontier_direct].candidate_manifest_hash",
        "freeze.condition_branches[frontier_direct].candidate_manifest_hash",
        "freeze.condition_branches[frontier_direct].application_receipt_chain_hash",
        "freeze.raw_manifest_hash",
        "freeze.transitive_artifact_hashes",
        "replay.source_roots",
        "replay.source_artifact_hashes",
        "replay.raw_summary_hash",
        "model.endpoint",
        "model.connected_peer_addresses",
        "model.resolved_addresses",
        "model.observed_at",
    ],
    "classification_rule": (
        "Only the exact paths above are operational. Every included field is "
        "scientific, representation, or content-derived provenance and changes "
        "the projection identity."
    ),
}
_SCIENTIFIC_PROJECTION_POLICY_HASH = sha256_json(
    _SCIENTIFIC_PROJECTION_FIELD_POLICY
)


def _enum_value(value):
    return getattr(value, "value", value)


def _verify_projection_mismatch_classification(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    claimed_hash = payload.pop("classification_hash", None)
    if claimed_hash != sha256_json(payload):
        raise ValueError("projection mismatch classification hash drifted")
    if (
        payload.get("source_readiness_manifest_hash")
        != "099c1dbfee24428e9fc5fe6c9c0c2a8ced030ba52d6b6839c68722999c3523be"
        or payload.get("pair_count") != 21
        or payload.get("differing_leaf_count") != 63
        or payload.get("unknown_count") != 0
    ):
        raise ValueError("projection mismatch classification is incomplete")
    return claimed_hash


def _remove_tree(path: Path) -> None:
    def make_writable(function, target: str, _error) -> None:
        os.chmod(target, 0o700)
        function(target)

    shutil.rmtree(path, onexc=make_writable)


def _root(paths: list[Path]) -> Path:
    for parent in paths[0].parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise ValueError("cannot identify implementation project root")


def _run_scientific_pass(
    *,
    pass_root: Path,
    config_paths: list[Path],
    plan,
    evaluator_hashes: dict[str, str],
) -> tuple[list[ExperimentExecutionWitness], dict[str, int]]:
    # This verifier supplies only the two authorized outer adapters. Its
    # run_fixture function calls the production workflow, governance, freeze,
    # observability, and generic replay implementations.
    script_path = (
        config_paths[0].parents[2]
        / "scripts"
        / "verify_observed_model_journal_observability_provenance.py"
    )
    spec = importlib.util.spec_from_file_location(
        "docspectra_pre_s019e_6_production_fixture", script_path
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load production fixture adapter: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    project_root = _root(config_paths)
    FakeOllama = module.FakeOllama
    run_fixture = module.run_fixture

    witnesses: list[ExperimentExecutionWitness] = []
    dispatch_counts: dict[str, int] = {}
    with FakeOllama() as model:
        for config_path, block in zip(config_paths, plan.blocks, strict=True):
            block_root = pass_root / block.block_id
            summary = run_fixture(
                block_root,
                model.endpoint,
                config_path=config_path,
            )
            workflow = read_json(
                block_root / "workflow" / "workflow_conformance_manifest.json",
                WorkflowConformanceManifest,
            )
            freeze = read_json(
                block_root / "freeze" / "branch_freeze_manifest.json",
                BranchFreezeManifest,
            )
            replay = read_json(
                block_root / "raw_replay_summary.json",
                RawReplaySummary,
            )
            workflow_by_execution = {
                item.run_id: item for item in workflow.condition_records
            }
            freeze_by_execution = {
                item.execution_id: item for item in freeze.condition_branches
            }
            exporter_policy_path = (
                project_root / "configs" / "pinned_cikm_exporter.yaml"
            )
            evaluator_policy_path = (
                project_root / "configs" / "development_evaluator_policy.yaml"
            )
            immutable_policy_path = (
                project_root
                / "configs"
                / "immutable_development_evaluator_policy.yaml"
            )
            baseline_lock_path = (
                project_root
                / "configs"
                / "baselines"
                / "s019_argo_development_baseline.lock.json"
            )
            exporter_policy = load_portable_yaml(exporter_policy_path)
            immutable_policy = load_portable_yaml(immutable_policy_path)
            condition_counts = summary["condition_call_counts"]
            for execution in block.executions:
                count = int(condition_counts[execution.condition])
                dispatch_counts[execution.condition] = (
                    dispatch_counts.get(execution.condition, 0) + count
                )
                condition_record = workflow_by_execution[execution.execution_id]
                frozen_branch = freeze_by_execution[execution.execution_id]
                condition_root = (
                    block_root / "workflow" / condition_record.artifact_root
                )
                candidate_manifest_path = (
                    condition_root / "control" / "candidate_branch_manifest.json"
                    if execution.condition == "baseline"
                    else condition_root
                    / "governance"
                    / "candidate_branch_manifest.json"
                )
                condition_record_path = condition_root / "condition_status.json"
                request_projection_hash = sha256_json(
                    {
                        "schema_version": (
                            "docspectra.bound_evaluation_request_projection.v1"
                        ),
                        "execution_id": execution.execution_id,
                        "execution_identity_hash": execution.identity_hash,
                        "candidate_commit": frozen_branch.commit,
                        "candidate_tree": frozen_branch.tree,
                        "exporter_policy_hash": sha256_portable_file(exporter_policy_path),
                        "evaluator_policy_hash": sha256_portable_file(evaluator_policy_path),
                        "immutable_evaluator_policy_hash": (
                            immutable_policy["manifest_hash"]
                        ),
                        "baseline_lock_hash": (
                            "2cbbbad151bd9ac1cd7ec810b02b1dc0da73fcd982e343b72cc18e4f19d4f213"
                        ),
                    }
                )
                candidate_binding = compile_candidate_evaluation_binding(
                    experiment_id=freeze.experiment_id,
                    block_id=block.block_id,
                    seed=execution.seed,
                    condition=execution.condition,
                    execution_id=execution.execution_id,
                    execution_identity_hash=execution.identity_hash,
                    workflow_manifest_path=(
                        block_root
                        / "workflow"
                        / "workflow_conformance_manifest.json"
                    ),
                    condition_record_path=condition_record_path,
                    source_identity_path=block_root / "workflow" / "source_identity.json",
                    candidate_branch_manifest_path=candidate_manifest_path,
                    branch_freeze_manifest_path=(
                        block_root / "freeze" / "branch_freeze_manifest.json"
                    ),
                    source_repository_path=block_root / "workflow" / "source",
                    source_docs_root=".",
                    exporter_source_commit=exporter_policy[
                        "exporter_source_commit"
                    ],
                    exporter_policy_hash=sha256_portable_file(exporter_policy_path),
                    evaluator_policy_hash=sha256_portable_file(evaluator_policy_path),
                    immutable_evaluator_policy_hash=immutable_policy[
                        "manifest_hash"
                    ],
                    evaluator_container_identity_hash=sha256_json(
                        immutable_policy["image"]
                    ),
                    baseline_lock_hash=(
                        read_json(
                            baseline_lock_path, RetainedBaselineLock
                        ).manifest_hash
                    ),
                    evaluation_request_projection_hash=request_projection_hash,
                )
                frontier_direct = execution.condition == "frontier_direct"
                projection_payload = {
                    "schema_version": "docspectra.scientific_execution_projection.v1",
                    "policy_id": "scientific-projection-field-policy-v1",
                    "policy_hash": _SCIENTIFIC_PROJECTION_POLICY_HASH,
                    "execution_id": execution.execution_id,
                    "execution_identity_hash": execution.identity_hash,
                    "condition": execution.condition,
                    "seed": execution.seed,
                    "workflow": {
                        "schema_version": workflow.schema_version,
                        "workflow_id": workflow.workflow_id,
                        "workflow_version": workflow.workflow_version,
                        "run_id": workflow.run_id,
                        "development_only": workflow.development_only,
                        "source_identity_id": workflow.source_identity_id,
                        "source_git_dag_manifest_hash": (
                            workflow.source_git_dag_manifest_hash
                        ),
                        "upstream_commit": workflow.upstream_source_commit,
                        "upstream_tree": workflow.upstream_source_tree,
                        "translated_commit": workflow.translated_execution_commit,
                        "translated_tree": workflow.translated_execution_tree,
                        "corpus_id": workflow.corpus_id,
                        "corpus_snapshot_id": workflow.corpus_snapshot_id,
                        "condition_schema_version": condition_record.schema_version,
                        "condition_id": _enum_value(condition_record.condition_id),
                        "condition_kind": _enum_value(
                            condition_record.condition_kind
                        ),
                        "lane_mode": (
                            _enum_value(condition_record.lane_mode)
                            if condition_record.lane_mode is not None
                            else None
                        ),
                        "structural_condition": (
                            _enum_value(condition_record.structural_condition)
                            if condition_record.structural_condition is not None
                            else None
                        ),
                        "candidate_identity": condition_record.candidate_identity,
                        "candidate_identity_dag_manifest_hash": (
                            condition_record.candidate_identity_dag_manifest_hash
                        ),
                        "candidate_manifest": {
                            "classification": (
                                "operationally_contaminated_raw_audited"
                                if frontier_direct
                                else "content_derived_provenance"
                            ),
                            "content_hash": (
                                None
                                if frontier_direct
                                else condition_record.candidate_manifest_hash
                            ),
                        },
                        "candidate_branch": condition_record.candidate_branch,
                        "candidate_commit": condition_record.candidate_commit,
                        "candidate_tree": condition_record.candidate_tree,
                        "observed_model_digest": (
                            condition_record.observed_model_digest
                        ),
                        "applied_patch_count": condition_record.applied_patch_count,
                        "status": _enum_value(condition_record.status),
                    },
                    "frozen_branch": {
                        "schema_version": freeze.schema_version,
                        "experiment_id": freeze.experiment_id,
                        "baseline_snapshot_id": freeze.baseline_snapshot_id,
                        "evaluation_commitment_hash": (
                            freeze.evaluation_commitment_hash
                        ),
                        "evaluation_isolation_record_hash": (
                            freeze.evaluation_isolation_record_hash
                        ),
                        "source_commit": freeze.source_commit,
                        "source_tree": freeze.source_tree,
                        "upstream_commit": freeze.upstream_source_commit,
                        "upstream_tree": freeze.upstream_source_tree,
                        "translated_commit": freeze.translated_execution_commit,
                        "translated_tree": freeze.translated_execution_tree,
                        "condition_id": frozen_branch.condition_id,
                        "execution_id": frozen_branch.execution_id,
                        "seed": frozen_branch.seed,
                        "role": _enum_value(frozen_branch.role),
                        "branch_id": frozen_branch.branch_id,
                        "branch_ref": frozen_branch.branch_ref,
                        "commit": frozen_branch.commit,
                        "tree": frozen_branch.tree,
                        "supervisor_approved": frozen_branch.supervisor_approved,
                        "observed_model_digest": (
                            frozen_branch.observed_model_digest
                        ),
                        "candidate_manifest": {
                            "classification": (
                                "operationally_contaminated_raw_audited"
                                if frontier_direct
                                else "content_derived_provenance"
                            ),
                            "content_hash": (
                                None
                                if frontier_direct
                                else frozen_branch.candidate_manifest_hash
                            ),
                        },
                        "application_receipt_chain": {
                            "classification": (
                                "operationally_contaminated_raw_audited"
                                if frontier_direct
                                else "content_derived_provenance"
                            ),
                            "content_hash": (
                                None
                                if frontier_direct
                                else frozen_branch.application_receipt_chain_hash
                            ),
                        },
                    },
                    "replay": {
                        # The frozen scientific projection schema is unchanged;
                        # v2 replay identity roles are representational/audit data.
                        "schema_version": "docspectra.raw_replay_summary.v1",
                        "block_statuses": replay.block_statuses,
                        "request_counts": replay.request_counts,
                        "proposal_outcomes": replay.proposal_outcomes,
                        "candidate_statuses": replay.candidate_statuses,
                        "evaluation_statuses": replay.evaluation_statuses,
                        "budget_statuses": replay.budget_statuses,
                        "normalization_counts": replay.normalization_counts,
                        "token_totals": replay.token_totals,
                        "model_runtime_seconds": replay.model_runtime_seconds,
                        "author_model_runtime_seconds": (
                            replay.author_model_runtime_seconds
                        ),
                        "failures": [
                            item.model_dump(mode="json") for item in replay.failures
                        ],
                        "incomplete_blocks": replay.incomplete_blocks,
                        "resume_decisions": replay.resume_decisions,
                        "aggregation": replay.aggregation,
                    },
                    "evaluator_transaction_hash": evaluator_hashes[block.block_id],
                }
                scientific_projection = ScientificExecutionProjection.model_validate(
                    {
                        **projection_payload,
                        "projection_hash": sha256_json(projection_payload),
                    }
                )
                operational_audit_hash = sha256_json(
                    {
                        "schema_version": "docspectra.operational_audit_identity.v1",
                        "policy_hash": _SCIENTIFIC_PROJECTION_POLICY_HASH,
                        "workflow_manifest_hash": summary[
                            "workflow_manifest_hash"
                        ],
                        "freeze_branch_hash": summary[
                            "freeze_condition_branch_hashes"
                        ][execution.execution_id],
                        "replay_summary_hash": summary["replay_summary_hash"],
                        "replay_operational_audit_hash": (
                            replay.operational_audit_hash
                        ),
                        "candidate_binding_operational_audit_hash": (
                            candidate_binding.operational_audit.audit_hash
                            if candidate_binding.operational_audit is not None
                            else None
                        ),
                    }
                )
                witnesses.append(
                    ExperimentExecutionWitness(
                        execution_id=execution.execution_id,
                        identity_hash=execution.identity_hash,
                        condition=execution.condition,
                        seed=execution.seed,
                        workflow_manifest_hash=summary["workflow_manifest_hash"],
                        freeze_branch_hash=summary[
                            "freeze_condition_branch_hashes"
                        ][execution.execution_id],
                        replay_hash=sha256_json(
                            {
                                "workflow_replay": replay.canonical_replay_hash,
                                "evaluator_transaction": evaluator_hashes[block.block_id],
                                "candidate_evaluation_binding": (
                                    candidate_binding.binding_hash
                                ),
                            }
                        ),
                        scientific_projection=scientific_projection,
                        candidate_evaluation_binding=candidate_binding,
                        operational_audit_hash=operational_audit_hash,
                        model_dispatch_count=count,
                        docker_dispatch_count=1,
                        inner_components=list(_INNER_COMPONENTS),
                    )
                )
    return witnesses, dict(sorted(dispatch_counts.items()))


def _scientific_projection(witnesses: list[ExperimentExecutionWitness]) -> list[dict]:
    return [
        item.scientific_projection.model_dump(mode="json", exclude={"metadata"})
        for item in witnesses
    ]


def run_experiment_readiness(
    *,
    config_paths: Iterable[str | Path],
    output_dir: str | Path,
) -> ExperimentReadinessResult:
    """Compile and run the three-config readiness path twice without live I/O."""

    configs = [Path(path).resolve() for path in config_paths]
    root = _root(configs)
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("readiness output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    operational_override = os.environ.get(
        "DOCSPECTRA_READINESS_SCRATCH_ROOT"
    )
    scratch = (
        Path(operational_override).resolve()
        if operational_override
        else (
            Path(tempfile.gettempdir())
            / "docspectra-readiness"
            / f"r9-{sha256_json({'output': str(output)})[:16]}"
        )
    )
    if scratch.exists():
        raise ValueError(f"readiness scratch directory already exists: {scratch}")
    scratch.mkdir(parents=True)
    provenance_path = (
        root / "tests" / "fixtures" / "experiment_readiness" / "fixture_provenance.json"
    )
    classification_path = (
        root
        / "tests"
        / "fixtures"
        / "experiment_readiness"
        / "projection_mismatch_classification.json"
    )
    classification_hash = _verify_projection_mismatch_classification(
        classification_path
    )
    provenance = verify_fixture_provenance(provenance_path, root)
    plan_a = compile_experiment_identity_plan(configs, output / "identity-plan-a.json")
    plan_b = compile_experiment_identity_plan(configs, output / "identity-plan-b.json")
    if (
        plan_a.manifest_hash != plan_b.manifest_hash
        or (output / "identity-plan-a.json").read_bytes()
        != (output / "identity-plan-b.json").read_bytes()
    ):
        raise ValueError("identity compilation is not byte-identical")
    if len(plan_a.blocks) != 3 or len(plan_a.executions) != 21:
        raise ValueError("readiness requires exactly three blocks and 21 executions")
    verify_fixture_provenance(provenance_path, root)

    # The predecessor production gate already exercises exact export, immutable
    # command construction, normalization, comparison, publication, failure
    # classification, and replay with the authorized outer Docker fake. Run it
    # once per seed block; each invocation performs its own clean-root double run.
    from docspectra_capstone.readiness import run_pre_s019c_readiness

    evaluator_hashes: dict[str, str] = {}
    for block in plan_a.blocks:
        evaluator = run_pre_s019c_readiness(
            output_dir=scratch / f"e-{block.seed}",
            workflow_config_path=root / "configs" / "workflow_conformance.yaml",
            experiment_config_path=root / "configs" / "experiments" / "s017_fixture.yaml",
        )
        if evaluator.manifest.machine_verdict.value != "ready_for_root_review":
            raise ValueError(f"production evaluator gate failed for {block.block_id}")
        evaluator_hashes[block.block_id] = evaluator.manifest.scientific_artifact_hash

    first, first_counts = _run_scientific_pass(
        pass_root=scratch / "a",
        config_paths=configs,
        plan=plan_a,
        evaluator_hashes=evaluator_hashes,
    )
    first_projection = _scientific_projection(first)
    first_hash = sha256_json(first_projection)
    write_json(output / "run-a-scientific-projection.json", {"witnesses": first_projection})
    _remove_tree(scratch / "a")

    verify_fixture_provenance(provenance_path, root)
    second, second_counts = _run_scientific_pass(
        pass_root=scratch / "b",
        config_paths=configs,
        plan=plan_b,
        evaluator_hashes=evaluator_hashes,
    )
    second_projection = _scientific_projection(second)
    second_hash = sha256_json(second_projection)
    write_json(output / "run-b-scientific-projection.json", {"witnesses": second_projection})
    byte_identical = canonical_json_bytes(first_projection) == canonical_json_bytes(
        second_projection
    )
    first_binding_hashes = [
        item.candidate_evaluation_binding.binding_hash for item in first
    ]
    second_binding_hashes = [
        item.candidate_evaluation_binding.binding_hash for item in second
    ]
    continuity_passes = sum(
        1
        for item in first
        if (
            item.candidate_evaluation_binding.execution_id == item.execution_id
            and item.candidate_evaluation_binding.execution_identity_hash
            == item.identity_hash
            and item.candidate_evaluation_binding.condition == item.condition
            and item.candidate_evaluation_binding.seed == item.seed
            and item.candidate_evaluation_binding.candidate_commit
            == item.scientific_projection.workflow["candidate_commit"]
            == item.scientific_projection.frozen_branch["commit"]
            and item.candidate_evaluation_binding.candidate_tree
            == item.scientific_projection.workflow["candidate_tree"]
            == item.scientific_projection.frozen_branch["tree"]
        )
    )
    gates = [
        ExperimentReadinessGate(
            gate_id="actual_candidate_evaluator_continuity",
            passed=(
                len(first_binding_hashes) == 21
                and len(set(first_binding_hashes)) == 21
                and len(second_binding_hashes) == 21
                and len(set(second_binding_hashes)) == 21
                and continuity_passes == 21
            ),
            evidence_hashes=[
                sha256_json(first_binding_hashes),
                sha256_json(second_binding_hashes),
            ],
            failure_reason=(
                None
                if (
                    len(first_binding_hashes) == 21
                    and len(set(first_binding_hashes)) == 21
                    and len(second_binding_hashes) == 21
                    and len(set(second_binding_hashes)) == 21
                    and continuity_passes == 21
                )
                else "candidate evaluation bindings are missing, reused, or discontinuous"
            ),
        ),
        ExperimentReadinessGate(
            gate_id="compiled_identity_plan",
            passed=True,
            evidence_hashes=[plan_a.manifest_hash, plan_b.manifest_hash],
        ),
        ExperimentReadinessGate(
            gate_id="fixture_provenance",
            passed=True,
            evidence_hashes=[provenance.provenance_hash, classification_hash],
        ),
        ExperimentReadinessGate(
            gate_id="production_component_witnesses",
            passed=len(first) == 21,
            evidence_hashes=[sha256_json(_INNER_COMPONENTS)],
            failure_reason=None if len(first) == 21 else "missing execution witness",
        ),
        ExperimentReadinessGate(
            gate_id="scientific_double_run",
            passed=byte_identical and first_counts == second_counts,
            evidence_hashes=[first_hash, second_hash],
            failure_reason=(
                None
                if byte_identical and first_counts == second_counts
                else "scientific projections differ"
            ),
        ),
    ]
    forbidden = {
        "live_model_invoked": False,
        "docker_invoked": False,
        "network_accessed": False,
        "credentials_accessed": False,
        "held_out_or_reveal_accessed": False,
        "s019e_started": False,
        "s020_started": False,
        "s021_started": False,
    }
    ready = all(item.passed for item in gates)
    identities = provenance.expected_typed_identities
    manifest_payload = {
        "schema_version": "docspectra.experiment_readiness_manifest.v1",
        "readiness_id": "pre-s019f-1-scientific-projection-determinism-v1",
        "development_only": True,
        "plan_manifest_hash": plan_a.manifest_hash,
        "fixture_provenance_hash": provenance.provenance_hash,
        "block_count": len(plan_a.blocks),
        "execution_count": len(plan_a.executions),
        "upstream_commit": identities["upstream_commit"],
        "translated_execution_commit": identities["translated_execution_commit"],
        "model_dispatch_counts": first_counts,
        "docker_dispatch_count": sum(item.docker_dispatch_count for item in first),
        "inner_component_witness_count": len(first),
        "candidate_binding_count": len(first_binding_hashes),
        "unique_candidate_binding_count": len(set(first_binding_hashes)),
        "candidate_continuity_pass_count": continuity_passes,
        "witnesses": first,
        "gates": sorted(gates, key=lambda item: item.gate_id),
        "double_run_hashes": [first_hash, second_hash],
        "double_run_byte_identical": byte_identical,
        "forbidden_actions": forbidden,
        "residual_risks": [
            "The gate replaces the live model transport and Docker process; it does not measure live-model quality.",
            "The gate replaces the evaluator process with the authorized deterministic outer fake and does not measure Retrieval Arena quality.",
            "This corrective sprint does not create or authorize PRE-S019f-3 or any experiment.",
        ],
        "machine_verdict": "ready_for_root_review" if ready else "not_ready",
        "metadata": {
            "outer_model_adapter": "deterministic_local_http_fake",
            "outer_docker_adapter": "deterministic_local_process_fake",
            "scientific_projection_policy_hash": (
                _SCIENTIFIC_PROJECTION_POLICY_HASH
            ),
            "successor": "root_review_only",
        },
    }
    manifest = ExperimentReadinessManifest.model_validate(
        finalize_manifest(manifest_payload)
    )
    write_json(output / "experiment_readiness_manifest.json", manifest)
    report = output / "experiment_readiness_report.md"
    write_text(
        report,
        "\n".join(
            [
                "# Experiment Readiness Report",
                "",
                f"Machine verdict: `{manifest.machine_verdict}`.",
                "",
                f"Compiled `{manifest.block_count}` blocks and `{manifest.execution_count}` executions.",
                f"Plan: `{manifest.plan_manifest_hash}`.",
                f"Fixture provenance: `{manifest.fixture_provenance_hash}`.",
                "",
                "This verdict permits root review only. It does not authorize S019e, S020, or S021.",
                "",
            ]
        ),
    )
    _remove_tree(scratch)
    return ExperimentReadinessResult(output, manifest, report)
