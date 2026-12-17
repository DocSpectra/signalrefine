"""Deterministic S017 condition orchestration and aggregation."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from docspectra_capstone.artifacts import (
    finalize_manifest,
    read_json,
    sha256_json,
    stable_id,
    validate_manifest_hash,
    write_json,
)
from docspectra_capstone.representation import load_portable_yaml
from docspectra_capstone.contracts.experiment import (
    BranchInventoryRecord,
    BranchSetInventory,
    ConditionRunRecord,
    ConditionRunStatus,
    ExperimentRunnerConfig,
    ExperimentRunStatusSummary,
)


class ExperimentRunnerError(ValueError):
    """Raised when condition orchestration cannot safely continue."""


@dataclass(frozen=True)
class ExperimentRunResult:
    output_dir: Path
    records: list[ConditionRunRecord]
    branch_inventory: BranchSetInventory
    status: ExperimentRunStatusSummary


def load_experiment_config(path: str | Path) -> ExperimentRunnerConfig:
    try:
        payload = load_portable_yaml(Path(path))
        return ExperimentRunnerConfig.model_validate(payload, strict=False)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ExperimentRunnerError(f"invalid experiment configuration: {error}") from error


def _record(config: ExperimentRunnerConfig, fixture, replication: int, root: Path):
    identity = {
        "experiment_id": config.experiment_id,
        "condition_id": fixture.condition_id,
        "replication_index": replication,
        "runner_version": config.runner_version,
        "evaluation_partition_hash": fixture.evaluation_partition_hash,
    }
    replication_id = stable_id("replication", identity)
    condition_run_id = stable_id("condition_run", {**identity, "replication_id": replication_id})
    attempts = 1 + (
        config.retry_limit if fixture.status is ConditionRunStatus.FAILED else 0
    )
    payload = {
        "schema_version": "docspectra.condition_run_record.v1",
        "condition_id": fixture.condition_id,
        "replication_index": replication,
        "condition_run_id": condition_run_id,
        "replication_id": replication_id,
        "status": fixture.status,
        "attempts": attempts,
        "output_root": root.as_posix(),
        "branch_ref": fixture.branch_ref,
        "branch_commit": fixture.branch_commit,
        "branch_tree": fixture.branch_tree,
        "evaluation_partition_id": fixture.evaluation_partition_id,
        "evaluation_partition_hash": fixture.evaluation_partition_hash,
        "retrieval_metrics": fixture.retrieval_metrics if fixture.status is ConditionRunStatus.COMPLETED else {},
        "accepted_patches": fixture.accepted_patches,
        "rejected_patches": fixture.rejected_patches,
        "tokens_used": fixture.tokens_used,
        "runtime_seconds": fixture.runtime_seconds,
        "failure_reason": fixture.failure_reason,
        "created_at": config.created_at,
        "metadata": {"development_only": True},
    }
    payload["record_hash"] = sha256_json(payload)
    return ConditionRunRecord.model_validate(payload)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["condition_id"])
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(stream.getvalue().replace("\r\n", "\n"), encoding="utf-8")


def run_experiment(config_path: str | Path, output_dir: str | Path) -> ExperimentRunResult:
    config = load_experiment_config(config_path)
    output = Path(output_dir).resolve()
    checkpoint = output / "ablation_results.json"
    config_hash = sha256_json(config)
    if checkpoint.is_file():
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        if payload.get("config_hash") != config_hash:
            raise ExperimentRunnerError("output directory belongs to a conflicting experiment input")
        records = [
            read_json(path, ConditionRunRecord)
            for path in sorted((output / "conditions").rglob("condition_status.json"))
        ]
        inventory = read_json(output / "branch_set_inventory.json", BranchSetInventory)
        status = read_json(output / "run_status_summary.json", ExperimentRunStatusSummary)
        validate_manifest_hash(inventory)
        validate_manifest_hash(status)
        return ExperimentRunResult(output, records, inventory, status)
    if output.exists() and any(output.iterdir()):
        raise ExperimentRunnerError("non-empty output directory has no runner checkpoint")
    output.mkdir(parents=True, exist_ok=True)

    records: list[ConditionRunRecord] = []
    for replication in range(1, config.replication_count + 1):
        for fixture in config.fixtures:
            root = output / "conditions" / fixture.condition_id.value / f"replication-{replication:03d}"
            root.mkdir(parents=True, exist_ok=True)
            record = _record(config, fixture, replication, root.relative_to(output))
            write_json(root / "condition_status.json", record)
            records.append(record)

    grouped: list[dict[str, object]] = []
    metrics: dict[str, dict[str, float | None]] = {}
    for fixture in config.fixtures:
        selected = [item for item in records if item.condition_id is fixture.condition_id]
        completed = [item for item in selected if item.status is ConditionRunStatus.COMPLETED]
        names = sorted({name for item in completed for name in item.retrieval_metrics})
        means = {
            name: (sum(item.retrieval_metrics[name] for item in completed) / len(completed))
            if completed and all(name in item.retrieval_metrics for item in completed)
            else None
            for name in names
        }
        metrics[fixture.condition_id.value] = means
        grouped.append({
            "condition_id": fixture.condition_id.value,
            "replications": len(selected),
            "completed": len(completed),
            "failed": sum(item.status is ConditionRunStatus.FAILED for item in selected),
            "incomplete": sum(item.status is ConditionRunStatus.INCOMPLETE for item in selected),
            "budget_exhausted": sum(item.status is ConditionRunStatus.BUDGET_EXHAUSTED for item in selected),
            "accepted_patches": sum(item.accepted_patches for item in selected),
            "rejected_patches": sum(item.rejected_patches for item in selected),
            "tokens_used": sum(item.tokens_used for item in selected),
            "runtime_seconds": sum(item.runtime_seconds for item in selected),
        })

    partition_id = config.fixtures[0].evaluation_partition_id
    partition_hash = config.fixtures[0].evaluation_partition_hash
    inventory_payload = {
        "schema_version": "docspectra.branch_set_inventory.v1",
        "experiment_id": config.experiment_id,
        "required_condition_ids": config.conditions,
        "branches": [
            BranchInventoryRecord(
                condition_id=item.condition_id,
                branch_ref=item.branch_ref,
                branch_commit=item.branch_commit,
                branch_tree=item.branch_tree,
                condition_run_ids=sorted(
                    record.condition_run_id for record in records
                    if record.condition_id is item.condition_id
                ),
            )
            for item in config.fixtures
        ],
        "complete": True,
        "evaluation_partition_id": partition_id,
        "evaluation_partition_hash": partition_hash,
        "created_at": config.created_at,
        "metadata": {"freeze_contract": "docspectra.branch_freeze_request.v1"},
    }
    inventory = BranchSetInventory.model_validate(finalize_manifest(inventory_payload))
    status_payload = {
        "schema_version": "docspectra.run_status_summary.v1",
        "experiment_id": config.experiment_id,
        "total_runs": len(records),
        "completed_runs": sum(item.status is ConditionRunStatus.COMPLETED for item in records),
        "failed_runs": sum(item.status is ConditionRunStatus.FAILED for item in records),
        "incomplete_runs": sum(item.status is ConditionRunStatus.INCOMPLETE for item in records),
        "budget_exhausted_runs": sum(item.status is ConditionRunStatus.BUDGET_EXHAUSTED for item in records),
        "complete_branch_inventory": True,
        "held_out_revealed": False,
        "created_at": config.created_at,
        "metadata": {"config_hash": config_hash},
    }
    status = ExperimentRunStatusSummary.model_validate(finalize_manifest(status_payload))
    results = {
        "schema_version": "docspectra.ablation_results.v1",
        "experiment_id": config.experiment_id,
        "config_hash": config_hash,
        "condition_runs": [item.model_dump(mode="json") for item in records],
        "branch_inventory_hash": inventory.manifest_hash,
        "status_hash": status.manifest_hash,
        "development_only": True,
    }
    write_json(output / "ablation_results.json", results)
    write_json(output / "condition_metrics.json", {"schema_version": "docspectra.condition_metrics.v1", "metrics": metrics})
    _write_csv(output / "ablation_summary.csv", grouped)
    write_json(output / "branch_set_inventory.json", inventory)
    write_json(output / "run_status_summary.json", status)
    return ExperimentRunResult(output, records, inventory, status)
