"""Deterministic connected grouping, partitioning, and isolated persistence."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docspectra_capstone.artifacts import (
    finalize_manifest,
    sha256_file,
    sha256_json,
    stable_id,
    write_json,
    write_jsonl,
)
from docspectra_capstone.contracts.isolation import (
    AUTHORING_ROLES,
    DevelopmentPartitionManifest,
    EvaluationAccessPolicy,
    EvaluationCommitment,
    EvaluationIsolationRecord,
    IsolationRole,
    PartitionAssignment,
    PartitionLabel,
    SealedEvaluationManifest,
    SupportGroup,
    SupportRecord,
)

GROUPING_POLICY_VERSION = "connected_support_targets_v1"
SPLIT_POLICY_VERSION = "corpus_stratified_grouped_75_25_v1"
ALL_ELIGIBLE_EVALUATOR_ONLY_SPLIT_POLICY_VERSION = "all_eligible_evaluator_only_v1"
SUPPORTED_SPLIT_POLICY_VERSIONS = frozenset(
    {SPLIT_POLICY_VERSION, ALL_ELIGIBLE_EVALUATOR_ONLY_SPLIT_POLICY_VERSION}
)
ACCESS_POLICY_VERSION = "evaluator_only_root_v1"


class IsolationError(ValueError):
    """Raised when evaluation isolation cannot be established safely."""


@dataclass(frozen=True)
class IsolationResult:
    development_manifest: DevelopmentPartitionManifest
    sealed_manifest: SealedEvaluationManifest
    commitment: EvaluationCommitment
    access_policy: EvaluationAccessPolicy
    isolation_record: EvaluationIsolationRecord
    groups: list[SupportGroup]
    assignments: list[PartitionAssignment]
    authoring_root: Path
    evaluation_root: Path


class _DisjointSet:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def build_support_groups(records: list[SupportRecord]) -> list[SupportGroup]:
    """Build corpus-local connected components through shared support targets."""

    record_ids = [record.record_id for record in records]
    query_ids = [record.query_id for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise IsolationError("support record IDs must be globally unique")
    if len(query_ids) != len(set(query_ids)):
        raise IsolationError("query IDs must be globally unique")

    by_corpus: dict[str, list[SupportRecord]] = defaultdict(list)
    for record in records:
        by_corpus[record.corpus_id].append(record)

    groups: list[SupportGroup] = []
    for corpus_id in sorted(by_corpus):
        corpus_records = sorted(by_corpus[corpus_id], key=lambda item: item.record_id)
        disjoint = _DisjointSet([record.record_id for record in corpus_records])
        first_by_target: dict[str, str] = {}
        for record in corpus_records:
            for target_id in record.support_target_ids:
                first = first_by_target.setdefault(target_id, record.record_id)
                disjoint.union(first, record.record_id)

        components: dict[str, list[SupportRecord]] = defaultdict(list)
        for record in corpus_records:
            components[disjoint.find(record.record_id)].append(record)
        for component in components.values():
            component.sort(key=lambda item: item.record_id)
            record_component_ids = [item.record_id for item in component]
            exposed = [item for item in component if item.exposed_to_authoring]
            reasons = sorted(
                {
                    f"authoring_exposure:{item.query_id}:{item.exposure_reason}"
                    for item in exposed
                }
            )
            identity = {
                "policy": GROUPING_POLICY_VERSION,
                "corpus_id": corpus_id,
                "record_ids": record_component_ids,
                "support_target_ids": sorted(
                    {target for item in component for target in item.support_target_ids}
                ),
            }
            groups.append(
                SupportGroup(
                    group_id=stable_id("support_group", identity),
                    corpus_id=corpus_id,
                    record_ids=record_component_ids,
                    query_ids=sorted(item.query_id for item in component),
                    support_target_ids=identity["support_target_ids"],
                    eligible_for_holdout=not exposed,
                    ineligibility_reasons=reasons,
                )
            )
    return sorted(groups, key=lambda item: (item.corpus_id, item.group_id))


def _held_out_group_ids(
    groups: list[SupportGroup],
    *,
    split_seed: str,
) -> set[str]:
    """Choose a deterministic, bounded whole-group subset near 25%."""

    if len(groups) < 2:
        return set()
    ranked = sorted(
        groups,
        key=lambda item: (
            hashlib.sha256(f"{split_seed}\0{item.group_id}".encode()).hexdigest(),
            item.group_id,
        ),
    )
    total = sum(len(group.record_ids) for group in ranked)
    target = total * 0.25
    selected: list[SupportGroup] = []
    selected_count = 0
    for group in ranked:
        if len(selected) == len(ranked) - 1:
            break
        size = len(group.record_ids)
        if abs((selected_count + size) - target) < abs(selected_count - target):
            selected.append(group)
            selected_count += size
    if not selected:
        selected = [
            min(
                enumerate(ranked),
                key=lambda item: (
                    abs(len(item[1].record_ids) - target),
                    item[0],
                ),
            )[1]
        ]
    return {group.group_id for group in selected}


def _resolve_roots(
    authoring_root: str | Path,
    evaluation_root: str | Path,
) -> tuple[Path, Path]:
    authoring = Path(authoring_root).resolve()
    evaluation = Path(evaluation_root).resolve()
    if authoring == evaluation:
        raise IsolationError("authoring and evaluation roots must be distinct")
    if authoring in evaluation.parents or evaluation in authoring.parents:
        raise IsolationError("authoring and evaluation roots must not be nested")
    return authoring, evaluation


def authorize_artifact_access(
    role: IsolationRole | str,
    path: str | Path,
    policy: EvaluationAccessPolicy,
) -> None:
    """Fail closed unless the role may access the resolved artifact root."""

    policy_payload = policy.model_dump(mode="json")
    declared_hash = policy_payload.pop("policy_hash")
    if declared_hash != sha256_json(policy_payload):
        raise PermissionError("evaluation access policy hash does not match payload")
    resolved_role = IsolationRole(role)
    target = Path(path).resolve()
    authoring = Path(policy.authoring_root).resolve()
    evaluation = Path(policy.evaluation_root).resolve()
    if target == evaluation or evaluation in target.parents:
        if resolved_role not in policy.evaluator_roles:
            raise PermissionError(
                f"role {resolved_role.value} cannot access evaluator-only artifacts"
            )
        return
    if target == authoring or authoring in target.parents:
        if resolved_role not in policy.authoring_roles + policy.evaluator_roles:
            raise PermissionError(f"role {resolved_role.value} cannot access authoring root")
        return
    raise PermissionError("artifact path is outside declared isolation roots")


def partition_evaluation(
    *,
    records: list[SupportRecord],
    authoring_root: str | Path,
    evaluation_root: str | Path,
    source_corpus_snapshot_id: str,
    diagnostic_graph_snapshot_id: str,
    split_seed: str,
    split_policy_version: str = SPLIT_POLICY_VERSION,
    created_at: datetime | None = None,
) -> IsolationResult:
    """Partition support records and persist membership in isolated roots."""

    if not split_seed:
        raise IsolationError("split_seed must be non-empty")
    if split_policy_version not in SUPPORTED_SPLIT_POLICY_VERSIONS:
        raise IsolationError("unsupported split policy")
    timestamp = created_at or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise IsolationError("created_at must be timezone-aware")
    authoring, evaluation = _resolve_roots(authoring_root, evaluation_root)
    authoring.mkdir(parents=True, exist_ok=True)
    evaluation.mkdir(parents=True, exist_ok=True)

    groups = build_support_groups(records)
    held_out_ids: set[str] = set()
    for corpus_id in sorted({group.corpus_id for group in groups}):
        eligible = [
            group
            for group in groups
            if group.corpus_id == corpus_id and group.eligible_for_holdout
        ]
        if split_policy_version == ALL_ELIGIBLE_EVALUATOR_ONLY_SPLIT_POLICY_VERSION:
            held_out_ids.update(group.group_id for group in eligible)
        else:
            held_out_ids.update(_held_out_group_ids(eligible, split_seed=split_seed))

    assignments: list[PartitionAssignment] = []
    for group in groups:
        if not group.eligible_for_holdout:
            label = PartitionLabel.INELIGIBLE
        elif group.group_id in held_out_ids:
            label = PartitionLabel.HELD_OUT
        else:
            label = PartitionLabel.DEVELOPMENT
        assignments.append(
            PartitionAssignment(
                assignment_id=stable_id(
                    "partition_assignment",
                    {
                        "split_policy": split_policy_version,
                        "split_seed": split_seed,
                        "group_id": group.group_id,
                        "partition": label.value,
                    },
                ),
                corpus_id=group.corpus_id,
                support_group_id=group.group_id,
                partition=label,
                record_ids=group.record_ids,
                query_ids=group.query_ids,
                support_target_ids=group.support_target_ids,
            )
        )
    assignments.sort(key=lambda item: (item.corpus_id, item.support_group_id))
    label_by_record = {
        record_id: assignment.partition
        for assignment in assignments
        for record_id in assignment.record_ids
    }
    development_records = sorted(
        (record for record in records if label_by_record[record.record_id] is PartitionLabel.DEVELOPMENT),
        key=lambda item: item.record_id,
    )
    held_out_records = sorted(
        (record for record in records if label_by_record[record.record_id] is PartitionLabel.HELD_OUT),
        key=lambda item: item.record_id,
    )
    ineligible_records = sorted(
        (record for record in records if label_by_record[record.record_id] is PartitionLabel.INELIGIBLE),
        key=lambda item: item.record_id,
    )

    source_question_set_hash = sha256_json(
        [
            {
                "record_id": item.record_id,
                "corpus_id": item.corpus_id,
                "query_id": item.query_id,
                "question_text": item.question_text,
                "gold_answer": item.gold_answer,
            }
            for item in sorted(records, key=lambda value: value.record_id)
        ]
    )
    source_support_surface_hash = sha256_json(
        [
            {
                "record_id": item.record_id,
                "support_target_ids": item.support_target_ids,
            }
            for item in sorted(records, key=lambda value: value.record_id)
        ]
    )

    development_records_path = authoring / "development_support_records.jsonl"
    write_jsonl(development_records_path, development_records)
    held_out_records_path = evaluation / "held_out_support_records.jsonl"
    ineligible_records_path = evaluation / "ineligible_support_records.jsonl"
    groups_path = evaluation / "support_groups.jsonl"
    assignments_path = evaluation / "partition_assignments.jsonl"
    write_jsonl(held_out_records_path, held_out_records)
    write_jsonl(ineligible_records_path, ineligible_records)
    write_jsonl(groups_path, groups)
    write_jsonl(assignments_path, assignments)

    development_group_ids = sorted(
        item.support_group_id
        for item in assignments
        if item.partition is PartitionLabel.DEVELOPMENT
    )
    development_payload = finalize_manifest(
        {
            "schema_version": "docspectra.development_partition_manifest.v1",
            "development_partition_id": stable_id(
                "development_partition",
                {
                    "source_question_set_hash": source_question_set_hash,
                    "source_support_surface_hash": source_support_surface_hash,
                    "source_corpus_snapshot_id": source_corpus_snapshot_id,
                    "diagnostic_graph_snapshot_id": diagnostic_graph_snapshot_id,
                    "grouping_policy_version": GROUPING_POLICY_VERSION,
                    "split_policy_version": split_policy_version,
                    "split_seed": split_seed,
                    "group_ids": development_group_ids,
                },
            ),
            "source_question_set_hash": source_question_set_hash,
            "source_support_surface_hash": source_support_surface_hash,
            "source_corpus_snapshot_id": source_corpus_snapshot_id,
            "diagnostic_graph_snapshot_id": diagnostic_graph_snapshot_id,
            "grouping_policy_version": GROUPING_POLICY_VERSION,
            "split_policy_version": split_policy_version,
            "development_record_ids": [item.record_id for item in development_records],
            "development_query_ids": sorted(item.query_id for item in development_records),
            "development_support_group_ids": development_group_ids,
            "artifact_hashes": {
                "development_support_records.jsonl": sha256_file(
                    development_records_path
                )
            },
            "created_at": timestamp,
            "metadata": {},
        }
    )
    development_manifest = DevelopmentPartitionManifest.model_validate(
        development_payload
    )
    development_manifest_path = authoring / "development_partition_manifest.json"
    write_json(development_manifest_path, development_manifest)

    held_out_group_ids = sorted(
        item.support_group_id
        for item in assignments
        if item.partition is PartitionLabel.HELD_OUT
    )
    evaluation_artifact_hashes = {
        "held_out_support_records.jsonl": sha256_file(held_out_records_path),
        "ineligible_support_records.jsonl": sha256_file(ineligible_records_path),
        "support_groups.jsonl": sha256_file(groups_path),
        "partition_assignments.jsonl": sha256_file(assignments_path),
    }
    sealed_payload = finalize_manifest(
        {
            "schema_version": "docspectra.sealed_evaluation_manifest.v1",
            "sealed_manifest_id": stable_id(
                "sealed_evaluation",
                {
                    "source_question_set_hash": source_question_set_hash,
                    "source_support_surface_hash": source_support_surface_hash,
                    "source_corpus_snapshot_id": source_corpus_snapshot_id,
                    "diagnostic_graph_snapshot_id": diagnostic_graph_snapshot_id,
                    "grouping_policy_version": GROUPING_POLICY_VERSION,
                    "split_policy_version": split_policy_version,
                    "split_seed": split_seed,
                    "held_out_group_ids": held_out_group_ids,
                    "ineligible_record_ids": [
                        item.record_id for item in ineligible_records
                    ],
                    "artifact_hashes": evaluation_artifact_hashes,
                },
            ),
            "source_question_set_hash": source_question_set_hash,
            "source_support_surface_hash": source_support_surface_hash,
            "source_corpus_snapshot_id": source_corpus_snapshot_id,
            "diagnostic_graph_snapshot_id": diagnostic_graph_snapshot_id,
            "grouping_policy_version": GROUPING_POLICY_VERSION,
            "split_policy_version": split_policy_version,
            "split_seed_hash": sha256_json({"split_seed": split_seed}),
            "held_out_record_ids": [item.record_id for item in held_out_records],
            "held_out_query_ids": sorted(item.query_id for item in held_out_records),
            "held_out_support_group_ids": held_out_group_ids,
            "ineligible_record_ids": [item.record_id for item in ineligible_records],
            "artifact_hashes": evaluation_artifact_hashes,
            "created_at": timestamp,
            "metadata": {},
        }
    )
    sealed_manifest = SealedEvaluationManifest.model_validate(sealed_payload)
    sealed_manifest_path = evaluation / "sealed_evaluation_manifest.json"
    write_json(sealed_manifest_path, sealed_manifest)

    policy_payload = {
        "schema_version": "docspectra.evaluation_access_policy.v1",
        "access_policy_version": ACCESS_POLICY_VERSION,
        "authoring_root": str(authoring),
        "evaluation_root": str(evaluation),
        "authoring_roles": AUTHORING_ROLES,
        "evaluator_roles": [IsolationRole.EVALUATOR],
        "created_at": timestamp,
        "metadata": {},
    }
    policy = EvaluationAccessPolicy.model_validate(
        {**policy_payload, "policy_hash": sha256_json(policy_payload)}
    )
    write_json(evaluation / "access_policy.json", policy)

    commitment = EvaluationCommitment(
        sealed_manifest_hash=sealed_manifest.manifest_hash,
        grouping_policy_version=GROUPING_POLICY_VERSION,
        split_policy_version=split_policy_version,
        access_policy_version=ACCESS_POLICY_VERSION,
        development_count=len(development_records),
        held_out_count=len(held_out_records),
        ineligible_count=len(ineligible_records),
    )
    write_json(authoring / "evaluation_commitment.json", commitment)

    isolation_payload = finalize_manifest(
        {
            "schema_version": "docspectra.evaluation_isolation_record.v1",
            "isolation_record_id": stable_id(
                "evaluation_isolation",
                {
                    "development_manifest_hash": development_manifest.manifest_hash,
                    "sealed_manifest_hash": sealed_manifest.manifest_hash,
                    "access_policy_hash": policy.policy_hash,
                },
            ),
            "development_partition_id": development_manifest.development_partition_id,
            "development_manifest_hash": development_manifest.manifest_hash,
            "sealed_manifest_id": sealed_manifest.sealed_manifest_id,
            "sealed_manifest_hash": sealed_manifest.manifest_hash,
            "access_policy_hash": policy.policy_hash,
            "source_corpus_snapshot_id": source_corpus_snapshot_id,
            "diagnostic_graph_snapshot_id": diagnostic_graph_snapshot_id,
            "reveal_status": "sealed",
            "created_at": timestamp,
            "metadata": {},
        }
    )
    isolation_record = EvaluationIsolationRecord.model_validate(isolation_payload)
    write_json(evaluation / "evaluation_isolation_record.json", isolation_record)

    return IsolationResult(
        development_manifest=development_manifest,
        sealed_manifest=sealed_manifest,
        commitment=commitment,
        access_policy=policy,
        isolation_record=isolation_record,
        groups=groups,
        assignments=assignments,
        authoring_root=authoring,
        evaluation_root=evaluation,
    )
