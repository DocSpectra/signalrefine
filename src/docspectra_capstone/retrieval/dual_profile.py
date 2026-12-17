"""Deterministic evaluator-only projection for Retrieval Arena dual profiles."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any

from docspectra_capstone.artifacts import canonical_json, sha256_file, sha256_json, write_json
from docspectra_capstone.contracts.core import RunStatus
from docspectra_capstone.contracts.governance import PatchProvenanceArtifact
from docspectra_capstone.contracts.retrieval import (
    DualProfileEvaluationBinding,
    DualProfileRunnerOutput,
    EvaluationProfile,
    EvidenceRequirement,
    LineageMappingShape,
    RetrievalArenaV2Binding,
    SnapshotEvidenceUnit,
    SupportLineageCandidate,
)
from docspectra_capstone.retrieval.ranked_v2 import RankedV2InputBundle, registered_ra_endpoint, validate_ranked_v2_binding


RA_DUAL_PROFILE_COMMIT = "d412e875ade6918cdaca830e7d6914e2da510908"
RA_DUAL_PROFILE_TREE = "486ceacf11e44c7776746842673fb6cc3c78a31d"
LINEAGE_POLICY_ID = "docspectra.exact_support_lineage.v1"
TRANSFER_CLASSES = frozenset(
    {"identity_unchanged", "exact_target_relocation", "exact_evidence_unit_preserved"}
)
NONTRANSFER_CLASSES = frozenset(
    {"semantic_rewrite_unresolved", "novel_support_unjudged", "support_removed"}
)


class DualProfileAdapterError(ValueError):
    pass


@dataclass(frozen=True)
class DualProfileInputBundle:
    output_dir: Path
    config_path: Path
    profile_policy_path: Path
    requirements_path: Path
    bindings_path: Path
    lineage_path: Path
    requirement_predictions_path: Path
    ranked_dataset_path: Path
    automatic_qrels_path: Path
    ranked_predictions_path: Path
    ranked_metric_policy_path: Path
    input_hashes: dict[str, str | None]


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DualProfileAdapterError(f"dual-profile JSON artifact invalid:{path.name}") from exc
    if not isinstance(value, dict):
        raise DualProfileAdapterError(f"dual-profile JSON artifact must be an object:{path.name}")
    return value


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise DualProfileAdapterError("dual-profile JSONL row must be an object")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise DualProfileAdapterError(f"dual-profile JSONL artifact invalid:{path.name}") from exc
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(canonical_json(row) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def _self_hash(value: dict[str, Any], field: str) -> str:
    payload = dict(value)
    payload.pop(field, None)
    return sha256_json(payload)


def _validate_destination_qrel_audit(
    *, result: dict[str, Any], input_bundle: DualProfileInputBundle
) -> None:
    """Check RA-owned audit conservation and hashes without recomputing relevance."""

    diagnostics = result.get("metric_families", {}).get("project_specific_diagnostics")
    if not isinstance(diagnostics, dict):
        raise DualProfileAdapterError("automatic destination-qrel diagnostics are missing")
    inventory = diagnostics.get("destination_qrel_inventory")
    hashes = result.get("qrel_audit_hashes")
    if not isinstance(inventory, dict) or not isinstance(hashes, dict):
        raise DualProfileAdapterError("automatic destination-qrel audit is missing")
    fields = (
        "source_qrel_dispositions", "destination_top_k_judgments", "qrels",
        "effective_scoring_view", "inventory_sha256", "source_qrel_dispositions_sha256",
        "destination_top_k_judgments_sha256", "destination_qrels_sha256", "effective_qrels_scope",
        "judged_top_k_count", "unjudged_top_k_count",
    )
    if any(field not in inventory for field in fields):
        raise DualProfileAdapterError("automatic destination-qrel audit shape is incomplete")
    if inventory["inventory_sha256"] != _self_hash(inventory, "inventory_sha256"):
        raise DualProfileAdapterError("automatic destination-qrel inventory self-hash mismatch")
    dispositions = inventory["source_qrel_dispositions"]
    top_k = inventory["destination_top_k_judgments"]
    if not isinstance(dispositions, list) or not isinstance(top_k, list):
        raise DualProfileAdapterError("automatic destination-qrel ledger shape is invalid")
    if inventory["source_qrel_dispositions_sha256"] != sha256_json(dispositions) or inventory["destination_top_k_judgments_sha256"] != sha256_json(top_k):
        raise DualProfileAdapterError("automatic destination-qrel ledger hash mismatch")
    if inventory["destination_qrels_sha256"] != sha256_json(inventory["qrels"]):
        raise DualProfileAdapterError("automatic destination-qrel hash mismatch")
    if inventory.get("source_qrels_sha256") != sha256_json(_read_rows(input_bundle.automatic_qrels_path)):
        raise DualProfileAdapterError("automatic source-qrel audit input mismatch")
    lineage = _read_object(input_bundle.lineage_path)
    if inventory.get("lineage_sha256") != lineage.get("lineage_sha256"):
        raise DualProfileAdapterError("automatic lineage audit input mismatch")
    if hashes.get("destination_qrel_inventory_sha256") != inventory["inventory_sha256"] or hashes.get("source_qrel_dispositions_sha256") != inventory["source_qrel_dispositions_sha256"] or hashes.get("destination_top_k_judgments_sha256") != inventory["destination_top_k_judgments_sha256"]:
        raise DualProfileAdapterError("automatic destination-qrel result hash mismatch")
    view = inventory["effective_scoring_view"]
    if not isinstance(view, dict) or view.get("view_sha256") != _self_hash(view, "view_sha256") or hashes.get("effective_scoring_view_sha256") != view.get("view_sha256"):
        raise DualProfileAdapterError("automatic destination-qrel scoring-view hash mismatch")
    if (
        view.get("source_ranked_dataset_sha256")
        != sha256_file(input_bundle.ranked_dataset_path)
        or view.get("source_ranked_policy_sha256")
        != sha256_file(input_bundle.ranked_metric_policy_path)
    ):
        raise DualProfileAdapterError("automatic scoring-view input mismatch")
    if inventory["effective_qrels_scope"] not in {"complete", "pooled"} or result.get("qrels_scope") != inventory["effective_qrels_scope"]:
        raise DualProfileAdapterError("automatic destination-qrel scope is invalid")
    source_qrels = _read_rows(input_bundle.automatic_qrels_path)
    expected_source = {(row.get("query_id"), row.get("support_target_id")) for row in source_qrels}
    observed_source = {(row.get("query_id"), row.get("source_support_target_id")) for row in dispositions if isinstance(row, dict)}
    if len(observed_source) != len(dispositions) or observed_source != expected_source:
        raise DualProfileAdapterError("automatic source-qrel disposition conservation failed")
    if any(not isinstance(row, dict) or row.get("disposition_sha256") != _self_hash(row, "disposition_sha256") for row in dispositions):
        raise DualProfileAdapterError("automatic source-qrel disposition self-hash mismatch")
    predictions = _read_rows(input_bundle.ranked_predictions_path)
    expected_top_k: set[tuple[Any, Any, int]] = set()
    for prediction in predictions:
        items = prediction.get("items")
        cutoff = prediction.get("context_item_budget_k")
        if not isinstance(items, list) or isinstance(cutoff, bool) or not isinstance(cutoff, int):
            raise DualProfileAdapterError("automatic ranked prediction shape is invalid")
        for index, item in enumerate(items[:cutoff], 1):
            if not isinstance(item, dict):
                raise DualProfileAdapterError("automatic ranked prediction item is invalid")
            expected_top_k.add((prediction.get("query_id"), item.get("support_target_id"), index))
    # The exact cutoff is already bound in each prediction; a short retrieved
    # list remains a complete top-k ledger rather than an implicit zero fill.
    observed_top_k = {(row.get("query_id"), row.get("destination_support_target_id"), row.get("rank")) for row in top_k if isinstance(row, dict)}
    if len(observed_top_k) != len(top_k) or observed_top_k != expected_top_k:
        raise DualProfileAdapterError("automatic destination top-k conservation failed")
    statuses = {row.get("judgment_status") for row in top_k if isinstance(row, dict)}
    if not statuses.issubset({"judged", "unjudged"}) or (expected_top_k and not statuses):
        raise DualProfileAdapterError("automatic destination top-k partition is invalid")
    if any(not isinstance(row, dict) or row.get("pair_sha256") != _self_hash(row, "pair_sha256") for row in top_k):
        raise DualProfileAdapterError("automatic destination top-k self-hash mismatch")
    judged = sum(row["judgment_status"] == "judged" for row in top_k)
    if inventory["judged_top_k_count"] != judged or inventory["unjudged_top_k_count"] != len(top_k) - judged:
        raise DualProfileAdapterError("automatic destination top-k count mismatch")
    if inventory["effective_qrels_scope"] == "complete" and judged != len(top_k):
        raise DualProfileAdapterError("automatic complete destination scope contains unjudged targets")


def _validate_provenance(item: PatchProvenanceArtifact, destination_commit: str) -> None:
    payload = item.model_dump(mode="json")
    base = {
        key: value
        for key, value in payload.items()
        if key not in {"schema_version", "provenance_id", "provenance_hash", "created_at", "metadata"}
    }
    if item.provenance_hash != sha256_json(base):
        raise DualProfileAdapterError("patch provenance hash does not match production payload")
    if not item.applied or item.applied_commit != destination_commit:
        raise DualProfileAdapterError("lineage patch provenance is not applied to the destination commit")


def validate_dual_profile_binding(
    binding: DualProfileEvaluationBinding,
    ranked_binding: RetrievalArenaV2Binding,
) -> None:
    validate_ranked_v2_binding(ranked_binding)
    endpoint = registered_ra_endpoint(ranked_binding)
    expected = {
        "schema_version": endpoint.dual_schema,
        "retrieval_arena_commit": endpoint.commit,
        "retrieval_arena_tree": endpoint.tree,
        "ranked_binding_hash": ranked_binding.binding_hash,
        "context_item_budget_k": ranked_binding.context_item_budget_k,
        "lineage_policy_id": LINEAGE_POLICY_ID,
    }
    for name, value in expected.items():
        if getattr(binding, name) != value:
            raise DualProfileAdapterError(f"dual-profile binding mismatch:{name}")


def validate_dual_profile_replication_continuity(
    *,
    e_exp1_binding: DualProfileEvaluationBinding,
    e_exp1_s_binding: DualProfileEvaluationBinding,
    ranked_binding: RetrievalArenaV2Binding,
) -> None:
    validate_dual_profile_binding(e_exp1_binding, ranked_binding)
    validate_dual_profile_binding(e_exp1_s_binding, ranked_binding)
    continuity_fields = (
        "retrieval_arena_commit",
        "retrieval_arena_tree",
        "evaluation_profile",
        "classification",
        "context_item_budget_k",
        "ranked_binding_hash",
        "lineage_policy_id",
        "profile_policy_schema",
        "requirements_schema",
        "bindings_schema",
        "lineage_schema",
        "config_schema",
        "automatic_result_schema",
        "calibration_result_schema",
        "automatic_replay_schema",
        "calibration_replay_schema",
    )
    for field in continuity_fields:
        if getattr(e_exp1_binding, field) != getattr(e_exp1_s_binding, field):
            raise DualProfileAdapterError(f"E-EXP1-S evaluator continuity differs from E-EXP1:{field}")


def _document_provenance(unit: SnapshotEvidenceUnit) -> str:
    return sha256_json(
        {
            "document_path": unit.document_path,
            "document_blob_sha256": unit.document_blob_sha256,
        }
    )


def _repository_provenance(
    source: SnapshotEvidenceUnit | None,
    destination: SnapshotEvidenceUnit | None,
) -> str:
    return sha256_json(
        {
            "lineage_policy_id": LINEAGE_POLICY_ID,
            "source_commit": source.repository_commit if source else None,
            "source_tree": source.repository_tree if source else None,
            "destination_commit": destination.repository_commit if destination else None,
            "destination_tree": destination.repository_tree if destination else None,
        }
    )


def _absent(prefix: str, candidate: SupportLineageCandidate) -> tuple[str, str, str, str, str]:
    identity = f"{prefix}:{candidate.candidate_sha256[:16]}"
    digest = sha256_json({"absence": prefix, "candidate_sha256": candidate.candidate_sha256})
    return identity, identity, digest, digest, f"absent:{prefix}"


def _derive_lineage_record(
    candidate: SupportLineageCandidate,
    source: SnapshotEvidenceUnit | None,
    destination: SnapshotEvidenceUnit | None,
    binding: DualProfileEvaluationBinding,
) -> dict[str, Any]:
    if source is None:
        transfer_class = "novel_support_unjudged"
    elif destination is None:
        transfer_class = "support_removed"
    else:
        exact_contextual_identity = (
            source.normalized_evidence_sha256 == destination.normalized_evidence_sha256
            and source.bounded_context_sha256 == destination.bounded_context_sha256
            and source.structural_owner == destination.structural_owner
        )
        if not exact_contextual_identity:
            transfer_class = "semantic_rewrite_unresolved"
        elif not candidate.repository_document_lineage_exact:
            transfer_class = "semantic_rewrite_unresolved"
        elif (
            source.support_target_id == destination.support_target_id
            and source.evidence_unit_id == destination.evidence_unit_id
            and _document_provenance(source) == _document_provenance(destination)
        ):
            transfer_class = "identity_unchanged"
        elif source.support_target_id != destination.support_target_id and source.evidence_unit_id == destination.evidence_unit_id:
            transfer_class = "exact_target_relocation"
        else:
            transfer_class = "exact_evidence_unit_preserved"

    if source is None:
        source_target, source_unit, source_evidence, source_context, source_owner = _absent("source", candidate)
        source_doc = sha256_json({"absent_source": candidate.candidate_sha256})
    else:
        source_target = source.support_target_id
        source_unit = source.evidence_unit_id
        source_evidence = source.normalized_evidence_sha256
        source_context = source.bounded_context_sha256
        source_owner = source.structural_owner
        source_doc = _document_provenance(source)
    if destination is None:
        destination_target, destination_unit, destination_evidence, destination_context, destination_owner = _absent("destination", candidate)
        destination_doc = sha256_json({"absent_destination": candidate.candidate_sha256})
    else:
        destination_target = destination.support_target_id
        destination_unit = destination.evidence_unit_id
        destination_evidence = destination.normalized_evidence_sha256
        destination_context = destination.bounded_context_sha256
        destination_owner = destination.structural_owner
        destination_doc = _document_provenance(destination)

    record = {
        "query_id": candidate.query_id,
        "evidence_requirement_id": candidate.evidence_requirement_id,
        "source_snapshot_id": binding.source_snapshot_id,
        "destination_snapshot_id": binding.destination_snapshot_id,
        "source_support_target_id": source_target,
        "destination_support_target_id": destination_target,
        "source_evidence_unit_id": source_unit,
        "destination_evidence_unit_id": destination_unit,
        "source_normalized_evidence_sha256": source_evidence,
        "destination_normalized_evidence_sha256": destination_evidence,
        "source_bounded_context_sha256": source_context,
        "destination_bounded_context_sha256": destination_context,
        "source_structural_owner": source_owner,
        "destination_structural_owner": destination_owner,
        "repository_provenance_sha256": _repository_provenance(source, destination),
        "source_document_provenance_sha256": source_doc,
        "destination_document_provenance_sha256": destination_doc,
        "repository_document_lineage_exact": candidate.repository_document_lineage_exact,
        "transfer_class": transfer_class,
        "mapping_shape": "one_to_one",
        "decomposed_exact_edge": False,
        "ambiguous": False,
        "contradictory_destination": False,
        "conflicting": False,
    }
    record["record_sha256"] = sha256_json(record)
    return record


def _copy_answer_bundle(
    source_root: str | Path | None,
    inventory: dict[str, str] | None,
    destination: Path,
) -> dict[str, Path | None]:
    """Transport evaluator-owned answer artifacts without computing their scores."""
    names = {
        "answer_pairs_path": "answer_pairs.v1.jsonl",
        "bertscore_provider_path": "bertscore_provider.v1.json",
        "bertscore_scores_path": "bertscore_scores.v1.json",
    }
    if source_root is None:
        if inventory is not None:
            raise DualProfileAdapterError("answer bundle inventory without source")
        return dict.fromkeys(names)
    source = Path(source_root)
    if source.is_symlink() or getattr(source, "is_junction", lambda: False)() or not source.is_dir() or not inventory:
        raise DualProfileAdapterError("answer bundle root or inventory invalid")
    source = source.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise DualProfileAdapterError("answer bundle roots must be disjoint")
    observed = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)() or not path.resolve().is_relative_to(source):
            raise DualProfileAdapterError("answer bundle contains an unsafe path")
        if path.is_dir():
            continue
        if not path.is_file():
            raise DualProfileAdapterError("answer bundle contains a nonregular file")
        observed[path.relative_to(source).as_posix()] = sha256_file(path)
    if observed != inventory or not set(names.values()).issubset(observed):
        raise DualProfileAdapterError("answer bundle inventory mismatch")
    # Provider references retain their exact relative spellings and bytes.
    # RA owns provider/model validation and score production. Transport only
    # prevents references from escaping the declared immutable input bundle.
    provider = _read_object(source / names["bertscore_provider_path"])
    for field in ("package_artifact_path", "model_artifact_path", "tokenizer_artifact_path", "baseline_artifact_path"):
        value = provider.get(field)
        if field == "baseline_artifact_path" and value is None:
            continue
        if not isinstance(value, str) or not value or "\\" in value or ":" in value:
            raise DualProfileAdapterError("answer bundle provider path invalid")
        parts = value.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise DualProfileAdapterError("answer bundle provider path invalid")
        if value not in observed and not any(name.startswith(value + "/") for name in observed):
            raise DualProfileAdapterError("answer bundle provider artifact missing")
    if {"config.json", "operator-request.json"}.intersection(observed):
        raise DualProfileAdapterError("answer bundle collides with reserved operator inputs")
    for relative in observed:
        target = destination / relative
        if target.exists():
            raise DualProfileAdapterError("answer bundle collides with ranked/profile inputs")
    for relative, digest in observed.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
        if sha256_file(target) != digest:
            raise DualProfileAdapterError("answer bundle changed during transport")
    return {key: destination / filename for key, filename in names.items()}

def write_dual_profile_inputs(
    *,
    ranked_bundle: RankedV2InputBundle,
    ranked_binding: RetrievalArenaV2Binding,
    binding: DualProfileEvaluationBinding,
    requirements: list[EvidenceRequirement],
    evidence_units: list[SnapshotEvidenceUnit],
    lineage_candidates: list[SupportLineageCandidate],
    patch_provenance: list[PatchProvenanceArtifact],
    output_dir: str | Path,
    calibration_artifacts: dict[str, str | Path] | None = None,
    answer_bundle_root: str | Path | None = None,
    answer_bundle_inventory: dict[str, str] | None = None,
) -> DualProfileInputBundle:
    """Write exact RA inputs without scoring, judgment collection, or relevance inference."""

    validate_dual_profile_binding(binding, ranked_binding)
    destination = Path(output_dir).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise DualProfileAdapterError("dual-profile input directory must be empty")
    destination.mkdir(parents=True, exist_ok=True)

    ranked_paths = {
        "ranked_dataset_path": (ranked_bundle.dataset_path, destination / "ranked_dataset.v2.json"),
        "automatic_qrels_path": (ranked_bundle.qrels_path, destination / "automatic_qrels.v2.jsonl"),
        "ranked_predictions_path": (ranked_bundle.predictions_path, destination / "ranked_predictions.v2.jsonl"),
        "ranked_metric_policy_path": (ranked_bundle.policy_path, destination / "ranked_metric_policy.v2.json"),
    }
    for source_path, destination_path in ranked_paths.values():
        if not source_path.is_file():
            raise DualProfileAdapterError(f"ranked-v2 input missing:{source_path.name}")
        shutil.copyfile(source_path, destination_path)
    dataset = _read_object(ranked_paths["ranked_dataset_path"][1])
    ranked_policy = _read_object(ranked_paths["ranked_metric_policy_path"][1])
    predictions = _read_rows(ranked_paths["ranked_predictions_path"][1])
    if dataset.get("corpus_snapshot_id") != binding.destination_snapshot_id:
        raise DualProfileAdapterError("stale destination snapshot in ranked dataset")
    if dataset.get("qrels_sha256") != sha256_file(ranked_paths["automatic_qrels_path"][1]):
        raise DualProfileAdapterError("ranked dataset does not bind exact automatic qrels")
    if ranked_policy.get("context_item_budget_k") != binding.context_item_budget_k:
        raise DualProfileAdapterError("dual-profile and ranked cutoff differ")
    query_ids = dataset.get("ordered_query_ids")
    if not isinstance(query_ids, list) or [row.get("query_id") for row in predictions] != query_ids:
        raise DualProfileAdapterError("ranked prediction query order differs from dataset")

    requirement_pairs = [(item.query_id, item.evidence_requirement_id) for item in requirements]
    expected_order = sorted(requirement_pairs, key=lambda pair: (query_ids.index(pair[0]) if pair[0] in query_ids else len(query_ids), pair[1]))
    if not requirements or requirement_pairs != expected_order or len(requirement_pairs) != len(set(requirement_pairs)):
        raise DualProfileAdapterError("evidence requirements must be query/requirement sorted and unique")
    if set(item.query_id for item in requirements) != set(query_ids):
        raise DualProfileAdapterError("every ranked query requires evaluator-only evidence requirements")
    known_requirements = set(requirement_pairs)

    units = {item.unit_sha256: item for item in evidence_units}
    if len(units) != len(evidence_units):
        raise DualProfileAdapterError("duplicate snapshot evidence unit")
    for unit in evidence_units:
        if (unit.query_id, unit.evidence_requirement_id) not in known_requirements:
            raise DualProfileAdapterError("evidence unit references an unknown requirement")
        expected = (
            (binding.source_condition_id, binding.source_snapshot_id)
            if unit.corpus_snapshot_id == binding.source_snapshot_id
            else (binding.destination_condition_id, binding.destination_snapshot_id)
            if unit.corpus_snapshot_id == binding.destination_snapshot_id
            else None
        )
        if expected is None:
            raise DualProfileAdapterError("stale snapshot evidence unit")
        if unit.condition_id != expected[0]:
            raise DualProfileAdapterError("condition-mixing evidence unit")
        expected_repository = (
            (binding.source_repository_commit, binding.source_repository_tree)
            if unit.corpus_snapshot_id == binding.source_snapshot_id
            else (binding.destination_repository_commit, binding.destination_repository_tree)
        )
        if (unit.repository_commit, unit.repository_tree) != expected_repository:
            raise DualProfileAdapterError("evidence unit repository identity differs from frozen binding")

    provenance = {item.provenance_hash: item for item in patch_provenance}
    if len(provenance) != len(patch_provenance):
        raise DualProfileAdapterError("duplicate patch provenance hash")
    for item in patch_provenance:
        _validate_provenance(item, binding.destination_repository_commit)

    seen_edges: set[tuple[str | None, str | None]] = set()
    source_destinations: dict[str, set[str]] = {}
    destination_sources: dict[str, set[str]] = {}
    records: list[dict[str, Any]] = []
    for candidate in lineage_candidates:
        if (candidate.query_id, candidate.evidence_requirement_id) not in known_requirements:
            raise DualProfileAdapterError("lineage candidate references an unknown requirement")
        if candidate.mapping_shape is LineageMappingShape.SPLIT:
            raise DualProfileAdapterError("split lineage is unresolved and rejected")
        if candidate.mapping_shape is LineageMappingShape.CONSOLIDATION:
            raise DualProfileAdapterError("consolidation lineage is unresolved and rejected")
        if candidate.ambiguous:
            raise DualProfileAdapterError("ambiguous lineage is rejected")
        if candidate.contradictory_destination or candidate.conflicting:
            raise DualProfileAdapterError("contradictory or conflicting lineage is rejected")
        source = units.get(candidate.source_unit_sha256) if candidate.source_unit_sha256 else None
        destination_unit = units.get(candidate.destination_unit_sha256) if candidate.destination_unit_sha256 else None
        if candidate.source_unit_sha256 and source is None:
            raise DualProfileAdapterError("lineage references a stale source evidence unit")
        if candidate.destination_unit_sha256 and destination_unit is None:
            raise DualProfileAdapterError("lineage references a stale destination evidence unit")
        if source and source.corpus_snapshot_id != binding.source_snapshot_id:
            raise DualProfileAdapterError("lineage source snapshot is stale")
        if destination_unit and destination_unit.corpus_snapshot_id != binding.destination_snapshot_id:
            raise DualProfileAdapterError("lineage destination snapshot is stale")
        for unit in (source, destination_unit):
            if unit and (
                unit.query_id != candidate.query_id
                or unit.evidence_requirement_id != candidate.evidence_requirement_id
            ):
                raise DualProfileAdapterError("lineage candidate mixes query or requirement identity")
        edge = (candidate.source_unit_sha256, candidate.destination_unit_sha256)
        if edge in seen_edges:
            raise DualProfileAdapterError("duplicate lineage candidate")
        seen_edges.add(edge)
        if source and destination_unit:
            source_destinations.setdefault(source.unit_sha256, set()).add(destination_unit.unit_sha256)
            destination_sources.setdefault(destination_unit.unit_sha256, set()).add(source.unit_sha256)
        record = _derive_lineage_record(candidate, source, destination_unit, binding)
        changed = record["transfer_class"] != "identity_unchanged"
        if changed and not candidate.patch_provenance_hashes:
            raise DualProfileAdapterError("changed lineage requires applied patch provenance")
        for value in candidate.patch_provenance_hashes:
            item = provenance.get(value)
            if item is None:
                raise DualProfileAdapterError("lineage references unknown patch provenance")
            paths = {unit.document_path for unit in (source, destination_unit) if unit is not None}
            if not paths.intersection(item.target_files):
                raise DualProfileAdapterError("patch provenance does not own a lineage document")
        records.append(record)
    if any(len(values) > 1 for values in source_destinations.values()):
        raise DualProfileAdapterError("split lineage is unresolved and rejected")
    if any(len(values) > 1 for values in destination_sources.values()):
        raise DualProfileAdapterError("consolidation lineage is unresolved and rejected")
    records.sort(key=lambda row: (row["query_id"], row["evidence_requirement_id"], row["source_support_target_id"], row["destination_support_target_id"], row["source_evidence_unit_id"], row["destination_evidence_unit_id"]))

    requirements_payload = {
        "schema_version": binding.requirements_schema,
        "dataset_id": dataset["dataset_id"],
        "query_set_id": dataset["query_set_id"],
        "ordered_query_ids": query_ids,
        "requirements": [
            {
                "query_id": item.query_id,
                "evidence_requirement_id": item.evidence_requirement_id,
                "requirement_text": item.requirement_text,
                "requirement_provenance_sha256": item.requirement_provenance_sha256,
            }
            for item in requirements
        ],
    }
    requirements_payload["requirements_sha256"] = sha256_json(requirements_payload)
    requirements_path = destination / "evidence_requirements.v1.json"
    write_json(requirements_path, requirements_payload)

    binding_rows = []
    for unit in sorted(evidence_units, key=lambda item: (item.query_id, item.evidence_requirement_id, item.corpus_snapshot_id, item.support_target_id, item.evidence_unit_id)):
        binding_rows.append(
            {
                "query_id": unit.query_id,
                "evidence_requirement_id": unit.evidence_requirement_id,
                "corpus_snapshot_id": unit.corpus_snapshot_id,
                "support_target_id": unit.support_target_id,
                "evidence_unit_id": unit.evidence_unit_id,
                "normalized_evidence_sha256": unit.normalized_evidence_sha256,
                "bounded_context_sha256": unit.bounded_context_sha256,
                "structural_owner": unit.structural_owner,
                "repository_provenance_sha256": _repository_provenance(
                    unit if unit.corpus_snapshot_id == binding.source_snapshot_id else None,
                    unit if unit.corpus_snapshot_id == binding.destination_snapshot_id else None,
                ),
                "document_provenance_sha256": _document_provenance(unit),
            }
        )
    bindings_payload = {
        "schema_version": binding.bindings_schema,
        "dataset_id": dataset["dataset_id"],
        "query_set_id": dataset["query_set_id"],
        "ordered_snapshot_ids": [binding.source_snapshot_id, binding.destination_snapshot_id],
        "bindings": binding_rows,
    }
    bindings_payload["bindings_sha256"] = sha256_json(bindings_payload)
    bindings_path = destination / "requirement_bindings.v1.json"
    write_json(bindings_path, bindings_payload)

    lineage_payload = {
        "schema_version": binding.lineage_schema,
        "policy_id": binding.lineage_policy_id,
        "source_snapshot_id": binding.source_snapshot_id,
        "destination_snapshot_id": binding.destination_snapshot_id,
        "records": records,
    }
    lineage_payload["lineage_sha256"] = sha256_json(lineage_payload)
    lineage_path = destination / "support_lineage.v1.json"
    write_json(lineage_path, lineage_payload)

    requirement_predictions = [
        {
            "schema_version": "retrieval_arena.requirement_prediction.v1",
            "query_id": row["query_id"],
            "corpus_snapshot_id": binding.destination_snapshot_id,
            "context_item_budget_k": binding.context_item_budget_k,
            "ranked_support_target_ids": [item["support_target_id"] for item in row["items"]],
        }
        for row in predictions
    ]
    requirement_predictions_path = destination / "requirement_predictions.v1.jsonl"
    _write_jsonl(requirement_predictions_path, requirement_predictions)

    policy_id = "docspectra-dual-profile-" + sha256_json(
        {
            "binding_hash": binding.binding_hash,
            "requirements_sha256": requirements_payload["requirements_sha256"],
            "bindings_sha256": bindings_payload["bindings_sha256"],
            "lineage_sha256": lineage_payload["lineage_sha256"],
        }
    )[:24]
    profile_policy = {
        "schema_version": binding.profile_policy_schema,
        "policy_id": policy_id,
        "evaluation_profile": binding.evaluation_profile.value,
        "classification": binding.classification,
        "context_item_budget_k": binding.context_item_budget_k,
        "requirements_sha256": requirements_payload["requirements_sha256"],
        "bindings_sha256": bindings_payload["bindings_sha256"],
        "lineage_policy_id": binding.lineage_policy_id,
        "lineage_sha256": lineage_payload["lineage_sha256"],
        "calibration_requirement": "prohibited" if binding.evaluation_profile is EvaluationProfile.OPERATIONAL_AUTOMATIC else "required",
        "standard_metric_family": ["evidence_recall", "ndcg", "reciprocal_rank"],
        "project_diagnostic_family": ["complete_support", "requirement_coverage", "all_requirements", "support_lineage"],
        "automatic_answer_family": ["lexical", "bertscore_precision", "bertscore_recall", "bertscore_f1"],
        "calibrated_relevance_family": ["bpref", "answer_bearing_relevance"],
        "calibrated_answer_family": ["semantic_answer_quality", "paraphrase_robustness"],
        "calibrated_attribution_family": ["attribution_correctness"],
        "composite_metric": None,
        "runtime_network": "forbidden",
        "interactive_human_work": "forbidden",
    }
    profile_policy["policy_sha256"] = sha256_json(profile_policy)
    profile_policy_path = destination / f"{binding.evaluation_profile.value}.v1.json"
    write_json(profile_policy_path, profile_policy)

    calibration_names = {
        "review_policy_path": "review_policy.v1.json",
        "review_packet_path": "review_packet.v1.json",
        "judgment_artifact_path": "judgment_artifact.v1.json",
    }
    supplied = calibration_artifacts or {}
    if binding.evaluation_profile is EvaluationProfile.OPERATIONAL_AUTOMATIC and supplied:
        raise DualProfileAdapterError("operational_automatic rejects calibration artifacts")
    if binding.evaluation_profile is EvaluationProfile.SCIENTIFIC_CALIBRATION and set(supplied) != set(calibration_names):
        raise DualProfileAdapterError("scientific_calibration requires exact immutable artifacts")
    expected_calibration_hashes = {
        "review_policy_path": binding.review_policy_sha256,
        "review_packet_path": binding.review_packet_sha256,
        "judgment_artifact_path": binding.judgment_artifact_sha256,
    }
    copied_calibration: dict[str, Path | None] = {name: None for name in calibration_names}
    for name, filename in calibration_names.items():
        if name not in supplied:
            continue
        source_path = Path(supplied[name]).resolve()
        if not source_path.is_file() or sha256_file(source_path) != expected_calibration_hashes[name]:
            raise DualProfileAdapterError(f"calibration artifact hash mismatch:{name}")
        target = destination / filename
        shutil.copyfile(source_path, target)
        copied_calibration[name] = target

    answer_paths = _copy_answer_bundle(answer_bundle_root, answer_bundle_inventory, destination)

    config = {
        "schema_version": binding.config_schema,
        "automatic_qrels_snapshot_id": binding.source_snapshot_id,
        "profile_policy_path": profile_policy_path.name,
        "ranked_dataset_path": ranked_paths["ranked_dataset_path"][1].name,
        "automatic_qrels_path": ranked_paths["automatic_qrels_path"][1].name,
        "ranked_predictions_path": ranked_paths["ranked_predictions_path"][1].name,
        "ranked_metric_policy_path": ranked_paths["ranked_metric_policy_path"][1].name,
        "requirements_path": requirements_path.name,
        "bindings_path": bindings_path.name,
        "lineage_path": lineage_path.name,
        "requirement_predictions_path": requirement_predictions_path.name,
        "answer_pairs_path": answer_paths["answer_pairs_path"].name if answer_paths["answer_pairs_path"] else None,
        "bertscore_provider_path": answer_paths["bertscore_provider_path"].name if answer_paths["bertscore_provider_path"] else None,
        "bertscore_scores_path": answer_paths["bertscore_scores_path"].name if answer_paths["bertscore_scores_path"] else None,
        "review_policy_path": copied_calibration["review_policy_path"].name if copied_calibration["review_policy_path"] else None,
        "review_packet_path": copied_calibration["review_packet_path"].name if copied_calibration["review_packet_path"] else None,
        "judgment_artifact_path": copied_calibration["judgment_artifact_path"].name if copied_calibration["judgment_artifact_path"] else None,
    }
    # The registered Docker operator admits a fixed, container-relative
    # configuration path.  The schema remains the external RA schema; only
    # the transport filename is fixed so it cannot be redirected by argv.
    config_path = destination / "config.json"
    write_json(config_path, config)
    path_by_key: dict[str, Path | None] = {
        "profile_policy_path": profile_policy_path,
        "ranked_dataset_path": ranked_paths["ranked_dataset_path"][1],
        "automatic_qrels_path": ranked_paths["automatic_qrels_path"][1],
        "ranked_predictions_path": ranked_paths["ranked_predictions_path"][1],
        "ranked_metric_policy_path": ranked_paths["ranked_metric_policy_path"][1],
        "requirements_path": requirements_path,
        "bindings_path": bindings_path,
        "lineage_path": lineage_path,
        "requirement_predictions_path": requirement_predictions_path,
        "answer_pairs_path": answer_paths["answer_pairs_path"],
        "bertscore_provider_path": answer_paths["bertscore_provider_path"],
        "bertscore_scores_path": answer_paths["bertscore_scores_path"],
        **copied_calibration,
    }
    input_hashes = {
        name: sha256_file(path) if path is not None else None
        for name, path in path_by_key.items()
    }
    input_hashes["config"] = sha256_file(config_path)
    return DualProfileInputBundle(
        destination,
        config_path,
        profile_policy_path,
        requirements_path,
        bindings_path,
        lineage_path,
        requirement_predictions_path,
        ranked_paths["ranked_dataset_path"][1],
        ranked_paths["automatic_qrels_path"][1],
        ranked_paths["ranked_predictions_path"][1],
        ranked_paths["ranked_metric_policy_path"][1],
        dict(sorted(input_hashes.items())),
    )


def normalize_dual_profile_output(
    *,
    output_dir: str | Path,
    input_bundle: DualProfileInputBundle,
    binding: DualProfileEvaluationBinding,
    ranked_binding: RetrievalArenaV2Binding,
) -> DualProfileRunnerOutput:
    """Validate exact external hashes and identities without recalculating scores."""

    validate_dual_profile_binding(binding, ranked_binding)
    root = Path(output_dir).resolve()
    family = "automatic" if binding.evaluation_profile is EvaluationProfile.OPERATIONAL_AUTOMATIC else "calibration"
    paths = {
        "result": root / f"{family}_result.v1.json",
        "replay": root / f"{family}_replay.v1.json",
        "audit": root / f"{family}_audit.v1.json",
        "evidence": root / f"{family}_evidence.v1.json",
        "report": root / f"{family}_report.v1.md",
    }
    if any(not path.is_file() for path in paths.values()):
        raise DualProfileAdapterError("dual-profile output artifact set is incomplete")
    result = _read_object(paths["result"])
    replay = _read_object(paths["replay"])
    policy = _read_object(input_bundle.profile_policy_path)
    expected_result_schema = (
        binding.automatic_result_schema
        if binding.evaluation_profile is EvaluationProfile.OPERATIONAL_AUTOMATIC
        else binding.calibration_result_schema
    )
    expected_replay_schema = (
        binding.automatic_replay_schema
        if binding.evaluation_profile is EvaluationProfile.OPERATIONAL_AUTOMATIC
        else binding.calibration_replay_schema
    )
    if result.get("schema_version") != expected_result_schema or replay.get("schema_version") != expected_replay_schema:
        raise DualProfileAdapterError("dual-profile output schema mismatch")
    if result.get("evaluation_profile") != binding.evaluation_profile.value or replay.get("evaluation_profile") != binding.evaluation_profile.value:
        raise DualProfileAdapterError("dual-profile output profile mismatch")
    if result.get("classification") != binding.classification or replay.get("classification") != binding.classification:
        raise DualProfileAdapterError("dual-profile output classification mismatch")
    if result.get("policy_id") != policy.get("policy_id") or replay.get("policy_id") != policy.get("policy_id"):
        raise DualProfileAdapterError("dual-profile output policy identity mismatch")
    if result.get("result_sha256") != _self_hash(result, "result_sha256"):
        raise DualProfileAdapterError("dual-profile result self-hash mismatch")
    if replay.get("replay_sha256") != _self_hash(replay, "replay_sha256"):
        raise DualProfileAdapterError("dual-profile replay self-hash mismatch")
    if replay.get("policy_sha256") != policy.get("policy_sha256"):
        raise DualProfileAdapterError("dual-profile replay policy hash mismatch")
    if replay.get("result_sha256") != sha256_json(result):
        raise DualProfileAdapterError("dual-profile replay result hash mismatch")
    if result.get("input_hashes") != input_bundle.input_hashes or replay.get("input_hashes") != input_bundle.input_hashes:
        raise DualProfileAdapterError("dual-profile exact input hashes mismatch")
    if result.get("composite_metric") is not None:
        raise DualProfileAdapterError("dual-profile output cannot contain a composite metric")
    standard_aggregate: dict[str, Any] | None = None
    calibration_availability = "imported"
    if binding.evaluation_profile is EvaluationProfile.OPERATIONAL_AUTOMATIC:
        if result.get("judgment_source") != "automatic_qrels_and_exact_lineage":
            raise DualProfileAdapterError("automatic result judgment source mismatch")
        calibration = result.get("calibration")
        if calibration != {"availability": "absent_valid", "required": False}:
            raise DualProfileAdapterError("automatic result requires absent-valid calibration")
        metric_families = result.get("metric_families")
        if not isinstance(metric_families, dict):
            raise DualProfileAdapterError("automatic result metric families are invalid")
        standard = metric_families.get("standard_ranked_retrieval")
        if not isinstance(standard, dict) or not isinstance(standard.get("aggregate"), dict):
            raise DualProfileAdapterError("automatic standard aggregate is missing")
        standard_aggregate = standard["aggregate"]
        _validate_destination_qrel_audit(result=result, input_bundle=input_bundle)
        calibration_availability = "absent_valid"
    elif result.get("judgment_source") != "immutable_imported_judgment_artifact":
        raise DualProfileAdapterError("calibration result lacks immutable judgment source")
    artifact_hashes = {name: sha256_file(path) for name, path in sorted(paths.items())}
    return DualProfileRunnerOutput(
        status=RunStatus.COMPLETED,
        evaluation_profile=binding.evaluation_profile,
        classification=binding.classification,
        policy_id=policy["policy_id"],
        result_schema_version=result["schema_version"],
        replay_schema_version=replay["schema_version"],
        result_content_sha256=result["result_sha256"],
        result_file_sha256=artifact_hashes["result"],
        replay_content_sha256=replay["replay_sha256"],
        replay_file_sha256=artifact_hashes["replay"],
        exact_input_hashes=input_bundle.input_hashes,
        artifact_hashes=artifact_hashes,
        standard_metric_aggregate=standard_aggregate,
        calibration_availability=calibration_availability,
    )
