"""Strict projection to and normalization from external Retrieval Arena v2."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from docspectra_capstone.artifacts import (
    canonical_json,
    sha256_file,
    sha256_json,
    write_json,
)
from docspectra_capstone.contracts.isolation import SupportRecord
from docspectra_capstone.contracts.retrieval import (
    DatasetPreparationManifest,
    RetrievalArenaV2Binding,
    RetrievalRunnerOutput,
)
from docspectra_capstone.contracts.core import RunStatus

RA_V2_COMMIT = "d412e875ade6918cdaca830e7d6914e2da510908"
RA_V2_TREE = "486ceacf11e44c7776746842673fb6cc3c78a31d"
RA_V2_ENGINE_SHA256 = "3d8b3b5283e4a77df85f9f6c8a1c2c99a7421b78fa014ef97f2ddab3037d3dcf"
RANKED_V2_METRICS = (
    "complete_support_at_k",
    "evidence_recall_at_k",
    "mrr_at_k",
    "ndcg_at_k",
)


@dataclass(frozen=True)
class RegisteredRAEndpoint:
    ranked_schema: str
    dual_schema: str
    commit: str
    tree: str
    image: str
    dependency_lock: str


RA_ENDPOINTS = (
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v1",
        "docspectra.dual_profile_evaluation_binding.v1",
        RA_V2_COMMIT, RA_V2_TREE,
        "sha256:93fd715d9a688aea48880dd645d134f364a5f25e7dc5fc543a2911fb37a90816",
        "e68cad00f78ff58d0abfa644338ca46b056b5b74c88efbb98b56f75cdea89bca",
    ),
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v2",
        "docspectra.dual_profile_evaluation_binding.v2",
        "ce5aa504b8aa339595836a2165f257439d043214",
        "17fcc2e1b59282b6c84951402f1f96a24d391fe0",
        "sha256:f2a976c68bdf0cdcf24db596fd9d9c128a431d476381d5f4d8233cae1748d682",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v3",
        "docspectra.dual_profile_evaluation_binding.v3",
        "d00b38dec55941b2df8ff846e347488b6caebbdc",
        "496f6f2e7e97e7c0f3360aae8953ff81c1595cab",
        "sha256:ad915bc7914fcc9faa8124baa382150f7563145b040b159e2f51f7daea9ecec1",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    # S024: passage answers, named operator parameters, provider as 65532.
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v4",
        "docspectra.dual_profile_evaluation_binding.v4",
        "6bcf6d8fb67798bb37c3d5bc62be87ed0a1a7961",
        "6a751a290981e56e8ec338a36232be738a588af9",
        "sha256:7ca3e5c3703aaca901371fc95c6a989c40244e746296821d3670deeb8b4dc5aa",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    # S025: config-declared providers (rag_lexical_topk, rag_graph_ranked_expand)
    # with per-candidate graph extraction at candidate-retrieve.
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v5",
        "docspectra.dual_profile_evaluation_binding.v5",
        "b531fbf0334a63d982fee62575eb70be4e10dd9a",
        "16abfd62ee85e9c3f43242f434b911f209ffb3f5",
        "sha256:d1edeb01b0c3866c7c843e76d668577be76ac0b0d295dae1da9295e48d7899e2",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    # S026: the navigator provider (rag_llm_guided_search) admitted at
    # candidate-retrieve with the host-model-alias network exception and
    # published action traces.
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v6",
        "docspectra.dual_profile_evaluation_binding.v6",
        "f29a11c055d3a87e5d5bd4c891f08b65981efcd5",
        "dd8e97efce5dd4fdae0402dba88e1de7452ab804",
        "sha256:84a4b1b6e6cd0f38209b58848acbb171c982af281ece5824096848b4b8a9d4a7",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    # S044: the corpus import policy is declared per request and
    # cikm_flat_path_sha1_lower_v1 (the support ids' rule) is admitted; the
    # S036 reachability surface is in this tree too.
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v7",
        "docspectra.dual_profile_evaluation_binding.v7",
        "9b95cbcdf418b7e3dbcad9214a4f0aa78a3ade63",
        "2f91d74a95e1928e291af8ffaeee6911272af85f",
        "sha256:bf70fecab06027a512ee7162911258d4e6895da2eca906c44d07b47f3c30944e",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    # S046: the repo-search agent reader (rag_repo_search_agent and its
    # _nolinks variant) admitted at candidate-retrieve with the navigator's
    # network exception, e007c traces validated at finalize.
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v8",
        "docspectra.dual_profile_evaluation_binding.v8",
        "eb4bc1d1c825976d9cb3a467a4099d1712af7a7f",
        "fb07fee17ccd5c6212ebafd051d9e30afd9adb1b",
        "sha256:7c70d90ceb9491edd91be3be6d63e79342af7b2f4f44110e600d83664d900210",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    # S047: the request-declared corpus exclusion (cikm_faq_pattern_v1)
    # applied at prepare -- excluded pages neither imported nor graph nodes --
    # and named in the launch record and the operator receipt.
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v9",
        "docspectra.dual_profile_evaluation_binding.v9",
        "0015ea4236a47888f177e6e34df1778f1f363c8c",
        "7ebeb298366eb6e161d0606a7bba34d63957e6d8",
        "sha256:0671633cdd38ce3fa80ffb65f32cd426a75c9fcc7bd87f594d9e691dd52c3d3d",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    # S046b: the repo-search reader's landing policy declared per request
    # (tokenised_content_words_v1 beside search_question_text), recomputed at
    # finalize; binds the S048 docs-only commits with it.
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v10",
        "docspectra.dual_profile_evaluation_binding.v10",
        "2f5f6b87efb38de6c9ac486a615664b35b9702fe",
        "6dacbe431e4edf1663a45ce679890bc97ba3adbb",
        "sha256:4fe5dbad38c2f8b6b57e069a2f6401a4ce30046def5761d702c77de4ce2679ae",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
    # S023: the corpus exclusion cikm_faq_pattern_v2 -- the corpus's own FAQ
    # pattern list declared per request plus the CIKM exporter's
    # underscore-directory skip -- for the Elasticsearch and VS Code corpora;
    # v1 requests are admitted unchanged.
    RegisteredRAEndpoint(
        "docspectra.retrieval_arena_v2_binding.v11",
        "docspectra.dual_profile_evaluation_binding.v11",
        "58274f0ab67fa51b0957df8b783c93446ace1d2b",
        "2ced1a5a1ec4ddc7858c3451ef0b672b3e399aed",
        "sha256:e8f7ce0f4e87490146431057ab0495689082ea938bdf1635c65878fcfaf84015",
        "009e4e3c1f6bf70e33542f412e459dec0560ef7abe751be65591f59fcced34e2",
    ),
)


def endpoint_for_source(commit: str, tree: str) -> RegisteredRAEndpoint:
    """Resolve one exact (commit, tree) pair to its registered endpoint."""
    for endpoint in RA_ENDPOINTS:
        if (commit, tree) == (endpoint.commit, endpoint.tree):
            return endpoint
    raise RankedV2AdapterError("Retrieval Arena endpoint unknown:source")


def registered_ra_endpoint(binding: RetrievalArenaV2Binding) -> RegisteredRAEndpoint:
    """Resolve one explicit version to one indivisible qualified endpoint."""
    for endpoint in RA_ENDPOINTS:
        if binding.schema_version == endpoint.ranked_schema:
            if (binding.retrieval_arena_commit, binding.retrieval_arena_tree) != (endpoint.commit, endpoint.tree):
                raise RankedV2AdapterError("Retrieval Arena v2 binding mismatch:source endpoint")
            return endpoint
    raise RankedV2AdapterError("Retrieval Arena v2 binding mismatch:schema_version")

class RankedV2AdapterError(ValueError):
    pass


@dataclass(frozen=True)
class RankedV2InputBundle:
    output_dir: Path
    dataset_path: Path
    qrels_path: Path
    predictions_path: Path
    policy_path: Path


def validate_ranked_v2_binding(binding: RetrievalArenaV2Binding) -> None:
    endpoint = registered_ra_endpoint(binding)
    expected = {
        "retrieval_arena_commit": endpoint.commit,
        "retrieval_arena_tree": endpoint.tree,
        "metric_schema_version": "retrieval_arena.ranked_metrics.v2",
        "primary_metric": "evidence_recall_at_k",
        "declared_metrics": list(RANKED_V2_METRICS),
        "engine_name": "ir_measures",
        "engine_version": "0.4.3",
        "engine_artifact_sha256": RA_V2_ENGINE_SHA256,
        "provider_name": "pytrec_eval",
        "provider_version": "0.5.10",
        "parity_oracle_name": "trec_eval",
        "parity_oracle_version": "9.0.8",
    }
    for name, value in expected.items():
        if getattr(binding, name) != value:
            raise RankedV2AdapterError(f"Retrieval Arena v2 binding mismatch:{name}")


def validate_ranked_v2_replication_continuity(
    *,
    e_exp1_binding: RetrievalArenaV2Binding,
    e_exp1_s_binding: RetrievalArenaV2Binding,
) -> None:
    """Require the local and Spark experiments to share one scoring identity."""

    validate_ranked_v2_binding(e_exp1_binding)
    validate_ranked_v2_binding(e_exp1_s_binding)
    if e_exp1_binding.binding_hash != e_exp1_s_binding.binding_hash:
        raise RankedV2AdapterError("E-EXP1-S ranked-v2 binding differs from E-EXP1")
    if e_exp1_binding.model_dump(mode="json") != e_exp1_s_binding.model_dump(mode="json"):
        raise RankedV2AdapterError("ranked-v2 binding hash collision or representation drift")


def _groups(records: list[SupportRecord]) -> dict[str, str]:
    remaining = {record.query_id: set(record.support_target_ids) for record in records}
    groups: dict[str, str] = {}
    while remaining:
        seed = min(remaining)
        members = {seed}
        targets = set(remaining[seed])
        changed = True
        while changed:
            changed = False
            for query_id, values in remaining.items():
                if query_id not in members and targets & values:
                    members.add(query_id)
                    targets.update(values)
                    changed = True
        group_id = "support-group-" + sha256_json({"queries": sorted(members), "targets": sorted(targets)})[:16]
        for query_id in sorted(members):
            groups[query_id] = group_id
            remaining.pop(query_id)
    return groups


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8", newline="\n")


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RankedV2AdapterError(f"ranked-v2 artifact must be an object:{path.name}")
    return value


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise RankedV2AdapterError(f"ranked-v2 JSONL row must be an object:{path.name}:{line_number}")
        rows.append(value)
    return rows


def write_ranked_v2_inputs(
    *,
    dataset_manifest: DatasetPreparationManifest,
    support_records: list[SupportRecord],
    document_id_map: list[dict[str, Any]],
    retrieval_predictions: list[dict[str, Any]],
    binding: RetrievalArenaV2Binding,
    output_dir: str | Path,
) -> RankedV2InputBundle:
    """Project evaluator-only records into the strict external v2 contract."""

    validate_ranked_v2_binding(binding)
    destination = Path(output_dir).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise RankedV2AdapterError("ranked-v2 input directory must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    if not support_records:
        raise RankedV2AdapterError("ranked-v2 requires support records")
    query_ids = [record.query_id for record in support_records]
    if query_ids != sorted(set(query_ids)):
        raise RankedV2AdapterError("support records must be query-ID sorted and unique")
    if dataset_manifest.query_set_id == "" or dataset_manifest.support_surface_id == "":
        raise RankedV2AdapterError("dataset manifest lacks ranked identities")

    map_keys = {"internal_document_id", "retrieval_document_id", "source_path"}
    retrieval_to_target: dict[str, str] = {}
    internal_to_target: dict[str, str] = {}
    admitted_targets: set[str] = set()
    for row in document_id_map:
        if set(row) != map_keys or any(not isinstance(row[key], str) or not row[key] for key in map_keys):
            raise RankedV2AdapterError("document mapping uses an invalid shape")
        target = row["retrieval_document_id"]
        if target in admitted_targets or row["internal_document_id"] in internal_to_target:
            raise RankedV2AdapterError("document mapping identities must be unique")
        admitted_targets.add(target)
        retrieval_to_target[target] = target
        internal_to_target[row["internal_document_id"]] = target

    mapped_support: dict[str, list[str]] = {}
    for record in support_records:
        targets = []
        for target in record.support_target_ids:
            mapped = retrieval_to_target.get(target) or internal_to_target.get(target)
            if mapped is None:
                raise RankedV2AdapterError(f"support target lacks document mapping:{target}")
            targets.append(mapped)
        mapped_support[record.query_id] = sorted(set(targets))

    prediction_by_query: dict[str, dict[str, Any]] = {}
    for row in retrieval_predictions:
        query_id = row.get("question_id")
        context = row.get("retrieved_context")
        if (
            not {"question_id", "retrieved_context"}.issubset(row)
            or query_id not in mapped_support
            or query_id in prediction_by_query
        ):
            raise RankedV2AdapterError("retrieval prediction query identity is invalid")
        if not isinstance(context, list):
            raise RankedV2AdapterError("retrieved_context must be a list")
        projected: list[dict[str, Any]] = []
        seen: set[str] = set()
        duplicate_rows: list[dict[str, Any]] = []
        for source_rank, item in enumerate(context, 1):
            if not isinstance(item, dict) or not isinstance(item.get("doc_id"), str):
                raise RankedV2AdapterError("retrieved context requires string doc_id")
            score = item.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise RankedV2AdapterError("retrieved context requires numeric score")
            target = retrieval_to_target.get(item["doc_id"]) or internal_to_target.get(item["doc_id"])
            if target is None:
                raise RankedV2AdapterError(f"retrieved item lacks document mapping:{item['doc_id']}")
            if target in seen:
                duplicate_rows.append({"source_rank": source_rank, "source_item_id": item["doc_id"], "support_target_id": target})
                continue
            seen.add(target)
            projected.append({
                "support_target_id": target,
                "score": float(score),
                "source_rank": source_rank,
                "source_item_id": item["doc_id"],
                "source_provenance_sha256": sha256_json(item),
            })
        projected.sort(key=lambda item: (-item["score"], item["support_target_id"]))
        for rank, item in enumerate(projected, 1):
            item["rank"] = rank
        prediction_by_query[query_id] = {
            "schema_version": "retrieval_arena.ranked_prediction.v2",
            "query_id": query_id,
            "context_item_budget_k": binding.context_item_budget_k,
            "max_rank": len(projected),
            "retrieval_exhausted": len(projected) < binding.context_item_budget_k,
            "items": projected,
            "duplicate_collapse_count": len(duplicate_rows),
            "duplicate_collapse_sha256": sha256_json(duplicate_rows) if duplicate_rows else None,
        }
    if list(prediction_by_query) != query_ids:
        raise RankedV2AdapterError("predictions must exactly follow support-record queries")

    qrels = []
    for query_id in query_ids:
        for target in sorted(admitted_targets):
            relevant = int(target in mapped_support[query_id])
            qrels.append({
                "query_id": query_id, "support_target_id": target, "relevance": relevant,
                "judgment_id": "support-" + sha256_json({"query": query_id, "target": target})[:16],
                "judgment_provenance_sha256": dataset_manifest.held_out_records_hash,
            })
    qrels_path = destination / "qrels.v2.jsonl"
    predictions_path = destination / "predictions.v2.jsonl"
    _write_jsonl(qrels_path, qrels)
    _write_jsonl(predictions_path, [prediction_by_query[query_id] for query_id in query_ids])
    groups = _groups(support_records)
    dataset_payload = {
        "schema_version": "retrieval_arena.ranked_dataset.v2",
        "dataset_id": dataset_manifest.dataset_id, "corpus_id": dataset_manifest.corpus_id,
        "query_set_id": dataset_manifest.query_set_id, "support_surface_id": dataset_manifest.support_surface_id,
        "corpus_snapshot_id": dataset_manifest.corpus_snapshot_id, "graph_snapshot_id": dataset_manifest.graph_snapshot_id or "none",
        "ranked_item_granularity": "support_target", "qrels_scope": "complete", "relevance_scale": "binary",
        "judgment_policy_id": "docspectra-support-record-v1",
        "judgment_provenance_sha256": dataset_manifest.held_out_records_hash,
        "ordered_query_ids": query_ids, "support_group_by_query": {query_id: groups[query_id] for query_id in query_ids},
        "qrels_sha256": sha256_file(qrels_path), "dataset_manifest_sha256": dataset_manifest.manifest_hash,
    }
    dataset_path = destination / "dataset.v2.json"
    write_json(dataset_path, dataset_payload)
    policy_payload = {
        "schema_version": "retrieval_arena.ranked_metric_policy.v2", "policy_id": binding.binding_hash,
        "primary_metric": "evidence_recall", "secondary_metrics": ["complete_support", "ndcg", "reciprocal_rank"],
        "context_item_budget_k": binding.context_item_budget_k, "gain": "identity", "discount": "log2_rank_plus_one",
        "aggregation": "query_macro", "uncertainty_unit": "connected_support_group", "qrels_scope": "complete",
        "unjudged_policy": "unavailable_ndcg", "tie_policy": "score_desc_target_id_asc", "duplicate_policy": "reject",
        "engine_name": binding.engine_name, "engine_version": binding.engine_version,
        "engine_artifact_sha256": binding.engine_artifact_sha256,
        "provider_name": binding.provider_name, "provider_version": binding.provider_version,
        "parity_oracle_name": binding.parity_oracle_name, "parity_oracle_version": binding.parity_oracle_version,
        "parity_corpus_sha256": binding.parity_corpus_sha256,
    }
    policy_payload["policy_sha256"] = sha256_json(policy_payload)
    policy_path = destination / "policy.v2.json"
    write_json(policy_path, policy_payload)
    return RankedV2InputBundle(destination, dataset_path, qrels_path, predictions_path, policy_path)


def normalize_ranked_v2_output(*, output_dir: str | Path, binding: RetrievalArenaV2Binding) -> RetrievalRunnerOutput:
    """Validate the external v2 result without reproducing metric arithmetic."""

    validate_ranked_v2_binding(binding)
    root = Path(output_dir).resolve()
    aggregate_path = root / "ranked_aggregate.v2.json"
    replay_path = root / "ranked_replay.v2.json"
    scores_path = root / "ranked_item_scores.v2.jsonl"
    aggregate = _read_object(aggregate_path)
    replay = _read_object(replay_path)
    scores = _read_rows(scores_path)
    aggregate_keys = {
        "schema_version", "dataset_id", "policy_id", "cutoff", "query_count",
        "support_group_count", "macro_evidence_recall", "macro_complete_support",
        "macro_ndcg", "mrr", "available_counts", "unavailable_counts",
        "unavailable_reasons", "per_query_scores_sha256", "aggregate_sha256",
    }
    replay_keys = {
        "schema_version", "dataset_sha256", "qrels_sha256", "predictions_sha256",
        "policy_sha256", "per_query_scores_sha256", "aggregate_sha256", "engine_name",
        "engine_version", "engine_artifact_sha256", "provider_name", "provider_version",
        "context_item_budget_k", "ordered_query_ids", "ordered_support_group_ids",
        "replay_sha256",
    }
    if set(aggregate) != aggregate_keys or set(replay) != replay_keys:
        raise RankedV2AdapterError("ranked-v2 output field shape mismatch")
    if aggregate.get("schema_version") != "retrieval_arena.ranked_aggregate.v2" or replay.get("schema_version") != "retrieval_arena.ranked_replay.v2":
        raise RankedV2AdapterError("ranked-v2 output schema mismatch")
    aggregate_payload = dict(aggregate)
    aggregate_hash = aggregate_payload.pop("aggregate_sha256")
    replay_payload = dict(replay)
    replay_hash = replay_payload.pop("replay_sha256")
    if aggregate_hash != sha256_json(aggregate_payload) or replay_hash != sha256_json(replay_payload):
        raise RankedV2AdapterError("ranked-v2 output self-hash mismatch")
    if replay["per_query_scores_sha256"] != sha256_file(scores_path) or replay["aggregate_sha256"] != sha256_file(aggregate_path):
        raise RankedV2AdapterError("ranked-v2 output artifact hash mismatch")
    if aggregate["query_count"] != len(scores):
        raise RankedV2AdapterError("ranked-v2 output query count mismatch")
    if replay.get("engine_name") != binding.engine_name or replay.get("engine_version") != binding.engine_version or replay.get("engine_artifact_sha256") != binding.engine_artifact_sha256:
        raise RankedV2AdapterError("ranked-v2 output engine identity mismatch")
    if replay.get("provider_name") != binding.provider_name or replay.get("provider_version") != binding.provider_version:
        raise RankedV2AdapterError("ranked-v2 output provider identity mismatch")
    if replay.get("context_item_budget_k") != binding.context_item_budget_k or aggregate.get("cutoff") != binding.context_item_budget_k:
        raise RankedV2AdapterError("ranked-v2 output cutoff mismatch")
    if aggregate.get("per_query_scores_sha256") != sha256_json(scores):
        raise RankedV2AdapterError("ranked-v2 per-query identity mismatch")
    source = {
        "evidence_recall_at_k": aggregate.get("macro_evidence_recall"),
        "complete_support_at_k": aggregate.get("macro_complete_support"),
        "ndcg_at_k": aggregate.get("macro_ndcg"),
        "mrr_at_k": aggregate.get("mrr"),
    }
    metrics: dict[str, float] = {}
    unavailable: dict[str, str] = {}
    for name in RANKED_V2_METRICS:
        value = source[name]
        if value is None:
            unavailable[name] = "external_metric_unavailable"
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RankedV2AdapterError(f"ranked-v2 metric must be numeric:{name}")
        else:
            metrics[name] = float(value)
    return RetrievalRunnerOutput(
        status=RunStatus.COMPLETED,
        metrics=metrics,
        metric_schema_version=binding.metric_schema_version,
        unavailable_metrics=unavailable,
        artifact_paths=sorted(str(path) for path in (aggregate_path, replay_path, scores_path)),
    )
