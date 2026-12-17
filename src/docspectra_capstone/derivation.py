"""Canonical corpus-to-selection provenance compiler and fail-closed validator."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Iterable

from pydantic import ValidationError

from .artifacts import (
    canonical_json_bytes,
    finalize_manifest,
    read_json,
    read_jsonl,
    sha256_json,
    sha256_jsonl,
    stable_id,
    validate_manifest_hash,
    write_json,
)
from .contracts import (
    CandidateSelectionReport,
    CandidateTargetSelection,
    CorpusSnapshot,
    DerivationSetManifest,
    DerivationStage,
    GraphSnapshot,
    ImprovementCandidate,
    MetricConfiguration,
    MetricRecord,
    NamedIdentityHash,
    RuleCatalogIdentity,
    SelectionPolicyIdentity,
    SignalFinding,
    SourceSnapshotIdentity,
    TargetScope,
)
from .identity import (
    IdentifierAlgorithm,
    IdentityDag,
    IdentityReference,
    IdentityRole,
    IdentityValidationError,
    compile_identity_dag,
    make_identity_reference,
    make_transformation_edge,
    validate_identity_dag,
)

CORPUS_DERIVATION_FILE = "corpus_derivation.json"
METRIC_SET_FILE = "metric_observation_set.json"
FINDING_SET_FILE = "finding_set.json"
SELECTION_SET_FILE = "selection_set.json"
DAG_FILE = "derivation_dag.json"


class DerivationFailureCode(str, Enum):
    MISSING_PROOF = "derivation_proof_missing"
    SELF_HASH = "derivation_self_hash_mismatch"
    SOURCE = "derivation_source_mismatch"
    CORPUS = "derivation_corpus_mismatch"
    GRAPH = "derivation_graph_mismatch"
    CONFIGURATION = "derivation_configuration_mismatch"
    POLICY = "derivation_policy_mismatch"
    ARTIFACT = "derivation_artifact_mismatch"
    RECORD_SET = "derivation_record_set_mismatch"
    TARGET = "derivation_target_mismatch"
    TRANSFORMATION = "derivation_transformation_mismatch"
    LEGACY_INSUFFICIENT = "derivation_legacy_insufficient"


class DerivationValidationError(ValueError):
    def __init__(self, code: DerivationFailureCode, message: str):
        super().__init__(f"{code.value}: {message}")
        self.code = code


def _named_hash(name: str, identity: str, digest: str) -> NamedIdentityHash:
    return NamedIdentityHash(name=name, identity=identity, sha256=digest)


def _manifest(payload: dict[str, object]) -> DerivationSetManifest:
    draft = DerivationSetManifest.model_validate(payload)
    return DerivationSetManifest.model_validate_json(
        canonical_json_bytes(finalize_manifest(draft))
    )


def _write_stage(root: Path, name: str, manifest: DerivationSetManifest, dag: IdentityDag) -> None:
    write_json(root / name, manifest)
    write_json(root / DAG_FILE, dag)


def _extend_dag(
    dag: IdentityDag | None,
    *,
    nodes: Iterable[IdentityReference],
    edges: Iterable[object],
) -> IdentityDag:
    existing_nodes = list(dag.nodes) if dag is not None else []
    existing_edges = list(dag.edges) if dag is not None else []
    by_id = {node.identity_id: node for node in [*existing_nodes, *nodes]}
    edge_by_id = {edge.edge_id: edge for edge in [*existing_edges, *edges]}
    return compile_identity_dag(by_id.values(), edge_by_id.values())


def _load_dag(root: Path) -> IdentityDag:
    path = root / DAG_FILE
    if not path.is_file():
        raise DerivationValidationError(
            DerivationFailureCode.MISSING_PROOF,
            f"required typed derivation DAG is missing: {path.name}",
        )
    try:
        dag = read_json(path, IdentityDag)
    except (OSError, ValueError, ValidationError) as error:
        raise DerivationValidationError(
            DerivationFailureCode.TRANSFORMATION,
            f"typed derivation DAG is invalid: {error}",
        ) from error
    try:
        validate_identity_dag(dag)
    except IdentityValidationError as error:
        raise DerivationValidationError(
            DerivationFailureCode.TRANSFORMATION, str(error)
        ) from error
    return dag


def _load_stage(root: Path, name: str, expected: DerivationStage) -> DerivationSetManifest:
    path = root / name
    if not path.is_file():
        raise DerivationValidationError(
            DerivationFailureCode.MISSING_PROOF,
            f"required {expected.value} proof is missing: {name}",
        )
    try:
        manifest = read_json(path, DerivationSetManifest)
        validate_manifest_hash(manifest)
    except (OSError, ValueError, ValidationError) as error:
        raise DerivationValidationError(
            DerivationFailureCode.SELF_HASH,
            f"{name} is invalid: {error}",
        ) from error
    if manifest.stage != expected:
        raise DerivationValidationError(
            DerivationFailureCode.TRANSFORMATION,
            f"{name} has stage {manifest.stage.value}, expected {expected.value}",
        )
    dag = _load_dag(root)
    if manifest.identity_dag_manifest_hash != dag.manifest_hash:
        stage_roles = {
            DerivationStage.CORPUS: IdentityRole.CORPUS_SNAPSHOT,
            DerivationStage.METRICS: IdentityRole.METRIC_OBSERVATION_SET,
            DerivationStage.FINDINGS: IdentityRole.FINDING_SET,
            DerivationStage.SELECTION: IdentityRole.SELECTION_SET,
        }
        expected_ref = make_identity_reference(stage_roles[expected], manifest.set_id)
        matching_edges = [
            edge
            for edge in dag.edges
            if edge.policy_id == manifest.transformation_policy_id
            and edge.policy_version == manifest.transformation_version
            and expected_ref.identity_id in edge.ordered_output_identity_ids
        ]
        if (
            not any(node.identity_id == expected_ref.identity_id for node in dag.nodes)
            or not matching_edges
        ):
            raise DerivationValidationError(
                DerivationFailureCode.TRANSFORMATION,
                f"{name} is not preserved in the advanced derivation DAG",
            )
    return manifest


def compile_corpus_derivation(
    *,
    snapshot: CorpusSnapshot,
    source_identity: SourceSnapshotIdentity | None,
    output_dir: str | Path,
) -> DerivationSetManifest:
    """Bind the exact translated execution representation to ingestion output."""

    root = Path(output_dir)
    translated_commit = snapshot.translated_execution_commit or snapshot.git_commit
    translated_tree = snapshot.translated_execution_tree
    if translated_commit is None or translated_tree is None:
        raise DerivationValidationError(
            DerivationFailureCode.LEGACY_INSUFFICIENT,
            "translated execution commit/tree are required for corpus proof",
        )
    prior: IdentityDag | None = None
    if source_identity is not None and source_identity.source_git_dag is not None:
        prior = IdentityDag.model_validate_json(
            canonical_json_bytes(source_identity.source_git_dag)
        )
        validate_identity_dag(prior)
    commit = make_identity_reference(
        IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
        translated_commit,
        IdentifierAlgorithm.GIT_SHA1,
    )
    tree = make_identity_reference(
        IdentityRole.TRANSLATED_SNAPSHOT_TREE,
        translated_tree,
        IdentifierAlgorithm.GIT_SHA1,
    )
    corpus = make_identity_reference(IdentityRole.CORPUS, snapshot.corpus_id)
    corpus_snapshot = make_identity_reference(
        IdentityRole.CORPUS_SNAPSHOT, snapshot.snapshot_id
    )
    edge = make_transformation_edge(
        policy_id="ingest-corpus-v2",
        policy_version=snapshot.ingestion_version,
        inputs=[commit, tree],
        outputs=[corpus, corpus_snapshot],
        parameters={
            "source_descriptor_hash": snapshot.source_descriptor_hash,
            "ingestion_config_hash": snapshot.ingestion_config_hash,
            "content_hash": snapshot.content_hash,
            "snapshot_manifest_hash": snapshot.manifest_hash,
        },
    )
    dag = _extend_dag(
        prior,
        nodes=[commit, tree, corpus, corpus_snapshot],
        edges=[edge],
    )
    artifact_hashes = [
        _named_hash(name, name, digest)
        for name, digest in sorted(snapshot.artifact_hashes.items())
        if name not in {"audit_log.jsonl", "trace_events.jsonl"}
    ]
    payload: dict[str, object] = {
        "stage": DerivationStage.CORPUS,
        "set_id": snapshot.snapshot_id,
        "corpus_id": snapshot.corpus_id,
        "corpus_snapshot_id": snapshot.snapshot_id,
        "transformation_policy_id": "ingest-corpus-v2",
        "transformation_version": snapshot.ingestion_version,
        "ordered_input_ids": sorted([commit.identity_id, tree.identity_id]),
        "ordered_output_ids": sorted(
            [corpus.identity_id, corpus_snapshot.identity_id]
        ),
        "configuration_hashes": [
            _named_hash(
                "ingestion_config",
                snapshot.ingestion_version,
                snapshot.ingestion_config_hash,
            )
        ],
        "policy_hashes": [
            _named_hash(
                "source_descriptor",
                snapshot.source_identity_id or "direct-local-git-observation",
                snapshot.source_descriptor_hash,
            )
        ],
        "artifact_hashes": artifact_hashes,
        "record_ids": sorted(
            entry.document_id for entry in snapshot.file_inventory
        ),
        "identity_dag_manifest_hash": dag.manifest_hash,
        "created_at": snapshot.created_at,
        "manifest_hash": "0" * 64,
    }
    manifest = _manifest(payload)
    _write_stage(root, CORPUS_DERIVATION_FILE, manifest, dag)
    return manifest


def validate_corpus_derivation(root: str | Path) -> DerivationSetManifest:
    directory = Path(root)
    manifest = _load_stage(
        directory, CORPUS_DERIVATION_FILE, DerivationStage.CORPUS
    )
    snapshot = read_json(directory / "corpus_snapshot.json", CorpusSnapshot)
    try:
        validate_manifest_hash(snapshot)
    except ValueError as error:
        raise DerivationValidationError(
            DerivationFailureCode.SELF_HASH,
            f"corpus snapshot is invalid: {error}",
        ) from error
    if (
        manifest.corpus_id != snapshot.corpus_id
        or manifest.corpus_snapshot_id != snapshot.snapshot_id
        or manifest.set_id != snapshot.snapshot_id
    ):
        raise DerivationValidationError(
            DerivationFailureCode.CORPUS, "corpus derivation does not match snapshot"
        )
    expected_records = sorted(
        entry.document_id for entry in snapshot.file_inventory
    )
    if manifest.record_ids != expected_records:
        raise DerivationValidationError(
            DerivationFailureCode.RECORD_SET,
            "corpus derivation document set does not match inventory",
        )
    declared = {item.name: item.sha256 for item in manifest.artifact_hashes}
    for name, expected in declared.items():
        path = directory / name
        if not path.is_file() or sha256_jsonl(path) != expected:
            raise DerivationValidationError(
                DerivationFailureCode.ARTIFACT,
                f"corpus artifact is missing or stale: {name}",
            )
    return manifest


def metric_definition_id(record: MetricRecord) -> str:
    return stable_id(
        "metric_definition",
        {
            "metric_family": record.metric_family.value,
            "metric_name": record.metric_name,
            "target_type": record.target_type.value,
            "evaluator_version": record.evaluator_version,
        },
    )


def metric_observation_id(
    *,
    metric_family: str,
    metric_name: str,
    target_type: str,
    target_id: str,
    value: object,
    value_type: str,
    evaluator_version: str,
    metric_configuration_id: str,
    corpus_snapshot_id: str,
    graph_snapshot_id: str | None,
    target_binding_id: str,
) -> str:
    definition = stable_id(
        "metric_definition",
        {
            "metric_family": metric_family,
            "metric_name": metric_name,
            "target_type": target_type,
            "evaluator_version": evaluator_version,
        },
    )
    return stable_id(
        "metric_observation",
        {
            "metric_definition_id": definition,
            "target_entity_id": target_id,
            "target_binding_id": target_binding_id,
            "corpus_snapshot_id": corpus_snapshot_id,
            "graph_snapshot_id": graph_snapshot_id,
            "metric_configuration_id": metric_configuration_id,
            "value_type": value_type,
            "value": value,
        },
    )


def compile_metric_derivation(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    graph: GraphSnapshot,
    configuration: MetricConfiguration,
    records: list[MetricRecord],
    created_at: datetime,
) -> DerivationSetManifest:
    source = Path(input_dir)
    destination = Path(output_dir)
    corpus_manifest = validate_corpus_derivation(source)
    prior = _load_dag(source)
    if (
        graph.corpus_id != corpus_manifest.corpus_id
        or graph.corpus_snapshot_id != corpus_manifest.corpus_snapshot_id
    ):
        raise DerivationValidationError(
            DerivationFailureCode.GRAPH,
            "graph snapshot does not derive from the corpus snapshot",
        )
    graph_ref = make_identity_reference(
        IdentityRole.GRAPH_SNAPSHOT, graph.graph_snapshot_id
    )
    corpus_ref = make_identity_reference(
        IdentityRole.CORPUS_SNAPSHOT, graph.corpus_snapshot_id
    )
    graph_edge = make_transformation_edge(
        policy_id="project-graph-v1",
        policy_version=graph.transformation_version,
        inputs=[corpus_ref],
        outputs=[graph_ref],
        parameters={
            "projection": graph.projection,
            "content_hash": graph.content_hash,
            "manifest_hash": graph.manifest_hash,
            "source_artifact_hashes": graph.source_artifact_hashes,
        },
    )
    config_hash = sha256_json(configuration)
    config_ref = make_identity_reference(
        IdentityRole.METRIC_CONFIGURATION, configuration.configuration_id
    )
    metrics_hash = sha256_jsonl(destination / "metrics.jsonl")
    observation_ids = sorted(record.metric_id for record in records)
    metric_set_id = stable_id(
        "metric_observation_set",
        {
            "corpus_snapshot_id": graph.corpus_snapshot_id,
            "graph_snapshot_id": graph.graph_snapshot_id,
            "metric_configuration_id": configuration.configuration_id,
            "metric_configuration_hash": config_hash,
            "evaluator_versions": sorted(
                {record.evaluator_version for record in records}
            ),
            "observation_ids": observation_ids,
            "transformation_version": "metric-observation-set-v1",
        },
    )
    set_ref = make_identity_reference(
        IdentityRole.METRIC_OBSERVATION_SET, metric_set_id
    )
    metric_edge = make_transformation_edge(
        policy_id="observe-metrics-v1",
        policy_version="metric-observation-set-v1",
        inputs=[corpus_ref, graph_ref, config_ref],
        outputs=[set_ref],
        parameters={
            "metrics_artifact_hash": metrics_hash,
            "observation_ids": observation_ids,
            "evaluator_versions": sorted(
                {record.evaluator_version for record in records}
            ),
        },
    )
    dag = _extend_dag(
        prior,
        nodes=[corpus_ref, graph_ref, config_ref, set_ref],
        edges=[graph_edge, metric_edge],
    )
    target_bindings = sorted(
        {
            record.target_provenance.target_binding_id
            for record in records
            if record.target_provenance is not None
            and record.target_provenance.target_binding_id is not None
        }
    )
    manifest = _manifest(
        {
            "stage": DerivationStage.METRICS,
            "set_id": metric_set_id,
            "corpus_id": graph.corpus_id,
            "corpus_snapshot_id": graph.corpus_snapshot_id,
            "graph_snapshot_id": graph.graph_snapshot_id,
            "metric_observation_set_id": metric_set_id,
            "transformation_policy_id": "observe-metrics-v1",
            "transformation_version": "metric-observation-set-v1",
            "ordered_input_ids": sorted(
                [corpus_ref.identity_id, graph_ref.identity_id, config_ref.identity_id]
            ),
            "ordered_output_ids": [set_ref.identity_id],
            "configuration_hashes": [
                _named_hash(
                    "metric_configuration",
                    configuration.configuration_id,
                    config_hash,
                )
            ],
            "policy_hashes": [
                _named_hash(
                    "graph_projection",
                    graph.transformation_version,
                    sha256_json(
                        {
                            "projection": graph.projection,
                            "content_hash": graph.content_hash,
                        }
                    ),
                )
            ],
            "artifact_hashes": [
                _named_hash("graph_snapshot.json", graph.graph_snapshot_id, sha256_json(graph)),
                _named_hash("metrics.jsonl", metric_set_id, metrics_hash),
            ],
            "record_ids": observation_ids,
            "complete_target_binding_ids": target_bindings,
            "identity_dag_manifest_hash": dag.manifest_hash,
            "created_at": created_at,
            "manifest_hash": "0" * 64,
            "metadata": {
                "metric_observation_ids": observation_ids,
            },
        }
    )
    _write_stage(destination, METRIC_SET_FILE, manifest, dag)
    return manifest


def validate_metric_observation_set(root: str | Path) -> DerivationSetManifest:
    directory = Path(root)
    manifest = _load_stage(directory, METRIC_SET_FILE, DerivationStage.METRICS)
    graph = read_json(directory / "graph_snapshot.json", GraphSnapshot)
    configuration = read_json(directory / "metric_config.json", MetricConfiguration)
    records = read_jsonl(directory / "metrics.jsonl", MetricRecord)
    try:
        validate_manifest_hash(graph)
    except ValueError as error:
        raise DerivationValidationError(
            DerivationFailureCode.SELF_HASH,
            f"graph snapshot is invalid: {error}",
        ) from error
    if (
        manifest.corpus_id != graph.corpus_id
        or manifest.corpus_snapshot_id != graph.corpus_snapshot_id
        or manifest.graph_snapshot_id != graph.graph_snapshot_id
    ):
        raise DerivationValidationError(
            DerivationFailureCode.GRAPH,
            "metric set has mixed corpus or graph snapshot lineage",
        )
    config_entry = next(
        (item for item in manifest.configuration_hashes if item.name == "metric_configuration"),
        None,
    )
    if (
        config_entry is None
        or config_entry.identity != configuration.configuration_id
        or config_entry.sha256 != sha256_json(configuration)
    ):
        raise DerivationValidationError(
            DerivationFailureCode.CONFIGURATION,
            "metric set configuration is stale or mismatched",
        )
    actual_ids = sorted(record.metric_id for record in records)
    if actual_ids != manifest.record_ids:
        raise DerivationValidationError(
            DerivationFailureCode.RECORD_SET,
            "metric set has mixed corpus or graph snapshot lineage",
        )
    if len(actual_ids) != len(set(actual_ids)):
        raise DerivationValidationError(
            DerivationFailureCode.RECORD_SET,
            "metric set contains duplicate observations",
        )
    seen_keys: dict[tuple[str, str, str, str], str] = {}
    for record in records:
        provenance = record.target_provenance
        if (
            provenance is None
            or provenance.corpus_snapshot_id != manifest.corpus_snapshot_id
            or provenance.graph_snapshot_id != manifest.graph_snapshot_id
            or provenance.target_binding_id is None
            or provenance.target_id != record.target_id
            or record.metric_definition_id != metric_definition_id(record)
            or record.metric_observation_id != record.metric_id
        ):
            raise DerivationValidationError(
                DerivationFailureCode.TARGET,
                "metric set has mixed corpus or graph snapshot lineage",
            )
        configuration_id = record.metadata.get("metric_configuration_id")
        expected = metric_observation_id(
            metric_family=record.metric_family.value,
            metric_name=record.metric_name,
            target_type=record.target_type.value,
            target_id=record.target_id,
            value=record.value,
            value_type=record.value_type.value,
            evaluator_version=record.evaluator_version,
            metric_configuration_id=str(configuration_id),
            corpus_snapshot_id=provenance.corpus_snapshot_id,
            graph_snapshot_id=provenance.graph_snapshot_id,
            target_binding_id=provenance.target_binding_id,
        )
        if expected != record.metric_id or configuration_id != configuration.configuration_id:
            raise DerivationValidationError(
                DerivationFailureCode.RECORD_SET,
                "metric observation identity is stale or tampered",
            )
        key = (
            record.metric_family.value,
            record.target_type.value,
            record.target_id,
            record.metric_name,
        )
        prior = seen_keys.get(key)
        if prior is not None and prior != record.metric_id:
            raise DerivationValidationError(
                DerivationFailureCode.RECORD_SET,
                "metric set contains conflicting duplicate observations",
            )
        seen_keys[key] = record.metric_id
    metrics_entry = next(
        (item for item in manifest.artifact_hashes if item.name == "metrics.jsonl"),
        None,
    )
    if metrics_entry is None or metrics_entry.sha256 != sha256_jsonl(
        directory / "metrics.jsonl"
    ):
        raise DerivationValidationError(
            DerivationFailureCode.ARTIFACT, "metrics artifact hash is stale"
        )
    graph_entry = next(
        (item for item in manifest.artifact_hashes if item.name == "graph_snapshot.json"),
        None,
    )
    if graph_entry is None or graph_entry.sha256 != sha256_json(graph):
        raise DerivationValidationError(
            DerivationFailureCode.ARTIFACT, "graph artifact hash is stale"
        )
    return manifest


def compile_finding_derivation(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    catalog: RuleCatalogIdentity,
    findings: list[SignalFinding],
    created_at: datetime,
    rule_engine_version: str,
) -> DerivationSetManifest:
    source = Path(input_dir)
    destination = Path(output_dir)
    metric_manifest = validate_metric_observation_set(source)
    prior = _load_dag(source)
    metric_records = read_jsonl(source / "metrics.jsonl", MetricRecord)
    findings_hash = sha256_jsonl(destination / "signal_findings.jsonl")
    finding_ids = sorted(item.finding_id for item in findings)
    finding_set_id = stable_id(
        "finding_set",
        {
            "metric_observation_set_id": metric_manifest.set_id,
            "rule_catalog_id": catalog.catalog_id,
            "rule_catalog_content_hash": catalog.content_hash,
            "rule_engine_version": rule_engine_version,
            "finding_ids": finding_ids,
        },
    )
    metric_ref = make_identity_reference(
        IdentityRole.METRIC_OBSERVATION_SET, metric_manifest.set_id
    )
    policy_ref = make_identity_reference(IdentityRole.RULE_POLICY, catalog.catalog_id)
    set_ref = make_identity_reference(IdentityRole.FINDING_SET, finding_set_id)
    edge = make_transformation_edge(
        policy_id="apply-rules-v1",
        policy_version=rule_engine_version,
        inputs=[metric_ref, policy_ref],
        outputs=[set_ref],
        parameters={
            "rule_catalog_content_hash": catalog.content_hash,
            "finding_ids": finding_ids,
            "findings_artifact_hash": findings_hash,
        },
    )
    dag = _extend_dag(
        prior,
        nodes=[metric_ref, policy_ref, set_ref],
        edges=[edge],
    )
    target_bindings = sorted(
        {
            item.target_provenance.target_binding_id
            for item in findings
            if item.target_provenance is not None
            and item.target_provenance.target_binding_id is not None
        }
    )
    manifest = _manifest(
        {
            "stage": DerivationStage.FINDINGS,
            "set_id": finding_set_id,
            "corpus_id": metric_manifest.corpus_id,
            "corpus_snapshot_id": metric_manifest.corpus_snapshot_id,
            "graph_snapshot_id": metric_manifest.graph_snapshot_id,
            "metric_observation_set_id": metric_manifest.set_id,
            "finding_set_id": finding_set_id,
            "transformation_policy_id": "apply-rules-v1",
            "transformation_version": rule_engine_version,
            "ordered_input_ids": sorted([metric_ref.identity_id, policy_ref.identity_id]),
            "ordered_output_ids": [set_ref.identity_id],
            "configuration_hashes": metric_manifest.configuration_hashes,
            "policy_hashes": [
                _named_hash("rule_catalog", catalog.catalog_id, catalog.content_hash)
            ],
            "artifact_hashes": [
                _named_hash("signal_findings.jsonl", finding_set_id, findings_hash)
            ],
            "record_ids": finding_ids,
            "complete_finding_ids": finding_ids,
            "complete_target_binding_ids": target_bindings,
            "identity_dag_manifest_hash": dag.manifest_hash,
            "created_at": created_at,
            "manifest_hash": "0" * 64,
            "metadata": {
                "metric_observation_ids": metric_manifest.record_ids,
                "metric_targets": {
                    record.metric_id: {
                        "target_id": record.target_id,
                        "target_binding_id": (
                            record.target_provenance.target_binding_id
                            if record.target_provenance is not None
                            else None
                        ),
                        "path": (
                            record.target_provenance.path
                            if record.target_provenance is not None
                            else None
                        ),
                    }
                    for record in sorted(
                        metric_records, key=lambda item: item.metric_id
                    )
                },
            },
        }
    )
    _write_stage(destination, FINDING_SET_FILE, manifest, dag)
    return manifest


def validate_finding_set(root: str | Path) -> DerivationSetManifest:
    directory = Path(root)
    manifest = _load_stage(directory, FINDING_SET_FILE, DerivationStage.FINDINGS)
    findings = read_jsonl(directory / "signal_findings.jsonl", SignalFinding)
    actual_ids = sorted(item.finding_id for item in findings)
    if actual_ids != manifest.record_ids or actual_ids != manifest.complete_finding_ids:
        raise DerivationValidationError(
            DerivationFailureCode.RECORD_SET,
            "finding set is omitted, reordered, duplicated, or spliced",
        )
    metric_ids: set[str] = set()
    metric_targets = manifest.metadata.get("metric_targets", {})
    if not isinstance(metric_targets, dict):
        raise DerivationValidationError(
            DerivationFailureCode.LEGACY_INSUFFICIENT,
            "finding set lacks metric target bindings",
        )
    for finding in findings:
        provenance = finding.target_provenance
        if (
            finding.metric_observation_set_id != manifest.metric_observation_set_id
            or finding.finding_set_input_id != manifest.metric_observation_set_id
            or provenance is None
            or provenance.corpus_snapshot_id != manifest.corpus_snapshot_id
            or provenance.graph_snapshot_id != manifest.graph_snapshot_id
            or provenance.target_binding_id is None
            or provenance.path != finding.path
            or provenance.target_id != finding.target_id
        ):
            raise DerivationValidationError(
                DerivationFailureCode.TARGET,
                "finding set has mixed metric, corpus, graph, or target lineage",
            )
        metric_ids.update(finding.source_metric_ids)
        for metric_id in finding.source_metric_ids:
            target = metric_targets.get(metric_id)
            if (
                not isinstance(target, dict)
                or target.get("target_id") != finding.target_id
                or target.get("target_binding_id") != provenance.target_binding_id
                or target.get("path") != finding.path
            ):
                raise DerivationValidationError(
                    DerivationFailureCode.TARGET,
                    "finding target/path does not match its metric observation",
                )
        if (
            finding.metadata.get("rule_catalog_id")
            != next(
                (
                    item.identity
                    for item in manifest.policy_hashes
                    if item.name == "rule_catalog"
                ),
                None,
            )
            or finding.metadata.get("rule_catalog_content_hash")
            != next(
                (
                    item.sha256
                    for item in manifest.policy_hashes
                    if item.name == "rule_catalog"
                ),
                None,
            )
        ):
            raise DerivationValidationError(
                DerivationFailureCode.POLICY,
                "finding set rule policy is stale or mismatched",
            )
    if not metric_ids.issubset(set(manifest.metadata.get("metric_observation_ids", []))):
        raise DerivationValidationError(
            DerivationFailureCode.RECORD_SET,
            "finding set references observations outside its metric set",
        )
    artifact = next(
        (item for item in manifest.artifact_hashes if item.name == "signal_findings.jsonl"),
        None,
    )
    if artifact is None or artifact.sha256 != sha256_jsonl(
        directory / "signal_findings.jsonl"
    ):
        raise DerivationValidationError(
            DerivationFailureCode.ARTIFACT, "finding artifact hash is stale"
        )
    return manifest


def compile_selection_derivation(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    policy: SelectionPolicyIdentity,
    findings: list[SignalFinding],
    candidates: list[ImprovementCandidate],
    report: CandidateSelectionReport,
    created_at: datetime,
    selection_engine_version: str,
) -> DerivationSetManifest:
    source = Path(input_dir)
    destination = Path(output_dir)
    finding_manifest = validate_finding_set(source)
    prior = _load_dag(source)
    candidate_hash = sha256_jsonl(destination / "improvement_candidates.jsonl")
    report_hash = sha256_json(report)
    candidate_ids = sorted(item.candidate_id for item in candidates)
    finding_ids = sorted(item.finding_id for item in findings)
    nonauthorable = sorted(
        item.finding_id
        for item in findings
        if item.target_provenance is not None
        and item.target_provenance.scope == TargetScope.REPOSITORY
    )
    candidate_targets: list[CandidateTargetSelection] = []
    for candidate in sorted(candidates, key=lambda item: item.candidate_id):
        bindings = [
            item.target_provenance
            for item in candidate.finding_provenance
            if item.target_provenance is not None
        ]
        candidate_targets.append(
            CandidateTargetSelection(
                candidate_id=candidate.candidate_id,
                authoring_path=candidate.path,
                primary_target_id=candidate.target_id,
                primary_target_binding_id=(
                    candidate.target_provenance.target_binding_id
                    if candidate.target_provenance is not None
                    and candidate.target_provenance.target_binding_id is not None
                    else ""
                ),
                target_ids=sorted({item.target_id for item in bindings}),
                target_binding_ids=sorted(
                    {
                        item.target_binding_id
                        for item in bindings
                        if item.target_binding_id is not None
                    }
                ),
                finding_ids=candidate.finding_ids,
            )
        )
    selection_set_id = stable_id(
        "selection_set",
        {
            "finding_set_id": finding_manifest.set_id,
            "selection_policy_id": policy.policy_id,
            "selection_policy_content_hash": policy.content_hash,
            "selection_engine_version": selection_engine_version,
            "complete_finding_ids": finding_ids,
            "candidate_ids": candidate_ids,
        },
    )
    finding_ref = make_identity_reference(IdentityRole.FINDING_SET, finding_manifest.set_id)
    policy_ref = make_identity_reference(
        IdentityRole.SELECTION_POLICY, policy.policy_id
    )
    set_ref = make_identity_reference(IdentityRole.SELECTION_SET, selection_set_id)
    edge = make_transformation_edge(
        policy_id="select-findings-v1",
        policy_version=selection_engine_version,
        inputs=[finding_ref, policy_ref],
        outputs=[set_ref],
        parameters={
            "selection_policy_content_hash": policy.content_hash,
            "complete_finding_ids": finding_ids,
            "candidate_ids": candidate_ids,
            "candidate_artifact_hash": candidate_hash,
            "report_hash": report_hash,
        },
    )
    dag = _extend_dag(
        prior,
        nodes=[finding_ref, policy_ref, set_ref],
        edges=[edge],
    )
    manifest = _manifest(
        {
            "stage": DerivationStage.SELECTION,
            "set_id": selection_set_id,
            "corpus_id": finding_manifest.corpus_id,
            "corpus_snapshot_id": finding_manifest.corpus_snapshot_id,
            "graph_snapshot_id": finding_manifest.graph_snapshot_id,
            "metric_observation_set_id": finding_manifest.metric_observation_set_id,
            "finding_set_id": finding_manifest.set_id,
            "selection_set_id": selection_set_id,
            "transformation_policy_id": "select-findings-v1",
            "transformation_version": selection_engine_version,
            "ordered_input_ids": sorted([finding_ref.identity_id, policy_ref.identity_id]),
            "ordered_output_ids": [set_ref.identity_id],
            "configuration_hashes": finding_manifest.configuration_hashes,
            "policy_hashes": [
                *finding_manifest.policy_hashes,
                _named_hash("selection_policy", policy.policy_id, policy.content_hash),
            ],
            "artifact_hashes": [
                _named_hash(
                    "candidate_selection_report.json",
                    report.selection_report_id,
                    report_hash,
                ),
                _named_hash(
                    "improvement_candidates.jsonl", selection_set_id, candidate_hash
                ),
            ],
            "record_ids": candidate_ids,
            "complete_finding_ids": finding_ids,
            "complete_target_binding_ids": finding_manifest.complete_target_binding_ids,
            "nonauthorable_finding_ids": nonauthorable,
            "candidate_targets": candidate_targets,
            "identity_dag_manifest_hash": dag.manifest_hash,
            "created_at": created_at,
            "manifest_hash": "0" * 64,
        }
    )
    _write_stage(destination, SELECTION_SET_FILE, manifest, dag)
    return manifest


def validate_selection_set(root: str | Path) -> DerivationSetManifest:
    directory = Path(root)
    manifest = _load_stage(directory, SELECTION_SET_FILE, DerivationStage.SELECTION)
    candidates = read_jsonl(
        directory / "improvement_candidates.jsonl", ImprovementCandidate
    )
    report = read_json(
        directory / "candidate_selection_report.json", CandidateSelectionReport
    )
    policy_entry = next(
        (item for item in manifest.policy_hashes if item.name == "selection_policy"),
        None,
    )
    if (
        policy_entry is None
        or policy_entry.identity != report.selection_policy_id
        or policy_entry.sha256 != report.selection_policy_content_hash
    ):
        raise DerivationValidationError(
            DerivationFailureCode.POLICY,
            "selection policy is stale or mismatched",
        )
    candidate_ids = sorted(item.candidate_id for item in candidates)
    if candidate_ids != manifest.record_ids or candidate_ids != sorted(
        report.selected_candidate_ids
    ):
        raise DerivationValidationError(
            DerivationFailureCode.RECORD_SET,
            "selection set candidates are omitted, reordered, duplicated, or stale",
        )
    by_candidate = {item.candidate_id: item for item in manifest.candidate_targets}
    for candidate in candidates:
        target_set = by_candidate.get(candidate.candidate_id)
        if (
            target_set is None
            or candidate.selection_set_input_id != manifest.finding_set_id
            or candidate.finding_set_id != manifest.finding_set_id
            or candidate.finding_ids != target_set.finding_ids
            or candidate.path != target_set.authoring_path
            or candidate.target_id != target_set.primary_target_id
            or candidate.target_provenance is None
            or candidate.target_provenance.target_binding_id
            != target_set.primary_target_binding_id
            or sorted(
                {
                    item.target_id
                    for item in candidate.finding_provenance
                    if item.target_provenance is not None
                }
            )
            != target_set.target_ids
            or sorted(
                {
                    item.target_provenance.target_binding_id
                    for item in candidate.finding_provenance
                    if item.target_provenance is not None
                    and item.target_provenance.target_binding_id is not None
                }
            )
            != target_set.target_binding_ids
            or candidate.all_target_ids != target_set.target_ids
            or candidate.all_target_binding_ids != target_set.target_binding_ids
        ):
            raise DerivationValidationError(
                DerivationFailureCode.TARGET,
                "selection target/path/primary preservation is invalid",
            )
    for item in manifest.nonauthorable_finding_ids:
        if any(item in candidate.finding_ids for candidate in candidates):
            raise DerivationValidationError(
                DerivationFailureCode.TARGET,
                "repository-scoped nonauthorable finding reached authoring",
            )
    artifact = next(
        (
            item
            for item in manifest.artifact_hashes
            if item.name == "improvement_candidates.jsonl"
        ),
        None,
    )
    if artifact is None or artifact.sha256 != sha256_jsonl(
        directory / "improvement_candidates.jsonl"
    ):
        raise DerivationValidationError(
            DerivationFailureCode.ARTIFACT, "selection artifact hash is stale"
        )
    report_artifact = next(
        (
            item
            for item in manifest.artifact_hashes
            if item.name == "candidate_selection_report.json"
        ),
        None,
    )
    if report_artifact is None or report_artifact.sha256 != sha256_json(report):
        raise DerivationValidationError(
            DerivationFailureCode.ARTIFACT, "selection report hash is stale"
        )
    return manifest
