"""Typed identity ontology, canonical transformation DAG, and compatibility reads.

PRE-S019e-1 deliberately defines the shared contract without propagating it
into the existing source/Git consumers.  Later gates must use this module
instead of adding call-site string comparisons or parallel validators.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from pydantic import Field, JsonValue, ValidationError, model_validator

from .artifacts import canonical_json_bytes, sha256_file, sha256_json
from .contracts.base import ContractModel

ONTOLOGY_SCHEMA_VERSION = "docspectra.identity_dag.v1"
ONTOLOGY_VERSION = "identity-ontology-v1"


class IdentityClass(str, Enum):
    ENTITY = "entity"
    REPRESENTATION = "representation"
    OBSERVATION = "observation"
    EXECUTION_PROVENANCE = "execution_provenance"


class IdentityKind(str, Enum):
    EXPERIMENT = "experiment"
    BLOCK = "block"
    SEED = "seed"
    CONDITION = "condition"
    CONDITION_EXECUTION = "condition_execution"
    REPOSITORY = "repository"
    GIT_COMMIT = "git_commit"
    GIT_TREE = "git_tree"
    GIT_INDEX = "git_index"
    WORKTREE = "worktree"
    CORPUS = "corpus"
    CORPUS_SNAPSHOT = "corpus_snapshot"
    GRAPH_SNAPSHOT = "graph_snapshot"
    CONFIGURATION = "configuration"
    METRIC_OBSERVATION_SET = "metric_observation_set"
    FINDING_SET = "finding_set"
    SELECTION_SET = "selection_set"
    DOCUMENT = "document"
    CANDIDATE = "candidate"
    BRANCH_FREEZE = "branch_freeze"
    DATASET_EXPORT = "dataset_export"
    MODEL = "model"
    EVALUATOR_POLICY = "evaluator_policy"
    EVALUATOR_LOCK = "evaluator_lock"
    CONTAINER = "container"
    EVALUATOR_EXECUTION = "evaluator_execution"
    REPLAY = "replay"
    PUBLICATION = "publication"
    INFERENCE_REQUEST = "inference_request"
    REQUEST_IDENTITY = "request_identity"
    EXECUTION_JOURNAL = "execution_journal"
    RAW_RESPONSE = "raw_response"
    OUTPUT_TEXT = "output_text"
    PARSER_POLICY = "parser_policy"
    PARSED_AUTHOR_RESPONSE = "parsed_author_response"
    AUTHOR_PROPOSAL = "author_proposal"
    NORMALIZATION_AUDIT = "normalization_audit"
    UNIFIED_DIFF = "unified_diff"
    FINAL_PATCH = "final_patch"


class IdentityRole(str, Enum):
    EXPERIMENT = "experiment"
    BLOCK = "block"
    SEED = "seed"
    CONDITION = "condition"
    CONDITION_EXECUTION = "condition_execution"
    UPSTREAM_REPOSITORY = "upstream_repository"
    UPSTREAM_SOURCE_COMMIT = "upstream_source_commit"
    UPSTREAM_SOURCE_TREE = "upstream_source_tree"
    TRANSLATED_SNAPSHOT_COMMIT = "translated_snapshot_commit"
    TRANSLATED_SNAPSHOT_TREE = "translated_snapshot_tree"
    PREPARED_GIT_INDEX = "prepared_git_index"
    PREPARED_WORKTREE = "prepared_worktree"
    CORPUS = "corpus"
    CORPUS_SNAPSHOT = "corpus_snapshot"
    GRAPH_SNAPSHOT = "graph_snapshot"
    METRIC_CONFIGURATION = "metric_configuration"
    METRIC_OBSERVATION_SET = "metric_observation_set"
    RULE_POLICY = "rule_policy"
    FINDING_SET = "finding_set"
    SELECTION_POLICY = "selection_policy"
    SELECTION_SET = "selection_set"
    DOCUMENT = "document"
    CANDIDATE = "candidate"
    CANDIDATE_COMMIT = "candidate_commit"
    CANDIDATE_TREE = "candidate_tree"
    BRANCH_FREEZE = "branch_freeze"
    CANDIDATE_EXPORT = "candidate_export"
    CONFIGURED_MODEL = "configured_model"
    OBSERVED_MODEL = "observed_model"
    EVALUATOR_POLICY = "evaluator_policy"
    EVALUATOR_LOCK = "evaluator_lock"
    EVALUATOR_CONTAINER = "evaluator_container"
    EVALUATOR_EXECUTION = "evaluator_execution"
    REPLAY = "replay"
    PUBLICATION = "publication"
    INFERENCE_REQUEST_ARTIFACT = "inference_request_artifact"
    SCIENTIFIC_REQUEST_IDENTITY = "scientific_request_identity"
    COMPLETED_EXECUTION_JOURNAL = "completed_execution_journal"
    RAW_RESPONSE_ARTIFACT = "raw_response_artifact"
    VERIFIED_OUTPUT_TEXT = "verified_output_text"
    AUTHOR_RESPONSE_PARSER_POLICY = "author_response_parser_policy"
    PARSED_AUTHOR_RESPONSE = "parsed_author_response"
    RAW_AUTHOR_PROPOSAL = "raw_author_proposal"
    NORMALIZATION_POLICY = "normalization_policy"
    NORMALIZATION_AUDIT = "normalization_audit"
    NORMALIZED_AUTHOR_PROPOSAL = "normalized_author_proposal"
    FINAL_UNIFIED_DIFF = "final_unified_diff"
    FINAL_PATCH = "final_patch"


class IdentifierAlgorithm(str, Enum):
    OPAQUE = "opaque"
    GIT_SHA1 = "git_sha1"
    SHA256 = "sha256"


class IdentityRelation(str, Enum):
    DERIVATION = "derivation"
    ANCESTRY = "ancestry"
    CONTAINMENT = "containment"
    OBSERVATION = "observation"


class CompatibilityStatus(str, Enum):
    TYPED_VALID = "typed_valid"
    LEGACY_INSUFFICIENT = "legacy_insufficient"


class IdentityFailureCode(str, Enum):
    TYPE_MISMATCH = "identity_type_mismatch"
    VALUE_MISMATCH = "identity_value_mismatch"
    MISSING_NODE = "identity_missing_node"
    DUPLICATE_NODE = "identity_duplicate_node"
    DUPLICATE_EDGE = "identity_duplicate_edge"
    NONCANONICAL_ORDER = "identity_noncanonical_order"
    ROLE_SWAP = "identity_role_swap"
    POLICY_SIGNATURE = "identity_policy_signature_mismatch"
    CYCLE = "identity_cycle"
    UNATTACHED = "identity_unattached_node"
    SELF_HASH = "identity_self_hash_mismatch"
    SCHEMA_VERSION = "identity_schema_version_unsupported"
    PROOF_MISSING = "identity_proof_missing"


class IdentityValidationError(ValueError):
    def __init__(self, code: IdentityFailureCode, message: str):
        super().__init__(f"{code.value}: {message}")
        self.code = code


ROLE_TYPES: dict[IdentityRole, tuple[IdentityClass, IdentityKind]] = {
    IdentityRole.EXPERIMENT: (IdentityClass.ENTITY, IdentityKind.EXPERIMENT),
    IdentityRole.BLOCK: (IdentityClass.ENTITY, IdentityKind.BLOCK),
    IdentityRole.SEED: (IdentityClass.ENTITY, IdentityKind.SEED),
    IdentityRole.CONDITION: (IdentityClass.ENTITY, IdentityKind.CONDITION),
    IdentityRole.CONDITION_EXECUTION: (
        IdentityClass.EXECUTION_PROVENANCE,
        IdentityKind.CONDITION_EXECUTION,
    ),
    IdentityRole.UPSTREAM_REPOSITORY: (
        IdentityClass.ENTITY,
        IdentityKind.REPOSITORY,
    ),
    IdentityRole.UPSTREAM_SOURCE_COMMIT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.GIT_COMMIT,
    ),
    IdentityRole.UPSTREAM_SOURCE_TREE: (
        IdentityClass.REPRESENTATION,
        IdentityKind.GIT_TREE,
    ),
    IdentityRole.TRANSLATED_SNAPSHOT_COMMIT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.GIT_COMMIT,
    ),
    IdentityRole.TRANSLATED_SNAPSHOT_TREE: (
        IdentityClass.REPRESENTATION,
        IdentityKind.GIT_TREE,
    ),
    IdentityRole.PREPARED_GIT_INDEX: (
        IdentityClass.REPRESENTATION,
        IdentityKind.GIT_INDEX,
    ),
    IdentityRole.PREPARED_WORKTREE: (
        IdentityClass.REPRESENTATION,
        IdentityKind.WORKTREE,
    ),
    IdentityRole.CORPUS: (IdentityClass.ENTITY, IdentityKind.CORPUS),
    IdentityRole.CORPUS_SNAPSHOT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.CORPUS_SNAPSHOT,
    ),
    IdentityRole.GRAPH_SNAPSHOT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.GRAPH_SNAPSHOT,
    ),
    IdentityRole.METRIC_CONFIGURATION: (
        IdentityClass.REPRESENTATION,
        IdentityKind.CONFIGURATION,
    ),
    IdentityRole.METRIC_OBSERVATION_SET: (
        IdentityClass.REPRESENTATION,
        IdentityKind.METRIC_OBSERVATION_SET,
    ),
    IdentityRole.RULE_POLICY: (
        IdentityClass.REPRESENTATION,
        IdentityKind.CONFIGURATION,
    ),
    IdentityRole.FINDING_SET: (
        IdentityClass.REPRESENTATION,
        IdentityKind.FINDING_SET,
    ),
    IdentityRole.SELECTION_POLICY: (
        IdentityClass.REPRESENTATION,
        IdentityKind.CONFIGURATION,
    ),
    IdentityRole.SELECTION_SET: (
        IdentityClass.REPRESENTATION,
        IdentityKind.SELECTION_SET,
    ),
    IdentityRole.DOCUMENT: (IdentityClass.ENTITY, IdentityKind.DOCUMENT),
    IdentityRole.CANDIDATE: (IdentityClass.ENTITY, IdentityKind.CANDIDATE),
    IdentityRole.CANDIDATE_COMMIT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.GIT_COMMIT,
    ),
    IdentityRole.CANDIDATE_TREE: (
        IdentityClass.REPRESENTATION,
        IdentityKind.GIT_TREE,
    ),
    IdentityRole.BRANCH_FREEZE: (
        IdentityClass.REPRESENTATION,
        IdentityKind.BRANCH_FREEZE,
    ),
    IdentityRole.CANDIDATE_EXPORT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.DATASET_EXPORT,
    ),
    IdentityRole.CONFIGURED_MODEL: (IdentityClass.ENTITY, IdentityKind.MODEL),
    IdentityRole.OBSERVED_MODEL: (
        IdentityClass.OBSERVATION,
        IdentityKind.MODEL,
    ),
    IdentityRole.EVALUATOR_POLICY: (
        IdentityClass.ENTITY,
        IdentityKind.EVALUATOR_POLICY,
    ),
    IdentityRole.EVALUATOR_LOCK: (
        IdentityClass.REPRESENTATION,
        IdentityKind.EVALUATOR_LOCK,
    ),
    IdentityRole.EVALUATOR_CONTAINER: (
        IdentityClass.OBSERVATION,
        IdentityKind.CONTAINER,
    ),
    IdentityRole.EVALUATOR_EXECUTION: (
        IdentityClass.EXECUTION_PROVENANCE,
        IdentityKind.EVALUATOR_EXECUTION,
    ),
    IdentityRole.REPLAY: (
        IdentityClass.REPRESENTATION,
        IdentityKind.REPLAY,
    ),
    IdentityRole.PUBLICATION: (
        IdentityClass.REPRESENTATION,
        IdentityKind.PUBLICATION,
    ),
    IdentityRole.INFERENCE_REQUEST_ARTIFACT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.INFERENCE_REQUEST,
    ),
    IdentityRole.SCIENTIFIC_REQUEST_IDENTITY: (
        IdentityClass.EXECUTION_PROVENANCE,
        IdentityKind.REQUEST_IDENTITY,
    ),
    IdentityRole.COMPLETED_EXECUTION_JOURNAL: (
        IdentityClass.EXECUTION_PROVENANCE,
        IdentityKind.EXECUTION_JOURNAL,
    ),
    IdentityRole.RAW_RESPONSE_ARTIFACT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.RAW_RESPONSE,
    ),
    IdentityRole.VERIFIED_OUTPUT_TEXT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.OUTPUT_TEXT,
    ),
    IdentityRole.AUTHOR_RESPONSE_PARSER_POLICY: (
        IdentityClass.REPRESENTATION,
        IdentityKind.PARSER_POLICY,
    ),
    IdentityRole.PARSED_AUTHOR_RESPONSE: (
        IdentityClass.REPRESENTATION,
        IdentityKind.PARSED_AUTHOR_RESPONSE,
    ),
    IdentityRole.RAW_AUTHOR_PROPOSAL: (
        IdentityClass.REPRESENTATION,
        IdentityKind.AUTHOR_PROPOSAL,
    ),
    IdentityRole.NORMALIZATION_POLICY: (
        IdentityClass.REPRESENTATION,
        IdentityKind.CONFIGURATION,
    ),
    IdentityRole.NORMALIZATION_AUDIT: (
        IdentityClass.REPRESENTATION,
        IdentityKind.NORMALIZATION_AUDIT,
    ),
    IdentityRole.NORMALIZED_AUTHOR_PROPOSAL: (
        IdentityClass.REPRESENTATION,
        IdentityKind.AUTHOR_PROPOSAL,
    ),
    IdentityRole.FINAL_UNIFIED_DIFF: (
        IdentityClass.REPRESENTATION,
        IdentityKind.UNIFIED_DIFF,
    ),
    IdentityRole.FINAL_PATCH: (
        IdentityClass.REPRESENTATION,
        IdentityKind.FINAL_PATCH,
    ),
}


class IdentityReference(ContractModel):
    schema_version: str = "docspectra.identity_reference.v1"
    identity_id: str = Field(pattern=r"^identity_[0-9a-f]{64}$")
    identity_class: IdentityClass
    kind: IdentityKind
    role: IdentityRole
    algorithm: IdentifierAlgorithm
    value: str

    @model_validator(mode="after")
    def validate_reference(self) -> "IdentityReference":
        expected = ROLE_TYPES[self.role]
        if (self.identity_class, self.kind) != expected:
            raise IdentityValidationError(
                IdentityFailureCode.ROLE_SWAP,
                f"{self.role.value} requires {expected[0].value}/{expected[1].value}",
            )
        if not self.value:
            raise ValueError("identity value must not be empty")
        if self.algorithm is IdentifierAlgorithm.GIT_SHA1:
            if len(self.value) != 40 or any(c not in "0123456789abcdef" for c in self.value):
                raise ValueError("git_sha1 identity must be 40 lowercase hex characters")
        if self.algorithm is IdentifierAlgorithm.SHA256:
            if len(self.value) != 64 or any(c not in "0123456789abcdef" for c in self.value):
                raise ValueError("sha256 identity must be 64 lowercase hex characters")
        expected_id = _reference_id(
            self.identity_class, self.kind, self.role, self.algorithm, self.value
        )
        if self.identity_id != expected_id:
            raise IdentityValidationError(
                IdentityFailureCode.SELF_HASH,
                f"reference {self.role.value} identity_id does not match",
            )
        return self


@dataclass(frozen=True)
class PolicySignature:
    relation: IdentityRelation
    inputs: tuple[IdentityRole, ...]
    outputs: tuple[IdentityRole, ...]


POLICY_SIGNATURES: dict[str, PolicySignature] = {
    "git-commit-ancestry-v1": PolicySignature(
        IdentityRelation.ANCESTRY,
        (IdentityRole.UPSTREAM_SOURCE_COMMIT,),
        (IdentityRole.UPSTREAM_SOURCE_COMMIT,),
    ),
    "experiment-block-v1": PolicySignature(
        IdentityRelation.CONTAINMENT,
        (IdentityRole.EXPERIMENT,),
        (IdentityRole.BLOCK,),
    ),
    "experiment-condition-v1": PolicySignature(
        IdentityRelation.CONTAINMENT,
        (IdentityRole.EXPERIMENT,),
        (IdentityRole.CONDITION,),
    ),
    "block-seed-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.BLOCK,),
        (IdentityRole.SEED,),
    ),
    "condition-execution-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.BLOCK, IdentityRole.SEED, IdentityRole.CONDITION),
        (IdentityRole.CONDITION_EXECUTION,),
    ),
    "capture-upstream-git-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.UPSTREAM_REPOSITORY,),
        (IdentityRole.UPSTREAM_SOURCE_COMMIT, IdentityRole.UPSTREAM_SOURCE_TREE),
    ),
    "git-worktree-crlf-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.UPSTREAM_SOURCE_COMMIT, IdentityRole.UPSTREAM_SOURCE_TREE),
        (
            IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
            IdentityRole.TRANSLATED_SNAPSHOT_TREE,
        ),
    ),
    "prepare-git-index-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
            IdentityRole.TRANSLATED_SNAPSHOT_TREE,
        ),
        (IdentityRole.PREPARED_GIT_INDEX,),
    ),
    "materialize-worktree-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.PREPARED_GIT_INDEX,),
        (IdentityRole.PREPARED_WORKTREE,),
    ),
    "ingest-corpus-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
            IdentityRole.TRANSLATED_SNAPSHOT_TREE,
            IdentityRole.PREPARED_WORKTREE,
        ),
        (IdentityRole.CORPUS, IdentityRole.CORPUS_SNAPSHOT, IdentityRole.DOCUMENT),
    ),
    "ingest-corpus-v2": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
            IdentityRole.TRANSLATED_SNAPSHOT_TREE,
        ),
        (IdentityRole.CORPUS, IdentityRole.CORPUS_SNAPSHOT),
    ),
    "project-graph-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.CORPUS_SNAPSHOT,),
        (IdentityRole.GRAPH_SNAPSHOT,),
    ),
    "observe-metrics-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.CORPUS_SNAPSHOT,
            IdentityRole.GRAPH_SNAPSHOT,
            IdentityRole.METRIC_CONFIGURATION,
        ),
        (IdentityRole.METRIC_OBSERVATION_SET,),
    ),
    "apply-rules-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.METRIC_OBSERVATION_SET,
            IdentityRole.RULE_POLICY,
        ),
        (IdentityRole.FINDING_SET,),
    ),
    "select-findings-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.FINDING_SET,
            IdentityRole.SELECTION_POLICY,
        ),
        (IdentityRole.SELECTION_SET,),
    ),
    "build-candidate-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.CONDITION_EXECUTION,
            IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
            IdentityRole.TRANSLATED_SNAPSHOT_TREE,
        ),
        (
            IdentityRole.CANDIDATE,
            IdentityRole.CANDIDATE_COMMIT,
            IdentityRole.CANDIDATE_TREE,
        ),
    ),
    "freeze-candidate-v1": PolicySignature(
        IdentityRelation.CONTAINMENT,
        (
            IdentityRole.CANDIDATE,
            IdentityRole.CANDIDATE_COMMIT,
            IdentityRole.CANDIDATE_TREE,
        ),
        (IdentityRole.BRANCH_FREEZE,),
    ),
    "export-candidate-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.BRANCH_FREEZE,
            IdentityRole.CANDIDATE_COMMIT,
            IdentityRole.CANDIDATE_TREE,
        ),
        (IdentityRole.CANDIDATE_EXPORT,),
    ),
    "observe-model-v1": PolicySignature(
        IdentityRelation.OBSERVATION,
        (IdentityRole.CONFIGURED_MODEL,),
        (IdentityRole.OBSERVED_MODEL,),
    ),
    "evaluate-candidate-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.CANDIDATE_EXPORT,
            IdentityRole.OBSERVED_MODEL,
            IdentityRole.EVALUATOR_POLICY,
            IdentityRole.EVALUATOR_LOCK,
            IdentityRole.EVALUATOR_CONTAINER,
        ),
        (IdentityRole.EVALUATOR_EXECUTION,),
    ),
    "capture-replay-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.CONDITION_EXECUTION, IdentityRole.EVALUATOR_EXECUTION),
        (IdentityRole.REPLAY,),
    ),
    "capture-failed-condition-replay-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.CONDITION_EXECUTION,),
        (IdentityRole.REPLAY,),
    ),
    "publish-replay-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.REPLAY,),
        (IdentityRole.PUBLICATION,),
    ),
    "bind-author-request-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.CONDITION_EXECUTION,
            IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
            IdentityRole.TRANSLATED_SNAPSHOT_TREE,
            IdentityRole.CORPUS,
            IdentityRole.CANDIDATE,
            IdentityRole.OBSERVED_MODEL,
            IdentityRole.INFERENCE_REQUEST_ARTIFACT,
        ),
        (IdentityRole.SCIENTIFIC_REQUEST_IDENTITY,),
    ),
    "complete-request-journal-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.SCIENTIFIC_REQUEST_IDENTITY,),
        (IdentityRole.COMPLETED_EXECUTION_JOURNAL,),
    ),
    "persist-raw-response-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.COMPLETED_EXECUTION_JOURNAL,),
        (IdentityRole.RAW_RESPONSE_ARTIFACT,),
    ),
    "verify-output-text-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.RAW_RESPONSE_ARTIFACT,),
        (IdentityRole.VERIFIED_OUTPUT_TEXT,),
    ),
    "parse-author-response-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.VERIFIED_OUTPUT_TEXT,
            IdentityRole.AUTHOR_RESPONSE_PARSER_POLICY,
        ),
        (IdentityRole.PARSED_AUTHOR_RESPONSE,),
    ),
    "build-raw-author-proposal-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.PARSED_AUTHOR_RESPONSE,),
        (IdentityRole.RAW_AUTHOR_PROPOSAL,),
    ),
    "normalize-author-proposal-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (
            IdentityRole.RAW_AUTHOR_PROPOSAL,
            IdentityRole.NORMALIZATION_POLICY,
        ),
        (
            IdentityRole.NORMALIZATION_AUDIT,
            IdentityRole.NORMALIZED_AUTHOR_PROPOSAL,
        ),
    ),
    "build-final-diff-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.NORMALIZED_AUTHOR_PROPOSAL,),
        (IdentityRole.FINAL_UNIFIED_DIFF,),
    ),
    "bind-final-patch-v1": PolicySignature(
        IdentityRelation.DERIVATION,
        (IdentityRole.FINAL_UNIFIED_DIFF,),
        (IdentityRole.FINAL_PATCH,),
    ),
}


class TransformationEdge(ContractModel):
    schema_version: str = "docspectra.transformation_edge.v1"
    edge_id: str = Field(pattern=r"^edge_[0-9a-f]{64}$")
    relation: IdentityRelation
    policy_id: str
    policy_version: str
    canonical_parameters: dict[str, JsonValue]
    ordered_input_identity_ids: list[str]
    ordered_output_identity_ids: list[str]
    source_roles: list[IdentityRole]
    target_roles: list[IdentityRole]
    source_kinds: list[IdentityKind]
    target_kinds: list[IdentityKind]
    self_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_edge_hash(self) -> "TransformationEdge":
        expected = _edge_hash(self.model_dump(mode="json"))
        if self.self_hash != expected or self.edge_id != f"edge_{expected}":
            raise IdentityValidationError(
                IdentityFailureCode.SELF_HASH,
                f"edge {self.policy_id} self hash does not match",
            )
        return self


class IdentityDag(ContractModel):
    schema_version: str = ONTOLOGY_SCHEMA_VERSION
    ontology_version: str = ONTOLOGY_VERSION
    nodes: list[IdentityReference]
    edges: list[TransformationEdge]
    root_identity_ids: list[str]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_complete_dag(self) -> "IdentityDag":
        _validate_dag(self)
        expected = _dag_hash(self.model_dump(mode="json"))
        if self.manifest_hash != expected:
            raise IdentityValidationError(
                IdentityFailureCode.SELF_HASH, "DAG manifest hash does not match"
            )
        return self


class CompatibleIdentityRead(ContractModel):
    schema_version: str = "docspectra.compatible_identity_read.v1"
    status: CompatibilityStatus
    source_schema_version: str
    identities: list[IdentityReference]
    missing_proofs: list[str]
    dag: IdentityDag | None = None


def _reference_id(
    identity_class: IdentityClass,
    kind: IdentityKind,
    role: IdentityRole,
    algorithm: IdentifierAlgorithm,
    value: str,
) -> str:
    payload = {
        "schema_version": "docspectra.identity_reference.v1",
        "identity_class": identity_class.value,
        "kind": kind.value,
        "role": role.value,
        "algorithm": algorithm.value,
        "value": value,
    }
    return f"identity_{sha256_json(payload)}"


def make_identity_reference(
    role: IdentityRole,
    value: str,
    algorithm: IdentifierAlgorithm = IdentifierAlgorithm.OPAQUE,
) -> IdentityReference:
    identity_class, kind = ROLE_TYPES[role]
    return IdentityReference(
        identity_id=_reference_id(identity_class, kind, role, algorithm, value),
        identity_class=identity_class,
        kind=kind,
        role=role,
        algorithm=algorithm,
        value=value,
    )


def _edge_hash(payload: Mapping[str, Any]) -> str:
    value = dict(payload)
    value.pop("edge_id", None)
    value.pop("self_hash", None)
    value.pop("metadata", None)
    return sha256_json(value)


def make_transformation_edge(
    *,
    policy_id: str,
    policy_version: str,
    inputs: Iterable[IdentityReference],
    outputs: Iterable[IdentityReference],
    parameters: Mapping[str, JsonValue] | None = None,
) -> TransformationEdge:
    input_nodes = list(inputs)
    output_nodes = list(outputs)
    signature = POLICY_SIGNATURES.get(policy_id)
    if signature is None:
        raise IdentityValidationError(
            IdentityFailureCode.POLICY_SIGNATURE, f"unknown policy {policy_id}"
        )
    payload: dict[str, Any] = {
        "schema_version": "docspectra.transformation_edge.v1",
        "relation": signature.relation,
        "policy_id": policy_id,
        "policy_version": policy_version,
        "canonical_parameters": dict(parameters or {}),
        "ordered_input_identity_ids": [item.identity_id for item in input_nodes],
        "ordered_output_identity_ids": [item.identity_id for item in output_nodes],
        "source_roles": [item.role for item in input_nodes],
        "target_roles": [item.role for item in output_nodes],
        "source_kinds": [item.kind for item in input_nodes],
        "target_kinds": [item.kind for item in output_nodes],
    }
    digest = _edge_hash(payload)
    return TransformationEdge(
        **payload,
        edge_id=f"edge_{digest}",
        self_hash=digest,
    )


def _dag_hash(payload: Mapping[str, Any]) -> str:
    value = dict(payload)
    value.pop("manifest_hash", None)
    value.pop("metadata", None)
    return sha256_json(value)


def compile_identity_dag(
    nodes: Iterable[IdentityReference],
    edges: Iterable[TransformationEdge],
) -> IdentityDag:
    canonical_nodes = sorted(nodes, key=lambda item: item.identity_id)
    canonical_edges = sorted(edges, key=lambda item: item.edge_id)
    produced = {
        identity_id
        for edge in canonical_edges
        for identity_id in edge.ordered_output_identity_ids
    }
    roots = sorted(
        node.identity_id for node in canonical_nodes if node.identity_id not in produced
    )
    payload: dict[str, Any] = {
        "schema_version": ONTOLOGY_SCHEMA_VERSION,
        "ontology_version": ONTOLOGY_VERSION,
        "nodes": canonical_nodes,
        "edges": canonical_edges,
        "root_identity_ids": roots,
    }
    try:
        return IdentityDag(**payload, manifest_hash=_dag_hash(payload))
    except ValidationError as error:
        _raise_identity_error(error)
        raise


def _validate_dag(dag: IdentityDag) -> None:
    if dag.schema_version != ONTOLOGY_SCHEMA_VERSION or dag.ontology_version != ONTOLOGY_VERSION:
        raise IdentityValidationError(
            IdentityFailureCode.SCHEMA_VERSION, dag.schema_version
        )
    node_ids = [node.identity_id for node in dag.nodes]
    edge_ids = [edge.edge_id for edge in dag.edges]
    if len(node_ids) != len(set(node_ids)):
        raise IdentityValidationError(
            IdentityFailureCode.DUPLICATE_NODE, "duplicate node identity"
        )
    if len(edge_ids) != len(set(edge_ids)):
        raise IdentityValidationError(
            IdentityFailureCode.DUPLICATE_EDGE, "duplicate edge identity"
        )
    if node_ids != sorted(node_ids) or edge_ids != sorted(edge_ids):
        raise IdentityValidationError(
            IdentityFailureCode.NONCANONICAL_ORDER, "nodes and edges must be sorted"
        )
    nodes = {node.identity_id: node for node in dag.nodes}
    produced: set[str] = set()
    incident: set[str] = set()
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in dag.edges:
        signature = POLICY_SIGNATURES.get(edge.policy_id)
        if signature is None or edge.relation is not signature.relation:
            raise IdentityValidationError(
                IdentityFailureCode.POLICY_SIGNATURE, edge.policy_id
            )
        all_ids = edge.ordered_input_identity_ids + edge.ordered_output_identity_ids
        if any(identity_id not in nodes for identity_id in all_ids):
            raise IdentityValidationError(
                IdentityFailureCode.MISSING_NODE, edge.policy_id
            )
        inputs = [nodes[value] for value in edge.ordered_input_identity_ids]
        outputs = [nodes[value] for value in edge.ordered_output_identity_ids]
        input_roles = tuple(item.role for item in inputs)
        output_roles = tuple(item.role for item in outputs)
        if input_roles != signature.inputs or output_roles != signature.outputs:
            raise IdentityValidationError(
                IdentityFailureCode.POLICY_SIGNATURE, edge.policy_id
            )
        if (
            edge.source_roles != [item.role for item in inputs]
            or edge.target_roles != [item.role for item in outputs]
            or edge.source_kinds != [item.kind for item in inputs]
            or edge.target_kinds != [item.kind for item in outputs]
        ):
            raise IdentityValidationError(
                IdentityFailureCode.ROLE_SWAP, edge.policy_id
            )
        for output in outputs:
            if output.identity_id in produced:
                raise IdentityValidationError(
                    IdentityFailureCode.DUPLICATE_NODE,
                    f"{output.identity_id} has multiple producers",
                )
            produced.add(output.identity_id)
        for source in inputs:
            for target in outputs:
                adjacency[source.identity_id].add(target.identity_id)
        incident.update(all_ids)
    expected_roots = sorted(set(node_ids) - produced)
    if dag.root_identity_ids != expected_roots:
        raise IdentityValidationError(
            IdentityFailureCode.UNATTACHED, "root inventory does not match DAG"
        )
    unattached = set(node_ids) - incident
    if unattached:
        raise IdentityValidationError(
            IdentityFailureCode.UNATTACHED, ",".join(sorted(unattached))
        )
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(identity_id: str) -> None:
        if identity_id in visiting:
            raise IdentityValidationError(
                IdentityFailureCode.CYCLE, identity_id
            )
        if identity_id in visited:
            return
        visiting.add(identity_id)
        for target in adjacency.get(identity_id, set()):
            visit(target)
        visiting.remove(identity_id)
        visited.add(identity_id)

    for identity_id in node_ids:
        visit(identity_id)


def validate_identity_dag(dag: IdentityDag | Mapping[str, Any]) -> bool:
    payload = dag.model_dump(mode="json") if isinstance(dag, IdentityDag) else dict(dag)
    try:
        IdentityDag.model_validate_json(canonical_json_bytes(payload))
    except ValidationError as error:
        _raise_identity_error(error)
        raise
    return True


def _raise_identity_error(error: ValidationError) -> None:
    for detail in error.errors(include_url=False):
        nested = detail.get("ctx", {}).get("error")
        if isinstance(nested, IdentityValidationError):
            raise nested from error


def require_identity_equal(
    left: IdentityReference, right: IdentityReference
) -> bool:
    if (
        left.identity_class,
        left.kind,
        left.role,
        left.algorithm,
    ) != (
        right.identity_class,
        right.kind,
        right.role,
        right.algorithm,
    ):
        raise IdentityValidationError(
            IdentityFailureCode.TYPE_MISMATCH,
            f"{left.role.value} cannot be compared with {right.role.value}",
        )
    if left.value != right.value:
        raise IdentityValidationError(
            IdentityFailureCode.VALUE_MISMATCH,
            f"{left.identity_id} != {right.identity_id}",
        )
    return True


def require_derivation(
    dag: IdentityDag,
    source: IdentityReference,
    target: IdentityReference,
) -> bool:
    validate_identity_dag(dag)
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in dag.edges:
        if edge.relation in {
            IdentityRelation.DERIVATION,
            IdentityRelation.CONTAINMENT,
            IdentityRelation.OBSERVATION,
            IdentityRelation.ANCESTRY,
        }:
            for input_id in edge.ordered_input_identity_ids:
                adjacency[input_id].update(edge.ordered_output_identity_ids)
    pending = [source.identity_id]
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if current == target.identity_id:
            return True
        if current in seen:
            continue
        seen.add(current)
        pending.extend(adjacency.get(current, set()))
    raise IdentityValidationError(
        IdentityFailureCode.PROOF_MISSING,
        f"no typed derivation from {source.role.value} to {target.role.value}",
    )


def read_compatible_identity_artifact(
    payload: Mapping[str, Any],
) -> CompatibleIdentityRead:
    schema = str(payload.get("schema_version", "legacy.unknown"))
    if schema == ONTOLOGY_SCHEMA_VERSION:
        dag = IdentityDag.model_validate_json(canonical_json_bytes(payload))
        return CompatibleIdentityRead(
            status=CompatibilityStatus.TYPED_VALID,
            source_schema_version=schema,
            identities=dag.nodes,
            missing_proofs=[],
            dag=dag,
        )
    identities: list[IdentityReference] = []

    def add_explicit(
        value: Any,
        role: IdentityRole,
        algorithm: IdentifierAlgorithm,
    ) -> None:
        if isinstance(value, str) and value:
            identities.append(make_identity_reference(role, value, algorithm))

    explicit: tuple[tuple[str, IdentityRole, IdentifierAlgorithm], ...] = (
        ("upstream_commit", IdentityRole.UPSTREAM_SOURCE_COMMIT, IdentifierAlgorithm.GIT_SHA1),
        ("upstream_tree", IdentityRole.UPSTREAM_SOURCE_TREE, IdentifierAlgorithm.GIT_SHA1),
        ("translated_tree", IdentityRole.TRANSLATED_SNAPSHOT_TREE, IdentifierAlgorithm.GIT_SHA1),
        ("candidate_commit", IdentityRole.CANDIDATE_COMMIT, IdentifierAlgorithm.GIT_SHA1),
        ("candidate_tree", IdentityRole.CANDIDATE_TREE, IdentifierAlgorithm.GIT_SHA1),
        ("corpus_id", IdentityRole.CORPUS, IdentifierAlgorithm.OPAQUE),
        ("snapshot_id", IdentityRole.CORPUS_SNAPSHOT, IdentifierAlgorithm.OPAQUE),
        ("observed_model_identity_hash", IdentityRole.OBSERVED_MODEL, IdentifierAlgorithm.SHA256),
    )
    for field, role, algorithm in explicit:
        add_explicit(payload.get(field), role, algorithm)

    # Retained S019d summaries use explicit nested names. Recognize those exact
    # representations, but do not infer any transformation edge between them.
    source = payload.get("source_identity")
    if isinstance(source, Mapping):
        add_explicit(
            source.get("upstream_source_commit"),
            IdentityRole.UPSTREAM_SOURCE_COMMIT,
            IdentifierAlgorithm.GIT_SHA1,
        )
        add_explicit(
            source.get("upstream_tree"),
            IdentityRole.UPSTREAM_SOURCE_TREE,
            IdentifierAlgorithm.GIT_SHA1,
        )
        add_explicit(
            source.get("translated_execution_snapshot_commit"),
            IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
            IdentifierAlgorithm.GIT_SHA1,
        )
        add_explicit(
            source.get("translated_tree"),
            IdentityRole.TRANSLATED_SNAPSHOT_TREE,
            IdentifierAlgorithm.GIT_SHA1,
        )
    observed_model = payload.get("observed_model")
    if isinstance(observed_model, Mapping):
        add_explicit(
            observed_model.get("identity_hash"),
            IdentityRole.OBSERVED_MODEL,
            IdentifierAlgorithm.SHA256,
        )
    blocks = payload.get("blocks")
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, Mapping):
                continue
            add_explicit(
                block.get("candidate_manifest_hash"),
                IdentityRole.CANDIDATE,
                IdentifierAlgorithm.SHA256,
            )
            add_explicit(
                block.get("candidate_commit"),
                IdentityRole.CANDIDATE_COMMIT,
                IdentifierAlgorithm.GIT_SHA1,
            )
            add_explicit(
                block.get("candidate_tree"),
                IdentityRole.CANDIDATE_TREE,
                IdentifierAlgorithm.GIT_SHA1,
            )
    add_explicit(
        payload.get("retained_baseline_lock_hash"),
        IdentityRole.EVALUATOR_LOCK,
        IdentifierAlgorithm.SHA256,
    )
    add_explicit(
        payload.get("raw_replay_summary_hash"),
        IdentityRole.REPLAY,
        IdentifierAlgorithm.SHA256,
    )
    add_explicit(
        payload.get("manifest_hash"),
        IdentityRole.PUBLICATION,
        IdentifierAlgorithm.SHA256,
    )

    ambiguous_paths: list[str] = []

    def find_ambiguous(value: Any, path: str = "$") -> None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                child_path = f"{path}.{key}"
                if key in {"source_commit", "source_git_commit", "git_commit"}:
                    ambiguous_paths.append(child_path)
                find_ambiguous(nested, child_path)
        elif isinstance(value, list):
            for index, nested in enumerate(value):
                find_ambiguous(nested, f"{path}[{index}]")

    find_ambiguous(payload)
    missing = ["typed transformation DAG absent; no derivation proof may be inferred"]
    if ambiguous_paths:
        missing.append("ambiguous legacy fields: " + ", ".join(sorted(ambiguous_paths)))
    unique_identities = {
        identity.identity_id: identity for identity in identities
    }
    return CompatibleIdentityRead(
        status=CompatibilityStatus.LEGACY_INSUFFICIENT,
        source_schema_version=schema,
        identities=sorted(unique_identities.values(), key=lambda item: item.identity_id),
        missing_proofs=missing,
        dag=None,
    )


def compile_s019d_identity_fixture(retained: Mapping[str, Any]) -> IdentityDag:
    """Compile the minimized production-shaped fixture.

    S019d legitimately stops before freeze/export/evaluation.  The latter
    identities use exact retained PRE-S019c-8/S019 baseline evidence and are
    intentionally a separate proof branch joined only at the ontology fixture
    replay boundary; they are not presented as S019d outcomes.
    """

    source = retained["source_identity"]
    block = retained["blocks"][0]
    nodes_by_role: dict[IdentityRole, IdentityReference] = {}
    all_nodes: list[IdentityReference] = []

    def add(
        role: IdentityRole,
        value: str,
        algorithm: IdentifierAlgorithm = IdentifierAlgorithm.OPAQUE,
    ) -> IdentityReference:
        node = make_identity_reference(role, value, algorithm)
        nodes_by_role[role] = node
        all_nodes.append(node)
        return node

    add(IdentityRole.EXPERIMENT, retained["pilot_id"])
    add(IdentityRole.BLOCK, block["failure_record_hash"], IdentifierAlgorithm.SHA256)
    add(IdentityRole.SEED, str(block["seed"]))
    add(IdentityRole.CONDITION, block["failed_condition"])
    add(
        IdentityRole.CONDITION_EXECUTION,
        block["failure_record_hash"],
        IdentifierAlgorithm.SHA256,
    )
    add(IdentityRole.UPSTREAM_REPOSITORY, "https://github.com/argoproj/argo-cd")
    add(
        IdentityRole.UPSTREAM_SOURCE_COMMIT,
        source["upstream_source_commit"],
        IdentifierAlgorithm.GIT_SHA1,
    )
    add(
        IdentityRole.UPSTREAM_SOURCE_TREE,
        source["upstream_tree"],
        IdentifierAlgorithm.GIT_SHA1,
    )
    add(
        IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
        source["translated_execution_snapshot_commit"],
        IdentifierAlgorithm.GIT_SHA1,
    )
    add(
        IdentityRole.TRANSLATED_SNAPSHOT_TREE,
        source["translated_tree"],
        IdentifierAlgorithm.GIT_SHA1,
    )
    # Exact stage-0 write-tree identity; equal-looking text is typed by role.
    add(
        IdentityRole.PREPARED_GIT_INDEX,
        source["translated_tree"],
        IdentifierAlgorithm.GIT_SHA1,
    )
    add(
        IdentityRole.PREPARED_WORKTREE,
        source["source_identity_manifest_hash"],
        IdentifierAlgorithm.SHA256,
    )
    add(IdentityRole.CORPUS, "corpus_f432f71f395514446cc62648")
    add(IdentityRole.CORPUS_SNAPSHOT, "snapshot_837577ffa935e5429d8df2d0")
    add(IdentityRole.DOCUMENT, "node_d74d04cb670ec3c83257bb1d")
    add(
        IdentityRole.CANDIDATE,
        block["candidate_manifest_hash"],
        IdentifierAlgorithm.SHA256,
    )
    add(
        IdentityRole.CANDIDATE_COMMIT,
        block["candidate_commit"],
        IdentifierAlgorithm.GIT_SHA1,
    )
    add(
        IdentityRole.CANDIDATE_TREE,
        block["candidate_tree"],
        IdentifierAlgorithm.GIT_SHA1,
    )
    add(
        IdentityRole.BRANCH_FREEZE,
        "a69c1f83d835f62b8e41b74f143aa53b493ffea425226ea8a297b3a012cb50bf",
        IdentifierAlgorithm.SHA256,
    )
    add(
        IdentityRole.CANDIDATE_EXPORT,
        "21c4e59687efe8684d0cb909dfdec21f5b5cc50410854fae1339453aab6ae15a",
        IdentifierAlgorithm.SHA256,
    )
    add(IdentityRole.CONFIGURED_MODEL, retained["observed_model"]["reference"])
    add(
        IdentityRole.OBSERVED_MODEL,
        retained["observed_model"]["identity_hash"],
        IdentifierAlgorithm.SHA256,
    )
    add(
        IdentityRole.EVALUATOR_POLICY,
        "085820e3ff74e4883964a8dd15b98618e388d88452fa69ace6894fb39066d8e2",
        IdentifierAlgorithm.SHA256,
    )
    add(
        IdentityRole.EVALUATOR_LOCK,
        retained["retained_baseline_lock_hash"],
        IdentifierAlgorithm.SHA256,
    )
    add(
        IdentityRole.EVALUATOR_CONTAINER,
        "af35a19b05c699e72f88ec96bf2b05270355e4043435e9304b1ff7ee1f8eeac3",
        IdentifierAlgorithm.SHA256,
    )
    add(
        IdentityRole.EVALUATOR_EXECUTION,
        "24016014598d5de75d47c95c825a6d6fc719a0859a1ad127991d13c723e9f45e",
        IdentifierAlgorithm.SHA256,
    )
    add(
        IdentityRole.REPLAY,
        retained["raw_replay_summary_hash"],
        IdentifierAlgorithm.SHA256,
    )
    add(
        IdentityRole.PUBLICATION,
        retained["manifest_hash"],
        IdentifierAlgorithm.SHA256,
    )
    readiness_candidate = make_identity_reference(
        IdentityRole.CANDIDATE,
        "c85d7c2ecaedc2746fdcad3a36e4fda441e4a7a09227f9d961785b72499443aa",
        IdentifierAlgorithm.SHA256,
    )
    readiness_commit = make_identity_reference(
        IdentityRole.CANDIDATE_COMMIT,
        "27f94a6d9f6a84afd7f8b1ae542f376cbc500309",
        IdentifierAlgorithm.GIT_SHA1,
    )
    readiness_tree = make_identity_reference(
        IdentityRole.CANDIDATE_TREE,
        "6cb28bc20a971120791850e291aec4f7817a50a0",
        IdentifierAlgorithm.GIT_SHA1,
    )
    all_nodes.extend((readiness_candidate, readiness_commit, readiness_tree))

    def edge(policy: str, inputs: tuple[IdentityRole, ...], outputs: tuple[IdentityRole, ...]) -> TransformationEdge:
        return make_transformation_edge(
            policy_id=policy,
            policy_version="1.0.0",
            inputs=[nodes_by_role[item] for item in inputs],
            outputs=[nodes_by_role[item] for item in outputs],
            parameters={"fixture_provenance": "retained-production-minimum-v1"},
        )

    edges = [
        edge("experiment-block-v1", (IdentityRole.EXPERIMENT,), (IdentityRole.BLOCK,)),
        edge("experiment-condition-v1", (IdentityRole.EXPERIMENT,), (IdentityRole.CONDITION,)),
        edge("block-seed-v1", (IdentityRole.BLOCK,), (IdentityRole.SEED,)),
        edge(
            "condition-execution-v1",
            (IdentityRole.BLOCK, IdentityRole.SEED, IdentityRole.CONDITION),
            (IdentityRole.CONDITION_EXECUTION,),
        ),
        edge(
            "capture-upstream-git-v1",
            (IdentityRole.UPSTREAM_REPOSITORY,),
            (IdentityRole.UPSTREAM_SOURCE_COMMIT, IdentityRole.UPSTREAM_SOURCE_TREE),
        ),
        edge(
            "git-worktree-crlf-v1",
            (IdentityRole.UPSTREAM_SOURCE_COMMIT, IdentityRole.UPSTREAM_SOURCE_TREE),
            (
                IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
                IdentityRole.TRANSLATED_SNAPSHOT_TREE,
            ),
        ),
        edge(
            "prepare-git-index-v1",
            (
                IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
                IdentityRole.TRANSLATED_SNAPSHOT_TREE,
            ),
            (IdentityRole.PREPARED_GIT_INDEX,),
        ),
        edge(
            "materialize-worktree-v1",
            (IdentityRole.PREPARED_GIT_INDEX,),
            (IdentityRole.PREPARED_WORKTREE,),
        ),
        edge(
            "ingest-corpus-v1",
            (
                IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
                IdentityRole.TRANSLATED_SNAPSHOT_TREE,
                IdentityRole.PREPARED_WORKTREE,
            ),
            (IdentityRole.CORPUS, IdentityRole.CORPUS_SNAPSHOT, IdentityRole.DOCUMENT),
        ),
        edge(
            "build-candidate-v1",
            (
                IdentityRole.CONDITION_EXECUTION,
                IdentityRole.TRANSLATED_SNAPSHOT_COMMIT,
                IdentityRole.TRANSLATED_SNAPSHOT_TREE,
            ),
            (
                IdentityRole.CANDIDATE,
                IdentityRole.CANDIDATE_COMMIT,
                IdentityRole.CANDIDATE_TREE,
            ),
        ),
        make_transformation_edge(
            policy_id="freeze-candidate-v1",
            policy_version="1.0.0",
            inputs=(readiness_candidate, readiness_commit, readiness_tree),
            outputs=(nodes_by_role[IdentityRole.BRANCH_FREEZE],),
            parameters={"fixture_provenance": "pre-s019c-8-full-path-a"},
        ),
        make_transformation_edge(
            policy_id="export-candidate-v1",
            policy_version="1.0.0",
            inputs=(
                nodes_by_role[IdentityRole.BRANCH_FREEZE],
                readiness_commit,
                readiness_tree,
            ),
            outputs=(nodes_by_role[IdentityRole.CANDIDATE_EXPORT],),
            parameters={"fixture_provenance": "pre-s019c-8-full-path-a"},
        ),
        edge(
            "observe-model-v1",
            (IdentityRole.CONFIGURED_MODEL,),
            (IdentityRole.OBSERVED_MODEL,),
        ),
        edge(
            "evaluate-candidate-v1",
            (
                IdentityRole.CANDIDATE_EXPORT,
                IdentityRole.OBSERVED_MODEL,
                IdentityRole.EVALUATOR_POLICY,
                IdentityRole.EVALUATOR_LOCK,
                IdentityRole.EVALUATOR_CONTAINER,
            ),
            (IdentityRole.EVALUATOR_EXECUTION,),
        ),
        edge(
            "capture-failed-condition-replay-v1",
            (IdentityRole.CONDITION_EXECUTION,),
            (IdentityRole.REPLAY,),
        ),
        edge(
            "publish-replay-v1",
            (IdentityRole.REPLAY,),
            (IdentityRole.PUBLICATION,),
        ),
    ]
    return compile_identity_dag(all_nodes, edges)


def canonical_identity_bytes(dag: IdentityDag) -> bytes:
    validate_identity_dag(dag)
    return canonical_json_bytes(dag)


def validate_fixture_provenance(
    provenance: Mapping[str, Any],
    *,
    repository_root: str | Path,
    dag: IdentityDag,
) -> bool:
    if provenance.get("schema_version") != (
        "docspectra.identity_fixture_provenance.v1"
    ):
        raise IdentityValidationError(
            IdentityFailureCode.SCHEMA_VERSION,
            str(provenance.get("schema_version")),
        )
    root = Path(repository_root).resolve()
    for source in provenance.get("tracked_sources", []):
        path = (root / str(source["path"])).resolve()
        if path != root and root not in path.parents:
            raise IdentityValidationError(
                IdentityFailureCode.PROOF_MISSING,
                f"fixture source escapes repository: {source['path']}",
            )
        if not path.is_file() or sha256_file(path) != source["sha256"]:
            raise IdentityValidationError(
                IdentityFailureCode.SELF_HASH,
                f"fixture source drift: {source['path']}",
            )
    if provenance.get("expected_dag_manifest_hash") != dag.manifest_hash:
        raise IdentityValidationError(
            IdentityFailureCode.SELF_HASH,
            "compiled fixture DAG differs from provenance manifest",
        )
    return True
