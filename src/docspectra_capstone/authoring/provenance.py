"""Strict parsing, final patch identity, and per-call author provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from docspectra_capstone.artifacts import (
    read_json,
    sha256_file,
    sha256_json,
    write_json,
)
from docspectra_capstone.contracts import (
    ACTION_SPACES,
    APPEND_ONLY_ACTION_SPACE,
    AuthorCallContext,
    AuthorProposalArtifact,
    AuthorResponseParserPolicy,
    AuthorTransformationManifest,
    AuthorTransformationReplaySummary,
    FinalDiffArtifact,
    InferenceRequestArtifact,
    InferenceResponse,
    ParsedAuthorResponse,
    PatchProposal,
    PatchRevisionAudit,
    PatchWhitespaceNormalizationAudit,
    RequestExecutionJournal,
    RequestJournalState,
)
from docspectra_capstone.contracts.authoring import (
    AUTHOR_RESPONSE_FIELDS_V1,
    AUTHOR_RESPONSE_FIELDS_V2,
    AUTHOR_RESPONSE_FIELDS_V3,
    AUTHOR_RESPONSE_FIELDS_V4,
    AUTHOR_RESPONSE_FIELD_TYPES_V4,
    LINK_DECISIONS,
)
from docspectra_capstone.contracts.core import DOCSTYLE_ACTION_SPACE, LINK_ONLY_ACTION_SPACE, LINK_REPAIR_ACTION_SPACE
from docspectra_capstone.contracts.core import PatchType
from docspectra_capstone.identity import (
    IdentifierAlgorithm,
    IdentityRole,
    compile_identity_dag,
    make_identity_reference,
    make_transformation_edge,
    require_derivation,
)
from docspectra_capstone.patch_normalization import (
    PATCH_WHITESPACE_NORMALIZATION_POLICY,
)


class AuthorProvenanceError(ValueError):
    """Raised when a typed author transformation is malformed or tampered."""


class _DuplicateField(ValueError):
    pass


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateField(f"duplicate author response field: {key}")
        result[key] = value
    return result


_PARSER_POLICY_PAYLOAD = {
    "schema_version": "docspectra.author_response_parser_policy.v1",
    "policy_id": "strict-author-response-json-v1",
    "policy_version": "1.0.0",
    "encoding": "utf-8",
    "bom_allowed": False,
    "duplicate_fields_allowed": False,
    "required_fields": ["addition", "rationale", "summary"],
    "unexpected_fields_allowed": False,
    "field_types": {
        "addition": "string",
        "rationale": "string",
        "summary": "string",
    },
}
AUTHOR_RESPONSE_PARSER_POLICY = AuthorResponseParserPolicy(
    **_PARSER_POLICY_PAYLOAD,
    policy_hash=sha256_json(_PARSER_POLICY_PAYLOAD),
)
# S027: the in-place action space's six-field object. The v1 policy above is
# untouched, so every EXP-1 artifact re-verifies against the same hash.
_PARSER_POLICY_PAYLOAD_V2 = {
    **_PARSER_POLICY_PAYLOAD,
    "policy_id": "strict-author-response-json-v2",
    "policy_version": "2.0.0",
    "required_fields": list(AUTHOR_RESPONSE_FIELDS_V2),
    "field_types": {name: "string" for name in AUTHOR_RESPONSE_FIELDS_V2},
}
AUTHOR_RESPONSE_PARSER_POLICY_V2 = AuthorResponseParserPolicy(
    **_PARSER_POLICY_PAYLOAD_V2,
    policy_hash=sha256_json(_PARSER_POLICY_PAYLOAD_V2),
)
# S038: the link-only space's three-field decision object (``decision``,
# ``rationale``, ``summary``); v1 and v2 are untouched.
_PARSER_POLICY_PAYLOAD_V3 = {
    **_PARSER_POLICY_PAYLOAD,
    "policy_id": "strict-author-response-json-v3",
    "policy_version": "3.0.0",
    "required_fields": list(AUTHOR_RESPONSE_FIELDS_V3),
    "field_types": {name: "string" for name in AUTHOR_RESPONSE_FIELDS_V3},
}
AUTHOR_RESPONSE_PARSER_POLICY_V3 = AuthorResponseParserPolicy(
    **_PARSER_POLICY_PAYLOAD_V3,
    policy_hash=sha256_json(_PARSER_POLICY_PAYLOAD_V3),
)
# S050: the link-repair space's four-field object (two nested objects,
# ``diagnosis`` and ``intervention``, typed by ``contracts.refinement_v2``).
_PARSER_POLICY_PAYLOAD_V4 = {
    **_PARSER_POLICY_PAYLOAD,
    "policy_id": "strict-author-response-json-v4",
    "policy_version": "4.0.0",
    "required_fields": list(AUTHOR_RESPONSE_FIELDS_V4),
    "field_types": dict(AUTHOR_RESPONSE_FIELD_TYPES_V4),
}
AUTHOR_RESPONSE_PARSER_POLICY_V4 = AuthorResponseParserPolicy(
    **_PARSER_POLICY_PAYLOAD_V4,
    policy_hash=sha256_json(_PARSER_POLICY_PAYLOAD_V4),
)
# S051a: the docstyle space's object -- the v4 shape (``diagnosis``,
# ``intervention``, ``summary``, ``rationale``) under its own policy id, so a
# docstyle parse never verifies against the link-repair hash; v1-v4 untouched.
_PARSER_POLICY_PAYLOAD_V5 = {
    **_PARSER_POLICY_PAYLOAD_V4,
    "policy_id": "strict-author-response-json-v5",
    "policy_version": "5.0.0",
}
AUTHOR_RESPONSE_PARSER_POLICY_V5 = AuthorResponseParserPolicy(
    **_PARSER_POLICY_PAYLOAD_V5,
    policy_hash=sha256_json(_PARSER_POLICY_PAYLOAD_V5),
)
PARSER_POLICIES_BY_HASH = {
    policy.policy_hash: policy
    for policy in (AUTHOR_RESPONSE_PARSER_POLICY, AUTHOR_RESPONSE_PARSER_POLICY_V2,
                   AUTHOR_RESPONSE_PARSER_POLICY_V3, AUTHOR_RESPONSE_PARSER_POLICY_V4,
                   AUTHOR_RESPONSE_PARSER_POLICY_V5)
}


def parser_policy_for(action_space: str) -> AuthorResponseParserPolicy:
    if action_space == APPEND_ONLY_ACTION_SPACE:
        return AUTHOR_RESPONSE_PARSER_POLICY
    if action_space not in ACTION_SPACES:
        raise AuthorProvenanceError(f"unknown action space: {action_space}")
    if action_space == LINK_ONLY_ACTION_SPACE:
        return AUTHOR_RESPONSE_PARSER_POLICY_V3
    if action_space == LINK_REPAIR_ACTION_SPACE:
        return AUTHOR_RESPONSE_PARSER_POLICY_V4
    if action_space == DOCSTYLE_ACTION_SPACE:
        return AUTHOR_RESPONSE_PARSER_POLICY_V5
    return AUTHOR_RESPONSE_PARSER_POLICY_V2


def parse_author_response(
    value: str, *, action_space: str = APPEND_ONLY_ACTION_SPACE
) -> ParsedAuthorResponse:
    """Parse the exact UTF-8 JSON string fields of the action space without coercion.

    The append-only space is the EXP-1 three-field object (``addition``,
    ``summary``, ``rationale``); an in-place space is the six-field object
    whose ``text`` becomes ``addition`` and whose ``patch_type`` must name an
    action of that space.
    """

    policy = parser_policy_for(action_space)
    if not isinstance(value, str):
        raise AuthorProvenanceError("author response must be text")
    if value.startswith("\ufeff"):
        raise AuthorProvenanceError("author response UTF-8 BOM is prohibited")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise AuthorProvenanceError(
            "author response contains malformed Unicode"
        ) from error
    try:
        payload = json.loads(value, object_pairs_hook=_pairs)
    except (json.JSONDecodeError, _DuplicateField) as error:
        raise AuthorProvenanceError(f"invalid author response JSON: {error}") from error
    if not isinstance(payload, dict):
        raise AuthorProvenanceError("author response must be a JSON object")
    expected = set(policy.required_fields)
    if set(payload) != expected:
        missing = sorted(expected - set(payload))
        extra = sorted(set(payload) - expected)
        raise AuthorProvenanceError(
            f"author response fields differ; missing={missing}, extra={extra}"
        )
    expected_types = {"string": str, "object": dict}
    if any(type(payload[name]) is not expected_types[policy.field_types[name]] for name in expected):
        raise AuthorProvenanceError("author response fields must be exact strings")
    output_text_hash = sha256_json({"output_text": value})
    if policy is AUTHOR_RESPONSE_PARSER_POLICY_V4 or policy is AUTHOR_RESPONSE_PARSER_POLICY_V5:
        # The two objects are typed by the v2 contracts; a shape error is a
        # fixed mechanical reason the caller records (never a condition failure).
        # S051a: the docstyle policy (v5) parses the same two objects; the
        # constructor, not the parser, admits the docstyle actions.
        from docspectra_capstone.authoring.refinement_v2 import LinkRepairRejected, parse_link_repair_output

        try:
            diagnosis, intervention = parse_link_repair_output(payload)
        except LinkRepairRejected as error:
            raise AuthorProvenanceError(f"author response v2 shape rejected: {error.reason}") from error
        parsed_payload = {
            "schema_version": "docspectra.parsed_author_response.v4",
            "addition": intervention.operands.text,
            "summary": payload["summary"],
            "rationale": payload["rationale"],
            "parser_policy_hash": policy.policy_hash,
            "output_text_hash": output_text_hash,
            "diagnosis": diagnosis.model_dump(mode="json"),
            "intervention": intervention.model_dump(mode="json"),
        }
        digest = sha256_json(parsed_payload)
        parsed_payload["diagnosis"] = diagnosis
        parsed_payload["intervention"] = intervention
        return ParsedAuthorResponse(
            **parsed_payload,
            parsed_response_id=f"parsed_author_response_{digest[:24]}",
            parsed_response_hash=digest,
        )
    if policy is AUTHOR_RESPONSE_PARSER_POLICY:
        parsed_payload = {
            "schema_version": "docspectra.parsed_author_response.v1",
            "addition": payload["addition"],
            "summary": payload["summary"],
            "rationale": payload["rationale"],
            "parser_policy_hash": policy.policy_hash,
            "output_text_hash": output_text_hash,
        }
    elif policy is AUTHOR_RESPONSE_PARSER_POLICY_V3:
        if payload["decision"] not in LINK_DECISIONS:
            raise AuthorProvenanceError(
                f"author response decision is not link or withdraw: {payload['decision']!r}"
            )
        parsed_payload = {
            "schema_version": "docspectra.parsed_author_response.v3",
            "addition": "",
            "summary": payload["summary"],
            "rationale": payload["rationale"],
            "parser_policy_hash": policy.policy_hash,
            "output_text_hash": output_text_hash,
            "decision": payload["decision"],
        }
    else:
        try:
            patch_type = PatchType(payload["patch_type"])
        except ValueError as error:
            raise AuthorProvenanceError(
                f"author response patch_type is not an action: {payload['patch_type']!r}"
            ) from error
        if patch_type not in ACTION_SPACES[action_space]:
            raise AuthorProvenanceError(
                f"author response patch_type is outside {action_space}: {patch_type.value}"
            )
        parsed_payload = {
            "schema_version": "docspectra.parsed_author_response.v2",
            "addition": payload["text"],
            "summary": payload["summary"],
            "rationale": payload["rationale"],
            "parser_policy_hash": policy.policy_hash,
            "output_text_hash": output_text_hash,
            "patch_type": patch_type.value,
            "target_heading": payload["target_heading"],
            "link_target": payload["link_target"],
        }
    digest = sha256_json(parsed_payload)
    if "patch_type" in parsed_payload:
        parsed_payload["patch_type"] = PatchType(parsed_payload["patch_type"])
    return ParsedAuthorResponse(
        **parsed_payload,
        parsed_response_id=f"parsed_author_response_{digest[:24]}",
        parsed_response_hash=digest,
    )


def _patch_payload(patch: PatchProposal) -> dict[str, Any]:
    # v1 for an append, v2 (``patch_type`` and ``edit_target`` bound) for an
    # in-place action; ``PatchProposal.identity_payload`` is the one source.
    return patch.identity_payload()


def finalize_patch_proposal(
    patch: PatchProposal, *, prior_patch_id: str | None = None
) -> PatchProposal:
    """Bind one final patch identity to its exact normalized unified diff."""

    patch_hash = sha256_json(_patch_payload(patch))
    patch_id = f"patch_{patch_hash[:24]}"
    revision_hash = sha256_json(
        {
            "patch_hash": patch_hash,
            "prior_patch_id": prior_patch_id,
            "schema_version": "docspectra.patch_revision_identity.v1",
        }
    )
    return patch.model_copy(
        update={
            "patch_id": patch_id,
            "patch_hash": patch_hash,
            "patch_revision_id": f"patch_revision_{revision_hash[:24]}",
            "prior_patch_id": prior_patch_id,
        }
    )


def revise_patch_proposal(
    patch: PatchProposal,
    *,
    new_unified_diff: str,
    revision_response_id: str,
    edit_target: Any | None = None,
    metadata: dict[str, Any] | None = None,
    patch_type: Any | None = None,
) -> tuple[PatchProposal, PatchRevisionAudit]:
    """Create a new immutable final-patch identity for a changed revision.

    S050b D3 (review finding 2): a v2 revision may change the action, so the
    revised proposal carries ``patch_type`` when given and is re-validated as
    a whole (``model_copy`` does not validate); a proposal the contract
    refuses raises ``AuthorProvenanceError`` and is never finalized.
    """

    if patch.patch_hash is None:
        patch = finalize_patch_proposal(patch)
    if new_unified_diff == patch.unified_diff:
        raise AuthorProvenanceError("revision diff must actually change")
    # S050: a v2 revision is a complete replacement intervention, so the
    # revised proposal carries the target and metadata of the new construction.
    update: dict[str, Any] = {"unified_diff": new_unified_diff}
    if edit_target is not None:
        update["edit_target"] = edit_target
    if metadata is not None:
        update["metadata"] = metadata
    if patch_type is not None:
        update["patch_type"] = patch_type
    # The prior identity binds the prior diff; the rebuild is validated
    # unbound and finalized afresh below.
    update.update({"patch_id": patch.patch_id, "patch_hash": None, "patch_revision_id": None, "prior_patch_id": None})
    try:
        rebuilt = PatchProposal.model_validate(patch.model_copy(update=update).model_dump())
    except ValidationError as error:
        raise AuthorProvenanceError(f"revised proposal rejected: {error.errors()[0].get('msg', error)}") from error
    revised = finalize_patch_proposal(rebuilt, prior_patch_id=patch.patch_id)
    assert patch.patch_hash is not None
    assert revised.patch_hash is not None
    values = {
        "schema_version": "docspectra.patch_revision_audit.v1",
        "revision_response_id": revision_response_id,
        "prior_patch_id": patch.patch_id,
        "prior_patch_hash": patch.patch_hash,
        "revised_patch_id": revised.patch_id,
        "revised_patch_hash": revised.patch_hash,
        "revised_diff_hash": hashlib.sha256(
            new_unified_diff.encode("utf-8")
        ).hexdigest(),
    }
    return revised, PatchRevisionAudit(**values, audit_hash=sha256_json(values))


def build_proposal_artifact(
    *, stage: str, addition: str, summary: str, rationale: str
) -> AuthorProposalArtifact:
    values = {
        "schema_version": "docspectra.author_proposal_artifact.v1",
        "stage": stage,
        "addition": addition,
        "summary": summary,
        "rationale": rationale,
    }
    return AuthorProposalArtifact(**values, proposal_hash=sha256_json(values))


def build_final_diff_artifact(*, path: str, unified_diff: str) -> FinalDiffArtifact:
    return FinalDiffArtifact(
        path=path,
        unified_diff=unified_diff,
        diff_hash=hashlib.sha256(unified_diff.encode("utf-8")).hexdigest(),
    )


def persist_author_transformation(
    *,
    call_dir: str | Path,
    context: AuthorCallContext,
    candidate_id: str,
    parsed_response: ParsedAuthorResponse,
    raw_proposal: AuthorProposalArtifact,
    normalized_proposal: AuthorProposalArtifact,
    normalization_audit: PatchWhitespaceNormalizationAudit,
    final_diff: FinalDiffArtifact,
    final_patch: PatchProposal,
    observed_model_identity_hash: str,
) -> AuthorTransformationManifest:
    """Persist and compile the exact per-call author transformation DAG."""

    root = Path(call_dir).resolve()
    if final_patch.patch_hash is None:
        raise AuthorProvenanceError("final patch lacks content identity")
    request = read_json(root / "inference_request.json", InferenceRequestArtifact)
    journal = read_json(root / "execution_journal.json", RequestExecutionJournal)
    response = read_json(root / "response_received.json", InferenceResponse)
    if journal.transitions[-1].state is not RequestJournalState.COMPLETED:
        raise AuthorProvenanceError("author request journal is not completed")
    if journal.request_identity.request_artifact_hash != request.artifact_hash:
        raise AuthorProvenanceError("request artifact is not bound to request identity")
    if response.request_id != request.request.request_id:
        raise AuthorProvenanceError("response request ID does not match request artifact")
    if parsed_response.output_text_hash != response.output_hash:
        raise AuthorProvenanceError("parsed response is not bound to output text")
    parser_policy = PARSER_POLICIES_BY_HASH.get(parsed_response.parser_policy_hash)
    if parser_policy is None:
        raise AuthorProvenanceError("parsed response names an unknown parser policy")

    typed_artifacts = {
        "parsed_author_response": ("parsed_author_response.json", parsed_response),
        "raw_proposal": ("raw_author_proposal.json", raw_proposal),
        "normalized_proposal": (
            "normalized_author_proposal.json",
            normalized_proposal,
        ),
        "normalization_audit": (
            "normalization_audit.json",
            normalization_audit,
        ),
        "final_diff": ("final_diff.json", final_diff),
        "final_patch": ("final_patch.json", final_patch),
    }
    for _, (name, artifact) in typed_artifacts.items():
        write_json(root / name, artifact)

    node_values = {
        IdentityRole.EXPERIMENT: (context.experiment_id, IdentifierAlgorithm.OPAQUE),
        IdentityRole.BLOCK: (context.block_id, IdentifierAlgorithm.OPAQUE),
        IdentityRole.SEED: (str(context.seed), IdentifierAlgorithm.OPAQUE),
        IdentityRole.CONDITION: (context.condition_id, IdentifierAlgorithm.OPAQUE),
        IdentityRole.CONDITION_EXECUTION: (
            context.condition_execution_id,
            IdentifierAlgorithm.OPAQUE,
        ),
        IdentityRole.UPSTREAM_SOURCE_COMMIT: (
            context.upstream_source_commit,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.UPSTREAM_SOURCE_TREE: (
            context.upstream_source_tree,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.TRANSLATED_SNAPSHOT_COMMIT: (
            context.translated_execution_commit,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.TRANSLATED_SNAPSHOT_TREE: (
            context.translated_execution_tree,
            IdentifierAlgorithm.GIT_SHA1,
        ),
        IdentityRole.CORPUS: (context.corpus_id, IdentifierAlgorithm.OPAQUE),
        IdentityRole.CANDIDATE: (candidate_id, IdentifierAlgorithm.OPAQUE),
        IdentityRole.OBSERVED_MODEL: (
            observed_model_identity_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.INFERENCE_REQUEST_ARTIFACT: (
            request.artifact_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.SCIENTIFIC_REQUEST_IDENTITY: (
            journal.request_identity.identity_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.COMPLETED_EXECUTION_JOURNAL: (
            sha256_file(root / "execution_journal.json"),
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.RAW_RESPONSE_ARTIFACT: (
            sha256_file(root / "response_received.json"),
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.VERIFIED_OUTPUT_TEXT: (
            response.output_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.AUTHOR_RESPONSE_PARSER_POLICY: (
            parser_policy.policy_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.PARSED_AUTHOR_RESPONSE: (
            parsed_response.parsed_response_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.RAW_AUTHOR_PROPOSAL: (
            raw_proposal.proposal_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.NORMALIZATION_POLICY: (
            PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.NORMALIZATION_AUDIT: (
            normalization_audit.audit_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.NORMALIZED_AUTHOR_PROPOSAL: (
            normalized_proposal.proposal_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.FINAL_UNIFIED_DIFF: (
            final_diff.diff_hash,
            IdentifierAlgorithm.SHA256,
        ),
        IdentityRole.FINAL_PATCH: (
            final_patch.patch_hash,
            IdentifierAlgorithm.SHA256,
        ),
    }
    nodes = {
        role: make_identity_reference(role, value, algorithm)
        for role, (value, algorithm) in node_values.items()
    }

    def edge(
        policy_id: str,
        inputs: tuple[IdentityRole, ...],
        outputs: tuple[IdentityRole, ...],
    ):
        return make_transformation_edge(
            policy_id=policy_id,
            policy_version="1.0.0",
            inputs=[nodes[role] for role in inputs],
            outputs=[nodes[role] for role in outputs],
            parameters={
                "authoring_engine": "bounded-ollama-author-v1",
                "candidate_id": candidate_id,
            },
        )

    edges = [
        edge("experiment-block-v1", (IdentityRole.EXPERIMENT,), (IdentityRole.BLOCK,)),
        edge(
            "experiment-condition-v1",
            (IdentityRole.EXPERIMENT,),
            (IdentityRole.CONDITION,),
        ),
        edge("block-seed-v1", (IdentityRole.BLOCK,), (IdentityRole.SEED,)),
        edge(
            "condition-execution-v1",
            (IdentityRole.BLOCK, IdentityRole.SEED, IdentityRole.CONDITION),
            (IdentityRole.CONDITION_EXECUTION,),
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
            "bind-author-request-v1",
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
        edge(
            "complete-request-journal-v1",
            (IdentityRole.SCIENTIFIC_REQUEST_IDENTITY,),
            (IdentityRole.COMPLETED_EXECUTION_JOURNAL,),
        ),
        edge(
            "persist-raw-response-v1",
            (IdentityRole.COMPLETED_EXECUTION_JOURNAL,),
            (IdentityRole.RAW_RESPONSE_ARTIFACT,),
        ),
        edge(
            "verify-output-text-v1",
            (IdentityRole.RAW_RESPONSE_ARTIFACT,),
            (IdentityRole.VERIFIED_OUTPUT_TEXT,),
        ),
        edge(
            "parse-author-response-v1",
            (
                IdentityRole.VERIFIED_OUTPUT_TEXT,
                IdentityRole.AUTHOR_RESPONSE_PARSER_POLICY,
            ),
            (IdentityRole.PARSED_AUTHOR_RESPONSE,),
        ),
        edge(
            "build-raw-author-proposal-v1",
            (IdentityRole.PARSED_AUTHOR_RESPONSE,),
            (IdentityRole.RAW_AUTHOR_PROPOSAL,),
        ),
        edge(
            "normalize-author-proposal-v1",
            (
                IdentityRole.RAW_AUTHOR_PROPOSAL,
                IdentityRole.NORMALIZATION_POLICY,
            ),
            (
                IdentityRole.NORMALIZATION_AUDIT,
                IdentityRole.NORMALIZED_AUTHOR_PROPOSAL,
            ),
        ),
        edge(
            "build-final-diff-v1",
            (IdentityRole.NORMALIZED_AUTHOR_PROPOSAL,),
            (IdentityRole.FINAL_UNIFIED_DIFF,),
        ),
        edge(
            "bind-final-patch-v1",
            (IdentityRole.FINAL_UNIFIED_DIFF,),
            (IdentityRole.FINAL_PATCH,),
        ),
    ]
    dag = compile_identity_dag(nodes.values(), edges)
    artifact_paths = {
        "inference_request": "inference_request.json",
        "completed_execution_journal": "execution_journal.json",
        "raw_response": "response_received.json",
        **{key: value[0] for key, value in typed_artifacts.items()},
    }
    artifact_hashes = {
        key: sha256_file(root / relative)
        for key, relative in artifact_paths.items()
    }
    values = {
        "schema_version": "docspectra.author_transformation_manifest.v1",
        "transformation_id": f"author_transformation_{final_patch.patch_hash[:24]}",
        "terminal_status": "completed",
        **context.model_dump(mode="json", exclude={"schema_version", "metadata"}),
        "candidate_id": candidate_id,
        "request_id": request.request.request_id,
        "patch_id": final_patch.patch_id,
        "patch_hash": final_patch.patch_hash,
        "parser_policy_id": parser_policy.policy_id,
        "parser_policy_hash": parser_policy.policy_hash,
        "normalization_policy_id": PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_id,
        "normalization_policy_hash": (
            PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_hash
        ),
        "artifact_paths": dict(sorted(artifact_paths.items())),
        "artifact_hashes": dict(sorted(artifact_hashes.items())),
        "edge_hashes": {
            edge.policy_id: edge.self_hash for edge in sorted(
                edges, key=lambda item: item.policy_id
            )
        },
        "identity_references": {
            role.value: node.identity_id
            for role, node in sorted(nodes.items(), key=lambda item: item[0].value)
        },
        "identity_dag": dag.model_dump(mode="json"),
        "identity_dag_manifest_hash": dag.manifest_hash,
    }
    manifest = AuthorTransformationManifest(
        **values, manifest_hash=sha256_json(values)
    )
    write_json(root / "author_transformation_manifest.json", manifest)
    return manifest


def verify_author_transformation(
    call_dir: str | Path,
    *,
    expected_context: AuthorCallContext | None = None,
    expected_candidate_id: str | None = None,
    expected_observed_model_identity_hash: str | None = None,
) -> AuthorTransformationReplaySummary:
    """Replay and validate every request-to-final-patch edge without inference."""

    root = Path(call_dir).resolve()
    manifest = read_json(
        root / "author_transformation_manifest.json",
        AuthorTransformationManifest,
    )
    if expected_context is not None:
        expected_values = expected_context.model_dump(
            mode="json", exclude={"schema_version", "metadata"}
        )
        observed_values = {
            name: getattr(manifest, name) for name in expected_values
        }
        if observed_values != expected_values:
            raise AuthorProvenanceError(
                "author transformation context does not match typed expectation"
            )
    if (
        expected_candidate_id is not None
        and manifest.candidate_id != expected_candidate_id
    ):
        raise AuthorProvenanceError(
            "author transformation candidate does not match expectation"
        )
    for key, relative in manifest.artifact_paths.items():
        path = root / relative
        if not path.is_file() or sha256_file(path) != manifest.artifact_hashes[key]:
            raise AuthorProvenanceError(f"author artifact changed or is missing: {key}")
    request = read_json(root / "inference_request.json", InferenceRequestArtifact)
    journal = read_json(root / "execution_journal.json", RequestExecutionJournal)
    response = read_json(root / "response_received.json", InferenceResponse)
    parsed = read_json(root / "parsed_author_response.json", ParsedAuthorResponse)
    raw = read_json(root / "raw_author_proposal.json", AuthorProposalArtifact)
    normalized = read_json(
        root / "normalized_author_proposal.json", AuthorProposalArtifact
    )
    audit = read_json(
        root / "normalization_audit.json", PatchWhitespaceNormalizationAudit
    )
    diff = read_json(root / "final_diff.json", FinalDiffArtifact)
    patch = read_json(root / "final_patch.json", PatchProposal)
    parser_policy = PARSER_POLICIES_BY_HASH.get(
        manifest.parser_policy_hash, AUTHOR_RESPONSE_PARSER_POLICY
    )
    failures: list[str] = []
    checks = {
        "request_identity": (
            journal.request_identity.request_artifact_hash == request.artifact_hash
        ),
        "journal_terminal": (
            journal.transitions[-1].state is RequestJournalState.COMPLETED
        ),
        "response_request": response.request_id == request.request.request_id,
        "parsed_output": parsed.output_text_hash == response.output_hash,
        "parser_policy": (
            parsed.parser_policy_hash == parser_policy.policy_hash
            and manifest.parser_policy_id == parser_policy.policy_id
        ),
        "raw_proposal": audit.raw_proposal_hash == raw.proposal_hash,
        "normalization_policy": (
            audit.policy_hash == PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_hash
        ),
        "normalized_proposal": (
            audit.normalized_proposal_hash == normalized.proposal_hash
        ),
        "final_diff": audit.normalized_diff_hash == diff.diff_hash,
        "final_patch": (
            patch.patch_hash == manifest.patch_hash
            and patch.patch_id == manifest.patch_id
            and patch.unified_diff == diff.unified_diff
        ),
    }
    failures.extend(name for name, passed in checks.items() if not passed)
    dag = manifest.identity_dag
    from docspectra_capstone.identity import IdentityDag

    typed_dag = IdentityDag.model_validate_json(
        json.dumps(
            dag,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    node_by_role = {node.role: node for node in typed_dag.nodes}
    if (
        expected_observed_model_identity_hash is not None
        and node_by_role[IdentityRole.OBSERVED_MODEL].value
        != expected_observed_model_identity_hash
    ):
        raise AuthorProvenanceError(
            "author transformation observed model identity does not match expectation"
        )
    expected_node_values = {
        IdentityRole.EXPERIMENT: manifest.experiment_id,
        IdentityRole.BLOCK: manifest.block_id,
        IdentityRole.SEED: str(manifest.seed),
        IdentityRole.CONDITION: manifest.condition_id,
        IdentityRole.CONDITION_EXECUTION: manifest.condition_execution_id,
        IdentityRole.UPSTREAM_SOURCE_COMMIT: manifest.upstream_source_commit,
        IdentityRole.UPSTREAM_SOURCE_TREE: manifest.upstream_source_tree,
        IdentityRole.TRANSLATED_SNAPSHOT_COMMIT: (
            manifest.translated_execution_commit
        ),
        IdentityRole.TRANSLATED_SNAPSHOT_TREE: manifest.translated_execution_tree,
        IdentityRole.CORPUS: manifest.corpus_id,
        IdentityRole.CANDIDATE: manifest.candidate_id,
        IdentityRole.OBSERVED_MODEL: response.observed_model_identity_hash,
        IdentityRole.INFERENCE_REQUEST_ARTIFACT: request.artifact_hash,
        IdentityRole.SCIENTIFIC_REQUEST_IDENTITY: (
            journal.request_identity.identity_hash
        ),
        IdentityRole.COMPLETED_EXECUTION_JOURNAL: sha256_file(
            root / "execution_journal.json"
        ),
        IdentityRole.RAW_RESPONSE_ARTIFACT: sha256_file(
            root / "response_received.json"
        ),
        IdentityRole.VERIFIED_OUTPUT_TEXT: response.output_hash,
        IdentityRole.AUTHOR_RESPONSE_PARSER_POLICY: parser_policy.policy_hash,
        IdentityRole.PARSED_AUTHOR_RESPONSE: parsed.parsed_response_hash,
        IdentityRole.RAW_AUTHOR_PROPOSAL: raw.proposal_hash,
        IdentityRole.NORMALIZATION_POLICY: (
            PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_hash
        ),
        IdentityRole.NORMALIZATION_AUDIT: audit.audit_hash,
        IdentityRole.NORMALIZED_AUTHOR_PROPOSAL: normalized.proposal_hash,
        IdentityRole.FINAL_UNIFIED_DIFF: diff.diff_hash,
        IdentityRole.FINAL_PATCH: patch.patch_hash,
    }
    for role, expected_value in expected_node_values.items():
        node = node_by_role.get(role)
        if node is None or node.value != expected_value:
            failures.append(f"identity node mismatch: {role.value}")
    try:
        require_derivation(
            typed_dag,
            node_by_role[IdentityRole.INFERENCE_REQUEST_ARTIFACT],
            node_by_role[IdentityRole.FINAL_PATCH],
        )
        require_derivation(
            typed_dag,
            node_by_role[IdentityRole.TRANSLATED_SNAPSHOT_COMMIT],
            node_by_role[IdentityRole.FINAL_PATCH],
        )
    except ValueError as error:
        failures.append(str(error))
    values = {
        "schema_version": "docspectra.author_transformation_replay.v1",
        "transformation_id": manifest.transformation_id,
        "manifest_hash": manifest.manifest_hash,
        "identity_dag_manifest_hash": manifest.identity_dag_manifest_hash,
        "request_artifact_hash": request.artifact_hash,
        "completed_journal_hash": sha256_file(root / "execution_journal.json"),
        "raw_response_artifact_hash": sha256_file(root / "response_received.json"),
        "output_text_hash": response.output_hash,
        "parsed_response_hash": parsed.parsed_response_hash,
        "raw_proposal_hash": raw.proposal_hash,
        "normalization_audit_hash": audit.audit_hash,
        "normalized_proposal_hash": normalized.proposal_hash,
        "final_diff_hash": diff.diff_hash,
        "final_patch_id": patch.patch_id,
        "final_patch_hash": patch.patch_hash,
        "unbound_edges": sorted(failures),
    }
    return AuthorTransformationReplaySummary(
        **values, summary_hash=sha256_json(values)
    )
