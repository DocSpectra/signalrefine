"""Central fail-closed allowlists for authoring and governance payloads."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docspectra_capstone.artifacts import sha256_json, stable_id
from docspectra_capstone.contracts.leakage import (
    AuthoringRole,
    RoleArtifactClass,
    RoleLeakagePolicyIdentity,
    RolePayloadValidationRecord,
)

# S051a (policy v7): the recorded nested shape of the docstyle payload content
# -- ``items`` under ``intervention.operands``, ``documentation_cross_reference``
# excerpt records under ``product_evidence``, the docstyle object under
# ``target_context.docstyle_object`` -- rides inside fields the v6 allowlists
# already carry; no new top-level field on any role class. The per-class
# forbidden-metadata scan and every v6 rule are unchanged.
ROLE_LEAKAGE_POLICY_VERSION = "role-leakage-policy-v8"
ROLE_LEAKAGE_VALIDATOR_VERSION = "recursive-role-allowlist-v2"


class RoleLeakageError(ValueError):
    """Raised before a disallowed or evaluation-bearing payload is consumed."""


# S050: the v2 payload fields shared by the three request classes; every
# nested value is scanned by ``_scan`` like any other field.
_V2_ROLE_FIELDS = (
    "refinement_policy", "target_context", "diagnostic_evidence", "product_evidence", "editorial_policy",
)
_FIELDS: dict[RoleArtifactClass, frozenset[str]] = {
    # S056 (E-EXP7, S054 [F-B1]): exactly what the candidate author may receive -- the resolved
    # reference span, the thread resolution, the style and the identities; no question field.
    RoleArtifactClass.EXP7_CANDIDATE_REQUEST: frozenset(
        {"reference_span", "resolution_text", "style_id", "checklist_sha256", "episode_id"}
    ),
    RoleArtifactClass.IMPROVEMENT_CANDIDATE: frozenset(
        {
            "candidate_id", "finding_ids", "finding_provenance", "corpus_id",
            "lane", "path", "target_id", "issue_type", "objective",
            "required_evidence", "priority", "selection_reason",
            "selection_policy_id", "selection_policy_content_hash", "status",
            "target_provenance", "finding_set_id", "selection_set_input_id",
            "all_target_ids", "all_target_binding_ids", "metadata",
        }
    ),
    RoleArtifactClass.FRONTIER_DIRECT_CANDIDATE: frozenset(
        {
            "schema_version", "candidate_id", "finding_ids", "corpus_id",
            "lane", "path", "target_id", "priority", "status",
            "direct_task_id", "scope_policy_id", "target_provenance", "metadata",
        }
    ),
    RoleArtifactClass.FRONTIER_DIRECT_REQUEST: frozenset(
        {
            "schema_version", "request_id", "task_id", "task_text",
            "source_identity", "corpus_id", "allowed_files",
            "style_constraints", "safety_constraints", "change_budget",
            "metadata",
        }
    ),
    RoleArtifactClass.RESEARCH_FINDING: frozenset(
        {
            "research_id", "candidate_id", "corpus_id", "schema_version",
            "research_mode", "outcome", "claims", "evidence_records",
            "evidence_ids", "confidence", "limitations", "sources_searched",
            "artifacts_read", "repository_commit", "researcher_policy_id",
            "researcher_policy_content_hash", "context_units_consumed",
            "context_unit_budget", "created_by", "created_at",
            "workflow_provenance", "metadata",
        }
    ),
    RoleArtifactClass.EVIDENCE_RECORD: frozenset(
        {
            "evidence_id", "source_type", "source_path", "repository_commit",
            "source_content_hash", "start_line", "end_line", "excerpt",
            "excerpt_hash", "claim_supported", "relation", "confidence",
            "research_id", "candidate_id", "metadata",
        }
    ),
    RoleArtifactClass.AUTHOR_REQUEST: frozenset(
        {
            "schema_version", "candidate_id", "corpus_id", "path", "issue_type",
            "objective", "required_evidence", "finding_ids", "research_id",
            "research_result", "research_claims", "evidence", "source_context",
            "workflow_provenance", "metadata",
            # S050 (v2): the prepared target, the routed evidence roles and
            # the corpus-structure product evidence (spec §5).
            *_V2_ROLE_FIELDS,
        }
    ),
    RoleArtifactClass.EDITOR_REQUEST: frozenset(
        {
            "schema_version", "round_number", "patch", "research_id",
            "research_result", "research_claims", "evidence", "source_context",
            "workflow_provenance", "metadata",
            # S027: the action beside the diff and the replaced body text.
            "patch_type", "replaced_text",
            # S050 (v2): diagnosis, intervention and the exact before/after.
            *_V2_ROLE_FIELDS, "diagnosis", "intervention", "before_after",
        }
    ),
    RoleArtifactClass.REVISION_REQUEST: frozenset(
        {
            "schema_version", "round_number", "patch", "editor_decision",
            "evidence", "source_context", "workflow_provenance", "metadata",
            *_V2_ROLE_FIELDS, "diagnosis", "intervention", "before_after",
        }
    ),
    RoleArtifactClass.PATCH_PROPOSAL: frozenset(
        {
            "patch_id", "candidate_id", "corpus_id", "author_id", "path",
            "patch_hash", "patch_revision_id", "prior_patch_id",
            "summary", "rationale", "unified_diff", "evidence_ids",
            "risk_level", "expected_effect", "created_at",
            "workflow_provenance", "metadata",
            # S027: the constructing action and its in-place edit target.
            "patch_type", "edit_target",
        }
    ),
    RoleArtifactClass.EDITOR_DECISION: frozenset(
        {
            "editor_decision_id", "patch_id", "editor_id", "round_number",
            "decision", "objections", "required_changes",
            "evidence_assessment", "risk_assessment", "created_at",
            "workflow_provenance", "metadata",
        }
    ),
    RoleArtifactClass.REVISION_RESPONSE: frozenset(
        {
            "revision_response_id", "patch_id", "editor_decision_id",
            "round_number", "response_type", "changes_made", "new_unified_diff",
            "response_rationale", "created_at", "workflow_provenance", "metadata",
        }
    ),
    RoleArtifactClass.NEGOTIATION_OUTCOME: frozenset(
        {
            "schema_version", "negotiation_id", "candidate_id", "research_id",
            "patch_id", "final_editor_decision_id", "status", "rounds_completed",
            "evidence_ids", "reason", "created_at", "workflow_provenance",
            "metadata",
        }
    ),
    RoleArtifactClass.LANE_REVISION_PLAN: frozenset(
        {
            "schema_version", "lane_revision_plan_id", "corpus_id", "mode",
            "lanes", "structural_condition", "lane_protocol_id",
            "lane_protocol_version", "lane_protocol_content_hash",
            "candidates_artifact_hash", "candidate_ids_processed",
            "candidate_ids_deferred_by_budget", "research_finding_ids",
            "patch_proposal_ids", "editor_decision_ids",
            "revision_response_ids", "negotiation_outcome_ids",
            "accepted_patch_ids", "rejected_patch_ids", "deferred_patch_ids",
            "summary", "created_at", "metadata",
        }
    ),
    RoleArtifactClass.MERGE_DECISION: frozenset(
        {
            "schema_version", "merge_decision_id", "corpus_id", "source_commit",
            "input_patch_ids", "priority_order", "resolutions",
            "merge_input_hash", "requires_human_review", "rationale",
            "created_at", "metadata",
        }
    ),
    RoleArtifactClass.SUPERVISOR_DECISION: frozenset(
        {
            "schema_version", "supervisor_decision_id", "patch_id", "patch_hash",
            "decision", "rationale", "merge_decision_id",
            "final_editor_decision_id", "negotiation_id", "research_ids",
            "evidence_ids", "source_commit", "budget_rank", "created_at",
            "metadata",
        }
    ),
    RoleArtifactClass.REVISION_PLAN: frozenset(
        {
            "schema_version", "revision_plan_id", "corpus_id", "source_commit",
            "candidate_branch", "merge_decision_id", "supervisor_decision_ids",
            "accepted_patch_ids", "deferred_patch_ids", "rejected_patch_ids",
            "escalated_patch_ids", "non_authorable_negotiation_ids",
            "max_approved_patches", "plan_hash", "summary", "created_at",
            "metadata",
        }
    ),
    RoleArtifactClass.PATCH_PROVENANCE: frozenset(
        {
            "schema_version", "provenance_id", "patch_id", "patch_hash",
            "candidate_id", "finding_ids", "research_ids", "evidence_ids",
            "evidence_hashes", "editor_decision_ids", "editor_decision_hashes",
            "merge_decision_id", "merge_decision_hash",
            "supervisor_decision_id", "supervisor_decision_hash",
            "source_commit", "source_file_hash", "target_files", "applied",
            "applied_commit", "provenance_hash", "created_at", "metadata",
        }
    ),
    RoleArtifactClass.CANDIDATE_BRANCH_MANIFEST: frozenset(
        {
            "schema_version", "run_id", "corpus_id", "source_commit",
            "source_identity_id", "source_identity_manifest_hash",
            "source_git_dag_manifest_hash", "prepared_baseline_commit",
            "prepared_baseline_tree", "candidate_parent_commit",
            "candidate_identity", "candidate_identity_dag",
            "candidate_identity_dag_manifest_hash",
            "upstream_source_commit", "upstream_source_tree",
            "translated_execution_commit", "translated_execution_tree",
            "candidate_parent_tree", "candidate_ref",
            "merge_decision_hash", "supervisor_decision_hashes",
            "application_receipts", "applied_patch_order",
            "application_receipt_chain_hash",
            "deterministic_commit_input_hash", "index_clean",
            "worktree_clean",
            "source_branch", "candidate_branch", "candidate_commit",
            "candidate_tree", "revision_plan_id", "revision_plan_hash",
            "applied_patch_ids", "condition_lanes", "manifest_hash",
            "created_at", "metadata",
        }
    ),
    RoleArtifactClass.MODEL_INVOCATION: frozenset(
        {
            "invocation_id", "session_id", "step_name", "agent_role",
            "model_provider", "model_name", "model_tier",
            "input_token_estimate", "output_token_count", "latency_ms", "status",
            "declared_model_identity_hash", "observed_model_identity_hash",
            "observed_model_digest",
            "created_at", "metadata",
        }
    ),
    RoleArtifactClass.AUDIT_EVENT: frozenset(
        {
            "audit_event_id", "session_id", "trace_id", "actor", "action",
            "resource", "result", "timestamp", "metadata",
        }
    ),
    RoleArtifactClass.TRACE_EVENT: frozenset(
        {
            "trace_event_id", "trace_id", "parent_span_id", "span_id", "name",
            "event_type", "started_at", "ended_at", "status", "attributes",
            "metadata",
        }
    ),
    RoleArtifactClass.EXCEPTION_RECORD: frozenset(
        {"exception_type", "message", "stage", "attempt", "metadata"}
    ),
    RoleArtifactClass.RETRY_RECORD: frozenset(
        {"stage", "attempt", "reason", "request", "metadata"}
    ),
}

# S051 (policy v6): ``priority`` (allowlisted on the candidate classes since
# v5) and the two control keys admitted in candidate ``metadata`` are
# selection fields; they never enter a model-facing payload. The scan below
# refuses them at any depth of ``metadata`` on the four model-facing classes.
_SELECTION_ONLY_METADATA_KEYS = frozenset({"priority", "control", "control_sample", "selection_control_rule"})
_FORBIDDEN_METADATA_KEYS_BY_CLASS: dict[RoleArtifactClass, frozenset[str]] = {
    RoleArtifactClass.AUTHOR_REQUEST: _SELECTION_ONLY_METADATA_KEYS,
    RoleArtifactClass.EDITOR_REQUEST: _SELECTION_ONLY_METADATA_KEYS,
    RoleArtifactClass.REVISION_REQUEST: _SELECTION_ONLY_METADATA_KEYS,
    RoleArtifactClass.RESEARCH_FINDING: _SELECTION_ONLY_METADATA_KEYS,
}
_ROLE_CLASSES: dict[AuthoringRole, frozenset[RoleArtifactClass]] = {
    AuthoringRole.EXP7_CANDIDATE_AUTHOR: frozenset({RoleArtifactClass.EXP7_CANDIDATE_REQUEST}),
    AuthoringRole.INVESTIGATOR: frozenset({RoleArtifactClass.IMPROVEMENT_CANDIDATE}),
    AuthoringRole.RESEARCHER: frozenset(
        {
            RoleArtifactClass.IMPROVEMENT_CANDIDATE,
            RoleArtifactClass.RESEARCH_FINDING,
            RoleArtifactClass.EVIDENCE_RECORD,
        }
    ),
    AuthoringRole.AUTHOR: frozenset(
        {
            RoleArtifactClass.AUTHOR_REQUEST,
            RoleArtifactClass.FRONTIER_DIRECT_REQUEST,
            RoleArtifactClass.REVISION_REQUEST,
            RoleArtifactClass.PATCH_PROPOSAL,
            RoleArtifactClass.REVISION_RESPONSE,
        }
    ),
    AuthoringRole.EDITOR: frozenset(
        {
            RoleArtifactClass.EDITOR_REQUEST,
            RoleArtifactClass.EDITOR_DECISION,
        }
    ),
    AuthoringRole.MERGE: frozenset(
        {
            RoleArtifactClass.LANE_REVISION_PLAN,
            RoleArtifactClass.IMPROVEMENT_CANDIDATE,
            RoleArtifactClass.FRONTIER_DIRECT_CANDIDATE,
            RoleArtifactClass.RESEARCH_FINDING,
            RoleArtifactClass.EVIDENCE_RECORD,
            RoleArtifactClass.PATCH_PROPOSAL,
            RoleArtifactClass.EDITOR_DECISION,
            RoleArtifactClass.NEGOTIATION_OUTCOME,
            RoleArtifactClass.MERGE_DECISION,
        }
    ),
    AuthoringRole.SUPERVISOR: frozenset(
        {
            RoleArtifactClass.MERGE_DECISION,
            RoleArtifactClass.RESEARCH_FINDING,
            RoleArtifactClass.EVIDENCE_RECORD,
            RoleArtifactClass.PATCH_PROPOSAL,
            RoleArtifactClass.EDITOR_DECISION,
            RoleArtifactClass.NEGOTIATION_OUTCOME,
            RoleArtifactClass.SUPERVISOR_DECISION,
            RoleArtifactClass.REVISION_PLAN,
            RoleArtifactClass.PATCH_PROVENANCE,
            RoleArtifactClass.CANDIDATE_BRANCH_MANIFEST,
        }
    ),
    AuthoringRole.LOGGING: frozenset(
        {
            RoleArtifactClass.MODEL_INVOCATION,
            RoleArtifactClass.AUDIT_EVENT,
            RoleArtifactClass.TRACE_EVENT,
            RoleArtifactClass.EXCEPTION_RECORD,
            RoleArtifactClass.RETRY_RECORD,
        }
    ),
    AuthoringRole.MODEL_ADAPTER: frozenset(
        {
            RoleArtifactClass.AUTHOR_REQUEST,
            RoleArtifactClass.FRONTIER_DIRECT_REQUEST,
            RoleArtifactClass.EDITOR_REQUEST,
            RoleArtifactClass.REVISION_REQUEST,
            RoleArtifactClass.PATCH_PROPOSAL,
            RoleArtifactClass.EDITOR_DECISION,
            RoleArtifactClass.REVISION_RESPONSE,
        }
    ),
}

_FORBIDDEN_FIELD_PARTS = frozenset(
    {
        "audit_label", "evaluation_label", "evaluation_outcome", "gold_answer",
        "assessor", "calibration_artifact", "evidence_requirement",
        "held_out", "heldout", "query_id", "query_text", "question_id",
        "judgment", "lineage_class", "qrel", "question_text",
        "requirement_binding", "retrieval_result", "retrieval_score",
        "retrieved_context", "review_packet", "review_pool", "support_lineage",
        "support_mapping", "support_membership",
    }
)
_FORBIDDEN_VALUE_PARTS = frozenset(
    {
        "audit_label_canary", "evidence_requirement", "gold_answer_canary",
        "held_out", "heldout_canary", "heldout_query", "judgment_artifact",
        "qrels", "retrieval_score", "retrieved_context", "review_packet",
        "support_lineage", "support_mapping", "support_membership",
    }
)
_EVALUATOR_ONLY_NAMES = frozenset(
    {
        "held_out_support_records.jsonl", "sealed_evaluation_manifest.json",
        "evaluation_isolation_record.json", "partition_assignments.jsonl",
        "support_groups.jsonl", "access_policy.json", "evidence_requirements.v1.json",
        "requirement_bindings.v1.json", "support_lineage.v1.json",
        "review_packet.v1.json", "judgment_artifact.v1.json",
        # S056: a mined episode set's question and answer files never enter authoring traversal.
        "answers.jsonl", "questions.jsonl",
    }
)


def _normalized(value: str) -> str:
    expanded = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)
    return re.sub(r"[^a-z0-9]+", "_", expanded.casefold()).strip("_")


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _scan(value: Any, *, location: str, depth: int = 0) -> None:
    if depth > 64:
        raise RoleLeakageError(f"payload nesting exceeds validator bound at {location}")
    value = _plain(value)
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = _normalized(str(key))
            if any(part in normalized for part in _FORBIDDEN_FIELD_PARTS):
                raise RoleLeakageError(
                    f"forbidden evaluation-bearing field at {location}: {key}"
                )
            _scan(nested, location=f"{location}.{key}", depth=depth + 1)
        return
    if isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _scan(nested, location=f"{location}[{index}]", depth=depth + 1)
        return
    if not isinstance(value, str):
        return
    normalized = _normalized(value)
    if any(
        re.search(rf"(?:^|[^a-z0-9]){re.escape(part)}\s*[:=]", value.casefold())
        for part in _FORBIDDEN_FIELD_PARTS
    ):
        raise RoleLeakageError(f"forbidden evaluation-bearing value at {location}")
    if any(part in normalized for part in _FORBIDDEN_VALUE_PARTS):
        raise RoleLeakageError(f"forbidden evaluation-bearing value at {location}")
    stripped = value.strip()
    if stripped[:1] in {"{", "[", '"'} and len(stripped) <= 1_000_000:
        try:
            decoded = json.loads(stripped)
        except (json.JSONDecodeError, RecursionError):
            return
        if decoded != value:
            _scan(decoded, location=f"{location}<serialized>", depth=depth + 1)


def _scan_metadata_keys(value: Any, *, forbidden: frozenset[str], location: str, depth: int = 0) -> None:
    """S051: refuse a selection-only key at any depth of a model-facing payload's ``metadata``."""
    if depth > 64:
        raise RoleLeakageError(f"payload nesting exceeds validator bound at {location}")
    value = _plain(value)
    if isinstance(value, dict):
        for key, nested in value.items():
            if _normalized(str(key)) in forbidden:
                raise RoleLeakageError(f"selection-only field in model-facing metadata at {location}: {key}")
            _scan_metadata_keys(nested, forbidden=forbidden, location=f"{location}.{key}", depth=depth + 1)
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _scan_metadata_keys(nested, forbidden=forbidden, location=f"{location}[{index}]", depth=depth + 1)


def _policy_payload() -> dict[str, Any]:
    return {
        "policy_version": ROLE_LEAKAGE_POLICY_VERSION,
        "validator_version": ROLE_LEAKAGE_VALIDATOR_VERSION,
        "forbidden_metadata_keys_by_class": {
            artifact.value: sorted(keys)
            for artifact, keys in sorted(_FORBIDDEN_METADATA_KEYS_BY_CLASS.items(), key=lambda item: item[0].value)
        },
        "role_artifact_allowlists": {
            role.value: sorted(item.value for item in classes)
            for role, classes in sorted(_ROLE_CLASSES.items(), key=lambda item: item[0].value)
        },
        "artifact_field_allowlists": {
            artifact.value: sorted(fields)
            for artifact, fields in sorted(_FIELDS.items(), key=lambda item: item[0].value)
        },
        "forbidden_field_parts": sorted(_FORBIDDEN_FIELD_PARTS),
        "forbidden_value_parts": sorted(_FORBIDDEN_VALUE_PARTS),
        "evaluator_only_names": sorted(_EVALUATOR_ONLY_NAMES),
    }


def default_policy_identity() -> RoleLeakagePolicyIdentity:
    payload = _policy_payload()
    content_hash = sha256_json(payload)
    return RoleLeakagePolicyIdentity(
        policy_id=stable_id(
            "role_leakage_policy",
            {"policy_version": ROLE_LEAKAGE_POLICY_VERSION, "content_hash": content_hash},
        ),
        policy_version=ROLE_LEAKAGE_POLICY_VERSION,
        validator_version=ROLE_LEAKAGE_VALIDATOR_VERSION,
        content_hash=content_hash,
        roles=sorted(_ROLE_CLASSES, key=lambda item: item.value),
        artifact_classes=sorted(_FIELDS, key=lambda item: item.value),
    )


def validate_role_artifact(
    role: AuthoringRole | str,
    artifact_class: RoleArtifactClass | str,
    payload: Any,
    *,
    location: str | None = None,
    validated_at: datetime | None = None,
) -> RolePayloadValidationRecord:
    """Validate an exact role/class allowlist before consumption or persistence."""

    try:
        selected_role = role if isinstance(role, AuthoringRole) else AuthoringRole(role)
        selected_class = (
            artifact_class
            if isinstance(artifact_class, RoleArtifactClass)
            else RoleArtifactClass(artifact_class)
        )
    except ValueError as error:
        raise RoleLeakageError(f"unknown role or artifact class: {error}") from error
    if selected_class not in _ROLE_CLASSES[selected_role]:
        raise RoleLeakageError(
            f"artifact class {selected_class.value} is not allowlisted for "
            f"{selected_role.value}"
        )
    plain = _plain(payload)
    records = plain if isinstance(plain, list) else [plain]
    allowed_fields = _FIELDS[selected_class]
    for index, record in enumerate(records):
        record = _plain(record)
        record_location = location or f"{selected_role.value}.{selected_class.value}"
        if len(records) > 1:
            record_location += f"[{index}]"
        if not isinstance(record, dict):
            raise RoleLeakageError(
                f"{selected_class.value} must serialize to a mapping at {record_location}"
            )
        unknown = sorted(set(map(str, record)) - allowed_fields)
        if unknown:
            raise RoleLeakageError(
                f"non-allowlisted fields at {record_location}: {', '.join(unknown)}"
            )
        scan_record = record
        if selected_class is RoleArtifactClass.FRONTIER_DIRECT_REQUEST:
            from docspectra_capstone.contracts.frontier_direct import (
                FRONTIER_DIRECT_TASK_TEXT,
            )

            if record.get("task_text") != FRONTIER_DIRECT_TASK_TEXT:
                raise RoleLeakageError(
                    f"frontier direct task text changed at {record_location}"
                )
            scan_record = {
                key: value for key, value in record.items() if key != "task_text"
            }
        _scan(scan_record, location=record_location)
        forbidden_metadata = _FORBIDDEN_METADATA_KEYS_BY_CLASS.get(selected_class)
        if forbidden_metadata and "metadata" in record:
            _scan_metadata_keys(record["metadata"], forbidden=forbidden_metadata,
                                location=f"{record_location}.metadata")
    identity = default_policy_identity()
    payload_hash = sha256_json(plain)
    timestamp = validated_at or datetime.now(UTC).replace(microsecond=0)
    return RolePayloadValidationRecord(
        validation_id=stable_id(
            "role_payload_validation",
            {
                "policy_id": identity.policy_id,
                "role": selected_role.value,
                "artifact_class": selected_class.value,
                "payload_hash": payload_hash,
            },
        ),
        policy_id=identity.policy_id,
        policy_version=identity.policy_version,
        validator_version=identity.validator_version,
        role=selected_role,
        artifact_class=selected_class,
        payload_hash=payload_hash,
        status="passed",
        validated_at=timestamp,
    )


def validate_no_evaluation_leakage(value: Any, *, location: str) -> None:
    """Apply recursive canary rejection to a composite authoring artifact."""

    _scan(value, location=location)


def validate_authoring_role_payload(
    role: AuthoringRole | str,
    value: Any,
    *,
    location: str | None = None,
) -> None:
    """Reject evaluator-only fields for every declared authoring/governance role."""

    try:
        selected_role = role if isinstance(role, AuthoringRole) else AuthoringRole(role)
    except ValueError as error:
        raise RoleLeakageError(f"unknown authoring role: {error}") from error
    _scan(value, location=location or selected_role.value)


def validate_authoring_artifact_path(
    path: str | Path,
    *,
    authoring_root: str | Path,
) -> Path:
    """Reject traversal and evaluator-only artifact names without opening them."""

    root = Path(authoring_root).resolve()
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise RoleLeakageError("authoring artifact path escapes authoring root") from error
    if any(part.casefold() in _EVALUATOR_ONLY_NAMES for part in relative.parts):
        raise RoleLeakageError("evaluator-only artifact is prohibited from authoring traversal")
    return resolved
