"""Deterministic post-selection normalization for model-authored patch lines."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from docspectra_capstone.artifacts import sha256_json, stable_id
from docspectra_capstone.contracts.authoring import (
    PatchWhitespaceNormalizationAudit,
    PatchWhitespaceNormalizationPolicy,
)


def _self_hash(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_POLICY_PAYLOAD: dict[str, object] = {
    "schema_version": "docspectra.patch_whitespace_normalization_policy.v1",
    "policy_id": "model-added-trailing-horizontal-whitespace-v1",
    "policy_version": "1.0.0",
    "removed_code_points": ["U+0009", "U+0020"],
    "scope": (
        "selected model-authored added/replacement logical lines after proposal "
        "selection and before unified-diff construction/application"
    ),
    "markdown_hard_break_limitation": True,
}
PATCH_WHITESPACE_NORMALIZATION_POLICY = PatchWhitespaceNormalizationPolicy(
    **_POLICY_PAYLOAD,
    policy_hash=_self_hash(_POLICY_PAYLOAD),
)


@dataclass(frozen=True)
class NormalizedModelAddition:
    normalized_text: str
    policy_id: str
    policy_version: str
    policy_hash: str
    affected_line_count: int
    removed_space_count: int
    removed_tab_count: int
    markdown_hard_break_line_count: int


def _split_ending(logical_line: str) -> tuple[str, str]:
    if logical_line.endswith("\r\n"):
        return logical_line[:-2], "\r\n"
    if logical_line.endswith(("\n", "\r")):
        return logical_line[:-1], logical_line[-1]
    return logical_line, ""


def normalize_model_authored_addition(value: str) -> NormalizedModelAddition:
    """Remove only terminal spaces/tabs while preserving every line ending."""

    normalized: list[str] = []
    affected = 0
    spaces = 0
    tabs = 0
    markdown_hard_breaks = 0
    for logical_line in value.splitlines(keepends=True):
        body, ending = _split_ending(logical_line)
        stripped = body.rstrip(" \t")
        suffix = body[len(stripped) :]
        if suffix:
            affected += 1
            spaces += suffix.count(" ")
            tabs += suffix.count("\t")
            if suffix.count(" ") >= 2:
                markdown_hard_breaks += 1
        normalized.append(stripped + ending)
    return NormalizedModelAddition(
        normalized_text="".join(normalized),
        policy_id=PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_id,
        policy_version=PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_version,
        policy_hash=PATCH_WHITESPACE_NORMALIZATION_POLICY.policy_hash,
        affected_line_count=affected,
        removed_space_count=spaces,
        removed_tab_count=tabs,
        markdown_hard_break_line_count=markdown_hard_breaks,
    )


def build_patch_whitespace_audit(
    *,
    candidate_id: str,
    patch_id: str,
    path: str,
    raw_model_response_hash: str,
    raw_addition: str,
    normalized_addition: NormalizedModelAddition,
    unified_diff: str,
    raw_proposal_hash: str | None = None,
    normalized_proposal_hash: str | None = None,
    observed_model_identity_hash: str,
    observed_model_identity_pre_record_hash: str,
    observed_model_identity_post_record_hash: str,
) -> PatchWhitespaceNormalizationAudit:
    values: dict[str, object] = {
        "schema_version": "docspectra.patch_whitespace_normalization_audit.v1",
        "normalization_id": stable_id(
            "patch_whitespace_normalization",
            {
                "candidate_id": candidate_id,
                "patch_id": patch_id,
                "policy_hash": normalized_addition.policy_hash,
            },
        ),
        "policy_id": normalized_addition.policy_id,
        "policy_version": normalized_addition.policy_version,
        "policy_hash": normalized_addition.policy_hash,
        "candidate_id": candidate_id,
        "patch_id": patch_id,
        "path": path,
        "raw_model_response_hash": raw_model_response_hash,
        "raw_proposal_hash": raw_proposal_hash
        or sha256_json({"addition": raw_addition}),
        "normalized_proposal_hash": normalized_proposal_hash
        or sha256_json({"addition": normalized_addition.normalized_text}),
        "normalized_diff_hash": hashlib.sha256(
            unified_diff.encode("utf-8")
        ).hexdigest(),
        "observed_model_identity_hash": observed_model_identity_hash,
        "observed_model_identity_pre_record_hash": (
            observed_model_identity_pre_record_hash
        ),
        "observed_model_identity_post_record_hash": (
            observed_model_identity_post_record_hash
        ),
        "affected_line_count": normalized_addition.affected_line_count,
        "removed_space_count": normalized_addition.removed_space_count,
        "removed_tab_count": normalized_addition.removed_tab_count,
        "markdown_hard_break_line_count": (
            normalized_addition.markdown_hard_break_line_count
        ),
    }
    return PatchWhitespaceNormalizationAudit(
        **values,
        audit_hash=_self_hash(values),
    )
