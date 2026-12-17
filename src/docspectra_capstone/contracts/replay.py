"""Strict raw-artifact replay and aggregation contracts."""

from __future__ import annotations

import hashlib
import json

from pydantic import Field, model_validator

from .base import ContractModel


class ReplayFailure(ContractModel):
    artifact_root: str
    stage: str
    reason: str
    terminal_status: str


class RawReplaySummary(ContractModel):
    schema_version: str = "docspectra.raw_replay_summary.v2"
    source_roots: list[str]
    source_artifact_hashes: dict[str, str]
    block_statuses: dict[str, str]
    request_counts: dict[str, int]
    proposal_outcomes: dict[str, int]
    candidate_statuses: dict[str, int]
    evaluation_statuses: dict[str, int]
    budget_statuses: dict[str, int]
    normalization_counts: dict[str, int]
    observed_model_identity_hashes: dict[str, int]
    token_totals: dict[str, int]
    model_runtime_seconds: float = Field(ge=0.0)
    author_model_runtime_seconds: float = Field(ge=0.0)
    failures: list[ReplayFailure]
    incomplete_blocks: list[str]
    resume_decisions: dict[str, int]
    aggregation: dict[str, int]
    canonical_replay_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    operational_audit_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    summary_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_summary(self) -> "RawReplaySummary":
        if self.source_roots != sorted(set(self.source_roots)):
            raise ValueError("source_roots must be sorted and unique")
        if self.incomplete_blocks != sorted(set(self.incomplete_blocks)):
            raise ValueError("incomplete_blocks must be sorted and unique")
        if any(value < 0 for value in self.model_dump().get("request_counts", {}).values()):
            raise ValueError("request counts must be non-negative")
        payload = self.model_dump(
            mode="json",
            exclude={
                "canonical_replay_hash",
                "operational_audit_hash",
                "summary_hash",
                "metadata",
            },
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.summary_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("raw replay summary_hash does not match")
        if self.schema_version == "docspectra.raw_replay_summary.v2":
            if (
                self.canonical_replay_hash is None
                or self.operational_audit_hash is None
            ):
                raise ValueError("v2 raw replay requires canonical and audit hashes")
            canonical_payload = raw_replay_canonical_payload(self)
            if self.canonical_replay_hash != _hash(canonical_payload):
                raise ValueError("canonical replay hash does not match")
            operational_payload = raw_replay_operational_payload(self)
            if self.operational_audit_hash != _hash(operational_payload):
                raise ValueError("raw replay operational audit hash does not match")
        elif (
            self.canonical_replay_hash is not None
            or self.operational_audit_hash is not None
        ):
            raise ValueError("legacy raw replay cannot carry v2 identity roles")
        return self


def _hash(value: object) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def raw_replay_canonical_payload(summary: RawReplaySummary) -> dict:
    """Return typed scientific/content replay facts only."""

    return {
        "schema_version": "docspectra.canonical_raw_replay.v1",
        "block_statuses": summary.block_statuses,
        "request_counts": summary.request_counts,
        "proposal_outcomes": summary.proposal_outcomes,
        "candidate_statuses": summary.candidate_statuses,
        "evaluation_statuses": summary.evaluation_statuses,
        "budget_statuses": summary.budget_statuses,
        "normalization_counts": summary.normalization_counts,
        "token_totals": summary.token_totals,
        "model_runtime_seconds": summary.model_runtime_seconds,
        "author_model_runtime_seconds": summary.author_model_runtime_seconds,
        "failures": [
            {
                "stage": item.stage,
                "reason": item.reason,
                "terminal_status": item.terminal_status,
            }
            for item in summary.failures
        ],
        "incomplete_blocks": summary.incomplete_blocks,
        "resume_decisions": summary.resume_decisions,
        "aggregation": summary.aggregation,
    }


def raw_replay_operational_payload(summary: RawReplaySummary) -> dict:
    """Return exact raw producer observations linked to the raw self-hash."""

    return {
        "schema_version": "docspectra.raw_replay_operational_audit.v1",
        "source_roots": summary.source_roots,
        "source_artifact_hashes": summary.source_artifact_hashes,
        "observed_model_identity_hashes": (
            summary.observed_model_identity_hashes
        ),
        "failure_artifact_roots": [
            item.artifact_root for item in summary.failures
        ],
        "raw_summary_hash": summary.summary_hash,
    }


class PreS019dProposalReplay(ContractModel):
    schema_version: str = "docspectra.pre_s019d_proposal_replay.v1"
    seed: int
    request_id: str
    candidate_id: str
    patch_id: str
    path: str
    raw_response_artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_model_response_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalized_proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalized_diff_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalization_audit_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    affected_line_count: int = Field(ge=0)
    removed_space_count: int = Field(ge=0)
    removed_tab_count: int = Field(ge=0)
    markdown_hard_break_line_count: int = Field(ge=0)
    observed_model_identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_model_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    observed_pre_record_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_post_record_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    identity_admitted: bool
    git_apply_check_admitted: bool
    admission_detail: str
    replay_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_replay_hash(self) -> "PreS019dProposalReplay":
        payload = self.model_dump(
            mode="json",
            exclude={"replay_hash", "metadata"},
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.replay_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("proposal replay_hash does not match")
        return self


class PreS019dReplaySummary(ContractModel):
    schema_version: str = "docspectra.pre_s019d_replay_summary.v1"
    policy_id: str
    policy_version: str
    policy_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_label: str
    seed_count: int = Field(ge=0)
    proposal_count: int = Field(ge=0)
    normalization_counts: dict[str, int]
    admission_outcomes: dict[str, int]
    no_model_calls: bool
    scientific_effects_constructed: bool
    proposals: list[PreS019dProposalReplay]
    summary_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_replay_summary(self) -> "PreS019dReplaySummary":
        if self.proposal_count != len(self.proposals):
            raise ValueError("proposal_count does not match proposals")
        if self.seed_count != len({item.seed for item in self.proposals}):
            raise ValueError("seed_count does not match proposals")
        if not self.no_model_calls or self.scientific_effects_constructed:
            raise ValueError("PRE-S019d replay must remain engineering-only")
        if self.proposals != sorted(
            self.proposals,
            key=lambda item: (item.seed, item.candidate_id, item.request_id),
        ):
            raise ValueError("replay proposals must use deterministic order")
        payload = self.model_dump(
            mode="json",
            exclude={"summary_hash", "metadata"},
        )
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        if self.summary_hash != hashlib.sha256(encoded).hexdigest():
            raise ValueError("PRE-S019d replay summary_hash does not match")
        return self
