"""Matched, finding-free Frontier Direct authoring and artifact production."""

from __future__ import annotations

import hashlib
import json
import subprocess
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Protocol

import yaml
from pydantic import ValidationError

from docspectra_capstone.artifacts import (
    finalize_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_id,
    write_json,
    write_jsonl,
)
from docspectra_capstone.representation import (
    load_portable_yaml,
    sha256_portable_file,
)
from docspectra_capstone.authoring import (
    DeterministicAuthorEditor,
    load_authoring_policy,
)
from docspectra_capstone.authoring.edit_constructor import (
    EditTargetError,
    build_edit_diff,
    replaced_body_text,
)
from docspectra_capstone.authoring.engine import (
    _modified_line_count,
    _safe_source,
)
from docspectra_capstone.patch_normalization import normalize_model_authored_addition
from docspectra_capstone.contracts import (
    AuditEvent,
    DirectWorkflowProvenance,
    DocNode,
    EditorDecision,
    EditorRolePayload,
    EvidenceCitation,
    EvidenceRecord,
    ExperimentManifest,
    FrontierDirectAuthorRequest,
    FrontierDirectRawAuthorResponse,
    FrontierDirectAuthorResponse,
    FrontierDirectBudget,
    FrontierDirectCandidate,
    FrontierDirectConfigSource,
    FrontierDirectEvidenceDocument,
    FrontierDirectMatchProfile,
    FrontierDirectMatchRecord,
    FrontierDirectPatchDraft,
    FrontierDirectPolicyIdentity,
    FrontierDirectResponseAdmission,
    FrontierDirectScopePath,
    FrontierDirectScopeRecord,
    ACTION_SPACES,
    APPEND_ONLY_ACTION_SPACE,
    PatchType,
    frontier_direct_output_schema,
    LaneRevisionPlan,
    ModelInvocation,
    NegotiationOutcome,
    PatchProposal,
    ResearchFinding,
    RunStatus,
    TargetPathProvenance,
    TraceEvent,
)
from docspectra_capstone.contracts.authoring import NegotiationStatus
from docspectra_capstone.contracts.core import (
    CandidateStatus,
    EditorDecisionType,
    EvidenceRelation,
    EvidenceSourceType,
    NodeType,
    ResearchMode,
    ResearchOutcome,
    TargetScope,
    TargetType,
)
from docspectra_capstone.contracts.execution import (
    DataClassification,
    InferenceBackendId,
    InferenceRequest,
    ModelPolicyConfig,
    PersonalHybridProfileConfig,
)
from docspectra_capstone.contracts.lanes import LaneMode
from docspectra_capstone.execution import run_personal_inference
from docspectra_capstone.lanes import load_lane_protocol
from docspectra_capstone.leakage import (
    RoleLeakageError,
    default_policy_identity,
    validate_no_evaluation_leakage,
    validate_role_artifact,
)
from docspectra_capstone.observability import load_budget_policy
from docspectra_capstone.selection import load_selection_policy


class FrontierDirectError(RuntimeError):
    """Raised before a non-conformant direct request or patch can proceed."""


class FrontierDirectAdapter(Protocol):
    def author(
        self,
        request: FrontierDirectAuthorRequest,
        *,
        inference_result: Any,
    ) -> "FrontierDirectAdapterResponse": ...


@dataclass(frozen=True)
class FrontierDirectAdapterResponse:
    """An adapter's parsed payload paired with its exact response bytes."""

    payload: FrontierDirectRawAuthorResponse
    raw_bytes: bytes


class DeterministicFrontierDirectAdapter:
    """Canonical no-network patch-producing adapter for conformance tests."""

    def author(
        self,
        request: FrontierDirectAuthorRequest,
        *,
        inference_result: Any,
    ) -> FrontierDirectAdapterResponse:
        document = request.allowed_files[0]
        addition = (
            "> Documentation note: Follow the documented steps and examples on "
            "this page in their stated order.\n"
        )
        payload = FrontierDirectRawAuthorResponse(
            schema_version="docspectra.frontier_direct_author_response.v1",
            request_id=request.request_id,
            patches=[
                FrontierDirectPatchDraft(
                    path=document.path,
                    addition=addition,
                    summary="Add bounded reading-order guidance.",
                    rationale=(
                        "The supplied page is procedural repository evidence; the "
                        "note clarifies how to consume its existing steps without "
                        "adding behavior."
                    ),
                )
            ],
        )
        raw_bytes = json.dumps(
            payload.model_dump(mode="json", exclude={"metadata"}),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return FrontierDirectAdapterResponse(payload=payload, raw_bytes=raw_bytes)


class StructuredInferenceFrontierDirectAdapter:
    """Parse a provider response that follows the direct patch-draft schema."""

    def author(
        self,
        request: FrontierDirectAuthorRequest,
        *,
        inference_result: Any,
    ) -> FrontierDirectAdapterResponse:
        try:
            raw_bytes = inference_result.response.output_text.encode("utf-8")
            payload = json.loads(inference_result.response.output_text)
            payload["schema_version"] = (
                "docspectra.frontier_direct_author_response.v1"
            )
            payload["request_id"] = request.request_id
            return FrontierDirectAdapterResponse(
                payload=FrontierDirectRawAuthorResponse.model_validate(
                    payload, strict=False
                ),
                raw_bytes=raw_bytes,
            )
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise FrontierDirectError(
                f"frontier direct response is invalid: {error}"
            ) from error


@dataclass(frozen=True)
class LoadedFrontierDirectPolicy:
    source: FrontierDirectConfigSource
    identity: FrontierDirectPolicyIdentity
    path: Path


@dataclass(frozen=True)
class FrontierDirectResult:
    policy: FrontierDirectPolicyIdentity
    match: FrontierDirectMatchRecord
    scope: FrontierDirectScopeRecord
    request: FrontierDirectAuthorRequest
    response: FrontierDirectAuthorResponse
    admission: FrontierDirectResponseAdmission
    candidates: list[FrontierDirectCandidate]
    patches: list[PatchProposal]
    output_dir: Path
    rules_dir: Path
    selection_dir: Path
    lane_dir: Path


_RESPONSE_CANONICALIZATION_POLICY_ID = (
    "frontier-direct-response-canonicalization-v1"
)
_RESPONSE_CANONICALIZATION_POLICY_HASH = sha256_json(
    {
        "policy_id": _RESPONSE_CANONICALIZATION_POLICY_ID,
        "path_namespace": "unicode_nfc_posix_relative_exact_allowed_v1",
        "distinct_path_semantics": "set",
        "canonical_serialization": "normalized_lexical_path",
        "duplicate_disposition": "reject_without_merge",
    }
)


def _admission_record(
    *,
    request_id: str,
    verdict: str,
    reason: str,
    raw_response_sha256: str,
    raw_paths: list[str],
    canonical_paths: list[str],
    canonical_response_hash: str | None,
) -> FrontierDirectResponseAdmission:
    payload = {
        "schema_version": "docspectra.frontier_direct_response_admission.v1",
        "policy_id": _RESPONSE_CANONICALIZATION_POLICY_ID,
        "policy_hash": _RESPONSE_CANONICALIZATION_POLICY_HASH,
        "request_id": request_id,
        "verdict": verdict,
        "reason": reason,
        "raw_response_sha256": raw_response_sha256,
        "raw_paths": raw_paths,
        "canonical_paths": canonical_paths,
        "canonical_response_hash": canonical_response_hash,
    }
    return FrontierDirectResponseAdmission(
        **payload, manifest_hash=sha256_json(payload)
    )


def _canonicalize_response(
    *,
    request: FrontierDirectAuthorRequest,
    adapter_response: FrontierDirectAdapterResponse,
    model_call_dir: Path,
) -> tuple[FrontierDirectAuthorResponse, FrontierDirectResponseAdmission]:
    """Admit one raw response before any candidate identity is constructed."""

    model_call_dir.mkdir(parents=True, exist_ok=True)
    raw_path = model_call_dir / "frontier_direct_raw_author_response.bin"
    raw_path.write_bytes(adapter_response.raw_bytes)
    raw_hash = hashlib.sha256(adapter_response.raw_bytes).hexdigest()
    raw_paths = [item.path for item in adapter_response.payload.patches]

    reason: str | None = None
    normalized: list[str] = []
    if adapter_response.payload.request_id != request.request_id:
        reason = "direct response request identity mismatch"
    elif len(raw_paths) > request.change_budget.max_approved_patches:
        reason = "direct response exceeds matched patch budget"
    for path in raw_paths:
        if reason is not None:
            break
        pure = PurePosixPath(path)
        if path != unicodedata.normalize("NFC", path):
            reason = f"direct response path is not Unicode NFC: {path}"
            break
        if (
            not path
            or "\\" in path
            or pure.is_absolute()
            or PureWindowsPath(path).is_absolute()
            or path != pure.as_posix()
            or any(part in {"", ".", ".."} for part in pure.parts)
        ):
            reason = f"direct response path is not normalized POSIX: {path}"
            break
        normalized.append(path)

    if reason is None and len(normalized) != len(set(normalized)):
        reason = "direct response contains duplicate normalized paths"
    if reason is None and len({path.casefold() for path in normalized}) != len(
        normalized
    ):
        reason = "direct response contains case-alias path collision"

    allowed = [item.path for item in request.allowed_files]
    allowed_casefold = {path.casefold(): path for path in allowed}
    if reason is None:
        aliases = sorted(
            path
            for path in normalized
            if path not in allowed and path.casefold() in allowed_casefold
        )
        if aliases:
            reason = "direct response contains a case alias: " + ", ".join(aliases)
    if reason is None:
        outside = sorted(set(normalized) - set(allowed))
        if outside:
            reason = (
                "direct response targets paths outside its supplied evidence: "
                + ", ".join(outside)
            )

    if reason is not None:
        admission = _admission_record(
            request_id=request.request_id,
            verdict="rejected",
            reason=reason,
            raw_response_sha256=raw_hash,
            raw_paths=raw_paths,
            canonical_paths=[],
            canonical_response_hash=None,
        )
        write_json(
            model_call_dir / "frontier_direct_response_admission.json",
            admission,
        )
        raise FrontierDirectError(
            f"{reason}; admission_manifest_hash={admission.manifest_hash}"
        )

    response = FrontierDirectAuthorResponse(
        schema_version="docspectra.frontier_direct_author_response.v1",
        request_id=adapter_response.payload.request_id,
        patches=sorted(adapter_response.payload.patches, key=lambda item: item.path),
    )
    admission = _admission_record(
        request_id=request.request_id,
        verdict="accepted",
        reason=(
            "zero or more distinct allowed paths admitted in canonical lexical order"
        ),
        raw_response_sha256=raw_hash,
        raw_paths=raw_paths,
        canonical_paths=[item.path for item in response.patches],
        canonical_response_hash=sha256_json(response),
    )
    write_json(
        model_call_dir / "frontier_direct_response_admission.json",
        admission,
    )
    return response, admission


def load_frontier_direct_policy(
    path: str | Path,
) -> LoadedFrontierDirectPolicy:
    config_path = Path(path).resolve()
    try:
        payload = load_portable_yaml(config_path)
        source = FrontierDirectConfigSource.model_validate(payload, strict=False)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as error:
        raise FrontierDirectError(
            f"invalid frontier direct configuration: {error}"
        ) from error
    config_hash = sha256_json(source)
    task_hash = sha256_json(
        {"task_id": source.task_id, "task_text": source.task_text}
    )
    scope_hash = sha256_json(
        {
            "scope_policy_id": source.scope_policy_id,
            "ranking_fields": source.ranking_fields,
            "rank_algorithm": source.rank_algorithm,
            "presentation_order": source.presentation_order,
            "author_request_count": source.author_request_count,
        }
    )
    return LoadedFrontierDirectPolicy(
        source=source,
        identity=FrontierDirectPolicyIdentity(
            schema_version="docspectra.frontier_direct_policy_identity.v1",
            task_id=source.task_id,
            task_hash=task_hash,
            scope_policy_id=source.scope_policy_id,
            scope_policy_hash=scope_hash,
            config_hash=config_hash,
            matching_reference_condition="combined",
        ),
        path=config_path,
    )


def _git_bytes(repo: Path, *arguments: str) -> bytes:
    completed = subprocess.run(
        [verification_git_executable(), "-C", str(repo), *arguments],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode:
        raise FrontierDirectError(
            completed.stderr.decode("utf-8", errors="replace").strip()
            or f"git {' '.join(arguments)} failed"
        )
    return completed.stdout


def _git_text(repo: Path, *arguments: str) -> str:
    return _git_bytes(repo, *arguments).decode("utf-8").strip()


def _eligible_markdown(repo: Path) -> dict[str, tuple[str, str]]:
    if _git_text(repo, "status", "--porcelain"):
        raise FrontierDirectError("frontier direct source repository must be clean")
    raw = _git_bytes(repo, "ls-files", "-s", "-z")
    result: dict[str, tuple[str, str]] = {}
    for record in raw.split(b"\0"):
        if not record:
            continue
        prefix, encoded_path = record.split(b"\t", 1)
        mode, blob_id, stage = prefix.decode("ascii").split(" ")
        try:
            path = encoded_path.decode("utf-8")
        except UnicodeDecodeError as error:
            raise FrontierDirectError(
                "tracked Frontier Direct path is not valid UTF-8"
            ) from error
        pure = PurePosixPath(path)
        if (
            stage != "0"
            or mode not in {"100644", "100755"}
            or pure.is_absolute()
            or path != pure.as_posix()
            or ".." in pure.parts
            or pure.suffix.casefold() not in {".md", ".markdown"}
        ):
            continue
        content_bytes = _git_bytes(repo, "show", f":{path}")
        try:
            content = content_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise FrontierDirectError(
                f"tracked Markdown path is not valid UTF-8: {path}"
            ) from error
        result[path] = (blob_id, content)
    if not result:
        raise FrontierDirectError("frontier direct has no authorable Markdown paths")
    return dict(sorted(result.items()))


def _estimate_tokens(value: str) -> int:
    return (len(value) + 2) // 3


def _build_match_record(
    *,
    policy: LoadedFrontierDirectPolicy,
    model_policy: ModelPolicyConfig,
    source_identity: str,
    corpus_id: str,
    snapshot_id: str,
    repository_evidence_policy_hash: str,
    authoring_policy_hash: str,
    budget: FrontierDirectBudget,
    supervisor_policy_hash: str,
    created_at: datetime,
) -> FrontierDirectMatchRecord:
    shared = {
        "model_policy_id": model_policy.policy_id,
        "model_policy_hash": sha256_json(model_policy),
        "model_revision": model_policy.model_revision,
        "source_identity": source_identity,
        "corpus_id": corpus_id,
        "corpus_snapshot_id": snapshot_id,
        "repository_evidence_policy_hash": repository_evidence_policy_hash,
        "governance_prompt_bundle_hash": authoring_policy_hash,
        "budget": budget,
        "editor_policy_hash": authoring_policy_hash,
        "supervisor_policy_hash": supervisor_policy_hash,
        "branch_treatment": "governed_candidate_branch_v1",
        "evaluation_treatment": "development_only_not_run",
    }
    reference = FrontierDirectMatchProfile(condition_id="combined", **shared)
    direct = FrontierDirectMatchProfile(condition_id="frontier_direct", **shared)
    compared = sorted(
        reference.model_dump(
            mode="json", exclude={"condition_id", "metadata"}
        )
    )
    payload = {
        "schema_version": "docspectra.frontier_direct_match.v1",
        "reference_condition": "combined",
        "reference": reference,
        "direct": direct,
        "matched_fields": compared,
        "intentional_difference": "task_without_metric_generated_findings",
        "created_at": created_at,
    }
    return FrontierDirectMatchRecord(
        **payload,
        manifest_hash=sha256_json(payload),
    )


def _scope_and_request(
    *,
    repo: Path,
    ingestion_dir: Path,
    source_identity: str,
    corpus_id: str,
    snapshot_id: str,
    paired_seed: int,
    policy: LoadedFrontierDirectPolicy,
    budget: FrontierDirectBudget,
    source_commit: str,
) -> tuple[
    FrontierDirectScopeRecord,
    FrontierDirectAuthorRequest,
    dict[str, DocNode],
]:
    eligible = _eligible_markdown(repo)
    ranked = sorted(
        (
            sha256_json(
                {
                    "source_identity": source_identity,
                    "corpus_id": corpus_id,
                    "paired_seed": paired_seed,
                    "normalized_path": path,
                }
            ),
            path,
        )
        for path in eligible
    )
    selected_ranked = ranked[: budget.candidate_cap]
    selected = sorted(path for _, path in selected_ranked)
    packed: list[FrontierDirectEvidenceDocument] = []
    used = 0
    for path in selected:
        _, content = eligible[path]
        units = _estimate_tokens(path + "\n" + content)
        if used + units > budget.context_budget_tokens:
            continue
        used += units
        packed.append(
            FrontierDirectEvidenceDocument(
                path=path,
                content=content,
                context_tokens=units,
            )
        )
    if not packed:
        raise FrontierDirectError(
            "matched context budget cannot pack one selected Markdown document"
        )
    selected_set = set(selected)
    scope_payload = {
        "schema_version": "docspectra.frontier_direct_scope_record.v1",
        "policy_id": policy.source.scope_policy_id,
        "source_identity": source_identity,
        "corpus_id": corpus_id,
        "paired_seed": paired_seed,
        "eligible_path_count": len(eligible),
        "candidate_cap": budget.candidate_cap,
        "ranked_paths": [
            FrontierDirectScopePath(
                path=path,
                rank_hash=rank_hash,
                selected=path in selected_set,
            )
            for rank_hash, path in ranked
        ],
        "selected_paths_lexical": selected,
        "packed_paths_lexical": [item.path for item in packed],
        "context_budget_tokens": budget.context_budget_tokens,
        "context_tokens_used": used,
    }
    scope = FrontierDirectScopeRecord(
        **scope_payload,
        manifest_hash=sha256_json(scope_payload),
    )
    request_id = stable_id(
        "frontier_direct_request",
        {
            "source_identity": source_identity,
            "corpus_id": corpus_id,
            "paired_seed": paired_seed,
            "task_hash": policy.identity.task_hash,
            "scope_manifest_hash": scope.manifest_hash,
            "budget": budget,
        },
    )
    request = FrontierDirectAuthorRequest(
        schema_version="docspectra.frontier_direct_author_request.v1",
        request_id=request_id,
        task_id=policy.source.task_id,
        task_text=policy.source.task_text,
        source_identity=source_identity,
        corpus_id=corpus_id,
        allowed_files=packed,
        style_constraints=policy.source.style_constraints,
        safety_constraints=policy.source.safety_constraints,
        change_budget=budget,
    )
    pages = {
        item.path: item
        for item in read_jsonl(ingestion_dir / "doc_nodes.jsonl", DocNode)
        if item.node_type is NodeType.PAGE
    }
    missing_pages = sorted(set(item.path for item in packed) - set(pages))
    if missing_pages:
        raise FrontierDirectError(
            "selected direct paths are absent from the frozen corpus: "
            + ", ".join(missing_pages)
        )
    return scope, request, pages


def _corpus_has(repo: Path, corpus_relative_path: str) -> bool:
    try:
        _safe_source(repo, corpus_relative_path)
    except Exception:  # noqa: BLE001 - any refusal means "not a corpus document"
        return False
    return True


def _rejection_counts(rejected: list[dict[str, str]]) -> dict[str, int]:
    return dict(sorted(Counter(item["reason"] for item in rejected).items()))


def _invoke(
    *,
    request: FrontierDirectAuthorRequest,
    profile: PersonalHybridProfileConfig,
    model_policy: ModelPolicyConfig,
    budget_policy_path: Path,
    output_dir: Path,
    created_at: datetime,
    allow_live_ollama: bool,
    adapter: FrontierDirectAdapter | None,
    experiment_id: str,
    block_id: str,
    condition_execution_id: str,
    action_space: str = APPEND_ONLY_ACTION_SPACE,
) -> tuple[
    FrontierDirectAuthorResponse,
    FrontierDirectResponseAdmission,
    ModelInvocation,
]:
    try:
        validate_role_artifact(
            "model_adapter",
            "frontier_direct_request",
            request,
            location="frontier_direct.author_request",
            validated_at=created_at,
        )
    except RoleLeakageError as error:
        raise FrontierDirectError(str(error)) from error
    prompt = (
        json.dumps(
            request.model_dump(mode="json", exclude={"metadata"}),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\nReturn JSON with key patches. Emit at most one patch object for "
        "each allowed path, in normalized lexical path order. Every object "
        "must contain path, addition, summary, rationale, and risk_level."
        + (
            ""
            if action_space == APPEND_ONLY_ACTION_SPACE
            else (
                " Every object must also contain patch_type (one of: "
                + ", ".join(item.value for item in ACTION_SPACES[action_space])
                + "), target_heading (one heading that occurs exactly once in "
                "the file; empty for append_v1), and link_target (a relative "
                "path to a Markdown file in this documentation set for "
                "add_link_v1, whose addition is then empty; empty otherwise). "
                "addition is the appended text, the inserted paragraph, or the "
                "new section body."
            )
        )
    )
    estimated = _estimate_tokens(prompt)
    if estimated > request.change_budget.max_input_tokens:
        raise FrontierDirectError("direct request exceeds matched input-token budget")
    result = run_personal_inference(
        profile=profile,
        policy=model_policy,
        budget_policy_path=budget_policy_path,
        request=InferenceRequest(
            request_id=request.request_id,
            prompt=prompt,
            model_policy_id=model_policy.policy_id,
            estimated_input_tokens=estimated,
            max_output_tokens=min(
                model_policy.max_output_tokens,
                request.change_budget.max_output_tokens,
            ),
            data_classification=DataClassification.REPOSITORY_INTERNAL,
            structured_output_schema=frontier_direct_output_schema(action_space),
        ),
        output_dir=output_dir,
        allow_live_ollama=allow_live_ollama,
        run_allows_cloud=False,
        created_at=created_at,
        identity_observed_at=created_at,
        request_identity_context={
            "experiment_id": experiment_id,
            "block_id": block_id,
            "seed": model_policy.seed,
            "condition_execution_id": condition_execution_id,
            "source_identity_id": request.source_identity,
            "corpus_id": request.corpus_id,
            "condition_id": "frontier_direct",
            "candidate_id": "direct_task_bundle",
            "role": "frontier_direct_author",
            "direct_task_hash": sha256_json(
                {"task_id": request.task_id, "task_text": request.task_text}
            ),
            "direct_request_hash": sha256_json(request),
        },
        wall_time_limit_seconds=request.change_budget.max_wall_seconds,
    )
    selected_adapter = adapter
    if selected_adapter is None:
        selected_adapter = (
            DeterministicFrontierDirectAdapter()
            if model_policy.backend is InferenceBackendId.DETERMINISTIC_STUB
            else StructuredInferenceFrontierDirectAdapter()
        )
    adapter_response = selected_adapter.author(request, inference_result=result)
    response, admission = _canonicalize_response(
        request=request,
        adapter_response=adapter_response,
        model_call_dir=output_dir,
    )
    try:
        validate_no_evaluation_leakage(
            response, location="frontier_direct.author_response"
        )
    except RoleLeakageError as error:
        raise FrontierDirectError(str(error)) from error
    invocation = result.model_invocation.model_copy(
        update={
            "step_name": "frontier_direct.author",
            "agent_role": "frontier_direct_author",
            "metadata": {
                **result.model_invocation.metadata,
                "frontier_direct_admission_manifest_hash": (
                    admission.manifest_hash
                ),
                "frontier_direct_canonical_response_hash": (
                    admission.canonical_response_hash
                ),
                "frontier_direct_raw_response_sha256": (
                    admission.raw_response_sha256
                ),
            },
        }
    )
    return response, admission, invocation


def run_frontier_direct(
    *,
    repo_path: str | Path,
    ingestion_dir: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    combined_lane_config_path: str | Path,
    selection_config_path: str | Path,
    researcher_config_path: str | Path,
    authoring_config_path: str | Path,
    observability_budget_path: str | Path,
    inference_budget_path: str | Path,
    profile: PersonalHybridProfileConfig,
    model_policy: ModelPolicyConfig,
    paired_seed: int,
    max_approved_patches: int,
    max_wall_seconds: float,
    source_identity: str,
    allow_live_ollama: bool,
    created_at: datetime,
    adapter: FrontierDirectAdapter | None = None,
    experiment_id: str = "not_applicable",
    block_id: str = "not_applicable",
    condition_execution_id: str = "not_applicable",
) -> FrontierDirectResult:
    """Execute one matched direct-author request and persist governed inputs."""

    if created_at.tzinfo is None:
        raise FrontierDirectError("created_at must include a timezone")
    repo = Path(repo_path).resolve()
    ingestion = Path(ingestion_dir).resolve()
    output = Path(output_dir).resolve()
    if output.exists():
        raise FrontierDirectError("frontier direct output already exists")
    policy = load_frontier_direct_policy(config_path)
    combined = load_lane_protocol(combined_lane_config_path)
    if combined.source.mode is not LaneMode.COMBINED:
        raise FrontierDirectError("frontier direct reference must be combined")
    selection = load_selection_policy(selection_config_path)
    authoring = load_authoring_policy(authoring_config_path)
    observability_budget = load_budget_policy(observability_budget_path)
    candidate_cap = min(
        selection.source.max_candidates,
        sum(item.max_candidates for item in combined.source.lanes.values()),
    )
    if candidate_cap < 1 or max_approved_patches < 1:
        raise FrontierDirectError("matched direct change budgets must be positive")
    budget = FrontierDirectBudget(
        candidate_cap=candidate_cap,
        context_budget_tokens=min(
            observability_budget.max_input_tokens,
            model_policy.context_window_tokens,
        ),
        max_input_tokens=observability_budget.max_input_tokens,
        max_output_tokens=observability_budget.max_output_tokens,
        max_total_tokens=observability_budget.max_total_tokens,
        max_model_runtime_ms=observability_budget.max_model_runtime_ms,
        max_wall_seconds=max_wall_seconds,
        max_attempts_per_task=observability_budget.max_attempts_per_task,
        provider_max_attempts=model_policy.max_attempts,
        max_approved_patches=max_approved_patches,
        max_modified_lines_per_patch=authoring.source.max_modified_lines,
    )
    from docspectra_capstone.contracts import CorpusSnapshot

    corpus_snapshot = read_json(ingestion / "corpus_snapshot.json", CorpusSnapshot)
    source_commit = _git_text(repo, "rev-parse", "HEAD")
    supervisor_policy_hash = sha256_json(
        {
            "governance": "deterministic_merge_supervisor_v1",
            "max_approved_patches": max_approved_patches,
        }
    )
    match = _build_match_record(
        policy=policy,
        model_policy=model_policy,
        source_identity=source_identity,
        corpus_id=corpus_snapshot.corpus_id,
        snapshot_id=corpus_snapshot.snapshot_id,
        repository_evidence_policy_hash=sha256_portable_file(researcher_config_path),
        authoring_policy_hash=authoring.identity.content_hash,
        budget=budget,
        supervisor_policy_hash=supervisor_policy_hash,
        created_at=created_at,
    )
    scope, request, pages = _scope_and_request(
        repo=repo,
        ingestion_dir=ingestion,
        source_identity=source_identity,
        corpus_id=corpus_snapshot.corpus_id,
        snapshot_id=corpus_snapshot.snapshot_id,
        paired_seed=paired_seed,
        policy=policy,
        budget=budget,
        source_commit=source_commit,
    )
    rules_dir = output / "rules"
    selection_dir = output / "selection"
    lane_dir = output / "lane"
    model_call_dir = lane_dir / "model_calls" / request.request_id
    action_space = authoring.source.action_space
    response, admission, invocation = _invoke(
        request=request,
        profile=profile,
        model_policy=model_policy,
        budget_policy_path=Path(inference_budget_path).resolve(),
        output_dir=model_call_dir,
        created_at=created_at,
        allow_live_ollama=allow_live_ollama,
        adapter=adapter,
        experiment_id=experiment_id,
        block_id=block_id,
        condition_execution_id=condition_execution_id,
        action_space=action_space,
    )
    rejected_drafts: list[dict[str, str]] = []
    documents = {item.path: item for item in request.allowed_files}
    candidates: list[FrontierDirectCandidate] = []
    research: list[ResearchFinding] = []
    evidence: list[EvidenceRecord] = []
    patches: list[PatchProposal] = []
    editors: list[EditorDecision] = []
    outcomes: list[NegotiationOutcome] = []
    deterministic_editor = DeterministicAuthorEditor(authoring)
    doc_nodes_hash = sha256_file(ingestion / "doc_nodes.jsonl")
    for priority, draft in enumerate(response.patches, start=1):
        document = documents[draft.path]
        document_content_hash = hashlib.sha256(
            document.content.encode("utf-8")
        ).hexdigest()
        page = pages[draft.path]
        target_provenance = TargetPathProvenance(
            scope=TargetScope.DOCUMENT,
            target_type=TargetType.PAGE,
            target_id=page.node_id,
            path=draft.path,
            corpus_snapshot_id=corpus_snapshot.snapshot_id,
            source_artifact_name="doc_nodes.jsonl",
            source_artifact_hash=doc_nodes_hash,
        )
        candidate_id = stable_id(
            "frontier_direct_candidate",
            {
                "request_id": request.request_id,
                "path": draft.path,
                "scope_manifest_hash": scope.manifest_hash,
            },
        )
        candidate = FrontierDirectCandidate(
            schema_version="docspectra.frontier_direct_candidate.v1",
            candidate_id=candidate_id,
            corpus_id=corpus_snapshot.corpus_id,
            path=draft.path,
            target_id=page.node_id,
            priority=budget.candidate_cap - priority + 1,
            status=CandidateStatus.PROPOSED,
            direct_task_id=policy.source.task_id,
            scope_policy_id=policy.source.scope_policy_id,
            target_provenance=target_provenance,
        )
        provenance = DirectWorkflowProvenance(
            candidate_id=candidate_id,
            direct_task_id=policy.source.task_id,
            direct_task_hash=policy.identity.task_hash,
            scope_policy_id=policy.source.scope_policy_id,
            scope_policy_hash=policy.identity.scope_policy_hash,
            match_record_hash=match.manifest_hash,
        )
        research_id = stable_id(
            "frontier_direct_evidence_packet",
            {"candidate_id": candidate_id, "content_hash": document_content_hash},
        )
        evidence_id = stable_id(
            "frontier_direct_evidence",
            {"candidate_id": candidate_id, "content_hash": document_content_hash},
        )
        line_count = max(len(document.content.splitlines()), 1)
        evidence_record = EvidenceRecord(
            evidence_id=evidence_id,
            source_type=EvidenceSourceType.DOC,
            source_path=draft.path,
            repository_commit=source_commit,
            source_content_hash=document_content_hash,
            start_line=1,
            end_line=line_count,
            excerpt=document.content,
            excerpt_hash=document_content_hash,
            claim_supported=(
                "The frozen selected document is the complete permitted evidence "
                "surface for this bounded direct patch."
            ),
            relation=EvidenceRelation.SUPPORTS,
            confidence=1.0,
            research_id=research_id,
            candidate_id=candidate_id,
        )
        packet = ResearchFinding(
            research_id=research_id,
            candidate_id=candidate_id,
            corpus_id=corpus_snapshot.corpus_id,
            research_mode=ResearchMode.CONFIRMATORY,
            outcome=ResearchOutcome.SUPPORTED,
            claims=[evidence_record.claim_supported],
            evidence_records=[evidence_record],
            evidence_ids=[evidence_id],
            confidence=1.0,
            limitations=[
                "Frontier Direct receives only the selected bounded repository "
                "documents and no metric-generated finding."
            ],
            sources_searched=[draft.path],
            artifacts_read=[draft.path],
            repository_commit=source_commit,
            context_units_consumed=document.context_tokens,
            context_unit_budget=budget.context_budget_tokens,
            created_by="frontier_direct_evidence_surface_v1",
            created_at=created_at,
            workflow_provenance=provenance,
        )
        # Matched arm: apply the same model-added trailing-whitespace
        # normalization the governed author applies before its diff, so
        # `git apply --whitespace=error-all` judges both arms by content.
        normalized_addition = normalize_model_authored_addition(draft.addition)
        # S027: the same constructor as the governed author. A draft the
        # constructor refuses (heading missing or duplicated, oversized
        # replacement, non-corpus link, action outside the space) is
        # withdrawn and counted, as the governed lane withdraws a rejected
        # author output; an append that exceeds the line budget stays
        # condition-fatal as in EXP-1.
        try:
            diff, edit_target = build_edit_diff(
                source_context=document.content,
                patch_type=draft.patch_type,
                target_heading=draft.target_heading,
                text=normalized_addition.normalized_text,
                path=draft.path,
                link_target=draft.link_target,
                admitted=ACTION_SPACES[action_space],
                corpus_has=lambda target, repo=repo: _corpus_has(repo, target),
            )
        except EditTargetError as error:
            rejected_drafts.append({"path": draft.path, "patch_type": draft.patch_type.value,
                                    "reason": error.reason})
            continue
        if _modified_line_count(diff) > budget.max_modified_lines_per_patch:
            if draft.patch_type is PatchType.APPEND_V1:
                raise FrontierDirectError(
                    f"direct patch exceeds matched line budget: {draft.path}"
                )
            rejected_drafts.append({"path": draft.path, "patch_type": draft.patch_type.value,
                                    "reason": "patch_too_large"})
            continue
        patch = PatchProposal(
            patch_id=stable_id(
                "frontier_direct_patch",
                {
                    "candidate_id": candidate_id,
                    "request_id": request.request_id,
                    "unified_diff": diff,
                },
            ),
            candidate_id=candidate_id,
            corpus_id=corpus_snapshot.corpus_id,
            author_id=(
                f"{invocation.model_provider}:{invocation.model_name}"
            ),
            path=draft.path,
            summary=draft.summary,
            rationale=draft.rationale,
            unified_diff=diff,
            evidence_ids=[evidence_id],
            risk_level=draft.risk_level,
            expected_effect=(
                "Improve the selected documentation without claiming a metric or "
                "evaluation outcome."
            ),
            created_at=created_at,
            workflow_provenance=provenance,
            patch_type=draft.patch_type,
            edit_target=edit_target,
            metadata={
                "direct_request_id": request.request_id,
                "direct_task_id": policy.source.task_id,
                "action_space": action_space,
                "patch_whitespace_policy_id": normalized_addition.policy_id,
                "patch_whitespace_policy_hash": normalized_addition.policy_hash,
                "whitespace_affected_line_count": normalized_addition.affected_line_count,
                "whitespace_removed_space_count": normalized_addition.removed_space_count,
                "direct_response_admission_hash": admission.manifest_hash,
            },
        )
        citation = EvidenceCitation(
            evidence_id=evidence_id,
            source_path=draft.path,
            repository_commit=source_commit,
            start_line=1,
            end_line=line_count,
            excerpt=document.content,
            claim_supported=evidence_record.claim_supported,
            confidence=1.0,
        )
        editor_payload = EditorRolePayload(
            round_number=1,
            patch=patch,
            research_id=research_id,
            research_result=ResearchOutcome.SUPPORTED,
            research_claims=packet.claims,
            evidence=[citation],
            source_context=document.content,
            workflow_provenance=provenance,
            patch_type=patch.patch_type,
            replaced_text=(
                replaced_body_text(document.content, edit_target)
                if edit_target is not None
                else None
            ),
        )
        try:
            validate_role_artifact(
                "editor",
                "editor_request",
                editor_payload,
                location=f"frontier_direct.editor[{candidate_id}]",
                validated_at=created_at,
            )
        except RoleLeakageError as error:
            raise FrontierDirectError(str(error)) from error
        editor = deterministic_editor.edit(editor_payload)
        if editor.decision is EditorDecisionType.ACCEPT_RECOMMENDED:
            negotiation_status = NegotiationStatus.ACCEPT_RECOMMENDED
            negotiation_reason = (
                "Direct proposal passed the ordinary deterministic editor gate; "
                "supervisor review remains required."
            )
        elif editor.decision is EditorDecisionType.REVISE_RECOMMENDED:
            negotiation_status = NegotiationStatus.REVISION_RECOMMENDED
            negotiation_reason = (
                "Direct proposal requires revision and remains unapplied; the "
                "condition continues with the editor recommendation retained."
            )
        else:
            raise FrontierDirectError(
                "frontier direct deterministic editor returned an unsupported "
                f"decision: {editor.decision.value}"
            )
        outcome = NegotiationOutcome(
            negotiation_id=stable_id(
                "frontier_direct_negotiation",
                {
                    "patch_id": patch.patch_id,
                    "editor_decision_id": editor.editor_decision_id,
                },
            ),
            candidate_id=candidate_id,
            research_id=research_id,
            patch_id=patch.patch_id,
            final_editor_decision_id=editor.editor_decision_id,
            status=negotiation_status,
            rounds_completed=1,
            evidence_ids=[evidence_id],
            reason=negotiation_reason,
            created_at=created_at,
            workflow_provenance=provenance,
        )
        candidates.append(candidate)
        research.append(packet)
        evidence.append(evidence_record)
        patches.append(patch)
        editors.append(editor)
        outcomes.append(outcome)
    candidates.sort(key=lambda item: item.candidate_id)
    research.sort(key=lambda item: item.research_id)
    evidence.sort(key=lambda item: item.evidence_id)
    patches.sort(key=lambda item: item.patch_id)
    editors.sort(key=lambda item: item.editor_decision_id)
    outcomes.sort(key=lambda item: item.negotiation_id)
    candidate_hash = sha256_json(candidates)
    editor_accept_count = sum(
        item.decision is EditorDecisionType.ACCEPT_RECOMMENDED for item in editors
    )
    editor_revision_count = sum(
        item.decision is EditorDecisionType.REVISE_RECOMMENDED for item in editors
    )
    plan = LaneRevisionPlan(
        schema_version="docspectra.frontier_direct_revision_plan.v1",
        lane_revision_plan_id=stable_id(
            "frontier_direct_revision_plan",
            {
                "request_id": request.request_id,
                "candidate_hash": candidate_hash,
                "match_record_hash": match.manifest_hash,
            },
        ),
        corpus_id=corpus_snapshot.corpus_id,
        mode=LaneMode.FRONTIER_DIRECT,
        lanes=[],
        lane_protocol_id=policy.source.task_id,
        lane_protocol_version="1",
        lane_protocol_content_hash=policy.identity.config_hash,
        candidates_artifact_hash=candidate_hash,
        candidate_ids_processed=sorted(item.candidate_id for item in candidates),
        candidate_ids_deferred_by_budget=[],
        research_finding_ids=sorted(item.research_id for item in research),
        patch_proposal_ids=sorted(item.patch_id for item in patches),
        editor_decision_ids=sorted(
            item.editor_decision_id for item in editors
        ),
        revision_response_ids=[],
        negotiation_outcome_ids=sorted(
            item.negotiation_id for item in outcomes
        ),
        accepted_patch_ids=[],
        rejected_patch_ids=[],
        deferred_patch_ids=sorted(item.patch_id for item in patches),
        summary=(
            "One matched Frontier Direct request produced "
            f"{len(patches)} bounded proposal(s): {editor_accept_count} editor "
            f"accept recommendation(s), {editor_revision_count} editor revision "
            "recommendation(s), and all proposals deferred to ordinary "
            "supervisor review."
        ),
        created_at=created_at,
        metadata={
            "author_output_rejections": _rejection_counts(rejected_drafts),
            "patches_by_type": dict(sorted(Counter(
                item.patch_type.value for item in patches
            ).items())),
        },
    )
    trace_id = stable_id(
        "trace", {"request_id": request.request_id, "condition": "frontier_direct"}
    )
    audit = AuditEvent(
        audit_event_id=stable_id(
            "audit_event", {"request_id": request.request_id, "action": "direct_author"}
        ),
        session_id=request.request_id,
        trace_id=trace_id,
        actor="frontier_direct_engine_v1",
        action="direct_author",
        resource=corpus_snapshot.corpus_id,
        result="completed",
        timestamp=created_at,
        metadata={
            "patch_count": len(patches),
            "editor_accept_recommended_count": editor_accept_count,
            "editor_revision_recommended_count": editor_revision_count,
            "direct_response_admission_hash": admission.manifest_hash,
            "rejected_draft_count": len(rejected_drafts),
        },
    )
    traces = [
        TraceEvent(
            trace_event_id=stable_id(
                "trace_event", {"trace_id": trace_id, "name": name}
            ),
            trace_id=trace_id,
            span_id=stable_id("span", {"trace_id": trace_id, "name": name}),
            name=name,
            event_type="span",
            started_at=created_at,
            ended_at=created_at,
            status=RunStatus.COMPLETED,
            attributes={"condition": "frontier_direct"},
        )
        for name in (
            "frontier_direct.scope",
            "frontier_direct.author",
            "frontier_direct.editor",
        )
    ]
    rules_dir.mkdir(parents=True)
    selection_dir.mkdir(parents=True)
    lane_dir.mkdir(parents=True, exist_ok=True)
    write_json(rules_dir / "frontier_direct_policy_identity.json", policy.identity)
    write_json(rules_dir / "frontier_direct_match.json", match)
    write_json(rules_dir / "frontier_direct_scope.json", scope)
    write_jsonl(rules_dir / "signal_findings.jsonl", [])
    write_json(selection_dir / "frontier_direct_scope.json", scope)
    write_jsonl(
        selection_dir / "improvement_candidates.jsonl",
        candidates,
    )
    write_json(lane_dir / "frontier_direct_author_request.json", request)
    write_json(lane_dir / "frontier_direct_author_response.json", response)
    write_json(lane_dir / "frontier_direct_response_admission.json", admission)
    write_json(lane_dir / "frontier_direct_policy_identity.json", policy.identity)
    write_json(lane_dir / "frontier_direct_match.json", match)
    write_json(lane_dir / "role_leakage_policy_identity.json", default_policy_identity())
    write_jsonl(lane_dir / "research_findings.jsonl", research)
    write_jsonl(lane_dir / "evidence_index.jsonl", evidence)
    write_jsonl(lane_dir / "patch_proposals.jsonl", patches)
    write_jsonl(lane_dir / "editor_decisions.jsonl", editors)
    write_jsonl(lane_dir / "revision_responses.jsonl", [])
    write_jsonl(lane_dir / "negotiation_outcomes.jsonl", outcomes)
    write_jsonl(lane_dir / "model_invocations.jsonl", [invocation])
    write_json(lane_dir / "lane_revision_plan.json", plan)
    write_json(lane_dir / "frontier_direct_rejected_drafts.json",
               {"schema_version": "docspectra.frontier_direct_rejected_drafts.v1",
                "action_space": action_space, "rejected_drafts": rejected_drafts})
    write_jsonl(lane_dir / "audit_log.jsonl", [audit])
    write_jsonl(lane_dir / "trace_events.jsonl", traces)
    write_jsonl(lane_dir / "lane_trace.jsonl", traces)
    return FrontierDirectResult(
        policy=policy.identity,
        match=match,
        scope=scope,
        request=request,
        response=response,
        admission=admission,
        candidates=candidates,
        patches=patches,
        output_dir=output,
        rules_dir=rules_dir,
        selection_dir=selection_dir,
        lane_dir=lane_dir,
    )
from docspectra_capstone.git_subprocess import verification_git_executable
