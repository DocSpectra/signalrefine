"""Content-addressed complete branch freezing and one-way evaluator reveal."""

from __future__ import annotations

import subprocess
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docspectra_capstone.artifacts import (
    finalize_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_id,
    validate_manifest_hash,
    write_json,
    write_jsonl,
)
from docspectra_capstone.contracts.freeze import (
    BranchFreezeManifest,
    BranchFreezeRequest,
    BranchSupervisorApproval,
    EvaluationRevealState,
    FreezeArtifactKind,
    FreezeState,
    FrozenConditionBranch,
    RevealAuthorization,
)
from docspectra_capstone.contracts.governance import CandidateBranchManifest
from docspectra_capstone.governance.provenance import (
    GovernanceProvenanceError,
    verify_candidate_git_lineage,
)


class BranchFreezeError(ValueError):
    """Raised when a branch set cannot be frozen or revealed safely."""


_FREEZE_RESOLUTION_BINDING = "registered-freeze-resolution-binding"


@dataclass(frozen=True)
class _FreezeArtifactIO:
    artifact_id: str
    identity_path: str
    io_path: Path


@dataclass(frozen=True)
class _FreezeBranchIO:
    execution_key: str
    approval_identity: str
    approval_io: Path
    candidate_identity: str | None
    candidate_io: Path | None


@dataclass(frozen=True)
class _FreezeResolutionIO:
    """Data-only internal path resolution; it grants no registered authority.

    An admitted registered owner must construct this from its derived inventory
    and revalidate its access independently before and after generic freeze work.
    """

    request_hash: str
    source_repo_identity: str
    source_repo_io: Path
    artifacts: tuple[_FreezeArtifactIO, ...]
    branches: tuple[_FreezeBranchIO, ...]


def _freeze_resolution_error() -> None:
    raise BranchFreezeError(_FREEZE_RESOLUTION_BINDING)


def _freeze_resolution_path(value: object) -> bool:
    """Perform pure lexical admission without resolve, stat, or lstat."""
    return isinstance(value, Path) and value.is_absolute() and ".." not in value.parts


def _freeze_resolution(
    request: BranchFreezeRequest,
    resolution_io: _FreezeResolutionIO | None,
) -> tuple[Path, str, dict[str, _FreezeArtifactIO], dict[str, _FreezeBranchIO]] | None:
    """Bind supplied IO handles to the immutable request before filesystem IO."""
    if resolution_io is None:
        return None
    if (
        type(resolution_io) is not _FreezeResolutionIO
        or type(resolution_io.request_hash) is not str
        or type(resolution_io.source_repo_identity) is not str
        or not _freeze_resolution_path(resolution_io.source_repo_io)
        or type(resolution_io.artifacts) is not tuple
        or type(resolution_io.branches) is not tuple
        or resolution_io.request_hash != sha256_json(request)
        or resolution_io.source_repo_identity != request.source_repo
    ):
        _freeze_resolution_error()

    expected_artifacts = [(item.artifact_id, item.path) for item in request.artifacts]
    observed_artifacts: list[tuple[str, str]] = []
    artifact_by_id: dict[str, _FreezeArtifactIO] = {}
    for row in resolution_io.artifacts:
        if (
            type(row) is not _FreezeArtifactIO
            or type(row.artifact_id) is not str
            or type(row.identity_path) is not str
            or not _freeze_resolution_path(row.io_path)
            or row.artifact_id in artifact_by_id
        ):
            _freeze_resolution_error()
        artifact_by_id[row.artifact_id] = row
        observed_artifacts.append((row.artifact_id, row.identity_path))
    if (
        len(expected_artifacts) != len(set(expected_artifacts))
        or len(observed_artifacts) != len(set(observed_artifacts))
        or set(observed_artifacts) != set(expected_artifacts)
    ):
        _freeze_resolution_error()

    expected_branches = [
        (
            item.execution_id or item.condition_id,
            item.supervisor_approval_path,
            item.candidate_manifest_path,
        )
        for item in request.branches
    ]
    observed_branches: list[tuple[str, str, str | None]] = []
    branch_by_key: dict[str, _FreezeBranchIO] = {}
    for row in resolution_io.branches:
        if (
            type(row) is not _FreezeBranchIO
            or type(row.execution_key) is not str
            or type(row.approval_identity) is not str
            or not _freeze_resolution_path(row.approval_io)
            or (row.candidate_identity is None) != (row.candidate_io is None)
            or (
                row.candidate_identity is not None
                and (
                    type(row.candidate_identity) is not str
                    or not _freeze_resolution_path(row.candidate_io)
                )
            )
            or row.execution_key in branch_by_key
        ):
            _freeze_resolution_error()
        branch_by_key[row.execution_key] = row
        observed_branches.append(
            (row.execution_key, row.approval_identity, row.candidate_identity)
        )
    if (
        len(expected_branches) != len(set(expected_branches))
        or len(observed_branches) != len(set(observed_branches))
        or set(observed_branches) != set(expected_branches)
    ):
        _freeze_resolution_error()
    return (
        resolution_io.source_repo_io,
        resolution_io.source_repo_identity,
        artifact_by_id,
        branch_by_key,
    )


@dataclass(frozen=True)
class BranchFreezeResult:
    manifest: BranchFreezeManifest
    state: EvaluationRevealState
    output_dir: Path


def _timestamp(value: datetime | None) -> datetime:
    timestamp = value or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise BranchFreezeError("timestamps must be timezone-aware")
    return timestamp


def _git(repo: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            [verification_git_executable(), "-C", str(repo), *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise BranchFreezeError("Git executable is not available") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise BranchFreezeError(detail or f"git {' '.join(args)} failed")
    return completed.stdout.strip()


def _finalize_state(payload: dict[str, object]) -> EvaluationRevealState:
    payload.setdefault("branch_freeze_manifest_hash", None)
    payload.setdefault("predecessor_state_hash", None)
    payload.setdefault("reveal_authorization_hash", None)
    payload.setdefault("invalidation_reason", None)
    payload.setdefault("successor_experiment_id", None)
    return EvaluationRevealState.model_validate(finalize_manifest(payload))


def _verify_authorization_hash(authorization: RevealAuthorization) -> None:
    payload = authorization.model_dump(mode="json")
    declared = payload.pop("authorization_hash")
    if declared != sha256_json(payload):
        raise BranchFreezeError("reveal authorization hash does not match payload")


def create_reveal_authorization(
    *,
    authorization_id: str,
    experiment_id: str,
    branch_freeze_manifest_hash: str,
    evaluator_id: str,
    authorization_reason: str,
    authorized_at: datetime | None = None,
) -> RevealAuthorization:
    timestamp = _timestamp(authorized_at)
    payload = {
        "schema_version": "docspectra.reveal_authorization.v1",
        "authorization_id": authorization_id,
        "experiment_id": experiment_id,
        "branch_freeze_manifest_hash": branch_freeze_manifest_hash,
        "evaluator_id": evaluator_id,
        "authorization_reason": authorization_reason,
        "authorized_at": timestamp,
        "metadata": {},
    }
    return RevealAuthorization.model_validate(
        {**payload, "authorization_hash": sha256_json(payload)}
    )


def _resolve_request(
    request: BranchFreezeRequest,
    *,
    frozen_at: datetime,
    resolution_io: _FreezeResolutionIO | None = None,
) -> BranchFreezeManifest:
    resolved = _freeze_resolution(request, resolution_io)
    if resolved is None:
        repo = Path(request.source_repo).resolve()
        source_repo_identity = str(repo)
        artifact_by_id = branch_by_key = None
    else:
        repo, source_repo_identity, artifact_by_id, branch_by_key = resolved
    if not repo.is_dir():
        raise BranchFreezeError(f"source repository does not exist: {repo}")
    if _git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise BranchFreezeError("source Git worktree is dirty")
    source_commit = _git(repo, "rev-parse", "HEAD")
    source_tree = _git(repo, "rev-parse", "HEAD^{tree}")
    if source_commit != request.source_commit or source_tree != request.source_tree:
        raise BranchFreezeError("source commit or tree does not match freeze request")

    artifacts = {item.artifact_id: item for item in request.artifacts}
    for artifact in request.artifacts:
        path = (
            Path(artifact.path).resolve()
            if artifact_by_id is None
            else artifact_by_id[artifact.artifact_id].io_path
        )
        if not path.is_file():
            raise BranchFreezeError(f"freeze artifact does not exist: {path}")
        if sha256_file(path) != artifact.sha256:
            raise BranchFreezeError(
                f"freeze artifact hash is stale: {artifact.artifact_id}"
            )

    role_by_execution = {
        item.execution_id or item.condition_id: item.role
        for item in request.required_conditions
    }
    frozen_branches: list[FrozenConditionBranch] = []
    for branch in request.branches:
        execution_key = branch.execution_id or branch.condition_id
        branch_io = None if branch_by_key is None else branch_by_key[execution_key]
        resolved_commit = _git(repo, "rev-parse", "--verify", f"{branch.branch_ref}^{{commit}}")
        resolved_tree = _git(repo, "rev-parse", f"{branch.branch_ref}^{{tree}}")
        if resolved_commit != branch.commit or resolved_tree != branch.tree:
            raise BranchFreezeError(
                f"branch {branch.condition_id} no longer matches its commit/tree"
            )
        approval_path = (
            Path(branch.supervisor_approval_path).resolve()
            if branch_io is None
            else branch_io.approval_io
        )
        approval_identity = (
            str(approval_path)
            if branch_io is None
            else branch_io.approval_identity
        )
        if not approval_path.is_file():
            raise BranchFreezeError(
                f"supervisor approval does not exist: {approval_path}"
            )
        if sha256_file(approval_path) != branch.supervisor_approval_hash:
            raise BranchFreezeError(
                f"supervisor approval hash is stale: {branch.condition_id}"
            )
        approval = read_json(approval_path, BranchSupervisorApproval)
        if not approval.approved:
            raise BranchFreezeError(
                f"supervisor approval is not affirmative: {branch.condition_id}"
            )
        expected = (
            request.experiment_id,
            branch.condition_id,
            branch.execution_id,
            branch.seed,
            branch.branch_id,
            branch.commit,
            branch.tree,
        )
        observed = (
            approval.experiment_id,
            approval.condition_id,
            approval.execution_id,
            approval.seed,
            approval.branch_id,
            approval.commit,
            approval.tree,
        )
        if observed != expected:
            raise BranchFreezeError(
                f"supervisor approval does not bind branch: {branch.condition_id}"
            )
        approval_model_provenance = (
            approval.observed_model_identity_hash,
            approval.observed_model_digest,
            approval.condition_call_set_manifest_hash,
        )
        branch_model_provenance = (
            branch.observed_model_identity_hash,
            branch.observed_model_digest,
            branch.condition_call_set_manifest_hash,
        )
        if (
            approval.condition_call_set_manifest_hash is not None
            or branch.condition_call_set_manifest_hash is not None
        ) and approval_model_provenance != branch_model_provenance:
            raise BranchFreezeError(
                f"supervisor approval does not bind call provenance: "
                f"{branch.condition_id}"
            )
        if branch.candidate_manifest_path is not None:
            candidate_path = (
                Path(branch.candidate_manifest_path).resolve()
                if branch_io is None
                else branch_io.candidate_io
            )
            if not candidate_path.is_file():
                raise BranchFreezeError(
                    f"candidate manifest does not exist: {candidate_path}"
                )
            candidate = read_json(candidate_path, CandidateBranchManifest)
            if (
                candidate.manifest_hash != branch.candidate_manifest_hash
                or candidate.application_receipt_chain_hash
                != branch.application_receipt_chain_hash
                or candidate.candidate_ref != branch.branch_ref
                or candidate.candidate_commit != branch.commit
                or candidate.candidate_tree != branch.tree
            ):
                raise BranchFreezeError(
                    f"candidate manifest does not bind freeze branch: "
                    f"{branch.condition_id}"
                )
            typed_source = (
                request.source_identity_id,
                request.upstream_source_commit,
                request.upstream_source_tree,
                request.translated_execution_commit,
                request.translated_execution_tree,
            )
            candidate_source = (
                candidate.source_identity_id,
                candidate.upstream_source_commit,
                candidate.upstream_source_tree,
                candidate.translated_execution_commit,
                candidate.translated_execution_tree,
            )
            if candidate_source != typed_source:
                raise BranchFreezeError(
                    f"candidate/source typed lineage mismatch: "
                    f"{branch.condition_id}"
                )
            approval_lineage = (
                approval.candidate_manifest_hash,
                approval.application_receipt_chain_hash,
                approval.source_identity_id,
                approval.upstream_source_commit,
                approval.upstream_source_tree,
                approval.translated_execution_commit,
                approval.translated_execution_tree,
                approval.candidate_parent_commit,
                approval.candidate_parent_tree,
                approval.candidate_ref,
            )
            candidate_lineage = (
                candidate.manifest_hash,
                candidate.application_receipt_chain_hash,
                candidate.source_identity_id,
                candidate.upstream_source_commit,
                candidate.upstream_source_tree,
                candidate.translated_execution_commit,
                candidate.translated_execution_tree,
                candidate.candidate_parent_commit,
                candidate.candidate_parent_tree,
                candidate.candidate_ref,
            )
            if approval_lineage != candidate_lineage:
                raise BranchFreezeError(
                    f"approval does not bind candidate lineage: "
                    f"{branch.condition_id}"
                )
            try:
                verify_candidate_git_lineage(
                    repo, candidate, artifact_root=candidate_path.parent
                )
            except GovernanceProvenanceError as error:
                raise BranchFreezeError(
                    f"candidate Git lineage is invalid: {error}"
                ) from error
        artifact_hashes = {
            artifact_id: artifacts[artifact_id].sha256
            for artifact_id in branch.artifact_ids
        }
        branch_payload = {
            "condition_id": branch.condition_id,
            "execution_id": branch.execution_id,
            "seed": branch.seed,
            "role": role_by_execution[execution_key],
            "branch_id": branch.branch_id,
            "branch_ref": branch.branch_ref,
            "commit": branch.commit,
            "tree": branch.tree,
            "artifact_hashes": artifact_hashes,
            "supervisor_approval_id": approval.approval_id,
            "supervisor_decision_id": approval.decision_id,
            "supervisor_approved": approval.approved,
            "supervisor_approval_hash": branch.supervisor_approval_hash,
            "supervisor_approval_path": approval_identity,
            "observed_model_identity_hash": branch.observed_model_identity_hash,
            "observed_model_digest": branch.observed_model_digest,
            "condition_call_set_manifest_hash": (
                branch.condition_call_set_manifest_hash
            ),
            "candidate_manifest_hash": branch.candidate_manifest_hash,
            "application_receipt_chain_hash": (
                branch.application_receipt_chain_hash
            ),
        }
        branch_identity_payload = {
            key: value
            for key, value in branch_payload.items()
            if key != "supervisor_approval_path"
        }
        frozen_branches.append(
            FrozenConditionBranch(
                **branch_payload,
                branch_hash=sha256_json(branch_identity_payload),
            )
        )
    frozen_branches.sort(key=lambda item: item.execution_id or item.condition_id)

    request_hash = sha256_json(request)
    condition_ids = sorted(set(item.condition_id for item in request.required_conditions))
    execution_ids = [
        item.execution_id or item.condition_id for item in request.required_conditions
    ]
    condition_branch_ids = sorted(item.branch_id for item in frozen_branches)
    condition_branch_hashes = {
        item.execution_id or item.condition_id: item.branch_hash
        for item in frozen_branches
    }
    supervisor_decision_ids = sorted(
        item.supervisor_decision_id for item in frozen_branches
    )
    canonical_hashes = {
        item.artifact_id: item.sha256
        for item in request.artifacts
        if item.kind is FreezeArtifactKind.CANONICAL_ARTIFACT
    }
    identity = {
        "experiment_id": request.experiment_id,
        "source_commit": source_commit,
        "source_tree": source_tree,
        "required_condition_ids": condition_ids,
        "required_execution_ids": execution_ids,
        "condition_branch_hashes": condition_branch_hashes,
        "freeze_request_hash": request_hash,
        "source_identity_id": request.source_identity_id,
        "upstream_source_commit": request.upstream_source_commit,
        "translated_execution_commit": request.translated_execution_commit,
    }
    payload = {
        "schema_version": (
            "docspectra.branch_freeze_manifest.v2"
            if request.source_identity_id is not None
            else "docspectra.branch_freeze_manifest.v1"
        ),
        "branch_freeze_manifest_id": stable_id("branch_freeze", identity),
        "experiment_id": request.experiment_id,
        "baseline_snapshot_id": request.baseline_snapshot_id,
        "source_repo": source_repo_identity,
        "source_commit": source_commit,
        "source_tree": source_tree,
        "source_identity_id": request.source_identity_id,
        "source_identity_manifest_hash": request.source_identity_manifest_hash,
        "upstream_source_commit": request.upstream_source_commit,
        "upstream_source_tree": request.upstream_source_tree,
        "translated_execution_commit": request.translated_execution_commit,
        "translated_execution_tree": request.translated_execution_tree,
        "source_dirty": False,
        "evaluation_commitment_hash": request.evaluation_commitment_hash,
        "evaluation_isolation_record_hash": (
            request.evaluation_isolation_record_hash
        ),
        "freeze_request_hash": request_hash,
        "required_condition_ids": condition_ids,
        "required_execution_ids": execution_ids,
        "condition_branches": frozen_branches,
        "condition_branch_ids": condition_branch_ids,
        "condition_branch_hashes": condition_branch_hashes,
        "supervisor_decision_ids": supervisor_decision_ids,
        "canonical_artifact_hashes": canonical_hashes,
        "all_required_branches_present": True,
        "state": FreezeState.FROZEN,
        "frozen_at": frozen_at,
        "metadata": {},
    }
    return BranchFreezeManifest.model_validate(finalize_manifest(payload))


def validate_complete_branch_freeze(
    manifest: BranchFreezeManifest,
    request: BranchFreezeRequest,
    *,
    resolution_io: _FreezeResolutionIO | None = None,
) -> bool:
    """Re-resolve every immutable input and reject drift or tampering."""

    if resolution_io is not None:
        _freeze_resolution(request, resolution_io)
    validate_manifest_hash(manifest)
    if manifest.freeze_request_hash != sha256_json(request):
        raise BranchFreezeError("freeze request no longer matches manifest")
    resolve_kwargs = (
        {} if resolution_io is None else {"resolution_io": resolution_io}
    )
    rebuilt = _resolve_request(
        request,
        frozen_at=manifest.frozen_at,
        **resolve_kwargs,
    )
    if rebuilt != manifest:
        raise BranchFreezeError("branch freeze manifest does not match resolved inputs")
    return True


def _build_frozen_states(request, manifest, timestamp):
    sealed = _finalize_state(
        {
            "schema_version": "docspectra.evaluation_reveal_state.v1",
            "state_id": stable_id(
                "reveal_state",
                {
                    "experiment_id": request.experiment_id,
                    "state": FreezeState.SEALED,
                    "evaluation_commitment_hash": (
                        request.evaluation_commitment_hash
                    ),
                },
            ),
            "experiment_id": request.experiment_id,
            "state": FreezeState.SEALED,
            "evaluation_commitment_hash": request.evaluation_commitment_hash,
            "evaluation_isolation_record_hash": (
                request.evaluation_isolation_record_hash
            ),
            "observed_at": timestamp,
            "metadata": {},
        }
    )
    frozen = _finalize_state(
        {
            "schema_version": "docspectra.evaluation_reveal_state.v1",
            "state_id": stable_id(
                "reveal_state",
                {
                    "experiment_id": request.experiment_id,
                    "state": FreezeState.FROZEN,
                    "branch_freeze_manifest_hash": manifest.manifest_hash,
                },
            ),
            "experiment_id": request.experiment_id,
            "state": FreezeState.FROZEN,
            "evaluation_commitment_hash": request.evaluation_commitment_hash,
            "evaluation_isolation_record_hash": (
                request.evaluation_isolation_record_hash
            ),
            "branch_freeze_manifest_hash": manifest.manifest_hash,
            "predecessor_state_hash": sealed.manifest_hash,
            "observed_at": timestamp,
            "metadata": {},
        }
    )
    return sealed, frozen


def freeze_branch_set(
    *,
    request: BranchFreezeRequest,
    output_dir: str | Path,
    frozen_at: datetime | None = None,
    resolution_io: _FreezeResolutionIO | None = None,
) -> BranchFreezeResult:
    """Freeze a complete request without opening evaluator-only artifacts."""

    if resolution_io is not None:
        _freeze_resolution(request, resolution_io)
    timestamp = _timestamp(frozen_at)
    output = Path(output_dir).resolve()
    manifest_path = output / "branch_freeze_manifest.json"
    state_path = output / "evaluator_reveal_state.json"
    history_path = output / "evaluator_reveal_state_history.jsonl"
    for path in (manifest_path, state_path, history_path):
        if path.exists():
            raise BranchFreezeError(f"freeze output already exists: {path}")

    resolve_kwargs = (
        {} if resolution_io is None else {"resolution_io": resolution_io}
    )
    manifest = _resolve_request(request, frozen_at=timestamp, **resolve_kwargs)
    sealed, frozen = _build_frozen_states(request, manifest, timestamp)
    output.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)
    write_json(state_path, frozen)
    write_jsonl(history_path, [sealed, frozen])
    return BranchFreezeResult(manifest=manifest, state=frozen, output_dir=output)


def validate_frozen_branch_state(manifest, request, *, state_path, history_path):
    """Read-only replay of this owner's original two-state freeze publication."""
    expected = list(_build_frozen_states(request, manifest, manifest.frozen_at))
    current = read_json(state_path, EvaluationRevealState)
    history = read_jsonl(history_path, EvaluationRevealState)
    if current != expected[-1] or history != expected:
        raise BranchFreezeError('registered-freeze-state-history-binding')
    return True


def authorize_evaluator_reveal(
    *,
    request: BranchFreezeRequest,
    manifest_path: str | Path,
    state_path: str | Path,
    authorization: RevealAuthorization,
    observed_at: datetime | None = None,
) -> EvaluationRevealState:
    """Advance frozen to revealed without changing or refreshing the manifest."""

    timestamp = _timestamp(observed_at)
    manifest_file = Path(manifest_path).resolve()
    state_file = Path(state_path).resolve()
    manifest_bytes = manifest_file.read_bytes()
    manifest = BranchFreezeManifest.model_validate_json(manifest_bytes)
    if any(name.startswith('registered_accounting_') for name in manifest.canonical_artifact_hashes):
        raise BranchFreezeError('registered-freeze-evaluator-ingress-required')
    state = read_json(state_file, EvaluationRevealState)
    validate_manifest_hash(state)
    if state.state is not FreezeState.FROZEN:
        raise BranchFreezeError(
            f"reveal requires frozen state; observed {state.state.value}"
        )
    validate_complete_branch_freeze(manifest, request)
    _verify_authorization_hash(authorization)
    if (
        authorization.experiment_id != manifest.experiment_id
        or authorization.branch_freeze_manifest_hash != manifest.manifest_hash
    ):
        raise BranchFreezeError("reveal authorization does not bind frozen experiment")
    if (
        state.experiment_id != manifest.experiment_id
        or state.branch_freeze_manifest_hash != manifest.manifest_hash
    ):
        raise BranchFreezeError("reveal state does not bind frozen manifest")

    revealed = _finalize_state(
        {
            "schema_version": "docspectra.evaluation_reveal_state.v1",
            "state_id": stable_id(
                "reveal_state",
                {
                    "experiment_id": manifest.experiment_id,
                    "state": FreezeState.REVEALED,
                    "authorization_hash": authorization.authorization_hash,
                },
            ),
            "experiment_id": manifest.experiment_id,
            "state": FreezeState.REVEALED,
            "evaluation_commitment_hash": manifest.evaluation_commitment_hash,
            "evaluation_isolation_record_hash": (
                manifest.evaluation_isolation_record_hash
            ),
            "branch_freeze_manifest_hash": manifest.manifest_hash,
            "predecessor_state_hash": state.manifest_hash,
            "reveal_authorization_hash": authorization.authorization_hash,
            "observed_at": timestamp,
            "metadata": {},
        }
    )
    if manifest_file.read_bytes() != manifest_bytes:
        raise BranchFreezeError("branch freeze manifest changed during reveal")
    write_json(state_file, revealed)
    history_path = state_file.with_name("evaluator_reveal_state_history.jsonl")
    history = []
    if history_path.exists():
        with history_path.open("rb") as handle:
            history = [
                EvaluationRevealState.model_validate_json(line)
                for line in handle
                if line.strip()
            ]
    write_jsonl(history_path, [*history, revealed])
    return revealed


def invalidate_revealed_freeze(
    *,
    manifest_path: str | Path,
    state_path: str | Path,
    successor_experiment_id: str,
    reason: str,
    observed_at: datetime | None = None,
) -> EvaluationRevealState:
    """Invalidate a revealed experiment and require a distinct successor ID."""

    timestamp = _timestamp(observed_at)
    manifest = read_json(manifest_path, BranchFreezeManifest)
    state_file = Path(state_path).resolve()
    state = read_json(state_file, EvaluationRevealState)
    validate_manifest_hash(manifest)
    validate_manifest_hash(state)
    if state.state is not FreezeState.REVEALED:
        raise BranchFreezeError("only a revealed experiment may be invalidated")
    if state.branch_freeze_manifest_hash != manifest.manifest_hash:
        raise BranchFreezeError("reveal state does not bind frozen manifest")
    if not reason.strip():
        raise BranchFreezeError("invalidation reason must be non-empty")
    if successor_experiment_id == manifest.experiment_id:
        raise BranchFreezeError("post-reveal changes require a new experiment identity")

    invalidated = _finalize_state(
        {
            "schema_version": "docspectra.evaluation_reveal_state.v1",
            "state_id": stable_id(
                "reveal_state",
                {
                    "experiment_id": manifest.experiment_id,
                    "state": FreezeState.INVALIDATED,
                    "successor_experiment_id": successor_experiment_id,
                    "reason": reason,
                },
            ),
            "experiment_id": manifest.experiment_id,
            "state": FreezeState.INVALIDATED,
            "evaluation_commitment_hash": manifest.evaluation_commitment_hash,
            "evaluation_isolation_record_hash": (
                manifest.evaluation_isolation_record_hash
            ),
            "branch_freeze_manifest_hash": manifest.manifest_hash,
            "predecessor_state_hash": state.manifest_hash,
            "reveal_authorization_hash": state.reveal_authorization_hash,
            "invalidation_reason": reason,
            "successor_experiment_id": successor_experiment_id,
            "observed_at": timestamp,
            "metadata": {},
        }
    )
    write_json(state_file, invalidated)
    history_path = state_file.with_name("evaluator_reveal_state_history.jsonl")
    history = []
    if history_path.exists():
        with history_path.open("rb") as handle:
            history = [
                EvaluationRevealState.model_validate_json(line)
                for line in handle
                if line.strip()
            ]
    write_jsonl(history_path, [*history, invalidated])
    return invalidated


def issue_successor_experiment(
    *,
    invalidated_state: EvaluationRevealState,
    evaluation_commitment_hash: str,
    evaluation_isolation_record_hash: str,
    observed_at: datetime | None = None,
) -> EvaluationRevealState:
    """Issue the sealed identity that must be independently frozen next."""

    timestamp = _timestamp(observed_at)
    validate_manifest_hash(invalidated_state)
    if invalidated_state.state is not FreezeState.INVALIDATED:
        raise BranchFreezeError("successor issuance requires invalidated state")
    successor_id = invalidated_state.successor_experiment_id
    assert successor_id is not None
    return _finalize_state(
        {
            "schema_version": "docspectra.evaluation_reveal_state.v1",
            "state_id": stable_id(
                "reveal_state",
                {
                    "experiment_id": successor_id,
                    "state": FreezeState.SEALED,
                    "predecessor_experiment_id": invalidated_state.experiment_id,
                    "predecessor_state_hash": invalidated_state.manifest_hash,
                },
            ),
            "experiment_id": successor_id,
            "state": FreezeState.SEALED,
            "evaluation_commitment_hash": evaluation_commitment_hash,
            "evaluation_isolation_record_hash": evaluation_isolation_record_hash,
            "observed_at": timestamp,
            "metadata": {
                "predecessor_experiment_id": invalidated_state.experiment_id,
                "predecessor_state_hash": invalidated_state.manifest_hash,
            },
        }
    )
from docspectra_capstone.git_subprocess import verification_git_executable
