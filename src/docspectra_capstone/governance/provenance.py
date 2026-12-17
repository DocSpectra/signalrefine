"""Fail-closed governance, indexed-application, candidate, and freeze lineage."""

from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime
from pathlib import Path

from docspectra_capstone.artifacts import (
    canonical_json_bytes,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    validate_manifest_hash,
)
from docspectra_capstone.contracts.freeze import (
    BranchSupervisorApproval,
    ConditionBranchInput,
)
from docspectra_capstone.contracts.governance import (
    CandidateBranchManifest,
    IndexedPatchApplicationReceipt,
    MergeDecisionArtifact,
    RevisionPlanArtifact,
    SupervisorDecisionArtifact,
)
from docspectra_capstone.identity import (
    IdentityDag,
    IdentityRole,
    validate_identity_dag,
)


class GovernanceProvenanceError(ValueError):
    """Raised when a governance-to-freeze Git lineage cannot be verified."""


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        [verification_git_executable(), "-C", str(repo), *args],
        check=False,
        capture_output=True,
    )
    if completed.returncode:
        detail = (
            completed.stderr.decode("utf-8", errors="replace").strip()
            or completed.stdout.decode("utf-8", errors="replace").strip()
        )
        raise GovernanceProvenanceError(
            detail or f"git {' '.join(args)} failed"
        )
    return completed.stdout.decode("utf-8", errors="strict").strip()


def _tree_entry(repo: Path, tree: str, path: str) -> tuple[str, str]:
    line = _git(repo, "ls-tree", tree, "--", path)
    if not line or "\n" in line:
        raise GovernanceProvenanceError(
            f"Git tree {tree} does not contain one exact path: {path}"
        )
    try:
        prefix, observed_path = line.split("\t", 1)
        mode, entry_type, object_id = prefix.split(" ", 2)
    except ValueError as error:
        raise GovernanceProvenanceError("malformed Git tree entry") from error
    if observed_path != path or entry_type not in {"blob"}:
        raise GovernanceProvenanceError(
            f"Git tree entry role/path mismatch for {path}"
        )
    return mode, object_id


def _commit_input_hash(repo: Path, commit: str) -> str:
    raw = subprocess.run(
        [verification_git_executable(), "-C", str(repo), "cat-file", "commit", commit],
        check=False,
        capture_output=True,
    )
    if raw.returncode:
        raise GovernanceProvenanceError("candidate commit object is missing")
    return hashlib.sha256(raw.stdout).hexdigest()


def verify_candidate_git_lineage(
    repository: str | Path,
    manifest: CandidateBranchManifest,
    *,
    require_clean_source: bool = True,
    artifact_root: str | Path | None = None,
) -> bool:
    """Re-resolve the complete typed candidate lineage from immutable Git objects."""

    validate_manifest_hash(manifest)
    repo = Path(repository).resolve()
    if not repo.is_dir():
        raise GovernanceProvenanceError(f"repository does not exist: {repo}")
    if require_clean_source and _git(
        repo, "status", "--porcelain", "--untracked-files=all"
    ):
        raise GovernanceProvenanceError("source repository is dirty")

    required = (
        manifest.upstream_source_commit,
        manifest.upstream_source_tree,
        manifest.translated_execution_commit,
        manifest.translated_execution_tree,
        manifest.candidate_parent_commit,
        manifest.candidate_parent_tree,
        manifest.candidate_ref,
        manifest.application_receipts,
        manifest.application_receipt_chain_hash,
        manifest.deterministic_commit_input_hash,
    )
    if any(value is None for value in required):
        raise GovernanceProvenanceError(
            "candidate manifest lacks complete governance/Git lineage"
        )
    translated_commit = manifest.translated_execution_commit
    translated_tree = manifest.translated_execution_tree
    candidate_parent = manifest.candidate_parent_commit
    candidate_parent_tree = manifest.candidate_parent_tree
    candidate_ref = manifest.candidate_ref
    receipts = manifest.application_receipts
    assert translated_commit is not None
    assert translated_tree is not None
    assert candidate_parent is not None
    assert candidate_parent_tree is not None
    assert candidate_ref is not None
    assert receipts is not None

    if (
        _git(repo, "rev-parse", "HEAD") != translated_commit
        or _git(repo, "rev-parse", "HEAD^{tree}") != translated_tree
    ):
        raise GovernanceProvenanceError(
            "translated execution commit/tree drifted"
        )
    if manifest.candidate_identity_dag is None:
        raise GovernanceProvenanceError("candidate typed identity DAG is missing")
    validate_identity_dag(manifest.candidate_identity_dag)
    dag = IdentityDag.model_validate_json(
        canonical_json_bytes(manifest.candidate_identity_dag)
    )
    roles = {item.role: item.value for item in dag.nodes}
    expected_roles = {
        IdentityRole.UPSTREAM_SOURCE_COMMIT: manifest.upstream_source_commit,
        IdentityRole.UPSTREAM_SOURCE_TREE: manifest.upstream_source_tree,
        IdentityRole.TRANSLATED_SNAPSHOT_COMMIT: translated_commit,
        IdentityRole.TRANSLATED_SNAPSHOT_TREE: translated_tree,
        IdentityRole.CANDIDATE: manifest.candidate_identity,
        IdentityRole.CANDIDATE_COMMIT: manifest.candidate_commit,
        IdentityRole.CANDIDATE_TREE: manifest.candidate_tree,
    }
    if any(roles.get(role) != value for role, value in expected_roles.items()):
        raise GovernanceProvenanceError(
            "candidate typed identity roles do not match manifest"
        )
    if (
        _git(repo, "rev-parse", candidate_ref) != manifest.candidate_commit
        or _git(repo, "rev-parse", f"{candidate_ref}^{{tree}}")
        != manifest.candidate_tree
    ):
        raise GovernanceProvenanceError("candidate ref/commit/tree drifted")
    if candidate_parent != translated_commit or candidate_parent_tree != translated_tree:
        raise GovernanceProvenanceError(
            "candidate parent is not the translated execution snapshot"
        )
    if receipts:
        parents = _git(
            repo, "rev-list", "--parents", "-n", "1", manifest.candidate_commit
        ).split()
        if parents != [manifest.candidate_commit, candidate_parent]:
            raise GovernanceProvenanceError("candidate ancestry is not exact")
    elif manifest.candidate_commit != translated_commit:
        raise GovernanceProvenanceError(
            "a no-patch candidate must reference translated execution exactly"
        )

    previous = sha256_json(
        {
            "schema_version": "docspectra.indexed_application_chain.v1",
            "translated_execution_commit": translated_commit,
            "translated_execution_tree": translated_tree,
        }
    )
    latest_tree_by_path: dict[str, str] = {}
    for ordinal, receipt in enumerate(receipts, start=1):
        if receipt.apply_ordinal != ordinal or receipt.previous_receipt_hash != previous:
            raise GovernanceProvenanceError(
                "indexed application receipt order/hash chain is invalid"
            )
        stage_tree = latest_tree_by_path.get(
            receipt.target_path, translated_tree
        )
        stage_mode, stage_blob = _tree_entry(
            repo, stage_tree, receipt.target_path
        )
        post_mode, post_blob = _tree_entry(
            repo, receipt.index_tree, receipt.target_path
        )
        if (
            (stage_mode, stage_blob)
            != (receipt.stage0_mode, receipt.stage0_blob)
            or (post_mode, post_blob)
            != (receipt.post_apply_mode, receipt.post_apply_blob)
        ):
            raise GovernanceProvenanceError(
                f"indexed blob/mode receipt drifted: {receipt.patch_id}"
            )
        latest_tree_by_path[receipt.target_path] = receipt.index_tree
        previous = receipt.receipt_hash
    if previous != manifest.application_receipt_chain_hash:
        raise GovernanceProvenanceError("indexed application chain head drifted")
    if receipts and receipts[-1].index_tree != manifest.candidate_tree:
        raise GovernanceProvenanceError(
            "final indexed tree does not equal candidate tree"
        )
    for path, tree in latest_tree_by_path.items():
        if _tree_entry(repo, tree, path) != _tree_entry(
            repo, manifest.candidate_tree, path
        ):
            raise GovernanceProvenanceError(
                f"candidate tree does not retain final indexed entry: {path}"
            )
    if (
        manifest.deterministic_commit_input_hash
        != _commit_input_hash(repo, manifest.candidate_commit)
    ):
        raise GovernanceProvenanceError("deterministic commit inputs drifted")
    if artifact_root is not None:
        root = Path(artifact_root).resolve()
        merges = read_jsonl(root / "merge_decisions.jsonl", MergeDecisionArtifact)
        supervisors = read_jsonl(
            root / "supervisor_decisions.jsonl", SupervisorDecisionArtifact
        )
        plan = read_json(root / "revision_plan.json", RevisionPlanArtifact)
        persisted_receipts = read_jsonl(
            root / "indexed_application_receipts.jsonl",
            IndexedPatchApplicationReceipt,
        )
        if len(merges) != 1 or sha256_json(merges[0]) != manifest.merge_decision_hash:
            raise GovernanceProvenanceError("merge decision lineage drifted")
        supervisor_hashes = {
            item.patch_id: sha256_json(item)
            for item in supervisors
            if item.patch_id in manifest.applied_patch_ids
        }
        if supervisor_hashes != manifest.supervisor_decision_hashes:
            raise GovernanceProvenanceError("supervisor decision lineage drifted")
        if (
            plan.revision_plan_id != manifest.revision_plan_id
            or plan.plan_hash != manifest.revision_plan_hash
            or persisted_receipts != receipts
        ):
            raise GovernanceProvenanceError(
                "revision plan or application receipt lineage drifted"
            )
    return True


def derive_branch_supervisor_approval(
    *,
    manifest: CandidateBranchManifest,
    experiment_id: str,
    condition_id: str,
    supervisor_id: str,
    decision_id: str,
    decision_hash: str,
    approved_at: datetime,
    execution_id: str | None = None,
    seed: int | None = None,
    observed_model_identity_hash: str | None = None,
    observed_model_digest: str | None = None,
    condition_call_set_manifest_hash: str | None = None,
) -> BranchSupervisorApproval:
    """Derive an affirmative approval from one verified candidate manifest."""

    validate_manifest_hash(manifest)
    if (
        manifest.application_receipt_chain_hash is None
        or manifest.source_identity_id is None
        or manifest.upstream_source_commit is None
        or manifest.upstream_source_tree is None
        or manifest.translated_execution_commit is None
        or manifest.translated_execution_tree is None
        or manifest.candidate_parent_commit is None
        or manifest.candidate_parent_tree is None
        or manifest.candidate_ref is None
    ):
        raise GovernanceProvenanceError(
            "approval requires complete candidate lineage"
        )
    if decision_hash not in (manifest.supervisor_decision_hashes or {}).values():
        raise GovernanceProvenanceError(
            "approval decision hash is not in candidate supervisor lineage"
        )
    identity = {
        "experiment_id": experiment_id,
        "condition_id": condition_id,
        "execution_id": execution_id,
        "seed": seed,
        "candidate_manifest_hash": manifest.manifest_hash,
        "decision_id": decision_id,
        "decision_hash": decision_hash,
    }
    return BranchSupervisorApproval(
        schema_version="docspectra.branch_supervisor_approval.v2",
        approval_id=f"approval_{sha256_json(identity)[:24]}",
        experiment_id=experiment_id,
        condition_id=condition_id,
        execution_id=execution_id,
        seed=seed,
        branch_id=manifest.candidate_identity or manifest.run_id,
        commit=manifest.candidate_commit,
        tree=manifest.candidate_tree,
        supervisor_id=supervisor_id,
        decision_id=decision_id,
        decision_hash=decision_hash,
        approved=True,
        approved_at=approved_at,
        candidate_manifest_hash=manifest.manifest_hash,
        application_receipt_chain_hash=(
            manifest.application_receipt_chain_hash
        ),
        source_identity_id=manifest.source_identity_id,
        upstream_source_commit=manifest.upstream_source_commit,
        upstream_source_tree=manifest.upstream_source_tree,
        translated_execution_commit=manifest.translated_execution_commit,
        translated_execution_tree=manifest.translated_execution_tree,
        candidate_parent_commit=manifest.candidate_parent_commit,
        candidate_parent_tree=manifest.candidate_parent_tree,
        candidate_ref=manifest.candidate_ref,
        observed_model_identity_hash=observed_model_identity_hash,
        observed_model_digest=observed_model_digest,
        condition_call_set_manifest_hash=condition_call_set_manifest_hash,
    )


def derive_condition_branch_input(
    *,
    manifest: CandidateBranchManifest,
    approval_path: str | Path,
    candidate_manifest_path: str | Path,
    artifact_ids: list[str],
    condition_id: str,
    execution_id: str | None = None,
    seed: int | None = None,
    observed_model_identity_hash: str | None = None,
    observed_model_digest: str | None = None,
    condition_call_set_manifest_hash: str | None = None,
) -> ConditionBranchInput:
    """Derive a freeze branch input without copying independent Git IDs."""

    approval_file = Path(approval_path).resolve()
    candidate_file = Path(candidate_manifest_path).resolve()
    serialized_approval_path = str(approval_file)
    serialized_candidate_path = str(candidate_file)
    return ConditionBranchInput(
        condition_id=condition_id,
        execution_id=execution_id,
        seed=seed,
        branch_id=manifest.candidate_identity or manifest.run_id,
        branch_ref=manifest.candidate_ref or "",
        commit=manifest.candidate_commit,
        tree=manifest.candidate_tree,
        artifact_ids=sorted(artifact_ids),
        supervisor_approval_path=serialized_approval_path,
        supervisor_approval_hash=sha256_file(approval_file),
        observed_model_identity_hash=observed_model_identity_hash,
        observed_model_digest=observed_model_digest,
        condition_call_set_manifest_hash=condition_call_set_manifest_hash,
        candidate_manifest_path=serialized_candidate_path,
        candidate_manifest_hash=manifest.manifest_hash,
        application_receipt_chain_hash=(
            manifest.application_receipt_chain_hash
        ),
    )
from docspectra_capstone.git_subprocess import verification_git_executable


def derive_unchanged_branch_acceptance(*, repository: Path, condition_root: Path,
        source_identity, execution, experiment_id: str, registration_hash: str):
    """Verify an unchanged branch through actual source, call and governance owners.

    The registered parent separately admits the complete workflow component and
    registration before adopting this decision. This function grants no reveal.
    """
    from docspectra_capstone.artifacts import finalize_manifest
    from docspectra_capstone.contracts.freeze import UnchangedBranchAcceptance
    from docspectra_capstone.contracts.call_provenance import ConditionCallSetManifest, ConditionCallSemantics
    from docspectra_capstone.contracts.workflow import WorkflowConditionRecord, WorkflowConditionKind
    from docspectra_capstone.contracts.core import RunStatus, SupervisorDecisionType
    from docspectra_capstone.contracts.governance import PatchProvenanceArtifact
    from docspectra_capstone.source_git import validate_candidate_source_bindings

    def require(condition, code):
        if not condition:
            raise GovernanceProvenanceError("unchanged-acceptance-" + code)

    root = Path(condition_root)
    for parent in (root, *root.parents):
        require(not parent.is_symlink() and not getattr(parent, "is_junction", lambda: False)(),
            "artifact-root-link")
    require(root.is_dir(), "artifact-root-missing")
    evidence = {}
    def artifact(relative):
        path = root / relative
        cursor = root
        for part in Path(relative).parts:
            cursor = cursor / part
            require(not cursor.is_symlink() and not getattr(cursor, "is_junction", lambda: False)(),
                "artifact-link")
        require(path.is_file(), "artifact-missing")
        evidence[relative] = sha256_file(path)
        return path

    baseline = execution.condition == "baseline"
    prefix = "control" if baseline else "governance"
    condition = read_json(artifact("condition_status.json"), WorkflowConditionRecord)
    manifest = read_json(artifact(prefix + "/candidate_branch_manifest.json"), CandidateBranchManifest)
    validate_manifest_hash(manifest)
    validate_manifest_hash(source_identity)
    require(condition.condition_id.value == execution.condition and
        condition.run_id == execution.run_id + "-" + execution.condition and
        manifest.run_id == condition.run_id and condition.status is RunStatus.COMPLETED,
        "execution-mismatch")
    require(condition.candidate_manifest_hash == manifest.manifest_hash and
        condition.candidate_commit == manifest.candidate_commit and
        condition.candidate_tree == manifest.candidate_tree and
        condition.candidate_branch == manifest.candidate_branch and
        condition.applied_patch_count == 0 and not manifest.applied_patch_ids,
        "candidate-not-unchanged")
    require(manifest.source_identity_id == source_identity.source_identity_id and
        manifest.source_identity_manifest_hash == source_identity.manifest_hash and
        condition.source_identity_id == source_identity.source_identity_id and
        condition.source_identity_manifest_hash == source_identity.manifest_hash and
        manifest.corpus_id == source_identity.corpus_id and
        condition.source_commit == manifest.source_commit and
        all(getattr(condition, name) == getattr(manifest, name) for name in (
            "source_git_dag_manifest_hash", "prepared_baseline_commit", "prepared_baseline_tree",
            "candidate_identity", "candidate_identity_dag_manifest_hash")),
        "source-mismatch")
    required = (manifest.candidate_identity, manifest.prepared_baseline_commit,
        manifest.prepared_baseline_tree, manifest.candidate_parent_commit,
        manifest.source_git_dag_manifest_hash, manifest.candidate_identity_dag,
        manifest.candidate_identity_dag_manifest_hash)
    require(all(value is not None for value in required), "source-proof-missing")
    require(manifest.candidate_commit == source_identity.translated_commit and
        manifest.candidate_tree == source_identity.translated_tree, "source-changed")
    repo = Path(repository)
    require(_git(repo, "status", "--porcelain", "--untracked-files=all") == "", "source-dirty")
    require(_git(repo, "rev-parse", "HEAD") == source_identity.translated_commit and
        _git(repo, "rev-parse", "HEAD^{tree}") == source_identity.translated_tree, "source-head-drift")
    branch_ref = "refs/heads/" + manifest.candidate_branch
    require(manifest.candidate_ref in {None, branch_ref}, "branch-ref-mismatch")
    _git(repo, "check-ref-format", branch_ref)
    require(_git(repo, "rev-parse", "--verify", branch_ref) == manifest.candidate_commit and
        _git(repo, "rev-parse", "--verify", branch_ref + "^{tree}") == manifest.candidate_tree,
        "branch-drift")
    validate_candidate_source_bindings(source_identity, repository=repo,
        condition_execution_id=manifest.run_id, candidate_identity=manifest.candidate_identity,
        prepared_baseline_commit=manifest.prepared_baseline_commit,
        prepared_baseline_tree=manifest.prepared_baseline_tree,
        candidate_parent_commit=manifest.candidate_parent_commit,
        candidate_commit=manifest.candidate_commit, candidate_tree=manifest.candidate_tree,
        source_git_dag_manifest_hash=manifest.source_git_dag_manifest_hash,
        candidate_identity_dag=manifest.candidate_identity_dag,
        candidate_identity_dag_manifest_hash=manifest.candidate_identity_dag_manifest_hash)
    call_relative = "condition_call_set_manifest.json" if baseline else "lane/condition_call_set_manifest.json"
    calls = read_json(artifact(call_relative), ConditionCallSetManifest)
    require(calls.manifest_hash == condition.call_set_manifest_hash and
        calls.condition_id == execution.condition and calls.condition_execution_id == condition.run_id and
        calls.block_id == execution.run_id and calls.seed == execution.seed and
        calls.completed_count == calls.expected_request_count and
        calls.failed_count == calls.incomplete_count == 0, "call-evidence-mismatch")
    plan = read_json(artifact(prefix + "/revision_plan.json"), RevisionPlanArtifact)
    supervisors = read_jsonl(artifact(prefix + "/supervisor_decisions.jsonl"), SupervisorDecisionArtifact)
    provenance = read_jsonl(artifact(prefix + "/patch_provenance.jsonl"), PatchProvenanceArtifact)
    require(not plan.accepted_patch_ids and not any(item.applied for item in provenance) and
        not any(item.decision is SupervisorDecisionType.ACCEPT for item in supervisors),
        "patch-acceptance-present")
    require(plan.revision_plan_id == manifest.revision_plan_id and
        plan.plan_hash == manifest.revision_plan_hash and plan.source_commit == manifest.source_commit and
        plan.candidate_branch == manifest.candidate_branch and plan.corpus_id == manifest.corpus_id,
        "revision-plan-mismatch")
    if baseline:
        require(condition.condition_kind is WorkflowConditionKind.CONTROL and
            calls.semantics is ConditionCallSemantics.BASELINE_NO_MODEL and
            not supervisors and not provenance and not plan.supervisor_decision_ids and
            not plan.rejected_patch_ids and not plan.deferred_patch_ids and not plan.escalated_patch_ids and
            not plan.non_authorable_negotiation_ids and
            condition.observed_model_identity_hash is None and condition.observed_model_digest is None and
            plan.max_approved_patches == 0, "baseline-control-invalid")
        expected_plan = sha256_json({"run_id": execution.run_id, "condition_id": execution.condition,
            "source_commit": manifest.source_commit, "candidate_branch": manifest.candidate_branch,
            "patch_ids": []})
        require(plan.plan_hash == expected_plan, "baseline-plan-invalid")
        merges = read_jsonl(artifact(prefix + "/merge_decisions.jsonl"), MergeDecisionArtifact)
        require(len(merges) == 1 and merges[0].merge_decision_id == plan.merge_decision_id and
            not merges[0].input_patch_ids and not merges[0].priority_order and
            not merges[0].resolutions and not merges[0].requires_human_review and
            merges[0].source_commit == manifest.source_commit and merges[0].corpus_id == manifest.corpus_id and
            merges[0].merge_input_hash == sha256_json([]),
            "baseline-merge-invalid")
    else:
        require(condition.condition_kind is not WorkflowConditionKind.CONTROL and
            calls.semantics is not ConditionCallSemantics.BASELINE_NO_MODEL and
            condition.observed_model_identity_hash == calls.observed_model_identity_hash and
            condition.observed_model_digest == calls.observed_model_digest, "refinement-call-invalid")
        verify_candidate_git_lineage(repo, manifest, artifact_root=root / prefix)
        artifact(prefix + "/merge_decisions.jsonl")
        artifact(prefix + "/indexed_application_receipts.jsonl")
    result = UnchangedBranchAcceptance.model_validate(finalize_manifest({
        "schema_version": "docspectra.unchanged_branch_acceptance.v1",
        "kind": "baseline_control" if baseline else "governed_no_change",
        "experiment_id": experiment_id, "registration_hash": registration_hash,
        "execution_id": execution.execution_id, "execution_identity_hash": execution.identity_hash,
        "seed": execution.seed, "condition_id": execution.condition, "condition_run_id": condition.run_id,
        "source_identity_hash": source_identity.manifest_hash,
        "candidate_manifest_hash": manifest.manifest_hash,
        "branch_ref": branch_ref, "source_commit": source_identity.translated_commit,
        "source_tree": source_identity.translated_tree, "candidate_commit": manifest.candidate_commit,
        "candidate_tree": manifest.candidate_tree, "condition_record_hash": sha256_json(condition),
        "call_set_hash": calls.manifest_hash, "evidence_hashes": evidence,
        "accepted": True, "reveal_authorized": False, "metadata": {},
    }))
    return result

def _unchanged_freeze_file(path: Path) -> Path:
    path = Path(path).absolute()
    for item in (path, *path.parents):
        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
            raise GovernanceProvenanceError("unchanged-freeze-artifact-link")
    if not path.is_file():
        raise GovernanceProvenanceError("unchanged-freeze-artifact-missing")
    return path


def derive_unchanged_branch_supervisor_approval(*, repository: Path,
        condition_root: Path, source_identity, execution, experiment_id: str,
        registration_hash: str, acceptance_path: Path, approved_at: datetime) -> BranchSupervisorApproval:
    """Adapt a freshly verified unchanged decision into the existing freeze envelope.

    This is an evaluation-branch decision, never approval to apply a patch.
    Registration membership and complete workflow admission remain parent gates.
    """
    from docspectra_capstone.contracts.freeze import UnchangedBranchAcceptance
    from docspectra_capstone.contracts.workflow import WorkflowConditionRecord

    acceptance = derive_unchanged_branch_acceptance(repository=repository,
        condition_root=condition_root, source_identity=source_identity,
        execution=execution, experiment_id=experiment_id, registration_hash=registration_hash)
    acceptance_file = acceptance_path
    persisted = read_json(_unchanged_freeze_file(acceptance_file), UnchangedBranchAcceptance)
    if persisted != acceptance:
        raise GovernanceProvenanceError("unchanged-freeze-acceptance-drift")
    prefix = "control" if acceptance.kind == "baseline_control" else "governance"
    root = Path(condition_root)
    manifest_path = root / prefix / "candidate_branch_manifest.json"
    condition_path = root / "condition_status.json"
    manifest = read_json(manifest_path,
        CandidateBranchManifest)
    condition = read_json(condition_path, WorkflowConditionRecord)
    lineage = {}
    if prefix == "governance":
        lineage = {name: getattr(manifest, name) for name in (
            "application_receipt_chain_hash", "source_identity_id", "upstream_source_commit",
            "upstream_source_tree", "translated_execution_commit", "translated_execution_tree",
            "candidate_parent_commit", "candidate_parent_tree", "candidate_ref")}
        lineage["candidate_manifest_hash"] = manifest.manifest_hash
    result = BranchSupervisorApproval(
        approval_id="unchanged_approval_" + acceptance.manifest_hash,
        experiment_id=experiment_id, condition_id=execution.condition,
        execution_id=execution.execution_id, seed=execution.seed,
        branch_id=manifest.candidate_identity or manifest.run_id,
        commit=manifest.candidate_commit, tree=manifest.candidate_tree,
        supervisor_id="docspectra.unchanged_branch_acceptance.v1",
        decision_id="unchanged_acceptance_" + acceptance.manifest_hash,
        decision_hash=acceptance.manifest_hash, approved=True, approved_at=approved_at,
        observed_model_identity_hash=condition.observed_model_identity_hash,
        observed_model_digest=condition.observed_model_digest,
        condition_call_set_manifest_hash=acceptance.call_set_hash, **lineage)
    return result


def derive_unchanged_condition_branch_input(*, repository: Path,
        condition_root: Path, source_identity, execution, experiment_id: str,
        registration_hash: str, acceptance_path: Path, approval_path: Path,
        artifacts: list) -> tuple[ConditionBranchInput, list]:
    """Reverify a persisted envelope and return its mandatory canonical inputs.

    Callers must compose the returned artifacts into the freeze request. This
    adapter does not freeze, publish, reveal, or admit registered membership.
    """
    from docspectra_capstone.contracts.freeze import (
        FreezeArtifactInput, FreezeArtifactKind, UnchangedBranchAcceptance)

    original_acceptance_path = str(acceptance_path)
    original_approval_path = str(approval_path)
    approval_file = _unchanged_freeze_file(approval_path)
    approval_hash = sha256_file(approval_file)
    approval = read_json(approval_file, BranchSupervisorApproval)
    expected = derive_unchanged_branch_supervisor_approval(repository=repository,
        condition_root=condition_root, source_identity=source_identity, execution=execution,
        experiment_id=experiment_id, registration_hash=registration_hash,
        acceptance_path=acceptance_path, approved_at=approval.approved_at)
    if approval != expected:
        raise GovernanceProvenanceError("unchanged-freeze-approval-drift")
    acceptance_file = _unchanged_freeze_file(acceptance_path)
    acceptance_hash = sha256_file(acceptance_file)
    acceptance = read_json(acceptance_file, UnchangedBranchAcceptance)
    if acceptance.manifest_hash != approval.decision_hash:
        raise GovernanceProvenanceError("unchanged-freeze-decision-drift")
    canonical = []
    prefix = "unchanged_" + acceptance.manifest_hash + "_"
    files = {"acceptance": (original_acceptance_path, acceptance_file, acceptance_hash),
        "approval": (original_approval_path, approval_file, approval_hash)}
    files.update({"evidence_" + sha256_json(name): (str(Path(condition_root) / name),
        Path(condition_root) / name, digest)
        for name, digest in acceptance.evidence_hashes.items()})
    for name, (original_path, path, digest) in sorted(files.items()):
        path = _unchanged_freeze_file(path)
        if sha256_file(path) != digest:
            raise GovernanceProvenanceError("unchanged-freeze-evidence-drift")
        canonical.append(FreezeArtifactInput(artifact_id=prefix + name,
            kind=FreezeArtifactKind.CANONICAL_ARTIFACT,
            path=str(path), sha256=digest))
    combined = [FreezeArtifactInput.model_validate(item.model_dump(mode="python"))
        for item in artifacts] + canonical
    combined.sort(key=lambda item: item.artifact_id)
    ids = [item.artifact_id for item in combined]
    if len(set(ids)) != len(ids):
        raise GovernanceProvenanceError("unchanged-freeze-artifact-id-collision")
    lineage = {}
    if acceptance.kind == "governed_no_change":
        candidate_path = Path(condition_root) / "governance/candidate_branch_manifest.json"
        candidate_file = _unchanged_freeze_file(candidate_path)
        lineage = {"candidate_manifest_path": str(candidate_file),
            "candidate_manifest_hash": acceptance.candidate_manifest_hash,
            "application_receipt_chain_hash": approval.application_receipt_chain_hash}
    branch = ConditionBranchInput(condition_id=execution.condition,
        execution_id=execution.execution_id, seed=execution.seed,
        branch_id=approval.branch_id, branch_ref=acceptance.branch_ref,
        commit=approval.commit, tree=approval.tree, artifact_ids=ids,
        supervisor_approval_path=str(approval_file),
        supervisor_approval_hash=approval_hash,
        observed_model_identity_hash=approval.observed_model_identity_hash,
        observed_model_digest=approval.observed_model_digest,
        condition_call_set_manifest_hash=approval.condition_call_set_manifest_hash, **lineage)
    return branch, combined
