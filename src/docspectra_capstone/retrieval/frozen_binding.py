"""Exact, checkout-free binding of evaluator input to a frozen Git branch."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path, PurePosixPath

from docspectra_capstone.artifacts import (
    read_json,
    sha256_file,
    sha256_json,
    stable_id,
    validate_manifest_hash,
)
from docspectra_capstone.contracts.freeze import (
    BranchFreezeManifest,
    BranchSupervisorApproval,
)
from docspectra_capstone.contracts.governance import CandidateBranchManifest
from docspectra_capstone.contracts.ingestion import GitEntryType, GitTreeEntry
from docspectra_capstone.contracts.retrieval import FrozenCorpusBinding


class FrozenBindingError(ValueError):
    """Raised when frozen candidate bytes cannot be proven exactly."""


def _git(repo: Path, *args: str, binary: bool = False) -> str | bytes:
    completed = subprocess.run(
        [verification_git_executable(), "-C", str(repo), *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=not binary,
    )
    if completed.returncode != 0:
        stderr = completed.stderr
        detail = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
        raise FrozenBindingError(detail.strip() or f"git {' '.join(args)} failed")
    return completed.stdout


def _clean(repo: Path) -> None:
    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    if str(status).strip():
        raise FrozenBindingError("frozen source repository is dirty")


def _normalize_docs_root(value: str) -> str:
    normalized = PurePosixPath(value.replace("\\", "/"))
    if normalized.is_absolute() or ".." in normalized.parts:
        raise FrozenBindingError("docs_root must be a contained repository path")
    text = normalized.as_posix()
    return "" if text == "." else text.strip("/")


def _inventory(repo: Path, commit: str, docs_root: str) -> list[GitTreeEntry]:
    args = ["ls-tree", "-r", "-z", "-l", commit]
    if docs_root:
        args.extend(["--", docs_root])
    raw = _git(repo, *args, binary=True)
    assert isinstance(raw, bytes)
    entries: list[GitTreeEntry] = []
    prefix = f"{docs_root}/" if docs_root else ""
    for record in raw.split(b"\0"):
        if not record:
            continue
        header, path_raw = record.split(b"\t", 1)
        mode_raw, object_type, object_id_raw, size_raw = header.split(b" ", 3)
        path = path_raw.decode("utf-8", errors="strict")
        if prefix and not path.startswith(prefix):
            raise FrozenBindingError("Git returned a path outside docs_root")
        relative = path[len(prefix) :] if prefix else path
        mode = mode_raw.decode("ascii")
        if object_type != b"blob" or mode not in {"100644", "100755"}:
            raise FrozenBindingError(
                f"frozen evaluator corpus requires regular tracked files: {path}"
            )
        content = _git(repo, "cat-file", "blob", object_id_raw.decode("ascii"), binary=True)
        assert isinstance(content, bytes)
        if int(size_raw) != len(content):
            raise FrozenBindingError(f"Git blob size drift for {path}")
        entries.append(
            GitTreeEntry(
                path=relative,
                mode=mode,
                entry_type=GitEntryType.BLOB,
                git_object_id=object_id_raw.decode("ascii"),
                size_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            )
        )
    entries.sort(key=lambda item: item.path)
    if not entries:
        raise FrozenBindingError("frozen docs_root contains no tracked files")
    return entries


def resolve_frozen_corpus_binding(
    *,
    branch_freeze_manifest_path: str | Path,
    experiment_id: str,
    condition_id: str,
    source_repo: str | Path,
    docs_root: str,
    corpus_id: str,
    candidate_branch_manifest_path: str | Path | None = None,
    execution_id: str | None = None,
    seed: int | None = None,
) -> FrozenCorpusBinding:
    """Resolve one exact frozen execution and derive its complete corpus identity."""

    freeze = read_json(branch_freeze_manifest_path, BranchFreezeManifest)
    validate_manifest_hash(freeze)
    if any(name.startswith('registered_accounting_') for name in freeze.canonical_artifact_hashes):
        raise FrozenBindingError('registered-freeze-evaluator-ingress-required')
    repo = Path(source_repo).resolve()
    if repo != Path(freeze.source_repo).resolve():
        raise FrozenBindingError("source repository differs from the frozen repository")
    if freeze.experiment_id != experiment_id:
        raise FrozenBindingError("experiment differs from the branch freeze")
    _clean(repo)
    selected = [
        item
        for item in freeze.condition_branches
        if item.condition_id == condition_id
        and (execution_id is None or item.execution_id == execution_id)
        and (seed is None or item.seed == seed)
    ]
    if len(selected) != 1:
        raise FrozenBindingError(
            "frozen condition/seed selection must resolve exactly one execution"
        )
    branch = selected[0]
    resolved_commit = str(
        _git(repo, "rev-parse", "--verify", f"{branch.branch_ref}^{{commit}}")
    ).strip()
    resolved_tree = str(_git(repo, "rev-parse", f"{branch.branch_ref}^{{tree}}")).strip()
    if resolved_commit != branch.commit or resolved_tree != branch.tree:
        raise FrozenBindingError("frozen ref moved or commit/tree drifted")

    approval_path = Path(branch.supervisor_approval_path).resolve()
    if sha256_file(approval_path) != branch.supervisor_approval_hash:
        raise FrozenBindingError("frozen supervisor approval drifted")
    approval = read_json(approval_path, BranchSupervisorApproval)
    if (
        not approval.approved
        or approval.experiment_id != experiment_id
        or approval.condition_id != condition_id
        or approval.execution_id != branch.execution_id
        or approval.seed != branch.seed
        or approval.branch_id != branch.branch_id
        or approval.commit != branch.commit
        or approval.tree != branch.tree
    ):
        raise FrozenBindingError("supervisor approval does not bind the execution")

    candidate_hash: str | None = None
    if condition_id != "baseline":
        if candidate_branch_manifest_path is None:
            raise FrozenBindingError("candidate conditions require a branch manifest")
        candidate_path = Path(candidate_branch_manifest_path).resolve()
        candidate_hash = sha256_file(candidate_path)
        candidate = read_json(candidate_path, CandidateBranchManifest)
        validate_manifest_hash(candidate)
        if candidate_hash not in branch.artifact_hashes.values():
            raise FrozenBindingError("candidate branch manifest is absent from the freeze")
        if (
            candidate.corpus_id != corpus_id
            or candidate.candidate_commit != branch.commit
            or candidate.candidate_tree != branch.tree
            or candidate.candidate_branch
            not in {branch.branch_ref, branch.branch_ref.removeprefix("refs/heads/")}
        ):
            raise FrozenBindingError("candidate branch manifest differs from frozen Git")
    elif candidate_branch_manifest_path is not None:
        raise FrozenBindingError("baseline binding cannot accept a candidate manifest")

    normalized_root = _normalize_docs_root(docs_root)
    inventory = _inventory(repo, branch.commit, normalized_root)
    inventory_hash = sha256_json([item.model_dump(mode="json") for item in inventory])
    source_identity_id = stable_id(
        "frozen_source",
        {
            "source_commit": freeze.source_commit,
            "source_tree": freeze.source_tree,
            "docs_root": normalized_root,
        },
    )
    snapshot_id = stable_id(
        "frozen_corpus_snapshot",
        {
            "source_identity_id": source_identity_id,
            "corpus_id": corpus_id,
            "commit": branch.commit,
            "tree": branch.tree,
            "inventory_hash": inventory_hash,
        },
    )
    payload = {
        "repository": str(repo),
        "docs_root": normalized_root,
        "experiment_id": experiment_id,
        "corpus_id": corpus_id,
        "condition_id": condition_id,
        "execution_id": branch.execution_id,
        "seed": branch.seed,
        "branch_id": branch.branch_id,
        "branch_ref": branch.branch_ref,
        "commit": branch.commit,
        "tree": branch.tree,
        "source_identity_id": source_identity_id,
        "corpus_snapshot_id": snapshot_id,
        "tracked_inventory": inventory,
        "tracked_inventory_hash": inventory_hash,
        "candidate_branch_manifest_path": (
            str(Path(candidate_branch_manifest_path).resolve())
            if candidate_branch_manifest_path is not None
            else None
        ),
        "candidate_branch_manifest_hash": candidate_hash,
        "supervisor_approval_hash": branch.supervisor_approval_hash,
        "branch_freeze_manifest_hash": freeze.manifest_hash,
        "metadata": {},
    }
    return FrozenCorpusBinding(
        **payload,
        binding_hash=sha256_json(payload),
    )


def _materialize_inventory(
    *,
    repo: Path,
    commit: str,
    docs_root: str,
    inventory: list[GitTreeEntry],
    output_dir: str | Path,
) -> Path:
    destination = Path(output_dir).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FrozenBindingError("frozen corpus output must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    for entry in inventory:
        target = (destination / entry.path).resolve()
        if destination not in target.parents:
            raise FrozenBindingError("tracked path escapes materialization root")
        target.parent.mkdir(parents=True, exist_ok=True)
        content = _git(repo, "cat-file", "blob", entry.git_object_id, binary=True)
        assert isinstance(content, bytes)
        if hashlib.sha256(content).hexdigest() != entry.sha256:
            raise FrozenBindingError(f"blob drift during materialization: {entry.path}")
        target.write_bytes(content)
        if entry.mode == "100755":
            target.chmod(target.stat().st_mode | 0o111)
    observed = _inventory(repo, commit, docs_root)
    if observed != inventory:
        raise FrozenBindingError("frozen ref drifted during materialization")
    files = sorted(
        (path for path in destination.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(destination).as_posix(),
    )
    if [path.relative_to(destination).as_posix() for path in files] != [
        item.path for item in inventory
    ]:
        raise FrozenBindingError("materialized path inventory differs from Git")
    for path, entry in zip(files, inventory, strict=True):
        if sha256_file(path) != entry.sha256:
            raise FrozenBindingError(f"materialized bytes differ: {entry.path}")
    return destination


def materialize_frozen_corpus(
    binding: FrozenCorpusBinding, output_dir: str | Path
) -> Path:
    """Materialize only verified Git blobs from the frozen commit."""

    return _materialize_inventory(
        repo=Path(binding.repository).resolve(),
        commit=binding.commit,
        docs_root=binding.docs_root,
        inventory=binding.tracked_inventory,
        output_dir=output_dir,
    )


def materialize_exact_git_corpus(
    *,
    repository: str | Path,
    commit: str,
    tree: str,
    docs_root: str,
    expected_inventory: list[GitTreeEntry],
    output_dir: str | Path,
) -> Path:
    """Materialize a declared Git tree only after deriving its complete inventory."""

    repo = Path(repository).resolve()
    _clean(repo)
    normalized_root = _normalize_docs_root(docs_root)
    resolved_commit = str(
        _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    ).strip()
    resolved_tree = str(_git(repo, "rev-parse", f"{commit}^{{tree}}")).strip()
    if resolved_commit != commit or resolved_tree != tree:
        raise FrozenBindingError("declared exact Git commit/tree does not resolve")
    observed = _inventory(repo, commit, normalized_root)
    if observed != expected_inventory:
        raise FrozenBindingError("declared Git inventory differs from typed source")
    return _materialize_inventory(
        repo=repo,
        commit=commit,
        docs_root=normalized_root,
        inventory=observed,
        output_dir=output_dir,
    )
from docspectra_capstone.git_subprocess import verification_git_executable
