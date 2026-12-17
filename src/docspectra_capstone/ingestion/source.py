"""Read-only local Git source resolution.

The non-mutating provenance approach is adapted from Retrieval Arena
``retrieval_arena/git_provenance.py`` at
f67c53c44f90189f952b7886ec6de5ab3c96799c (MIT).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from docspectra_capstone.contracts import CorpusSourceDescriptor, SourceType


class IngestionError(ValueError):
    """Raised when the declared ingestion boundary cannot be honored."""


@dataclass(frozen=True)
class ResolvedSource:
    """Operational Git state resolved without changing the worktree."""

    repo_root: Path
    docs_root_path: Path
    descriptor: CorpusSourceDescriptor
    branch: str | None
    head_commit: str
    status_porcelain: str


def _git(repo: Path, *args: str, check: bool = True) -> str:
    try:
        completed = subprocess.run(
            [verification_git_executable(), "-C", str(repo), *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise IngestionError("Git executable is not available") from error
    if check and completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise IngestionError(detail or f"git {' '.join(args)} failed")
    return completed.stdout.strip()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def resolve_source(
    *,
    repo_path: str | Path,
    docs_root: str,
    corpus_id: str | None = None,
    repo_url: str | None = None,
    requested_ref: str | None = None,
    include_globs: list[str] | None = None,
    exclude_globs: list[str] | None = None,
    require_clean_worktree: bool = True,
) -> ResolvedSource:
    """Resolve and validate one clean local Git worktree without mutation."""

    requested_path = Path(repo_path).resolve()
    if not requested_path.is_dir():
        raise IngestionError(f"repo_path does not exist: {requested_path}")
    try:
        repo_root_text = _git(requested_path, "rev-parse", "--show-toplevel")
    except IngestionError as error:
        raise IngestionError(
            f"repo_path is not a Git worktree: {requested_path}"
        ) from error
    repo_root = Path(repo_root_text).resolve()
    head_commit = _git(repo_root, "rev-parse", "HEAD")
    branch = _git(repo_root, "branch", "--show-current", check=False) or None
    status = _git(
        repo_root, "status", "--porcelain", "--untracked-files=all"
    )
    if require_clean_worktree and status:
        raise IngestionError("source Git worktree is dirty")

    if requested_ref:
        try:
            requested_commit = _git(
                repo_root,
                "rev-parse",
                "--verify",
                f"{requested_ref}^{{commit}}",
            )
        except IngestionError as error:
            raise IngestionError(
                f"requested_ref does not resolve: {requested_ref}"
            ) from error
        if requested_commit != head_commit:
            raise IngestionError(
                "requested_ref resolves to a commit different from HEAD"
            )

    declared_docs = Path(docs_root.replace("\\", "/"))
    if declared_docs.is_absolute():
        docs_path = declared_docs.resolve()
    else:
        docs_path = (repo_root / declared_docs).resolve()
    if not _inside(docs_path, repo_root):
        raise IngestionError("docs_root escapes the repository")
    if not docs_path.is_dir():
        raise IngestionError(f"docs_root does not exist: {docs_path}")
    normalized_docs_root = docs_path.relative_to(repo_root).as_posix() or "."

    resolved_url = repo_url
    if resolved_url is None:
        resolved_url = (
            _git(repo_root, "config", "--get", "remote.origin.url", check=False)
            or None
        )
    root_commits = sorted(
        value
        for value in _git(
            repo_root, "rev-list", "--max-parents=0", "HEAD"
        ).splitlines()
        if value
    )
    descriptor_metadata: dict[str, object] = {
        "root_commits": root_commits,
    }
    if branch:
        descriptor_metadata["branch"] = branch
    descriptor = CorpusSourceDescriptor(
        corpus_id=corpus_id,
        source_type=SourceType.LOCAL_GIT,
        repo_path=str(repo_root),
        repo_url=resolved_url,
        requested_ref=requested_ref,
        resolved_commit=head_commit,
        docs_root=normalized_docs_root,
        include_globs=include_globs or ["**/*"],
        exclude_globs=exclude_globs or [],
        require_clean_worktree=require_clean_worktree,
        metadata=descriptor_metadata,
    )
    return ResolvedSource(
        repo_root=repo_root,
        docs_root_path=docs_path,
        descriptor=descriptor,
        branch=branch,
        head_commit=head_commit,
        status_porcelain=status,
    )


def assert_source_unchanged(source: ResolvedSource) -> None:
    """Fail if ingestion changed the source worktree's visible Git state."""

    status = _git(
        source.repo_root, "status", "--porcelain", "--untracked-files=all"
    )
    head = _git(source.repo_root, "rev-parse", "HEAD")
    if status != source.status_porcelain or head != source.head_commit:
        raise IngestionError("source Git worktree changed during ingestion")


def resolve_head_tree(source: ResolvedSource) -> str:
    """Return the exact tree object for the already-validated source HEAD."""

    return _git(source.repo_root, "rev-parse", f"{source.head_commit}^{{tree}}")
from docspectra_capstone.git_subprocess import verification_git_executable
