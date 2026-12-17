"""Read-only Git access to the mirror: ancestry, blobs, trees, diffs (one subprocess site).

Git topology is the authority for ancestry and blobs (spec §6, §7.3). The
mirror is a bare ``--mirror`` clone mounted read-only; every call is a
read (``rev-list``, ``rev-parse``, ``cat-file``, ``ls-tree``, ``diff``,
``log``) with ``safe.directory`` for the trusted mount and the fixed capsule
environment. The executable resolves through
``git_subprocess.verification_git_executable`` (S040's binding) and every
capsule stage asserts the mirror's branch ref unchanged at exit.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from docspectra_capstone.dataset_maker._io import DatasetMakerError, sha256_bytes
from docspectra_capstone.git_subprocess import parse_cat_file_batch, verification_git_executable

_GIT_ENV = {"PATH": "/usr/bin:/bin:/usr/local/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TZ": "UTC",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
_LOG_FORMAT = "%H%x1f%P%x1f%cI%x1f%aI%x1f%s%x1f%b%x1e"


@dataclass(frozen=True)
class Commit:
    sha: str
    parents: tuple[str, ...]
    committer_at: str
    author_at: str
    subject: str
    body: str


class GitStore:
    def __init__(self, mirror: Path) -> None:
        self.mirror = Path(mirror)
        if not self.mirror.is_dir():
            raise DatasetMakerError(f"mirror-missing:{self.mirror}")

    def _run(self, *arguments: str, stdin: bytes | None = None, binary: bool = False) -> bytes:
        env = dict(_GIT_ENV)
        if os.environ.get("DOCSPECTRA_GIT_EXECUTABLE"):
            env["DOCSPECTRA_GIT_EXECUTABLE"] = os.environ["DOCSPECTRA_GIT_EXECUTABLE"]
        completed = subprocess.run([verification_git_executable(), "-c", f"safe.directory={self.mirror}", "-c",
                                    "core.longpaths=true", "-C", str(self.mirror), *arguments],
                                   check=False, input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=600)
        if completed.returncode != 0:
            raise DatasetMakerError(f"git:{arguments[0]}:{completed.stderr.decode('utf-8', 'replace').strip()[:300]}")
        return completed.stdout

    def text(self, *arguments: str) -> str:
        return self._run(*arguments).decode("utf-8", "replace").strip()

    def rev_parse(self, ref: str) -> str:
        value = self.text("rev-parse", "--verify", f"{ref}^{{commit}}")
        if not re.match(r"^[0-9a-f]{40}$", value):
            raise DatasetMakerError(f"git-rev-parse:{ref}")
        return value

    def tree_of(self, sha: str) -> str:
        return self.text("rev-parse", f"{sha}^{{tree}}")

    def ref_exists(self, ref: str) -> bool:
        try:
            self.text("rev-parse", "--verify", "--quiet", ref)
            return True
        except DatasetMakerError:
            return False

    def commit(self, sha: str) -> Commit:
        rows = self._log(["-1", sha])
        if not rows:
            raise DatasetMakerError(f"git-commit-missing:{sha}")
        return rows[0]

    def _log(self, arguments: list[str], paths: Iterable[str] = ()) -> list[Commit]:
        out = self._run("log", f"--format={_LOG_FORMAT}", *arguments, "--", *paths).decode("utf-8", "replace")
        commits = []
        for chunk in out.split("\x1e"):
            chunk = chunk.strip("\n")
            if not chunk.strip():
                continue
            sha, parents, committer_at, author_at, subject, body = (chunk.split("\x1f") + [""] * 6)[:6]
            commits.append(Commit(sha.strip(), tuple(p for p in parents.split() if p), _to_utc(committer_at),
                                  _to_utc(author_at), subject, body))
        return commits

    def first_parent_frame(self, tip: str, window_start: str) -> list[Commit]:
        """Walk first-parent from ``tip``; stop at the first commit whose committer time is < ``window_start``
        (nothing beyond it is in the frame even if younger: committer times are not monotone, spec §6.1)."""
        frame: list[Commit] = []
        for commit in self._log(["--first-parent", tip]):
            if commit.committer_at < window_start:
                break
            frame.append(commit)
        return frame

    def first_parent_commit_at_or_before(self, tip: str, cutoff: str) -> Commit | None:
        """D0 under the repository-source exposure model: the first first-parent commit (from the tip) whose
        committer time is ≤ the cutoff (``commit_time_proxy``)."""
        for commit in self._log(["--first-parent", tip]):
            if commit.committer_at <= cutoff:
                return commit
        return None

    def changed_paths(self, base: str, head: str) -> list[str]:
        out = self.text("diff", "--name-only", "-M", base, head)
        return [line for line in out.splitlines() if line]

    def diff(self, base: str, head: str, paths: Iterable[str] = ()) -> str:
        return self._run("diff", "-M", "--no-color", base, head, "--", *paths).decode("utf-8", "replace")

    def ls_tree(self, sha: str, root: str) -> dict[str, str]:
        """``path -> blob id`` for every regular file under ``root`` at ``sha`` (bare repo, no checkout)."""
        out = self.text("ls-tree", "-r", "-z", sha, "--", root) if root else self.text("ls-tree", "-r", "-z", sha)
        result: dict[str, str] = {}
        for entry in out.split("\0"):
            if not entry:
                continue
            meta, path = entry.split("\t", 1)
            mode, kind, blob = meta.split()
            if kind == "blob" and mode in ("100644", "100755"):
                result[path] = blob
        return result

    def blobs(self, blob_ids: list[str]) -> list[bytes]:
        if not blob_ids:
            return []
        stdin = ("\n".join(blob_ids) + "\n").encode("ascii")
        return parse_cat_file_batch(self._run("cat-file", "--batch", stdin=stdin), blob_ids)

    def show_file(self, sha: str, path: str) -> bytes | None:
        try:
            return self._run("show", f"{sha}:{path}")
        except DatasetMakerError:
            return None

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        try:
            self._run("merge-base", "--is-ancestor", ancestor, descendant)
            return True
        except DatasetMakerError:
            return False

    def commits_touching(self, frame: list[Commit], root: str, scope: str) -> dict[str, list[str]]:
        """``sha -> touched scope paths`` for the frame's commits whose first-parent diff touches the scope."""
        if not frame:
            return {}
        newest = frame[0].sha
        wanted = {c.sha for c in frame}
        out = self._run("log", "--first-parent", f"-{len(frame)}", "--format=%x00%H", "--name-only",
                        "--diff-merges=first-parent", newest, "--", root).decode("utf-8", "replace")
        by_sha: dict[str, list[str]] = {}
        current = None
        for line in out.splitlines():
            if line.startswith(chr(0)):
                current = line[1:].strip()
                by_sha.setdefault(current, [])
            elif line.strip() and current:
                by_sha[current].append(line.strip())
        return {sha: sorted(p for p in paths if matches_scope(p, scope))
                for sha, paths in by_sha.items() if sha in wanted and any(matches_scope(p, scope) for p in paths)}


def matches_scope(path: str, scope: str) -> bool:
    """``docs/**/*.md``-style scope: ``**/`` matches zero or more directories, ``*`` never crosses ``/``."""
    pattern = re.escape(scope).replace(re.escape("**/"), "(?:.*/)?").replace(re.escape("*"), "[^/]*")
    return re.fullmatch(pattern, path) is not None


def _to_utc(value: str) -> str:
    """``%cI`` gives ISO-8601 with an offset; normalize to RFC 3339 ``Z``."""
    value = value.strip()
    if not value:
        return ""
    if value.endswith("Z"):
        return value
    match = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})([+-])(\d{2}):(\d{2})$", value)
    if not match:
        raise DatasetMakerError(f"git-time:{value}")
    import datetime as _dt
    base = _dt.datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S")
    offset = _dt.timedelta(hours=int(match.group(3)), minutes=int(match.group(4)))
    utc = base - offset if match.group(2) == "+" else base + offset
    return utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def scope_manifest(store: GitStore, sha: str, root: str, scope: str) -> dict:
    """Every path under the scope at the revision with blob id and sha256 (canonical, self-hashed by the caller)."""
    tree = store.ls_tree(sha, root)
    paths = sorted(p for p in tree if matches_scope(p, scope))
    contents = store.blobs([tree[p] for p in paths])
    entries = [{"path": p, "blob": tree[p], "sha256": sha256_bytes(c), "size_bytes": len(c)}
               for p, c in zip(paths, contents)]
    return {"schema_version": "docspectra.dataset_maker_scope_manifest.v1", "revision": sha,
            "tree": store.tree_of(sha), "root": root, "scope": scope, "entries": entries,
            "excluded_non_scope": sorted(p for p in tree if not matches_scope(p, scope))}
