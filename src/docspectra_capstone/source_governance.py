"""Nominal source contracts: a local Git clone at one exact commit.

This module is side-effect free.  It owns the typed repository path and
commit values the direct lane and ``run-workflow`` bind a source by.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


def _require_lower_hex(value: str, *, lengths: tuple[int, ...], label: str) -> None:
    """Validate one exact lowercase hexadecimal identity at a typed edge."""

    if (
        type(value) is not str
        or len(value) not in lengths
        or re.fullmatch(r"[0-9a-f]+", value) is None
    ):
        raise ValueError(f"{label}-invalid")


@dataclass(frozen=True)
class _GitCommitValue:
    """Implementation base for role-specific SHA-1 Git commit identities."""

    value: str
    _label: ClassVar[str] = "git-commit"

    def __post_init__(self) -> None:
        _require_lower_hex(self.value, lengths=(40,), label=self._label)


class SourceCommit(_GitCommitValue):
    """Exact upstream source commit expected by the scientific workflow."""

    _label = "source-commit"


@dataclass(frozen=True)
class RepositoryPath:
    """Absolute host/capsule repository path for the repository source mode."""

    value: Path

    def __post_init__(self) -> None:
        # ``Path`` constructs the platform-specific concrete Path subclass.
        if not isinstance(self.value, Path) or not self.value.is_absolute():
            raise ValueError("repository-path-invalid")


@dataclass(frozen=True)
class RepositorySource:
    """Exact repository source selected for a local development workflow."""

    repository_path: RepositoryPath
    expected_commit: SourceCommit

    def __post_init__(self) -> None:
        if (
            type(self.repository_path) is not RepositoryPath
            or type(self.expected_commit) is not SourceCommit
        ):
            raise TypeError("repository-source-domain-substitution")
