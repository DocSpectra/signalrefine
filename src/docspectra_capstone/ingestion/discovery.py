"""Deterministic Markdown discovery within a validated documentation root."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from .source import IngestionError

MARKDOWN_SUFFIXES = {".md", ".markdown"}
DEFAULT_EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "__pycache__",
    "_build",
    "build",
    "dist",
    "node_modules",
    "site",
    "venv",
}


def _matches(path: str, pattern: str) -> bool:
    normalized = pattern.replace("\\", "/").lstrip("./")
    if normalized in {"*", "**", "**/*"}:
        return True
    if PurePosixPath(path).match(normalized):
        return True
    if normalized.startswith("**/"):
        return PurePosixPath(path).match(normalized[3:])
    return False


def discover_markdown_files(
    docs_root: Path,
    *,
    include_globs: list[str],
    exclude_globs: list[str],
) -> list[Path]:
    """Select path-contained Markdown files with include-then-exclude rules."""

    root = docs_root.resolve()
    selected: list[Path] = []
    for path in docs_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in MARKDOWN_SUFFIXES:
            continue
        relative = path.relative_to(docs_root)
        parts = relative.parts[:-1]
        if any(
            part.startswith(".")
            or part.lower() in DEFAULT_EXCLUDED_DIRECTORIES
            for part in parts
        ):
            continue
        normalized = relative.as_posix()
        if not any(_matches(normalized, pattern) for pattern in include_globs):
            continue
        if any(_matches(normalized, pattern) for pattern in exclude_globs):
            continue
        resolved = path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise IngestionError(
                f"selected path escapes docs_root: {normalized}"
            ) from error
        selected.append(path)
    selected.sort(key=lambda item: item.relative_to(docs_root).as_posix())
    if not selected:
        raise IngestionError("no supported Markdown files were selected")
    return selected
