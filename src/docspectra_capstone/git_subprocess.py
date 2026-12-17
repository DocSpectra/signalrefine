"""Exact Git executable binding for verification descendants."""

from __future__ import annotations

import os
from pathlib import Path


def verification_git_executable() -> str:
    """Use the admitted absolute Git when bound, otherwise preserve normal CLI use."""

    value = os.environ.get("DOCSPECTRA_GIT_EXECUTABLE")
    if value is None:
        return "git"
    candidate = Path(value)
    if not candidate.is_absolute():
        raise RuntimeError("bound Git executable is not absolute")
    return str(candidate)


def parse_cat_file_batch(stream: bytes, names: list[str]) -> list[bytes]:
    """Parse ``git cat-file --batch`` output for ``names`` (one object per input line, in order).

    Each object is ``<oid> <type> <size>\n<content>\n``; a missing object is
    ``<name> missing\n``. The contents are returned in input order; a missing
    or non-blob object raises ``ValueError`` naming the input (never its bytes).
    S023: the materializer and the index inventory read every blob of a
    snapshot through one batch instead of one subprocess per file.
    """
    contents: list[bytes] = []
    offset = 0
    for name in names:
        newline = stream.find(b"\n", offset)
        if newline < 0:
            raise ValueError(f"git cat-file batch ended before {name}")
        header = stream[offset:newline].decode("utf-8", errors="replace").split(" ")
        if len(header) == 2 and header[1] == "missing":
            raise ValueError(f"git object missing: {name}")
        if len(header) != 3 or header[1] != "blob" or not header[2].isdigit():
            raise ValueError(f"git cat-file batch header unexpected for {name}")
        size = int(header[2])
        start = newline + 1
        end = start + size
        if len(stream) < end + 1 or stream[end:end + 1] != b"\n":
            raise ValueError(f"git cat-file batch content truncated for {name}")
        contents.append(stream[start:end])
        offset = end + 1
    if stream[offset:]:
        raise ValueError("git cat-file batch carried unexpected trailing output")
    return contents

