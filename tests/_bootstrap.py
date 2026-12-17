"""Test-only bootstrap and admitted capsule scratch helpers."""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE_ROOT))

EXPECTED_CAPSULE_TEST_SCRATCH_PARENT = Path("/workspace/scratch/tmp")
CAPSULE_TEST_FIXTURE_MARKER = ".docspectra-test-fixture.json"


def admitted_capsule_test_scratch_parent() -> Path:
    """Return the exact registered capsule TMPDIR or fail before creation."""

    configured_parent = os.environ.get("TMPDIR")
    if configured_parent is None:
        raise RuntimeError("TMPDIR is required for capsule test fixture scratch")
    candidate = Path(configured_parent)
    if not candidate.is_absolute():
        raise RuntimeError("TMPDIR must be an absolute path")
    if configured_parent != str(EXPECTED_CAPSULE_TEST_SCRATCH_PARENT):
        raise RuntimeError(
            "TMPDIR must be exactly "
            f"{EXPECTED_CAPSULE_TEST_SCRATCH_PARENT}, got {configured_parent}"
        )
    try:
        parent = candidate.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError("TMPDIR must resolve to an accessible directory") from exc
    if parent != EXPECTED_CAPSULE_TEST_SCRATCH_PARENT or not parent.is_dir():
        raise RuntimeError("TMPDIR is outside the admitted capsule scratch contract")
    if not os.access(parent, os.R_OK | os.W_OK | os.X_OK):
        raise RuntimeError("TMPDIR is not accessible for capsule test fixture scratch")
    return parent


@contextmanager
def capsule_test_scratch_directory(owner: str) -> Iterator[Path]:
    """Create one marker-attributable child and remove that exact child."""

    if not owner or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789-"
        for character in owner
    ):
        raise ValueError("capsule test fixture owner must be lowercase kebab-case")
    parent = admitted_capsule_test_scratch_parent()
    fixture_id = uuid.uuid4().hex
    child = parent / f"docspectra-{owner}-{fixture_id}"
    child.mkdir(mode=0o700)
    try:
        marker = {
            "schema_version": "docspectra.test_fixture_marker.v1",
            "owner": owner,
            "fixture_id": fixture_id,
        }
        with (child / CAPSULE_TEST_FIXTURE_MARKER).open(
            "x", encoding="utf-8", newline="\n"
        ) as stream:
            json.dump(marker, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
    except BaseException:
        shutil.rmtree(child)
        raise
    try:
        yield child
    finally:
        shutil.rmtree(child)
