"""Strict, non-qualifying projection for one registered development module.

This module owns content identity and durable evidence only.  The launcher owns
the public operation and ``portable_verification`` owns the capsule unittest
ingress; neither qualification evidence nor a run card is involved here.
"""
from __future__ import annotations

import hashlib
import ast
import json
import os
import stat
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as xml
from pathlib import Path
from datetime import UTC, datetime, timedelta
from typing import Any, Mapping

from docspectra_capstone.git_subprocess import verification_git_executable
from docspectra_capstone.registry import load_registry

SCHEMA = "docspectra.development_result.v1"
MANIFEST_SCHEMA = "docspectra.development_manifest.v1"
MODULE_SCHEMA = "docspectra.development_module_result.v1"
SYNTHETIC_MODULE_SCHEMA = "docspectra.development_synthetic_module_result.v1"
FAILURE_INDEX_SCHEMA = "docspectra.development_failure_index.v1"
FAILURE_SCHEMA = "docspectra.development_failure.v1"
JUNIT_SCHEMA = "docspectra.development_junit.v1"
_ADMITTED_UNTRACKED_PREFIXES = ("src/", "tests/", "scripts/", "configs/", "schemas/", "verification/", "execution/")
_FRAME = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+)')
_CONFORMANCE = re.compile(r"layered-conformance:(\{[^\r\n]+\})")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value) + b"\n")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_process(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [verification_git_executable(), "-C", str(root), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def _git(root: Path, *args: str) -> str | None:
    completed = _git_process(root, *args)
    return completed.stdout.strip() if completed.returncode == 0 else None


def _create_development_bundle(root: Path, destination: Path) -> None:
    """Export the repository's real signed HEAD for capsule-private use."""

    if destination.exists():
        raise ValueError("development-git-bundle-preexists")
    created = _git_process(root, "bundle", "create", str(destination), "HEAD")
    if created.returncode != 0 or not destination.is_file():
        raise ValueError(
            "development-git-bundle-create-failed:"
            f"{created.returncode}:{_bounded(created.stderr, 512)}"
        )
    verified = _git_process(root, "bundle", "verify", str(destination))
    if verified.returncode != 0:
        raise ValueError(
            "development-git-bundle-verify-failed:"
            f"{verified.returncode}:{_bounded(verified.stderr, 512)}"
        )


def _registered_module_count(root: Path, module: str) -> int:
    registry = load_registry(root)
    matches = [
        value
        for group in registry.get("groups", [])
        if isinstance(group, Mapping)
        for modules in (group.get("modules"),)
        if isinstance(modules, Mapping)
        for name, value in modules.items()
        if name == module and type(value) is int
    ]
    if len(matches) != 1:
        raise ValueError(f"development-module-registry-owner-count:{module}:{len(matches)}")
    return matches[0]


def _cleanup_scratch(scratch: Path, *, attempts: int = 3, delay: float = 0.05) -> bool:
    """Remove one host-owned scratch mount after transient Windows release races."""

    if attempts < 1:
        raise ValueError("development-cleanup-attempts-invalid")
    for attempt in range(attempts):
        try:
            shutil.rmtree(scratch)
        except OSError:
            if not scratch.exists():
                return True
            if attempt + 1 < attempts:
                time.sleep(delay)
                continue
            return False
        return not scratch.exists()
    return False


def _bounded(value: object, limit: int = 2048) -> str:
    text = str(value)
    return text[-limit:]


def _inventory(root: Path) -> dict[str, Any]:
    tracked = _git(root, "ls-files", "-z")
    status = _git(root, "status", "--porcelain=v1", "-z")
    if tracked is None or status is None:
        raise ValueError("development-git-inventory-unavailable")
    paths = {path for path in tracked.split("\0") if path}
    status_records: list[dict[str, str]] = []
    for raw in (entry for entry in status.split("\0") if entry):
        if len(raw) < 3:
            raise ValueError("development-git-status-malformed")
        code, path = raw[:2], raw[3:]
        if not path:
            raise ValueError("development-git-status-path-missing")
        status_records.append({"code": code, "path": path.replace("\\", "/")})
        if code == "??":
            if not path.startswith(_ADMITTED_UNTRACKED_PREFIXES):
                raise ValueError(f"development-untracked-content-prohibited:{path}")
            paths.add(path)
    entries: list[dict[str, str]] = []
    for relative in sorted(paths):
        source = root / relative
        if not source.is_file() or source.is_symlink() or ".git" in Path(relative).parts:
            raise ValueError(f"development-source-path-invalid:{relative}")
        entries.append({"path": relative.replace("\\", "/"), "sha256": _sha(source)})
    return {
        "schema_version": MANIFEST_SCHEMA,
        "files": entries,
        "content_sha256": hashlib.sha256(_canonical(entries)).hexdigest(),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_tree": _git(root, "rev-parse", "HEAD^{tree}"),
        "git_status": status_records,
    }


def snapshot(root: Path, destination: Path) -> dict[str, Any]:
    """Materialize exactly the manifest, omitting git and generated state."""
    manifest = _inventory(root)
    for entry in manifest["files"]:
        relative = entry["path"]
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
        if _sha(target) != entry["sha256"]:
            raise ValueError(f"development-snapshot-hash-mismatch:{relative}")
        target.chmod(0o444)
    return manifest


def _validate_manifest(document: Mapping[str, Any]) -> None:
    _require_exact_keys(document, {"schema_version", "files", "content_sha256", "git_commit", "git_tree", "git_status"}, "manifest")
    if document["schema_version"] != MANIFEST_SCHEMA or not isinstance(document["files"], list) or not re.fullmatch(r"[0-9a-f]{64}", str(document["content_sha256"])):
        raise ValueError("development-manifest-schema-invalid")
    if not all(isinstance(entry, dict) and set(entry) == {"path", "sha256"} and isinstance(entry["path"], str) and re.fullmatch(r"[0-9a-f]{64}", str(entry["sha256"])) for entry in document["files"]):
        raise ValueError("development-manifest-entry-invalid")
    if not isinstance(document["git_status"], list) or not all(isinstance(entry, dict) and set(entry) == {"code", "path"} and isinstance(entry["code"], str) and isinstance(entry["path"], str) for entry in document["git_status"]):
        raise ValueError("development-manifest-status-invalid")
    paths = [entry.get("path") for entry in document["files"]]
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise ValueError("development-manifest-order-invalid")


def content_is_stale(manifest: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Pure seam used by tests and the runtime after snapshot materialization."""
    _validate_manifest(manifest)
    _validate_manifest(current)
    return manifest["content_sha256"] != current["content_sha256"]


def _require_exact_keys(value: Mapping[str, Any], keys: set[str], label: str) -> None:
    if set(value) != keys:
        raise ValueError(f"development-{label}-schema-invalid")


def _failure_from_detail(module: str, detail: Mapping[str, Any]) -> dict[str, Any]:
    required = {"test_id", "classification", "exception", "message", "frames"}
    _require_exact_keys(detail, required, "portable-failure")
    if detail["classification"] not in {"assertion", "error", "import", "collection", "infrastructure", "cleanup"}:
        raise ValueError("development-failure-classification-invalid")
    message = _bounded(detail["message"])
    frames = [_bounded(frame, 512) for frame in detail["frames"][-12:]]
    source_file: str | None = None
    source_line: int | None = None
    for frame in reversed(frames):
        match = _FRAME.search(frame)
        if match:
            source_file, source_line = match.group("file"), int(match.group("line"))
            break
    conformance: dict[str, Any] = {}
    match = _CONFORMANCE.search(message)
    if match:
        try:
            candidate = json.loads(match.group(1))
            if isinstance(candidate, dict) and set(candidate) == {"command", "expected", "family", "field", "layer", "observed"}:
                conformance = candidate
        except json.JSONDecodeError:
            pass
    return {
        "schema_version": FAILURE_SCHEMA, "module": module, "test_id": detail["test_id"],
        "classification": detail["classification"], "exception": _bounded(detail["exception"], 256),
        "message": message, "frames": frames, "family": conformance.get("family"),
        "layer": conformance.get("layer"), "field": conformance.get("field"),
        "command": conformance.get("command"), "expected": conformance.get("expected"),
        "observed": conformance.get("observed"), "source_file": source_file,
        "source_line": source_line,
    }


def _validate_module(document: Mapping[str, Any], module: str, expected_count: int) -> None:
    required = {"schema_version", "module_path", "module_sha256", "static_test_ids_digest", "observed_test_ids_digest", "observed_count", "subprocess_exit_code", "status", "failure_count", "error_count", "skip_count", "expected_failure_count", "unexpected_success_count", "failing_test_ids", "failure_test_ids", "error_test_ids", "failure_details", "failures", "timeout", "duration_seconds", "manifest_hash"}
    _require_exact_keys(document, required, "module-result")
    if document["schema_version"] != "docspectra.portable_verification_module_result.v1" or document["module_path"] != module:
        raise ValueError("development-module-identity-invalid")
    for key in ("module_sha256", "static_test_ids_digest", "observed_test_ids_digest", "manifest_hash"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(document[key])):
            raise ValueError("development-module-hash-invalid")
    if document["status"] not in {"passed", "failed", "expected_failure", "timeout"} or type(document["timeout"]) is not bool:
        raise ValueError("development-module-status-invalid")
    if any(type(document[key]) is not int or document[key] < 0 for key in ("subprocess_exit_code", "failure_count", "error_count", "skip_count", "expected_failure_count", "unexpected_success_count")):
        raise ValueError("development-module-count-invalid")
    if type(document["observed_count"]) is not int or document["observed_count"] < 0:
        raise ValueError("development-module-observed-count-invalid")
    if not isinstance(document["failures"], list) or not isinstance(document["failure_details"], list) or document["failure_count"] + document["error_count"] != len(document["failure_details"]):
        raise ValueError("development-module-failure-details-invalid")


def _collection_count_failure(module: str, expected_count: int, observed_count: int) -> dict[str, Any] | None:
    if observed_count == expected_count:
        return None
    return {
        "schema_version": FAILURE_SCHEMA,
        "module": module,
        "test_id": None,
        "classification": "collection",
        "exception": "DevelopmentCollectionIncomplete",
        "message": (
            "development-module-result-count:"
            f"declared={expected_count}:observed={observed_count}"
        ),
        "frames": [],
        "family": None,
        "layer": None,
        "field": "observed_count",
        "command": None,
        "expected": expected_count,
        "observed": observed_count,
        "source_file": None,
        "source_line": None,
    }


def _validate_synthetic_module(document: Mapping[str, Any], module: str) -> None:
    _require_exact_keys(document, {"schema_version", "module_path", "observed_count", "failure_count", "error_count", "failures"}, "synthetic-module-result")
    if document["schema_version"] != SYNTHETIC_MODULE_SCHEMA or document["module_path"] != module:
        raise ValueError("development-synthetic-module-identity-invalid")
    if document["observed_count"] != 0 or document["failure_count"] != 0 or document["error_count"] != 1 or not isinstance(document["failures"], list):
        raise ValueError("development-synthetic-module-schema-invalid")


def _validate_failure_index(document: Mapping[str, Any]) -> None:
    _require_exact_keys(document, {"schema_version", "failure_ids", "count"}, "failure-index")
    if document["schema_version"] != FAILURE_INDEX_SCHEMA or type(document["count"]) is not int or not isinstance(document["failure_ids"], list):
        raise ValueError("development-failure-index-schema-invalid")
    identifiers = document["failure_ids"]
    if document["count"] != len(identifiers) or identifiers != sorted(identifiers) or len(identifiers) != len(set(identifiers)) or any(not isinstance(identifier, str) or re.fullmatch(r"F[0-9]{3}", identifier) is None for identifier in identifiers):
        raise ValueError("development-failure-index-order-invalid")


def _write_junit(path: Path, module: str, tests: int, failures: list[Mapping[str, Any]], errors: int) -> None:
    suite = xml.Element("testsuite", {"name": module, "tests": str(tests), "failures": str(sum(item["classification"] == "assertion" for item in failures)), "errors": str(errors), "schema_version": JUNIT_SCHEMA})
    for item in failures:
        case = xml.SubElement(suite, "testcase", {"name": str(item["test_id"] or "collection")})
        child = xml.SubElement(case, "failure" if item["classification"] == "assertion" else "error", {"type": str(item["classification"])})
        child.text = str(item["message"])
    xml.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def _validate_result(document: Mapping[str, Any]) -> None:
    _require_exact_keys(document, {"schema_version", "run_id", "status", "exit_code", "content_sha256", "modules", "tests", "failures", "errors", "failure_ids", "duration_ms", "module", "cleanup_green", "stale_content"}, "result")
    if document["schema_version"] != SCHEMA or document["status"] not in {"passed", "failed", "error"}:
        raise ValueError("development-result-schema-invalid")
    if document["exit_code"] != {"passed": 0, "failed": 1, "error": 2}[document["status"]]:
        raise ValueError("development-result-exit-code-invalid")
    if any(type(document[key]) is not int or document[key] < 0 for key in ("modules", "tests", "failures", "errors", "duration_ms")):
        raise ValueError("development-result-count-invalid")


def _validate_failure(document: Mapping[str, Any]) -> None:
    _require_exact_keys(document, {"schema_version", "failure_id", "module", "test_id", "classification", "exception", "message", "frames", "family", "layer", "field", "command", "expected", "observed", "source_file", "source_line", "stdout_path", "stderr_path", "stdout_sha256", "stderr_sha256"}, "failure")
    if document["schema_version"] != FAILURE_SCHEMA or not re.fullmatch(r"F[0-9]{3}", str(document["failure_id"])):
        raise ValueError("development-failure-schema-invalid")
    if document["source_line"] is not None and (type(document["source_line"]) is not int or document["source_line"] < 1):
        raise ValueError("development-failure-source-line-invalid")


def _answer_source_inventory(root: Path) -> list[dict[str, str]]:
    """Admit regular immutable answer assets without importing evaluator code."""
    for ancestor in (root, *root.parents):
        info = ancestor.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("development-ra-answer-link")
    if not root.is_dir() or any(char in str(root) for char in (",", "\n", "\r", "\0")):
        raise ValueError("development-ra-answer-root-invalid")
    entries = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("development-ra-answer-link")
            if name in files:
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("development-ra-answer-file-invalid")
                entries.append({"path": path.relative_to(root).as_posix(), "sha256": _sha(path)})
    names = {entry["path"] for entry in entries}
    if not {"answer_pairs.v1.jsonl", "bertscore_provider.v1.json", "bertscore_scores.v1.json"} <= names:
        raise ValueError("development-ra-answer-incomplete")
    return sorted(entries, key=lambda item: item["path"])


def fixture_reuse_preflight(root: Path, module: str, *, modified_since: str | None = None) -> dict[str, Any]:
    """Read-only advisory scan: never import fixtures or certify runtime safety.

    Follow local test-module imports, including aliases, and expose inherited
    scratch globals and class-level setup dependencies before paying for Docker.
    Mtimes prioritize recent edits; hashes bind all inspected dependencies.
    """
    root = root.resolve(strict=True)
    cutoff = datetime.now(UTC) - timedelta(days=1) if modified_since is None else datetime.fromisoformat(
        modified_since.replace('Z', '+00:00'))
    if cutoff.tzinfo is None:
        raise ValueError("fixture-preflight-cutoff-timezone-required")
    if not re.fullmatch(r"tests/[A-Za-z0-9_/-]+\.py", module):
        raise ValueError("development-module-invalid")
    pending, seen, records = [module], set(), []
    while pending:
        relative = pending.pop(0)
        if relative in seen:
            continue
        seen.add(relative)
        path = root / relative
        if not path.resolve(strict=True).is_relative_to(root) or path.is_symlink():
            raise ValueError("fixture-preflight-source-outside-root")
        content = path.read_bytes()
        source = content.decode('utf-8-sig')
        tree = ast.parse(source, filename=relative)
        imports, globals_used, dependencies = [], [], set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module or '']
                for name in names:
                    candidates = [path.parent / (name.replace('.', '/') + '.py'),
                        root / 'tests' / (name.replace('.', '/') + '.py')]
                    target = next((candidate for candidate in candidates if candidate.is_file()
                        and candidate.resolve().is_relative_to(root / 'tests')), None)
                    if target is not None and target.name.startswith('test_'):
                        target_relative = target.relative_to(root).as_posix()
                        imports.append({'line': node.lineno, 'source': target_relative,
                            'statement': ast.get_source_segment(source, node)})
                        pending.append(target_relative)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'cls':
                dependencies.add(node.attr)
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                statement = ast.get_source_segment(source, node) or ''
                if any(token in statement for token in ('SCRATCH', 'TMPDIR', 'tempfile', '.tmp', '/workspace')):
                    globals_used.append({'line': node.lineno, 'statement': statement})
        records.append({'source': relative, 'sha256': hashlib.sha256(content).hexdigest(),
            'modified_at_utc': datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
            'modified_since_cutoff': path.stat().st_mtime >= cutoff.timestamp(),
            'fixture_imports': imports, 'scratch_globals': globals_used,
            'class_setup_dependencies': sorted(dependencies)})
    return {'schema_version': 'docspectra.fixture_reuse_preflight.v1', 'module': module,
        'modified_since_utc': cutoff.astimezone(UTC).isoformat(),
        'older_dependencies_included': True,
        'advisory_only': True, 'imports_executed': False,
        'review_required': any(row['fixture_imports'] for row in records),
        'review_steps': ['Check each reused helper uses admitted TMPDIR in this caller.',
            'Check classmethod setup dependencies are initialized on the class receiving the call.',
            'Review local scratch rebinding explicitly; this static report does not prove runtime safety.'],
        'sources': sorted(records, key=lambda row: (not row['modified_since_cutoff'], row['source']))}


def _transport_source_inventory(root: Path) -> list[dict[str, str]]:
    """Inventory one native publication; scientific admission stays with its owner."""
    if not root.is_absolute() or any(ord(char) < 32 or char == ',' for char in str(root)):
        raise ValueError("development-transport-source-root-invalid")
    for path in (root, *root.parents):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("development-transport-source-link")
    if not root.is_dir():
        raise ValueError("development-transport-source-root-invalid")
    entries = []
    for path in sorted(root.iterdir()):
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400
                or not re.fullmatch(r"[0-9a-f]{64}(?:\.tar|\.source\.json)", path.name)):
            raise ValueError("development-transport-source-file-invalid")
        entries.append({"path": path.name, "sha256": _sha(path)})
    if (len(entries) != 2 or sum(row['path'].endswith('.tar') for row in entries) != 1
            or sum(row['path'].endswith('.source.json') for row in entries) != 1):
        raise ValueError("development-transport-source-inventory-invalid")
    return entries


def _evaluator_owner_source_inventory(root: Path) -> list[dict[str, str]]:
    """Hash one read-only evaluator-owner carrier without interpreting its bytes."""
    if not root.is_absolute() or any(ord(char) < 32 or char == ',' for char in str(root)):
        raise ValueError("development-evaluator-source-root-invalid")
    for path in (root, *root.parents):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("development-evaluator-source-link")
    if not root.is_dir():
        raise ValueError("development-evaluator-source-root-invalid")
    entries = []
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("development-evaluator-source-link")
        if stat.S_ISREG(info.st_mode):
            entries.append({"path": path.relative_to(root).as_posix(), "sha256": _sha(path)})
        elif not stat.S_ISDIR(info.st_mode):
            raise ValueError("development-evaluator-source-file-invalid")
    if not entries:
        raise ValueError("development-evaluator-source-inventory-invalid")
    return entries


def run_development_module(
    *, root: Path, module: str, run_root: Path, image: str, docker: str,
    ra_export: bool = False, ra_validate_input: Path | None = None,
    ra_validate_output: Path | None = None, ra_operator_script: Path | None = None,
    ra_image_receipt: Path | None = None, ra_calibration_source: Path | None = None,
    ra_answer_source: Path | None = None, keep_container: bool = False,
    registered_transport_source: Path | None = None,
    evaluator_owner_source: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    snapshot_root, output, scratch = run_root / "snapshot", run_root / "capsule-output", run_root / "scratch"
    answer_inventory = None
    transport_inventory = None
    evaluator_inventory = None
    if registered_transport_source is not None:
        if (module != "tests/test_registered_transport_export.py" or ra_export or
                any(value is not None for value in (ra_validate_input, ra_validate_output,
                    ra_operator_script, ra_image_receipt, ra_calibration_source, ra_answer_source))):
            raise ValueError("development-transport-source-mode-invalid")
        transport_inventory = _transport_source_inventory(registered_transport_source)
        registered_transport_source = registered_transport_source.resolve(strict=True)
        for other in (root.resolve(strict=True), run_root.resolve()):
            if registered_transport_source.is_relative_to(other) or other.is_relative_to(registered_transport_source):
                raise ValueError("development-transport-source-root-overlap")
    if evaluator_owner_source is not None:
        if (module != "tests/test_registered_evaluator_commitments.py" or ra_export
                or registered_transport_source is not None
                or any(value is not None for value in (ra_validate_input, ra_validate_output,
                    ra_operator_script, ra_image_receipt, ra_calibration_source, ra_answer_source))):
            raise ValueError("development-evaluator-source-mode-invalid")
        evaluator_inventory = _evaluator_owner_source_inventory(evaluator_owner_source)
        evaluator_owner_source = evaluator_owner_source.resolve(strict=True)
        for other in (root.resolve(strict=True), run_root.resolve()):
            if evaluator_owner_source.is_relative_to(other) or other.is_relative_to(evaluator_owner_source):
                raise ValueError("development-evaluator-source-root-overlap")
    if ra_answer_source is not None:
        if (not ra_export or module != "tests/test_dual_profile_retrieval.py" or
                any(value is not None for value in (ra_validate_input, ra_validate_output,
                    ra_operator_script, ra_image_receipt, ra_calibration_source))):
            raise ValueError("development-ra-answer-mode-invalid")
        answer_inventory = _answer_source_inventory(ra_answer_source)
        ra_answer_source = ra_answer_source.resolve(strict=True)
        for other in (root.resolve(strict=True), run_root.resolve()):
            if ra_answer_source.is_relative_to(other) or other.is_relative_to(ra_answer_source):
                raise ValueError("development-ra-answer-root-overlap")
    # Reject invalid ingress before advisory fixture IO or creating output.
    # This also preserves the real mode/inventory owner's error attribution
    # when a negative request does not have an admissible test-source tree.
    _write(run_root / "fixture-preflight.json", fixture_reuse_preflight(root, module))
    snapshot_root.mkdir(parents=True); output.mkdir(); scratch.mkdir()
    if answer_inventory is not None:
        _write(run_root / "ra-answer-inventory.json", {"files": answer_inventory})
    if transport_inventory is not None:
        _write(run_root / "registered-transport-inventory.json", {"files": transport_inventory})
    if evaluator_inventory is not None:
        _write(run_root / "evaluator-owner-source-inventory.json", {"files": evaluator_inventory})
    # The capsule's fixed environment binds TMPDIR to this declared writable
    # child.  Materialize it before launch so fixture admission can resolve it
    # strictly without writing beneath the read-only source snapshot.
    (scratch / "tmp").mkdir()
    manifest = snapshot(root, snapshot_root)
    _validate_manifest(manifest)
    _write(run_root / "manifest.json", manifest)
    bundle = run_root / "development-baseline.bundle"
    _create_development_bundle(root, bundle)
    if ra_export:
        (output / ".ra-export-request").write_text(
            "docspectra.ra_export_request.v1\n", encoding="utf-8", newline="\n"
        )
    command = [docker, "run", "--rm", "--network", "none", "--read-only", "--security-opt", "no-new-privileges", "--mount", f"type=bind,src={snapshot_root},dst=/workspace/development-source,readonly", "--mount", f"type=bind,src={bundle},dst=/workspace/development-baseline.bundle,readonly", "--mount", f"type=bind,src={output},dst=/workspace/output", "--mount", f"type=bind,src={scratch},dst=/workspace/scratch", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=256m"]
    if keep_container:
        command.remove("--rm")
        command.extend(["--cidfile", str(run_root / "container.id")])
    if registered_transport_source is not None:
        command.extend(["--mount",
            f"type=bind,src={registered_transport_source},dst=/workspace/registered-transport-source,readonly"])
    if evaluator_owner_source is not None:
        command.extend(["--mount",
            f"type=bind,src={evaluator_owner_source},dst=/workspace/evaluator-owner-source,readonly"])
    if ra_answer_source is not None:
        command.extend([
            "--mount", f"type=bind,src={ra_answer_source},dst=/workspace/ra-answer-source,readonly",
            "--mount", f"type=bind,src={run_root / 'ra-answer-inventory.json'},dst=/workspace/ra-answer-inventory.json,readonly",
        ])
    if ra_calibration_source is not None:
        command.extend([
            "--mount",
            f"type=bind,src={ra_calibration_source.resolve(strict=True)},dst=/workspace/ra-calibration-source,readonly",
        ])
    validation_values = (ra_validate_input, ra_validate_output, ra_operator_script, ra_image_receipt)
    if any(value is not None for value in validation_values):
        if any(value is None for value in validation_values):
            raise ValueError("development-ra-validation-mounts-incomplete")
        command.extend([
            "--env", "DOCSPECTRA_RA_VALIDATE=1",
            "--mount", f"type=bind,src={ra_validate_input.resolve(strict=True)},dst=/workspace/ra-input,readonly",
            "--mount", f"type=bind,src={ra_validate_output.resolve(strict=True)},dst=/workspace/ra-output,readonly",
            "--mount", f"type=bind,src={ra_operator_script.resolve(strict=True)},dst=/workspace/ra-operator.ps1,readonly",
            "--mount", f"type=bind,src={ra_image_receipt.resolve(strict=True)},dst=/workspace/ra-image-receipt.json,readonly",
        ])
    command.extend([image, "development-module", "--source-root", "/workspace/development-source", "--git-bundle", "/workspace/development-baseline.bundle", "--expected-commit", manifest["git_commit"], "--expected-tree", manifest["git_tree"], "--output-root", "/workspace/output", "--scratch-root", "/workspace/scratch", "--module", module])
    completed = subprocess.run(command, capture_output=True, check=False)
    module_dir = run_root / "modules" / module.replace("/", "_").replace(".py", "")
    module_dir.mkdir(parents=True)
    (module_dir / "stdout.bin").write_bytes(completed.stdout); (module_dir / "stderr.bin").write_bytes(completed.stderr)
    expected_count = _registered_module_count(root, module)
    observed_path = output / "development-module.json"
    failures: list[dict[str, Any]] = []
    try:
        observed: dict[str, Any] = json.loads(observed_path.read_text(encoding="utf-8"))
        _validate_module(observed, module, expected_count)
        failures = [_failure_from_detail(module, detail) for detail in observed["failure_details"]]
        collection_failure = _collection_count_failure(module, expected_count, observed["observed_count"])
        if collection_failure is not None:
            failures.append(collection_failure)
    except (OSError, ValueError, json.JSONDecodeError) as exception:
        observed = {"schema_version": SYNTHETIC_MODULE_SCHEMA, "module_path": module, "observed_count": 0, "failure_count": 0, "error_count": 1, "failures": []}
        _validate_synthetic_module(observed, module)
        failures = [{"schema_version": FAILURE_SCHEMA, "module": module, "test_id": None, "classification": "collection", "exception": type(exception).__name__, "message": _bounded(exception), "frames": [], "family": None, "layer": None, "field": None, "command": None, "expected": expected_count, "observed": None, "source_file": None, "source_line": None}]
    _write(module_dir / "result.json", observed)
    stream_fields = {"stdout_path": str((module_dir / "stdout.bin").relative_to(run_root)).replace("\\", "/"), "stderr_path": str((module_dir / "stderr.bin").relative_to(run_root)).replace("\\", "/"), "stdout_sha256": hashlib.sha256(completed.stdout).hexdigest(), "stderr_sha256": hashlib.sha256(completed.stderr).hexdigest()}
    failure_ids: list[str] = []
    for number, item in enumerate(failures, 1):
        identifier = f"F{number:03d}"; failure_ids.append(identifier)
        failure_document = {**item, **stream_fields, "failure_id": identifier}
        _validate_failure(failure_document)
        _write(run_root / "failures" / f"{identifier}.json", failure_document)
    index = {"schema_version": FAILURE_INDEX_SCHEMA, "failure_ids": failure_ids, "count": len(failure_ids)}
    _validate_failure_index(index)
    _write(run_root / "failures" / "index.json", index)
    stale_content = content_is_stale(manifest, _inventory(root))
    if transport_inventory is not None:
        try:
            transport_stable = _transport_source_inventory(registered_transport_source) == transport_inventory
        except (OSError, ValueError):
            transport_stable = False
        _write(run_root / "registered-transport-stability.json", {
            "inventory_sha256": hashlib.sha256(_canonical(transport_inventory)).hexdigest(),
            "stable": transport_stable,
        })
        stale_content = stale_content or not transport_stable
    if evaluator_inventory is not None:
        try:
            evaluator_stable = _evaluator_owner_source_inventory(evaluator_owner_source) == evaluator_inventory
        except (OSError, ValueError):
            evaluator_stable = False
        _write(run_root / "evaluator-owner-source-stability.json", {
            "inventory_sha256": hashlib.sha256(_canonical(evaluator_inventory)).hexdigest(),
            "stable": evaluator_stable,
        })
        stale_content = stale_content or not evaluator_stable
    if answer_inventory is not None:
        try:
            answer_stable = _answer_source_inventory(ra_answer_source) == answer_inventory
        except (OSError, ValueError):
            answer_stable = False
        _write(run_root / "ra-answer-stability.json", {
            "inventory_sha256": hashlib.sha256(_canonical(answer_inventory)).hexdigest(),
            "stable": answer_stable,
        })
        stale_content = stale_content or not answer_stable
    cleanup_green = _cleanup_scratch(scratch)
    tests = int(observed.get("observed_count", 0)); errors = sum(item["classification"] != "assertion" for item in failures)
    non_assertion = any(item["classification"] != "assertion" for item in failures)
    status = "passed" if completed.returncode == 0 and not failures and not stale_content and cleanup_green else ("failed" if completed.returncode == 1 and failures and not non_assertion and not stale_content and cleanup_green else "error")
    exit_code = {"passed": 0, "failed": 1, "error": 2}[status]
    result = {"schema_version": SCHEMA, "run_id": run_root.name, "status": status, "exit_code": exit_code, "content_sha256": manifest["content_sha256"], "modules": 1, "tests": tests, "failures": sum(item["classification"] == "assertion" for item in failures), "errors": errors, "failure_ids": failure_ids, "duration_ms": round((time.perf_counter() - started) * 1000), "module": module, "cleanup_green": cleanup_green, "stale_content": stale_content}
    _validate_result(result)
    _write(run_root / "result.json", result)
    _write_junit(run_root / "junit.xml", module, tests, failures, errors)
    return result
