"""In-capsule development-module runner (the capsule image ENTRYPOINT).

Extracted verbatim from ``portable_verification.py`` in S040 when the
registered lane (the portable-tier operator that shared this file) was
retired.  ``development_verification.run_development_module`` on the host
starts the capsule with ``development-module ...``; this module materializes
the mounted working-tree snapshot over the signed baseline bundle, checks the
registered test count, runs one unittest module in an owned process group,
and writes ``development-module.json``.  No bootstrap, activation, receipt,
or tier semantics: operational development feedback only.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

MODULE_RESULT_SCHEMA = "docspectra.portable_verification_module_result.v1"


FIXED_ENVIRONMENT = {
    "HOME": "/tmp",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONIOENCODING": "utf-8",
    "TMPDIR": "/workspace/scratch/tmp",
    "TZ": "UTC",
}


CAPSULE_PYTHON = "/usr/local/bin/python"


CAPSULE_GIT = "/usr/bin/git"


CAPSULE_COMMAND_TIMEOUT_SECONDS = 60


DEVELOPMENT_TEST_MODULE_TIMEOUT_SECONDS = 600


class PortableVerificationError(ValueError):
    """One fail-closed portable verification contract error."""


@dataclass(frozen=True)
class OwnedCommandResult:
    """One process-group-contained diagnostic subprocess result."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    leaked_process_ids: tuple[int, ...]
    residual_process_ids: tuple[int, ...]
    cleanup_performed: bool
    duration_seconds: float


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def self_hash(value: Mapping[str, Any], field: str = "manifest_hash") -> str:
    return canonical_sha256({key: item for key, item in value.items() if key != field})


def finalize_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    document = dict(value)
    document["manifest_hash"] = self_hash(document)
    return document


def _capsule_command(
    arguments: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path | None = None,
    check: bool,
    capture_output: bool = False,
    text: bool = False,
    encoding: str | None = None,
    timeout_seconds: float = CAPSULE_COMMAND_TIMEOUT_SECONDS,
    owned_process_group: bool = False,
) -> subprocess.CompletedProcess[str] | OwnedCommandResult:
    """Run one bounded, argv-only capsule command with no ambient shell."""

    if type(arguments) not in {list, tuple} or not arguments or any(type(item) is not str for item in arguments):
        raise PortableVerificationError("capsule-command-argv-invalid")
    if arguments[0] not in {CAPSULE_PYTHON, CAPSULE_GIT}:
        raise PortableVerificationError("capsule-command-executable-unpinned")
    if not owned_process_group:
        return subprocess.run(
            list(arguments),
            cwd=cwd,
            env=dict(env),
            check=check,
            capture_output=capture_output,
            text=text,
            encoding=encoding,
            shell=False,
            timeout=timeout_seconds,
        )
    if os.name == "nt":
        raise PortableVerificationError(
            "diagnostic-process-containment-requires-posix-capsule"
        )
    started = time.perf_counter()
    process = subprocess.Popen(
        list(arguments),
        cwd=cwd,
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding=encoding or "utf-8",
        errors="replace",
        shell=False,
        start_new_session=True,
    )
    timed_out = False
    cleanup_performed = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        cleanup_performed = True
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate(timeout=2.0)
    leaked = _process_group_members(process.pid)
    if leaked:
        cleanup_performed = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 2.0
        while _process_group_members(process.pid) and time.monotonic() < deadline:
            time.sleep(0.02)
    residual = _process_group_members(process.pid)
    returncode = 124 if timed_out else int(process.returncode)
    if check and returncode:
        raise subprocess.CalledProcessError(
            returncode,
            list(arguments),
            output=stdout,
            stderr=stderr,
        )
    return OwnedCommandResult(
        returncode=returncode,
        stdout=stdout or "",
        stderr=stderr or "",
        timed_out=timed_out,
        leaked_process_ids=tuple(leaked),
        residual_process_ids=tuple(residual),
        cleanup_performed=cleanup_performed,
        duration_seconds=round(time.perf_counter() - started, 6),
    )


def _process_group_members(process_group_id: int) -> list[int]:
    """Return live Linux processes in one diagnostic-owned process group."""

    members: list[int] = []
    proc = Path("/proc")
    if not proc.is_dir():
        raise PortableVerificationError("diagnostic-procfs-unavailable")
    for candidate in proc.iterdir():
        if not candidate.name.isdecimal():
            continue
        try:
            stat_fields = (candidate / "stat").read_text(encoding="utf-8").split()
            if (
                len(stat_fields) > 4
                and stat_fields[2] != "Z"
                and int(stat_fields[4]) == process_group_id
            ):
                members.append(int(candidate.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
            continue
    return sorted(members)


def _git_argv(repository: Path, *arguments: str) -> list[str]:
    repository_text = repository.as_posix()
    return [CAPSULE_GIT, "-C", repository_text, *arguments]


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    payload = canonical_json_bytes(value) + b"\n"
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


_MODULE_RUNNER = r"""
import hashlib
import importlib
import json
import sys
import time
import unittest
from pathlib import Path
root = Path(sys.argv[1]).resolve(strict=True)
relative = sys.argv[2]
expected_sha = sys.argv[3]
expected_ids_digest = sys.argv[4]
module_name = sys.argv[5]
result_path = Path(sys.argv[6]) if len(sys.argv) == 7 else None
path = (root / relative).resolve(strict=True)
if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
    raise RuntimeError("test-module-bytes-changed-before-import")
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "tests"))
module = importlib.import_module(module_name)
def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item.id()
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
ids = sorted(flatten(suite))
digest = hashlib.sha256(json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
if digest != expected_ids_digest:
    raise RuntimeError("test-module-membership-changed-before-run")
started = time.perf_counter()
result = unittest.TextTestRunner().run(suite)
duration = round(time.perf_counter() - started, 6)
if result.failures or result.errors or result.unexpectedSuccesses:
    status = "failed"
elif result.expectedFailures:
    status = "expected_failure"
else:
    status = "passed"
failing_ids = sorted({
    case.id()
    for case, _detail in [*result.failures, *result.errors, *result.expectedFailures]
} | {case.id() for case in result.unexpectedSuccesses})
if result_path is not None:
    document = {
        "schema_version": "docspectra.portable_verification_module_result.v1",
        "module_path": relative,
        "module_sha256": expected_sha,
        "static_test_ids_digest": expected_ids_digest,
        "observed_test_ids_digest": digest,
        "observed_count": result.testsRun,
        "subprocess_exit_code": 0 if result.wasSuccessful() else 1,
        "status": status,
        "failure_count": len(result.failures),
        "error_count": len(result.errors),
        "skip_count": len(result.skipped),
        "expected_failure_count": len(result.expectedFailures),
        "unexpected_success_count": len(result.unexpectedSuccesses),
        "failing_test_ids": failing_ids,
        "timeout": False,
        "duration_seconds": duration,
    }
    document["manifest_hash"] = hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        stream.write("\n")
raise SystemExit(0 if result.wasSuccessful() else 1)
""".strip()


def _test_module_name(relative: str) -> str:
    path = Path(relative)
    if path.suffix != ".py" or not path.parts or path.parts[0] != "tests":
        raise PortableVerificationError("test-module-path-invalid")
    parts = (*path.parts[1:-1], path.stem)
    if not parts or any(not part.isidentifier() for part in parts):
        raise PortableVerificationError("test-module-import-name-invalid")
    return ".".join(parts)


def _development_module_environment() -> dict[str, str]:
    environment = dict(FIXED_ENVIRONMENT)
    environment.update(
        {
            "DOCSPECTRA_GIT_EXECUTABLE": CAPSULE_GIT,
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "core.longpaths",
            "GIT_CONFIG_VALUE_0": "true",
        }
    )
    return environment


def _materialize_development_repository(
    source_root: Path,
    scratch_root: Path,
    *,
    git_bundle: Path,
    expected_commit: str,
    expected_tree: str,
    environment: Mapping[str, str],
) -> Path:
    """Clone the signed baseline privately, then overlay development bytes."""

    target = scratch_root / "development-repository"
    if target.exists():
        raise PortableVerificationError("development-repository-stale")
    if not git_bundle.is_file() or git_bundle.is_symlink():
        raise PortableVerificationError("development-git-bundle-invalid")
    commands = (
        ("clone", "--quiet", "--no-checkout", git_bundle.as_posix(), target.as_posix()),
        ("config", "core.autocrlf", "false"),
        ("config", "core.filemode", "false"),
        ("checkout", "--quiet", "--detach", expected_commit),
    )
    for index, arguments in enumerate(commands):
        _capsule_command(
            (
                [CAPSULE_GIT, *arguments]
                if index == 0
                else _git_argv(target, *arguments)
            ),
            check=True,
            cwd=scratch_root if index == 0 else target,
            env=environment,
        )
    for revision, expected, label in (
        ("HEAD^{commit}", expected_commit, "commit"),
        ("HEAD^{tree}", expected_tree, "tree"),
    ):
        completed = _capsule_command(
            _git_argv(target, "rev-parse", "--verify", revision),
            check=True,
            cwd=target,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if (
            not isinstance(completed, subprocess.CompletedProcess)
            or completed.stdout.strip() != expected
        ):
            raise PortableVerificationError(
                f"development-repository-{label}-mismatch"
            )
    # The mounted snapshot is immutable evidence, but this private clone is the
    # development execution worktree.  Copy bytes without importing the
    # snapshot's 0444 mode so mutation tests can write to their own copies.
    shutil.copytree(
        source_root,
        target,
        copy_function=shutil.copyfile,
        dirs_exist_ok=True,
    )
    return target


def _development_timeout_document(
    *,
    relative: str,
    module_sha256: str,
    static_test_ids_digest: str,
    completed: OwnedCommandResult,
    timeout_seconds: int = DEVELOPMENT_TEST_MODULE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    if not completed.timed_out or completed.returncode != 124:
        raise PortableVerificationError("development-timeout-result-invalid")
    detail = {
        "test_id": None,
        "classification": "infrastructure",
        "exception": "DevelopmentModuleTimeout",
        "message": (
            "development-module-timeout:"
            f"limit_seconds={timeout_seconds}"
        ),
        "frames": [],
    }
    document = finalize_receipt(
        {
            "schema_version": MODULE_RESULT_SCHEMA,
            "module_path": relative,
            "module_sha256": module_sha256,
            "static_test_ids_digest": static_test_ids_digest,
            "observed_test_ids_digest": static_test_ids_digest,
            "observed_count": 0,
            "subprocess_exit_code": completed.returncode,
            "status": "timeout",
            "failure_count": 0,
            "error_count": 1,
            "skip_count": 0,
            "expected_failure_count": 0,
            "unexpected_success_count": 0,
            "failing_test_ids": [],
            "failure_test_ids": [],
            "error_test_ids": [],
            "failure_details": [detail],
            "timeout": True,
            "duration_seconds": completed.duration_seconds,
        }
    )
    return document


def _cleanup_development_repository(scratch_root: Path) -> None:
    target = scratch_root / "development-repository"
    if target.exists():
        shutil.rmtree(target)
    if target.exists():
        raise PortableVerificationError("development-repository-cleanup-failed")


def _development_module_direct(
    *, source_root: Path, git_bundle: Path, expected_commit: str,
    expected_tree: str, output_root: Path, scratch_root: Path, relative: str
) -> int:
    """Run one registered module from a read-only working-content snapshot.

    This intentionally has no bootstrap, activation, source-admission receipt,
    or formal-tier result.  It is operational development feedback only.
    """
    from docspectra_capstone.registry import load_registry

    environment = _development_module_environment()
    worktree = _materialize_development_repository(
        source_root,
        scratch_root,
        git_bundle=git_bundle,
        expected_commit=expected_commit,
        expected_tree=expected_tree,
        environment=environment,
    )
    registry = load_registry(worktree)
    declared: int | None = None
    for group in registry.get("groups", []):
        value = group.get("modules", {}).get(relative)
        if type(value) is int:
            declared = value
            break
    if declared is None:
        raise PortableVerificationError("development-module-not-registered")
    policy = registry.get("development_module_timeouts")
    timeout_seconds = (policy["overrides"].get(relative, {}).get("seconds", policy["default_seconds"])
        if policy is not None else DEVELOPMENT_TEST_MODULE_TIMEOUT_SECONDS)
    path = (worktree / relative).resolve(strict=True)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
    ids = sorted(
        f"{_test_module_name(relative)}.{node.name}.{method.name}"
        for node in tree.body if isinstance(node, ast.ClassDef)
        for method in node.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        and method.name.startswith("test_")
    )
    if len(ids) != declared:
        raise PortableVerificationError("development-module-registered-count-mismatch")
    digest = hashlib.sha256(json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    scratch_root.mkdir(parents=True, exist_ok=True)
    result_path = scratch_root / "module-result.json"
    development_runner = _MODULE_RUNNER.replace(
        'unittest.TextTestRunner().run(suite)',
        'unittest.TextTestRunner(verbosity=2).run(suite)',
    ).replace(
        'if result_path is not None:',
        '''def _development_failure_detail(case, detail, classification):
    lines = detail.splitlines()
    exception = lines[-1].split(":", 1)[0] if lines else "unittest error"
    if classification == "error" and exception in ("ImportError", "ModuleNotFoundError"):
        classification = "import"
    elif classification == "error" and "cleanup" in detail.lower():
        classification = "cleanup"
    return {"test_id": case.id(), "classification": classification,
            "exception": exception, "message": detail[-2048:],
            "frames": lines[-12:]}
failure_details = [
    _development_failure_detail(case, detail, "assertion")
    for case, detail in result.failures
] + [
    _development_failure_detail(case, detail, "error")
    for case, detail in result.errors
]
if result_path is not None:''',
    ).replace(
        '"failing_test_ids": failing_ids,',
        '"failing_test_ids": failing_ids, "failure_test_ids": sorted(case.id() for case, _detail in result.failures), "error_test_ids": sorted(case.id() for case, _detail in result.errors), "failure_details": failure_details,',
    )
    # The formal runner's document is intentionally immutable.  The development
    # runner writes its richer record separately and is not consumed by formal
    # diagnostic summary validation.
    completed = _capsule_command(
        [CAPSULE_PYTHON, "-u", "-B", "-X", "utf8", "-X", "faulthandler", "-c", development_runner,
         worktree.as_posix(), relative, hashlib.sha256(path.read_bytes()).hexdigest(),
         digest, _test_module_name(relative), result_path.as_posix()],
        check=False, cwd=worktree, env=environment,
        capture_output=True, text=True, encoding="utf-8",
        timeout_seconds=timeout_seconds,
        owned_process_group=True,
    )
    if not isinstance(completed, OwnedCommandResult):
        raise PortableVerificationError("development-process-result-invalid")
    # Publish raw process diagnostics before parsing the optional child result.
    # These are logs, not another receipt or a source of qualification authority.
    (output_root / "development-child.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (output_root / "development-child.stderr.log").write_text(completed.stderr, encoding="utf-8")
    termination = ("timeout" if completed.timed_out else "signal" if completed.returncode < 0
        else "success" if completed.returncode == 0 else "nonzero_exit")
    signal_number = -completed.returncode if termination == "signal" else 0
    try:
        signal_name = signal.Signals(signal_number).name if signal_number else "none"
    except ValueError:
        signal_name = "unknown"
    (output_root / "development-child.exit.txt").write_text(
        f"returncode={completed.returncode}\n"
        f"timed_out={str(completed.timed_out).lower()}\n"
        f"duration_seconds={completed.duration_seconds}\n"
        f"limit_seconds={timeout_seconds}\n"
        f"termination_kind={termination}\nsignal_number={signal_number}\nsignal_name={signal_name}\n"
        f"fatal_traceback_present={str('Fatal Python error:' in completed.stderr).lower()}\n", encoding="utf-8")
    if completed.timed_out:
        document = _development_timeout_document(
            relative=relative,
            module_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            static_test_ids_digest=digest,
            completed=completed,
            timeout_seconds=timeout_seconds,
        )
    else:
        try:
            document = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                raise ValueError("development-child-result-object-required")
        except (OSError, ValueError) as error:
            raise PortableVerificationError(
                f"development-child-result-unavailable:returncode={completed.returncode}:"
                "see=development-child.stderr.log,development-child.stdout.log,development-child.exit.txt"
            ) from error
    if document.get("module_path") != relative:
        raise PortableVerificationError(
            "development-module-result-path:"
            f"expected={relative}:observed={document.get('module_path')}"
        )
    document["failures"] = [
        {"module": relative, "test_id": detail["test_id"],
         "classification": detail["classification"], "exception": detail["exception"],
         "message": detail["message"], "frames": detail["frames"],
         "family": None, "layer": None, "field": None, "command": None,
         "expected": None, "observed": None, "source_file": None,
         "source_line": None}
        for detail in document.get("failure_details", [])
    ]
    write_json(output_root / "development-module.json", document)
    if document.get("observed_count") != declared:
        raise PortableVerificationError(
            "development-module-result-count:"
            f"declared={declared}:observed={document.get('observed_count')}"
        )
    return 0 if completed.returncode == 0 else 1


class _RejectDuplicateOption(argparse.Action):
    """Reject repeated wire options before the capsule command is selected."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest, None) is not None:
            parser.error(f"duplicate-option:{option_string}")
        setattr(namespace, self.dest, values)


def _parse_development_module_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="docspectra-development-module")
    parser.add_argument("--source-root", type=Path, required=True, action=_RejectDuplicateOption)
    parser.add_argument("--git-bundle", type=Path, required=True, action=_RejectDuplicateOption)
    parser.add_argument("--expected-commit", required=True, action=_RejectDuplicateOption)
    parser.add_argument("--expected-tree", required=True, action=_RejectDuplicateOption)
    parser.add_argument("--output-root", type=Path, required=True, action=_RejectDuplicateOption)
    parser.add_argument("--scratch-root", type=Path, required=True, action=_RejectDuplicateOption)
    parser.add_argument("--module", required=True, action=_RejectDuplicateOption)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv or raw_argv[0] != "development-module":
        print("portable-verification-error:capsule-command-unsupported", file=sys.stderr)
        return 2
    arguments = _parse_development_module_arguments(raw_argv[1:])
    result = 2
    try:
        result = _development_module_direct(
            source_root=arguments.source_root,
            git_bundle=arguments.git_bundle,
            expected_commit=arguments.expected_commit,
            expected_tree=arguments.expected_tree,
            output_root=arguments.output_root,
            scratch_root=arguments.scratch_root,
            relative=arguments.module,
        )
    except (OSError, json.JSONDecodeError, PortableVerificationError, subprocess.SubprocessError) as error:
        print(f"portable-verification-error:{error}", file=sys.stderr)
    finally:
        try:
            _cleanup_development_repository(arguments.scratch_root)
        except (OSError, PortableVerificationError) as error:
            print(f"portable-verification-error:{error}", file=sys.stderr)
            result = 2
    return result


if __name__ == "__main__":
    raise SystemExit(main())
