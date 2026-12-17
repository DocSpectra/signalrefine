"""Offline-only resolution and execution for the pinned CIKM compatibility run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from docspectra_capstone.representation import (
    load_portable_yaml,
    sha256_portable_file,
)

CIKM_DOCSPECTRA_COMMIT = "f706a194065ab2d840bf735431e3eb3796fb05af"
CIKM_RETRIEVAL_ARENA_COMMIT = "89c90f847bb61cf2a86f76b8d20865061becd0e9"
REBUILT_ORACLE_PERFECT_DIGEST = (
    "retrieval-arena/oracle-perfect@"
    "sha256:f62d9c88d3a2030ce514ea055eb856edb4993b35b0c79cc9b52f7eb4eb862178"
)
SELECTED_CONFIGS = (
    "cikm_pilot_agopengps.yaml",
    "cikm_pilot_ansible_docs.yaml",
    "cikm_pilot_argo_cd_docs.yaml",
    "cikm_pilot_django_docs.yaml",
    "cikm_pilot_docker_docs.yaml",
    "cikm_pilot_elasticsearch_docs.yaml",
    "cikm_pilot_express_docs.yaml",
    "cikm_pilot_github_docs.yaml",
    "cikm_pilot_kubernetes_website_docs.yaml",
    "cikm_pilot_nextjs_docs.yaml",
    "cikm_pilot_pytorch_docs.yaml",
    "cikm_pilot_react_docs.yaml",
    "cikm_pilot_redis_docs.yaml",
    "cikm_pilot_vscode_docs.yaml",
)
SUMMARY_FIELDS = (
    "dataset",
    "test",
    "match_percent",
    "mean_f1",
    "mean_precision",
    "mean_recall",
    "mean_lexical_overlap",
    "num_questions",
)


class CikmReproductionError(RuntimeError):
    """Fail-closed CIKM reproduction error."""


class _IndentedDumper(yaml.SafeDumper):
    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        return super().increase_indent(flow, False)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git(repo: Path, *arguments: str) -> str:
    completed = subprocess.run(
        [verification_git_executable(), "-C", str(repo), *arguments],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise CikmReproductionError(
            f"git {' '.join(arguments)} failed for {repo}: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def _validate_source_repo(repo: Path, expected_commit: str) -> None:
    if _git(repo, "rev-parse", "HEAD") != expected_commit:
        raise CikmReproductionError(f"source commit mismatch: {repo}")
    if _git(repo, "status", "--porcelain=v1", "--untracked-files=all"):
        raise CikmReproductionError(f"source repository is dirty: {repo}")


def inspect_local_image(tag: str) -> str:
    completed = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", tag],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise CikmReproductionError(
            f"required local image is absent: {tag}: {completed.stderr.strip()}"
        )
    try:
        digests = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise CikmReproductionError(f"invalid local image inspection: {tag}") from error
    repository = tag.rsplit(":", 1)[0]
    matches = sorted(
        value for value in digests if value.startswith(f"{repository}@sha256:")
    )
    if len(matches) != 1:
        raise CikmReproductionError(
            f"image must resolve to one local repository digest: {tag}: {matches}"
        )
    return matches[0]


def _absolute_from_config(config_path: Path, value: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve().as_posix()


def _read_config(path: Path) -> dict[str, Any]:
    try:
        value = load_portable_yaml(path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise CikmReproductionError(f"invalid CIKM config {path}: {error}") from error
    if not isinstance(value, dict):
        raise CikmReproductionError(f"CIKM config is not an object: {path}")
    return value


def _all_image_tags(configs: Iterable[dict[str, Any]]) -> list[str]:
    tags: set[str] = set()
    for config in configs:
        for test in config.get("tests", []):
            image = test.get("image")
            if not isinstance(image, str) or "@sha256:" in image:
                raise CikmReproductionError(f"unexpected source image value: {image}")
            tags.add(image)
    return sorted(tags)


def _finalize_manifest(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result["manifest_hash"] = _sha256_json(payload)
    return result


def resolve_offline_configs(
    *,
    docspectra_repo: Path,
    retrieval_arena_repo: Path,
    output_root: Path,
    image_resolver: Callable[[str], str] = inspect_local_image,
) -> Path:
    """Resolve historical configs to immutable, no-build, no-network configs."""

    docspectra_repo = docspectra_repo.resolve()
    retrieval_arena_repo = retrieval_arena_repo.resolve()
    output_root = output_root.resolve()
    _validate_source_repo(docspectra_repo, CIKM_DOCSPECTRA_COMMIT)
    _validate_source_repo(retrieval_arena_repo, CIKM_RETRIEVAL_ARENA_COMMIT)

    source_paths = [
        retrieval_arena_repo / "configs" / name for name in SELECTED_CONFIGS
    ]
    source_configs = [_read_config(path) for path in source_paths]
    image_tags = _all_image_tags(source_configs)
    if len(image_tags) != 16:
        raise CikmReproductionError(
            f"expected 16 configured images, found {len(image_tags)}"
        )
    image_map = {tag: image_resolver(tag) for tag in image_tags}
    if (
        image_map.get("retrieval-arena/oracle-perfect:latest")
        != REBUILT_ORACLE_PERFECT_DIGEST
    ):
        raise CikmReproductionError("oracle-perfect digest differs from authorization")
    if len(set(image_map.values())) != len(image_map):
        raise CikmReproductionError("configured image tags do not resolve uniquely")

    resolved_dir = output_root / "resolved_configs"
    resolved_dir.mkdir(parents=True, exist_ok=True)
    run_root = output_root / "runs"
    config_records: list[dict[str, str]] = []
    for source_path, source in zip(source_paths, source_configs, strict=True):
        resolved = json.loads(json.dumps(source))
        for dataset in resolved.get("datasets", []):
            dataset["path"] = _absolute_from_config(source_path, dataset["path"])
        for test in resolved.get("tests", []):
            source_image = test["image"]
            test["image"] = image_map[source_image]
            test.pop("build_context", None)
            test["network_disabled"] = True
            for volume in test.get("volumes", []):
                volume["host_path"] = _absolute_from_config(
                    source_path, volume["host_path"]
                )
        resolved["output_dir"] = run_root.as_posix()
        destination = resolved_dir / source_path.name
        destination.write_text(
            yaml.dump(
                resolved,
                Dumper=_IndentedDumper,
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        config_records.append(
            {
                "name": source_path.name,
                "source_path": source_path.as_posix(),
                "source_sha256": sha256_portable_file(source_path),
                "resolved_path": destination.as_posix(),
                "resolved_sha256": _sha256_file(destination),
            }
        )

    manifest = _finalize_manifest(
        {
            "schema_version": "docspectra.cikm_offline_resolution.v1",
            "created_at": datetime.now(UTC).isoformat(),
            "docspectra_repo": docspectra_repo.as_posix(),
            "docspectra_commit": CIKM_DOCSPECTRA_COMMIT,
            "retrieval_arena_repo": retrieval_arena_repo.as_posix(),
            "retrieval_arena_commit": CIKM_RETRIEVAL_ARENA_COMMIT,
            "execution_policy": {
                "build": False,
                "pull": False,
                "registry_access": False,
                "container_network": False,
                "immutable_image_references": True,
            },
            "declared_deviations": [
                "unintended_docker_hub_base_image_access_during_preflight",
                "original_may_oracle_perfect_image_identity_lost_and_replaced",
            ],
            "image_map": image_map,
            "configs": config_records,
        }
    )
    manifest_path = output_root / "offline_resolution_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest_path


def verify_offline_manifest(
    manifest_path: Path,
    *,
    image_resolver: Callable[[str], str] = inspect_local_image,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded_hash = manifest.pop("manifest_hash", None)
    if recorded_hash != _sha256_json(manifest):
        raise CikmReproductionError("offline resolution manifest hash mismatch")
    _validate_source_repo(
        Path(manifest["docspectra_repo"]), manifest["docspectra_commit"]
    )
    _validate_source_repo(
        Path(manifest["retrieval_arena_repo"]), manifest["retrieval_arena_commit"]
    )
    for tag, expected in manifest["image_map"].items():
        if image_resolver(tag) != expected:
            raise CikmReproductionError(f"local image digest changed: {tag}")
        completed = subprocess.run(
            ["docker", "image", "inspect", expected],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise CikmReproductionError(
                f"immutable local image is absent: {expected}"
            )
    for record in manifest["configs"]:
        if (
            sha256_portable_file(Path(record["source_path"]))
            != record["source_sha256"]
        ):
            raise CikmReproductionError(f"source config changed: {record['name']}")
        if _sha256_file(Path(record["resolved_path"])) != record["resolved_sha256"]:
            raise CikmReproductionError(f"resolved config changed: {record['name']}")
    manifest["manifest_hash"] = recorded_hash
    return manifest


def _summary_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [
            {field: row[field] for field in SUMMARY_FIELDS}
            for row in csv.DictReader(stream)
        ]


def run_offline_reproduction(manifest_path: Path) -> Path:
    """Run every resolved config and compare deterministic historical summaries."""

    manifest = verify_offline_manifest(manifest_path)
    docspectra_repo = Path(manifest["docspectra_repo"])
    retrieval_arena_repo = Path(manifest["retrieval_arena_repo"])
    output_root = manifest_path.resolve().parent
    comparisons: list[dict[str, Any]] = []
    for record in manifest["configs"]:
        verify_offline_manifest(manifest_path)
        resolved_path = Path(record["resolved_path"])
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "retrieval_arena.cli",
                "run",
                "--config",
                str(resolved_path),
            ],
            cwd=retrieval_arena_repo,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        log_path = output_root / "logs" / f"{resolved_path.stem}.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            json.dumps(
                {
                    "argv": [
                        sys.executable,
                        "-m",
                        "retrieval_arena.cli",
                        "run",
                        "--config",
                        str(resolved_path),
                    ],
                    "exit_status": completed.returncode,
                    "stdout": completed.stdout,
                    "stderr": completed.stderr,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise CikmReproductionError(
                f"CIKM reproduction failed: {record['name']}: {completed.stderr}"
            )
        config = _read_config(resolved_path)
        experiment_name = config["experiment_name"]
        observed_path = output_root / "runs" / experiment_name / "summary.csv"
        expected_path = (
            docspectra_repo
            / "reports"
            / "retrieval_arena"
            / experiment_name
            / "summary.csv"
        )
        observed = _summary_rows(observed_path)
        expected = _summary_rows(expected_path)
        status = "MATCHED_EXACTLY" if observed == expected else "MISMATCHED"
        oracle = next(
            (row for row in observed if row["test"] == "oracle_perfect"), None
        )
        if oracle is None or oracle["match_percent"] != "1.0" or oracle["mean_f1"] != "1.0":
            raise CikmReproductionError(
                f"oracle-perfect ceiling mismatch: {record['name']}"
            )
        comparisons.append(
            {
                "config": record["name"],
                "experiment_name": experiment_name,
                "status": status,
                "expected_summary_sha256": _sha256_file(expected_path),
                "observed_summary_sha256": _sha256_file(observed_path),
                "deterministic_rows_equal": observed == expected,
                "oracle_perfect_ceiling_verified": True,
            }
        )
        if status != "MATCHED_EXACTLY":
            raise CikmReproductionError(
                f"historical deterministic summary mismatch: {record['name']}"
            )
    verify_offline_manifest(manifest_path)
    result = _finalize_manifest(
        {
            "schema_version": "docspectra.cikm_reproduction_comparison.v1",
            "created_at": datetime.now(UTC).isoformat(),
            "resolution_manifest_hash": manifest["manifest_hash"],
            "status": "MATCHED_EXACTLY",
            "comparisons": comparisons,
        }
    )
    result_path = output_root / "reproduction_comparison.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cikm-reproduction")
    subparsers = parser.add_subparsers(dest="command", required=True)
    resolve = subparsers.add_parser("resolve")
    resolve.add_argument("--docspectra-repo", type=Path, required=True)
    resolve.add_argument("--retrieval-arena-repo", type=Path, required=True)
    resolve.add_argument("--output-root", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", type=Path, required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--manifest", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "resolve":
            path = resolve_offline_configs(
                docspectra_repo=arguments.docspectra_repo,
                retrieval_arena_repo=arguments.retrieval_arena_repo,
                output_root=arguments.output_root,
            )
        elif arguments.command == "verify":
            verify_offline_manifest(arguments.manifest)
            path = arguments.manifest
        else:
            path = run_offline_reproduction(arguments.manifest)
    except CikmReproductionError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
from docspectra_capstone.git_subprocess import verification_git_executable
