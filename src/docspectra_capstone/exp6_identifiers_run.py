"""S055: the two capsule commands of E-EXP6b -- ``exp6-identifiers-prepare`` and ``exp6-identifiers-analyze``.

``prepare`` reads campaign-1's frozen artifacts (their sha256 recorded in ``identifiers/manifest.json``),
authors every Retrieval Arena ``measure-docstyle`` request root under ``identifiers/`` and the plan the
host walker (``scripts/walk-ra-plan.ps1``) executes. Two phases: ``full`` (the nine Dpre and nine D1
checkouts, a ``lexicon`` block on each so the snapshot lexicons are emitted) and ``units`` (the nine
section pairs and the 24 candidate spans as one-file candidate repositories, each measured against its
episode's D1 lexicon under ``frozen_snapshot``). Every output root is created with the operator's
owner file. ``analyze`` re-checks the manifest, reads the remeasured rows and writes
``identifiers/analysis.json`` (Q1a, Q1b, Q2, Q3 and the reproduction check). Nothing under the
campaign root is written outside ``identifiers/`` and the two plan files. No reader, no model.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from docspectra_capstone.analysis.exp6_identifiers import (
    Q1_COLUMNS, q1_tables, q2_table, q3_tables, reproduction_matches,
)
from docspectra_capstone.exp6_sections import section_unit
from docspectra_capstone.git_subprocess import verification_git_executable

PLAN_SCHEMA = "docspectra.direct_exp1_ra_plan.v2"
CONFIG_SCHEMA = "retrieval_arena.docstyle_measurement_config.v1"
REQUEST_SCHEMA = "retrieval_arena.docstyle_measurement_request.v1"
OWNER = ".retrieval-arena-output-owner"
OWNER_TEXT = "retrieval_arena.output_root.v1\n"
LEXICON_FILE = "repo_lexicon.v1.json"
CONSUMED_INPUTS = (
    "exp6_episodes.v1.json", "candidates.json", "baseline.json", "evaluation.json", "analysis.json",
    "metrics/candidates/output/docstyle_metrics.v1.jsonl", "metrics/candidates/output/docstyle_metrics_manifest.json",
    "metrics/baseline/output/docstyle_metrics.v1.jsonl", "metrics/baseline/output/docstyle_metrics_manifest.json",
)
GIT_IDENTITY = ("-c", "user.name=exp6-identifiers", "-c", "user.email=exp6@example.invalid",
                "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "safe.directory=*")
GIT_ENV = {"GIT_AUTHOR_DATE": "2026-09-22T00:00:00Z", "GIT_COMMITTER_DATE": "2026-09-22T00:00:00Z"}


class Exp6IdentifiersError(RuntimeError):
    pass


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes().decode("utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().decode("utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(value) + b"\n")


def git(repo: Path, *arguments: str) -> str:
    completed = subprocess.run([verification_git_executable(), *GIT_IDENTITY, "-C", str(repo), *arguments],
                               check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env={**os.environ, **GIT_ENV}, timeout=600)
    if completed.returncode != 0:
        raise Exp6IdentifiersError(f"git-failed:{arguments[0]}:{completed.stderr.strip()[:200]}")
    return completed.stdout.strip()


# --- the manifest ------------------------------------------------------------------------------------

def input_hashes(campaign: Path) -> dict[str, str]:
    hashes = {}
    for relative in CONSUMED_INPUTS:
        path = campaign / relative
        if not path.is_file():
            raise Exp6IdentifiersError(f"input-missing:{relative}")
        hashes[relative] = sha256_bytes(path.read_bytes())
    return hashes


def manifest_status(campaign: Path) -> dict[str, Any]:
    """Record the input hashes on the first call; report every mismatch afterwards (never a gate)."""
    path = campaign / "identifiers" / "manifest.json"
    current = input_hashes(campaign)
    if not path.exists():
        write_json(path, {"schema_version": "docspectra.exp6_identifiers_manifest.v1", "inputs": current})
        return {"recorded": True, "mismatches": []}
    recorded = read_json(path)["inputs"]
    mismatches = sorted(name for name in set(recorded) | set(current) if recorded.get(name) != current.get(name))
    return {"recorded": False, "mismatches": mismatches}


# --- request roots -----------------------------------------------------------------------------------

def _request_root(root: Path, config: dict[str, Any], lexicon: bytes | None = None) -> None:
    inp, out = root / "input", root / "output"
    if root.exists():
        shutil.rmtree(root)
    inp.mkdir(parents=True)
    out.mkdir()
    (out / OWNER).write_text(OWNER_TEXT, encoding="utf-8", newline="\n")
    (inp / "config.json").write_bytes(canonical(config) + b"\n")
    if lexicon is not None:
        (inp / LEXICON_FILE).write_bytes(lexicon)
    inventory = [{"path": p.name, "sha256": sha256_bytes(p.read_bytes()), "size_bytes": p.stat().st_size}
                 for p in sorted(inp.iterdir())]
    request = {"schema_version": REQUEST_SCHEMA, "command": "measure-docstyle", "config_path": "config.json",
               "input_inventory": inventory, "input_inventory_sha256": sha256_bytes(canonical(inventory))}
    (inp / "operator-request.json").write_bytes(canonical(request) + b"\n")


def _one_file_repo(repo: Path, relative: str, text: str) -> dict[str, str]:
    if repo.exists():
        shutil.rmtree(repo)
    page = repo / "docs" / relative
    page.parent.mkdir(parents=True)
    page.write_bytes(text.encode("utf-8"))
    if b"\r\n" in page.read_bytes():
        raise Exp6IdentifiersError(f"one-file-repo-crlf:{relative}")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "unit")
    if b"\r\n" in page.read_bytes():
        raise Exp6IdentifiersError(f"one-file-repo-crlf-after-commit:{relative}")
    return {"commit": git(repo, "rev-parse", "HEAD"), "tree": git(repo, "rev-parse", "HEAD^{tree}")}


def _step(index: int, capsule_root: str, root_relative: str, candidate_relative: str) -> dict[str, Any]:
    return {"execution_id": f"exp6b-{index:03d}", "provider": "measure-docstyle", "operation": "measure-docstyle",
            "input_root": f"{capsule_root}/{root_relative}/input", "output_root": f"{capsule_root}/{root_relative}/output",
            "candidate_root": f"{capsule_root}/{candidate_relative}"}


def _plan(campaign: Path, name: str, capsule_root: str, receipt_name: str, steps: list[dict[str, Any]]) -> None:
    write_json(campaign / name, {"schema_version": PLAN_SCHEMA, "image_receipt": f"/workspace/repo/configs/experiments/{receipt_name}",
                                 "capsule_output_root": capsule_root, "steps": steps})


def _episodes(campaign: Path) -> list[dict[str, Any]]:
    return read_json(campaign / "exp6_episodes.v1.json")["episodes"]


def prepare_full(campaign: Path, capsule_root: str, receipt_name: str) -> dict[str, Any]:
    status = manifest_status(campaign)
    steps = []
    for episode in _episodes(campaign):
        key = episode["episode_id"][3:11]
        for snapshot in ("dpre", "d1"):
            repo = campaign / "repos" / key / snapshot
            commit = episode[snapshot]
            if git(repo, "rev-parse", "HEAD") != commit:
                raise Exp6IdentifiersError(f"checkout-not-at-snapshot:{key}:{snapshot}")
            config = {"schema_version": CONFIG_SCHEMA, "corpus_id": f"exp6b-{key}-{snapshot}",
                      "candidate": {"commit": commit, "tree": git(repo, "rev-parse", "HEAD^{tree}")},
                      "corpus": {"root": "docs", "extensions": [".md"], "import_policy": "cikm_flat_path_sha1_lower_v1",
                                 "exclude_policy": "cikm_faq_pattern_v2", "faq_patterns": ["*faq*"]},
                      "lexicon": {"policy": "repo_lexicon_v1", "source_root": ".", "exclude_root": "docs"}}
            relative = f"identifiers/metrics/full/{key}-{snapshot}"
            _request_root(campaign / relative, config)
            steps.append(_step(len(steps) + 1, capsule_root, relative, f"repos/{key}/{snapshot}"))
    _plan(campaign, "ra-plan.identifiers.full.json", capsule_root, receipt_name, steps)
    return {"phase": "full", "steps": len(steps), "manifest": status}


def prepare_units(campaign: Path, capsule_root: str, receipt_name: str) -> dict[str, Any]:
    status = manifest_status(campaign)
    episodes = _episodes(campaign)
    steps = []
    units: dict[str, Any] = {}
    lexicons: dict[str, bytes] = {}
    for episode in episodes:
        key = episode["episode_id"][3:11]
        lexicon_path = campaign / "identifiers" / "metrics" / "full" / f"{key}-d1" / "output" / LEXICON_FILE
        if not lexicon_path.is_file():
            raise Exp6IdentifiersError(f"d1-lexicon-missing:{key} (walk the full plan first)")
        lexicons[key] = lexicon_path.read_bytes()
        target = episode["target_path"]
        dpre_text = (campaign / "repos" / key / "dpre" / target).read_bytes().decode("utf-8")
        d1_text = (campaign / "repos" / key / "d1" / target).read_bytes().decode("utf-8")
        unit = section_unit(dpre_text, d1_text)
        units[key] = {"issue": episode["issue"], "target_path": target, **unit.as_record()}
        if unit.status in ("not_mappable", "no_change"):
            continue
        relative_page = target[len("docs/"):] if target.startswith("docs/") else target
        for snapshot, text in (("dpre", unit.dpre_text), ("d1", unit.d1_text)):
            repo = campaign / "identifiers" / "sections" / key / snapshot
            identity = _one_file_repo(repo, relative_page, text)
            config = {"schema_version": CONFIG_SCHEMA, "corpus_id": f"exp6b-section-{key}-{snapshot}", "candidate": identity,
                      "corpus": {"root": "docs", "extensions": [".md"], "import_policy": "cikm_flat_path_sha1_lower_v1"},
                      "lexicon_path": LEXICON_FILE, "lexicon_commit_policy": "frozen_snapshot"}
            relative = f"identifiers/metrics/section/{key}-{snapshot}"
            _request_root(campaign / relative, config, lexicons[key])
            steps.append(_step(len(steps) + 1, capsule_root, relative, f"identifiers/sections/{key}/{snapshot}"))
    spans = 0
    for record in read_json(campaign / "candidates.json")["episodes"]:
        if record["status"] != "ok":
            continue
        key = record["episode_id"][3:11]
        for candidate in record["candidates"]:
            name = f"{key}-{candidate['style']}"
            repo = campaign / "identifiers" / "spans" / name
            identity = _one_file_repo(repo, f"{name}.md", candidate["span"])
            config = {"schema_version": CONFIG_SCHEMA, "corpus_id": f"exp6b-span-{name}", "candidate": identity,
                      "corpus": {"root": "docs", "extensions": [".md"], "import_policy": "cikm_flat_path_sha1_lower_v1"},
                      "lexicon_path": LEXICON_FILE, "lexicon_commit_policy": "frozen_snapshot"}
            relative = f"identifiers/metrics/span/{name}"
            _request_root(campaign / relative, config, lexicons[key])
            steps.append(_step(len(steps) + 1, capsule_root, relative, f"identifiers/spans/{name}"))
            spans += 1
    write_json(campaign / "identifiers" / "sections.json", units)
    _plan(campaign, "ra-plan.identifiers.units.json", capsule_root, receipt_name, steps)
    return {"phase": "units", "steps": len(steps), "spans": spans, "manifest": status,
            "section_statuses": {key: unit["status"] for key, unit in units.items()}}


# --- analyze -----------------------------------------------------------------------------------------

def _rows_of(campaign: Path, relative: str) -> list[dict[str, Any]] | None:
    path = campaign / relative / "output" / "docstyle_metrics.v1.jsonl"
    return read_jsonl(path) if path.is_file() else None


def _page_row(rows: list[dict[str, Any]] | None, target_path: str) -> dict[str, Any] | None:
    if rows is None:
        return None
    relative = target_path[len("docs/"):] if target_path.startswith("docs/") else target_path
    return next((row for row in rows if row["doc_path"] == relative), None)


def analyze(campaign: Path, fence_only_issues: tuple[str, ...]) -> dict[str, Any]:
    status = manifest_status(campaign)
    if status["mismatches"]:
        result = {"schema_version": "docspectra.exp6_identifiers_analysis.v1", "manifest": status,
                  "status": "input-mismatch", "tables": None}
        write_json(campaign / "identifiers" / "analysis.json", result)
        return result
    episodes = _episodes(campaign)
    screen = {row["episode_id"]: row for row in read_json(campaign / "baseline.json")["screen"]}
    sections = read_json(campaign / "identifiers" / "sections.json")
    reference = read_json(campaign / "analysis.json")
    # Q1: one entry per intervention family (the lowest episode id), page and section units
    families: dict[str, dict[str, Any]] = {}
    for episode in sorted(episodes, key=lambda e: e["episode_id"]):
        key = episode["episode_id"][3:11]
        fam = episode["intervention_family"]
        if fam in families:
            families[fam]["members"].append(key)
            continue
        page_units = {snapshot: _page_row(_rows_of(campaign, f"identifiers/metrics/full/{key}-{snapshot}"), episode["target_path"])
                      for snapshot in ("dpre", "d1")}
        section_rows = {snapshot: (_rows_of(campaign, f"identifiers/metrics/section/{key}-{snapshot}") or [None])[0]
                        for snapshot in ("dpre", "d1")}
        families[fam] = {"family": fam, "issue": episode["issue"], "episode": key, "members": [key],
                         "screened": bool(screen[episode["episode_id"]]["screened"]),
                         "excluded_by_construction": str(episode["issue"]) in {str(issue) for issue in fence_only_issues},
                         "units": {"page": {"dpre": page_units["dpre"], "d1": page_units["d1"], "unit_status": "page"},
                                   "section": {"dpre": section_rows["dpre"], "d1": section_rows["d1"],
                                               "unit_status": sections[key]["status"]}}}
    q1 = q1_tables(list(families.values()))
    # Q2 / Q3: the continuation's rows with the remeasured span columns joined into metrics
    rows = reference["rows"]
    reproduction = reproduction_matches(rows, reference)
    span_rows = {}
    for record in read_json(campaign / "candidates.json")["episodes"]:
        if record["status"] != "ok":
            continue
        key = record["episode_id"][3:11]
        for candidate in record["candidates"]:
            name = f"{key}-{candidate['style']}"
            measured = _rows_of(campaign, f"identifiers/metrics/span/{name}")
            if measured:
                span_rows[name] = measured[0]
    joined = []
    for row in rows:
        measured = span_rows.get(f"{row['episode_id'][3:11]}-{row['style']}")
        metrics = dict(row["metrics"])
        if measured is not None:
            for column in ("identifier_density", "unique_identifier_count", "identifier_count",
                           "lexicon_mention_density", "unique_lexicon_mention_count", "lexicon_mention_count",
                           "identifier_view_word_count"):
                metrics[column] = measured.get(column)
        joined.append({**row, "metrics": metrics})
    q2 = q2_table(joined)
    q3 = q3_tables(joined) if reproduction["tables_match"] and reproduction["manipulation_match"] else None
    result = {"schema_version": "docspectra.exp6_identifiers_analysis.v1", "manifest": status, "status": "ok",
              "fence_only_issues": list(fence_only_issues), "families": {fam: {k: v for k, v in entry.items() if k != "units"} for fam, entry in families.items()},
              "q1_columns": list(Q1_COLUMNS), "q1": q1, "q2": q2, "reproduction": reproduction, "q3": q3,
              "span_rows_measured": len(span_rows)}
    write_json(campaign / "identifiers" / "analysis.json", result)
    return result
