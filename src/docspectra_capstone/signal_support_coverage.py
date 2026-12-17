"""Signal support coverage (S036): what the lanes could reach, before a campaign.

QA, not an experiment. For every seed the stage runs the workflow's own
candidate generation and selection on the baseline corpus -- ``run_workflow``
stopped after ``selection_topology_only``, so ``prepare_source``, ingestion,
metrics, rules and selection execute on the same code path a campaign uses
and nothing after them does (no ``local_inference``, no lane, no model; the
call passes ``allow_live_ollama=False`` so reaching the inference step would
be refused rather than served). Each lane's pre-model candidate pick is then
read through ``plan_lane_candidates`` (the split ``run_lane`` makes before
any research or authoring) and joined with the evaluator-only support target
ids.

Isolation: the input root admits exactly ``support.json`` (target ids only;
the file carries nothing else) and RA's ``support_reachability.v1.json``
(ids, degrees and counts); any other entry -- ``answers.json`` above all --
is refused before a stage runs (``signal-coverage-input-forbidden``). Nothing
is written under a campaign's ``report/``, ``ra-requests*/`` or
``evaluator-private/``: the writable root is the campaign's
``signal-coverage/`` directory alone, and the verdict lives there too.

Outputs: ``<seed>/workflow/`` (the stopped workflow root),
``<seed>/<lane>/coverage.v1.json`` for the five governed lanes,
``<seed>/union/coverage.v1.json`` (the union over lanes -- the prompt's
"combined reach", renamed because ``combined`` is itself a lane), the
self-hashed ``signal-coverage-manifest.json`` and
``reachability-verdict.v1.json`` quoting the RA surface's hash.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from docspectra_capstone.artifacts import (
    finalize_manifest, read_jsonl, sha256_file, validate_manifest_hash, write_json,
)
from docspectra_capstone.contracts import ImprovementCandidate
from docspectra_capstone.contracts.direct_exp1 import DIRECT_EXP1_SEEDS
from docspectra_capstone.contracts.workflow import WorkflowConditionId
from docspectra_capstone.retrieval.pinned_cikm import stable_doc_id
from docspectra_capstone.direct_exp1_runner import load_experiment_config, workflow_configs
from docspectra_capstone.lanes import load_lane_protocol, plan_lane_candidates
from docspectra_capstone.source_governance import RepositoryPath, RepositorySource, SourceCommit
from docspectra_capstone.workflow.engine import WorkflowRunResult, load_workflow_config, run_workflow

COVERAGE_SCHEMA = "docspectra.signal_support_coverage.v1"
MANIFEST_SCHEMA = "docspectra.signal_support_coverage_manifest.v1"
VERDICT_SCHEMA = "docspectra.reachability_verdict.v1"
COVERAGE_FILE = "coverage.v1.json"
MANIFEST_FILE = "signal-coverage-manifest.json"
VERDICT_FILE = "reachability-verdict.v1.json"
SUPPORT_FILE = "support.json"
REACHABILITY_FILE = "support_reachability.v1.json"
REACHABILITY_SCHEMA = "retrieval_arena.support_reachability.v1"
WORKFLOW_DIR = "workflow"
UNION_LANE = "union"
STOP_AFTER = "selection_topology_only"
# The eight steps that may complete before the stop; anything else in the
# checkpoint means a model-bearing step ran.
PRE_MODEL_STEPS = frozenset({
    "prepare_source", "ingestion", "metrics_full", "rules_full", "selection_full",
    "metrics_topology_only", "rules_topology_only", "selection_topology_only",
})
# The five governed lanes carry signal candidates; ``frontier_direct`` has none
# (its scope is a seeded hash-ranked sample of every Markdown path) and is
# excluded by name rather than reported as a zero.
LANES = (
    WorkflowConditionId.LIGHTWEIGHT_ONLY, WorkflowConditionId.STRUCTURAL_FULL,
    WorkflowConditionId.SPECIFICITY_ONLY, WorkflowConditionId.COMBINED,
    WorkflowConditionId.STRUCTURAL_TOPOLOGY_ONLY,
)
EXCLUDED_LANES = {
    WorkflowConditionId.FRONTIER_DIRECT.value: "no signal candidates: the frontier scope is a seeded hash-ranked sample of every Markdown path, not a signal family",
}
# S036 Fixed decisions: bands at 0.2 / 0.5 for every corpus; they label, they do not gate.
BAND_LOW, BAND_HIGH = 0.2, 0.5
BANDS = {"low": f"< {BAND_LOW}", "mid": f"{BAND_LOW}-{BAND_HIGH}", "high": f"> {BAND_HIGH}"}
HEX40 = re.compile(r"^[0-9a-f]{40}$")


class SignalCoverageError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_dir(path: Path, code: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise SignalCoverageError(f"{code}:{path}")
    return path.resolve(strict=True)


def _require_file(path: Path, code: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise SignalCoverageError(f"{code}:{path}")
    return path.resolve(strict=True)


def admit_input_root(input_root: Path) -> tuple[Path, Path]:
    """Admit exactly ``support.json`` and ``support_reachability.v1.json``.

    Any other entry (``answers.json``, ``questions.json``, an evaluator root,
    a symlink) is refused before any stage runs.
    """
    root = _require_dir(input_root, "signal-coverage-input-root")
    support: Path | None = None
    reachability: Path | None = None
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise SignalCoverageError(f"signal-coverage-input-forbidden:{relative}")
        if relative == SUPPORT_FILE and path.is_file():
            support = path
        elif relative == REACHABILITY_FILE and path.is_file():
            reachability = path
        else:
            raise SignalCoverageError(f"signal-coverage-input-forbidden:{relative}")
    if support is None:
        raise SignalCoverageError("signal-coverage-support-missing")
    if reachability is None:
        raise SignalCoverageError("signal-coverage-reachability-missing")
    return support, reachability


def load_support_targets(path: Path) -> dict[str, list[str]]:
    """Read the evaluator-only support target ids per query and nothing else."""
    document = json.loads(path.read_bytes())
    records = document.get("records") if isinstance(document, dict) else None
    if not isinstance(records, list) or not records:
        raise SignalCoverageError("signal-coverage-support-shape")
    targets: dict[str, list[str]] = {}
    for record in records:
        query_id = record.get("query_id") if isinstance(record, dict) else None
        ids = record.get("target_ids") if isinstance(record, dict) else None
        if (not isinstance(query_id, str) or not query_id or query_id in targets
                or not isinstance(ids, list) or not all(isinstance(item, str) and item for item in ids)):
            raise SignalCoverageError("signal-coverage-support-shape")
        targets[query_id] = sorted(set(ids))
    return dict(sorted(targets.items()))


def load_reachability_surface(path: Path) -> dict:
    surface = json.loads(path.read_bytes())
    if type(surface) is not dict or surface.get("schema_version") != REACHABILITY_SCHEMA \
            or surface.get("status") not in {"ok", "unavailable"}:
        raise SignalCoverageError("signal-coverage-reachability-shape")
    return surface


def support_document_id(relative_path: str) -> str:
    """The id rule of the import that produced ``support.json``.

    The S019 import (``docspectra_importer.retrieval_arena_export.stable_doc_id``,
    mirrored by ``retrieval.pinned_cikm.stable_doc_id``) hashes the
    *lowercased* corpus-relative path. Before S044 ``direct_exp1_report.ra_document_id``
    hashed it as written (RA's ``cikm_flat_path_sha1_v1`` candidate-export
    rule), which never matched the support id of a document whose path
    carries an upper-case letter (S029 review of S036, BLOCKER-1: three of
    the 50 Argo CD targets); since S044 every join in the instrument uses
    this rule (``direct_exp1_report.DOCUMENT_ID_POLICY``).
    """
    return stable_doc_id(relative_path)


def refuse_document_id_collisions(paths) -> dict[str, str]:
    """S044: two candidate paths that collapse to one id (a case-only pair under
    the lowercased rule) would let one page stand in for another; refused."""
    owners: dict[str, str] = {}
    for path in paths:
        owner = owners.setdefault(support_document_id(path), path)
        if owner != path:
            raise SignalCoverageError(f"signal-coverage-document-id-collision:{owner}:{path}")
    return owners


def band(value: float | None) -> str:
    if value is None:
        return "unavailable"
    if value < BAND_LOW:
        return "low"
    if value > BAND_HIGH:
        return "high"
    return "mid"


def _fraction(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def coverage_record(*, seed: int, lane: str, families: Sequence[str], selection_stage: str,
                    lane_config_sha256: str | None, selected: list[ImprovementCandidate],
                    surfaced: list[ImprovementCandidate], support: dict[str, list[str]]) -> dict:
    """Join one lane's surfaced and selected candidates with the support targets."""
    support_ids = sorted({doc_id for ids in support.values() for doc_id in ids})
    support_set = set(support_ids)
    selected_rows = [{
        "candidate_id": item.candidate_id, "signal_family": item.lane.value, "path": item.path,
        "support_document_id": support_document_id(item.path), "priority": item.priority,
        "issue_type": item.issue_type,
        "on_support": support_document_id(item.path) in support_set,
    } for item in selected]
    surfaced_ids = {support_document_id(item.path) for item in surfaced}
    reached = sorted({row["support_document_id"] for row in selected_rows if row["on_support"]})
    surfaced_on_support = sorted(surfaced_ids & support_set)
    per_question = []
    for query_id, ids in support.items():
        hit = sorted(set(ids) & set(reached))
        per_question.append({"query_id": query_id, "targets": len(ids), "reached_targets": len(hit),
                             "reached_target_ids": hit})
    return {
        "schema_version": COVERAGE_SCHEMA, "seed": seed, "lane": lane, "signal_families": list(families),
        "selection_stage": selection_stage, "lane_config_sha256": lane_config_sha256,
        "candidates_surfaced": len(surfaced), "candidates_selected": len(selected),
        "candidates_deferred": len(surfaced) - len(selected),
        "candidates_on_support": {
            "surfaced": sum(1 for item in surfaced if support_document_id(item.path) in support_set),
            "selected": sum(1 for row in selected_rows if row["on_support"]),
        },
        "documents_surfaced": len(surfaced_ids),
        "documents_selected": len({row["support_document_id"] for row in selected_rows}),
        "support_documents": len(support_ids),
        "support_documents_surfaced": len(surfaced_on_support),
        "support_documents_surfaced_ids": surfaced_on_support,
        "support_documents_reached": len(reached), "support_documents_reached_ids": reached,
        "support_coverage_fraction": _fraction(len(reached), len(support_ids)),
        "support_precision": _fraction(sum(1 for row in selected_rows if row["on_support"]), len(selected_rows)),
        "question_count": len(per_question),
        "questions_with_a_reached_target": sum(1 for row in per_question if row["reached_targets"]),
        "per_question": per_question,
        "selected_candidates": sorted(selected_rows, key=lambda row: (row["signal_family"], -row["priority"], row["path"], row["candidate_id"])),
    }


def lane_plan(*, loaded_config, condition: WorkflowConditionId, workflow_root: Path) -> tuple[list, list, str, str, list[str]]:
    """Return (selected, surfaced, selection stage, lane config hash, families) for one lane."""
    stage = "selection_topology_only" if condition is WorkflowConditionId.STRUCTURAL_TOPOLOGY_ONLY else "selection_full"
    candidates_path = workflow_root / "stages" / stage / "improvement_candidates.jsonl"
    candidates = read_jsonl(_require_file(candidates_path, "signal-coverage-candidates"), ImprovementCandidate)
    lane_config = loaded_config.resolve(loaded_config.source.lane_configs[condition])
    protocol = load_lane_protocol(lane_config)
    plan = plan_lane_candidates(protocol, candidates)
    refuse_document_id_collisions(item.path for item in candidates)
    selected = [item for processed, _ in plan.values() for item in processed]
    surfaced = [item for processed, deferred in plan.values() for item in [*processed, *deferred]]
    return selected, surfaced, stage, sha256_file(lane_config), [family.value for family in plan]


def _verify_stopped(result: WorkflowRunResult, workflow_root: Path) -> list[str]:
    if result.pause is None or result.pause.metadata.get("explicit_stop_after") != STOP_AFTER:
        raise SignalCoverageError("signal-coverage-workflow-not-stopped")
    checkpoint = json.loads((workflow_root / "workflow_checkpoint.json").read_bytes())
    steps = [step["step_name"] for step in checkpoint["steps"]]
    if set(steps) - PRE_MODEL_STEPS or STOP_AFTER not in steps:
        raise SignalCoverageError("signal-coverage-model-step-present")
    return steps


def _fmt(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.3f}"


def _verdict_sentence(structural: dict, signal: dict) -> tuple[str, str]:
    order = {"unavailable": -1, "low": 0, "mid": 1, "high": 2}
    s, g = order[structural["band"]], order[signal["band"]]
    if structural["band"] == "unavailable" or signal["band"] == "unavailable":
        missing = "structural" if structural["band"] == "unavailable" else "signal"
        return missing, (f"The {missing} axis is unavailable, so no limiting axis is named: structural reachability "
                         f"{_fmt(structural['value'])} ({structural['band']}), signal reachability "
                         f"{_fmt(signal['value'])} ({signal['band']}).")
    if s < g:
        axis = "structural"
    elif g < s:
        axis = "signal"
    else:
        axis = "both"
    text = (f"Structural reachability {_fmt(structural['value'])} ({structural['band']}): that fraction of the support "
            f"targets lies within 3 directed hops of the root; signal reachability {_fmt(signal['value'])} "
            f"({signal['band']}): that fraction of the support documents the lanes' selected candidates would touch. ")
    if axis == "both":
        text += "Both axes sit in the same band; neither limits the campaign more than the other."
    else:
        text += f"The {axis} axis limits the campaign."
    return axis, text


def write_verdict(*, output: Path, experiment_id: str, source_commit: str, tooling_commit: str | None,
                  surface: dict, surface_sha256: str, manifest: dict) -> Path:
    aggregate = surface.get("aggregate") or {}
    structural_value = aggregate.get("fraction_within_3_hops") if surface["status"] == "ok" else None
    union = manifest["union"]
    structural = {"value": structural_value, "band": band(structural_value),
                  "definition": "fraction of distinct support targets within 3 directed hops of the root index document (RA support_reachability_v1)"}
    signal = {"value": union["support_coverage_fraction"], "band": band(union["support_coverage_fraction"]),
              "definition": "fraction of distinct support documents among the candidates the governed lanes would select, union over lanes and seeds",
              "per_lane": {lane: manifest["per_lane"][lane]["support_coverage_fraction"] for lane in manifest["per_lane"]},
              "excluded_lanes": dict(EXCLUDED_LANES)}
    axis, sentence = _verdict_sentence(structural, signal)
    verdict = {
        "schema_version": VERDICT_SCHEMA, "experiment_id": experiment_id,
        "corpus": {"documentation_source_commit": source_commit,
                   "corpus_document_count": aggregate.get("corpus_document_count"),
                   "question_count": aggregate.get("question_count", manifest["question_count"]),
                   "support_documents": manifest["support_documents"]},
        "provenance": {"documentation_source_commit": source_commit, "tooling_commit": tooling_commit},
        "reachability_surface": {"file": REACHABILITY_FILE, "sha256": surface_sha256,
                                 "method": surface.get("method"), "status": surface["status"],
                                 "reason": surface.get("reason"), "root_doc_id": surface.get("root_doc_id")},
        "signal_coverage_manifest": {"file": MANIFEST_FILE, "sha256": manifest["manifest_hash"]},
        "bands": dict(BANDS),
        "structural_reachability": structural, "signal_reachability": signal,
        "answer_support_class_mix": aggregate.get("support_class_mix"),
        "limiting_axis": axis, "sentence": sentence, "written_at": _now(),
    }
    path = output / VERDICT_FILE
    write_json(path, verdict)
    return path


def run_signal_support_coverage(*, config_path: Path, source_repo: Path | None, source_commit: str,
                                workflow_config_dir: Path, input_root: Path, output_root: Path,
                                resume: bool = False, tooling_commit: str | None = None,
                                seeds: Sequence[int] | None = None,
                                workflow_runner: Callable[..., WorkflowRunResult] = run_workflow) -> dict:
    output = _require_dir(output_root, "signal-coverage-output-root")
    support_path, reachability_path = admit_input_root(input_root)
    if tooling_commit is not None and not HEX40.match(tooling_commit):
        raise SignalCoverageError("signal-coverage-tooling-commit")
    manifest_path = output / MANIFEST_FILE
    if manifest_path.is_file() and not resume:
        raise SignalCoverageError("signal-coverage-output-root-exists")
    config = load_experiment_config(config_path, source_commit=source_commit)
    experiment_id = config["experiment_id"]
    configs = workflow_configs(workflow_config_dir, config)
    source = None
    if source_repo is not None:
        source = RepositorySource(repository_path=RepositoryPath(_require_dir(source_repo, "signal-coverage-source-repo")),
                                  expected_commit=SourceCommit(source_commit))
    support = load_support_targets(support_path)
    surface = load_reachability_surface(reachability_path)
    surface_sha256 = sha256_file(reachability_path)
    selected_seeds = list(DIRECT_EXP1_SEEDS) if seeds is None else list(seeds)
    if not selected_seeds or not set(selected_seeds) <= set(DIRECT_EXP1_SEEDS):
        raise SignalCoverageError("signal-coverage-seeds")
    started = _now()
    entries: list[dict] = []
    union_selected: dict[str, ImprovementCandidate] = {}
    union_surfaced: dict[str, ImprovementCandidate] = {}
    per_lane_selected: dict[str, dict[str, ImprovementCandidate]] = {lane.value: {} for lane in LANES}
    per_lane_surfaced: dict[str, dict[str, ImprovementCandidate]] = {lane.value: {} for lane in LANES}
    workflows: dict[str, dict] = {}
    for seed in selected_seeds:
        seed_root = output / str(seed)
        workflow_root = seed_root / WORKFLOW_DIR
        seed_root.mkdir(exist_ok=True)
        result = workflow_runner(config_path=configs[seed], output_dir=workflow_root, source_input=source,
                                 stop_after=STOP_AFTER, allow_live_ollama=False)
        steps = _verify_stopped(result, workflow_root)
        loaded = load_workflow_config(configs[seed])
        checkpoint = json.loads((workflow_root / "workflow_checkpoint.json").read_bytes())
        workflows[str(seed)] = {
            "workflow_config": str(configs[seed]), "workflow_config_sha256": sha256_file(configs[seed]),
            "config_hash": checkpoint["config_hash"], "completed_steps": steps,
            "selection_full_sha256": sha256_file(workflow_root / "stages" / "selection_full" / "improvement_candidates.jsonl"),
            "selection_topology_only_sha256": sha256_file(workflow_root / "stages" / "selection_topology_only" / "improvement_candidates.jsonl"),
        }
        seed_union_selected: dict[str, ImprovementCandidate] = {}
        seed_union_surfaced: dict[str, ImprovementCandidate] = {}
        for condition in LANES:
            selected, surfaced, stage, lane_sha, families = lane_plan(loaded_config=loaded, condition=condition, workflow_root=workflow_root)
            record = coverage_record(seed=seed, lane=condition.value, families=families, selection_stage=stage,
                                     lane_config_sha256=lane_sha, selected=selected, surfaced=surfaced, support=support)
            lane_root = seed_root / condition.value
            lane_root.mkdir(exist_ok=True)
            write_json(lane_root / COVERAGE_FILE, record)
            entries.append(_entry(record, lane_root / COVERAGE_FILE, output))
            for item in selected:
                seed_union_selected[item.candidate_id] = item
                per_lane_selected[condition.value][item.candidate_id] = item
            for item in surfaced:
                seed_union_surfaced[item.candidate_id] = item
                per_lane_surfaced[condition.value][item.candidate_id] = item
        union_record = coverage_record(seed=seed, lane=UNION_LANE, families=[lane.value for lane in LANES],
                                       selection_stage="selection_full+selection_topology_only", lane_config_sha256=None,
                                       selected=list(seed_union_selected.values()), surfaced=list(seed_union_surfaced.values()),
                                       support=support)
        union_root = seed_root / UNION_LANE
        union_root.mkdir(exist_ok=True)
        write_json(union_root / COVERAGE_FILE, union_record)
        entries.append(_entry(union_record, union_root / COVERAGE_FILE, output))
        union_selected.update(seed_union_selected)
        union_surfaced.update(seed_union_surfaced)
    # Candidate ids are content-addressed, so the same candidate at two seeds
    # collapses; the cross-seed union is the set a campaign could touch at all.
    overall = coverage_record(seed=0, lane=UNION_LANE, families=[lane.value for lane in LANES],
                              selection_stage="selection_full+selection_topology_only", lane_config_sha256=None,
                              selected=list(union_selected.values()), surfaced=list(union_surfaced.values()), support=support)
    per_lane = {
        lane: _summary(coverage_record(seed=0, lane=lane, families=[], selection_stage="", lane_config_sha256=None,
                                       selected=list(per_lane_selected[lane].values()),
                                       surfaced=list(per_lane_surfaced[lane].values()), support=support))
        for lane in per_lane_selected
    }
    manifest = finalize_manifest({
        "schema_version": MANIFEST_SCHEMA, "experiment_id": experiment_id, "stage": "signal-support-coverage",
        "source_commit": source_commit, "source_repository": None if source_repo is None else str(source_repo),
        "tooling_commit": tooling_commit, "experiment_config_sha256": sha256_file(config_path),
        "stop_after": STOP_AFTER, "seeds": selected_seeds, "lanes": [lane.value for lane in LANES],
        "excluded_lanes": dict(EXCLUDED_LANES), "support_sha256": sha256_file(support_path),
        "support_documents": len({doc_id for ids in support.values() for doc_id in ids}),
        "question_count": len(support), "reachability_surface_sha256": surface_sha256,
        "reachability_status": surface["status"], "workflows": workflows,
        "entries": entries, "per_lane": per_lane, "union": _summary(overall),
        "started_at": started, "completed_at": _now(),
    })
    write_json(manifest_path, manifest)
    validate_manifest_hash(manifest)
    verdict_path = write_verdict(output=output, experiment_id=experiment_id, source_commit=source_commit,
                                 tooling_commit=tooling_commit, surface=surface, surface_sha256=surface_sha256,
                                 manifest=manifest)
    return {"status": "completed", "manifest": str(manifest_path), "verdict": str(verdict_path),
            "entries": len(entries), "union": manifest["union"], "per_lane": per_lane}


def _summary(record: dict) -> dict:
    return {key: record[key] for key in (
        "candidates_surfaced", "candidates_selected", "candidates_on_support", "support_documents",
        "support_documents_surfaced", "support_documents_reached", "support_documents_reached_ids",
        "support_coverage_fraction", "support_precision", "question_count", "questions_with_a_reached_target",
    )}


def _entry(record: dict, path: Path, output: Path) -> dict:
    return {"seed": record["seed"], "lane": record["lane"], "path": path.relative_to(output).as_posix(),
            "sha256": sha256_file(path), **_summary(record)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="signal-support-coverage", allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path, default=None,
                        help="trusted local clone at --source-commit; omitted, the seed YAML's fixture is used")
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--workflow-config-dir", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tooling-commit", default=None)
    parser.add_argument("--seed", action="append", type=int, choices=DIRECT_EXP1_SEEDS, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        result = run_signal_support_coverage(
            config_path=arguments.config, source_repo=arguments.source_repo,
            source_commit=arguments.source_commit.lower(), workflow_config_dir=arguments.workflow_config_dir,
            input_root=arguments.input_root, output_root=arguments.output_root, resume=arguments.resume,
            tooling_commit=None if arguments.tooling_commit is None else arguments.tooling_commit.lower(),
            seeds=arguments.seed)
    except Exception as error:  # noqa: BLE001 - the failure record is the deliverable
        import traceback
        failure = {"status": "failed", "error": f"{type(error).__name__}: {error}",
                   "traceback": traceback.format_exc(), "recorded_at": _now()}
        try:
            write_json(Path(arguments.output_root) / "signal-coverage-failure.json", failure)
        except OSError:
            pass
        print(json.dumps({"status": "failed", "error": failure["error"]}), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
