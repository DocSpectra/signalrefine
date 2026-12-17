"""``python -m docspectra_capstone dataset-maker <stage>`` (capsule stages; the host side is ``acquire_github``).

Stages: ``init``, ``preflight-record``, ``discover``, ``fetch-plan --round N``
(exit 3 = empty plan, the loop terminated), ``link-graph --round N``,
``classify``, ``pair``, ``validate``, ``export``, ``report``, ``rules``,
``export-question-set``, ``review <phase>`` (S058b). Every stage after an acquisition round requires
``acquisition_complete.round-N.json`` to match the plan; every stage that
reads the mirror asserts its branch ref unchanged at exit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker import RUN_MANIFEST_SCHEMA
from docspectra_capstone.dataset_maker._io import DatasetMakerError, read_json, read_jsonl, sha256_file, sha256_json, utc_now, write_json
from docspectra_capstone.dataset_maker.config import PILOT_FILE, default_pilot, load_pilot, write_pilot

EXIT_EMPTY_PLAN = 3


def _manifest_path(run_root: Path) -> Path:
    return Path(run_root) / "run_manifest.json"


def _stage_done(run_root: Path, stage: str, summary: dict[str, Any], mirror_head: str | None) -> None:
    path = _manifest_path(run_root)
    manifest = read_json(path)
    manifest["stages"].append({"stage": stage, "at": utc_now(), "summary_sha256": sha256_json(summary), "mirror_head": mirror_head})
    manifest["pilot_sha256"] = sha256_file(Path(run_root) / PILOT_FILE)
    write_json(path, manifest)


def _mirror_head(mirror: Path | None, pilot: dict[str, Any]) -> str | None:
    if mirror is None:
        return None
    from docspectra_capstone.dataset_maker.git_store import GitStore
    return GitStore(mirror).rev_parse(pilot["branch"])


def cmd_init(arguments: argparse.Namespace) -> int:
    run_root = Path(arguments.run)
    run_root.mkdir(parents=True, exist_ok=True)
    if (run_root / PILOT_FILE).exists():
        raise DatasetMakerError("init-run-exists")
    pilot = default_pilot(arguments.repository)
    if arguments.limit:
        pilot["limit"] = arguments.limit
    write_pilot(run_root, pilot)
    write_json(_manifest_path(run_root), {"schema_version": RUN_MANIFEST_SCHEMA, "run_id": arguments.run_id or f"dm-{run_root.name}",
                                          "created_at": utc_now(), "pilot_sha256": sha256_file(run_root / PILOT_FILE), "stages": []})
    print(json.dumps({"run": str(run_root), "pilot": str(run_root / PILOT_FILE), "next": "fill assist_models and reviewers, then preflight-fetch"}))
    return 0


def cmd_preflight_record(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.git_store import GitStore
    run_root, pilot = Path(arguments.run), load_pilot(arguments.run)
    store = GitStore(arguments.mirror)
    head = store.rev_parse(pilot["branch"])
    pin = pilot["pin_commit"] or head
    record: dict[str, Any] = {"schema_version": "docspectra.dataset_maker_preflight_record.v1", "mirror_head": head, "pin": pin,
                              "pin_is_reachable": store.is_ancestor(pin, head), "licenses": {}, "recorded_at": utc_now()}
    for label, sha in (("pin", pin), ("window_start_commit", None)):
        if sha is None:
            frame = store.first_parent_frame(pin, pilot["window_start"]) if pilot["window_start"] else []
            sha = frame[-1].sha if frame else None
            record["frame_commits"] = len(frame)
        if sha is None:
            continue
        for name in ("LICENSE", "LICENSE.md", "LICENSE.txt"):
            content = store.show_file(sha, name)
            if content is not None:
                text = content.decode("utf-8", "replace")
                record["licenses"][label] = {"revision": sha, "file": name, "sha256": sha256_json(text),
                                             "first_line": text.strip().splitlines()[0][:120] if text.strip() else ""}
                break
    write_json(run_root / "preflight_record.json", record)
    _stage_done(run_root, "preflight-record", record, head)
    print(json.dumps(record))
    return 0


def cmd_discover(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.discover import discover
    pilot = load_pilot(arguments.run)
    summary = discover(arguments.run, arguments.mirror, pilot)
    _stage_done(arguments.run, "discover", summary, _mirror_head(arguments.mirror, pilot))
    print(json.dumps(summary))
    return 0


def cmd_fetch_plan(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.discover import plan_round, require_round_complete
    pilot = load_pilot(arguments.run)
    if arguments.round > pilot["max_rounds"]:
        print(json.dumps({"round": arguments.round, "descriptors": 0, "terminated": "max_rounds"}))
        return EXIT_EMPTY_PLAN
    if arguments.round > 1:
        require_round_complete(arguments.run, arguments.round - 1)
    plan = plan_round(arguments.run, pilot, arguments.round)
    _stage_done(arguments.run, f"fetch-plan-{arguments.round}", plan, None)
    print(json.dumps({"round": arguments.round, "descriptors": len(plan["descriptors"])}))
    return EXIT_EMPTY_PLAN if not plan["descriptors"] else 0


def cmd_link_graph(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.discover import require_round_complete
    from docspectra_capstone.dataset_maker.link_graph import build_link_graph
    pilot = load_pilot(arguments.run)
    require_round_complete(arguments.run, arguments.round)
    graph = build_link_graph(arguments.run, pilot, arguments.round)
    _stage_done(arguments.run, f"link-graph-{arguments.round}", graph["counts"], None)
    print(json.dumps({"round": arguments.round, "counts": graph["counts"], "unresolved": len(graph["unresolved"])}))
    return 0


def _latest_round(run_root: Path) -> int:
    rounds = sorted(int(p.name.split("round-")[1].split(".")[0]) for p in Path(run_root).glob("link_graph.round-*.json"))
    if not rounds:
        raise DatasetMakerError("link-graph-missing")
    return rounds[-1]


def cmd_classify(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.classify import classify_run
    from docspectra_capstone.dataset_maker.discover import require_round_complete
    pilot = load_pilot(arguments.run)
    round_number = arguments.round or _latest_round(arguments.run)
    require_round_complete(arguments.run, round_number)
    summary = classify_run(arguments.run, arguments.mirror, pilot, round_number)
    _stage_done(arguments.run, "classify", summary, _mirror_head(arguments.mirror, pilot))
    print(json.dumps(summary))
    return 0


def cmd_pair(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.snapshots import pair_run
    pilot = load_pilot(arguments.run)
    summary = pair_run(arguments.run, arguments.mirror, pilot)
    _stage_done(arguments.run, "pair", summary, _mirror_head(arguments.mirror, pilot))
    print(json.dumps(summary))
    return 0


def cmd_export(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.export import export_run
    pilot = load_pilot(arguments.run)
    summary = export_run(arguments.run, arguments.mirror, pilot)
    _stage_done(arguments.run, "export", summary, _mirror_head(arguments.mirror, pilot))
    print(json.dumps(summary))
    return 0


def cmd_validate(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.git_store import GitStore
    from docspectra_capstone.dataset_maker.validate import validate_run
    store = GitStore(arguments.mirror) if arguments.mirror else None
    result = validate_run(arguments.run, blob_lookup=(lambda rev, path: store.show_file(rev, path)) if store else None)
    write_json(Path(arguments.run) / "validation.json", result)
    print(json.dumps({"ok": result["ok"], "episodes": result["episodes"], "failures": len(result["failures"])}))
    if not result["ok"]:
        for key, problems in result["failures"].items():
            print(f"{key}: {'; '.join(problems[:6])}", file=sys.stderr)
        return 1
    _stage_done(arguments.run, "validate", result, None)
    return 0


def cmd_report(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.report import write_report
    pilot = load_pilot(arguments.run)
    summary = write_report(arguments.run, pilot)
    print(json.dumps(summary))
    return 0


def cmd_rules(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.classify import rules_catalogue
    print(json.dumps(rules_catalogue(), indent=1 if arguments.pretty else None, sort_keys=True, ensure_ascii=False))
    return 0


def cmd_export_question_set(arguments: argparse.Namespace) -> int:
    from docspectra_capstone.dataset_maker.adapter_capstone import export_question_set
    pilot = load_pilot(arguments.run)
    manifest = export_question_set(arguments.run, arguments.mirror, pilot, status=arguments.status, out=arguments.out,
                                   target_commit=arguments.target_commit)
    print(json.dumps({"exported": manifest["counts"], "hygiene": manifest["hygiene"]["rule_counts"], "set_sha256": manifest["set_sha256"]}))
    return 0


REVIEW_PHASES = ("bundles", "judge-a-export", "judge-a-import", "plan", "full-review-page", "labels", "checklist-page", "finalize",
                 "graduation")


def cmd_review(arguments: argparse.Namespace) -> int:
    """S058b: the calibrated review stage over one run root (stage root ``<run>/review`` unless ``--stage-root``)."""
    from datetime import datetime, timezone
    from docspectra_capstone.dataset_maker.review import bundle, judges, stage
    config = judges.load_stage_config(arguments.config, arguments.repo_root)
    stage_root = arguments.stage_root or Path(arguments.run) / "review"
    items = read_json(arguments.items)["items"] if arguments.items else None
    if arguments.phase == "bundles":
        if arguments.mirror is None or arguments.stratum is None or arguments.corpus is None or arguments.repository is None:
            raise DatasetMakerError("review-bundles-needs-mirror-stratum-corpus-repository")
        corpora = read_json(arguments.corpus)["repositories"]
        if arguments.repository not in corpora:
            raise DatasetMakerError(f"review-corpus-unknown:{arguments.repository}")
        as_of = datetime.fromisoformat(arguments.as_of + "T00:00:00+00:00") if arguments.as_of else datetime.now(timezone.utc)
        result = bundle.write_bundles(Path(arguments.run), arguments.mirror, stage_root, config, corpora[arguments.repository],
                                      arguments.stratum, as_of)
        result["as_of"] = as_of.date().isoformat()
    elif arguments.phase == "judge-a-export":
        result = judges.export_judge_a(config, stage_root, arguments.variant, items)
    elif arguments.phase == "judge-a-import":
        if not (arguments.model and arguments.effort and arguments.date):
            raise DatasetMakerError("judge-a-import-needs-model-effort-date")
        result = judges.import_judge_a(config, stage_root, arguments.variant, arguments.model, arguments.effort, arguments.date)
    elif arguments.phase == "plan":
        result = stage.plan(config, stage_root)
    elif arguments.phase == "full-review-page":
        result = stage.full_review_page(config, stage_root)
    elif arguments.phase == "labels":
        result = stage.import_labels(stage_root, arguments.labels)
    elif arguments.phase == "checklist-page":
        result = stage.write_checklist_page(stage_root)
    elif arguments.phase == "graduation":
        # --run is the directory holding the run roots; every <run>/review/review_stage.json is read
        result = stage.graduation_report(config, sorted(Path(arguments.run).glob("*/review/review_stage.json")))
    else:
        identity = read_json(stage_root / "judge_a_identity.json")
        result = stage.finalize(config, stage_root, Path(arguments.run), arguments.checklists, arguments.source, identity)
    print(json.dumps(result, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docspectra-capstone dataset-maker")
    commands = parser.add_subparsers(dest="stage", required=True)

    def common(sub: argparse.ArgumentParser, *, mirror: bool = True, round_: bool = False, round_required: bool = False) -> None:
        sub.add_argument("--run", required=True, type=Path)
        if mirror:
            sub.add_argument("--mirror", required=True, type=Path)
        if round_:
            sub.add_argument("--round", type=int, required=round_required, default=None)

    init = commands.add_parser("init"); init.add_argument("--run", required=True, type=Path)
    init.add_argument("--repository", required=True); init.add_argument("--run-id", default=None); init.add_argument("--limit", type=int, default=None)
    init.set_defaults(handler=cmd_init)
    pre = commands.add_parser("preflight-record"); common(pre); pre.set_defaults(handler=cmd_preflight_record)
    disc = commands.add_parser("discover"); common(disc); disc.set_defaults(handler=cmd_discover)
    plan = commands.add_parser("fetch-plan"); common(plan, mirror=False, round_=True, round_required=True); plan.set_defaults(handler=cmd_fetch_plan)
    graph = commands.add_parser("link-graph"); common(graph, mirror=False, round_=True, round_required=True); graph.set_defaults(handler=cmd_link_graph)
    classify = commands.add_parser("classify"); common(classify, round_=True); classify.set_defaults(handler=cmd_classify)
    pair = commands.add_parser("pair"); common(pair); pair.set_defaults(handler=cmd_pair)
    export = commands.add_parser("export"); common(export); export.set_defaults(handler=cmd_export)
    validate = commands.add_parser("validate"); validate.add_argument("--run", required=True, type=Path)
    validate.add_argument("--mirror", type=Path, default=None); validate.set_defaults(handler=cmd_validate)
    report = commands.add_parser("report"); report.add_argument("--run", required=True, type=Path); report.set_defaults(handler=cmd_report)
    rules = commands.add_parser("rules"); rules.add_argument("--print", action="store_true"); rules.add_argument("--pretty", action="store_true")
    rules.set_defaults(handler=cmd_rules)
    qs = commands.add_parser("export-question-set"); common(qs)
    qs.add_argument("--status", required=True, choices=("unreviewed", "provisional", "core")); qs.add_argument("--out", required=True, type=Path)
    qs.add_argument("--target-commit", default=None); qs.set_defaults(handler=cmd_export_question_set)
    review = commands.add_parser("review", help="S058b: the calibrated review stage")
    review.add_argument("phase", choices=REVIEW_PHASES)
    review.add_argument("--run", required=True, type=Path)
    review.add_argument("--config", required=True, type=Path, help="configs/review/review_stage_v1.json")
    review.add_argument("--repo-root", required=True, type=Path, help="this repository (the judge prompt)")
    review.add_argument("--stage-root", type=Path, default=None)
    review.add_argument("--mirror", type=Path, default=None)
    review.add_argument("--stratum", default=None, help="bundles: the repository-year key")
    review.add_argument("--corpus", type=Path, default=None, help="bundles: configs/review/corpora.json")
    review.add_argument("--repository", default=None, help="bundles: the repository key in the corpora file")
    review.add_argument("--as-of", default=None, help="bundles: the stage date (YYYY-MM-DD) for the contamination flag")
    review.add_argument("--items", type=Path, default=None, help="a JSON file {items: [...]} restricting a judge phase")
    review.add_argument("--variant", choices=("search", "bundle_only"), default="search")
    review.add_argument("--model", default=None); review.add_argument("--effort", default=None); review.add_argument("--date", default=None)
    review.add_argument("--labels", type=Path, default=None)
    review.add_argument("--checklists", type=Path, default=None)
    review.add_argument("--source", default=None, help="finalize: the approval file's source string")
    review.set_defaults(handler=cmd_review)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.handler(arguments)
    except DatasetMakerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
