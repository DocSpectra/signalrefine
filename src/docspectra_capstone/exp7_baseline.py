"""S056 (E-EXP7): ``exp7-baseline`` -- step 0, the natural-pair reader baseline and the screen.

``plan --snapshot dpre|d1`` switches every eligible episode's clone to that snapshot, authors one
Retrieval Arena ``candidate-retrieve`` request root per episode (the S051b reader block from the
config) and writes ``ra-plan.exp7-baseline-<snapshot>.json`` for the host walker
(``scripts/walk-ra-plan.ps1``). A run whose operator receipt already reads ``completed`` /
``exit_code 0`` for the same request is adopted, never planned again. Both plans start with one
warm-up run on the S053 fixture question against the tracked fixture corpus (S054 [F-D10];
``kind: warmup``, excluded from every table), so no episode run is the model's first call of a pass.

``collect`` reads every receipt, answer and trace, runs the pinned navigation parser once per run
(inside the capsule; its directory mounted read-only) against the episode's changed-path set
(``any_target_reached``, ``cost_to_any_target``) and against the spliced path alone (a diagnostic at
step 0), computes S054's reason vector with S056's empty-answer rule, the screen, the
representatives among screened members, the per-repository counts and the floor, and writes
``baseline.json`` and the reader rows of ``runs.jsonl``. No model is called from here.

S058b: each reader row carries the target's ``landing_rank`` in the landing search; ``landing-ranks``
re-tallies a finished campaign's traces read-only into a separate output file.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from docspectra_capstone.exp7_project import (
    Exp7Error, canonical, checkout, git, load_config, norm, read_json, read_jsonl, sha256_bytes, write_json,
)

PLAN_SCHEMA = "docspectra.direct_exp1_ra_plan.v2"
CONFIG_SCHEMA = "retrieval_arena.candidate_retrieval_config.v1"
REQUEST_SCHEMA = "retrieval_arena.candidate_retrieval_request.v1"
OWNER = ".retrieval-arena-output-owner"
OWNER_TEXT = "retrieval_arena.output_root.v1\n"
RECEIPT = "operator_receipt.v1.json"
SNAPSHOTS = ("dpre", "d1")
# S057: a repository's link-syntax fields, declared beside ``corpus`` and merged into reader requests only.
LINK_FIELDS = ("link_profiles", "link_profile_params")
FLOOR_WORDS = "too few episodes meet the prespecified natural-pair screen for this campaign"


def _episodes(campaign: Path) -> list[dict[str, Any]]:
    return read_json(campaign / "exp7_episodes.v1.json")["episodes"]


def run_id(episode: dict[str, Any], snapshot: str) -> str:
    return f"{episode['key']}-{snapshot}"


def completed(root: Path, request_sha256: str | None = None) -> bool:
    """The adoption key: a completed receipt with exit code 0 (and, when given, the same request)."""
    path = root / "output" / RECEIPT
    if not path.is_file():
        return False
    receipt = read_json(path)
    same = request_sha256 is None or receipt.get("request_sha256") == request_sha256
    return receipt.get("status") == "completed" and receipt.get("exit_code") == 0 and same


def reader_corpus(repository: dict[str, Any]) -> dict[str, Any]:
    """The RA corpus block of a reader request: ``corpus`` plus the repository's declared link fields (S057)."""
    return {**repository["corpus"], **{name: repository[name] for name in LINK_FIELDS if name in repository}}


def reader_request(root: Path, config: dict[str, Any], repository: dict[str, Any], execution_id: str,
                   question: str, query_id: str, commit: str, tree: str) -> str:
    """Author one candidate-retrieve request root; returns the operator request's sha256."""
    inp, out = root / "input", root / "output"
    queries = canonical({"question": question, "question_id": query_id}) + b"\n"
    inventory = [{"path": "questions.jsonl", "sha256": sha256_bytes(queries), "size_bytes": len(queries)}]
    candidate = {"commit": commit, "tree": tree}
    request_config = {"schema_version": CONFIG_SCHEMA, "experiment_id": config["experiment_id"], "execution_id": execution_id,
                      "candidate": candidate, "corpus": reader_corpus(repository), "queries_path": "questions.jsonl",
                      "provider": config["reader"]["provider"], "ranked": config["reader"]["ranked"],
                      "input_inventory": inventory, "input_inventory_sha256": sha256_bytes(canonical(inventory))}
    request_config["output_identity"] = sha256_bytes(canonical({"execution_id": execution_id, "candidate": candidate, "inventory": inventory}))
    config_bytes = canonical(request_config) + b"\n"
    full = sorted([{"path": "config.json", "sha256": sha256_bytes(config_bytes), "size_bytes": len(config_bytes)}, inventory[0]],
                  key=lambda row: row["path"])
    request = canonical({"schema_version": REQUEST_SCHEMA, "command": "candidate-retrieve", "config_path": "config.json",
                         "input_inventory": full, "input_inventory_sha256": sha256_bytes(canonical(full))}) + b"\n"
    if completed(root, sha256_bytes(request)):
        return sha256_bytes(request)
    if root.exists():
        shutil.rmtree(root)
    inp.mkdir(parents=True)
    out.mkdir()
    (out / OWNER).write_text(OWNER_TEXT, encoding="utf-8", newline="\n")
    (inp / "questions.jsonl").write_bytes(queries)
    (inp / "config.json").write_bytes(config_bytes)
    (inp / "operator-request.json").write_bytes(request)
    return sha256_bytes(request)


def warmup_repo(config_path: Path, config: dict[str, Any], campaign: Path) -> tuple[Path, str, str]:
    """The S053 fixture corpus as a one-commit clone (S054 [F-D10]); deterministic identity and dates."""
    corpus_dir = Path(config["warmup"]["corpus_dir"])
    source = corpus_dir if corpus_dir.is_absolute() else config_path.resolve().parents[2] / corpus_dir
    repo = campaign / "warmup" / "repo"
    if not (repo / ".git").exists():
        files = [path for path in sorted(source.rglob("*")) if path.is_file()]
        if not files:
            raise Exp7Error(f"warmup-corpus-empty:{source}")
        for path in files:
            target = repo / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
        git(repo, "init", "-q")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "exp7 warm-up fixture corpus")
    commit = git(repo, "rev-parse", "HEAD").strip()
    checkout(repo, commit)
    return repo, commit, git(repo, "rev-parse", "HEAD^{tree}").strip()


def _step(config: dict[str, Any], capsule_root: str, execution_id: str, candidate_relative: str) -> dict[str, Any]:
    return {"execution_id": f"exp7-{execution_id}", "provider": config["reader"]["provider"]["name"],
            "operation": "candidate-retrieve", "input_root": f"{capsule_root}/reader/{execution_id}/input",
            "output_root": f"{capsule_root}/reader/{execution_id}/output", "candidate_root": f"{capsule_root}/{candidate_relative}"}


def plan(config_path: Path, campaign: Path, capsule_root: str, snapshot: str) -> dict[str, Any]:
    """One snapshot's reader plan: the fixture warm-up first (both snapshots), then every eligible episode."""
    if snapshot not in SNAPSHOTS:
        raise Exp7Error(f"snapshot:{snapshot}")
    config = load_config(config_path)
    repositories = {repository["repository_id"]: repository for repository in config["repositories"]}
    episodes = _episodes(campaign)
    steps, adopted = [], []
    warmup_id = f"warmup-{snapshot}"
    _repo, commit, tree = warmup_repo(config_path, config, campaign)
    root = campaign / "reader" / warmup_id
    request_sha = reader_request(root, config, {"corpus": config["warmup"]["corpus"]}, f"exp7-{warmup_id}",
                                 config["warmup"]["question"], "q_warmup", commit, tree)
    if completed(root, request_sha):
        adopted.append(warmup_id)
    else:
        steps.append(_step(config, capsule_root, warmup_id, "warmup/repo"))
    for episode in episodes:
        execution_id = run_id(episode, snapshot)
        repo = campaign / "repos" / episode["key"]
        commit = episode[snapshot]
        checkout(repo, commit)
        tree = git(repo, "rev-parse", "HEAD^{tree}").strip()
        root = campaign / "reader" / execution_id
        request_sha = reader_request(root, config, repositories[episode["repository_id"]], f"exp7-{execution_id}",
                                     episode["question"], f"q_{episode['key']}", commit, tree)
        if completed(root, request_sha):
            adopted.append(execution_id)
            continue
        steps.append(_step(config, capsule_root, execution_id, f"repos/{episode['key']}"))
    name = f"ra-plan.exp7-baseline-{snapshot}.json"
    write_json(campaign / name, {"schema_version": PLAN_SCHEMA,
                                 "image_receipt": f"/workspace/repo/configs/experiments/{config['reader']['image_receipt']}",
                                 "capsule_output_root": capsule_root, "steps": steps})
    return {"plan": name, "steps": len(steps), "adopted": adopted}


# --- collect -------------------------------------------------------------------------------------------

def receipt_of(campaign: Path, execution_id: str) -> dict[str, Any] | None:
    path = campaign / "reader" / execution_id / "output" / RECEIPT
    return read_json(path) if path.is_file() else None


def _instant(text: str | None) -> datetime | None:
    """An ISO-8601 instant; the walker writes seven fractional digits, which fromisoformat may refuse."""
    if not text:
        return None
    head, _, zone = text.replace("Z", "+00:00").partition("+")
    if "." in head:
        whole, fraction = head.split(".", 1)
        head = f"{whole}.{fraction[:6]}"
    return datetime.fromisoformat(f"{head}+{zone or '00:00'}")


def walk_steps(campaign: Path) -> dict[str, dict[str, Any]]:
    """Per-step host timings from the walker's records (``ra-walk.exp7-baseline-<snapshot>.json``), by execution id."""
    steps: dict[str, dict[str, Any]] = {}
    for snapshot in SNAPSHOTS:
        path = campaign / f"ra-walk.exp7-baseline-{snapshot}.json"
        if path.is_file():
            for step in read_json(path).get("steps") or []:
                steps[step["execution_id"]] = step
    return steps


def run_row(kind: str, execution_id: str, receipt: dict[str, Any], warmup: dict[str, Any] | None,
            step: dict[str, Any] | None = None, warmup_step: dict[str, Any] | None = None) -> dict[str, Any]:
    """One runs.jsonl row: identity, timing, status and the regime label (S54-11).

    The duration is the walker's wall time for the step (container start to exit); the receipt's
    ``started_at``/``finished_at`` bound only RA's publication phase and are kept under ``receipt_*``.
    """
    walk_start, walk_end = _instant((step or {}).get("started_at")), _instant((step or {}).get("completed_at"))
    duration = int((walk_end - walk_start).total_seconds()) if walk_start and walk_end else None
    ok = receipt.get("status") == "completed" and receipt.get("exit_code") == 0
    regime = None
    if kind == "reader":
        warm = warmup is not None and warmup.get("status") == "completed" and warmup.get("exit_code") == 0
        warm_end = _instant((warmup_step or {}).get("completed_at")) or _instant((warmup or {}).get("finished_at"))
        run_start = walk_start or _instant(receipt.get("started_at"))
        regime = "after_warmup" if warm and warm_end and run_start and warm_end <= run_start else "no_completed_warmup_before"
    return {"kind": kind, "run_id": execution_id, "status": "completed" if ok else "failed",
            "exit_code": receipt.get("exit_code"), "request_sha256": receipt.get("request_sha256"),
            "commit": receipt.get("candidate", {}).get("commit"), "tree": receipt.get("candidate", {}).get("tree"),
            "walk_started_at": (step or {}).get("started_at"), "walk_completed_at": (step or {}).get("completed_at"),
            "duration_seconds": duration, "receipt_started_at": receipt.get("started_at"),
            "receipt_finished_at": receipt.get("finished_at"),
            "provider_model_digest": receipt.get("provider", {}).get("model_policy", {}).get("digest"), "regime": regime}


def navigation(parser: Path, traces: Path, support: Path) -> dict[str, Any]:
    completed_run = subprocess.run([sys.executable, "-B", str(parser), "--traces", str(traces), "--support", str(support), "--per-query"],
                                   check=False, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if completed_run.returncode != 0:
        raise Exp7Error(f"navigation-parser-failed:{completed_run.stderr.strip()[:200]}")
    return json.loads(completed_run.stdout)["per_query"][0]


def read_run(campaign: Path, parser: Path, execution_id: str, episode: dict[str, Any], query_id: str) -> dict[str, Any]:
    output = campaign / "reader" / execution_id / "output"
    if not completed(campaign / "reader" / execution_id):
        return {"status": "failed"}
    answers = read_jsonl(output / "generated_answers.v1.jsonl")
    answer = (answers[0].get("generated_answer") if answers else None) or ""
    nav = read_json(output / "navigation.json")
    reach = {}
    for label, ids in (("any", episode["target_doc_ids"]), ("spliced", [episode["spliced_doc_id"]])):
        support = campaign / "nav" / f"{execution_id}.{label}.support.json"
        write_json(support, {"records": [{"query_id": query_id, "target_ids": sorted(ids)}],
                             "targets": [{"corpus_id": episode["repository_id"], "target_id": target} for target in sorted(ids)]})
        reach[label] = navigation(parser, output / "traces", support)
    receipt = read_json(output / RECEIPT)
    return {"status": "ok", "answer": answer if answer.strip() else None, "cited_pages": sorted(answers[0].get("cited_pages") or []) if answers else [],
            "page_opens": nav.get("page_opens"), "model_calls": nav.get("model_calls"), "searches": nav.get("searches"),
            "terminals": nav.get("terminals"), "any_target_reached": reach["any"].get("success"),
            "cost_to_any_target": reach["any"].get("cost_to_first_support"), "landing_hit_any": reach["any"].get("landing_hit"),
            "target_reached": reach["spliced"].get("success"), "cost_to_target": reach["spliced"].get("cost_to_first_support"),
            "landing_rank": landing_rank(output / "traces", episode["spliced_doc_id"])["rank"],
            "request_sha256": receipt.get("request_sha256"), "commit": receipt.get("candidate", {}).get("commit")}


def landing_rank(traces: Path, target_doc_id: str) -> dict[str, Any]:
    """S058b [F2-11]: the target's rank among the files the reader's landing search offered.

    The landing search is the trace's first ``search`` action with ``details.landing``; its ``doc_ids``
    are the offered files in rank order (at most the provider's ``search_hit_files``, 10). A target not
    among them is censored ``not_offered``; a run without a landing search is ``no_landing``.
    """
    files = sorted(traces.glob("*.jsonl")) if traces.is_dir() else []
    if len(files) != 1:
        return {"rank": "no_trace", "offered": 0}
    for line in files[0].read_text(encoding="utf-8").splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("action") == "search":
            details = row.get("details") or {}
            if not details.get("landing"):
                break
            offered = list(details.get("doc_ids") or [])
            return {"rank": offered.index(target_doc_id) + 1 if target_doc_id in offered else "not_offered", "offered": len(offered)}
    return {"rank": "no_landing", "offered": 0}


def landing_ranks(campaign: Path, output: Path) -> dict[str, Any]:
    """The landing ranks of every episode run of a campaign, read-only on the campaign; written to ``output``."""
    rows = []
    for episode in _episodes(campaign):
        for snapshot in SNAPSHOTS:
            traces = campaign / "reader" / run_id(episode, snapshot) / "output" / "traces"
            rows.append({"episode_id": episode["episode_id"], "repository_id": episode["repository_id"], "issue": episode["issue"],
                         "snapshot": snapshot, "target": episode["spliced_doc_id"], **landing_rank(traces, episode["spliced_doc_id"])})
    tally: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = str(row["rank"]) if isinstance(row["rank"], str) else ("1" if row["rank"] == 1 else "2-5" if row["rank"] <= 5 else "6-10")
        tally.setdefault(row["snapshot"], {}).setdefault(bucket, 0)
        tally[row["snapshot"]][bucket] += 1
    result = {"schema_version": "docspectra.exp7_landing_ranks.v1",
              "projection_sha256": sha256_bytes((campaign / "exp7_episodes.v1.json").read_bytes()), "rows": rows,
              "tally": {snapshot: dict(sorted(counts.items())) for snapshot, counts in sorted(tally.items())}}
    write_json(output, result)
    return {"runs": len(rows), "tally": result["tally"]}


def coverage(text: str | None, identifiers: list[str]) -> float | None:
    if not identifiers or text is None:
        return None
    lowered = text.lower()
    return sum(1 for identifier in identifiers if identifier.lower() in lowered) / len(identifiers)


def reasons(dpre: dict[str, Any], d1: dict[str, Any], identifiers: list[str], screen: dict[str, Any]) -> dict[str, Any]:
    """S054's reason vector; an empty or failed answer is ``missing``, never "changed" or "gain" (S056)."""
    both_ok = dpre["status"] == "ok" and d1["status"] == "ok"
    if not both_ok:
        return {name: "missing" for name in ("citations_changed", "cost_changed", "surface_text_changed", "identifier_coverage_gain")}
    answers_present = dpre["answer"] is not None and d1["answer"] is not None
    result = {"citations_changed": dpre["cited_pages"] != d1["cited_pages"],
              "cost_changed": abs((dpre["page_opens"] or 0) - (d1["page_opens"] or 0)) >= screen["page_opens_delta"]
              or abs((dpre["model_calls"] or 0) - (d1["model_calls"] or 0)) >= screen["model_calls_delta"],
              "surface_text_changed": (norm(dpre["answer"]) != norm(d1["answer"])) if answers_present else "missing"}
    if not identifiers:
        result["identifier_coverage_gain"] = "not_applicable"
    elif not answers_present:
        result["identifier_coverage_gain"] = "missing"
    else:
        threshold = screen["identifier_coverage_threshold"]
        result["identifier_coverage_gain"] = coverage(d1["answer"], identifiers) >= threshold > coverage(dpre["answer"], identifiers)
    return result


def screened(reason_vector: dict[str, Any]) -> bool:
    return any(reason_vector[name] is True for name in ("identifier_coverage_gain", "citations_changed", "cost_changed"))


def representatives(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per family: the lowest screened episode id (S056, a declared deviation) beside S054's pre-screen choice."""
    families: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: r["episode_id"]):
        entry = families.setdefault(row["intervention_family"], {"s054_representative": row["episode_id"], "representative": None, "members": []})
        entry["members"].append(row["episode_id"])
        if row["screened"] and entry["representative"] is None:
            entry["representative"] = row["episode_id"]
    return families


def collect(config_path: Path, campaign: Path, parser: Path) -> dict[str, Any]:
    config = load_config(config_path)
    episodes = _episodes(campaign)
    rows = []
    runs_path = campaign / "runs.jsonl"
    logged = set()
    if runs_path.is_file():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                logged.add((row["run_id"], row.get("request_sha256"), row.get("status")))
    anchors = {"config_sha256": sha256_bytes(config_path.read_bytes()),
               "projection_sha256": sha256_bytes((campaign / "exp7_episodes.v1.json").read_bytes())}
    warmups = {snapshot: receipt_of(campaign, f"warmup-{snapshot}") for snapshot in SNAPSHOTS}
    walks = walk_steps(campaign)
    new_log = []

    def log(kind: str, identifier: str, snapshot: str, extra: dict[str, Any]) -> None:
        receipt = receipt_of(campaign, identifier)
        if receipt is None:
            return  # planned but not walked yet: nothing to account for
        row = run_row(kind, identifier, receipt, warmups[snapshot] if kind == "reader" else None,
                      walks.get(f"exp7-{identifier}"), walks.get(f"exp7-warmup-{snapshot}"))
        row.update(anchors)
        row.update(extra)
        if (row["run_id"], row["request_sha256"], row["status"]) not in logged:
            new_log.append(row)
            logged.add((row["run_id"], row["request_sha256"], row["status"]))

    for snapshot in SNAPSHOTS:
        log("warmup", f"warmup-{snapshot}", snapshot, {"stage": "step0"})
    for episode in episodes:
        runs = {snapshot: read_run(campaign, parser, run_id(episode, snapshot), episode, f"q_{episode['key']}") for snapshot in SNAPSHOTS}
        for snapshot, run in runs.items():
            log("reader", run_id(episode, snapshot), snapshot,
                {"stage": "step0", "snapshot": snapshot, "repository_id": episode["repository_id"], "episode_id": episode["episode_id"],
                 "reference_sha256": episode["reference_sha256"], "checklist_sha256": sha256_bytes(canonical(episode["checklist"])),
                 "terminals": run.get("terminals"),
                 "answer_missing": (run.get("answer") is None) if run["status"] == "ok" else None})
        vector = reasons(runs["dpre"], runs["d1"], episode["checklist"].get("required_identifiers") or [], config["screen"])
        rows.append({"episode_id": episode["episode_id"], "repository_id": episode["repository_id"], "issue": episode["issue"],
                     "intervention_family": episode["intervention_family"], "reasons": vector, "screened": screened(vector),
                     "dpre": {k: v for k, v in runs["dpre"].items() if k != "answer"},
                     "d1": {k: v for k, v in runs["d1"].items() if k != "answer"},
                     "answer_dpre": runs["dpre"].get("answer"), "answer_d1": runs["d1"].get("answer")})
    if new_log:
        with runs_path.open("ab") as handle:
            for row in new_log:
                handle.write(canonical(row) + b"\n")
    families = representatives(rows)
    per_repository = {}
    for repository in config["repositories"]:
        mine = [row for row in rows if row["repository_id"] == repository["repository_id"]]
        per_repository[repository["repository_id"]] = {"episodes": len(mine), "screened": sum(1 for row in mine if row["screened"]),
                                                       "families": len({row["intervention_family"] for row in mine}),
                                                       "failed_runs": sum(1 for row in mine for s in SNAPSHOTS if row[s]["status"] != "ok")}
    count = sum(1 for row in rows if row["screened"])
    floor = int(config["floor"])
    result = {"schema_version": "docspectra.exp7_baseline.v1", "rows": rows, "families": families, "per_repository": per_repository,
              "screened_count": count, "episode_count": len(rows),
              "represented_families": sum(1 for entry in families.values() if entry["representative"]),
              "floor": floor, "floor_met": count >= floor, "stop_words": None if count >= floor else FLOOR_WORDS}
    write_json(campaign / "baseline.json", result)
    return {key: value for key, value in result.items() if key not in ("rows", "families")}
