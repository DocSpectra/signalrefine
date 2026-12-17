"""S056 (E-EXP7): ``exp7-evaluate`` -- the candidate reads, the measurements and the BERTScore request.

``reader-plan --style S`` checks out style S's candidate commit in every episode clone that has an
admitted S candidate and writes ``ra-plan.exp7-candidates-<S>.json`` (a fixture warm-up first; the
styles are walked one round at a time because a clone holds one checkout). A candidate is admitted
when it passed the lint and a model fidelity decision ``faithful`` is bound to its span hash
(``fidelity.json``); a style whose unfaithful decisions exceed 30 % of its reviewed candidates is
``style_unfaithful`` and not read (S054). ``natural`` is the step-0 D1 run, reused (S054).

``metrics-plan --phase full-dpre|full-d1`` measures every eligible episode's checkout at that snapshot
with a ``lexicon`` block and ``emit_token_sets`` (the page rows, the snapshot lexicon, the page sets);
``--phase units`` measures one-file repositories -- the enclosing section at Dpre and D1 of every
eligible episode and the span of every admitted candidate of every screened episode -- against the
episode's D1 lexicon (``frozen_snapshot``). ``bertscore-plan`` composes one ``score-bertscore``
request over every read answer against the episode's reference. ``collect`` writes
``evaluation.json`` (one row per episode x candidate in the shape the S055 routine reads) and the
reader rows of ``runs.jsonl``. No model is called from here.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from docspectra_capstone.exp6_sections import section_unit
from docspectra_capstone.exp7_baseline import (
    OWNER, OWNER_TEXT, PLAN_SCHEMA, RECEIPT, completed, read_run, reader_request, run_row, warmup_repo, _step,
)
from docspectra_capstone.exp7_project import (
    Exp7Error, canonical, checkout, git, load_config, norm, read_json, read_jsonl, sha256_bytes, write_json,
)

DOCSTYLE_CONFIG = "retrieval_arena.docstyle_measurement_config.v1"
DOCSTYLE_REQUEST = "retrieval_arena.docstyle_measurement_request.v1"
LEXICON_FILE = "repo_lexicon.v1.json"
TOKEN_SETS = "docstyle_token_sets.v1.jsonl"
UNFAITHFUL_LIMIT = 0.30


def token_f1(answer: str | None, reference: str) -> float | None:
    """S054's token F1 over the normalization; an empty answer is ``missing`` (S056), never 0."""
    if not answer or not answer.strip():
        return None
    a, b = Counter(norm(answer).split()), Counter(norm(reference).split())
    common = sum((a & b).values())
    if not common:
        return 0.0
    precision, recall = common / sum(a.values()), common / sum(b.values())
    return 2 * precision * recall / (precision + recall)


def _episodes(campaign: Path) -> dict[str, dict[str, Any]]:
    return {e["episode_id"]: e for e in read_json(campaign / "exp7_episodes.v1.json")["episodes"]}


def admission(config: dict[str, Any], campaign: Path) -> dict[str, Any]:
    """Per (episode, style): admitted / the exclusion reason; per style: the unfaithful share (S054)."""
    record = read_json(campaign / "candidates.json")["episodes"]
    decisions = {}
    if (campaign / "fidelity.json").is_file():
        for row in read_json(campaign / "fidelity.json")["decisions"]:
            decisions[(row["episode_id"], row["style"])] = row
    styles: dict[str, dict[str, int]] = {}
    status: dict[tuple[str, str], str] = {}
    for episode_id, entry in record.items():
        for style, candidate in entry["candidates"].items():
            if style == "natural":
                status[(episode_id, style)] = "admitted"
                continue
            if candidate["status"] != "ok":
                status[(episode_id, style)] = candidate["status"]
                continue
            decision = decisions.get((episode_id, style))
            if decision is None or decision.get("span_sha256") != candidate["span_sha256"]:
                status[(episode_id, style)] = "fidelity_pending"
                continue
            counts = styles.setdefault(style, {"reviewed": 0, "unfaithful": 0})
            counts["reviewed"] += 1
            if decision["verdict"] == "faithful":
                status[(episode_id, style)] = "admitted"
            else:
                counts["unfaithful"] += 1
                status[(episode_id, style)] = "unfaithful"
    excluded_styles = sorted(style for style, c in styles.items() if c["reviewed"] and c["unfaithful"] / c["reviewed"] > UNFAITHFUL_LIMIT)
    for key, value in list(status.items()):
        if value == "admitted" and key[1] in excluded_styles:
            status[key] = "style_unfaithful"
    return {"status": status, "styles": styles, "excluded_styles": excluded_styles}


def reader_plan(config_path: Path, campaign: Path, capsule_root: str, style: str) -> dict[str, Any]:
    config = load_config(config_path)
    if style not in config["author"]["styles"]:
        raise Exp7Error(f"style:{style}")
    repositories = {r["repository_id"]: r for r in config["repositories"]}
    episodes = _episodes(campaign)
    candidates = read_json(campaign / "candidates.json")["episodes"]
    status = admission(config, campaign)["status"]
    steps, adopted = [], []
    warmup_id = f"warmup-{style}"
    _repo, commit, tree = warmup_repo(config_path, config, campaign)
    root = campaign / "reader" / warmup_id
    sha = reader_request(root, config, {"corpus": config["warmup"]["corpus"]}, f"exp7-{warmup_id}",
                         config["warmup"]["question"], "q_warmup", commit, tree)
    (adopted.append(warmup_id) if completed(root, sha) else steps.append(_step(config, capsule_root, warmup_id, "warmup/repo")))
    planned = 0
    for episode_id, entry in sorted(candidates.items()):
        if status.get((episode_id, style)) != "admitted":
            continue
        episode = episodes[episode_id]
        candidate = entry["candidates"][style]
        repo = campaign / "repos" / episode["key"]
        checkout(repo, candidate["commit"])
        tree = git(repo, "rev-parse", "HEAD^{tree}").strip()
        execution_id = f"{episode['key']}-{style}"
        root = campaign / "reader" / execution_id
        sha = reader_request(root, config, repositories[episode["repository_id"]], f"exp7-{execution_id}",
                             episode["question"], f"q_{episode['key']}", candidate["commit"], tree)
        planned += 1
        if completed(root, sha):
            adopted.append(execution_id)
            continue
        steps.append(_step(config, capsule_root, execution_id, f"repos/{episode['key']}"))
    name = f"ra-plan.exp7-candidates-{style}.json"
    write_json(campaign / name, {"schema_version": PLAN_SCHEMA,
                                 "image_receipt": f"/workspace/repo/configs/experiments/{config['reader']['image_receipt']}",
                                 "capsule_output_root": capsule_root, "steps": steps})
    return {"plan": name, "steps": len(steps), "candidates": planned, "adopted": adopted}


# --- measurements --------------------------------------------------------------------------------------

def _docstyle_root(root: Path, config: dict[str, Any], lexicon: bytes | None = None) -> str:
    """One measure-docstyle request root (adopted when its receipt is completed with no error)."""
    inp, out = root / "input", root / "output"
    files = {"config.json": canonical(config) + b"\n"}
    if lexicon is not None:
        files[LEXICON_FILE] = lexicon
    inventory = [{"path": name, "sha256": sha256_bytes(data), "size_bytes": len(data)} for name, data in sorted(files.items())]
    request = canonical({"schema_version": DOCSTYLE_REQUEST, "command": "measure-docstyle", "config_path": "config.json",
                         "input_inventory": inventory, "input_inventory_sha256": sha256_bytes(canonical(inventory))}) + b"\n"
    receipt = out / RECEIPT
    if receipt.is_file():
        seen = read_json(receipt)
        if seen.get("status") == "completed" and seen.get("error_count") == 0 and seen.get("request_sha256") == sha256_bytes(request):
            return "adopted"
    if root.exists():
        shutil.rmtree(root)
    inp.mkdir(parents=True)
    out.mkdir()
    (out / OWNER).write_text(OWNER_TEXT, encoding="utf-8", newline="\n")
    for name, data in files.items():
        (inp / name).write_bytes(data)
    (inp / "operator-request.json").write_bytes(request)
    return "planned"


def _one_file_repo(repo: Path, relative: str, text: str) -> dict[str, str]:
    if repo.exists():
        shutil.rmtree(repo)
    page = repo / "docs" / relative
    page.parent.mkdir(parents=True)
    page.write_bytes(text.encode("utf-8"))
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "unit")
    return {"commit": git(repo, "rev-parse", "HEAD").strip(), "tree": git(repo, "rev-parse", "HEAD^{tree}").strip()}


def _metrics_step(index: int, capsule_root: str, relative: str, candidate_relative: str) -> dict[str, Any]:
    return {"execution_id": f"exp7-metrics-{index:03d}", "provider": "measure-docstyle", "operation": "measure-docstyle",
            "input_root": f"{capsule_root}/{relative}/input", "output_root": f"{capsule_root}/{relative}/output",
            "candidate_root": f"{capsule_root}/{candidate_relative}"}


def measurement_checkout(campaign: Path, episode: dict[str, Any]) -> Path:
    """The full measurements' own clone of an episode (Dpre and D1 fetched at depth 1 from the episode clone).

    The candidate stage checks candidate commits out in ``repos/<key>``; a full measurement reading the same
    working tree could see a candidate's text mid-write, so the two stages never share a checkout."""
    repo = campaign / "metrics" / "checkouts" / episode["key"]
    source = campaign / "repos" / episode["key"]
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        git(repo, "init", "-q")
    for revision in (episode["dpre"], episode["d1"]):
        try:
            git(repo, "cat-file", "-e", f"{revision}^{{commit}}")
        except Exp7Error:
            git(repo, "fetch", "-q", "--depth", "1", "--upload-pack=git -c safe.directory=* upload-pack",
                f"file://{source.as_posix()}", revision)
    return repo


def metrics_plan(config_path: Path, campaign: Path, capsule_root: str, phase: str) -> dict[str, Any]:
    config = load_config(config_path)
    repositories = {r["repository_id"]: r for r in config["repositories"]}
    episodes = _episodes(campaign)
    steps, adopted = [], 0
    corpus_one_file = {"root": "docs", "extensions": [".md"], "import_policy": "cikm_flat_path_sha1_lower_v1"}
    if phase in ("full-dpre", "full-d1"):
        snapshot = phase.split("-")[1]
        for episode in sorted(episodes.values(), key=lambda e: e["episode_id"]):
            repo = measurement_checkout(campaign, episode)
            checkout(repo, episode[snapshot])
            request = {"schema_version": DOCSTYLE_CONFIG, "corpus_id": f"exp7-{episode['key']}-{snapshot}",
                       "candidate": {"commit": episode[snapshot], "tree": git(repo, "rev-parse", "HEAD^{tree}").strip()},
                       "corpus": repositories[episode["repository_id"]]["corpus"],
                       "lexicon": {"policy": "repo_lexicon_v1", "source_root": ".", "exclude_root": "docs"}, "emit_token_sets": True}
            relative = f"metrics/full/{episode['key']}-{snapshot}"
            if _docstyle_root(campaign / relative, request) == "adopted":
                adopted += 1
                continue
            steps.append(_metrics_step(len(steps) + 1, capsule_root, relative, f"metrics/checkouts/{episode['key']}"))
    elif phase == "units":
        screened = {row["episode_id"] for row in read_json(campaign / "baseline.json")["rows"] if row["screened"]}
        record = read_json(campaign / "candidates.json")["episodes"] if (campaign / "candidates.json").is_file() else {}
        status = admission(config, campaign)["status"] if record else {}
        for episode in sorted(episodes.values(), key=lambda e: e["episode_id"]):
            key = episode["key"]
            lexicon_path = campaign / "metrics" / "full" / f"{key}-d1" / "output" / LEXICON_FILE
            if not lexicon_path.is_file():
                raise Exp7Error(f"d1-lexicon-missing:{key} (walk the full-d1 plan first)")
            lexicon = lexicon_path.read_bytes()
            repo = campaign / "repos" / key
            path = episode["spliced_path"]
            texts = {snapshot: git(None, "show", f"{episode[snapshot]}:{path}", git_dir=repo / ".git") for snapshot in ("dpre", "d1")}
            unit = section_unit(texts["dpre"], texts["d1"])
            page_name = path.rsplit("/", 1)[-1]
            units = [("dpre", unit.dpre_text), ("d1", unit.d1_text)]
            work = [(f"units/sections/{key}/{snapshot}", f"metrics/section/{key}-{snapshot}", page_name, text) for snapshot, text in units]
            if episode["episode_id"] in screened and episode["episode_id"] in record:
                for style, candidate in sorted(record[episode["episode_id"]]["candidates"].items()):
                    if status.get((episode["episode_id"], style)) in ("admitted", "unfaithful", "style_unfaithful", "fidelity_pending") \
                            and candidate.get("span"):
                        work.append((f"units/spans/{key}-{style}", f"metrics/span/{key}-{style}", f"{key}-{style}.md", candidate["span"]))
            for repo_relative, relative, name, text in work:
                identity = _one_file_repo(campaign / repo_relative, name, text)
                request = {"schema_version": DOCSTYLE_CONFIG, "corpus_id": f"exp7-{relative.replace('/', '-')}",
                           "candidate": identity, "corpus": corpus_one_file, "lexicon_path": LEXICON_FILE,
                           "lexicon_commit_policy": "frozen_snapshot", "emit_token_sets": True}
                if _docstyle_root(campaign / relative, request, lexicon) == "adopted":
                    adopted += 1
                    continue
                steps.append(_metrics_step(len(steps) + 1, capsule_root, relative, repo_relative))
    else:
        raise Exp7Error(f"metrics-phase:{phase}")
    name = f"ra-plan.exp7-metrics-{phase}.json"
    write_json(campaign / name, {"schema_version": PLAN_SCHEMA,
                                 "image_receipt": f"/workspace/repo/configs/experiments/{config['metrics']['image_receipt']}",
                                 "capsule_output_root": capsule_root, "steps": steps})
    return {"plan": name, "steps": len(steps), "adopted": adopted}


# --- BERTScore -------------------------------------------------------------------------------------------

def bertscore_receipt(config: dict[str, Any]) -> str:
    """S057: ``bertscore.image_receipt`` when declared (E-EXP7b keeps E-EXP7's scorer), else the reader's."""
    return config.get("bertscore", {}).get("image_receipt", config["reader"]["image_receipt"])


def bertscore_plan(config_path: Path, campaign: Path, capsule_root: str, provider_source: Path) -> dict[str, Any]:
    """One score-bertscore request over every read answer against its episode's reference (S054 [F-C3])."""
    config = load_config(config_path)
    rows = read_json(campaign / "evaluation.json")["rows"]
    pairs = [{"query_id": f"{row['key']}::{row['style']}", "generated_answer": row["answer"], "reference_answer": row["reference"]}
             for row in rows if row.get("status") == "ok" and row.get("answer")]
    root = campaign / "bertscore"
    if root.exists():
        shutil.rmtree(root)
    inp, out = root / "input", root / "output"
    inp.mkdir(parents=True)
    out.mkdir()
    (out / OWNER).write_text(OWNER_TEXT, encoding="utf-8", newline="\n")
    for name in ("provider", "checkpoint"):
        shutil.copytree(provider_source / name, inp / name)
    shutil.copyfile(provider_source / "bertscore_provider.v1.json", inp / "bertscore_provider.v1.json")
    (inp / "answer_pairs.v1.jsonl").write_bytes(b"".join(canonical(pair) + b"\n" for pair in pairs))
    (inp / "config.json").write_bytes(canonical({"schema_version": "retrieval_arena.bertscore_scoring_config.v1",
                                                 "provider_path": "bertscore_provider.v1.json",
                                                 "answer_pairs_path": "answer_pairs.v1.jsonl"}) + b"\n")
    inventory = sorted([{"path": p.relative_to(inp).as_posix(), "sha256": sha256_bytes(p.read_bytes())}
                        for p in inp.rglob("*") if p.is_file()], key=lambda row: row["path"])
    (inp / "operator-request.json").write_bytes(canonical({"schema_version": "retrieval_arena.bertscore_scoring_request.v1",
                                                           "command": "score-bertscore", "config_path": "config.json",
                                                           "input_inventory": inventory,
                                                           "input_inventory_sha256": sha256_bytes(canonical(inventory))}) + b"\n")
    step = {"execution_id": "exp7-bertscore", "provider": "bertscore", "operation": "score-bertscore",
            "input_root": f"{capsule_root}/bertscore/input", "output_root": f"{capsule_root}/bertscore/output"}
    write_json(campaign / "ra-plan.exp7-bertscore.json", {"schema_version": PLAN_SCHEMA,
                                                          "image_receipt": f"/workspace/repo/configs/experiments/{bertscore_receipt(config)}",
                                                          "capsule_output_root": capsule_root, "steps": [step]})
    return {"plan": "ra-plan.exp7-bertscore.json", "pairs": len(pairs)}


# --- collect ---------------------------------------------------------------------------------------------

def _metric_row(campaign: Path, relative: str) -> dict[str, Any] | None:
    path = campaign / relative / "output" / "docstyle_metrics.v1.jsonl"
    rows = read_jsonl(path) if path.is_file() else []
    return rows[0] if rows else None


def collect(config_path: Path, campaign: Path, parser: Path) -> dict[str, Any]:
    config = load_config(config_path)
    episodes = _episodes(campaign)
    record = read_json(campaign / "candidates.json")["episodes"]
    gate = admission(config, campaign)
    walks: dict[str, dict[str, Any]] = {}
    for path in sorted(campaign.glob("ra-walk.exp7-candidates-*.json")):
        for step in read_json(path).get("steps") or []:
            walks[step["execution_id"]] = step
    runs_path = campaign / "runs.jsonl"
    logged = set()
    if runs_path.is_file():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                logged.add((row["run_id"], row.get("request_sha256"), row.get("status")))
    rows, new_log = [], []
    for episode_id, entry in sorted(record.items()):
        episode = episodes[episode_id]
        key = episode["key"]
        for style in ["natural", *config["author"]["styles"]]:
            candidate = entry["candidates"].get(style)
            base = {"episode_id": episode_id, "key": key, "repository_id": episode["repository_id"], "issue": episode["issue"],
                    "family": episode["intervention_family"], "style": style, "reference": episode["reference"]}
            state = gate["status"].get((episode_id, style)) if candidate else "not_generated"
            if state != "admitted":
                rows.append({**base, "status": "excluded", "reason": state})
                continue
            run_id = f"{key}-d1" if style == "natural" else f"{key}-{style}"
            run = read_run(campaign, parser, run_id, episode, f"q_{key}")
            span_row = _metric_row(campaign, f"metrics/span/{key}-{style}")
            metrics = {k: v for k, v in (span_row or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            answer = run.get("answer")
            rows.append({**base, "status": run["status"], "commit": candidate.get("commit"),
                         "fidelity": candidate.get("fidelity", "model_read"), "answer": answer,
                         "token_f1": token_f1(answer, episode["reference"]) if run["status"] == "ok" else None,
                         "target_reached": run.get("target_reached"), "cost_to_target": run.get("cost_to_target"),
                         "any_target_reached": run.get("any_target_reached"), "page_opens": run.get("page_opens"),
                         "model_calls": run.get("model_calls"), "cited_pages": run.get("cited_pages"),
                         "metrics": metrics, "metrics_measured": span_row is not None})
            if style != "natural":
                receipt_path = campaign / "reader" / run_id / "output" / RECEIPT
                if receipt_path.is_file():
                    warm_path = campaign / "reader" / f"warmup-{style}" / "output" / RECEIPT
                    row = run_row("reader", run_id, read_json(receipt_path), read_json(warm_path) if warm_path.is_file() else None,
                                  walks.get(f"exp7-{run_id}"), walks.get(f"exp7-warmup-{style}"))
                    row.update({"stage": "candidates", "style": style, "episode_id": episode_id, "repository_id": episode["repository_id"],
                                "config_sha256": sha256_bytes(config_path.read_bytes()),
                                "candidate_span_sha256": candidate.get("span_sha256"), "answer_missing": answer is None})
                    if (row["run_id"], row["request_sha256"], row["status"]) not in logged:
                        new_log.append(row)
    if new_log:
        with runs_path.open("ab") as handle:
            for row in new_log:
                handle.write(canonical(row) + b"\n")
    write_json(campaign / "evaluation.json", {"schema_version": "docspectra.exp7_evaluation.v1", "rows": rows,
                                              "fidelity": {"styles": gate["styles"], "excluded_styles": gate["excluded_styles"]}})
    statuses = Counter(row["status"] for row in rows)
    return {"rows": len(rows), "statuses": dict(sorted(statuses.items())), "excluded_styles": gate["excluded_styles"],
            "span_metrics_missing": sum(1 for row in rows if row["status"] == "ok" and not row["metrics_measured"])}
