"""S056 (E-EXP7): ``exp7-analyze`` -- the prespecified tables, per repository first and then pooled.

Step 0: the screen and its reasons, the floor, and the natural pairs' measurement deltas (page and
enclosing section) with the identifier / lexicon set differences (``docstyle_token_sets``) and Q1b
under S056's fraction rule. The candidate stage: S054's manipulation check (a tie is a non-hit in
the denominator; tie counts reported; also without Argo CD's episodes) and the per-family selection
tables of the S055 routine (``analysis/exp6_identifiers``, reused) with S056's selector manifest; for
every pooled verdict the leave-one-repository-out direction and ``single_repository_driven``; the
count of episodes where a family's top candidate is also the volume-top. Descriptive, no interval,
no test. Reads the campaign root only; writes ``analysis.json``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from docspectra_capstone.analysis.exp6_identifiers import CHANNELS, CONTRASTS, manipulation_check, representatives, selection_tables
from docspectra_capstone.exp7_project import episode_key, load_config, read_json, read_jsonl, sha256_bytes, write_json

SELECTORS: dict[str, tuple[str, int]] = {
    "entity": ("unique_lexicon_mention_count", +1), "vagueness": ("vagueness_density", -1),
    "structure": ("list_item_count", +1), "imperative": ("imperative_verb_ratio", +1), "volume": ("word_count", +1),
}
PRIMARY: dict[str, tuple[str, ...]] = {
    "entity": ("target_reached", "cost_to_target"), "structure": ("target_reached", "cost_to_target"),
    "vagueness": ("token_f1", "bertscore_f1"), "imperative": ("token_f1", "bertscore_f1"), "volume": tuple(CHANNELS),
}
STEP0_COLUMNS = ("word_count", "unique_lexicon_mention_count", "lexicon_mention_density", "unique_identifier_count",
                 "identifier_density", "entity_density", "vagueness_density", "list_item_count", "imperative_verb_ratio")
SEPARATE_SCREENED, SEPARATE_UNSCREENED = 0.75, 0.33


def _rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.is_file() else []


def _page(campaign: Path, key: str, snapshot: str, doc_path: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The spliced page's metric row and token-set row in a full snapshot measurement."""
    out = campaign / "metrics" / "full" / f"{key}-{snapshot}" / "output"
    metric = next((row for row in _rows(out / "docstyle_metrics.v1.jsonl") if row["doc_path"] == doc_path), None)
    sets = next((row for row in _rows(out / "docstyle_token_sets.v1.jsonl") if row["doc_path"] == doc_path), None)
    return metric, sets


def _unit(campaign: Path, relative: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    out = campaign / relative / "output"
    metrics, sets = _rows(out / "docstyle_metrics.v1.jsonl"), _rows(out / "docstyle_token_sets.v1.jsonl")
    return (metrics[0] if metrics else None), (sets[0] if sets else None)


def set_difference(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any] | None:
    if before is None or after is None:
        return None
    result = {}
    for name in ("identifier_set", "lexicon_mention_set"):
        a, b = set(before.get(name) or []), set(after.get(name) or [])
        result[name.replace("_set", "s_added")] = sorted(b - a)
        result[name.replace("_set", "s_removed")] = sorted(a - b)
    return result


def _delta(before: dict[str, Any] | None, after: dict[str, Any] | None, column: str) -> float | None:
    if before is None or after is None or before.get(column) is None or after.get(column) is None:
        return None
    return after[column] - before[column]


def step0(campaign: Path, config: dict[str, Any]) -> dict[str, Any]:
    episodes = read_json(campaign / "exp7_episodes.v1.json")["episodes"]
    baseline = read_json(campaign / "baseline.json")
    screen = {row["episode_id"]: row for row in baseline["rows"]}
    table = []
    for episode in episodes:
        key, root = episode["key"], config_root(config, episode)
        doc_path = episode["spliced_path"][len(root) + 1:]
        page = {s: _page(campaign, key, s, doc_path) for s in ("dpre", "d1")}
        section = {s: _unit(campaign, f"metrics/section/{key}-{s}") for s in ("dpre", "d1")}
        row = screen.get(episode["episode_id"], {})
        table.append({"episode_id": episode["episode_id"], "repository_id": episode["repository_id"], "issue": episode["issue"],
                      "family": episode["intervention_family"], "screened": bool(row.get("screened")), "reasons": row.get("reasons"),
                      "fence_only": episode["fence_only"], "section_status": episode["section"]["status"],
                      "page_deltas": {c: _delta(page["dpre"][0], page["d1"][0], c) for c in STEP0_COLUMNS},
                      "section_deltas": {c: _delta(section["dpre"][0], section["d1"][0], c) for c in STEP0_COLUMNS},
                      "page_sets": set_difference(page["dpre"][1], page["d1"][1]),
                      "section_sets": set_difference(section["dpre"][1], section["d1"][1])})
    return {"episodes": table, "q1b": q1b(table), "per_repository": {
        repo: {"episodes": len(rows), "screened": sum(1 for r in rows if r["screened"])}
        for repo, rows in _by_repository(table).items()}, "screened_count": baseline["screened_count"],
        "floor": baseline["floor"], "floor_met": baseline["floor_met"]}


def config_root(config: dict[str, Any], episode: dict[str, Any]) -> str:
    return next(r["corpus"]["root"] for r in config["repositories"] if r["repository_id"] == episode["repository_id"]).rstrip("/")


def _by_repository(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["repository_id"], []).append(row)
    return grouped


def q1b(table: list[dict[str, Any]]) -> dict[str, Any]:
    """S056's fraction rule per family column: seen (section delta > 0) on >= 75 % of screened families and
    <= 33 % of unscreened families that can be seen (not fence-only); one entry per family (lowest id)."""
    families: dict[str, dict[str, Any]] = {}
    for row in sorted(table, key=lambda r: r["episode_id"]):
        families.setdefault(row["family"], row)
    result = {}
    for column in ("unique_lexicon_mention_count", "unique_identifier_count", "entity_density"):
        screened = [r for r in families.values() if r["screened"] and r["section_deltas"].get(column) is not None]
        unscreened = [r for r in families.values() if not r["screened"] and not r["fence_only"]
                      and r["section_deltas"].get(column) is not None]
        seen_s = sum(1 for r in screened if r["section_deltas"][column] > 0)
        seen_u = sum(1 for r in unscreened if r["section_deltas"][column] > 0)
        separates = bool(screened) and bool(unscreened) and seen_s / len(screened) >= SEPARATE_SCREENED \
            and seen_u / len(unscreened) <= SEPARATE_UNSCREENED
        result[column] = {"screened_seen": seen_s, "screened": len(screened), "unscreened_seen": seen_u,
                          "unscreened": len(unscreened), "separates": separates}
    return result


def manipulation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """S054's check verbatim (ties in the denominator) plus the tie count per contrast."""
    result = manipulation_check(rows, SELECTORS, CONTRASTS)
    reps = representatives(rows)
    for family, (style_a, style_b) in CONTRASTS.items():
        column = SELECTORS[family][0]
        ties = 0
        for episode_id in reps:
            a = next((r for r in rows if r["episode_id"] == episode_id and r["style"] == style_a and r.get("status") == "ok"), None)
            b = next((r for r in rows if r["episode_id"] == episode_id and r["style"] == style_b and r.get("status") == "ok"), None)
            if a and b and a["metrics"].get(column) is not None and b["metrics"].get(column) is not None \
                    and a["metrics"][column] == b["metrics"][column]:
                ties += 1
        result[family]["ties"] = ties
        result[family]["selector"] = column
    return result


def _direction(pooled: dict[str, int]) -> int:
    difference = pooled["win"] - pooled["loss"]
    return (difference > 0) - (difference < 0)


def selection(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tables = selection_tables(rows, SELECTORS, CHANNELS)
    for family, table in tables.items():
        column = SELECTORS[family][0]
        table["top_coincides_with_volume"] = sum(
            1 for entry in table["per_episode"]
            if entry["channels"] and next(iter(entry["channels"].values()))["family_top"]
            == next(iter(entry["channels"].values()))["volume_top"])
        table["primary_channels"] = list(PRIMARY[family])
        table["selector"] = column
    return tables


def single_repository_driven(rows: list[dict[str, Any]], pooled: dict[str, Any]) -> dict[str, Any]:
    """Per family and primary channel: the leave-one-repository-out direction; labelled when any leave-one-out
    changes sign(W - L) (W = L counts as a change from a non-zero sign) or leaves fewer than 3 decided episodes."""
    repositories = sorted({row["repository_id"] for row in rows})
    labels: dict[str, Any] = {}
    for family in SELECTORS:
        labels[family] = {}
        for channel in PRIMARY[family]:
            base = pooled[family]["pooled"][channel]
            direction = _direction(base)
            outs = {}
            driven = False
            for repository in repositories:
                kept = [row for row in rows if row["repository_id"] != repository]
                if not kept:
                    continue
                table = selection_tables(kept, {family: SELECTORS[family]}, CHANNELS)[family]["pooled"][channel]
                decided = table["win"] + table["loss"] + table["tie"]
                outs[repository] = {"win": table["win"], "loss": table["loss"], "tie": table["tie"], "direction": _direction(table)}
                if _direction(table) != direction or decided < 3:
                    driven = True
            labels[family][channel] = {"direction": direction, "leave_one_out": outs, "single_repository_driven": driven}
    return labels


def join_bertscore(campaign: Path, rows: list[dict[str, Any]]) -> int:
    path = campaign / "bertscore" / "output" / "bertscore_scores.v1.json"
    if not path.is_file():
        return 0
    document = read_json(path)
    records = document.get("records") or document.get("scores") or []
    scores = {row["query_id"]: row.get("f1", row.get("bertscore_f1", row.get("score"))) for row in records
              if isinstance(row, dict) and "query_id" in row}
    joined = 0
    for row in rows:
        value = scores.get(f"{row['key']}::{row['style']}")
        row["bertscore_f1"] = value
        joined += value is not None
    return joined


# --- S057: the E-EXP7b comparison with mechanical attribution -------------------------------------

COMPARISON_FILES = ("baseline.json", "evaluation.json", "analysis.json")
CONTROLLER_FIELDS = {"search": ("query", "doc_ids"), "open": ("doc_id",), "back": ()}
ACTION_FIELDS = ("action", "doc_id", "query", "cited_pages", "text")
SNAPSHOT_RUNS = ("dpre", "d1")


def _trace(run: Path) -> list[dict[str, Any]] | None:
    traces = sorted((run / "output" / "traces").glob("*.jsonl")) if (run / "output" / "traces").is_dir() else []
    return read_jsonl(traces[0]) if len(traces) == 1 else None


def _edges(run: Path) -> dict[str, list[str]]:
    edges: dict[str, set[str]] = {}
    path = run / "output" / "graph_edges.csv"
    if path.is_file():
        for row in csv.DictReader(path.read_text(encoding="utf-8").splitlines()):
            if row.get("source") and row.get("target"):
                edges.setdefault(row["source"], set()).add(row["target"])
    return {source: sorted(targets) for source, targets in edges.items()}


def _controller(row: dict[str, Any]) -> tuple[Any, ...]:
    fields = CONTROLLER_FIELDS.get(row["action"], ("cited_pages", "text"))
    return (row["action"], *(json.dumps(row["details"].get(name), sort_keys=True) for name in fields))


def first_divergence(before: list[dict[str, Any]], after: list[dict[str, Any]],
                     edges_before: dict[str, list[str]], edges_after: dict[str, list[str]]) -> tuple[str, int | None]:
    """S057 [F2-1]: walk both traces' provider calls in request order; at call i the inputs are equal iff the
    controller rows before it (the landing search plus one row per accepted call) agree, the current page is the
    same, and the page's offered links (its graph edges; the trace records only their count) are the same. The
    first unequal call is ``links`` if the link sets differ, else ``other`` if the requested actions differ, else
    ``recovery`` if the reader-v2 call was a recovered refusal. Nothing after the first recovery is classed. A
    provider-error entry (no requested action) at the first unequal call is ``other``."""
    calls_b, calls_a = before[-1]["provider_calls"], after[-1]["provider_calls"]
    rows_b = [_controller(r) for r in before[1:-1] if r["action"] != "stop"]
    rows_a = [_controller(r) for r in after[1:-1] if r["action"] != "stop"]
    for index in range(max(len(calls_b), len(calls_a))):
        if index >= len(calls_b) or index >= len(calls_a) or rows_b[:index + 1] != rows_a[:index + 1] \
                or calls_b[index].get("current_page") != calls_a[index].get("current_page")                 or "error" in calls_b[index] or "error" in calls_a[index]:
            return "other", index + 1
        page = calls_b[index]["current_page"]
        if page is not None and edges_before.get(page, []) != edges_after.get(page, []):
            return "links", index + 1
        requested_b, requested_a = calls_b[index].get("requested_action") or {}, calls_a[index].get("requested_action") or {}
        if any(requested_b.get(name) != requested_a.get(name) for name in ACTION_FIELDS):
            return "other", index + 1
        if calls_a[index].get("recovered"):
            return "recovery", index + 1
    same = before[-1]["terminal"] == after[-1]["terminal"] and before[-1]["answer"] == after[-1]["answer"]
    return ("none" if same else "other"), None


def actions_agree_to_terminal(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> bool:
    """S057 (Fable round 3 P2-3): both requested-action sequences equal on the action fields through both terminals,
    so a ``links`` run that agrees is the same walk on a richer graph."""
    def sequence(trace: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [tuple(json.dumps((call.get("requested_action") or {}).get(name), sort_keys=True) for name in ACTION_FIELDS)
                for call in trace[-1]["provider_calls"]]
    return sequence(before) == sequence(after) and before[-1]["terminal"] == after[-1]["terminal"]


def _outcome(trace: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if trace is None:
        return None
    terminal = trace[-1]
    return {"terminal": terminal["terminal"]["reason"], "empty_answer": not (terminal["answer"].get("text") or "").strip(),
            "model_calls": terminal["model_calls"], "opens": terminal["opens"],
            "links_offered": sum(call.get("links_offered", 0) for call in terminal["provider_calls"]),
            "recoveries": terminal.get("invalid_actions_recovered", {}).get("count", 0)}


def _reach(campaign: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """(key, snapshot or style) -> target_reached / cost_to_target / screened, from the campaign's own tables."""
    reach: dict[tuple[str, str], dict[str, Any]] = {}
    if (campaign / "baseline.json").is_file():
        for row in read_json(campaign / "baseline.json")["rows"]:
            for snapshot in SNAPSHOT_RUNS:
                side = row.get(snapshot) or {}
                reach[(episode_key(row["episode_id"]), snapshot)] = {
                    "target_reached": side.get("target_reached"), "cost_to_target": side.get("cost_to_target"),
                    "screened": bool(row.get("screened"))}
    if (campaign / "evaluation.json").is_file():
        for row in read_json(campaign / "evaluation.json")["rows"]:
            reach[(row["key"], row["style"])] = {"target_reached": row.get("target_reached"),
                                                 "cost_to_target": row.get("cost_to_target"), "screened": True}
    return reach


def comparison(config: dict[str, Any], campaign: Path, other: Path) -> dict[str, Any]:
    """Per run, then per class: E-EXP7 (``other``) beside this campaign, run ids paired by name; a candidate run
    is paired only when both campaigns read the same candidate commit. Refused when the bound inputs differ."""
    bound = config["comparison"]["sha256"]
    observed = {name: sha256_bytes((other / name).read_bytes()) if (other / name).is_file() else None for name in COMPARISON_FILES}
    if observed != bound:
        return {"status": "refused", "reason": "comparison-inputs-mismatch", "bound": bound, "observed": observed}
    reach_before, reach_after = _reach(other), _reach(campaign)
    runs = []
    for run in sorted(p for p in (campaign / "reader").iterdir() if p.is_dir() and not p.name.startswith("warmup-")):
        before_run = other / "reader" / run.name
        key, arm = run.name.split("-", 1)
        entry: dict[str, Any] = {"run_id": run.name, "key": key, "arm": arm}
        trace_b, trace_a = (_trace(before_run) if before_run.is_dir() else None), _trace(run)
        commits = [read_json(r / "input" / "config.json")["candidate"]["commit"] if (r / "input" / "config.json").is_file()
                   else None for r in (before_run, run)]
        if trace_b is None or trace_a is None:
            entry["first_divergence"] = "missing"
        elif arm not in SNAPSHOT_RUNS and commits[0] != commits[1]:
            entry["first_divergence"] = "unpaired"
        else:
            entry["first_divergence"], entry["divergence_call"] = first_divergence(trace_b, trace_a, _edges(before_run), _edges(run))
            entry["actions_agree_to_terminal"] = actions_agree_to_terminal(trace_b, trace_a)
        entry["before"], entry["after"] = _outcome(trace_b), _outcome(trace_a)
        entry["reach_before"], entry["reach_after"] = reach_before.get((key, arm)), reach_after.get((key, arm))
        runs.append(entry)
    classes: dict[str, dict[str, int]] = {}
    for entry in runs:
        summary = classes.setdefault(entry["first_divergence"], {"runs": 0, "empty_before": 0, "empty_after": 0,
                                                                  "reached_before": 0, "reached_after": 0, "recoveries": 0,
                                                                  "actions_agree_to_terminal": 0})
        summary["runs"] += 1
        summary["actions_agree_to_terminal"] += bool(entry.get("actions_agree_to_terminal"))
        for side in ("before", "after"):
            outcome, reach = entry[side], entry[f"reach_{side}"] or {}
            summary[f"empty_{side}"] += bool(outcome and outcome["empty_answer"])
            summary[f"reached_{side}"] += bool(reach.get("target_reached"))
        summary["recoveries"] += (entry["after"] or {}).get("recoveries", 0)
    return {"status": "compared", "comparison_campaign_sha256": bound, "runs": runs, "by_class": classes}


def analyze(config_path: Path, campaign: Path, comparison_campaign: Path | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    result: dict[str, Any] = {"schema_version": "docspectra.exp7_analysis.v1", "selectors": SELECTORS, "primary_channels": PRIMARY,
                              "step0": step0(campaign, config)}
    if (campaign / "evaluation.json").is_file():
        rows = read_json(campaign / "evaluation.json")["rows"]
        result["bertscore_joined"] = join_bertscore(campaign, rows)
        read = [row for row in rows if row.get("status") == "ok" and row.get("metrics_measured")]
        per_repository = {repository: {"manipulation": manipulation(group), "selection": selection(group)}
                          for repository, group in _by_repository(read).items()}
        pooled_selection = selection(read)
        result["candidate_stage"] = {
            "per_repository": per_repository,
            "pooled": {"manipulation": manipulation(read), "selection": pooled_selection},
            "manipulation_without_argo_cd": manipulation([row for row in read if row["repository_id"] != "argo-cd"]),
            "single_repository_driven": single_repository_driven(read, pooled_selection),
            "rows": len(rows), "read_rows": len(read)}
    if comparison_campaign is not None:
        result["comparison"] = comparison(config, campaign, comparison_campaign)
    write_json(campaign / "analysis.json", result)
    return {key: value for key, value in result.items() if key in ("bertscore_joined",)} | {
        "floor_met": result["step0"]["floor_met"], "screened": result["step0"]["screened_count"],
        "candidate_stage": "candidate_stage" in result} | (
        {"comparison": result["comparison"]["status"]} if "comparison" in result else {})
