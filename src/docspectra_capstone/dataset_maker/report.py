"""The funnel and the viability report (spec §13): counts with their denominators, Wilson intervals as prescribed."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from docspectra_capstone.dataset_maker._io import read_json, read_jsonl, utc_now, write_bytes_atomic, write_json
from docspectra_capstone.dataset_maker.classify import LEDGER_FILE, PROPOSALS_FILE
from docspectra_capstone.dataset_maker.discover import INTERVENTIONS_FILE
from docspectra_capstone.dataset_maker.export import EPISODES_FILE


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(centre - half, 3), round(centre + half, 3)


def funnel(run_root: Path) -> dict[str, Any]:
    run_root = Path(run_root)
    interventions = read_jsonl(run_root / INTERVENTIONS_FILE)
    screened = [r for r in interventions if r["excluded"] is None]
    graphs = sorted(run_root.glob("link_graph.round-*.json"))
    graph = read_json(graphs[-1]) if graphs else {"counts": {}, "interventions": []}
    proposals = read_jsonl(run_root / PROPOSALS_FILE)
    ledger = read_jsonl(run_root / LEDGER_FILE)
    episodes = read_jsonl(run_root / EPISODES_FILE)
    by_status: dict[str, int] = {}
    for row in ledger:
        by_status[f"{row['stage']}:{row['status']}"] = by_status.get(f"{row['stage']}:{row['status']}", 0) + 1
    with_pr = graph["counts"].get("with_pr", 0)
    linked = graph["counts"].get("with_task_link", 0)
    primary: dict[str, int] = {}
    for proposal in proposals:
        primary[proposal["classification"]["primary"]] = primary.get(proposal["classification"]["primary"], 0) + 1
    result = {
        "schema_version": "docspectra.dataset_maker_funnel.v1", "computed_at": utc_now(),
        "commits_screened": len(interventions), "excluded_by_rule": len(interventions) - len(screened), "interventions_screened": len(screened),
        "with_pr": with_pr, "with_any_reference": graph["counts"].get("with_any_reference", 0),
        "with_task_link": linked, "class_a": graph["counts"].get("class_a", 0), "class_b": graph["counts"].get("class_b", 0),
        "references_to_prs": graph["counts"].get("references_to_prs", 0), "references_unavailable": graph["counts"].get("references_unavailable", 0),
        "discussion_references": graph["counts"].get("discussion_references", 0), "trackers": graph["counts"].get("trackers", 0),
        "candidates": len(proposals), "answer_in_question": sum(1 for p in proposals if p["answer_in_question"]["rules"]),
        "primary": primary, "ledger": by_status, "episodes_exported": len(episodes),
        "rates": {
            "explicit_link_per_screened": {"k": linked, "n": len(screened), "wilson95": wilson(linked, len(screened))},
            "class_a_per_linked": {"k": graph["counts"].get("class_a", 0), "n": linked, "wilson95": wilson(graph["counts"].get("class_a", 0), linked)},
            "episodes_per_screened": {"k": len(episodes), "n": len(screened), "wilson95": wilson(len(episodes), len(screened))},
        },
    }
    write_json(run_root / "funnel.json", result)
    return result


def write_report(run_root: Path, pilot: dict[str, Any]) -> dict[str, Any]:
    run_root = Path(run_root)
    f = funnel(run_root)
    rows = [
        ("commits touching the scope in the frame", f["commits_screened"], "-"),
        ("excluded by rule (bots, dependency bumps)", f["excluded_by_rule"], "-"),
        ("interventions screened", f["interventions_screened"], "-"),
        ("with a PR", f["with_pr"], f["interventions_screened"]),
        ("with any explicit reference", f["with_any_reference"], f["interventions_screened"]),
        ("with a task link (A/B)", f["with_task_link"], f["interventions_screened"]),
        ("class A", f["class_a"], f["with_task_link"]),
        ("references resolving to PRs", f["references_to_prs"], "-"),
        ("references unavailable (404/410)", f["references_unavailable"], "-"),
        ("discussion references", f["discussion_references"], "-"),
        ("candidates (task links)", f["candidates"], "-"),
        ("answer_in_question (rejected)", f["answer_in_question"], f["candidates"]),
        ("episodes exported (unreviewed)", f["episodes_exported"], f["interventions_screened"]),
    ]
    lines = [f"# Dataset maker viability — {pilot['repository']} ({pilot['branch']}, {pilot['docs_scope']})", "",
             f"Run root: `{run_root.name}`; frame: `{pilot['window_start']}` → pin `{(pilot['pin_commit'] or '')[:12]}`; computed {f['computed_at']}.",
             "", "| stage | count | denominator |", "| --- | --- | --- |"]
    lines += [f"| {label} | {count} | {denominator} |" for label, count, denominator in rows]
    lines += ["", "## Rates (Wilson 95 %)", ""]
    for name, rate in f["rates"].items():
        lines.append(f"- {name}: {rate['k']} / {rate['n']} → {rate['wilson95']}")
    lines += ["", "## Classification (rules only)", ""] + [f"- {k}: {v}" for k, v in sorted(f["primary"].items())]
    lines += ["", "## Ledger", ""] + [f"- {k}: {v}" for k, v in sorted(f["ledger"].items())]
    lines += ["", "Selection and survivorship (spec §1): the frame overrepresents reported problems, active maintainers and tasks that",
              "received documentation changes; it misses silent successes and undocumented fixes. No episode here is reviewed;",
              "every record is `exploratory`, `withheld`, `pilot_unsplit`.", ""]
    write_bytes_atomic(run_root / "viability.md", "\n".join(lines).encode("utf-8"))
    return {"funnel": "funnel.json", "report": "viability.md", "episodes": f["episodes_exported"], "with_task_link": f["with_task_link"]}
