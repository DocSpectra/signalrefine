"""S056 (E-EXP7): ``exp7-candidates`` -- the five style-directed candidates per screened episode.

Runs inside the capsule through ``capsule_ollama_bridge`` (the author is Gemma, reached at the
relay's ``127.0.0.1:11434``; its digest is checked against the config before the first call). For
every episode the step-0 screen admitted, the resolved reference (the D1 added lines inside the
resolved section) is rewritten once per style; the request is validated as the
``exp7_candidate_author`` role's ``exp7_candidate_request`` (S054 [F-B1]: the reference span, the
thread resolution, the style, the identities -- never the question) and a resolution text a value
canary refuses is dropped and counted ``canary_refused``. The lint (>= 70 % of the checklist's
``verbatim_required`` identifiers present in the span, S054) regenerates once with the declared
regeneration seed and otherwise drops the style as ``lint_failed``; a span identical to an earlier
style's is ``duplicate``. Each admitted candidate is a commit on the episode's clone whose parent is
D1 and whose only change is the spliced path (S054's splice contract with S056's enclosing-span
assembly: the rewrite replaces the first added line, the section's intervening unchanged lines
follow it verbatim). ``natural`` is D1 itself (``fidelity: by_construction``). Writes
``candidates.json``, ``fidelity_request.json`` (for the model fidelity read, blind to every score)
and the author rows of ``runs.jsonl``; a style already recorded with a commit is adopted.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from docspectra_capstone.authoring.engine import _load_author_prompt_bundle
from docspectra_capstone.contracts.leakage import AuthoringRole, RoleArtifactClass
from docspectra_capstone.exp7_project import (
    Exp7Error, canonical, checkout, git, load_config, read_json, sha256_bytes, write_json,
)
from docspectra_capstone.leakage.engine import RoleLeakageError, validate_role_artifact

RELAY = "http://127.0.0.1:11434"
_FENCE_WRAP = re.compile(r"^```(?:markdown|md)?\n|\n```$")


def splice(d1_text: str, indices: list[int], candidate: str) -> str:
    """The D1 page with the added lines at ``indices`` replaced by ``candidate``, intervening lines kept after it."""
    lines = d1_text.split("\n")
    first, last = indices[0], indices[-1]
    chosen = set(indices)
    intervening = [lines[i] for i in range(first, last + 1) if i not in chosen]
    return "\n".join(lines[:first] + candidate.split("\n") + intervening + lines[last + 1:])


def lint(text: str, verbatim: list[str]) -> float | None:
    """Share of the checklist's verbatim-required identifiers present in the span (case-insensitive)."""
    required = [item for item in verbatim if item]
    if not required:
        return None
    lowered = text.lower()
    return sum(1 for item in required if item.lower() in lowered) / len(required)


def _chat(author: dict[str, Any], prompt: str, seed: int) -> tuple[str, dict[str, Any]]:
    body = canonical({"model": author["model"], "think": bool(author["think"]), "stream": False,
                      "messages": [{"role": "user", "content": prompt}],
                      "options": {"temperature": author["temperature"], "seed": seed, "num_predict": author["num_predict"]}})
    request = urllib.request.Request(f"{RELAY}/api/chat", data=body, headers={"Content-Type": "application/json"}, method="POST")
    started = time.time()
    with urllib.request.urlopen(request, timeout=float(author["timeout_seconds"])) as response:
        payload = json.loads(response.read().decode("utf-8"))
    text = _FENCE_WRAP.sub("", (payload.get("message") or {}).get("content", "").strip()).strip()
    return text, {"seconds": round(time.time() - started, 1), "eval_count": payload.get("eval_count"),
                  "prompt_sha256": sha256_bytes(prompt.encode("utf-8")), "response_sha256": sha256_bytes(text.encode("utf-8"))}


def _observed_digest(model: str) -> str | None:
    with urllib.request.urlopen(f"{RELAY}/api/tags", timeout=30) as response:
        tags = json.loads(response.read().decode("utf-8"))
    return next((f"sha256:{row['digest']}" for row in tags.get("models", []) if row.get("name") == model), None)


def author_request(episode: dict[str, Any], style: str, resolution: str) -> dict[str, Any]:
    """The exact allowlisted payload; a value canary in the resolution drops it (``canary_refused``)."""
    payload = {"episode_id": episode["episode_id"], "style_id": style, "reference_span": episode["reference"],
               "resolution_text": resolution, "checklist_sha256": sha256_bytes(canonical(episode["checklist"]))}
    validate_role_artifact(AuthoringRole.EXP7_CANDIDATE_AUTHOR, RoleArtifactClass.EXP7_CANDIDATE_REQUEST, payload)
    return payload


def _prompt(template: str, instruction: str, payload: dict[str, Any]) -> str:
    # replace, never str.format: a reference span may carry braces
    return (template.replace("{style_instruction}", instruction)
            .replace("{resolution_text}", payload["resolution_text"][:800])
            .replace("{reference_span}", payload["reference_span"]))


def candidates(config_path: Path, campaign: Path, repo_root: Path) -> dict[str, Any]:
    config = load_config(config_path)
    author = config["author"]
    bundle_path = repo_root / author["prompt_bundle"]
    if sha256_bytes(bundle_path.read_bytes()) != author["prompt_bundle_sha256"]:
        raise Exp7Error("prompt-bundle-hash-mismatch")
    template = _load_author_prompt_bundle(bundle_path, expected_version=author["prompt_bundle_version"])
    instructions = read_json(bundle_path)["styles"]
    observed = _observed_digest(author["model"])
    if observed != author["digest"]:
        raise Exp7Error(f"author-digest-mismatch:{observed}")
    episodes = read_json(campaign / "exp7_episodes.v1.json")["episodes"]
    baseline = read_json(campaign / "baseline.json")
    screened = {row["episode_id"] for row in baseline["rows"] if row["screened"]}
    out_path = campaign / "candidates.json"
    record = read_json(out_path) if out_path.is_file() else {"schema_version": "docspectra.exp7_candidates.v1", "episodes": {}}
    record["author"] = {key: author[key] for key in ("model", "digest", "temperature", "seed", "regeneration_seed", "think",
                                                      "prompt_bundle_version", "prompt_bundle_sha256")}
    runs_path = campaign / "runs.jsonl"
    for episode in episodes:
        if episode["episode_id"] not in screened:
            continue
        key = episode["key"]
        repo = campaign / "repos" / key
        path = episode["spliced_path"]
        d1_text = git(None, "show", f"{episode['d1']}:{path}", git_dir=repo / ".git")
        indices = episode["reference_line_indices"]
        if splice(d1_text, indices, episode["reference"]) != d1_text and len(indices) == indices[-1] - indices[0] + 1:
            raise Exp7Error(f"natural-reassembly-differs:{key}")  # S54-3 on a contiguous span
        entry = record["episodes"].setdefault(episode["episode_id"], {
            "key": key, "repository_id": episode["repository_id"], "issue": episode["issue"], "spliced_path": path,
            "candidates": {"natural": {"status": "ok", "commit": episode["d1"], "span": episode["reference"],
                                       "span_sha256": sha256_bytes(episode["reference"].encode("utf-8")), "fidelity": "by_construction"}}})
        resolution, canary = episode.get("resolution_text") or "", False
        try:
            author_request(episode, "natural", resolution)
        except RoleLeakageError:
            resolution, canary = "", True
        entry["canary_refused"] = canary
        seen = {entry["candidates"]["natural"]["span_sha256"]: "natural"}
        for existing_style, existing in entry["candidates"].items():
            if existing.get("span_sha256") and existing_style != "natural":
                seen.setdefault(existing["span_sha256"], existing_style)
        verbatim = episode["checklist"].get("verbatim_required") or []
        for style in author["styles"]:
            done = entry["candidates"].get(style)
            if done and done.get("status") in ("ok", "lint_failed", "duplicate", "empty_output"):
                continue
            payload = author_request(episode, style, resolution)
            prompt = _prompt(template, instructions[style], payload)
            text, coverage, calls = "", None, []
            for attempt, seed in enumerate((author["seed"], author["regeneration_seed"]), start=1):
                text, call = _chat(author, prompt, seed)
                coverage = lint(text, verbatim)
                calls.append({"attempt": attempt, "seed": seed, "coverage": coverage, **call})
                if text and (coverage is None or coverage >= author["lint_threshold"]):
                    break
            with runs_path.open("ab") as handle:
                for call in calls:
                    handle.write(canonical({"kind": "author", "stage": "candidates", "run_id": f"{key}-{style}-a{call['attempt']}",
                                            "episode_id": episode["episode_id"], "repository_id": episode["repository_id"],
                                            "style": style, "model": author["model"], "digest": author["digest"],
                                            "prompt_bundle_sha256": author["prompt_bundle_sha256"], "canary_refused": canary,
                                            **call}) + b"\n")
            span_sha = sha256_bytes(text.encode("utf-8"))
            base = {"coverage": coverage, "attempts": len(calls), "span": text, "span_sha256": span_sha}
            if not text:
                entry["candidates"][style] = {**base, "status": "empty_output"}
            elif coverage is not None and coverage < author["lint_threshold"]:
                entry["candidates"][style] = {**base, "status": "lint_failed"}
            elif span_sha in seen:
                entry["candidates"][style] = {**base, "status": "duplicate", "duplicate_of": seen[span_sha]}
            else:
                checkout(repo, episode["d1"])
                (repo / path).write_bytes(splice(d1_text, indices, text).encode("utf-8"))
                git(repo, "add", "-A")
                git(repo, "commit", "-q", "-m", f"exp7 candidate {style}")
                commit = git(repo, "rev-parse", "HEAD").strip()
                changed = git(repo, "diff", "--name-only", episode["d1"], commit).split()
                if changed != [path]:
                    raise Exp7Error(f"candidate-touches-other-paths:{key}:{style}:{changed}")
                checkout(repo, episode["d1"])
                entry["candidates"][style] = {**base, "status": "ok", "commit": commit, "fidelity": "pending"}
                seen[span_sha] = style
            write_json(out_path, record)
    write_json(out_path, record)
    fidelity = []
    for episode_id, entry in sorted(record["episodes"].items()):
        episode = next(e for e in episodes if e["episode_id"] == episode_id)
        checklist = episode["checklist"]
        for style, candidate in sorted(entry["candidates"].items()):
            if style == "natural" or candidate.get("status") != "ok":
                continue
            fidelity.append({"episode_id": episode_id, "repository_id": entry["repository_id"], "issue": entry["issue"],
                             "style": style, "span_sha256": candidate["span_sha256"], "candidate_span": candidate["span"],
                             "reference": episode["reference"],
                             "checklist": {k: checklist.get(k) for k in ("behavior", "conditions", "required_identifiers",
                                                                         "verbatim_required", "exclusions", "version_condition")}})
    write_json(campaign / "fidelity_request.json", {"schema_version": "docspectra.exp7_fidelity_request.v1",
                                                     "instructions": "fidelity: faithful / unfaithful (reason: negation, missing condition, "
                                                                     "wrong version, added error) of candidate_span against the checklist "
                                                                     "and the reference; blind to every metric and outcome",
                                                     "items": fidelity})
    counts: dict[str, int] = {}
    for entry in record["episodes"].values():
        for style, candidate in entry["candidates"].items():
            counts[candidate["status"]] = counts.get(candidate["status"], 0) + 1
    return {"episodes": len(record["episodes"]), "candidate_statuses": dict(sorted(counts.items())), "fidelity_items": len(fidelity)}
