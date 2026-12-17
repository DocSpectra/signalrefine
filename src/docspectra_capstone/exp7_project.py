"""S056 (E-EXP7): ``exp7-project`` -- the pooled episode projection over the S053/S053c run roots.

Reads, per source repository named in the experiment config, the user's validity pass
(``episodes.approved.json``, ``fact_checklists.json``) and the dataset maker's records
(``episodes.exploratory.jsonl``, ``proposals.jsonl``, ``candidates.jsonl``), each by the sha256 the
config binds (a refused or unbound hash stops the command). It applies S054's eligibility
(``code_change_confound`` under the config's ``confound_policy`` since S058b, ``answer_in_question``, ``faq_target``) and S056's span resolver (the
spliced path from the checklist's locator or its 40-character head; the section from S055's
``section_unit``; the reference = the D1 added lines inside that section), writes
``exp7_episodes.v1.json`` and a plain-text ``projection_review.md`` the user reads before step 0, and
builds one self-contained clone per eligible episode holding its Dpre and D1 commits (fetched at
depth 1 from the mounted mirror; the reader's phases switch the checkout). No reader, no model.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

from docspectra_capstone.exp6_sections import fence_mask, section_unit
from docspectra_capstone.git_subprocess import verification_git_executable
from docspectra_capstone.retrieval.pinned_cikm import stable_doc_id

CONFIG_SCHEMA = "docspectra.exp7_config.v1"
EPISODES_SCHEMA = "docspectra.exp7_episodes.v1"
INPUT_FILES = ("episodes.approved.json", "fact_checklists.json", "episodes.exploratory.jsonl",
               "proposals.jsonl", "candidates.jsonl")
PATH_STRIP = "`'\",;:()[]"
HEAD_CHARS = 40
INELIGIBLE_SECTION = ("page", "not_mappable", "no_change")
# S058b [U-5, F3-1]: how a ``code_change_confound`` episode is treated. ``exclude_flagged`` (the default when
# the config has no ``confound_policy``) excludes every flagged episode, as E-EXP7 and E-EXP7b did;
# ``applies_to_pair`` keeps a flagged episode whose reviewer set ``applies_to_pair`` true.
CONFOUND_POLICIES = ("exclude_flagged", "applies_to_pair")
# S058b (gate F2): the reader's question. ``prompt`` (the default when absent) is the issue body, as E-EXP7/7b;
# ``prompt_or_title`` is the review bundle's task text -- the issue title when the body is empty.
QUESTION_SOURCES = ("prompt", "prompt_or_title")
GIT_IDENTITY = ("-c", "user.name=exp7", "-c", "user.email=exp7@example.invalid", "-c", "core.autocrlf=false",
                "-c", "core.eol=lf", "-c", "core.longpaths=true", "-c", "safe.directory=*", "-c", "protocol.version=2")
GIT_ENV = {"GIT_AUTHOR_DATE": "2026-09-22T00:00:00Z", "GIT_COMMITTER_DATE": "2026-09-22T00:00:00Z"}


class Exp7Error(RuntimeError):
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


def git(repo: Path | None, *arguments: str, git_dir: Path | None = None) -> str:
    location = ["--git-dir", str(git_dir)] if git_dir is not None else ["-C", str(repo)]
    completed = subprocess.run([verification_git_executable(), *GIT_IDENTITY, *location, *arguments],
                               check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env={**os.environ, **GIT_ENV}, timeout=1800)
    if completed.returncode != 0:
        raise Exp7Error(f"git-failed:{arguments[0]}:{completed.stderr.strip()[:200]}")
    return completed.stdout


def norm(text: str) -> str:
    """S054's token-F1 normalization (NFKC, casefold, punctuation to space, whitespace collapsed)."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()


def episode_key(episode_id: str) -> str:
    return episode_id[3:11]


def load_config(path: Path) -> dict[str, Any]:
    config = read_json(path)
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise Exp7Error(f"config-schema:{config.get('schema_version')}")
    confound_policy(config)
    if config.get("question_source", "prompt") not in QUESTION_SOURCES:
        raise Exp7Error(f"question-source:{config.get('question_source')}")
    return config


def confound_policy(config: dict[str, Any]) -> str:
    policy = config.get("confound_policy", "exclude_flagged")
    if policy not in CONFOUND_POLICIES:
        raise Exp7Error(f"confound-policy:{policy}")
    return policy


# --- the resolver ------------------------------------------------------------------------------------

def path_by_token(span: str, paths: list[str]) -> str | None:
    """The first whitespace token that, stripped of surrounding punctuation, equals or ends with a changed path."""
    for token in (span or "").split():
        token = token.strip(PATH_STRIP)
        for path in paths:
            if token and (token == path or token.endswith("/" + path)):
                return path
    return None


def path_by_head(span: str, added_lines: dict[str, list[str]]) -> tuple[str | None, str]:
    """The one changed path whose D1 added lines contain the span's first 40 normalized characters."""
    head = norm(span)[:HEAD_CHARS]
    if not head:
        return None, "empty_head"
    hits = [path for path, lines in sorted(added_lines.items()) if head in norm("\n".join(lines))]
    if len(hits) == 1:
        return hits[0], "head"
    return None, "head_on_no_path" if not hits else "head_on_several_paths"


def reference_lines(d1_text: str, unit_lines: tuple[int, int], hunk_ranges: list[tuple[int, int]]) -> tuple[list[int], str]:
    """The D1 added lines (by 0-based index) inside the section, and their text joined by newlines."""
    start, end = unit_lines[0] - 1, unit_lines[1]
    lines = d1_text.split("\n")
    indices = sorted({i for j1, j2 in hunk_ranges for i in range(j1, j2) if start <= i < end})
    return indices, "\n".join(lines[i] for i in indices)


def resolve(span: str, target_paths: list[str], added_lines: dict[str, list[str]],
            read_page) -> dict[str, Any]:
    """S056's span resolver for one episode; ``read_page(snapshot, path)`` returns the page text."""
    path = path_by_token(span, target_paths)
    rule = "locator"
    if path is None:
        path, rule = path_by_head(span, added_lines)
        if path is None:
            return {"status": "span_unresolved", "detail": rule}
    dpre_text, d1_text = read_page("dpre", path), read_page("d1", path)
    unit = section_unit(dpre_text, d1_text)
    if unit.status in INELIGIBLE_SECTION:
        return {"status": unit.status, "spliced_path": path, "path_rule": rule, "section": unit.as_record()}
    indices, text = reference_lines(d1_text, unit.d1_lines, unit.hunks)
    if not text.strip():
        return {"status": "span_unresolved", "detail": "no_added_line_in_section", "spliced_path": path}
    d1_lines = d1_text.split("\n")
    mask = fence_mask(d1_lines)
    # fence only: every non-blank added line of the section lies inside a fenced block (Q1b's "cannot be seen")
    return {"status": "resolved", "spliced_path": path, "path_rule": rule, "section": unit.as_record(),
            "reference": text, "reference_sha256": sha256_bytes(text.encode("utf-8")),
            "reference_line_indices": indices, "fence_only": all(mask[i] for i in indices if d1_lines[i].strip())}


# --- inputs --------------------------------------------------------------------------------------------

def bound_inputs(repository: dict[str, Any], run_root: Path, refused: set[str]) -> dict[str, str]:
    """Check every input file against the sha256 the config binds; never read an unbound or refused file."""
    observed = {}
    for name in INPUT_FILES:
        expected = repository["inputs"].get(name)
        if expected is None:
            raise Exp7Error(f"input-not-bound:{repository['repository_id']}:{name}")
        path = run_root / name
        if not path.is_file():
            raise Exp7Error(f"input-missing:{repository['repository_id']}:{name}")
        actual = sha256_bytes(path.read_bytes())
        if actual in refused:
            raise Exp7Error(f"input-refused:{repository['repository_id']}:{name}:{actual}")
        if actual != expected:
            raise Exp7Error(f"approval_hash_mismatch:{repository['repository_id']}:{name}:{actual}")
        observed[name] = actual
    return observed


def answer_in_question_candidates(ledger: list[dict[str, Any]]) -> set[str]:
    return {row["candidate_id"] for row in ledger if row.get("status") == "rejected"
            and any(str(code).startswith("answer_in_question") for code in row.get("reason_codes") or [])}


def is_faq(path: str, patterns: list[str]) -> bool:
    lowered = path.lower()
    return any(fnmatch.fnmatch(lowered, pattern) or fnmatch.fnmatch(lowered.rsplit("/", 1)[-1], pattern) for pattern in patterns)


def corpus_doc_id(path: str, root: str) -> str:
    prefix = root.rstrip("/") + "/"
    if not path.startswith(prefix):
        raise Exp7Error(f"path-outside-corpus-root:{path}")
    return stable_doc_id(path[len(prefix):])


def overturns(approvals: list[dict[str, Any]], prescreen_path: Path) -> dict[str, int] | None:
    """How the pass differs from the model pre-screen (provenance: model-proposed, user-confirmed)."""
    if not prescreen_path.is_file():
        return None
    proposals = read_json(prescreen_path)
    rows = proposals.get("proposals", proposals) if isinstance(proposals, dict) else proposals
    proposed = {row["episode_id"]: row.get("verdict") == "approve" for row in rows if isinstance(row, dict) and "episode_id" in row}
    counts = {"approve_to_reject": 0, "reject_to_approve": 0, "agreed": 0, "not_in_prescreen": 0}
    for approval in approvals:
        passed = approval.get("verdict") == "approved"
        if approval["episode_id"] not in proposed:
            counts["not_in_prescreen"] += 1
        elif proposed[approval["episode_id"]] == passed:
            counts["agreed"] += 1
        else:
            counts["approve_to_reject" if proposed[approval["episode_id"]] else "reject_to_approve"] += 1
    return counts


# --- the projection -------------------------------------------------------------------------------------

def project_repository(config: dict[str, Any], repository: dict[str, Any], inputs_root: Path,
                       mirrors_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    repository_id = repository["repository_id"]
    run_root = inputs_root / repository["run_root"]
    mirror = mirrors_root / repository["mirror"]
    hashes = bound_inputs(repository, run_root, set(config.get("refused_input_sha256", [])))
    approval_file = read_json(run_root / "episodes.approved.json")
    expected_source = repository.get("approval_source")
    if expected_source is not None and approval_file.get("source") != expected_source:
        raise Exp7Error(f"approval-source-mismatch:{repository_id}:{approval_file.get('source')}")
    approvals = approval_file["approvals"]
    checklists = {row["episode_id"]: row for row in read_json(run_root / "fact_checklists.json")["checklists"]}
    records = {row["episode_id"]: row for row in read_jsonl(run_root / "episodes.exploratory.jsonl")}
    proposals = {row["candidate_id"]: row for row in read_jsonl(run_root / "proposals.jsonl")}
    rejected_aiq = answer_in_question_candidates(read_jsonl(run_root / "candidates.jsonl"))
    corpus = repository["corpus"]
    cap = int(config["question_cap_chars"])
    policy = confound_policy(config)
    counts = {}
    for approval in approvals:
        counts[approval["episode_id"]] = counts.get(approval["episode_id"], 0) + 1
    episodes, excluded = [], []

    def exclude(episode_id: str, issue: Any, reason: str, **detail: Any) -> None:
        excluded.append({"repository_id": repository_id, "episode_id": episode_id, "issue": issue, "reason": reason, **detail})

    for approval in sorted(approvals, key=lambda row: row["episode_id"]):
        episode_id, issue = approval["episode_id"], approval.get("issue")
        if approval.get("verdict") != "approved":
            continue
        if counts[episode_id] > 1:
            exclude(episode_id, issue, "duplicate_id")
            continue
        record = records.get(episode_id)
        if record is None:
            exclude(episode_id, issue, "unknown_id")
            continue
        if approval.get("applies_to_pair") is not True:
            exclude(episode_id, issue, "applies_to_pair_false")
            continue
        question = record["task"]["prompt"] or ""
        if not question.strip() and config.get("question_source") == "prompt_or_title":
            question = proposals[record["discovery"]["candidate_id"]]["task"].get("title") or ""
        full_sha = sha256_bytes(question.encode("utf-8"))
        if approval.get("question_sha256") not in (None, full_sha):
            exclude(episode_id, issue, "question_hash_mismatch")
            continue
        checklist = checklists.get(episode_id)
        if checklist is None:
            exclude(episode_id, issue, "checklist_missing")
            continue
        flagged = "code_change_confound" in (record.get("classification", {}).get("flags") or [])
        if flagged and policy == "exclude_flagged":
            exclude(episode_id, issue, "code_change_confound")
            continue
        candidate_id = record["discovery"]["candidate_id"]
        if candidate_id in rejected_aiq:
            exclude(episode_id, issue, "answer_in_question")
            continue
        proposal = proposals[candidate_id]
        intervention = proposal["intervention"]
        target_paths = list(intervention["changed_paths_scope"])
        dpre, d1 = record["snapshots"]["Dpre"]["revision"], record["snapshots"]["D1"]["revision"]
        revisions = {"dpre": dpre, "d1": d1}

        def read_page(snapshot: str, path: str) -> str:
            return git(None, "show", f"{revisions[snapshot]}:{path}", git_dir=mirror)

        resolved = resolve(checklist.get("reference_span", ""), target_paths, intervention.get("added_lines", {}), read_page)
        if resolved["status"] != "resolved":
            exclude(episode_id, issue, resolved["status"], **{k: v for k, v in resolved.items() if k != "status"})
            continue
        if is_faq(resolved["spliced_path"], corpus.get("faq_patterns", [])):
            exclude(episode_id, issue, "faq_target", spliced_path=resolved["spliced_path"])
            continue
        # the flag is recorded only when the config declares a policy, so E-EXP7/7b's projections stay byte-identical
        declared = {"code_change_confound": flagged} if "confound_policy" in config else {}
        episodes.append({
            **declared,
            "episode_id": episode_id, "key": episode_key(episode_id), "repository_id": repository_id, "issue": issue,
            "pr": proposal["pr_number"], "intervention_family": f"{repository_id}:iv_pr_{proposal['pr_number']}",
            "task_family_id": record.get("dedup", {}).get("task_family_id"),
            "question": question[:cap], "question_truncated": len(question) > cap, "question_length": len(question),
            "question_sha256": full_sha, "question_capped_sha256": sha256_bytes(question[:cap].encode("utf-8")),
            "d0": record["snapshots"].get("D0", {}).get("revision"), "dpre": dpre, "d1": d1,
            "target_paths": target_paths, "target_doc_ids": [corpus_doc_id(path, corpus["root"]) for path in target_paths],
            "spliced_path": resolved["spliced_path"], "spliced_doc_id": corpus_doc_id(resolved["spliced_path"], corpus["root"]),
            "path_rule": resolved["path_rule"], "section": resolved["section"], "reference": resolved["reference"],
            "reference_sha256": resolved["reference_sha256"], "reference_line_indices": resolved["reference_line_indices"],
            "fence_only": resolved["fence_only"],
            "checklist": checklist, "resolution_text": (proposal.get("resolution_candidates") or [{}])[0].get("text", ""),
        })
    summary = {"repository_id": repository_id, "inputs": hashes, "approved": sum(1 for a in approvals if a.get("verdict") == "approved"),
               "eligible": len(episodes), "families": len({e["intervention_family"] for e in episodes}),
               "excluded_by_reason": _count(row["reason"] for row in excluded),
               "overturns": overturns(approvals, run_root / repository["prescreen_file"]) if repository.get("prescreen_file") else None}
    return episodes, excluded, summary


def _count(values) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return dict(sorted(result.items()))


def clone_episode(repo: Path, mirror: Path, revisions: tuple[str, str]) -> None:
    """One self-contained clone holding both commits (depth 1 each), checked out at the first."""
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        git(repo, "init", "-q")
    for revision in revisions:
        try:
            git(repo, "cat-file", "-e", f"{revision}^{{commit}}")
        except Exp7Error:
            # the mirror is a read-only mount owned by another uid: the upload-pack side needs safe.directory
            # itself (the local transport does not pass this process's -c settings to it)
            git(repo, "fetch", "-q", "--depth", "1", "--upload-pack=git -c safe.directory=* upload-pack",
                f"file://{mirror.as_posix()}", revision)
    checkout(repo, revisions[0])


def checkout(repo: Path, revision: str) -> None:
    git(repo, "checkout", "-q", "--detach", "--force", revision)
    if git(repo, "rev-parse", "HEAD").strip() != revision:
        raise Exp7Error(f"checkout-not-at-revision:{repo.name}")
    if git(repo, "status", "--porcelain", "--untracked-files=all").strip():
        raise Exp7Error(f"checkout-not-clean:{repo.name}")


def review_text(episodes: list[dict[str, Any]], excluded: list[dict[str, Any]]) -> str:
    lines = ["# E-EXP7 projection: resolved sections for the user's read (before step 0)", "",
             "A section the user rejects as not where the answer lives becomes `span_unresolved` before any reader run.", ""]
    for episode in episodes:
        lines += [f"## {episode['repository_id']} #{episode['issue']} (PR {episode['pr']}, {episode['key']})", "",
                  f"- question: {episode['question'].splitlines()[0][:200] if episode['question'] else ''}",
                  f"- checklist locator: {episode['checklist'].get('reference_span', '')[:300]}",
                  f"- spliced path: `{episode['spliced_path']}` ({episode['path_rule']}); section: {' > '.join(episode['section']['path'])}"
                  f" ({episode['section']['status']}); fence only: {episode['fence_only']}", "", "```text", episode["reference"], "```", ""]
    lines += ["## Excluded before step 0", ""]
    lines += [f"- {row['repository_id']} #{row['issue']} ({row['episode_id'][3:11]}): {row['reason']}" for row in excluded]
    return "\n".join(lines) + "\n"


def project(config_path: Path, campaign: Path, inputs_root: Path, mirrors_root: Path, clone: bool = True) -> dict[str, Any]:
    config = load_config(config_path)
    episodes, excluded, summaries = [], [], []
    for repository in config["repositories"]:
        kept, dropped, summary = project_repository(config, repository, inputs_root, mirrors_root)
        episodes += kept
        excluded += dropped
        summaries.append(summary)
    keys = [episode["key"] for episode in episodes]
    if len(keys) != len(set(keys)):
        raise Exp7Error("episode-key-collision")
    mirrors = {repository["repository_id"]: mirrors_root / repository["mirror"] for repository in config["repositories"]}
    if clone:
        for episode in episodes:
            clone_episode(campaign / "repos" / episode["key"], mirrors[episode["repository_id"]], (episode["dpre"], episode["d1"]))
    result = {"schema_version": EPISODES_SCHEMA, "purpose": "exp7_selector_study_provisional",
              "experiment_id": config["experiment_id"], "config_sha256": sha256_bytes(config_path.read_bytes()),
              "episodes": sorted(episodes, key=lambda e: e["episode_id"]), "excluded": excluded, "repositories": summaries,
              "counts": {"eligible": len(episodes), "families": len({e["intervention_family"] for e in episodes}),
                         "fence_only": sum(1 for e in episodes if e["fence_only"])}}
    write_json(campaign / "exp7_episodes.v1.json", result)
    (campaign / "projection_review.md").write_bytes(review_text(result["episodes"], excluded).encode("utf-8"))
    return result
