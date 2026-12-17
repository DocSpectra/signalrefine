"""Descriptive EXP-1 report from Retrieval Arena candidate predictions.

This is a reporting convenience for the direct lane, not the formal verdict.
It reads RA's published ``predictions.v2.jsonl`` and ``generated_answers.v1.jsonl``
per (slot, provider) together with the evaluator-only support targets and gold
answers, computes binary-relevance ranked metrics at the fixed budget k plus
lexical answer-token F1, and reports condition-versus-baseline paired deltas
per seed with the replication sample standard deviation and no interval,
matching the prespecified ``descriptive_paired_no_interval_v1`` policy. Formal
scoring remains RA's ``evaluate-profile``/``score-bertscore``; those require the
dual-profile lineage composition, which the direct lane does not yet build.

Support targets are RA document identities derived from documentation paths,
so they apply unchanged to a refined candidate corpus unless a candidate
renamed or removed a supported page; such cases are reported, not hidden.

Dose is reported next to effect (S024): per slot, the number of selected
candidates, candidates the lane processed, patch proposals, patches applied,
documents whose exported bytes differ from the same seed's baseline export,
and how many of those are evaluator support targets. Everything is read from
files the capsule already wrote; no subprocess is launched.

S035 states every dose relative to the corpus, the touched documents, and the
support set. From the two export trees (same-seed baseline, candidate) the
report adds ``chars_added``/``chars_removed``, ``support_lines_added``, the
corpus size (``corpus_documents``/``corpus_lines``/``corpus_chars``), the
support-set size (``support_documents``/``support_lines``), and the relative
columns (``documents_changed_fraction``, ``lines_changed_fraction``,
``chars_changed_fraction``, ``support_documents_changed_fraction``,
``support_lines_changed_fraction``, ``per_document_change_ratio`` with its
p90, ``edits_on_support_fraction``); S027's ``lines_added``/``lines_removed``
(from the applied diffs) and ``support_lines_removed`` keep their definition.
Every completed slot becomes one row of ``report/dose.v1.jsonl``
(``docspectra.dose.v1``, sorted by seed and condition, fixed key order, sha256
beside it); ``scripts/check_dose_table.py`` recomputes the export-derived
columns with ``git diff --numstat`` on the host. The 2x2 report adds the
lifted/pilot ratio of each relative column's per-lane median.

S031 adds the synthesis channel beside the extractive one. When
``synthesis/synthesis-manifest.json`` exists, every flat-retriever cell whose
slot was synthesized gains ``synth_answer_token_f1`` (Capstone-computed over
``synthesized_answer`` versus gold) and ``synth_bertscore_f1`` (RA
``score-bertscore`` over ``synthesis/bertscore``), the no-context arm appears
as one row per seed (condition ``no_context``, retriever ``none``), the
paired deltas gain the two synthesized metrics, and a second contrast --
retrieved passages minus no context, per seed -- bounds the retrieval
contribution. The per-query table writes these as ``stage: synthesis`` rows.

S025 adds the retriever dimension. Every slot carries one request per
declared provider (``ra-requests/<slot>/<provider>/prediction-output``); the
per-slot table and the paired deltas gain a ``retriever`` column, and
``distance_to_support`` is computed per query from the candidate's own link
graph (the ``graph_edges.csv`` a graph provider's request published): the
minimum directed shortest-path hop count from any retrieved document to any
support target, 0 when a target is retrieved, ``unreachable`` when no path
exists; macro-averaged over reachable queries with the unreachable count
reported alongside. The same per-candidate graph serves both retrievers, so
the flat retriever's distance is measured on the identical graph. The 2x2
report (``report/exp1b-2x2.md``) assembles two campaign roots — pilot dose and
lifted dose — into one table per condition: rows = dose, columns = retriever,
cells = paired delta versus baseline (mean over seeds, SD) per metric.

S044 fixes one document-id rule for every join in the report:
``DOCUMENT_ID_POLICY`` (``cikm_flat_path_sha1_lower_v1``, the S019 import's
rule that produced the support ids — the lowercased corpus-relative path,
``retrieval.pinned_cikm.stable_doc_id``). ``ra_document_id`` is that rule;
``document_ids`` derives it for a whole export and refuses two paths that
collapse to one id. Every RA request carries ``corpus.import_policy``; when a
request root was walked under the as-written policy (every root before S044),
``score_slot`` and the navigation loader translate its ids through the slot's
own candidate export (path → id under the report's rule) instead of scoring
under the other rule, and the report records ``document_id_policy`` plus the
per-root ``request_import_policy``. The request root and report directory are
parameters (``--requests-root``, ``--report-dir``) so a re-walk under the new
policy scores into ``ra-requests.s044/`` and ``report.s044/`` beside the cited
originals. Every per-query and dose row carries ``document_id_policy``.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Sequence

from docspectra_capstone.contracts.direct_exp1 import (
    DENSITY_CONDITION, DENSITY_PARENT_EXPERIMENTS, DIRECT_EXP1_CONDITIONS, DIRECT_EXP1_SEEDS,
    EXP5_CONTROL_CONDITION_LANES, LINK_CONDITION_LANES, ORACLE_CONDITION_LANES,
    direct_exp1_conditions, direct_exp1_seeds, has_control_arm, is_control_condition, is_lifted_lane_experiment,
    is_link_policy_experiment, is_metric_families_experiment, is_oracle_experiment, is_refinement_v2_experiment,
    workflow_condition,
)
from docspectra_capstone.link_policy import PLAN_RECORD_FILE
from docspectra_capstone.selection_control import (
    CONTROL_RECORD_FILE,
    CONTROL_RECORD_FILE_V2,
    CONTROL_SENTENCE,
    CONTROL_SENTENCE_V2,
)
from docspectra_capstone.oracle_support import FILTER_RECORD_FILE, ORACLE_LEAKAGE_SENTENCE
from docspectra_capstone.retrieval.pinned_cikm import stable_doc_id

METRICS = ("evidence_recall_at_k", "complete_support_at_k", "mrr_at_k", "ndcg_at_k", "answer_token_f1", "bertscore_f1",
           "distance_to_support")
TWO_BY_TWO_METRICS = ("evidence_recall_at_k", "mrr_at_k", "ndcg_at_k", "answer_token_f1", "bertscore_f1",
                      "distance_to_support")
GRAPH_PROVIDER = "rag_graph_ranked_expand"
UNREACHABLE = "unreachable"
# S033: the per-query scores table, the stable interface every stage's report
# writes and the paired-contrast analysis (S034) reads.
PER_QUERY_SCORES_SCHEMA = "docspectra.per_query_scores.v1"
PER_QUERY_SCORES_FILE = "per-query-scores.v1.jsonl"
PER_QUERY_SCORES_KEYS = ("schema_version", "experiment_id", "dose", "seed", "condition", "stage", "retriever",
                         "query_id", "metric", "value", "value_kind", "document_id_policy")
# S033 tables written before S044 carry no document_id_policy field; readers
# treat them as scored under the as-written policy.
LEGACY_PER_QUERY_SCORES_KEYS = PER_QUERY_SCORES_KEYS[:-1]
PER_QUERY_VALUE_KINDS = ("score", "unreachable", "missing")
PER_QUERY_SORT_KEY = ("seed", "condition", "retriever", "query_id", "metric")
RETRIEVAL_STAGE = "retrieval"
# S031: the synthesis channel (answers a fixed model wrote from the flat
# retriever's passages) and its no-context bound.
SYNTHESIS_STAGE = "synthesis"
SYNTHESIS_METRICS = ("synth_answer_token_f1", "synth_bertscore_f1")
SYNTHESIS_RETRIEVER = "rag_lexical_topk"
NO_CONTEXT_CONDITION = "no_context"
NO_CONTEXT_RETRIEVER = "none"
RETRIEVED_ARM = "retrieved_passages_v1"
NO_CONTEXT_ARM = "no_context_v1"
# S026: the navigation channel (a bounded link-following agent over the
# candidate corpus; EXP-1c, exploratory). Its requests live in their own root;
# the behavioural metrics are recomputed from the published action traces with
# the same definitions as RA's scripts/navigation_metrics.py.
NAVIGATION_STAGE = "navigation"
NAVIGATION_PROVIDER = "rag_llm_guided_search"
NAVIGATION_REQUEST_ROOT = "ra-requests-navigation"
NAVIGATION_BERTSCORE_ROOT = "bertscore-navigation"
NAVIGATION_METRICS = ("nav_success_at_n", "nav_hops_to_first_support", "nav_dead_ends", "nav_opens",
                      "nav_answer_token_f1", "nav_bertscore_f1")
NAVIGATION_SLOT_METRICS = ("success_at_n", "hops_to_first_support", "pages_per_success", "dead_ends", "opens",
                           "model_calls")
NAVIGATION_TERMINALS = ("answer", "budget_exhausted", "invalid_action", "provider_error")
# S046: the search-navigation channel (the repo-search agent reader in its
# links / nolinks variants, EXP-1e): per-query metrics from the e007c traces
# with every success attributed to the route that produced it, the same
# definitions as RA's scripts/search_navigation_metrics.py.
SEARCH_NAVIGATION_STAGE = "search_navigation"
SEARCH_NAVIGATION_REQUEST_ROOT = "ra-requests-search-navigation"
SEARCH_NAVIGATION_BERTSCORE_ROOT = "bertscore-search-navigation"
SEARCH_TRACE_SCHEMA = "e007c.action_trace.v1"
SEARCH_TRACE_POLICY = "bounded_repo_search_controller_v1"
SEARCH_ROUTES = ("landing", "search", "link")
SEARCH_NAVIGATION_METRICS = ("snav_success_at_n", "snav_landing_hit", "snav_hops_to_first_support",
                             "snav_cost_to_first_support", "snav_opens", "snav_searches", "snav_dead_ends",
                             "snav_answer_token_f1", "snav_bertscore_f1")
SEARCH_NAVIGATION_SLOT_METRICS = ("success_at_n", "landing_hit_rate", "hops_to_first_support", "cost_to_first_support",
                                  "pages_per_success", "dead_ends", "opens", "searches_mean", "model_calls")
SEARCH_NAVIGATION_ROUTE_COLUMNS = ("successes_by_route", "successes_via_new_link", "cost_to_first_support_by_route",
                                   "queries_with_zero_hit_search", "landing_terms_mean", "landing_support_rank_counts")
# S046b: the reader's landing policy per request (the trace header's ``landing``; a
# v1 trace carries none and is the literal landing) and the two landing columns --
# ``landing_terms_count`` and ``landing_support_rank`` (the rank among the offered
# landing files of the first support page) -- reported beside ``landing_hit``, not
# added to the declared metric list.
SEARCH_LANDING_LITERAL = "search_question_text"
TRACE_SCHEMA = "e007b.action_trace.v1"
TRACE_POLICY = "bounded_provider_action_controller_v1"
# S037: the oracle ceiling arm is its own dose level; its rows are never mixed
# with a pipeline condition without both being named (the S034 alias reads
# oracle_support_<lane> against <lane> across the dose factor).
# S038: EXP-4 (the action under a named link policy) is its own level too.
# S047: the clean re-authoring of the oracle arm on the FAQ-free pin is its own
# dose level (``nofaq``) so the decision rule reads it against the re-scored arm.
# S023: EXP-2 runs the EXP-3 lanes and budget on another corpus -- the same
# ``in_place`` level (tables are never pooled across corpora).
# S051a: EXP-5 (the metric families as signals) declares ``in_place`` -- its arms edit in place under the
# v2 spaces; the level is declared here, never chosen at report time.
DOSE_BY_EXPERIMENT_PREFIX = (("E-EXP4-", "link"), ("E-EXP1o-argo-nofaq-", "nofaq"), ("E-EXP1o-", "oracle"),
                             ("E-EXP2-", "in_place"), ("E-EXP2L-", "in_place"), ("E-EXP5-", "in_place"),
                             ("E-EXP-S061-", "in_place"), ("E-EXP3-", "in_place"),
                             ("E-EXP1b-", "lifted"), ("E-EXP1-", "pilot"))
# S027: ``patches_by_type`` (applied patches per action), ``lines_added`` /
# ``lines_removed`` (the + / - lines of the applied diffs),
# ``support_documents_modified`` (= ``support_documents_changed``) and
# ``support_lines_removed`` (lines the candidate export lacks relative to the
# baseline export, over the support target documents).
# S035: the export-derived absolute counts (``chars_*``, ``support_lines_added``,
# the corpus and support-set sizes measured on the same-seed baseline export)
# and the relative dose columns. Lines are counted as ``git diff --numstat``
# counts them (``\n``-terminated, an unterminated final line counts as one);
# chars are characters of the decoded UTF-8 text, terminators included, so an
# added document counts its full length. ``per_document_change_ratio`` is the
# median over the modified documents (present in both exports) of
# (lines added + removed) / lines before the change, ``_p90`` its nearest-rank
# 90th percentile; ``edits_on_support_fraction`` joins each applied proposal's
# ``path`` against the support target ids.
DOSE_ABSOLUTE_EXPORT_COLUMNS = ("chars_added", "chars_removed", "support_lines_added", "corpus_documents",
                                "corpus_lines", "corpus_chars", "support_documents", "support_lines")
DOSE_RELATIVE_COLUMNS = ("documents_changed_fraction", "lines_changed_fraction", "chars_changed_fraction",
                         "support_documents_changed_fraction", "support_lines_changed_fraction",
                         "per_document_change_ratio", "per_document_change_ratio_p90", "edits_on_support_fraction")
DOSE_COLUMNS = ("candidates_selected", "candidates_processed", "patch_proposals", "patches_applied",
                "documents_changed", "documents_added", "documents_removed", "support_documents_changed",
                "support_documents_changed_ids", "patches_by_type", "lines_added", "lines_removed",
                "support_documents_modified", "support_lines_removed", "author_output_rejections",
                *DOSE_ABSOLUTE_EXPORT_COLUMNS, *DOSE_RELATIVE_COLUMNS)
DOSE_TABLE_COLUMNS = ("candidates_selected", "candidates_processed", "patch_proposals", "patches_applied",
                      "documents_changed", "support_documents_changed", "patches_by_type", "lines_added",
                      "lines_removed", "support_lines_removed")
RELATIVE_DOSE_TABLE_COLUMNS = ("documents_changed_fraction", "lines_changed_fraction",
                               "support_documents_changed_fraction", "per_document_change_ratio",
                               "per_document_change_ratio_p90", "edits_on_support_fraction")
DOSE_TABLE_SCHEMA = "docspectra.dose.v1"
DOSE_TABLE_FILE = "dose.v1.jsonl"
PILOT_DOSE_TABLE_FILE = "dose.pilot.v1.jsonl"
DOSE_TABLE_KEYS = ("schema_version", "experiment_id", "dose", "seed", "condition", "state", "document_id_policy",
                   *DOSE_COLUMNS)
LEGACY_DOSE_TABLE_KEYS = tuple(key for key in DOSE_TABLE_KEYS if key != "document_id_policy")
# S044: the one document-id rule of every join (support ids, candidate exports,
# dose columns); the as-written rule names the roots walked before S044.
DOCUMENT_ID_POLICY = "cikm_flat_path_sha1_lower_v1"
LEGACY_DOCUMENT_ID_POLICY = "cikm_flat_path_sha1_v1"
DOCUMENT_ID_POLICIES = (LEGACY_DOCUMENT_ID_POLICY, DOCUMENT_ID_POLICY)
DEFAULT_REQUESTS_ROOT = "ra-requests"
DEFAULT_REPORT_DIR = "report"
# S051b: the reporting boundary of an E-EXP5 campaign. The applied floor
# (``selection_control.applied_floor``, read from the run manifest or the
# experiment configuration) is decided per lane slot from the mechanism table
# alone: ``read`` at or above the floor, ``below_floor`` under it; a
# below-floor lane slot's channel cells are ``below_floor`` on every channel
# (never scored, never contrasted, ``missing`` in the per-query table) and no
# channel row is rendered for it. The dose-matched reading of a lane arm
# (``ra-requests.truncated`` and the ``.truncated`` channel roots, S051b) is
# read beside the natural one as the condition ``<lane>_truncated``.
TRUNCATED_CHANNEL_SUFFIX = "truncated"
TRUNCATED_REQUESTS_ROOT = f"{DEFAULT_REQUESTS_ROOT}.{TRUNCATED_CHANNEL_SUFFIX}"
TRUNCATED_CONDITION_SUFFIX = "_truncated"
FLOOR_READ = "read"
FLOOR_BELOW = "below_floor"
FLOOR_NOT_AUTHORED = "not_authored"
MECHANISM_SCHEMA = "docspectra.exp5_mechanism.v1"
MECHANISM_FILE = "exp5-mechanism.md"
MECHANISM_SENTENCE = ("Mechanism table (S051b, spec §9 per measure, per action and per editor decision): read before any "
                      "channel number. The applied floor decides per lane slot whether its channels are read at all; a "
                      "rate is not_applicable at a zero denominator; the semantic residual (S051a §4) is a rate here, not a filter.")
NO_EDITOR_ROUND = "no_editor_round"
NO_ACTION = "no_action"
OBSERVATION_OUTCOMES = ("repaired", "not_repaired", "not_measurable")
GIT_LINE = re.compile(r"[^\n]*\n|[^\n]+$")
TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def ra_document_id(relative_path: str) -> str:
    """The document id of a corpus-relative POSIX path under ``DOCUMENT_ID_POLICY``.

    S044: the S019 import's rule (``retrieval.pinned_cikm.stable_doc_id``,
    the lowercased path), which RA's candidate import reproduces under
    ``cikm_flat_path_sha1_lower_v1``; support ids and candidate ids therefore
    join under one rule.
    """
    return stable_doc_id(relative_path)


def legacy_ra_document_id(relative_path: str) -> str:
    """The pre-S044 candidate-export id (``cikm_flat_path_sha1_v1``: the path hashed as written)."""
    without_suffix = str(Path(relative_path).with_suffix("").as_posix())
    stem = re.sub(r"[^A-Za-z0-9]+", "_", without_suffix).strip("_").lower()
    return f"{stem}__{hashlib.sha1(relative_path.encode('utf-8')).hexdigest()[:8]}"


def document_ids(paths) -> dict[str, str]:
    """Map every corpus-relative path to its id, refusing two paths that share one id.

    Under the lowercase rule two paths differing only by letter case collapse
    to one id; such a corpus is refused (``document-id-collision``) rather than
    scored with one document standing in for another.
    """
    ids: dict[str, str] = {}
    owners: dict[str, str] = {}
    for path in sorted(paths):
        doc_id = ra_document_id(path)
        if doc_id in owners:
            raise ValueError(f"document-id-collision:{owners[doc_id]}:{path}")
        owners[doc_id] = path
        ids[path] = doc_id
    return ids


def export_id_translation(export_root: Path, import_policy: str) -> dict[str, str] | None:
    """Ids a request root published under ``import_policy`` → ids under the report's rule.

    ``None`` when the request already used ``DOCUMENT_ID_POLICY`` (no translation),
    else the map from the as-written id of every exported page to its id under
    the report's rule, derived from the slot's own candidate export.
    """
    if import_policy == DOCUMENT_ID_POLICY:
        return None
    if import_policy != LEGACY_DOCUMENT_ID_POLICY:
        raise ValueError(f"document-id-policy-unknown:{import_policy}")
    hashes = export_document_hashes(export_root)
    if hashes is None:
        raise ValueError(f"document-id-translation-export-missing:{export_root}")
    current = document_ids(hashes)
    return {legacy_ra_document_id(path): current[path] for path in hashes}


def request_exclude_policy(request_root: Path, execution_id: str, provider: str) -> str | None:
    """S047: the ``corpus.exclude_policy`` a request declared (roots before S047 declare none)."""
    config_path = request_root / execution_id / provider / "input" / "config.json"
    return json.loads(config_path.read_bytes())["corpus"].get("exclude_policy")


def request_landing_policy(request_root: Path, execution_id: str, provider: str) -> str | None:
    """S046b: the reader's declared landing policy of one request (``None`` for a pre-S046b request)."""
    config = json.loads((request_root / execution_id / provider / "input" / "config.json").read_bytes())
    return config["provider"].get("landing_policy")


def request_import_policy(request_root: Path, execution_id: str, provider: str) -> str:
    """The ``corpus.import_policy`` a request declared (roots before S044 carry the as-written policy)."""
    config_path = request_root / execution_id / provider / "input" / "config.json"
    policy = json.loads(config_path.read_bytes())["corpus"]["import_policy"]
    if policy not in DOCUMENT_ID_POLICIES:
        raise ValueError(f"document-id-policy-unknown:{policy}")
    return policy


def _line_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _slot_root(output: Path, slot: dict) -> Path | None:
    """Locate the authoring slot root: the parent of ``stages`` above the candidate manifest."""
    manifest_path = slot.get("candidate_manifest_path")
    if manifest_path:
        for parent in Path(manifest_path).parents:
            if (parent / "stages").is_dir():
                return parent
    fallback = output / "authoring" / "slots" / slot["execution_id"]
    return fallback if (fallback / "stages").is_dir() else None


def export_document_hashes(export_root: Path) -> dict[str, str] | None:
    """Hash every exported ``docs/**/*.md`` by its corpus-relative POSIX path."""
    docs = export_root / "docs"
    if not docs.is_dir():
        return None
    return {path.relative_to(docs).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(docs.rglob("*.md")) if path.is_file()}


def diff_line_counts(unified_diff: str) -> tuple[int, int]:
    """Return ``(added, removed)`` content lines of one unified diff."""
    added = removed = 0
    for line in unified_diff.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed


def export_removed_lines(baseline_root: Path, candidate_root: Path, relative_path: str) -> int:
    """Lines of the baseline export's document that the candidate export lacks (difflib, LF/CRLF-agnostic)."""
    before = (baseline_root / "docs" / relative_path).read_text(encoding="utf-8").splitlines()
    after = (candidate_root / "docs" / relative_path).read_text(encoding="utf-8").splitlines()
    return sum(1 for line in difflib.unified_diff(before, after, lineterm="", n=0)
               if line.startswith("-") and not line.startswith("---"))


def git_lines(text: str) -> list[str]:
    """Split as git counts lines: terminators kept, an unterminated final line is one line."""
    return GIT_LINE.findall(text)


def line_diff(before: list[str], after: list[str]) -> tuple[list[str], list[str]]:
    """Return ``(removed, added)`` lines of a minimal line diff (common prefix and suffix trimmed, LCS on the rest).

    A minimal edit script has the counts ``git diff --numstat`` reports for one file; git's Myers diff
    is minimal on the small middles the exports leave after trimming (appends leave none).
    """
    start = 0
    while start < len(before) and start < len(after) and before[start] == after[start]:
        start += 1
    end_before, end_after = len(before), len(after)
    while end_before > start and end_after > start and before[end_before - 1] == after[end_after - 1]:
        end_before -= 1
        end_after -= 1
    old, new = before[start:end_before], after[start:end_after]
    if not old or not new:
        return list(old), list(new)
    lengths = [[0] * (len(new) + 1) for _ in range(len(old) + 1)]
    for i in range(len(old) - 1, -1, -1):
        for j in range(len(new) - 1, -1, -1):
            lengths[i][j] = (lengths[i + 1][j + 1] + 1 if old[i] == new[j]
                             else max(lengths[i + 1][j], lengths[i][j + 1]))
    removed, added, i, j = [], [], 0, 0
    while i < len(old) and j < len(new):
        if old[i] == new[j]:
            i += 1
            j += 1
        elif lengths[i + 1][j] >= lengths[i][j + 1]:
            removed.append(old[i])
            i += 1
        else:
            added.append(new[j])
            j += 1
    removed.extend(old[i:])
    added.extend(new[j:])
    return removed, added


def export_texts(export_root: Path, cache: dict | None = None) -> dict[str, str] | None:
    """Read every exported ``docs/**/*.md`` (UTF-8) by corpus-relative POSIX path; memoized in ``cache`` per root."""
    root = Path(export_root)
    if cache is not None and root in cache:
        return cache[root]
    docs = root / "docs"
    texts = ({path.relative_to(docs).as_posix(): path.read_text(encoding="utf-8")
              for path in sorted(docs.rglob("*.md")) if path.is_file()} if docs.is_dir() else None)
    if cache is not None:
        cache[root] = texts
    return texts


def _percentile_90(values: list[float]) -> float:
    """Nearest-rank 90th percentile of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(math.ceil(0.9 * len(ordered)), 1) - 1]


def _fraction(numerator, denominator) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def export_dose(baseline_texts: dict[str, str], candidate_texts: dict[str, str], support_ids: set[str]) -> dict:
    """The S035 export-derived columns from the two export trees (relative columns from the counts here)."""
    baseline_lines = {path: git_lines(text) for path, text in baseline_texts.items()}
    support_paths = {path for path, doc_id in document_ids(baseline_texts).items() if doc_id in support_ids}
    chars_added = chars_removed = support_lines_added = 0
    ratios = []
    for path in sorted(set(baseline_texts) | set(candidate_texts)):
        before = baseline_lines.get(path, [])
        after = git_lines(candidate_texts[path]) if path in candidate_texts else []
        if before == after:
            continue
        removed, added = line_diff(before, after)
        chars_added += sum(len(line) for line in added)
        chars_removed += sum(len(line) for line in removed)
        if path in support_paths:
            support_lines_added += len(added)
        if before and after:
            ratios.append((len(added) + len(removed)) / len(before))
    return {"chars_added": chars_added, "chars_removed": chars_removed, "support_lines_added": support_lines_added,
            "corpus_documents": len(baseline_texts),
            "corpus_lines": sum(len(lines) for lines in baseline_lines.values()),
            "corpus_chars": sum(len(text) for text in baseline_texts.values()),
            "support_documents": len(support_ids),
            "support_lines": sum(len(baseline_lines[path]) for path in support_paths),
            "per_document_change_ratio": statistics.median(ratios) if ratios else None,
            "per_document_change_ratio_p90": _percentile_90(ratios) if ratios else None}


def relative_dose(dose: dict) -> dict:
    """The relative columns from a dose row's absolute columns (``None`` wherever an input is missing)."""
    lines_changed = (None if dose["lines_added"] is None or dose["lines_removed"] is None
                     else dose["lines_added"] + dose["lines_removed"])
    chars_changed = (None if dose["chars_added"] is None or dose["chars_removed"] is None
                     else dose["chars_added"] + dose["chars_removed"])
    support_lines_changed = (None if dose["support_lines_added"] is None or dose["support_lines_removed"] is None
                             else dose["support_lines_added"] + dose["support_lines_removed"])
    return {"documents_changed_fraction": _fraction(dose["documents_changed"], dose["corpus_documents"]),
            "lines_changed_fraction": _fraction(lines_changed, dose["corpus_lines"]),
            "chars_changed_fraction": _fraction(chars_changed, dose["corpus_chars"]),
            "support_documents_changed_fraction": _fraction(dose["support_documents_changed"], dose["support_documents"]),
            "support_lines_changed_fraction": _fraction(support_lines_changed, dose["support_lines"])}


def applied_patch_columns(proposals_path: Path, applied_ids: list[str], support_ids: set[str]) -> dict:
    """The applied-patch dose columns over ``applied_ids`` (S051b: shared with the truncated dose row)."""
    proposals = {row["patch_id"]: row for row in _rows(proposals_path)}
    applied = [proposals[patch_id] for patch_id in applied_ids if patch_id in proposals]
    counts = [diff_line_counts(row.get("unified_diff", "")) for row in applied]
    columns = {"patches_by_type": dict(sorted(Counter(row.get("patch_type", "append_v1") for row in applied).items())),
               "lines_added": sum(added for added, _ in counts), "lines_removed": sum(removed for _, removed in counts)}
    if applied:
        on_support = sum(1 for row in applied if row.get("path") and ra_document_id(row["path"]) in support_ids)
        columns["edits_on_support_fraction"] = on_support / len(applied)
    return columns


def slot_dose(output: Path, slot: dict, baseline_hashes: dict[str, str] | None,
              support_ids: set[str], baseline_root: Path | None = None, export_cache: dict | None = None,
              requests_root: str = DEFAULT_REQUESTS_ROOT) -> dict:
    """Compute the dose columns for one authoring slot; nulls where no artifact exists."""
    dose: dict = {column: None for column in DOSE_COLUMNS}
    if slot["state"] != "completed":
        return dose
    condition = slot["condition"]
    # S037: an oracle slot keeps the oracle name; its workflow directories carry the lane condition it ran.
    lane_condition = workflow_condition(condition)
    root = _slot_root(output, slot)
    if root is not None:
        stage = "selection_topology_only" if lane_condition == "structural_topology_only" else "selection_full"
        dose["candidates_selected"] = _line_count(root / "stages" / stage / "improvement_candidates.jsonl")
        lane = root / "conditions" / lane_condition / "lane"
        plan = None
        if lane_condition != "baseline" and (lane / "lane_revision_plan.json").is_file():
            plan = json.loads((lane / "lane_revision_plan.json").read_bytes())
            if lane_condition != "frontier_direct":
                dose["candidates_processed"] = len(plan.get("candidate_ids_processed", []))
            dose["author_output_rejections"] = plan.get("metadata", {}).get("author_output_rejections")
        dose["patch_proposals"] = _line_count(lane / "patch_proposals.jsonl")
        prefix = "control" if condition == "baseline" else "governance"
        manifest_path = Path(slot["candidate_manifest_path"])
        if not manifest_path.is_file():
            manifest_path = root / "conditions" / lane_condition / prefix / "candidate_branch_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_bytes())
            applied_ids = list(manifest.get("applied_patch_ids", []))
            dose["patches_applied"] = len(applied_ids)
            proposals_path = lane / "patch_proposals.jsonl"
            if proposals_path.is_file():
                dose.update(applied_patch_columns(proposals_path, applied_ids, support_ids))
            elif condition == "baseline":
                dose["patches_by_type"], dose["lines_added"], dose["lines_removed"] = {}, 0, 0
    candidate_root = output / requests_root / slot["execution_id"] / "candidate"
    candidate_hashes = export_document_hashes(candidate_root)
    if candidate_hashes is not None and baseline_hashes is not None:
        changed = sorted(path for path, digest in candidate_hashes.items()
                         if path in baseline_hashes and baseline_hashes[path] != digest)
        dose["documents_changed"] = len(changed)
        dose["documents_added"] = len(set(candidate_hashes) - set(baseline_hashes))
        dose["documents_removed"] = len(set(baseline_hashes) - set(candidate_hashes))
        candidate_ids = document_ids(candidate_hashes)
        support_paths = [path for path in changed if candidate_ids[path] in support_ids]
        support_changed = [candidate_ids[path] for path in support_paths]
        dose["support_documents_changed"] = len(support_changed)
        dose["support_documents_changed_ids"] = support_changed
        dose["support_documents_modified"] = len(support_changed)
        if baseline_root is not None and (baseline_root / "docs").is_dir():
            dose["support_lines_removed"] = sum(export_removed_lines(baseline_root, candidate_root, path)
                                                for path in support_paths)
            dose.update(export_dose(export_texts(baseline_root, export_cache), export_texts(candidate_root), support_ids))
    dose.update(relative_dose(dose))
    return dose


# S023c: the random-selection control's sample per control slot, read from the
# selection stage's ``selection_control.v1.json``.
CONTROL_SAMPLE_COLUMNS = ("selection_control_rule", "selection_control_seed", "pool_size", "sample_size",
                          "replaced_candidates", "overlap_with_severity_selection")
ORACLE_POOL_COLUMNS = ("pool_size", "pool_documents", "pool_documents_changed", "pool_edited_fraction",
                       "candidates_dropped", "unreached_targets")

# S038: the reach/link block -- the manipulation check of a link arm. Link dose
# from the applied proposals, graph columns from RA's extracted edges of the
# slot's export, support columns (evaluator side, report only) under the one
# document-id rule with S036's definitions (directed hops from the root index).
REACH_LINK_COLUMNS = ("links_added", "link_sources_distinct", "link_targets_distinct", "link_targets_previously_unreachable",
                      "mention_pairs_remaining", "edges", "reachable_from_root", "within_3_hops", "in_degree_zero",
                      "mean_out_degree", "support_reachable", "support_within_3_hops", "support_in_degree_zero",
                      "support_targets_gaining_inbound_link", "questions_with_target_within_3")
REACH_TABLE_SCHEMA = "docspectra.reach.v1"
REACH_TABLE_FILE = "reach.v1.json"
REACH_HOP_THRESHOLD = 3


def root_document_id(graph: dict[str, set[str]], export_ids: dict[str, str]) -> str | None:
    return export_ids.get("index.md")


def graph_reach(graph: dict[str, set[str]] | None, export_ids: dict[str, str], support: dict[str, set[str]],
                support_ids: set[str]) -> dict:
    """Directed reach from the root index over one slot's published graph."""
    columns = {c: None for c in REACH_LINK_COLUMNS[5:]}
    if graph is None:
        return columns
    all_ids = set(export_ids.values())
    root = root_document_id(graph, export_ids)
    edges = sum(len(targets) for targets in graph.values())
    in_degree = {doc: 0 for doc in all_ids}
    for source, targets in graph.items():
        for target in targets:
            if target in in_degree:
                in_degree[target] += 1
    distance: dict[str, int] = {}
    if root is not None:
        distance[root] = 0
        frontier = [root]
        while frontier:
            nxt = []
            for node in frontier:
                for target in graph.get(node, ()):
                    if target in all_ids and target not in distance:
                        distance[target] = distance[node] + 1
                        nxt.append(target)
            frontier = nxt
    supported = support_ids & all_ids
    columns.update({
        "edges": edges, "reachable_from_root": len(distance),
        "within_3_hops": sum(1 for d in distance.values() if d <= REACH_HOP_THRESHOLD),
        "in_degree_zero": sum(1 for doc, degree in in_degree.items() if degree == 0 and doc != root),
        "mean_out_degree": (edges / len(all_ids)) if all_ids else None,
        "support_reachable": sum(1 for doc in supported if doc in distance),
        "support_within_3_hops": _fraction(sum(1 for doc in support_ids if distance.get(doc, 10**9) <= REACH_HOP_THRESHOLD),
                                           len(support_ids)),
        "support_in_degree_zero": sum(1 for doc in supported if in_degree.get(doc, 0) == 0),
        "questions_with_target_within_3": sum(1 for targets in support.values()
                                              if any(distance.get(t, 10**9) <= REACH_HOP_THRESHOLD for t in targets)),
    })
    return columns


def slot_reach_link(output: Path, slot: dict, graph: dict[str, set[str]] | None, export_ids: dict[str, str],
                    baseline_graph: dict[str, set[str]] | None, baseline_ids: dict[str, str],
                    support: dict[str, set[str]], support_ids: set[str]) -> dict:
    """S038: one slot's reach/link row (nulls where no artifact exists)."""
    row: dict = {column: None for column in REACH_LINK_COLUMNS}
    if slot["state"] != "completed":
        return row
    row.update(graph_reach(graph, export_ids, support, support_ids))
    root = _slot_root(output, slot)
    lane_condition = workflow_condition(slot["condition"])
    if root is None or slot["condition"] == "baseline":
        if slot["condition"] == "baseline":
            row.update({"links_added": 0, "link_sources_distinct": 0, "link_targets_distinct": 0,
                        "link_targets_previously_unreachable": 0, "support_targets_gaining_inbound_link": 0})
        return row
    lane = root / "conditions" / lane_condition / "lane"
    manifest_path = Path(slot["candidate_manifest_path"])
    proposals_path = lane / "patch_proposals.jsonl"
    if not manifest_path.is_file() or not proposals_path.is_file():
        return row
    applied_ids = set(json.loads(manifest_path.read_bytes()).get("applied_patch_ids", []))
    links = [p for p in _rows(proposals_path)
             if p["patch_id"] in applied_ids and p.get("patch_type") == "link_mention_v1" and p.get("edit_target")]
    sources = {p["path"] for p in links}
    targets = {p["edit_target"]["link_target"] for p in links}
    baseline_reach: set[str] = set()
    if baseline_graph is not None:
        base_root = root_document_id(baseline_graph, baseline_ids)
        if base_root is not None:
            seen = {base_root}; frontier = [base_root]
            while frontier:
                nxt = []
                for node in frontier:
                    for target in baseline_graph.get(node, ()):
                        if target not in seen:
                            seen.add(target); nxt.append(target)
                frontier = nxt
            baseline_reach = seen
    target_ids = {ra_document_id(path) for path in targets}
    row.update({"links_added": len(links), "link_sources_distinct": len(sources), "link_targets_distinct": len(targets),
                "link_targets_previously_unreachable": (sum(1 for t in target_ids if t not in baseline_reach)
                                                        if baseline_graph is not None else None),
                "support_targets_gaining_inbound_link": len(target_ids & support_ids)})
    plan_path = root / "stages" / "selection_full" / PLAN_RECORD_FILE
    if plan_path.is_file():
        planned = json.loads(plan_path.read_bytes())["pairs_planned"]
        row["mention_pairs_remaining"] = planned - len(links)
    return row


def slot_control_sample(output: Path, slot: dict) -> dict:
    """S023c: the seeded sample record of one control slot (rule, seed, pool, sample, overlap)."""
    sample: dict = {column: None for column in CONTROL_SAMPLE_COLUMNS}
    if slot["state"] != "completed":
        return sample
    root = _slot_root(output, slot)
    record_path = None
    if root is not None:
        stage = root / "stages" / "selection_full"
        # S051: an EXP-5 control slot writes the v2 record (per rule and frame).
        record_path = stage / CONTROL_RECORD_FILE_V2 if (stage / CONTROL_RECORD_FILE_V2).is_file() \
            else stage / CONTROL_RECORD_FILE
    if record_path is None or not record_path.is_file():
        raise ValueError(f"control-sample-record-missing:{slot['execution_id']}")
    record = json.loads(record_path.read_bytes())
    sample.update({"selection_control_rule": record["selection_control_rule"],
                   "selection_control_seed": record["selection_control_seed"],
                   "pool_size": record.get("pool_size", record.get("frame_size")), "sample_size": record["sample_size"],
                   "replaced_candidates": len(record["replaced_candidate_ids"]),
                   "overlap_with_severity_selection": record["overlap_with_severity_selection"]})
    if "selection_control_frame" in record:
        sample.update({"selection_control_frame": record["selection_control_frame"],
                       "rules": [{"rule_id": item["rule_id"], "quota": item["quota"], "frame_size": item["frame_size"],
                                  "sample_size": item["sample_size"]} for item in record["rules"]]})
    return sample


# S050: the refinement-pipeline v2 mechanism rows (spec §9), per authoring slot,
# from the lane's ``refinement_proposals.v2.jsonl`` and the slot's
# ``trigger_repair_observations.jsonl``; a zero denominator is ``not_applicable``,
# never a rate. Natural application dose is reported beside the rates so a
# pipeline that rejects everything cannot appear to repair everything.
REFINEMENT_V2_COLUMNS = (
    "refinement_policy", "candidates_selected", "candidates_eligible", "concrete_diagnoses",
    "editor_confirmed_diagnoses", "authored_proposals_reviewed", "policy_prose_rejections",
    "patches_applied", "patches_measurable", "repaired", "not_repaired", "not_measurable",
    "diagnosis_rate_selected", "diagnosis_rate_eligible", "editor_confirmed_rate_selected",
    "repair_rate_measurable", "repair_rate_applied", "policy_prose_rate",
    "dispositions", "skip_reasons", "site_routes_skipped", "deferred_same_page_total",
    "unsupported_occurrences_skipped", "primary_advanced_pages",
    "model_calls_by_role", "input_tokens_by_role", "output_tokens_by_role", "latency_ms_by_role",
    "candidates_deferred_by_budget",
    "model_calls_from_rows", "journal_calls_by_role", "journal_input_tokens_by_role",
    "journal_output_tokens_by_role", "journal_latency_ms_by_role",
)
# S050b D3 (review finding 6): ``model_invocations.jsonl`` holds the reviewed
# call set only (author-only condition call set; a call retired before review
# returns no invocation), so the per-role columns above under-count rejected
# author calls and unparsable editor outputs. The ``journal_*`` columns sum
# every call journal on disk -- ``model_calls/``, ``rejected_model_calls/`` and
# ``semantic_calls/`` -- by the role in the journal's request id.
JOURNAL_ROOTS = ("model_calls", "rejected_model_calls", "semantic_calls")
JOURNAL_ROLE_RE = re.compile(r"^s\d+_(?P<role>[a-z_]+?)_request_[0-9a-f]+$")
# The journal id spells the revision role ``revision``; ``model_invocations``
# spells it ``author_revision`` -- one label in the report (second review NOTE-3).
JOURNAL_ROLE_LABELS = {"revision": "author_revision"}
NOT_APPLICABLE = "not_applicable"
REFINEMENT_V2_SENTENCE = ("Refinement policy v2 (S050): every selected candidate is prepared deterministically; "
                          "the rates below are the pipeline-validity outcomes of spec §9, computed per slot with "
                          "not_applicable for a zero denominator; retrieval channels are secondary.")


def _rate(numerator: int, denominator: int):
    return NOT_APPLICABLE if denominator == 0 else numerator / denominator


def journal_calls_by_role(lane: Path) -> dict[str, dict[str, float]]:
    """Every call journal under the lane's three call roots, summed per role (S050b D3, finding 6)."""
    by_role: dict[str, dict[str, float]] = {}
    for root_name in JOURNAL_ROOTS:
        root = lane / root_name
        if not root.is_dir():
            continue
        for journal in sorted(root.iterdir()):
            match = JOURNAL_ROLE_RE.match(journal.name)
            response = journal / "inference_response.json"
            if match is None or not response.is_file():
                continue
            record = json.loads(response.read_bytes())
            role = JOURNAL_ROLE_LABELS.get(match.group("role"), match.group("role"))
            bucket = by_role.setdefault(role, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0.0})
            bucket["calls"] += 1
            bucket["input_tokens"] += int(record.get("input_tokens", 0) or 0)
            bucket["output_tokens"] += int(record.get("output_tokens", 0) or 0)
            bucket["latency_ms"] += float(record.get("latency_ms", 0.0) or 0.0)
    return by_role


def slot_refinement_v2(output: Path, slot: dict) -> dict:
    """The v2 mechanism counts and rates of one authoring slot (spec §9)."""
    values: dict = {column: None for column in REFINEMENT_V2_COLUMNS}
    if slot["state"] != "completed" or slot["condition"] == "baseline":
        return values
    root = _slot_root(output, slot)
    if root is None:
        return values
    lane_condition = workflow_condition(slot["condition"])
    condition_root = root / "conditions" / lane_condition
    rows_path = condition_root / "lane" / "refinement_proposals.v2.jsonl"
    if not rows_path.is_file():
        raise ValueError(f"refinement-v2-rows-missing:{slot['execution_id']}")
    rows = _rows(rows_path)
    observations_path = condition_root / "observability" / "trigger_repair_observations.jsonl"
    if not observations_path.is_file():
        raise ValueError(f"trigger-repair-observations-missing:{slot['execution_id']}")
    observations = _rows(observations_path)
    manifest_path = condition_root / "governance" / "candidate_branch_manifest.json"
    applied_ids = set(json.loads(manifest_path.read_bytes()).get("applied_patch_ids", [])) if manifest_path.is_file() else set()
    decisions_path = condition_root / "lane" / "editor_decisions.jsonl"
    decisions = _rows(decisions_path) if decisions_path.is_file() else []
    invocations_path = condition_root / "lane" / "model_invocations.jsonl"
    invocations = _rows(invocations_path) if invocations_path.is_file() else []
    # S050b D3 (review finding 1): the denominator is the lane's processed
    # candidate list, and every processed candidate has exactly one row.
    plan_path = condition_root / "lane" / "lane_revision_plan.json"
    plan = json.loads(plan_path.read_bytes()) if plan_path.is_file() else {}
    processed = (list(plan.get("candidate_ids_processed", [])) if plan_path.is_file()
                 else [row.get("candidate_id") for row in rows])
    # S050b D4 (second review FIX-1): a budget-deferred candidate has its row
    # (``budget_deferred``) but the lane lists it under
    # ``candidate_ids_deferred_by_budget``; the rows must cover both lists.
    deferred_by_budget = list(plan.get("candidate_ids_deferred_by_budget", []))
    if sorted([*processed, *deferred_by_budget]) != sorted(row.get("candidate_id") for row in rows):
        raise ValueError(f"refinement-v2-rows-incomplete:{slot['execution_id']}:{len(rows)}/"
                         f"{len(processed)}+{len(deferred_by_budget)}")
    eligible = [row for row in rows if row.get("primary_object") is not None]
    concrete = [row for row in rows if (row.get("diagnosis") or {}).get("outcome") == "repairable"]
    confirmed = [row for row in concrete if row.get("disposition") == "accept_recommended"]
    reviewed = [row for row in rows if any(item.get("role") == "editor" for item in row.get("round_decisions", []))]
    policy_prose = [row for row in reviewed if any("reader_facing_policy_prose" in item.get("objections", [])
                                                   for item in row.get("round_decisions", []))]
    applied = [row for row in rows if row.get("patch_id") in applied_ids]
    outcomes = Counter(item.get("outcome") for item in observations)
    measurable = outcomes.get("repaired", 0) + outcomes.get("not_repaired", 0)
    by_role: dict[str, dict[str, float]] = {}
    for item in invocations:
        role = str(item.get("agent_role"))
        bucket = by_role.setdefault(role, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0.0})
        bucket["calls"] += 1
        bucket["input_tokens"] += int(item.get("input_token_estimate", 0))
        bucket["output_tokens"] += int(item.get("output_token_count", 0))
        bucket["latency_ms"] += float(item.get("latency_ms", 0.0))
    journals = journal_calls_by_role(condition_root / "lane")
    skip_reasons = Counter(f"{row.get('disposition')}:{row.get('reason')}" for row in rows
                           if row.get("disposition") in ("not_a_repository_defect", "unsupported_or_unrepairable",
                                                         "mechanically_rejected", "budget_deferred"))
    values.update({
        "refinement_policy": rows[0].get("refinement_policy") if rows else "v2",
        "candidates_selected": len(processed) + len(deferred_by_budget),
        "candidates_deferred_by_budget": len(deferred_by_budget),
        "candidates_eligible": len(eligible),
        "concrete_diagnoses": len(concrete),
        "editor_confirmed_diagnoses": len(confirmed),
        "authored_proposals_reviewed": len(reviewed),
        "policy_prose_rejections": len(policy_prose),
        "patches_applied": len(applied),
        "patches_measurable": measurable,
        "repaired": outcomes.get("repaired", 0),
        "not_repaired": outcomes.get("not_repaired", 0),
        "not_measurable": outcomes.get("not_measurable", 0),
        "diagnosis_rate_selected": _rate(len(concrete), len(rows)),
        "diagnosis_rate_eligible": _rate(len(concrete), len(eligible)),
        "editor_confirmed_rate_selected": _rate(len(confirmed), len(rows)),
        "repair_rate_measurable": _rate(outcomes.get("repaired", 0), measurable),
        "repair_rate_applied": _rate(outcomes.get("repaired", 0), len(applied)),
        "policy_prose_rate": _rate(len(policy_prose), len(reviewed)),
        "dispositions": dict(sorted(Counter(row.get("disposition") for row in rows).items())),
        "skip_reasons": dict(sorted(skip_reasons.items())),
        "site_routes_skipped": sum(int(row.get("skipped_site_routes", 0)) for row in rows),
        "deferred_same_page_total": sum(int(row.get("deferred_same_page_count", 0)) for row in rows),
        # S050b D1: occurrences the preparer passed over for want of a supported
        # destination, and the pages whose primary therefore is a later occurrence.
        "unsupported_occurrences_skipped": sum(len(row.get("skipped_unsupported_same_page") or {}) for row in rows),
        "primary_advanced_pages": sum(1 for row in rows if row.get("skipped_unsupported_same_page")
                                      and row.get("disposition") != "unsupported_or_unrepairable"),
        "model_calls_by_role": {role: int(bucket["calls"]) for role, bucket in sorted(by_role.items())},
        "input_tokens_by_role": {role: int(bucket["input_tokens"]) for role, bucket in sorted(by_role.items())},
        "output_tokens_by_role": {role: int(bucket["output_tokens"]) for role, bucket in sorted(by_role.items())},
        "latency_ms_by_role": {role: round(bucket["latency_ms"], 3) for role, bucket in sorted(by_role.items())},
        "model_calls_from_rows": sum(int(row.get("model_calls", 0)) for row in rows),
        "journal_calls_by_role": {role: int(bucket["calls"]) for role, bucket in sorted(journals.items())},
        "journal_input_tokens_by_role": {role: int(bucket["input_tokens"]) for role, bucket in sorted(journals.items())},
        "journal_output_tokens_by_role": {role: int(bucket["output_tokens"]) for role, bucket in sorted(journals.items())},
        "journal_latency_ms_by_role": {role: round(bucket["latency_ms"], 3) for role, bucket in sorted(journals.items())},
    })
    return values


def slot_mechanism_groups(output: Path, slot: dict) -> dict:
    """S051b: the §9 outcomes of one slot grouped per measure, per action and per editor decision.

    Rows are the lane's ``refinement_proposals.v2.jsonl``; observations the
    slot's ``trigger_repair_observations.jsonl`` joined to their rows by patch
    id. An action is the row's ``intervention.action`` (``no_action`` for a
    row that never reached the action branch); an editor decision is the last
    editor round's decision (``no_editor_round`` for a row the editor never
    saw); the applied set is the candidate branch manifest's.
    """
    empty = {"by_measure": None, "by_action": None, "by_editor_decision": None}
    if slot["state"] != "completed" or slot["condition"] == "baseline":
        return empty
    root = _slot_root(output, slot)
    if root is None:
        return empty
    condition_root = root / "conditions" / workflow_condition(slot["condition"])
    rows = _rows(condition_root / "lane" / "refinement_proposals.v2.jsonl")
    observations = _rows(condition_root / "observability" / "trigger_repair_observations.jsonl")
    manifest_path = condition_root / "governance" / "candidate_branch_manifest.json"
    applied_ids = set(json.loads(manifest_path.read_bytes()).get("applied_patch_ids", [])) if manifest_path.is_file() else set()
    by_patch = {row["patch_id"]: row for row in rows if row.get("patch_id")}

    def action_of(row: dict) -> str:
        return str((row.get("intervention") or {}).get("action") or NO_ACTION)

    def decision_of(row: dict) -> str:
        decisions = [item.get("decision") for item in row.get("round_decisions", []) if item.get("role") == "editor"]
        return str(decisions[-1]) if decisions else NO_EDITOR_ROUND

    def outcome_bucket() -> dict:
        return {outcome: 0 for outcome in OBSERVATION_OUTCOMES}

    by_measure: dict[str, dict] = {}
    by_action: dict[str, dict] = {}
    by_decision: dict[str, dict] = {}
    for row in rows:
        action = by_action.setdefault(action_of(row), {"rows": 0, "dispositions": Counter(), "applied": 0, **outcome_bucket()})
        action["rows"] += 1
        action["dispositions"][str(row.get("disposition"))] += 1
        decision = by_decision.setdefault(decision_of(row), {"rows": 0, "dispositions": Counter(), "applied": 0, **outcome_bucket()})
        decision["rows"] += 1
        decision["dispositions"][str(row.get("disposition"))] += 1
        if row.get("patch_id") in applied_ids:
            action["applied"] += 1
            decision["applied"] += 1
    for observation in observations:
        outcome = str(observation.get("outcome"))
        measure = by_measure.setdefault(str(observation.get("measure")), {**outcome_bucket(), "reasons": Counter()})
        if outcome in measure:
            measure[outcome] += 1
        measure["reasons"][f"{outcome}:{observation.get('reason')}"] += 1
        row = by_patch.get(observation.get("patch_id"))
        if row is None:
            continue
        for group in (by_action.get(action_of(row)), by_decision.get(decision_of(row))):
            if group is not None and outcome in group:
                group[outcome] += 1

    def frozen(groups: dict) -> dict:
        return {key: {name: (dict(sorted(value.items())) if isinstance(value, Counter) else value)
                      for name, value in sorted(group.items())}
                for key, group in sorted(groups.items())}

    return {"by_measure": frozen(by_measure), "by_action": frozen(by_action), "by_editor_decision": frozen(by_decision)}


def read_applied_floor(output: Path, experiment_config: Path | None = None) -> int:
    """S051b: ``selection_control.applied_floor`` from the campaign's run manifest and/or the experiment configuration.

    A pre-S051b run manifest carries no ``selection_control``; the configuration
    is then required. When both are present they must agree.
    """
    floors = {}
    manifest_path = Path(output) / "run-manifest.json"
    if manifest_path.is_file():
        control = json.loads(manifest_path.read_bytes()).get("selection_control")
        if isinstance(control, dict) and "applied_floor" in control:
            floors["run_manifest"] = control["applied_floor"]
    if experiment_config is not None:
        control = json.loads(Path(experiment_config).read_bytes()).get("selection_control")
        if not isinstance(control, dict) or "applied_floor" not in control:
            raise ValueError(f"applied-floor-config-missing:{experiment_config}")
        floors["experiment_config"] = control["applied_floor"]
    values = set(floors.values())
    if not values:
        raise ValueError("applied-floor-unknown: pass --experiment-config (no selection_control in run-manifest.json)")
    if len(values) != 1 or any(type(v) is not int or isinstance(v, bool) or v < 1 for v in values):
        raise ValueError(f"applied-floor-mismatch:{floors}")
    return values.pop()


def floor_decision(applied: int | None, applied_floor: int) -> str:
    """``read`` at or above the floor, ``below_floor`` under it (an unknown count is below)."""
    return FLOOR_READ if applied is not None and applied >= applied_floor else FLOOR_BELOW


def build_mechanism_report(output_root: Path, applied_floor: int) -> dict:
    """S051b: the mechanism table of an E-EXP5 campaign from the authoring slots alone (no channel is read).

    Per non-baseline slot: the §9 counts and rates (``slot_refinement_v2``),
    the grouped outcomes (``slot_mechanism_groups``), the control sample of a
    control slot, and -- for a lane slot -- the floor decision.
    """
    output = Path(output_root)
    authoring = json.loads((output / "authoring" / "authoring-manifest.json").read_bytes())
    experiment_id = authoring["experiment_id"]
    if not is_metric_families_experiment(experiment_id):
        raise ValueError(f"mechanism-report-experiment:{experiment_id}")
    manifest_path = output / "run-manifest.json"
    run_manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
    lanes = {lane: control for control, lane in EXP5_CONTROL_CONDITION_LANES.items()}
    arms, decisions = [], []
    for slot in authoring["slots"]:
        if slot["condition"] == "baseline":
            continue
        row = {"execution_id": slot["execution_id"], "seed": slot["seed"], "condition": slot["condition"],
               "lane_condition": workflow_condition(slot["condition"]), "state": slot["state"],
               "arm_role": "lane" if slot["condition"] in lanes else "control",
               **slot_refinement_v2(output, slot), **slot_mechanism_groups(output, slot)}
        if is_control_condition(slot["condition"]):
            row["control_sample"] = slot_control_sample(output, slot)
        if slot["condition"] in lanes:
            row["floor_decision"] = (floor_decision(row["patches_applied"], applied_floor) if slot["state"] == "completed"
                                     else FLOOR_NOT_AUTHORED)
            row["control_condition"] = lanes[slot["condition"]]
            decisions.append({"execution_id": slot["execution_id"], "seed": slot["seed"], "condition": slot["condition"],
                              "patches_applied": row["patches_applied"], "applied_floor": applied_floor,
                              "decision": row["floor_decision"]})
        arms.append(row)
    return {"schema_version": MECHANISM_SCHEMA, "experiment_id": experiment_id, "applied_floor": applied_floor,
            "selection_control": run_manifest.get("selection_control"), "mechanism_sentence": MECHANISM_SENTENCE,
            "control_sentence": CONTROL_SENTENCE_V2, "arms": arms, "floor_decisions": decisions}


def render_mechanism_markdown(mechanism: dict, heading_level: int = 2) -> list[str]:
    """The mechanism table as markdown (``exp5-mechanism.md``; the same block heads the full report)."""
    h = "#" * heading_level

    def cell(value) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.3f}"
        if isinstance(value, dict):
            return json.dumps(value, sort_keys=True)
        return str(value)

    lines = [f"{h} Mechanism (S051b: read before any channel number)", "", f"> {mechanism['mechanism_sentence']}", "",
             f"Applied floor {mechanism['applied_floor']} (`selection_control.applied_floor`)"
             + (f"; frames {json.dumps(mechanism['selection_control'].get('frames'), sort_keys=True)}"
                if isinstance(mechanism.get("selection_control"), dict) else "") + ".", ""]
    if mechanism["floor_decisions"]:
        lines += [f"{h}# Floor decision per lane slot", "",
                  "| seed | condition | patches applied | floor | decision |", "|---|---|---|---|---|"]
        for row in mechanism["floor_decisions"]:
            lines.append(f"| {row['seed']} | {row['condition']} | {cell(row['patches_applied'])} | {row['applied_floor']} | "
                         f"{row['decision']}{' (channels not_applicable)' if row['decision'] == FLOOR_BELOW else ''} |")
    columns = ("candidates_selected", "candidates_eligible", "concrete_diagnoses", "editor_confirmed_diagnoses",
               "authored_proposals_reviewed", "patches_applied", "patches_measurable", "repaired", "not_repaired",
               "not_measurable", "diagnosis_rate_eligible", "editor_confirmed_rate_selected", "repair_rate_measurable",
               "repair_rate_applied")
    lines += ["", f"{h}# Per arm", "", "| seed | condition | role | state | " + " | ".join(columns) + " |",
              "|" + "---|" * (4 + len(columns))]
    for row in mechanism["arms"]:
        lines.append("| " + " | ".join([str(row["seed"]), row["condition"], row["arm_role"], row["state"]]
                                       + [cell(row.get(column)) for column in columns]) + " |")
    lines += ["", f"{h}# Per measure", "", "| seed | condition | measure | repaired | not_repaired | not_measurable | reasons |",
              "|---|---|---|---|---|---|---|"]
    for row in mechanism["arms"]:
        for measure, counts in (row.get("by_measure") or {}).items():
            lines.append(f"| {row['seed']} | {row['condition']} | {measure} | " + " | ".join(str(counts[o]) for o in OBSERVATION_OUTCOMES)
                         + f" | {cell(counts.get('reasons'))} |")
    for group, title in (("by_action", "Per action"), ("by_editor_decision", "Per editor decision")):
        key = "action" if group == "by_action" else "editor decision"
        lines += ["", f"{h}# {title}", "", f"| seed | condition | {key} | rows | dispositions | applied | repaired | not_repaired | not_measurable |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for row in mechanism["arms"]:
            for name, counts in (row.get(group) or {}).items():
                lines.append(f"| {row['seed']} | {row['condition']} | {name} | {counts['rows']} | {cell(counts['dispositions'])} | "
                             f"{counts['applied']} | " + " | ".join(str(counts[o]) for o in OBSERVATION_OUTCOMES) + " |")
    lines += ["", f"{h}# Skip reasons and calls per role", "",
              "| seed | condition | dispositions | skip reasons | journaled calls by role | reviewed calls by role | journaled input tokens | journaled output tokens |",
              "|---|---|---|---|---|---|---|---|"]
    for row in mechanism["arms"]:
        if row["state"] != "completed":
            continue
        lines.append("| " + " | ".join([str(row["seed"]), row["condition"], cell(row.get("dispositions") or {}),
                                        cell(row.get("skip_reasons") or {}), cell(row.get("journal_calls_by_role") or {}),
                                        cell(row.get("model_calls_by_role") or {}), cell(row.get("journal_input_tokens_by_role") or {}),
                                        cell(row.get("journal_output_tokens_by_role") or {})]) + " |")
    controls = [row for row in mechanism["arms"] if row.get("control_sample") is not None]
    if controls:
        lines += ["", f"{h}# Control samples", "", f"> {mechanism['control_sentence']}", "",
                  "| seed | condition | lane condition | rule | frame | pool/frame size | sample size | per rule |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in controls:
            if row["state"] != "completed":
                continue
            sample = row["control_sample"]
            lines.append("| " + " | ".join([str(row["seed"]), row["condition"], row["lane_condition"],
                                            cell(sample.get("selection_control_rule")), cell(sample.get("selection_control_frame")),
                                            cell(sample.get("pool_size")), cell(sample.get("sample_size")),
                                            cell(sample.get("rules"))]) + " |")
    return lines


def slot_oracle_pool(output: Path, slot: dict, baseline_hashes: dict[str, str] | None,
                     requests_root: str = DEFAULT_REQUESTS_ROOT) -> dict:
    """S037: the support-restricted pool of one oracle slot and the fraction of it edited.

    Reads the selection stage's ``oracle_support_filter.v1.json`` (the pool
    the filter left: every kept candidate, its distinct documents, the
    targets no candidate reached) and joins the pool documents with the
    documents the slot's candidate export changed.
    """
    pool: dict = {column: None for column in ORACLE_POOL_COLUMNS}
    if slot["state"] != "completed":
        return pool
    root = _slot_root(output, slot)
    lane_condition = workflow_condition(slot["condition"])
    stage = "selection_topology_only" if lane_condition == "structural_topology_only" else "selection_full"
    record_path = root / "stages" / stage / FILTER_RECORD_FILE if root is not None else None
    if record_path is None or not record_path.is_file():
        return pool
    record = json.loads(record_path.read_bytes())
    pool_documents = list(record["pool_documents"])
    pool.update({"pool_size": record["pool_size"], "pool_documents": len(pool_documents),
                 "candidates_dropped": record["candidates_dropped"], "unreached_targets": record["unreached_target_count"]})
    candidate_hashes = export_document_hashes(output / requests_root / slot["execution_id"] / "candidate")
    if candidate_hashes is not None and baseline_hashes is not None:
        # The join is the one document-id rule (S044), as every other join (S029 review NOTE-2).
        changed_ids = {ra_document_id(path) for path, digest in candidate_hashes.items()
                       if path in baseline_hashes and baseline_hashes[path] != digest}
        pool_ids = {ra_document_id(path) for path in pool_documents}
        in_pool = sorted(changed_ids & pool_ids)
        pool["pool_documents_changed"] = len(in_pool)
        pool["pool_edited_fraction"] = _fraction(len(in_pool), len(pool_ids))
    return pool


def _median(values: list) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.median(present) if present else None


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tokens(text: str) -> Counter:
    return Counter(TOKEN.findall(text.lower()))


def answer_token_f1(generated: str, gold: str) -> float:
    g, r = _tokens(generated), _tokens(gold)
    overlap = sum((g & r).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / sum(g.values()), overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def ranked_metrics(ranked_ids: list[str], targets: set[str], k: int) -> dict[str, float]:
    top = ranked_ids[:k]
    hits = [doc in targets for doc in top]
    recall = sum(hits) / len(targets) if targets else 0.0
    complete = 1.0 if targets and all(t in top for t in targets) else 0.0
    mrr = next((1.0 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0)
    dcg = sum(1.0 / math.log2(i + 2) for i, hit in enumerate(hits) if hit)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(targets), k)))
    return {"evidence_recall_at_k": recall, "complete_support_at_k": complete,
            "mrr_at_k": mrr, "ndcg_at_k": dcg / ideal if ideal else 0.0}


def read_directed_graph(path: Path) -> dict[str, set[str]] | None:
    """Read RA's published ``graph_edges.csv`` (``source,target`` header) as directed adjacency."""
    if not path.is_file():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "source,target":
        raise ValueError(f"graph-edges-header:{path}")
    graph: dict[str, set[str]] = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        source, _, target = line.partition(",")
        graph.setdefault(source, set()).add(target)
    return graph


def distance_to_support(retrieved: list[str], targets: set[str], graph: dict[str, set[str]]) -> int | str:
    """Minimum directed hop count from any retrieved document to any support target.

    0 when a target is retrieved; multi-source breadth-first search over the
    directed link graph otherwise; ``"unreachable"`` when no path exists (an
    empty target or retrieved set is unreachable as well).
    """
    if not retrieved or not targets:
        return UNREACHABLE
    if any(doc in targets for doc in retrieved):
        return 0
    seen = set(retrieved)
    frontier = deque((doc, 0) for doc in retrieved)
    while frontier:
        node, hops = frontier.popleft()
        for neighbour in sorted(graph.get(node, ())):
            if neighbour in targets:
                return hops + 1
            if neighbour not in seen:
                seen.add(neighbour)
                frontier.append((neighbour, hops + 1))
    return UNREACHABLE


def channel_root(name: str, channel_suffix: str | None) -> str:
    """S047: a channel root name (``synthesis``, ``bertscore``, ``ra-requests-navigation`` ...)
    under one channel suffix -- ``<name>.<suffix>`` -- so a re-walk of every channel is read
    beside the cited originals."""
    return name if channel_suffix is None else f"{name}.{channel_suffix}"


def load_bertscore(campaign: Path, root_name: str = "bertscore") -> dict[str, dict[str, float]]:
    """Return RA BERTScore F1 keyed by ``<execution_id>::<provider>`` then query id, if scored."""
    path = campaign / root_name / "output" / "bertscore_scores.v1.json"
    if not path.is_file():
        return {}
    scores: dict[str, dict[str, float]] = {}
    for row in json.loads(path.read_bytes())["records"]:
        request_key, _, query_id = row["query_id"].rpartition("::")
        scores.setdefault(request_key, {})[query_id] = float(row["f1"])
    return scores


def load_synthesis(campaign: Path, gold: dict[str, str], root_name: str = "synthesis") -> dict | None:
    """Read the S031 synthesis outputs: per-slot and per-seed synthesized metrics per query.

    Returns ``None`` when the campaign has no synthesis manifest. Token F1 is
    computed here over ``synthesized_answer``; BERTScore F1 comes from
    ``<root_name>/bertscore/output/bertscore_scores.v1.json`` keyed
    ``<directory>::<arm>::<query_id>`` when scored, else NaN.
    """
    manifest_path = campaign / root_name / "synthesis-manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_bytes())
    scores_path = campaign / root_name / "bertscore" / "output" / "bertscore_scores.v1.json"
    bertscore: dict[str, dict[str, float]] = {}
    if scores_path.is_file():
        for row in json.loads(scores_path.read_bytes())["records"]:
            key, _, query_id = row["query_id"].rpartition("::")
            bertscore.setdefault(key, {})[query_id] = float(row["f1"])
    retrieved: dict[str, dict[str, dict]] = {}
    no_context: dict[int, dict[str, dict]] = {}
    entries = []
    for entry in manifest["entries"]:
        rows_path = campaign / root_name / entry["directory"] / "synthesized_answers.v1.jsonl"
        entries.append({k: entry.get(k) for k in ("directory", "arm", "slot", "seed", "condition", "status",
                                                    "stop_reason", "calls", "parse_failures", "output_sha256")})
        if entry["status"] != "completed" or not rows_path.is_file():
            continue
        scored = bertscore.get(f"{entry['directory']}::{entry['arm']}", {})
        per_query = {}
        for row in _rows(rows_path):
            if row["context_policy"] != entry["arm"]:
                raise ValueError(f"synthesis-row-arm:{rows_path}")
            per_query[row["query_id"]] = {
                "synth_answer_token_f1": answer_token_f1(row["synthesized_answer"], gold[row["query_id"]]),
                "synth_bertscore_f1": scored.get(row["query_id"], float("nan"))}
        if entry["arm"] == RETRIEVED_ARM:
            retrieved[entry["slot"]] = per_query
        elif entry["arm"] == NO_CONTEXT_ARM:
            no_context[int(entry["seed"])] = per_query
    return {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "manifest_hash": manifest.get("manifest_hash"), "experiment_id": manifest.get("experiment_id"),
            "prompt_id": manifest.get("prompt_id"), "prompt_bundle_sha256": manifest.get("prompt_bundle_sha256"),
            "model_policy_id": manifest.get("model_policy", {}).get("policy_id"),
            "model_revision": manifest.get("model_policy", {}).get("model_revision"),
            "bertscore_scored": scores_path.is_file(), "entries": entries, "root": root_name,
            "retrieved": retrieved, "no_context": no_context}


def read_trace(path: Path) -> dict:
    """Read one navigator trace file (header, actions, terminal) into the fields the metrics need."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if (len(rows) < 3 or rows[0].get("record") != "header" or rows[-1].get("record") != "terminal"
            or rows[0].get("schema_version") != TRACE_SCHEMA or rows[0].get("policy") != TRACE_POLICY):
        raise ValueError(f"navigation-trace-shape:{path}")
    header, actions, terminal = rows[0], rows[1:-1], rows[-1]
    opens = [row for row in actions if row["action"] == "open"]
    visits = [header["start_doc_id"]] + [row["details"]["doc_id"] for row in opens]
    if visits != terminal["visits"] or len(opens) != terminal["opens"]:
        raise ValueError(f"navigation-trace-visits:{path}")
    return {"query_id": header["question_id"], "visits": visits, "opens": len(opens),
            "model_calls": int(terminal["model_calls"]),
            "dead_ends": sum(1 for row in opens if row["details"].get("dead_end")),
            "terminal": terminal["terminal"]["reason"], "cited_pages": list(terminal["answer"]["cited_pages"])}


def navigation_query_metrics(trace: dict, targets: set[str]) -> dict:
    """Per-query navigation metrics: success when a visited page (start included) is a target;
    hops = opens before the first target page (None without success)."""
    first = next((index for index, doc_id in enumerate(trace["visits"]) if doc_id in targets), None)
    return {"nav_success_at_n": 1.0 if first is not None else 0.0,
            "nav_hops_to_first_support": float(first) if first is not None else None,
            "nav_dead_ends": float(trace["dead_ends"]), "nav_opens": float(trace["opens"]),
            "model_calls": trace["model_calls"], "terminal": trace["terminal"],
            "cited_support": sum(1 for doc_id in trace["cited_pages"] if doc_id in targets)}


def navigation_slot_metrics(per_query: dict[str, dict]) -> dict:
    """Slot-level navigation metrics with RA's definitions (scripts/navigation_metrics.py)."""
    rows = list(per_query.values())
    successes = [row for row in rows if row["nav_success_at_n"] == 1.0]
    total_opens = sum(row["nav_opens"] for row in rows)

    def mean(values):
        return math.fsum(values) / len(values) if values else None
    return {"success_at_n": mean([row["nav_success_at_n"] for row in rows]),
            "hops_to_first_support": mean([row["nav_hops_to_first_support"] for row in successes]),
            "pages_per_success": total_opens / len(successes) if successes else None,
            "dead_ends": mean([row["nav_dead_ends"] for row in rows]),
            "opens": mean([row["nav_opens"] for row in rows]),
            "model_calls": mean([float(row["model_calls"]) for row in rows]),
            "success_count": len(successes), "query_count": len(rows),
            "terminals": {name: sum(1 for row in rows if row["terminal"] == name) for name in NAVIGATION_TERMINALS}}


def read_search_trace(path: Path) -> dict:
    """Read one repo-search agent trace (S046): the landing search, every search's query and ids,
    every open with its route, and the terminal counts."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if (len(rows) < 3 or rows[0].get("record") != "header" or rows[-1].get("record") != "terminal"
            or rows[0].get("schema_version") != SEARCH_TRACE_SCHEMA or rows[0].get("policy") != SEARCH_TRACE_POLICY):
        raise ValueError(f"search-navigation-trace-shape:{path}")
    header, actions, terminal = rows[0], rows[1:-1], rows[-1]
    searches = [row for row in actions if row["action"] == "search"]
    opens = [row for row in actions if row["action"] == "open"]
    visits = [row["details"]["doc_id"] for row in opens]
    if (not searches or searches[0]["details"].get("landing") is not True or visits != terminal["visits"]
            or len(opens) != terminal["opens"] or len(searches) != terminal["searches"]):
        raise ValueError(f"search-navigation-trace-visits:{path}")
    return {"query_id": header["question_id"], "follow_links": header["follow_links"],
            "landing_policy": header.get("landing", SEARCH_LANDING_LITERAL),
            "landing_terms": header.get("landing_terms"),
            "landing_doc_ids": list(searches[0]["details"]["doc_ids"]),
            "searches": [{"query": row["details"]["query"], "doc_ids": list(row["details"]["doc_ids"])} for row in searches],
            "opens": [{"doc_id": row["details"]["doc_id"], "from_doc_id": row["details"].get("from_doc_id"),
                       "route": row["details"]["route"], "searches_before": int(row["details"]["searches_before"]),
                       "opens_before": int(row["details"]["opens_before"]), "dead_end": bool(row["details"].get("dead_end"))}
                      for row in opens],
            "visits": visits, "open_count": len(opens), "search_count": len(searches),
            "zero_hit_searches": sum(1 for row in searches if not row["details"]["doc_ids"]),
            "model_calls": int(terminal["model_calls"]),
            "dead_ends": sum(1 for row in opens if row["details"].get("dead_end")),
            "terminal": terminal["terminal"]["reason"], "cited_pages": list(terminal["answer"]["cited_pages"])}


def search_navigation_query_metrics(trace: dict, targets: set[str], baseline_graph: dict[str, set[str]] | None) -> dict:
    """Per-query search-navigation metrics with route attribution (S046).

    ``success_route`` is the route of the first support page opened; ``link_new``
    (a link route only) says the followed edge is absent from the same seed's
    baseline export graph; ``landing_hit`` says a support page was among the
    landing search's hits before any open; ``cost`` = opens + searches before the
    first support page (the landing search counts as one search).
    """
    first = next((row for row in trace["opens"] if row["doc_id"] in targets), None)
    route = first["route"] if first is not None else "none"
    link_new = None
    if first is not None and route == "link" and baseline_graph is not None:
        link_new = first["doc_id"] not in baseline_graph.get(first["from_doc_id"] or "", set())
    landing_rank = next((rank for rank, doc_id in enumerate(trace["landing_doc_ids"], 1) if doc_id in targets), None)
    terms = trace.get("landing_terms")
    return {"snav_success_at_n": 1.0 if first is not None else 0.0,
            "landing_terms_count": len(terms) if isinstance(terms, list) else None,
            "landing_support_rank": landing_rank,
            "snav_landing_hit": 1.0 if any(doc_id in targets for doc_id in trace["landing_doc_ids"]) else 0.0,
            "snav_hops_to_first_support": float(first["opens_before"]) if first is not None else None,
            "snav_cost_to_first_support": float(first["opens_before"] + first["searches_before"]) if first is not None else None,
            "snav_opens": float(trace["open_count"]), "snav_searches": float(trace["search_count"]),
            "snav_dead_ends": float(trace["dead_ends"]),
            "success_route": route, "link_new": link_new, "zero_hit_search": trace["zero_hit_searches"] > 0,
            "model_calls": trace["model_calls"], "terminal": trace["terminal"],
            "cited_support": sum(1 for doc_id in trace["cited_pages"] if doc_id in targets)}


def search_navigation_slot_metrics(per_query: dict[str, dict]) -> dict:
    """Slot-level search-navigation metrics and route columns (RA's search_navigation_metrics.py definitions)."""
    rows = list(per_query.values())
    successes = [row for row in rows if row["snav_success_at_n"] == 1.0]
    total_opens = sum(row["snav_opens"] for row in rows)

    def mean(values):
        return math.fsum(values) / len(values) if values else None
    return {"success_at_n": mean([row["snav_success_at_n"] for row in rows]),
            "landing_hit_rate": mean([row["snav_landing_hit"] for row in rows]),
            "hops_to_first_support": mean([row["snav_hops_to_first_support"] for row in successes]),
            "cost_to_first_support": mean([row["snav_cost_to_first_support"] for row in successes]),
            "pages_per_success": total_opens / len(successes) if successes else None,
            "dead_ends": mean([row["snav_dead_ends"] for row in rows]),
            "opens": mean([row["snav_opens"] for row in rows]),
            "searches_mean": mean([row["snav_searches"] for row in rows]),
            "model_calls": mean([float(row["model_calls"]) for row in rows]),
            "success_count": len(successes), "query_count": len(rows),
            "successes_by_route": {route: sum(1 for row in successes if row["success_route"] == route) for route in SEARCH_ROUTES},
            "successes_via_new_link": sum(1 for row in successes if row["link_new"] is True),
            "cost_to_first_support_by_route": {
                route: mean([row["snav_cost_to_first_support"] for row in successes if row["success_route"] == route])
                for route in SEARCH_ROUTES},
            "queries_with_zero_hit_search": sum(1 for row in rows if row["zero_hit_search"]),
            # S046b: the landing columns (descriptive; not declared metrics).
            "landing_terms_mean": mean([float(row["landing_terms_count"]) for row in rows
                                        if row.get("landing_terms_count") is not None]),
            "landing_support_rank_counts": {str(rank): sum(1 for row in rows if row.get("landing_support_rank") == rank)
                                            for rank in sorted({row["landing_support_rank"] for row in rows
                                                                if row.get("landing_support_rank") is not None})},
            "terminals": {name: sum(1 for row in rows if row["terminal"] == name) for name in NAVIGATION_TERMINALS}}


def load_search_navigation(campaign: Path, support: dict[str, set[str]], gold: dict[str, str], k: int,
                           root_name: str = SEARCH_NAVIGATION_REQUEST_ROOT,
                           bertscore_root: str | None = SEARCH_NAVIGATION_BERTSCORE_ROOT) -> dict | None:
    """Score the repo-search agent's requests (S046) if their root exists.

    One request per selected slot and variant (the provider names of the
    request manifest, ``rag_repo_search_agent`` / ``_nolinks``). Per request:
    the ranked metrics over the cited pages, the route-attributed behavioural
    metrics from the traces (``link_new`` against the same seed's baseline
    request graph in this root), and BERTScore from ``bertscore_root`` when scored.
    S046b: a cell whose ``prediction-output.replicate/`` exists (the regime
    discipline's replicate walk of the first step) reports the queries on which
    the replicate's trace differs from the scored walk (``replicate``, as
    ``load_navigation`` does; a broken replicate is ``invalid`` beside a still-
    scored cell), and every cell names its ``landing_policy`` and
    ``corpus_exclude_policy`` from its request.
    """
    manifest_path = campaign / root_name / "request-manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_bytes())
    providers = list(dict.fromkeys(manifest["providers"].values()))
    scores_path = campaign / bertscore_root / "output" / "bertscore_scores.v1.json" if bertscore_root else None
    bertscore: dict[str, dict[str, float]] = {}
    if scores_path is not None and scores_path.is_file():
        for row in json.loads(scores_path.read_bytes())["records"]:
            request_key, _, query_id = row["query_id"].rpartition("::")
            bertscore.setdefault(request_key, {})[query_id] = float(row["f1"])
    experiment_id = manifest["experiment_id"]
    baseline_graphs: dict[int, dict[str, set[str]] | None] = {}

    def baseline_graph(seed: int, provider: str) -> dict[str, set[str]] | None:
        if seed not in baseline_graphs:
            base = f"{experiment_id}-{seed}-baseline"
            path = campaign / root_name / base / provider / "prediction-output" / "graph_edges.csv"
            graph = None
            if path.is_file():
                policy = request_import_policy(campaign / root_name, base, provider)
                graph = translate_graph(read_directed_graph(path),
                                        export_id_translation(campaign / root_name / base / "candidate", policy))
            baseline_graphs[seed] = graph
        return baseline_graphs[seed]

    slots: dict[str, dict] = {}
    for row in manifest["slots"]:
        execution_id = row["execution_id"]
        if row["state"] != "ready":
            slots[execution_id] = {"state": row["state"], "reason": row.get("reason")}
            continue
        seed = int(execution_id.split("-")[-2]) if execution_id.split("-")[-2].isdigit() else None
        cells: dict[str, dict] = {}
        for provider in providers:
            slot_output = campaign / root_name / execution_id / provider / "prediction-output"
            if not (slot_output / "predictions.v2.jsonl").is_file() or not (slot_output / "traces").is_dir():
                cells[provider] = {"state": "ra_output_missing"}
                continue
            try:
                policy = request_import_policy(campaign / root_name, execution_id, provider)
                exclude_policy = request_exclude_policy(campaign / root_name, execution_id, provider)
                landing_policy = request_landing_policy(campaign / root_name, execution_id, provider)
                translation = export_id_translation(campaign / root_name / execution_id / "candidate", policy)
                graph = translate_graph(read_directed_graph(slot_output / "graph_edges.csv"), translation)
                scored = score_slot(slot_output, support, gold, k, bertscore.get(f"{execution_id}::{provider}"), graph, translation)
                traces = {path.stem: read_search_trace(path) for path in sorted((slot_output / "traces").glob("*.jsonl"))}
                if set(traces) != set(support):
                    raise ValueError("search-navigation-traces-incomplete")
                for trace in traces.values():
                    trace["visits"] = [_translated(d, translation) for d in trace["visits"]]
                    trace["cited_pages"] = [_translated(d, translation) for d in trace["cited_pages"]]
                    trace["landing_doc_ids"] = [_translated(d, translation) for d in trace["landing_doc_ids"]]
                    for open_row in trace["opens"]:
                        open_row["doc_id"] = _translated(open_row["doc_id"], translation)
                        if open_row["from_doc_id"] is not None:
                            open_row["from_doc_id"] = _translated(open_row["from_doc_id"], translation)
                base_graph = baseline_graph(seed, provider) if seed is not None else None
                navigation = {}
                for query_id in sorted(support):
                    metrics = search_navigation_query_metrics(traces[query_id], support[query_id], base_graph)
                    metrics["snav_answer_token_f1"] = scored["per_query"][query_id]["answer_token_f1"]
                    metrics["snav_bertscore_f1"] = scored["per_query"][query_id]["bertscore_f1"]
                    navigation[query_id] = metrics
                summary = json.loads((slot_output / "navigation.json").read_bytes())
            except (OSError, ValueError, KeyError) as error:
                cells[provider] = {"state": "ra_output_invalid", "reason": f"{type(error).__name__}: {error}"}
                continue
            try:
                replicate = replicate_spread(slot_output, slot_output.parent / "prediction-output.replicate")
            except (OSError, ValueError, KeyError) as error:
                replicate = {"state": "invalid", "reason": f"{type(error).__name__}: {error}"}
            cells[provider] = {"state": "scored", **scored, "navigation_per_query": navigation,
                               "navigation": search_navigation_slot_metrics(navigation),
                               "request_import_policy": policy, "ids_translated": translation is not None,
                               "corpus_exclude_policy": exclude_policy, "landing_policy": landing_policy,
                               "replicate": replicate,
                               "baseline_graph_available": base_graph is not None,
                               "run": {key: summary.get(key) for key in ("status", "follow_links", "model_digest_before",
                                                                        "model_digest_after", "model_calls", "page_opens",
                                                                        "searches", "wall_seconds", "terminals")}}
        slots[execution_id] = {"state": "ready", "providers": cells}
    return {"selection": manifest.get("selection"), "providers": providers, "root": root_name,
            "bertscore_scored": scores_path is not None and scores_path.is_file(), "slots": slots}


def load_navigation(campaign: Path, support: dict[str, set[str]], gold: dict[str, str], k: int,
                    root_name: str = NAVIGATION_REQUEST_ROOT,
                    bertscore_root: str = NAVIGATION_BERTSCORE_ROOT) -> dict | None:
    """Score the navigator's requests (S026) if their root exists.

    Per selected slot: the ranked metrics over the cited pages (``score_slot``,
    distance on the slot's own published graph), the behavioural metrics from
    the traces, and BERTScore from ``bertscore-navigation/`` when scored.
    S047: ``root_name`` / ``bertscore_root`` read a re-walked channel
    (``ra-requests-navigation.<suffix>``, ``bertscore-navigation.<suffix>``);
    a slot whose ``prediction-output.replicate/`` exists (the regime
    discipline's replicate walk of the first slot) reports the queries on
    which the replicate's trace differs from the scored walk.
    """
    manifest_path = campaign / root_name / "request-manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_bytes())
    # S046: the provider name is the request manifest's (its navigator role), not a constant.
    provider = (manifest.get("providers") or {}).get("navigator", NAVIGATION_PROVIDER)
    scores_path = campaign / bertscore_root / "output" / "bertscore_scores.v1.json"
    bertscore: dict[str, dict[str, float]] = {}
    if scores_path.is_file():
        for row in json.loads(scores_path.read_bytes())["records"]:
            request_key, _, query_id = row["query_id"].rpartition("::")
            bertscore.setdefault(request_key, {})[query_id] = float(row["f1"])
    slots: dict[str, dict] = {}
    for row in manifest["slots"]:
        execution_id = row["execution_id"]
        if row["state"] != "ready":
            slots[execution_id] = {"state": row["state"], "reason": row.get("reason")}
            continue
        slot_output = campaign / root_name / execution_id / provider / "prediction-output"
        if not (slot_output / "predictions.v2.jsonl").is_file() or not (slot_output / "traces").is_dir():
            slots[execution_id] = {"state": "ra_output_missing"}
            continue
        try:
            policy = request_import_policy(campaign / root_name, execution_id, provider)
            exclude_policy = request_exclude_policy(campaign / root_name, execution_id, provider)
            translation = export_id_translation(campaign / root_name / execution_id / "candidate", policy)
            graph = translate_graph(read_directed_graph(slot_output / "graph_edges.csv"), translation)
            scored = score_slot(slot_output, support, gold, k, bertscore.get(f"{execution_id}::{provider}"),
                                graph, translation)
            traces = {path.stem: read_trace(path) for path in sorted((slot_output / "traces").glob("*.jsonl"))}
            if set(traces) != set(support):
                raise ValueError("navigation-traces-incomplete")
            for trace in traces.values():
                trace["visits"] = [_translated(doc_id, translation) for doc_id in trace["visits"]]
                trace["cited_pages"] = [_translated(doc_id, translation) for doc_id in trace["cited_pages"]]
            navigation = {}
            for query_id in sorted(support):
                metrics = navigation_query_metrics(traces[query_id], support[query_id])
                metrics["nav_answer_token_f1"] = scored["per_query"][query_id]["answer_token_f1"]
                metrics["nav_bertscore_f1"] = scored["per_query"][query_id]["bertscore_f1"]
                navigation[query_id] = metrics
            summary = json.loads((slot_output / "navigation.json").read_bytes())
        except (OSError, ValueError, KeyError) as error:
            slots[execution_id] = {"state": "ra_output_invalid", "reason": f"{type(error).__name__}: {error}"}
            continue
        # S047 (review FIX-2): a broken replicate walk is reported on the slot, it does not unscore the slot.
        try:
            replicate = replicate_spread(slot_output, slot_output.parent / "prediction-output.replicate")
        except (OSError, ValueError, KeyError) as error:
            replicate = {"state": "invalid", "reason": f"{type(error).__name__}: {error}"}
        slots[execution_id] = {"state": "scored", **scored, "navigation_per_query": navigation,
                               "navigation": navigation_slot_metrics(navigation),
                               "request_import_policy": policy, "ids_translated": translation is not None,
                               "corpus_exclude_policy": exclude_policy, "replicate": replicate,
                               "run": {key: summary.get(key) for key in ("status", "model_digest_before", "model_digest_after",
                                                                        "model_calls", "page_opens", "wall_seconds", "terminals")}}
    return {"selection": manifest.get("selection"), "provider": provider, "bertscore_scored": scores_path.is_file(),
            "root": root_name, "slots": slots}


def replicate_spread(scored_output: Path, replicate_output: Path) -> dict | None:
    """S047 (regime discipline): the queries on which a replicate walk differs from the scored walk.

    Two traces of one query are equal when every non-header row's decision
    content agrees (``TRACE_SIGNATURE_KEYS``: the action and its details, the
    terminal, the answer, the visits, the cited pages and the counts; the
    provider calls' latencies and raw responses are not decisions); the
    comparison is over the raw trace files RA published, id rule aside.
    Returns ``None`` when no replicate exists beside the scored output.
    """
    if not (replicate_output / "traces").is_dir():
        return None
    differing = []
    scored_traces = {path.stem: path for path in sorted((scored_output / "traces").glob("*.jsonl"))}
    replicate_traces = {path.stem: path for path in sorted((replicate_output / "traces").glob("*.jsonl"))}
    if set(scored_traces) != set(replicate_traces):
        raise ValueError("navigation-replicate-traces-incomplete")
    for query_id in sorted(scored_traces):
        if _trace_signature(scored_traces[query_id]) != _trace_signature(replicate_traces[query_id]):
            differing.append(query_id)
    return {"root": replicate_output.name, "differing_queries": differing, "differing_count": len(differing),
            "query_count": len(scored_traces)}


TRACE_SIGNATURE_KEYS = ("record", "action", "details", "terminal", "answer", "visits", "final_context_doc_ids",
                        "opens", "searches", "zero_hit_searches", "model_calls", "dead_ends", "cited_pages")


def _trace_signature(path: Path) -> list:
    # The decision content of one trace: every row's actions and targets, the terminal and the
    # answer (``provider_calls`` -- latencies and raw responses -- and the header are not decisions).
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.dumps({key: row[key] for key in TRACE_SIGNATURE_KEYS if key in row}, sort_keys=True)
            for row in rows if row.get("record") != "header"]


def _navigation_paired_delta(base: dict, cand: dict, metric: str, queries: list[str]) -> tuple[float | None, int]:
    """Mean paired difference over queries where both values are defined (hops: both successful)."""
    pairs = []
    for query in queries:
        b, c = base[query][metric], cand[query][metric]
        if b is None or c is None or (isinstance(b, float) and math.isnan(b)) or (isinstance(c, float) and math.isnan(c)):
            continue
        pairs.append(c - b)
    if not pairs:
        return None, 0
    return math.fsum(pairs) / len(pairs), len(pairs)


def _macro(per_query: dict[str, dict], metric: str) -> float:
    values = [q[metric] for q in per_query.values()]
    if metric == "distance_to_support":
        reachable = [v for v in values if v != UNREACHABLE]
        return math.fsum(reachable) / len(reachable) if reachable else float("nan")
    if any(isinstance(v, float) and math.isnan(v) for v in values):
        return float("nan")
    return math.fsum(values) / len(values)


def _translated(doc_id: str, translation: dict[str, str] | None) -> str:
    if translation is None:
        return doc_id
    if doc_id not in translation:
        raise ValueError(f"document-id-translation-unknown:{doc_id}")
    return translation[doc_id]


def translate_graph(graph: dict[str, set[str]] | None, translation: dict[str, str] | None) -> dict[str, set[str]] | None:
    if graph is None or translation is None:
        return graph
    return {_translated(node, translation): {_translated(target, translation) for target in targets}
            for node, targets in graph.items()}


def score_slot(slot_output: Path, support: dict[str, set[str]], gold: dict[str, str], k: int,
               bertscore: dict[str, float] | None = None, graph: dict[str, set[str]] | None = None,
               translation: dict[str, str] | None = None) -> dict:
    """Score one request's predictions; ``translation`` (S044) maps ids a pre-S044
    request published under the as-written policy to the report's rule before the join."""
    predictions = {row["query_id"]: row for row in _rows(slot_output / "predictions.v2.jsonl")}
    answers = {row["query_id"]: row["generated_answer"] for row in _rows(slot_output / "generated_answers.v1.jsonl")}
    receipt = json.loads((slot_output / "operator_receipt.v1.json").read_bytes())
    if receipt.get("status") != "completed" and receipt.get("exit_code") not in (0, None):
        raise ValueError(f"ra-receipt-not-completed:{slot_output}")
    per_query = {}
    for query_id in sorted(support):
        row = predictions[query_id]
        ranked = [_translated(item["support_target_id"], translation)
                  for item in sorted(row["items"], key=lambda i: i["rank"])]
        metrics = ranked_metrics(ranked, support[query_id], k)
        metrics["answer_token_f1"] = answer_token_f1(answers.get(query_id, ""), gold[query_id])
        metrics["bertscore_f1"] = (bertscore or {}).get(query_id, float("nan"))
        metrics["distance_to_support"] = (distance_to_support(ranked[:k], support[query_id], graph)
                                          if graph is not None else UNREACHABLE)
        per_query[query_id] = metrics
    macro = {m: _macro(per_query, m) for m in METRICS}
    unreachable = sum(1 for q in per_query.values() if q["distance_to_support"] == UNREACHABLE)
    return {"per_query": per_query, "macro": macro, "query_count": len(per_query),
            "distance_unreachable_count": unreachable, "graph_available": graph is not None,
            "receipt_sha256": receipt.get("receipt_sha256")}


def _paired_delta(base: dict, cand: dict, metric: str, queries: list[str]) -> tuple[float | None, int]:
    """Mean paired difference over queries; for distance, over queries reachable in both."""
    pairs = []
    for query in queries:
        b, c = base["per_query"][query][metric], cand["per_query"][query][metric]
        if metric == "distance_to_support":
            if b == UNREACHABLE or c == UNREACHABLE:
                continue
        elif math.isnan(b) or math.isnan(c):
            return None, 0
        pairs.append(c - b)
    if not pairs:
        return None, 0
    return math.fsum(pairs) / len(pairs), len(pairs)


def build_report(output_root: Path, requests_root: str = DEFAULT_REQUESTS_ROOT,
                 channel_suffix: str | None = None, applied_floor: int | None = None,
                 baseline_requests_root: str | None = None, include_truncated: bool = True) -> dict:
    """Score one campaign root.

    S051b: an E-EXP5 root requires ``applied_floor``; the mechanism table is
    built first and a below-floor lane slot is masked on every channel before
    any contrast. ``baseline_requests_root`` names the root whose baseline
    exports the dose columns are measured against (the natural root when the
    dose-matched root is scored); ``include_truncated`` reads the dose-matched
    roots beside the natural ones (``<lane>_truncated`` conditions).
    """
    output = Path(output_root)
    if requests_root != Path(requests_root).name or not requests_root.startswith(DEFAULT_REQUESTS_ROOT):
        raise ValueError(f"requests-root-name:{requests_root}")
    if channel_suffix is not None and re.fullmatch(r"[A-Za-z0-9_-]+", channel_suffix) is None:
        raise ValueError(f"channel-suffix:{channel_suffix}")
    # S047: every other channel of a re-walk is read under one suffix beside
    # the cited originals; the report records the roots it read.
    roots = {"requests": requests_root,
             "bertscore": channel_root("bertscore", channel_suffix),
             "synthesis": channel_root("synthesis", channel_suffix),
             "navigation": channel_root(NAVIGATION_REQUEST_ROOT, channel_suffix),
             "bertscore_navigation": channel_root(NAVIGATION_BERTSCORE_ROOT, channel_suffix),
             "search_navigation": channel_root(SEARCH_NAVIGATION_REQUEST_ROOT, channel_suffix),
             "bertscore_search_navigation": channel_root(SEARCH_NAVIGATION_BERTSCORE_ROOT, channel_suffix)}
    authoring = json.loads((output / "authoring" / "authoring-manifest.json").read_bytes())
    requests = json.loads((output / requests_root / "request-manifest.json").read_bytes())
    if requests.get("schema_version") != "docspectra.direct_exp1_ra_requests.v2":
        raise ValueError("ra-request-manifest-schema: the S025 per-provider layout is required")
    providers = list(dict.fromkeys(request["provider"] for slot in requests["slots"]
                                   if slot["state"] == "ready" for request in slot["requests"]))
    projected = output / "evaluation-scratch" / "prepared" / "projected-source"
    support_doc = json.loads((projected / "support.json").read_bytes())
    support = {row["query_id"]: set(row["target_ids"]) for row in support_doc["records"]}
    gold = {row["query_id"]: row["gold_answer"] for row in json.loads((projected / "answers.json").read_bytes())}
    ready = [slot for slot in requests["slots"] if slot["state"] == "ready"]
    k = 5
    if ready:
        first_config = (output / requests_root / ready[0]["execution_id"] / ready[0]["requests"][0]["provider"]
                        / "input" / "config.json")
        k = int(json.loads(first_config.read_bytes())["provider"]["top_k"])
    bertscore = load_bertscore(output, roots["bertscore"])
    support_ids = set().union(*support.values()) if support else set()
    experiment_id = authoring["experiment_id"]
    conditions = direct_exp1_conditions(experiment_id)
    seeds = direct_exp1_seeds(experiment_id)
    oracle = is_oracle_experiment(experiment_id)
    if oracle and (authoring.get("metadata", {}).get("oracle") is not True or requests.get("oracle", {}).get("oracle") is not True):
        raise ValueError("oracle-campaign-unlabelled")
    if not oracle and (authoring.get("metadata", {}).get("oracle") is True or "oracle" in requests):
        raise ValueError("oracle-label-on-pipeline-campaign")
    # S051b: the mechanism table and the floor decision precede every channel read.
    mechanism = None
    below_floor: dict[str, dict] = {}
    if is_metric_families_experiment(experiment_id):
        if applied_floor is None:
            raise ValueError("applied-floor-required: an E-EXP5 report reads selection_control.applied_floor first")
        mechanism = build_mechanism_report(output, applied_floor)
        below_floor = {row["execution_id"]: row for row in mechanism["floor_decisions"] if row["decision"] == FLOOR_BELOW}
    baseline_roots = {seed: output / (baseline_requests_root or requests_root) / f"{experiment_id}-{seed}-baseline" / "candidate"
                      for seed in seeds}
    baseline_by_seed = {seed: export_document_hashes(root) for seed, root in baseline_roots.items()}
    fallback_seed = next((seed for seed, hashes in baseline_by_seed.items() if hashes is not None), None)
    fallback_baseline = baseline_by_seed[fallback_seed] if fallback_seed is not None else None

    def _baseline_root(seed: int) -> Path | None:
        if baseline_by_seed[seed] is not None:
            return baseline_roots[seed]
        return baseline_roots[fallback_seed] if fallback_seed is not None else None

    export_cache: dict = {}
    dose = {slot["execution_id"]: slot_dose(output, slot, baseline_by_seed[slot["seed"]] or fallback_baseline,
                                            support_ids, _baseline_root(slot["seed"]), export_cache, requests_root)
            for slot in authoring["slots"]}
    oracle_summary = None
    if oracle:
        oracle_summary = {**authoring["metadata"], "leakage_sentence": ORACLE_LEAKAGE_SENTENCE,
                          "condition_lanes": dict(ORACLE_CONDITION_LANES),
                          "pool": [{"seed": slot["seed"], "condition": slot["condition"], "state": slot["state"],
                                    **slot_oracle_pool(output, slot, baseline_by_seed[slot["seed"]] or fallback_baseline, requests_root)}
                                   for slot in authoring["slots"] if slot["condition"] != "baseline"]}
    # S023c review FIX-2: the control block -- an EXP-2L campaign must carry the
    # control label on its authoring and request manifests, and the report names
    # the control's rows as the dose reference with the sample per control slot.
    control_summary = None
    if has_control_arm(experiment_id):
        if authoring.get("metadata", {}).get("control") is not True or requests.get("control", {}).get("control") is not True:
            raise ValueError("control-campaign-unlabelled")
        control_summary = {**authoring["metadata"],
                           "control_sentence": (CONTROL_SENTENCE_V2 if is_metric_families_experiment(experiment_id)
                                                else CONTROL_SENTENCE),
                           "sample": [{"seed": slot["seed"], "condition": slot["condition"], "state": slot["state"],
                                       "lane_condition": workflow_condition(slot["condition"]),
                                       **slot_control_sample(output, slot)}
                                      for slot in authoring["slots"] if is_control_condition(slot["condition"])]}
    elif authoring.get("metadata", {}).get("control") is True or "control" in requests:
        raise ValueError("control-label-on-pipeline-campaign")
    # S050: a v2 campaign reports the spec §9 mechanism rates per slot as its
    # primary outcome block; a v1 campaign carries no v2 block.
    refinement_v2_summary = None
    if is_refinement_v2_experiment(experiment_id):
        refinement_v2_summary = {"refinement_sentence": REFINEMENT_V2_SENTENCE,
                                 "slots": [{"seed": slot["seed"], "condition": slot["condition"], "state": slot["state"],
                                            "lane_condition": workflow_condition(slot["condition"]),
                                            **slot_refinement_v2(output, slot)}
                                           for slot in authoring["slots"] if slot["condition"] != "baseline"]}
    slots: dict[str, dict] = {}
    graphs: dict[str, dict] = {}
    slot_graphs: dict[str, dict[str, set[str]] | None] = {}
    slot_export_ids: dict[str, dict[str, str]] = {}
    request_policies: set[str] = set()
    request_exclude_policies: set[str] = set()
    for row in requests["slots"]:
        execution_id = row["execution_id"]
        if row["state"] != "ready":
            slots[execution_id] = {"state": row["state"], "reason": row.get("reason")}
            continue
        slot_root = output / requests_root / execution_id
        # S044: every request of a slot declares the policy its export ids follow;
        # a pre-S044 root is translated to the report's rule through its export.
        policies = {request_import_policy(output / requests_root, execution_id, request["provider"])
                    for request in row["requests"]}
        if len(policies) != 1:
            raise ValueError(f"document-id-policy-mixed:{execution_id}")
        policy = policies.pop()
        request_policies.add(policy)
        exclude_policies = {request_exclude_policy(output / requests_root, execution_id, request["provider"])
                            for request in row["requests"]}
        if len(exclude_policies) != 1:
            raise ValueError(f"corpus-exclude-policy-mixed:{execution_id}")
        exclude_policy = exclude_policies.pop()
        request_exclude_policies.add(exclude_policy or "none")
        translation = export_id_translation(slot_root / "candidate", policy)
        # One candidate, one graph: the graph provider's request publishes it.
        graph = translate_graph(read_directed_graph(slot_root / GRAPH_PROVIDER / "prediction-output" / "graph_edges.csv"),
                                translation)
        graphs[execution_id] = {"available": graph is not None,
                                "edge_count": sum(len(t) for t in graph.values()) if graph else None}
        slot_graphs[execution_id] = graph
        export_hashes = export_document_hashes(slot_root / "candidate") or {}
        slot_export_ids[execution_id] = document_ids(export_hashes)
        for request in row["requests"]:
            provider = request["provider"]
            key = f"{execution_id}::{provider}"
            if execution_id in below_floor:
                slots[key] = {"state": FLOOR_BELOW, "provider": provider, "floor": below_floor[execution_id]}
                continue
            slot_output = slot_root / provider / "prediction-output"
            if not (slot_output / "predictions.v2.jsonl").is_file():
                slots[key] = {"state": "ra_output_missing", "provider": provider}
                continue
            try:
                scored = score_slot(slot_output, support, gold, k, bertscore.get(key), graph, translation)
            except (OSError, ValueError, KeyError) as error:
                slots[key] = {"state": "ra_output_invalid", "provider": provider,
                              "reason": f"{type(error).__name__}: {error}"}
                continue
            slots[key] = {"state": "scored", "provider": provider, **scored,
                          "request_import_policy": policy, "ids_translated": translation is not None,
                          "corpus_exclude_policy": exclude_policy}
    synthesis = load_synthesis(output, gold, roots["synthesis"])
    if synthesis is not None:
        # The synthesized channel attaches to the flat retriever's cell (its
        # passages fed the model); other retrievers carry no synthesized value.
        for execution_id, per_query in synthesis["retrieved"].items():
            cell = slots.get(f"{execution_id}::{SYNTHESIS_RETRIEVER}")
            if cell is None or cell["state"] != "scored":
                continue
            for query_id, metrics in cell["per_query"].items():
                metrics.update(per_query.get(query_id, {m: float("nan") for m in SYNTHESIS_METRICS}))
            cell["synthesized"] = True
            for metric in SYNTHESIS_METRICS:
                cell["macro"][metric] = _macro(cell["per_query"], metric)
    by_pair = {(s["seed"], s["condition"], p): slots.get(f"{s['execution_id']}::{p}",
                                                        slots.get(s["execution_id"], {"state": "missing"}))
               for s in authoring["slots"] for p in providers}
    table = []
    for seed in seeds:
        for condition in conditions:
            for provider in providers:
                cell = by_pair[(seed, condition, provider)]
                table.append({"seed": seed, "condition": condition, "retriever": provider, "state": cell["state"],
                              **({m: cell["macro"][m] for m in METRICS} if cell["state"] == "scored" else {}),
                              **({"distance_unreachable_count": cell["distance_unreachable_count"]}
                                 if cell["state"] == "scored" else {}),
                              **({m: cell["macro"][m] for m in SYNTHESIS_METRICS} if cell.get("synthesized") else {})})
    no_context_cells: dict[int, dict] = {}
    if synthesis is not None:
        for seed in seeds:
            per_query = synthesis["no_context"].get(seed)
            if per_query is None:
                no_context_cells[seed] = {"state": "missing"}
                continue
            no_context_cells[seed] = {"state": "scored", "per_query": per_query,
                                      "macro": {m: _macro(per_query, m) for m in SYNTHESIS_METRICS}}
            table.append({"seed": seed, "condition": NO_CONTEXT_CONDITION, "retriever": NO_CONTEXT_RETRIEVER,
                          "state": "scored", **no_context_cells[seed]["macro"]})
    request_state = {row["execution_id"]: row["state"] for row in requests["slots"]}
    dose_table = []
    for seed in seeds:
        for condition in conditions:
            execution_id = f"{experiment_id}-{seed}-{condition}"
            authored = next((s["state"] for s in authoring["slots"] if s["execution_id"] == execution_id), "missing")
            state = authored if request_state.get(execution_id) == "ready" else request_state.get(execution_id, authored)
            dose_table.append({"seed": seed, "condition": condition, "state": state, **dose[execution_id]})
    dosed = [dose[s["execution_id"]] for s in authoring["slots"]
             if s["state"] == "completed" and s["condition"] != "baseline"]
    dose_summary = {"completed_non_baseline_slots": len(dosed),
                    "median_patches_applied": _median([d["patches_applied"] for d in dosed]),
                    "median_documents_changed": _median([d["documents_changed"] for d in dosed]),
                    "patches_by_type": dict(sorted(sum((Counter(d["patches_by_type"] or {}) for d in dosed),
                                                       Counter()).items())),
                    "lines_added": sum(d["lines_added"] or 0 for d in dosed),
                    "lines_removed": sum(d["lines_removed"] or 0 for d in dosed),
                    "support_documents_modified": sum(d["support_documents_modified"] or 0 for d in dosed),
                    "support_lines_removed": sum(d["support_lines_removed"] or 0 for d in dosed),
                    "slots_with_documents_changed_at_least_10": sum(
                        1 for d in dosed if d["documents_changed"] is not None and d["documents_changed"] >= 10),
                    **{f"median_{column}": _median([d[column] for d in dosed]) for column in RELATIVE_DOSE_TABLE_COLUMNS}}
    contrasts = []
    queries = sorted(support)
    for condition in conditions:
        if condition == "baseline":
            continue
        for provider in providers:
            for metric in METRICS:
                per_seed, paired_counts = [], []
                for seed in seeds:
                    base, cand = by_pair[(seed, "baseline", provider)], by_pair[(seed, condition, provider)]
                    if base["state"] != "scored" or cand["state"] != "scored":
                        per_seed.append(None)
                        paired_counts.append(0)
                        continue
                    delta, count = _paired_delta(base, cand, metric, queries)
                    per_seed.append(delta)
                    paired_counts.append(count)
                available = [d for d in per_seed if d is not None]
                contrasts.append({"condition": condition, "retriever": provider, "metric": metric,
                                  "replication_deltas": per_seed, "paired_query_counts": paired_counts,
                                  "estimate": math.fsum(available) / len(available) if available else None,
                                  "replication_sample_sd": statistics.stdev(available) if len(available) > 1 else None,
                                  "replications_available": len(available), "confidence_interval": None})
    no_context_contrasts = []
    if synthesis is not None:
        for condition in conditions:
            if condition == "baseline":
                continue
            for metric in SYNTHESIS_METRICS:
                per_seed, paired_counts = [], []
                for seed in seeds:
                    base, cand = by_pair[(seed, "baseline", SYNTHESIS_RETRIEVER)], by_pair[(seed, condition, SYNTHESIS_RETRIEVER)]
                    if not base.get("synthesized") or not cand.get("synthesized"):
                        per_seed.append(None)
                        paired_counts.append(0)
                        continue
                    delta, count = _paired_delta(base, cand, metric, queries)
                    per_seed.append(delta)
                    paired_counts.append(count)
                available = [d for d in per_seed if d is not None]
                contrasts.append({"condition": condition, "retriever": SYNTHESIS_RETRIEVER, "metric": metric,
                                  "replication_deltas": per_seed, "paired_query_counts": paired_counts,
                                  "estimate": math.fsum(available) / len(available) if available else None,
                                  "replication_sample_sd": statistics.stdev(available) if len(available) > 1 else None,
                                  "replications_available": len(available), "confidence_interval": None})
        # Retrieved passages minus no context, per seed and condition (baseline
        # included): the bound on what the passages contribute to the answer.
        for condition in conditions:
            for metric in SYNTHESIS_METRICS:
                per_seed, paired_counts = [], []
                for seed in seeds:
                    none, cand = no_context_cells.get(seed, {"state": "missing"}), by_pair[(seed, condition, SYNTHESIS_RETRIEVER)]
                    if none["state"] != "scored" or not cand.get("synthesized"):
                        per_seed.append(None)
                        paired_counts.append(0)
                        continue
                    delta, count = _paired_delta(none, cand, metric, queries)
                    per_seed.append(delta)
                    paired_counts.append(count)
                available = [d for d in per_seed if d is not None]
                no_context_contrasts.append({"condition": condition, "retriever": SYNTHESIS_RETRIEVER, "metric": metric,
                                             "contrast": "retrieved_minus_no_context",
                                             "replication_deltas": per_seed, "paired_query_counts": paired_counts,
                                             "estimate": math.fsum(available) / len(available) if available else None,
                                             "replication_sample_sd": statistics.stdev(available) if len(available) > 1 else None,
                                             "replications_available": len(available), "confidence_interval": None})
    navigation = load_navigation(output, support, gold, k, roots["navigation"], roots["bertscore_navigation"])
    navigation_table, navigation_contrasts, navigation_cells = [], [], []
    if navigation is not None:
        for execution_id in below_floor:
            if navigation["slots"].get(execution_id, {}).get("state") not in (None, "missing", "unselected"):
                navigation["slots"][execution_id] = {"state": FLOOR_BELOW, "floor": below_floor[execution_id]}
        nav_by_pair = {(s["seed"], s["condition"]): navigation["slots"].get(s["execution_id"], {"state": "missing"})
                       for s in authoring["slots"]}
        for seed in seeds:
            for condition in conditions:
                cell = nav_by_pair[(seed, condition)]
                if cell["state"] == "missing" or cell["state"] == "unselected":
                    continue
                navigation_table.append({"seed": seed, "condition": condition, "retriever": navigation["provider"],
                                         "state": cell["state"],
                                         **({m: cell["navigation"][m] for m in NAVIGATION_SLOT_METRICS} if cell["state"] == "scored" else {}),
                                         **({"success_count": cell["navigation"]["success_count"],
                                             "terminals": cell["navigation"]["terminals"],
                                             "answer_token_f1": cell["macro"]["answer_token_f1"],
                                             "bertscore_f1": cell["macro"]["bertscore_f1"],
                                             "evidence_recall_at_k": cell["macro"]["evidence_recall_at_k"]}
                                            if cell["state"] == "scored" else {})})
                navigation_cells.append({"seed": seed, "condition": condition, "retriever": navigation["provider"],
                                         "per_query": cell.get("per_query"),
                                         "navigation_per_query": cell.get("navigation_per_query")})
        for condition in conditions:
            if condition == "baseline":
                continue
            for metric in NAVIGATION_METRICS:
                per_seed, paired_counts = [], []
                for seed in seeds:
                    base, cand = nav_by_pair[(seed, "baseline")], nav_by_pair[(seed, condition)]
                    if base["state"] != "scored" or cand["state"] != "scored":
                        per_seed.append(None)
                        paired_counts.append(0)
                        continue
                    delta, count = _navigation_paired_delta(base["navigation_per_query"], cand["navigation_per_query"], metric, queries)
                    per_seed.append(delta)
                    paired_counts.append(count)
                available = [d for d in per_seed if d is not None]
                if not available:
                    continue
                navigation_contrasts.append({"condition": condition, "retriever": navigation["provider"], "metric": metric,
                                             "replication_deltas": per_seed, "paired_query_counts": paired_counts,
                                             "estimate": math.fsum(available) / len(available),
                                             "replication_sample_sd": statistics.stdev(available) if len(available) > 1 else None,
                                             "replications_available": len(available), "confidence_interval": None})
    # S046: the search-navigation channel -- one table row per (seed, condition,
    # variant), paired deltas versus baseline per variant, and the sensitivity
    # roots (ra-requests-search-navigation.<suffix>) as slot tables only.
    search_navigation = load_search_navigation(output, support, gold, k, roots["search_navigation"],
                                               roots["bertscore_search_navigation"])
    search_table, search_contrasts, search_cells = [], [], []
    search_summary = None
    if search_navigation is not None:
        for execution_id in below_floor:
            slot = search_navigation["slots"].get(execution_id)
            if slot is not None and slot["state"] == "ready":
                slot["providers"] = {provider: {"state": FLOOR_BELOW, "floor": below_floor[execution_id]} for provider in slot["providers"]}
        snav_by_key = {}
        for s in authoring["slots"]:
            slot = search_navigation["slots"].get(s["execution_id"], {"state": "missing"})
            for provider in search_navigation["providers"]:
                snav_by_key[(s["seed"], s["condition"], provider)] = (slot["providers"].get(provider, {"state": "missing"})
                                                                     if slot["state"] == "ready" else {"state": slot["state"]})
        for seed in seeds:
            for condition in conditions:
                for provider in search_navigation["providers"]:
                    cell = snav_by_key[(seed, condition, provider)]
                    if cell["state"] in ("missing", "unselected"):
                        continue
                    scored_cell = cell["state"] == "scored"
                    search_table.append({"seed": seed, "condition": condition, "retriever": provider, "state": cell["state"],
                                         **({m: cell["navigation"][m] for m in SEARCH_NAVIGATION_SLOT_METRICS} if scored_cell else {}),
                                         **({"success_count": cell["navigation"]["success_count"],
                                             **{c: cell["navigation"][c] for c in SEARCH_NAVIGATION_ROUTE_COLUMNS},
                                             "terminals": cell["navigation"]["terminals"],
                                             "answer_token_f1": cell["macro"]["answer_token_f1"],
                                             "bertscore_f1": cell["macro"]["bertscore_f1"],
                                             "evidence_recall_at_k": cell["macro"]["evidence_recall_at_k"],
                                             "baseline_graph_available": cell["baseline_graph_available"],
                                             "landing_policy": cell.get("landing_policy"),
                                             "corpus_exclude_policy": cell.get("corpus_exclude_policy"),
                                             "replicate": cell.get("replicate")} if scored_cell else {})})
                    search_cells.append({"seed": seed, "condition": condition, "retriever": provider,
                                         "per_query": cell.get("per_query"), "navigation_per_query": cell.get("navigation_per_query")})
        for condition in conditions:
            if condition == "baseline":
                continue
            for provider in search_navigation["providers"]:
                for metric in SEARCH_NAVIGATION_METRICS:
                    per_seed, paired_counts = [], []
                    for seed in seeds:
                        base, cand = snav_by_key[(seed, "baseline", provider)], snav_by_key[(seed, condition, provider)]
                        if base["state"] != "scored" or cand["state"] != "scored":
                            per_seed.append(None)
                            paired_counts.append(0)
                            continue
                        delta, count = _navigation_paired_delta(base["navigation_per_query"], cand["navigation_per_query"], metric, queries)
                        per_seed.append(delta)
                        paired_counts.append(count)
                    available = [d for d in per_seed if d is not None]
                    if not available:
                        continue
                    search_contrasts.append({"condition": condition, "retriever": provider, "metric": metric,
                                             "replication_deltas": per_seed, "paired_query_counts": paired_counts,
                                             "estimate": math.fsum(available) / len(available),
                                             "replication_sample_sd": statistics.stdev(available) if len(available) > 1 else None,
                                             "replications_available": len(available), "confidence_interval": None})
        # S046b: only the root the configuration names (``search_navigation_sensitivity.suffix``
        # in the campaign's run manifest) is a sensitivity block; a request-suffixed
        # re-walk root (``ra-requests-search-navigation.s047``) is never read as one.
        sensitivity = []
        for suffix in _search_navigation_sensitivity_suffixes(output):
            root = output / (roots["search_navigation"] + "." + suffix)
            if not root.is_dir() or not (root / "request-manifest.json").is_file():
                continue
            loaded = load_search_navigation(output, support, gold, k, root.name, roots["bertscore_search_navigation"] + "." + suffix)
            rows = []
            for s in authoring["slots"]:
                slot = loaded["slots"].get(s["execution_id"], {"state": "missing"})
                if slot["state"] != "ready":
                    continue
                for provider, cell in slot["providers"].items():
                    rows.append({"seed": s["seed"], "condition": s["condition"], "retriever": provider, "state": cell["state"],
                                 **({m: cell["navigation"][m] for m in SEARCH_NAVIGATION_SLOT_METRICS} if cell["state"] == "scored" else {}),
                                 **({"success_count": cell["navigation"]["success_count"],
                                     **{c: cell["navigation"][c] for c in SEARCH_NAVIGATION_ROUTE_COLUMNS},
                                     "terminals": cell["navigation"]["terminals"],
                                     "answer_token_f1": cell["macro"]["answer_token_f1"],
                                     "bertscore_f1": cell["macro"]["bertscore_f1"]} if cell["state"] == "scored" else {})})
            sensitivity.append({"suffix": suffix, "root": root.name, "selection": loaded["selection"],
                                "providers": loaded["providers"], "bertscore_scored": loaded["bertscore_scored"],
                                "budgets": _search_navigation_budgets(output, root.name, loaded), "table": rows})
        search_summary = {"selection": search_navigation["selection"], "providers": search_navigation["providers"],
                          "root": search_navigation["root"], "bertscore_scored": search_navigation["bertscore_scored"],
                          "landing_policies": sorted({str(row.get("landing_policy")) for row in search_table if row["state"] == "scored"}),
                          "corpus_exclude_policies": sorted({str(row.get("corpus_exclude_policy")) for row in search_table if row["state"] == "scored"}),
                          "budgets": _search_navigation_budgets(output, search_navigation["root"], search_navigation),
                          "slots": {k_: ({"state": v["state"],
                                          "providers": {pk: {kk: vv for kk, vv in pv.items() if kk not in ("per_query", "navigation_per_query")}
                                                        for pk, pv in v["providers"].items()}} if v["state"] == "ready" else v)
                                    for k_, v in search_navigation["slots"].items()},
                          "table": search_table, "contrasts": search_contrasts, "sensitivity": sensitivity}
    per_query_cells = [{"seed": seed, "condition": condition, "retriever": provider,
                        "per_query": by_pair[(seed, condition, provider)].get("per_query"),
                        "synthesized": bool(by_pair[(seed, condition, provider)].get("synthesized"))}
                       for seed in seeds for condition in conditions for provider in providers]
    no_context_per_query = [{"seed": seed, "per_query": no_context_cells[seed].get("per_query")}
                            for seed in seeds] if synthesis is not None else []
    synthesis_summary = ({k: v for k, v in synthesis.items() if k not in ("retrieved", "no_context")}
                         if synthesis is not None else None)
    navigation_summary = ({"selection": navigation["selection"], "provider": navigation["provider"],
                           "bertscore_scored": navigation["bertscore_scored"], "root": navigation["root"],
                           "slots": {k_: {kk: vv for kk, vv in v.items() if kk not in ("per_query", "navigation_per_query")}
                                     for k_, v in navigation["slots"].items()},
                           "table": navigation_table, "contrasts": navigation_contrasts}
                          if navigation is not None else None)
    # S038: the reach/link block for every slot of a link-policy campaign (and,
    # for any campaign, the graph reach of every scored slot is cheap to keep).
    link_policy_summary = None
    if is_link_policy_experiment(experiment_id):
        if authoring.get("metadata", {}).get("link_policy") is None or "link_policy" not in requests:
            raise ValueError("link-policy-campaign-unlabelled")
        reach_rows = []
        for slot in authoring["slots"]:
            execution_id = slot["execution_id"]
            base_id = f"{experiment_id}-{slot['seed']}-baseline"
            reach_rows.append({"seed": slot["seed"], "condition": slot["condition"], "state": slot["state"],
                               **slot_reach_link(output, slot, slot_graphs.get(execution_id), slot_export_ids.get(execution_id, {}),
                                                 slot_graphs.get(base_id), slot_export_ids.get(base_id, {}), support, support_ids)})
        link_policy_summary = {**authoring["metadata"], "condition_lanes": dict(LINK_CONDITION_LANES),
                               "hop_threshold": REACH_HOP_THRESHOLD, "reach": reach_rows}
    elif authoring.get("metadata", {}).get("link_policy") is not None or "link_policy" in requests:
        raise ValueError("link-policy-label-on-other-campaign")
    report = {"schema_version": "docspectra.direct_exp1_descriptive_report.v2", "experiment_id": experiment_id,
            "conditions": list(conditions), "oracle": oracle_summary, "link_policy": link_policy_summary,
            "control": control_summary, "refinement_v2": refinement_v2_summary,
            # S051b: the mechanism table, the floor and its decisions, and the dose-matched reading.
            "mechanism": mechanism,
            "applied_floor": ({"floor": applied_floor, "decisions": mechanism["floor_decisions"]} if mechanism is not None else None),
            "truncated": None,
            "document_id_policy": DOCUMENT_ID_POLICY, "requests_root": requests_root,
            "request_import_policies": sorted(request_policies),
            "request_exclude_policies": sorted(request_exclude_policies),
            "channel_suffix": channel_suffix, "channel_roots": roots,
            "query_ids": queries, "per_query_cells": per_query_cells, "no_context_per_query": no_context_per_query,
            "navigation": navigation_summary, "navigation_cells": navigation_cells,
            "search_navigation": search_summary, "search_navigation_cells": search_cells,
            "synthesis": synthesis_summary, "no_context_contrasts": no_context_contrasts,
            "source_commit": authoring["source_commit"], "context_item_budget_k": k, "query_count": len(support),
            "retrievers": providers, "interval_method": "descriptive_paired_no_interval_v1",
            "note": "Ranked metrics, answer-token F1, and distance-to-support are Capstone-computed descriptive values from RA candidate predictions and the per-candidate link graph RA published; bertscore_f1 comes from RA score-bertscore when present. Formal RA evaluate-profile scoring is pending the dual-profile composition.",
            "table": table, "dose_table": dose_table, "contrasts": contrasts, "dose_summary": dose_summary,
            "graphs": graphs,
            "slots": {k_: {kk: vv for kk, vv in v.items() if kk != "per_query"} for k_, v in slots.items()}}
    if include_truncated and mechanism is not None and channel_suffix is None:
        merge_truncated_reading(output, report, requests_root, applied_floor, support_ids)
    return report


def merge_truncated_reading(output: Path, report: dict, requests_root: str, applied_floor: int, support_ids: set[str]) -> None:
    """S051b: read the dose-matched roots beside the natural ones as ``<lane>_truncated`` conditions.

    The truncated root (``ra-requests.truncated`` and the ``.truncated``
    channel roots) is scored by ``build_report`` itself against the natural
    baseline exports; its lane cells are appended to the natural report under
    the renamed condition (per-query cells, tables, the second dose row with
    ``patches_applied`` = the kept count). Without the root, the renamed
    cells exist as ``missing`` so a declaration naming them stays readable.
    """
    lanes = list(EXP5_CONTROL_CONDITION_LANES.values())
    renamed = {lane: lane + TRUNCATED_CONDITION_SUFFIX for lane in lanes}
    providers = list(report["retrievers"])
    manifest_path = output / TRUNCATED_REQUESTS_ROOT / "request-manifest.json"
    present = manifest_path.is_file()
    summary = {"present": present, "requests_root": TRUNCATED_REQUESTS_ROOT, "channel_suffix": TRUNCATED_CHANNEL_SUFFIX,
               "conditions": renamed, "rule": None, "slots": [], "table": [], "navigation_table": [], "search_navigation_table": [],
               "dose_table": [], "channel_roots": None, "scored_slots": {}}
    if not present:
        for seed in DIRECT_EXP1_SEEDS:
            for lane, name in renamed.items():
                for provider in providers:
                    report["per_query_cells"].append({"seed": seed, "condition": name, "retriever": provider, "per_query": None, "synthesized": False})
                    report["table"].append({"seed": seed, "condition": name, "retriever": provider, "state": "missing"})
                if report.get("navigation") is not None:
                    report["navigation_cells"].append({"seed": seed, "condition": name, "retriever": report["navigation"]["provider"],
                                                       "per_query": None, "navigation_per_query": None})
                if report.get("search_navigation") is not None:
                    for provider in report["search_navigation"]["providers"]:
                        report["search_navigation_cells"].append({"seed": seed, "condition": name, "retriever": provider,
                                                                  "per_query": None, "navigation_per_query": None})
        report["truncated"] = summary
        return
    inner = build_report(output, TRUNCATED_REQUESTS_ROOT, TRUNCATED_CHANNEL_SUFFIX, applied_floor=applied_floor,
                         baseline_requests_root=requests_root, include_truncated=False)
    requests = json.loads(manifest_path.read_bytes())
    summary["rule"] = requests.get("truncation")
    summary["channel_roots"] = inner["channel_roots"]
    truncation_by_id = {}
    for row in requests["slots"]:
        seed, condition = next(((s["seed"], s["condition"]) for s in inner["dose_table"] if f"{inner['experiment_id']}-{s['seed']}-{s['condition']}" == row["execution_id"]), (None, None))
        entry = {"execution_id": row["execution_id"], "seed": seed, "condition": condition, "state": row["state"]}
        if row["state"] == "ready":
            entry["truncation"] = row["truncation"]
            truncation_by_id[row["execution_id"]] = row["truncation"]
        else:
            entry["reason"] = row.get("reason")
        summary["slots"].append(entry)
    for cell in inner["per_query_cells"]:
        if cell["condition"] in renamed:
            report["per_query_cells"].append({**cell, "condition": renamed[cell["condition"]]})
    for cell in inner.get("navigation_cells", []):
        if cell["condition"] in renamed:
            report["navigation_cells"].append({**cell, "condition": renamed[cell["condition"]]})
    for cell in inner.get("search_navigation_cells", []):
        if cell["condition"] in renamed:
            report["search_navigation_cells"].append({**cell, "condition": renamed[cell["condition"]]})
    for row in inner["table"]:
        if row["condition"] in renamed:
            new_row = {**row, "condition": renamed[row["condition"]]}
            report["table"].append(new_row)
            summary["table"].append(new_row)
    if inner.get("navigation") is not None:
        summary["navigation_table"] = [{**row, "condition": renamed[row["condition"]]} for row in inner["navigation"]["table"] if row["condition"] in renamed]
    if inner.get("search_navigation") is not None:
        summary["search_navigation_table"] = [{**row, "condition": renamed[row["condition"]]} for row in inner["search_navigation"]["table"] if row["condition"] in renamed]
    authoring = json.loads((output / "authoring" / "authoring-manifest.json").read_bytes())
    slot_by_id = {slot["execution_id"]: slot for slot in authoring["slots"]}
    for row in inner["dose_table"]:
        if row["condition"] not in renamed:
            continue
        execution_id = f"{inner['experiment_id']}-{row['seed']}-{row['condition']}"
        truncation = truncation_by_id.get(execution_id)
        new_row = {**row, "condition": renamed[row["condition"]]}
        if truncation is not None:
            # The second dose row: the kept patches alone, measured against the natural baseline export.
            new_row["patches_applied"] = truncation["kept_count"]
            root = _slot_root(output, slot_by_id[execution_id])
            if root is not None:
                proposals = root / "conditions" / workflow_condition(row["condition"]) / "lane" / "patch_proposals.jsonl"
                if proposals.is_file():
                    new_row["edits_on_support_fraction"] = None
                    new_row.update(applied_patch_columns(proposals, list(truncation["applied_patch_ids_kept"]), support_ids))
            new_row.update(relative_dose(new_row))
        else:
            new_row["state"] = "unavailable"
        report["dose_table"].append(new_row)
        summary["dose_table"].append(new_row)
    summary["scored_slots"] = inner["slots"]
    summary["contrasts_versus_baseline"] = inner["contrasts"]
    report["truncated"] = summary


def _search_navigation_sensitivity_suffixes(output: Path) -> list[str]:
    """S046b: the sensitivity suffixes the campaign's run manifest declares (``retrieval_arena.search_navigation_sensitivity.suffix``)."""
    manifest_path = output / "run-manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_bytes())
    suffixes = []
    for block in [manifest.get("retrieval_arena")] + list(manifest.get("retrieval_arena_history") or []):
        sensitivity = (block or {}).get("search_navigation_sensitivity") if isinstance(block, dict) else None
        suffix = sensitivity.get("suffix") if isinstance(sensitivity, dict) else None
        if isinstance(suffix, str) and re.fullmatch(r"[A-Za-z0-9_-]+", suffix) and suffix not in suffixes:
            suffixes.append(suffix)
    return suffixes


def _search_navigation_budgets(output: Path, root_name: str, loaded: dict) -> dict | None:
    """The declared budgets of the first ready request of a search-navigation root (from its config.json)."""
    for execution_id, slot in loaded["slots"].items():
        if slot["state"] != "ready":
            continue
        for provider in loaded["providers"]:
            config = output / root_name / execution_id / provider / "input" / "config.json"
            if config.is_file():
                declared = json.loads(config.read_bytes())["provider"]
                return {key: declared.get(key) for key in ("search_budget", "search_hit_files", "search_hit_lines_per_file",
                                                            "page_visit_budget", "model_call_budget", "page_char_limit")}
    return None


def _fmt(value, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a" if signed else ""
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def render_markdown(report: dict) -> str:
    seeds = direct_exp1_seeds(report["experiment_id"])
    lines = [f"# EXP-1 descriptive report ({report['experiment_id']})", "",
             f"Source commit `{report['source_commit']}`; k={report['context_item_budget_k']}; "
             f"{report['query_count']} evaluator-only queries; retrievers {', '.join(report['retrievers'])}; "
             f"{report['interval_method']}.", "",
             f"> {report['note']}", "",
             f"Document-id rule `{report['document_id_policy']}` (S044) on every join; request root "
             f"`{report['requests_root']}` walked under {', '.join('`' + p + '`' for p in report['request_import_policies']) or 'no policy'}"
             + (" (ids translated through the candidate exports)."
                if any(p != report['document_id_policy'] for p in report['request_import_policies']) else "."),
             ""]
    if density_contrast := report.get("lightweight_density_contrast"):
        lines += [
            "## Density ranking minus historical lightweight selection", "",
            "| Stage | Provider | Metric | Paired queries | Mean delta | Increases | Decreases | Ties |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for cell in density_contrast["summary"]:
            lines.append(
                f"| {cell['stage']} | {cell['retriever']} | {cell['metric']} | {cell['n_paired']} | "
                f"{_fmt(cell['mean_delta'], signed=True)} | {cell['increases']} | {cell['decreases']} | {cell['ties']} |"
            )
        lines.append("")
    # S051b: the mechanism table and the floor decision head an E-EXP5 report; a
    # below-floor lane slot has no channel row anywhere below.
    decisions = (report.get("applied_floor") or {}).get("decisions", [])
    below = {(row["seed"], row["condition"]) for row in decisions if row["decision"] == FLOOR_BELOW}
    below |= {(seed, condition + TRUNCATED_CONDITION_SUFFIX) for seed, condition in below}
    # a contrast row (one per condition over the seeds) is rendered only for a condition read at some seed
    read_conditions = {row["condition"] for row in decisions if row["decision"] == FLOOR_READ}
    read_conditions |= {condition + TRUNCATED_CONDITION_SUFFIX for condition in read_conditions}
    lane_conditions = {row["condition"] for row in decisions} | {row["condition"] + TRUNCATED_CONDITION_SUFFIX for row in decisions}

    def rendered(row: dict) -> bool:
        return (row["seed"], row["condition"]) not in below and row.get("state") != FLOOR_BELOW

    def contrast_rendered(row: dict) -> bool:
        return row["condition"] not in lane_conditions or row["condition"] in read_conditions

    if report.get("mechanism") is not None:
        lines += render_mechanism_markdown(report["mechanism"]) + [""]
        if below:
            lines += ["Below the applied floor (channels not_applicable, no channel row rendered): "
                      + ", ".join(f"`{condition}` seed {seed}" for seed, condition in sorted(below)) + ".", ""]
        if report.get("truncated") is not None:
            lines += render_truncated_markdown(report["truncated"]) + [""]
    lines += ["## Per-slot macro means", ""]
    if report.get("oracle") is not None:
        lines += [f"> {report['oracle']['leakage_sentence']}", ""]
    if report.get("control") is not None:
        lines += [f"> {report['control']['control_sentence']}", ""]
    lines += ["| seed | condition | retriever | state | " + " | ".join(METRICS) + " | unreachable |",
              "|" + "---|" * (5 + len(METRICS))]
    for row in report["table"]:
        if not rendered(row):
            continue
        cells = [str(row["seed"]), row["condition"], row["retriever"], row["state"]] + [
            _fmt(row.get(m)) for m in METRICS] + [str(row.get("distance_unreachable_count", ""))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Paired deltas versus baseline (candidate minus baseline, per seed; mean and replication SD over seeds)", ""]
    if report.get("oracle") is not None:
        lines += [f"> {report['oracle']['leakage_sentence']}", ""]
    if report.get("control") is not None:
        lines += [f"> {report['control']['control_sentence']}", ""]
    lines += [
              "distance_to_support deltas average the queries reachable under both baseline and candidate; the paired query count per seed follows the SD.", "",
              "| condition | retriever | metric | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | SD | paired queries |",
              "|" + "---|" * (6 + len(seeds))]
    for c in report["contrasts"]:
        if not contrast_rendered(c):
            continue
        deltas = [_fmt(d, signed=True) for d in c["replication_deltas"]]
        sd = f"{c['replication_sample_sd']:.4f}" if c["replication_sample_sd"] is not None else "n/a"
        counts = "/".join(str(n) for n in c["paired_query_counts"])
        lines.append(f"| {c['condition']} | {c['retriever']} | {c['metric']} | " + " | ".join(deltas)
                     + f" | {_fmt(c['estimate'], signed=True)} | {sd} | {counts} |")
    if report.get("synthesis") is not None:
        synth = report["synthesis"]
        completed = sum(1 for e in synth["entries"] if e["status"] == "completed")
        failures = sum(e["parse_failures"] or 0 for e in synth["entries"])
        lines += ["", "## Synthesized answers (S031: fixed model over the flat retriever's passages)", "",
                  f"Synthesis manifest `{synth['manifest_sha256']}` (`{synth['experiment_id']}`, prompt `{synth['prompt_id']}` "
                  f"bundle `{synth['prompt_bundle_sha256']}`, policy `{synth['model_policy_id']}` revision `{synth['model_revision']}`); "
                  f"BERTScore {'scored' if synth['bertscore_scored'] else 'not scored'}; "
                  f"{completed}/{len(synth['entries'])} entries completed; parse failures {failures}.", "",
                  "Extractive (`answer_token_f1`, `bertscore_f1`) and synthesized (`synth_*`) channels side by side on the "
                  f"`{SYNTHESIS_RETRIEVER}` rows; the `{NO_CONTEXT_CONDITION}` rows are the question-only arm per seed.", "",
                  "| seed | condition | retriever | answer_token_f1 | bertscore_f1 | synth_answer_token_f1 | synth_bertscore_f1 |",
                  "|---|---|---|---|---|---|---|"]
        for row in report["table"]:
            if row["retriever"] not in (SYNTHESIS_RETRIEVER, NO_CONTEXT_RETRIEVER) or row["state"] != "scored":
                continue
            lines.append(f"| {row['seed']} | {row['condition']} | {row['retriever']} | {_fmt(row.get('answer_token_f1'))} | "
                         f"{_fmt(row.get('bertscore_f1'))} | {_fmt(row.get('synth_answer_token_f1'))} | {_fmt(row.get('synth_bertscore_f1'))} |")
        lines += ["", "### Retrieved passages minus no context (per seed; mean and replication SD over seeds)", "",
                  "| condition | metric | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | SD | paired queries |",
                  "|" + "---|" * (5 + len(seeds))]
        for c in report["no_context_contrasts"]:
            if not contrast_rendered(c):
                continue
            deltas = [_fmt(d, signed=True) for d in c["replication_deltas"]]
            sd = f"{c['replication_sample_sd']:.4f}" if c["replication_sample_sd"] is not None else "n/a"
            counts = "/".join(str(n) for n in c["paired_query_counts"])
            lines.append(f"| {c['condition']} | {c['metric']} | " + " | ".join(deltas)
                         + f" | {_fmt(c['estimate'], signed=True)} | {sd} | {counts} |")
    if report.get("navigation") is not None:
        nav = report["navigation"]
        selection = nav["selection"] or {}
        lines += ["", "## Navigation (S026, EXP-1c, exploratory: a bounded link-following agent)", "",
                  f"Provider `{nav['provider']}`; seeds {selection.get('seeds')}; conditions {selection.get('conditions')}; "
                  f"BERTScore {'scored' if nav['bertscore_scored'] else 'not scored'}. success_at_n: a visited page (start "
                  "included) is a support target; hops_to_first_support averages the successful queries; pages_per_success "
                  "= total opens / successes; dead_ends and opens are per-query means; the ranked and answer metrics score the "
                  "cited pages and the agent's answer text.", "",
                  "| seed | condition | state | success_at_n | successes | hops_to_first_support | pages_per_success | dead_ends | opens | model_calls | terminals (answer/budget/invalid/error) | recall@k | answer_token_f1 | bertscore_f1 |",
                  "|" + "---|" * 14]
        for row in nav["table"] + ((report.get("truncated") or {}).get("navigation_table") or []):
            if not rendered(row):
                continue
            terminals = row.get("terminals") or {}
            cells = [str(row["seed"]), row["condition"], row["state"]] + [_fmt(row.get(m)) for m in NAVIGATION_SLOT_METRICS[:1]] + [
                str(row.get("success_count", ""))] + [_fmt(row.get(m)) for m in NAVIGATION_SLOT_METRICS[1:]] + [
                "/".join(str(terminals.get(t, "")) for t in NAVIGATION_TERMINALS) if terminals else "",
                _fmt(row.get("evidence_recall_at_k")), _fmt(row.get("answer_token_f1")), _fmt(row.get("bertscore_f1"))]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "### Navigation paired deltas versus baseline (candidate minus baseline, per seed)", "",
                  "nav_hops_to_first_support pairs only the queries successful under both; the paired query count per seed follows the SD.", "",
                  "| condition | metric | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | SD | paired queries |",
                  "|" + "---|" * (5 + len(seeds))]
        for c in nav["contrasts"]:
            if not contrast_rendered(c):
                continue
            deltas = [_fmt(d, signed=True) for d in c["replication_deltas"]]
            sd = f"{c['replication_sample_sd']:.4f}" if c["replication_sample_sd"] is not None else "n/a"
            counts = "/".join(str(n) for n in c["paired_query_counts"])
            lines.append(f"| {c['condition']} | {c['metric']} | " + " | ".join(deltas)
                         + f" | {_fmt(c['estimate'], signed=True)} | {sd} | {counts} |")
    summary = report["dose_summary"]
    lines += ["", "## Per-slot dose", "",
              f"Completed non-baseline slots: {summary['completed_non_baseline_slots']}; "
              f"median patches applied: {summary['median_patches_applied']}; "
              f"median documents changed: {summary['median_documents_changed']}; "
              f"slots with >= 10 documents changed: {summary['slots_with_documents_changed_at_least_10']}; "
              f"applied patches by type: {json.dumps(summary['patches_by_type'], sort_keys=True)}; "
              f"lines added/removed: {summary['lines_added']}/{summary['lines_removed']}; "
              f"support documents modified: {summary['support_documents_modified']}; "
              f"support lines removed: {summary['support_lines_removed']}.", "",
              "| seed | condition | state | " + " | ".join(DOSE_TABLE_COLUMNS) + " |",
              "|" + "---|" * (3 + len(DOSE_TABLE_COLUMNS))]
    for row in report["dose_table"]:
        cells = [str(row["seed"]), row["condition"], row["state"]] + [
            "" if row.get(column) is None else (json.dumps(row[column], sort_keys=True)
                                                if isinstance(row[column], dict) else str(row[column]))
            for column in DOSE_TABLE_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "### Relative dose (S035)", "",
              "Fractions are relative to the same-seed baseline export (corpus documents, lines, chars) and to the "
              "support set (distinct target documents over the queries, their lines); per_document_change_ratio is the "
              "median over modified documents of (lines added + removed) / lines before the change, with its nearest-rank "
              "p90; edits_on_support_fraction is the share of applied patches whose target is a support document. "
              "Full columns in `dose.v1.jsonl`. Medians over completed non-baseline slots: "
              + "; ".join(f"{column} {_fmt(summary[f'median_{column}']) or 'n/a'}" for column in RELATIVE_DOSE_TABLE_COLUMNS)
              + ".", "",
              "| seed | condition | state | " + " | ".join(RELATIVE_DOSE_TABLE_COLUMNS) + " |",
              "|" + "---|" * (3 + len(RELATIVE_DOSE_TABLE_COLUMNS))]
    for row in report["dose_table"]:
        lines.append("| " + " | ".join([str(row["seed"]), row["condition"], row["state"]]
                                       + [_fmt(row.get(column)) for column in RELATIVE_DOSE_TABLE_COLUMNS]) + " |")
    if report.get("oracle") is not None:
        oracle = report["oracle"]
        lines += ["", "### Oracle support pool (S037)", "",
                  f"> {oracle['leakage_sentence']}", "",
                  f"Support targets `{oracle['support_targets_sha256']}` ({oracle['target_count']} ids; filter "
                  f"`{oracle['candidate_filter']}`). pool_size is the number of ranked candidates the filter kept before "
                  "the selection budget; pool_documents the distinct documents among them; pool_edited_fraction the "
                  "share of those documents the slot's export changed; unreached_targets the support documents no "
                  "candidate named (a lane cannot edit them).", "",
                  "| seed | condition | state | " + " | ".join(ORACLE_POOL_COLUMNS) + " |",
                  "|" + "---|" * (3 + len(ORACLE_POOL_COLUMNS))]
        for row in oracle["pool"]:
            lines.append("| " + " | ".join([str(row["seed"]), row["condition"], row["state"]]
                                           + [_fmt(row.get(column)) if isinstance(row.get(column), float)
                                              else ("" if row.get(column) is None else str(row[column]))
                                              for column in ORACLE_POOL_COLUMNS]) + " |")
    if report.get("control") is not None:
        control = report["control"]
        lines += ["", "### Random-selection control (S023c)", "",
                  f"> {control['control_sentence']}", "",
                  "pool_size is the number of ranked lightweight candidates the sample was drawn from; sample_size "
                  "the number of lightweight candidates the severity selection selected in the same run (the dose, "
                  "matched by construction); replaced_candidates those severity-selected candidates the sample "
                  "replaced; overlap the ids in both.", "",
                  "| seed | condition | lane condition | state | " + " | ".join(CONTROL_SAMPLE_COLUMNS) + " |",
                  "|" + "---|" * (4 + len(CONTROL_SAMPLE_COLUMNS))]
        for row in control["sample"]:
            lines.append("| " + " | ".join([str(row["seed"]), row["condition"], row["lane_condition"], row["state"]]
                                           + [("" if row.get(column) is None else str(row[column]))
                                              for column in CONTROL_SAMPLE_COLUMNS]) + " |")
    if report.get("refinement_v2") is not None:
        lines += render_refinement_v2_markdown(report["refinement_v2"])
    if report.get("search_navigation") is not None:
        block = report["search_navigation"]
        if report.get("truncated") is not None:
            block = {**block, "table": block["table"] + report["truncated"].get("search_navigation_table", [])}
        block = {**block, "table": [row for row in block["table"] if rendered(row)],
                 "contrasts": [row for row in block["contrasts"] if contrast_rendered(row)]}
        lines += render_search_navigation_markdown(block, seeds=seeds)
    if report.get("link_policy") is not None:
        lines += render_reach_markdown(report["link_policy"])
    return "\n".join(lines) + "\n"


def render_truncated_markdown(block: dict) -> list[str]:
    """S051b: the dose-matched reading's slots -- *k*, the status and the kept patches -- beside the natural dose."""
    lines = ["### Dose-matched reading (S051b: the lane truncated to its control's applied count)", "",
             f"Root `{block['requests_root']}` (channel suffix `{block['channel_suffix']}`); the truncated arm is always the lane; "
             f"conditions {json.dumps(block['conditions'], sort_keys=True)}. Statuses: `truncated` (0 < k < lane applied), "
             "`unchanged_source` (k = 0), `equal_dose` (k = lane applied), `lane_under_control_dose` (k > lane applied: "
             "the natural export, never a clamp called matched).", ""]
    if not block["present"]:
        lines += ["Not walked: the dose-matched roots do not exist under this campaign root; the `<lane>_truncated` rows are missing.", ""]
        return lines
    lines += ["| seed | condition | state | k | lane applied | kept | status | control slot |", "|---|---|---|---|---|---|---|---|"]
    for slot in block["slots"]:
        if slot["state"] == "ready":
            t = slot["truncation"]
            lines.append(f"| {slot['seed']} | {slot['condition']} | ready | {t['k']} | {t['lane_applied']} | {t['kept_count']} | "
                         f"{t['status']} | {t.get('control_execution_id', '')} |")
        else:
            lines.append(f"| {slot.get('seed', '')} | {slot.get('condition', '')} | {slot['state']} |  |  |  | {slot.get('reason', '')} |  |")
    return lines


REFINEMENT_V2_TABLE_COLUMNS = (
    "candidates_selected", "candidates_eligible", "concrete_diagnoses", "editor_confirmed_diagnoses",
    "patches_applied", "patches_measurable", "repaired", "not_repaired", "not_measurable",
    "diagnosis_rate_selected", "diagnosis_rate_eligible", "editor_confirmed_rate_selected",
    "repair_rate_measurable", "repair_rate_applied", "policy_prose_rejections", "authored_proposals_reviewed",
    "policy_prose_rate",
)


def render_refinement_v2_markdown(block: dict) -> list[str]:
    """The v2 mechanism block: rates primary, dose and dispositions beside them."""
    def cell(value) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    lines = ["", "### Refinement pipeline v2 mechanism (S050)", "", f"> {block['refinement_sentence']}", "",
             "| seed | condition | lane condition | state | " + " | ".join(REFINEMENT_V2_TABLE_COLUMNS) + " |",
             "|" + "---|" * (4 + len(REFINEMENT_V2_TABLE_COLUMNS))]
    for row in block["slots"]:
        lines.append("| " + " | ".join([str(row["seed"]), row["condition"], row["lane_condition"], row["state"]]
                                       + [cell(row.get(column)) for column in REFINEMENT_V2_TABLE_COLUMNS]) + " |")
    lines += ["", "| seed | condition | dispositions | skip reasons | site routes skipped | deferred same page | "
              "unsupported occurrences skipped | primary advanced pages | "
              "reviewed calls by role (model_invocations) | reviewed input tokens | reviewed output tokens | "
              "model calls from rows | all journaled calls by role | journaled input tokens | journaled output tokens |",
              "|" + "---|" * 15]
    for row in block["slots"]:
        lines.append("| " + " | ".join([str(row["seed"]), row["condition"], json.dumps(row.get("dispositions") or {}, sort_keys=True),
                                        json.dumps(row.get("skip_reasons") or {}, sort_keys=True),
                                        cell(row.get("site_routes_skipped")), cell(row.get("deferred_same_page_total")),
                                        cell(row.get("unsupported_occurrences_skipped")), cell(row.get("primary_advanced_pages")),
                                        json.dumps(row.get("model_calls_by_role") or {}, sort_keys=True),
                                        json.dumps(row.get("input_tokens_by_role") or {}, sort_keys=True),
                                        json.dumps(row.get("output_tokens_by_role") or {}, sort_keys=True),
                                        cell(row.get("model_calls_from_rows")),
                                        json.dumps(row.get("journal_calls_by_role") or {}, sort_keys=True),
                                        json.dumps(row.get("journal_input_tokens_by_role") or {}, sort_keys=True),
                                        json.dumps(row.get("journal_output_tokens_by_role") or {}, sort_keys=True)]) + " |")
    return lines


def _route_cells(row: dict) -> list[str]:
    routes = row.get("successes_by_route") or {}
    costs = row.get("cost_to_first_support_by_route") or {}
    return ["/".join(str(routes.get(r, "")) for r in SEARCH_ROUTES) if routes else "",
            str(row.get("successes_via_new_link", "")),
            "/".join(_fmt(costs.get(r)) or "-" for r in SEARCH_ROUTES) if costs else ""]


def _search_navigation_table(rows: list[dict]) -> list[str]:
    lines = ["| seed | condition | variant | state | success_at_n | successes | by route (landing/search/link) | via new link | landing_hit_rate | landing terms (mean) | support rank counts | hops | cost | cost by route | opens | searches | zero-hit q | dead_ends | model_calls | terminals (answer/budget/invalid/error) | recall@k | answer_token_f1 | bertscore_f1 | replicate (differing) |",
             "|" + "---|" * 24]
    for row in rows:
        terminals = row.get("terminals") or {}
        routes = _route_cells(row)
        ranks = row.get("landing_support_rank_counts") or {}
        replicate = row.get("replicate")
        if replicate is None:
            replicate_cell = ""
        elif replicate.get("state") == "invalid":
            replicate_cell = "invalid"
        else:
            replicate_cell = f"{replicate['differing_count']}/{replicate['query_count']}"
        cells = [str(row["seed"]), row["condition"], row["retriever"], row["state"], _fmt(row.get("success_at_n")),
                 str(row.get("success_count", "")), routes[0], routes[1], _fmt(row.get("landing_hit_rate")),
                 _fmt(row.get("landing_terms_mean")), " ".join(f"{r}:{n}" for r, n in ranks.items()) if ranks else "-",
                 _fmt(row.get("hops_to_first_support")), _fmt(row.get("cost_to_first_support")), routes[2],
                 _fmt(row.get("opens")), _fmt(row.get("searches_mean")), str(row.get("queries_with_zero_hit_search", "")),
                 _fmt(row.get("dead_ends")), _fmt(row.get("model_calls")),
                 "/".join(str(terminals.get(t, "")) for t in NAVIGATION_TERMINALS) if terminals else "",
                 _fmt(row.get("evidence_recall_at_k")), _fmt(row.get("answer_token_f1")), _fmt(row.get("bertscore_f1")),
                 replicate_cell]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_search_navigation_markdown(block: dict, *, seeds: Sequence[int] = DIRECT_EXP1_SEEDS) -> list[str]:
    selection = block["selection"] or {}
    budgets = block.get("budgets") or {}
    lines = ["", "## Search navigation (S046, EXP-1e, exploratory: the repo-search agent reader)", "",
             f"Providers {block['providers']} (the links / nolinks variants of one reader); seeds {selection.get('seeds')}; "
             f"conditions {selection.get('conditions')}; budgets {budgets}; BERTScore "
             f"{'scored' if block['bertscore_scored'] else 'not scored'}; landing policies {block.get('landing_policies')}; "
             f"corpus exclusion policies {block.get('corpus_exclude_policies')}. The reader lands by the request's landing "
             "policy (search_question_text: a literal grep of the whole question; tokenised_content_words_v1: the question's "
             "content words matched as a set, files ranked by matched-word count -- S046b); landing terms (mean) and the "
             "support-rank counts (rank of the first support page among the landing files: count) are descriptive columns; "
             "replicate: the queries on which the replicate walk of the first step differs from the scored walk. "
             "success_at_n: an opened page is a support target; the success route is the route of the first "
             "support page opened (landing = offered by the landing search, search = by a later search, link = an outlink no "
             "search offered); via new link counts link-route successes whose edge is absent from the same seed's baseline "
             "graph; landing_hit_rate: a support page among the landing hits before any open (the vocabulary effect); cost = "
             "opens + searches before the first support page (the landing search counts as one); the ranked and answer metrics "
             "score the cited pages and the agent's answer text.", ""]
    lines += _search_navigation_table(block["table"])
    lines += ["", "### Search-navigation paired deltas versus baseline (candidate minus baseline, per seed, per variant)", "",
              "snav_hops_to_first_support and snav_cost_to_first_support pair only the queries successful under both.", "",
              "| condition | variant | metric | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | SD | paired queries |",
              "|" + "---|" * (6 + len(seeds))]
    for c in block["contrasts"]:
        deltas = [_fmt(d, signed=True) for d in c["replication_deltas"]]
        sd = f"{c['replication_sample_sd']:.4f}" if c["replication_sample_sd"] is not None else "n/a"
        counts = "/".join(str(n) for n in c["paired_query_counts"])
        lines.append(f"| {c['condition']} | {c['retriever']} | {c['metric']} | " + " | ".join(deltas)
                     + f" | {_fmt(c['estimate'], signed=True)} | {sd} | {counts} |")
    for sens in block.get("sensitivity", []):
        lines += ["", f"### Sensitivity replay `{sens['root']}` (descriptive; budgets {sens.get('budgets')})", ""]
        lines += _search_navigation_table(sens["table"])
    return lines


def render_reach_markdown(block: dict) -> list[str]:
    """S038: the reach/link table (the manipulation check) as Markdown lines."""
    lines = ["", "### Reach and links (S038)", "",
             f"Link policy `{block['link_policy']}` ({json.dumps(block.get('link_policy_block', {}), sort_keys=True)}). "
             "links_added counts applied `link_mention_v1` patches; link_targets_previously_unreachable counts linked "
             "targets that the same seed's baseline graph could not reach from the root index; mention_pairs_remaining "
             "is the plan's pairs not linked in this slot; the graph columns read RA's extracted edges of the slot's export "
             f"(directed hops from `index.md`, threshold {block['hop_threshold']}); the support columns are evaluator-side "
             "(report only) under the one document-id rule. Full rows in `reach.v1.json`.", "",
             "| seed | condition | state | " + " | ".join(REACH_LINK_COLUMNS) + " |",
             "|" + "---|" * (3 + len(REACH_LINK_COLUMNS))]
    for row in block["reach"]:
        lines.append("| " + " | ".join([str(row["seed"]), row["condition"], row["state"]]
                                       + [_fmt(row.get(column)) if isinstance(row.get(column), float)
                                          else ("" if row.get(column) is None else str(row[column]))
                                          for column in REACH_LINK_COLUMNS]) + " |")
    return lines


def write_reach_table(report: dict, target: Path) -> dict | None:
    if report.get("link_policy") is None:
        return None
    path = Path(target) / REACH_TABLE_FILE
    document = {"schema_version": REACH_TABLE_SCHEMA, "experiment_id": report["experiment_id"],
                "document_id_policy": DOCUMENT_ID_POLICY, **report["link_policy"]}
    path.write_text(json.dumps(_nan_to_none(document), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (path.with_suffix(".md")).write_text("\n".join(render_reach_markdown(report["link_policy"])).lstrip("\n") + "\n", encoding="utf-8")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def dose_table_rows(report: dict) -> list[dict]:
    """One ``docspectra.dose.v1`` row per completed slot, sorted by (seed, condition), keys in the fixed order.

    A completed slot without the two exports (DOSE-3) keeps its null columns under ``state: unavailable``.
    """
    dose = dose_for_experiment(report["experiment_id"])
    rows = []
    for row in sorted(report["dose_table"], key=lambda r: (r["seed"], r["condition"])):
        if row["state"] != "completed":
            continue
        values = {"schema_version": DOSE_TABLE_SCHEMA, "experiment_id": report["experiment_id"], "dose": dose, **row,
                  "document_id_policy": report["document_id_policy"],
                  "state": "completed" if row["corpus_documents"] is not None else "unavailable"}
        rows.append({key: values[key] for key in DOSE_TABLE_KEYS})
    return rows


def write_dose_table(report: dict, target: Path, file_name: str = DOSE_TABLE_FILE) -> dict:
    """Write the per-slot dose table and its sha256 file; return the provenance object."""
    rows = dose_table_rows(report)
    path = Path(target) / file_name
    payload = "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
    path.write_text(payload, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    (Path(target) / (file_name.rsplit(".", 1)[0] + ".sha256")).write_text(
        f"{digest}  {file_name}\n", encoding="utf-8", newline="\n")
    return {"path": str(path), "sha256": digest, "row_count": len(rows)}


def read_dose_table(path: Path) -> list[dict]:
    """Read a dose table, refusing any row that departs from the schema or the fixed key order."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        # S044: a dose table written before S044 (support columns under the as-written rule).
        if isinstance(row, dict) and tuple(row) == LEGACY_DOSE_TABLE_KEYS:
            row = {**{key: row[key] for key in LEGACY_DOSE_TABLE_KEYS[:6]}, "document_id_policy": LEGACY_DOCUMENT_ID_POLICY,
                   **{key: row[key] for key in LEGACY_DOSE_TABLE_KEYS[6:]}}
        if (not isinstance(row, dict) or tuple(row) != DOSE_TABLE_KEYS or row["schema_version"] != DOSE_TABLE_SCHEMA
                or row["document_id_policy"] not in DOCUMENT_ID_POLICIES
                or row["state"] not in ("completed", "unavailable")
                or row["condition"] not in direct_exp1_conditions(row["experiment_id"])):
            raise ValueError(f"dose-table-row-invalid:{number}")
        rows.append(row)
    return rows


def dose_ratio_cells(pilot: dict, lifted: dict) -> list[dict]:
    """Per condition and relative column: the median over completed slots at each dose and the lifted/pilot ratio."""
    cells = []
    for condition in DIRECT_EXP1_CONDITIONS:
        if condition == "baseline":
            continue
        for column in RELATIVE_DOSE_TABLE_COLUMNS:
            medians = {}
            for dose_name, report in (("pilot", pilot), ("lifted", lifted)):
                medians[dose_name] = _median([row[column] for row in report["dose_table"]
                                              if row["condition"] == condition and row["state"] == "completed"])
            cells.append({"condition": condition, "column": column, "pilot": medians["pilot"], "lifted": medians["lifted"],
                          "ratio": _fraction(medians["lifted"], medians["pilot"])})
    return cells


def build_two_by_two(pilot: dict, lifted: dict) -> dict:
    """Assemble dose x retriever per condition from two campaign reports."""
    doses = (("pilot", pilot), ("lifted", lifted))
    retrievers = list(dict.fromkeys(r for _, report in doses for r in report["retrievers"]))
    cells = []
    for condition in DIRECT_EXP1_CONDITIONS:
        if condition == "baseline":
            continue
        for dose_name, report in doses:
            for retriever in retrievers:
                for metric in TWO_BY_TWO_METRICS:
                    contrast = next((c for c in report["contrasts"] if (c["condition"], c["retriever"], c["metric"])
                                     == (condition, retriever, metric)), None)
                    cells.append({"condition": condition, "dose": dose_name, "retriever": retriever, "metric": metric,
                                  "estimate": contrast["estimate"] if contrast else None,
                                  "replication_sample_sd": contrast["replication_sample_sd"] if contrast else None,
                                  "replications_available": contrast["replications_available"] if contrast else 0,
                                  "paired_query_counts": contrast["paired_query_counts"] if contrast else []})
    baselines = []
    for dose_name, report in doses:
        for retriever in retrievers:
            for row in report["table"]:
                if row["condition"] == "baseline" and row["retriever"] == retriever and row["state"] == "scored":
                    baselines.append({"dose": dose_name, "retriever": retriever, "seed": row["seed"],
                                      **{m: row.get(m) for m in TWO_BY_TWO_METRICS},
                                      "distance_unreachable_count": row.get("distance_unreachable_count")})
    return {"schema_version": "docspectra.exp1b_two_by_two_report.v1",
            "pilot": {"experiment_id": pilot["experiment_id"], "source_commit": pilot["source_commit"]},
            "lifted": {"experiment_id": lifted["experiment_id"], "source_commit": lifted["source_commit"]},
            "retrievers": retrievers, "metrics": list(TWO_BY_TWO_METRICS), "interval_method": "descriptive_paired_no_interval_v1",
            "cells": cells, "baselines": baselines, "dose_ratio": dose_ratio_cells(pilot, lifted)}


def render_two_by_two(report: dict) -> str:
    lines = ["# EXP-1b 2x2: dose x retriever", "",
             f"Pilot dose `{report['pilot']['experiment_id']}`; lifted dose `{report['lifted']['experiment_id']}`; "
             f"retrievers {', '.join(report['retrievers'])}; {report['interval_method']}.", "",
             "Cells are paired deltas versus the same seed's baseline under the same retriever: mean over seeds (replication SD); "
             "`n/a` when no seed pair was scored. distance_to_support averages the queries reachable under both baseline and candidate "
             "(count per seed in the last column).", "",
             "## Baselines (macro means per seed)", "",
             "| dose | retriever | seed | " + " | ".join(TWO_BY_TWO_METRICS) + " | unreachable |",
             "|" + "---|" * (4 + len(TWO_BY_TWO_METRICS))]
    for b in report["baselines"]:
        lines.append(f"| {b['dose']} | {b['retriever']} | {b['seed']} | " + " | ".join(_fmt(b.get(m)) for m in TWO_BY_TWO_METRICS)
                     + f" | {b.get('distance_unreachable_count', '')} |")
    for condition in DIRECT_EXP1_CONDITIONS:
        if condition == "baseline":
            continue
        lines += ["", f"## {condition}", "",
                  "| dose | retriever | " + " | ".join(TWO_BY_TWO_METRICS) + " | seeds | paired (distance) |",
                  "|" + "---|" * (4 + len(TWO_BY_TWO_METRICS))]
        for dose in ("pilot", "lifted"):
            for retriever in report["retrievers"]:
                cells = [c for c in report["cells"] if (c["condition"], c["dose"], c["retriever"]) == (condition, dose, retriever)]
                by_metric = {c["metric"]: c for c in cells}
                values = []
                for metric in TWO_BY_TWO_METRICS:
                    c = by_metric.get(metric)
                    if c is None or c["estimate"] is None:
                        values.append("n/a")
                    else:
                        sd = f" ({c['replication_sample_sd']:.4f})" if c["replication_sample_sd"] is not None else ""
                        values.append(f"{c['estimate']:+.4f}{sd}")
                seeds = by_metric.get("evidence_recall_at_k", {}).get("replications_available", 0)
                paired = "/".join(str(n) for n in by_metric.get("distance_to_support", {}).get("paired_query_counts", []))
                lines.append(f"| {dose} | {retriever} | " + " | ".join(values) + f" | {seeds} | {paired} |")
    lines += ["", "## Relative dose per lane (S035)", "",
              "Median over each dose's completed slots of the relative dose columns, and the lifted/pilot ratio "
              "(`n/a` when the pilot median is 0 or absent).", "",
              "| condition | column | pilot | lifted | lifted/pilot |", "|---|---|---|---|---|"]
    for cell in report.get("dose_ratio", []):
        lines.append(f"| {cell['condition']} | {cell['column']} | {_fmt(cell['pilot']) or 'n/a'} | "
                     f"{_fmt(cell['lifted']) or 'n/a'} | {_fmt(cell['ratio']) or 'n/a'} |")
    return "\n".join(lines) + "\n"


def dose_for_experiment(experiment_id: str) -> str:
    """Map an EXP-1 experiment id to its dose level (later experiments declare theirs)."""
    for prefix, dose in DOSE_BY_EXPERIMENT_PREFIX:
        if experiment_id.startswith(prefix):
            return dose
    raise ValueError(f"per-query-scores-dose-unknown:{experiment_id}")


def per_query_score_rows(report: dict) -> list[dict]:
    """Return the per-query scores table rows for a built report, sorted by the fixed key.

    Every grid cell (seed x condition x retriever) contributes 32 x 7 rows:
    ``score`` rows for scored cells (``unreachable`` for a distance without a
    path) and ``missing`` rows for cells without a scored request.
    """
    dose = dose_for_experiment(report["experiment_id"])
    rows = []
    for cell in report["per_query_cells"]:
        per_query = cell["per_query"]
        for query_id in report["query_ids"]:
            for metric in METRICS:
                if per_query is None:
                    value, kind = None, "missing"
                else:
                    raw = per_query[query_id][metric]
                    if raw == UNREACHABLE:
                        value, kind = None, "unreachable"
                    elif isinstance(raw, float) and math.isnan(raw):
                        value, kind = None, "missing"
                    else:
                        value, kind = float(raw), "score"
                rows.append({"schema_version": PER_QUERY_SCORES_SCHEMA, "experiment_id": report["experiment_id"],
                             "dose": dose, "seed": cell["seed"], "condition": cell["condition"],
                             "stage": RETRIEVAL_STAGE, "retriever": cell["retriever"], "query_id": query_id,
                             "metric": metric, "value": value, "value_kind": kind,
                             "document_id_policy": report["document_id_policy"]})
    if report.get("synthesis") is not None:
        for cell in report["per_query_cells"]:
            if cell["retriever"] != SYNTHESIS_RETRIEVER:
                continue
            per_query = cell["per_query"] if cell.get("synthesized") else None
            rows.extend(_stage_rows(report, dose, cell["seed"], cell["condition"], SYNTHESIS_RETRIEVER, per_query))
        for cell in report["no_context_per_query"]:
            rows.extend(_stage_rows(report, dose, cell["seed"], NO_CONTEXT_CONDITION, NO_CONTEXT_RETRIEVER, cell["per_query"]))
    # S026: the navigator's selected cells contribute retrieval-stage rows over
    # the cited pages and navigation-stage rows from the traces.
    for cell in report.get("navigation_cells", []):
        for query_id in report["query_ids"]:
            per_query = cell["per_query"]
            for metric in METRICS:
                raw = per_query[query_id][metric] if per_query is not None else None
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    value, kind = None, "missing"
                elif raw == UNREACHABLE:
                    value, kind = None, "unreachable"
                else:
                    value, kind = float(raw), "score"
                rows.append({"schema_version": PER_QUERY_SCORES_SCHEMA, "experiment_id": report["experiment_id"],
                             "dose": dose, "seed": cell["seed"], "condition": cell["condition"],
                             "stage": RETRIEVAL_STAGE, "retriever": cell["retriever"], "query_id": query_id,
                             "metric": metric, "value": value, "value_kind": kind,
                             "document_id_policy": report["document_id_policy"]})
            navigation = cell["navigation_per_query"]
            for metric in NAVIGATION_METRICS:
                raw = navigation[query_id][metric] if navigation is not None else None
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    value, kind = None, "missing"
                else:
                    value, kind = float(raw), "score"
                rows.append({"schema_version": PER_QUERY_SCORES_SCHEMA, "experiment_id": report["experiment_id"],
                             "document_id_policy": report["document_id_policy"],
                             "dose": dose, "seed": cell["seed"], "condition": cell["condition"],
                             "stage": NAVIGATION_STAGE, "retriever": cell["retriever"], "query_id": query_id,
                             "metric": metric, "value": value, "value_kind": kind})
    # S046: the repo-search agent's cells contribute retrieval-stage rows over the
    # cited pages and search_navigation-stage rows from the traces, per variant.
    for cell in report.get("search_navigation_cells", []):
        for query_id in report["query_ids"]:
            per_query = cell["per_query"]
            for metric in METRICS:
                raw = per_query[query_id][metric] if per_query is not None else None
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    value, kind = None, "missing"
                elif raw == UNREACHABLE:
                    value, kind = None, "unreachable"
                else:
                    value, kind = float(raw), "score"
                rows.append({"schema_version": PER_QUERY_SCORES_SCHEMA, "experiment_id": report["experiment_id"],
                             "dose": dose, "seed": cell["seed"], "condition": cell["condition"],
                             "stage": RETRIEVAL_STAGE, "retriever": cell["retriever"], "query_id": query_id,
                             "metric": metric, "value": value, "value_kind": kind,
                             "document_id_policy": report["document_id_policy"]})
            navigation = cell["navigation_per_query"]
            for metric in SEARCH_NAVIGATION_METRICS:
                raw = navigation[query_id][metric] if navigation is not None else None
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    value, kind = None, "missing"
                else:
                    value, kind = float(raw), "score"
                rows.append({"schema_version": PER_QUERY_SCORES_SCHEMA, "experiment_id": report["experiment_id"],
                             "document_id_policy": report["document_id_policy"],
                             "dose": dose, "seed": cell["seed"], "condition": cell["condition"],
                             "stage": SEARCH_NAVIGATION_STAGE, "retriever": cell["retriever"], "query_id": query_id,
                             "metric": metric, "value": value, "value_kind": kind})
    rows.sort(key=lambda row: tuple(row[key] for key in PER_QUERY_SORT_KEY))
    return rows


def _stage_rows(report: dict, dose: str, seed: int, condition: str, retriever: str, per_query: dict | None) -> list[dict]:
    """``stage: synthesis`` rows for one cell: score rows, or ``missing`` when it was not synthesized."""
    rows = []
    for query_id in report["query_ids"]:
        for metric in SYNTHESIS_METRICS:
            raw = per_query[query_id][metric] if per_query is not None and query_id in per_query else None
            if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                value, kind = None, "missing"
            else:
                value, kind = float(raw), "score"
            rows.append({"schema_version": PER_QUERY_SCORES_SCHEMA, "experiment_id": report["experiment_id"],
                         "dose": dose, "seed": seed, "condition": condition, "stage": SYNTHESIS_STAGE,
                         "retriever": retriever, "query_id": query_id, "metric": metric, "value": value, "value_kind": kind,
                         "document_id_policy": report["document_id_policy"]})
    return rows


def write_per_query_scores(report: dict, target: Path) -> dict:
    """Write ``per-query-scores.v1.jsonl`` and its sha256 file; return the provenance object."""
    rows = per_query_score_rows(report)
    path = Path(target) / PER_QUERY_SCORES_FILE
    payload = "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
    path.write_text(payload, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    (Path(target) / (PER_QUERY_SCORES_FILE.rsplit(".", 1)[0] + ".sha256")).write_text(
        f"{digest}  {PER_QUERY_SCORES_FILE}\n", encoding="utf-8", newline="\n")
    return {"path": str(path), "sha256": digest, "row_count": len(rows)}


def write_density_contrast(score_path: Path, target: Path) -> dict:
    """Pair the two S061 lightweight arms on their scored or unavailable query rows."""
    indexed = defaultdict(dict)
    key_fields = ("seed", "stage", "retriever", "metric", "query_id")
    for row in read_per_query_scores(score_path):
        if row["condition"] in ("lightweight_only", DENSITY_CONDITION):
            indexed[tuple(row[field] for field in key_fields)][row["condition"]] = row
    groups = defaultdict(list)
    destination = target / "lightweight-density-paired.v1.jsonl"
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for key, arms in sorted(indexed.items()):
            base, aug = arms.get("lightweight_only", {}), arms.get(DENSITY_CONDITION, {})
            base_kind, aug_kind = base.get("value_kind", "missing"), aug.get("value_kind", "missing")
            delta = aug["value"] - base["value"] if (base_kind, aug_kind) == ("score", "score") else None
            group = groups[key[:-1]]
            group.append(delta)
            row = {
                **dict(zip(key_fields, key)),
                "historical_value": base.get("value"),
                "density_value": aug.get("value"),
                "historical_kind": base_kind,
                "density_kind": aug_kind,
                "delta": delta,
            }
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    summary = []
    for key, group in groups.items():
        paired = [delta for delta in group if delta is not None]
        summary.append({
            **dict(zip(key_fields[:-1], key)),
            "n_paired": len(paired),
            "n_unavailable": len(group) - len(paired),
            "mean_delta": math.fsum(paired) / len(paired) if paired else None,
            "increases": sum(delta > 0 for delta in paired),
            "decreases": sum(delta < 0 for delta in paired),
            "ties": sum(delta == 0 for delta in paired),
        })
    return {
        "path": str(destination),
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "row_count": len(indexed),
        "summary": summary,
    }


def read_per_query_scores(path: Path) -> list[dict]:
    """Read a per-query scores table, refusing any row that departs from the schema."""
    rows = []
    for number, line in enumerate((Path(path).read_text(encoding="utf-8")).splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        # S044: a table written before S044 carries no policy field; it was
        # scored under the as-written rule and is read as such.
        if isinstance(row, dict) and tuple(sorted(row)) == tuple(sorted(LEGACY_PER_QUERY_SCORES_KEYS)):
            row["document_id_policy"] = LEGACY_DOCUMENT_ID_POLICY
        if (not isinstance(row, dict) or tuple(sorted(row)) != tuple(sorted(PER_QUERY_SCORES_KEYS))
                or row["schema_version"] != PER_QUERY_SCORES_SCHEMA
                or row["document_id_policy"] not in DOCUMENT_ID_POLICIES
                or row["value_kind"] not in PER_QUERY_VALUE_KINDS
                or row["metric"] not in METRICS + SYNTHESIS_METRICS + NAVIGATION_METRICS + SEARCH_NAVIGATION_METRICS
                or row["stage"] not in (RETRIEVAL_STAGE, SYNTHESIS_STAGE, NAVIGATION_STAGE, SEARCH_NAVIGATION_STAGE)
                or (row["stage"] == SYNTHESIS_STAGE) != (row["metric"] in SYNTHESIS_METRICS)
                or (row["stage"] == NAVIGATION_STAGE) != (row["metric"] in NAVIGATION_METRICS)
                or (row["stage"] == SEARCH_NAVIGATION_STAGE) != (row["metric"] in SEARCH_NAVIGATION_METRICS)
                or (row["value_kind"] == "score") != isinstance(row["value"], (int, float))):
            raise ValueError(f"per-query-scores-row-invalid:{number}")
        rows.append(row)
    return rows


def _nan_to_none(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_nan_to_none(v) for v in value]
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="report-direct-exp1", allow_abbrev=False)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, default=None,
                        help="a second campaign root (pilot dose) to assemble report/exp1b-2x2.md against")
    # S044: a re-walk under the reconciled id rule lives beside the cited
    # originals (ra-requests.s044/, report.s044/); the pilot root is read
    # through the same requests-root name.
    parser.add_argument("--requests-root", default=DEFAULT_REQUESTS_ROOT,
                        help="the RA request root name under each campaign root (ra-requests or ra-requests.<suffix>)")
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR,
                        help="the report directory name under the output root (report or report.<suffix>)")
    parser.add_argument("--channel-suffix", default=None,
                        help="S047: read every other channel under this suffix (synthesis.<suffix>, bertscore.<suffix>, "
                             "ra-requests-navigation.<suffix>, bertscore-navigation.<suffix>, "
                             "ra-requests-search-navigation.<suffix>)")
    parser.add_argument("--experiment-config", type=Path, default=None,
                        help="S051b: the experiment configuration whose selection_control.applied_floor the report reads "
                             "(required for an E-EXP5 root whose run manifest carries no selection_control)")
    parser.add_argument("--mechanism-only", action="store_true",
                        help="S051b: write report/exp5-mechanism.md from the authoring slots alone and nothing else "
                             "(no channel root is read)")
    arguments = parser.parse_args(argv)
    if arguments.channel_suffix is not None and re.fullmatch(r"[A-Za-z0-9_-]+", arguments.channel_suffix) is None:
        raise SystemExit(f"report-direct-exp1-channel-suffix-invalid:{arguments.channel_suffix}")
    for name, value in (("requests-root", arguments.requests_root), ("report-dir", arguments.report_dir)):
        prefix = DEFAULT_REQUESTS_ROOT if name == "requests-root" else DEFAULT_REPORT_DIR
        if value != Path(value).name or not re.fullmatch(re.escape(prefix) + r"(\.[A-Za-z0-9_-]+)?", value):
            raise SystemExit(f"report-direct-exp1-{name}-invalid:{value}")
    target = Path(arguments.output_root) / arguments.report_dir
    authoring_manifest = json.loads((Path(arguments.output_root) / "authoring" / "authoring-manifest.json").read_bytes())
    applied_floor = None
    if is_metric_families_experiment(authoring_manifest["experiment_id"]):
        applied_floor = read_applied_floor(Path(arguments.output_root), arguments.experiment_config)
    elif arguments.mechanism_only:
        raise SystemExit(f"report-direct-exp1-mechanism-only-experiment:{authoring_manifest['experiment_id']}")
    if arguments.mechanism_only:
        # The checkpoint the operator stops at: the mechanism table alone, no channel root read.
        mechanism = build_mechanism_report(Path(arguments.output_root), applied_floor)
        target.mkdir(exist_ok=True)
        (target / MECHANISM_FILE).write_text("\n".join(render_mechanism_markdown(mechanism, 1)) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"status": "mechanism_reported", "report": str(target / MECHANISM_FILE), "applied_floor": applied_floor,
                          "floor_decisions": mechanism["floor_decisions"]}))
        return 0
    report = build_report(arguments.output_root, arguments.requests_root, arguments.channel_suffix, applied_floor=applied_floor)
    target.mkdir(exist_ok=True)
    if report.get("mechanism") is not None:
        (target / MECHANISM_FILE).write_text("\n".join(render_mechanism_markdown(report["mechanism"], 1)) + "\n", encoding="utf-8", newline="\n")
    provenance = write_per_query_scores(report, target)
    if report["experiment_id"] in DENSITY_PARENT_EXPERIMENTS:
        report["lightweight_density_contrast"] = write_density_contrast(Path(provenance["path"]), target)
    dose_provenance = write_dose_table(report, target)
    # The per-query dictionaries live in the table, not in the JSON summary.
    summary = {key: value for key, value in report.items()
               if key not in ("per_query_cells", "query_ids", "no_context_per_query", "navigation_cells", "search_navigation_cells")}
    summary["per_query_scores"] = provenance
    summary["dose_table_file"] = dose_provenance
    reach_provenance = write_reach_table(report, target)
    if reach_provenance is not None:
        summary["reach_table_file"] = reach_provenance
    (target / "exp1-descriptive.json").write_text(json.dumps(_nan_to_none(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (target / "exp1-descriptive.md").write_text(render_markdown(report), encoding="utf-8")
    result = {"status": "reported", "report": str(target / "exp1-descriptive.md"),
              "scored_slots": sum(1 for s in report["slots"].values() if s["state"] == "scored"),
              "per_query_scores": provenance, "dose_table": dose_provenance}
    if arguments.pilot_root is not None:
        pilot = build_report(arguments.pilot_root, arguments.requests_root, arguments.channel_suffix, applied_floor=applied_floor)
        two = build_two_by_two(pilot, report)
        two["dose_tables"] = {"lifted": dose_provenance, "pilot": write_dose_table(pilot, target, PILOT_DOSE_TABLE_FILE)}
        pilot_digest = Path(arguments.pilot_root) / arguments.report_dir / (PER_QUERY_SCORES_FILE.rsplit(".", 1)[0] + ".sha256")
        two["per_query_scores"] = {
            "lifted": provenance,
            "pilot": ({"path": str(pilot_digest.parent / PER_QUERY_SCORES_FILE),
                       "sha256": pilot_digest.read_text(encoding="utf-8").split()[0],
                       "row_count": len(per_query_score_rows(pilot))} if pilot_digest.is_file() else None)}
        (target / "exp1b-2x2.json").write_text(json.dumps(_nan_to_none(two), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (target / "exp1b-2x2.md").write_text(render_two_by_two(two), encoding="utf-8")
        result["two_by_two"] = str(target / "exp1b-2x2.md")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
