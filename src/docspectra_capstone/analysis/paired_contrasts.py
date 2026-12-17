"""Paired contrasts with calibration from per-query score tables (S034).

One pure, experiment-agnostic tool: it reads ``docspectra.per_query_scores.v1``
tables (S033) and a declaration, pairs candidate against baseline per query
within each block (seed), and reports for every contrast how many queries
moved and which way, the delta in support-hit units, a standardized paired
effect size, and two exact paired tests. Everything is computed by closed form
or full enumeration with ``math``/``fractions`` only, so the output is
byte-deterministic and reproducible from the table alone. The tool reports the
size of the contrast grid and the smallest Holm threshold; it never adjusts or
thresholds a p-value, draws no interval, and uses no random numbers.

Definitions (fixed by ``prompts/S034-paired-contrast-analysis.md``):

* pairing: per block, candidate minus baseline per query; a query enters only
  when both values are ``score`` rows (``unreachable``/``missing`` are excluded
  and counted); a block enters only when both cells are scored;
* ``wins``/``losses``/``ties``: delta > 0, < 0, == 0 exactly;
* ``d_z``: mean / sample standard deviation of the per-query deltas (``null``
  when the SD is zero or fewer than two deltas exist);
* ``sign_test_p``: exact two-sided binomial over wins + losses, ties dropped;
* ``wilcoxon_p``: exact two-sided signed-rank test, ties dropped, average ranks
  for tied magnitudes, null distribution by full enumeration (dynamic
  programming over doubled ranks so every rank is an integer);
* pooled row: the same statistics over all included blocks' paired queries,
  plus ``replication_sd`` (sample SD of the per-block means) and
  ``blocks_same_sign``;
* reference rows: the declaration's ``reference_contrasts`` computed on the
  baseline condition with the same statistics, reported first; a reference
  with ``"scope": "all_conditions"`` (S027) is computed on the baseline and on
  every declared condition, which is how EXP-3 minus EXP-1b is read per
  condition across the ``dose`` factor.

Both exact tests return ``1.0`` when no non-zero delta exists (the closed forms
evaluate to 1 there); this is reported, not special-cased.

S037 (the oracle ceiling arm) adds two optional declaration keys. ``oracle``
(``true``) labels a declaration whose conditions are the arm's; the output
repeats the label and its leakage sentence. ``condition_aliases`` maps a
table's condition name to the declared name it is read as
(``oracle_support_lightweight`` -> ``lightweight_only``), so the arm's
lane is paired with the same real lane across the ``dose`` factor
(``oracle`` minus ``in_place`` / ``lifted``, a scoped reference); the
aliases are recorded in the output and every aliased row keeps the
``dose: oracle`` level, so an oracle row is never read as a pipeline row
without the level naming it.

S038 adds the optional ``condition_contrasts`` key: a list of
``{name, candidate_condition, reference_condition}`` pairs of declared
conditions (or the baseline) compared directly -- candidate minus reference
per query within a block, per factor cell, with the same statistics as a
reference row (``kind: condition_contrast``). It is how EXP-4 reads link
minus prose on the same planned pairs. ``link_policy`` (a name) labels the
declaration and is repeated in the output. A declaration without either key
produces byte-identical output to before.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

from docspectra_capstone.oracle_support import ORACLE_LEAKAGE_SENTENCE
from docspectra_capstone.direct_exp1_report import (
    DOCUMENT_ID_POLICIES,
    LEGACY_DOCUMENT_ID_POLICY,
    LEGACY_PER_QUERY_SCORES_KEYS,
    METRICS,
    NAVIGATION_METRICS,
    PER_QUERY_SCORES_KEYS,
    PER_QUERY_SCORES_SCHEMA,
    PER_QUERY_VALUE_KINDS,
    SEARCH_NAVIGATION_METRICS,
    SYNTHESIS_METRICS,
)

# Every metric a per-query table may carry: the retrieval-stage metrics, the
# S031 synthesis-stage metrics (``stage: synthesis`` rows), and the S026
# navigation-stage metrics (``stage: navigation`` rows), and the S046
# search-navigation-stage metrics (``stage: search_navigation`` rows).
TABLE_METRICS = METRICS + SYNTHESIS_METRICS + NAVIGATION_METRICS + SEARCH_NAVIGATION_METRICS

DECLARATION_SCHEMA = "docspectra.paired_contrast_declaration.v1"
OUTPUT_SCHEMA = "docspectra.paired_contrasts.v1"
OUTPUT_JSON = "contrasts.v1.json"
OUTPUT_MARKDOWN = "contrasts.v1.md"
# The analysis-policy labels the tool accepts, with the calibration label each implies.
INTERVAL_METHODS = {"descriptive_paired_no_interval_v1": True, "descriptive_paired_calibrated_v1": False}
FACTORS = ("dose", "retriever", "stage")
FACTOR_LEVEL_ORDER = {"dose": ("pilot", "lifted", "in_place", "oracle", "nofaq", "link"),
                      "stage": ("retrieval", "synthesis", "navigation", "search_navigation")}
DECLARATION_KEYS = ("schema_version", "name", "interval_method", "post_hoc", "tables", "baseline_condition", "block",
                    "factors", "conditions", "metrics", "reference_contrasts", "hit_unit")
DECLARATION_OPTIONAL_KEYS = ("oracle", "condition_aliases", "condition_contrasts", "link_policy")
CONDITION_CONTRAST_KEYS = ("name", "candidate_condition", "reference_condition")
TABLE_KEYS = ("campaign_root", "path", "sha256")
REFERENCE_KEYS = ("name", "factor", "candidate", "reference")
REFERENCE_OPTIONAL_KEYS = ("scope",)
REFERENCE_SCOPES = ("baseline", "all_conditions")
HIT_UNIT_KEYS = ("metric", "targets_per_query", "query_count")
ALPHA = Fraction(5, 100)


class PairedContrastError(ValueError):
    """A typed, fail-closed refusal; ``code`` is the stable identifier."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}:{detail}" if detail else code)


# ---------------------------------------------------------------------------
# Readers (fail closed on schema, unknown keys, sha256 mismatch)
# ---------------------------------------------------------------------------

def _require_keys(document: dict, keys: Sequence[str], code: str) -> None:
    if not isinstance(document, dict):
        raise PairedContrastError(code, "not an object")
    unknown = sorted(set(document) - set(keys))
    missing = [key for key in keys if key not in document]
    if unknown:
        raise PairedContrastError(f"{code}-unknown-key", ",".join(unknown))
    if missing:
        raise PairedContrastError(f"{code}-missing-key", ",".join(missing))


def _string_list(value, code: str, allowed: Iterable[str] | None = None) -> list[str]:
    if not isinstance(value, list) or not value or any(not isinstance(v, str) or not v for v in value):
        raise PairedContrastError(code, "expected a non-empty list of strings")
    if len(set(value)) != len(value):
        raise PairedContrastError(code, "duplicate entry")
    if allowed is not None:
        bad = [v for v in value if v not in allowed]
        if bad:
            raise PairedContrastError(code, ",".join(bad))
    return list(value)


def read_declaration(path: Path) -> tuple[dict, str]:
    """Read and validate a declaration; return it with the sha256 of the file bytes."""
    raw = Path(path).read_bytes()
    try:
        declaration = json.loads(raw)
    except ValueError as error:
        raise PairedContrastError("paired-contrasts-declaration-json", str(error)) from error
    _require_keys(declaration, (*DECLARATION_KEYS, *[k for k in DECLARATION_OPTIONAL_KEYS if k in declaration]),
                  "paired-contrasts-declaration")
    if declaration["schema_version"] != DECLARATION_SCHEMA:
        raise PairedContrastError("paired-contrasts-declaration-schema", str(declaration["schema_version"]))
    name = declaration["name"]
    if not isinstance(name, str) or not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
        raise PairedContrastError("paired-contrasts-declaration-name", repr(name))
    method = declaration["interval_method"]
    if method not in INTERVAL_METHODS:
        raise PairedContrastError("paired-contrasts-interval-method", str(method))
    if declaration["post_hoc"] is not INTERVAL_METHODS[method]:
        raise PairedContrastError("paired-contrasts-post-hoc-label",
                                  f"{method} requires post_hoc={INTERVAL_METHODS[method]}")
    tables = declaration["tables"]
    if not isinstance(tables, list) or not tables:
        raise PairedContrastError("paired-contrasts-declaration-tables", "expected a non-empty list")
    for table in tables:
        _require_keys(table, TABLE_KEYS, "paired-contrasts-declaration-table")
        for key in TABLE_KEYS:
            if not isinstance(table[key], str) or not table[key]:
                raise PairedContrastError("paired-contrasts-declaration-table", key)
        if len(table["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in table["sha256"]):
            raise PairedContrastError("paired-contrasts-declaration-table", "sha256")
    if not isinstance(declaration["baseline_condition"], str) or not declaration["baseline_condition"]:
        raise PairedContrastError("paired-contrasts-declaration-baseline", "expected a condition name")
    if declaration["block"] != "seed":
        raise PairedContrastError("paired-contrasts-declaration-block", str(declaration["block"]))
    _string_list(declaration["factors"], "paired-contrasts-factor-unknown", FACTORS)
    conditions = _string_list(declaration["conditions"], "paired-contrasts-declaration-conditions")
    if declaration["baseline_condition"] in conditions:
        raise PairedContrastError("paired-contrasts-declaration-conditions", "baseline listed as a condition")
    _string_list(declaration["metrics"], "paired-contrasts-metric-unknown", TABLE_METRICS)
    references = declaration["reference_contrasts"]
    if not isinstance(references, list):
        raise PairedContrastError("paired-contrasts-declaration-references", "expected a list")
    names = set()
    for reference in references:
        _require_keys(reference, (*REFERENCE_KEYS, *[k for k in REFERENCE_OPTIONAL_KEYS if k in reference]),
                      "paired-contrasts-declaration-reference")
        for key in REFERENCE_KEYS:
            if not isinstance(reference[key], str) or not reference[key]:
                raise PairedContrastError("paired-contrasts-declaration-reference", key)
        if reference.get("scope", "baseline") not in REFERENCE_SCOPES:
            raise PairedContrastError("paired-contrasts-declaration-reference", "scope")
        if reference["factor"] not in declaration["factors"]:
            raise PairedContrastError("paired-contrasts-declaration-reference", f"factor {reference['factor']} not declared")
        if reference["candidate"] == reference["reference"] or reference["name"] in names:
            raise PairedContrastError("paired-contrasts-declaration-reference", reference["name"])
        names.add(reference["name"])
    if "oracle" in declaration and declaration["oracle"] is not True:
        raise PairedContrastError("paired-contrasts-declaration-oracle", "oracle must be true when present")
    aliases = declaration.get("condition_aliases", {})
    if (not isinstance(aliases, dict)
            or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v or k == v for k, v in aliases.items())
            or any(v not in conditions and v != declaration["baseline_condition"] for v in aliases.values())
            or any(k in conditions or k == declaration["baseline_condition"] for k in aliases)):
        raise PairedContrastError("paired-contrasts-declaration-aliases", "table condition -> declared condition")
    pairs = declaration.get("condition_contrasts", [])
    if not isinstance(pairs, list):
        raise PairedContrastError("paired-contrasts-declaration-condition-contrasts", "expected a list")
    admitted = {declaration["baseline_condition"], *conditions}
    for pair in pairs:
        _require_keys(pair, CONDITION_CONTRAST_KEYS, "paired-contrasts-declaration-condition-contrast")
        for key in CONDITION_CONTRAST_KEYS:
            if not isinstance(pair[key], str) or not pair[key]:
                raise PairedContrastError("paired-contrasts-declaration-condition-contrast", key)
        if (pair["candidate_condition"] not in admitted or pair["reference_condition"] not in admitted
                or pair["candidate_condition"] == pair["reference_condition"] or pair["name"] in names):
            raise PairedContrastError("paired-contrasts-declaration-condition-contrast", pair["name"])
        names.add(pair["name"])
    if "link_policy" in declaration and (not isinstance(declaration["link_policy"], str) or not declaration["link_policy"]):
        raise PairedContrastError("paired-contrasts-declaration-link-policy", "expected a policy name")
    hit_unit = declaration["hit_unit"]
    if hit_unit is not None:
        _require_keys(hit_unit, HIT_UNIT_KEYS, "paired-contrasts-declaration-hit-unit")
        if hit_unit["metric"] not in declaration["metrics"]:
            raise PairedContrastError("paired-contrasts-declaration-hit-unit", "metric not declared")
        for key in ("targets_per_query", "query_count"):
            if not isinstance(hit_unit[key], int) or isinstance(hit_unit[key], bool) or hit_unit[key] <= 0:
                raise PairedContrastError("paired-contrasts-declaration-hit-unit", key)
    return declaration, hashlib.sha256(raw).hexdigest()


def read_table(path: Path, expected_sha256: str) -> list[dict]:
    """Read a per-query scores table, refusing a digest mismatch or any off-schema row."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise PairedContrastError("paired-contrasts-table-sha256-mismatch", f"{path}:{digest}")
    rows = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        # S044: a table written before S044 carries no document_id_policy; it
        # was scored under the as-written rule and is read as such.
        if isinstance(row, dict) and tuple(sorted(row)) == tuple(sorted(LEGACY_PER_QUERY_SCORES_KEYS)):
            row["document_id_policy"] = LEGACY_DOCUMENT_ID_POLICY
        if (not isinstance(row, dict) or tuple(sorted(row)) != tuple(sorted(PER_QUERY_SCORES_KEYS))
                or row["schema_version"] != PER_QUERY_SCORES_SCHEMA
                or row["document_id_policy"] not in DOCUMENT_ID_POLICIES
                or row["value_kind"] not in PER_QUERY_VALUE_KINDS or row["metric"] not in TABLE_METRICS
                or (row["value_kind"] == "score") != (isinstance(row["value"], (int, float))
                                                       and not isinstance(row["value"], bool))):
            raise PairedContrastError("paired-contrasts-table-row-invalid", f"{path}:{number}")
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Statistics (closed form / full enumeration; math and fractions only)
# ---------------------------------------------------------------------------

def paired_deltas(baseline: dict[str, dict], candidate: dict[str, dict]) -> tuple[list[float], dict[str, int]]:
    """Candidate minus baseline per query where both are ``score`` rows; count the excluded.

    ``baseline`` and ``candidate`` map ``query_id`` to a table row. The result
    is ordered by ``query_id`` so downstream enumeration is deterministic.
    """
    deltas, excluded = [], {"unreachable": 0, "missing": 0}
    for query_id in sorted(set(baseline) & set(candidate)):
        b, c = baseline[query_id], candidate[query_id]
        kinds = (b["value_kind"], c["value_kind"])
        if kinds == ("score", "score"):
            deltas.append(float(c["value"]) - float(b["value"]))
        elif "unreachable" in kinds:
            excluded["unreachable"] += 1
        else:
            excluded["missing"] += 1
    return deltas, excluded


def exact_sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial p over wins + losses (ties already dropped)."""
    n, m = wins + losses, min(wins, losses)
    tail = Fraction(sum(math.comb(n, i) for i in range(m + 1)), 2 ** n)
    return float(min(Fraction(1), 2 * tail))


def _doubled_average_ranks(magnitudes: Sequence[float]) -> list[int]:
    """Average ranks of ``magnitudes`` (ties share the mean rank), doubled to integers."""
    order = sorted(range(len(magnitudes)), key=lambda i: magnitudes[i])
    ranks = [0] * len(magnitudes)
    start = 0
    while start < len(order):
        stop = start
        while stop < len(order) and magnitudes[order[stop]] == magnitudes[order[start]]:
            stop += 1
        doubled = (start + 1) + stop  # 2 x mean of ranks start+1 .. stop
        for position in range(start, stop):
            ranks[order[position]] = doubled
        start = stop
    return ranks


def exact_wilcoxon(deltas: Sequence[float]) -> float:
    """Exact two-sided signed-rank p; zero deltas dropped; average ranks; full enumeration.

    The null distribution of the doubled positive-rank sum is built by dynamic
    programming over the doubled ranks (one pass per delta), which enumerates
    all 2^n sign assignments without materialising them.
    """
    nonzero = [d for d in deltas if d != 0]
    ranks = _doubled_average_ranks([abs(d) for d in nonzero])
    positive = sum(r for d, r in zip(nonzero, ranks) if d > 0)
    negative = sum(r for d, r in zip(nonzero, ranks) if d < 0)
    threshold = min(positive, negative)
    counts = [1]  # counts[s] = number of sign assignments whose doubled W+ equals s
    for rank in ranks:
        extended = counts + [0] * rank
        for total in range(len(counts) - 1, -1, -1):
            extended[total + rank] += counts[total]
        counts = extended
    tail = Fraction(sum(counts[: threshold + 1]), 2 ** len(nonzero))
    return float(min(Fraction(1), 2 * tail))


def _mean(values: Sequence[float]) -> float:
    """Exact rational mean of the (float) values, converted once; blocks that repeat pool to the same number."""
    return float(sum(Fraction(v) for v in values) / len(values))


def _sample_sd(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    exact = [Fraction(v) for v in values]
    mean = sum(exact) / len(exact)
    return math.sqrt(float(sum((v - mean) ** 2 for v in exact) / (len(exact) - 1)))


def d_z(deltas: Sequence[float]) -> float | None:
    """Mean over sample SD of the paired deltas; ``None`` when the SD is zero or undefined."""
    sd = _sample_sd(deltas)
    if not sd:
        return None
    return _mean(deltas) / sd


def contrast_statistics(deltas: Sequence[float], hit_unit: Fraction | None) -> dict:
    """The per-contrast statistics for one set of paired deltas (a block or the pooled set)."""
    if not deltas:
        return {"n_paired": 0, "mean_delta": None, "sd_delta": None, "wins": 0, "losses": 0, "ties": 0,
                "delta_in_hits": None, "d_z": None, "sign_test_p": None, "wilcoxon_p": None}
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    mean = _mean(deltas)
    return {"n_paired": len(deltas), "mean_delta": mean, "sd_delta": _sample_sd(deltas),
            "wins": wins, "losses": losses, "ties": len(deltas) - wins - losses,
            "delta_in_hits": mean / float(hit_unit) if hit_unit is not None else None,
            "d_z": d_z(deltas), "sign_test_p": exact_sign_test(wins, losses), "wilcoxon_p": exact_wilcoxon(deltas)}


# ---------------------------------------------------------------------------
# Contrast assembly
# ---------------------------------------------------------------------------

def _level_sort_key(factor: str):
    order = FACTOR_LEVEL_ORDER.get(factor)
    return (lambda level: (order.index(level) if level in order else len(order), level)) if order else (lambda level: (0, level))


def _index_rows(rows: Iterable[dict], factors: Sequence[str]) -> dict:
    """Index rows as cell -> metric -> block -> condition -> query_id -> row.

    A cell is the tuple of the declared factors' values.
    """
    index: dict = {}
    for row in rows:
        cell = tuple(row[f] for f in factors)
        index.setdefault(cell, {}).setdefault(row["metric"], {}).setdefault(row["seed"], {}) \
            .setdefault(row["condition"], {})[row["query_id"]] = row
    return index


def _cell_scored(cell_rows: dict[str, dict] | None) -> bool:
    return bool(cell_rows) and any(r["value_kind"] != "missing" for r in cell_rows.values())


def _pair_cells(baseline_by_block: dict, candidate_by_block: dict, hit_unit: Fraction | None) -> dict:
    """Per-block and pooled statistics for one (baseline cell, candidate cell) pair."""
    blocks, excluded_blocks, pooled_deltas, block_means = [], [], [], []
    for block in sorted(set(baseline_by_block) | set(candidate_by_block)):
        base, cand = baseline_by_block.get(block), candidate_by_block.get(block)
        if not (_cell_scored(base) and _cell_scored(cand)):
            excluded_blocks.append(block)
            continue
        deltas, excluded = paired_deltas(base, cand)
        statistics = contrast_statistics(deltas, hit_unit)
        blocks.append({"block": block, "excluded": excluded, **statistics})
        pooled_deltas.extend(deltas)
        if statistics["mean_delta"] is not None:
            block_means.append(statistics["mean_delta"])
    pooled = contrast_statistics(pooled_deltas, hit_unit)
    signs = {(m > 0) - (m < 0) for m in block_means}
    pooled["replication_sd"] = _sample_sd(block_means)
    pooled["mean_of_block_means"] = _mean(block_means) if block_means else None
    pooled["blocks_included"] = [b["block"] for b in blocks]
    pooled["blocks_excluded"] = excluded_blocks
    pooled["blocks_same_sign"] = len(block_means) >= 2 and len(signs) == 1 and 0 not in signs
    return {"blocks": blocks, "pooled": pooled}


def build_contrasts(declaration: dict, declaration_sha256: str, tables: Sequence[tuple[dict, list[dict]]]) -> dict:
    """Assemble the ``docspectra.paired_contrasts.v1`` document from validated inputs.

    ``tables`` pairs each declaration table entry with its rows (already
    digest-checked). Rows outside the declared conditions (plus baseline) and
    metrics are ignored; a non-declared factor that varies across the kept
    rows is refused because the pairing would be ambiguous.
    """
    factors = list(declaration["factors"])
    baseline = declaration["baseline_condition"]
    conditions = list(declaration["conditions"])
    metrics = list(declaration["metrics"])
    aliases = dict(declaration.get("condition_aliases", {}))
    kept = [row if row["condition"] not in aliases else {**row, "condition": aliases[row["condition"]]}
            for _, rows in tables for row in rows]
    kept = [row for row in kept
            if row["metric"] in metrics and (row["condition"] == baseline or row["condition"] in conditions)]
    if not kept:
        raise PairedContrastError("paired-contrasts-no-rows", "no table row matches the declaration")
    for factor in FACTORS:
        if factor not in factors and len({row[factor] for row in kept}) > 1:
            raise PairedContrastError("paired-contrasts-factor-varies", factor)
    present_conditions = {row["condition"] for row in kept}
    absent = [c for c in [baseline, *conditions] if c not in present_conditions]
    if absent:
        raise PairedContrastError("paired-contrasts-condition-unknown", ",".join(absent))
    index = _index_rows(kept, factors)
    cells = sorted(index, key=lambda cell: tuple(_level_sort_key(f)(v) for f, v in zip(factors, cell)))
    hit = declaration["hit_unit"]
    hit_fraction = Fraction(1, hit["targets_per_query"] * hit["query_count"]) if hit else None
    hit_for = lambda metric: hit_fraction if hit and metric == hit["metric"] else None  # noqa: E731

    rows = []
    # Reference rows first: two levels of one factor compared on the baseline condition,
    # once per cell of the remaining factors.
    for reference in declaration["reference_contrasts"]:
        axis = factors.index(reference["factor"])
        others = [i for i in range(len(factors)) if i != axis]
        seen = []
        for cell in cells:
            key = tuple(cell[i] for i in others)
            if key in seen:
                continue
            seen.append(key)
            candidate_cell = tuple(reference["candidate"] if i == axis else cell[i] for i in range(len(factors)))
            reference_cell = tuple(reference["reference"] if i == axis else cell[i] for i in range(len(factors)))
            if candidate_cell not in index or reference_cell not in index:
                raise PairedContrastError("paired-contrasts-reference-level-unknown", reference["name"])
            scoped = [baseline] if reference.get("scope", "baseline") == "baseline" else [baseline, *conditions]
            for reference_condition in scoped:
                for metric in metrics:
                    base_blocks = index[reference_cell].get(metric, {})
                    cand_blocks = index[candidate_cell].get(metric, {})
                    rows.append({"kind": "reference", "name": reference["name"], "condition": reference_condition,
                                 "cell": {factors[i]: cell[i] for i in others},
                                 "factor": reference["factor"], "candidate_level": reference["candidate"],
                                 "reference_level": reference["reference"], "metric": metric,
                                 **_pair_cells({b: v.get(reference_condition) for b, v in base_blocks.items()},
                                               {b: v.get(reference_condition) for b, v in cand_blocks.items()},
                                               hit_for(metric))})
    # S038: condition-pair rows -- two declared conditions compared directly,
    # per factor cell, after the reference rows and before the baseline contrasts.
    for pair in declaration.get("condition_contrasts", []):
        for cell in cells:
            for metric in metrics:
                blocks = index[cell].get(metric, {})
                rows.append({"kind": "condition_contrast", "name": pair["name"], "condition": pair["candidate_condition"],
                             "cell": dict(zip(factors, cell)), "factor": "condition",
                             "candidate_level": pair["candidate_condition"], "reference_level": pair["reference_condition"],
                             "metric": metric,
                             **_pair_cells({b: v.get(pair["reference_condition"]) for b, v in blocks.items()},
                                           {b: v.get(pair["candidate_condition"]) for b, v in blocks.items()},
                                           hit_for(metric))})
    for condition in conditions:
        for cell in cells:
            for metric in metrics:
                blocks = index[cell].get(metric, {})
                rows.append({"kind": "contrast", "name": None, "condition": condition,
                             "cell": dict(zip(factors, cell)), "factor": None, "candidate_level": None,
                             "reference_level": None, "metric": metric,
                             **_pair_cells({b: v.get(baseline) for b, v in blocks.items()},
                                           {b: v.get(condition) for b, v in blocks.items()}, hit_for(metric))})
    contrast_count = len(conditions) * len(cells) * len(metrics)
    return {"schema_version": OUTPUT_SCHEMA,
            "declaration": {"name": declaration["name"], "sha256": declaration_sha256,
                            "interval_method": declaration["interval_method"], "post_hoc": declaration["post_hoc"]},
            "tables": [{"campaign_root": entry["campaign_root"], "path": entry["path"], "sha256": entry["sha256"],
                        "row_count": len(rows_),
                        "document_id_policies": sorted({row.get("document_id_policy", LEGACY_DOCUMENT_ID_POLICY) for row in rows_})}
                       for entry, rows_ in tables],
            "block": declaration["block"], "baseline_condition": baseline, "conditions": conditions,
            "condition_aliases": aliases, "oracle": bool(declaration.get("oracle", False)),
            "oracle_leakage_sentence": ORACLE_LEAKAGE_SENTENCE if declaration.get("oracle") else None,
            **({"condition_contrasts": list(declaration["condition_contrasts"])} if declaration.get("condition_contrasts") else {}),
            **({"link_policy": declaration["link_policy"]} if declaration.get("link_policy") else {}),
            "factors": factors, "cells": [dict(zip(factors, cell)) for cell in cells], "metrics": metrics,
            "hit_unit": ({**hit, "unit": float(hit_fraction), "unit_fraction": f"1/{hit_fraction.denominator}"}
                         if hit else None),
            "contrast_count": contrast_count, "alpha_holm_smallest": float(ALPHA / contrast_count),
            "rows": rows}


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _f(value, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _stat_cell(stats: dict, sd_key: str, hits: bool) -> str:
    if not stats["n_paired"]:
        return "n/a"
    text = (f"{_f(stats['mean_delta'], signed=True)} ({_f(stats.get(sd_key))}) · "
            f"{stats['wins']}/{stats['losses']}/{stats['ties']} · {_f(stats['d_z'], 2)} · "
            f"{_f(stats['sign_test_p'])} · {_f(stats['wilcoxon_p'])}")
    if hits and stats["delta_in_hits"] is not None:
        text += f" · {stats['delta_in_hits']:+.1f} hits"
    return text


def _cell_label(cell: dict) -> str:
    return " · ".join(str(v) for v in cell.values()) if cell else "(all)"


def _table(rows: list[dict], metrics: list[str], label_of, hit_metric: str | None) -> list[str]:
    lines = ["| cell | block | " + " | ".join(metrics) + " |", "|" + "---|" * (2 + len(metrics))]
    groups: dict[str, dict[str, dict]] = {}
    for row in rows:
        groups.setdefault(label_of(row), {})[row["metric"]] = row
    for label, by_metric in groups.items():
        any_row = next(iter(by_metric.values()))
        blocks = [b["block"] for b in any_row["blocks"]]
        for block in blocks:
            cells = []
            for metric in metrics:
                row = by_metric.get(metric)
                stats = next((b for b in row["blocks"] if b["block"] == block), None) if row else None
                cells.append(_stat_cell(stats, "sd_delta", metric == hit_metric) if stats else "n/a")
            lines.append(f"| {label} | {block} | " + " | ".join(cells) + " |")
        cells = [(_stat_cell(by_metric[m]["pooled"], "replication_sd", m == hit_metric) if m in by_metric else "n/a")
                 for m in metrics]
        lines.append(f"| {label} | pooled | " + " | ".join(cells) + " |")
    return lines


def render_markdown(result: dict) -> str:
    """Markdown twin of the JSON: reference rows first, then one table per condition."""
    declaration, hit = result["declaration"], result["hit_unit"]
    label = f"{declaration['interval_method']} ({'post hoc calibration' if declaration['post_hoc'] else 'prespecified'})"
    lines = [f"# Paired contrasts: {declaration['name']}", "",
             f"Analysis policy: `{label}`. Block: `{result['block']}`; baseline: `{result['baseline_condition']}`; "
             f"factors: {', '.join(f'`{f}`' for f in result['factors'])}.", "",
             f"Contrast grid: {len(result['conditions'])} conditions × {len(result['cells'])} factor cells × "
             f"{len(result['metrics'])} metrics = {result['contrast_count']} contrasts; smallest Holm threshold "
             f"0.05 / {result['contrast_count']} = {result['alpha_holm_smallest']:.6f}. "
             "p-values are exact, two-sided and unadjusted; nothing here is thresholded.", "",
             "Cell format: `mean Δ (SD) · wins/losses/ties · d_z · p_sign · p_wilcoxon`"
             + (f"; `hits` = Δ / {hit['unit_fraction']} for `{hit['metric']}`" if hit else "")
             + ". Block rows: SD of the per-query deltas; pooled rows: replication SD of the per-block means "
             "(n/a with fewer than two blocks). Ties are exact zero deltas; both tests drop them.", "",
             "Tables: " + "; ".join(f"`{t['path']}` in `{t['campaign_root']}` (sha256 `{t['sha256'][:12]}…`, "
                                    f"{t['row_count']} rows, document-id rule {', '.join('`' + q + '`' for q in t['document_id_policies'])})"
                                    for t in result["tables"])
             + f". Declaration sha256 `{declaration['sha256'][:12]}…`.", ""]
    if result.get("oracle"):
        lines += [f"> {result['oracle_leakage_sentence']}", ""]
    if result.get("condition_aliases"):
        lines += ["Condition aliases (table condition read as declared condition; the `dose` level still names the arm): "
                  + ", ".join(f"`{k}` → `{v}`" for k, v in sorted(result["condition_aliases"].items())) + ".", ""]
    if result.get("link_policy"):
        lines += [f"Link policy: `{result['link_policy']}` (S038; every link arm's edits follow this named policy).", ""]
    hit_metric = hit["metric"] if hit else None
    references = [r for r in result["rows"] if r["kind"] == "reference"]
    if references:
        lines += ["## Reference contrasts (two levels of one factor, per condition)", ""]
        lines += _table(references, result["metrics"],
                        lambda r: f"{r['name']}: {r['candidate_level']} − {r['reference_level']} · "
                                  f"{r['condition']} · {_cell_label(r['cell'])}",
                        hit_metric) + [""]
    pairs = [r for r in result["rows"] if r["kind"] == "condition_contrast"]
    if pairs:
        lines += ["## Condition contrasts (candidate condition − reference condition, per cell)", ""]
        lines += _table(pairs, result["metrics"],
                        lambda r: f"{r['name']}: {r['candidate_level']} − {r['reference_level']} · {_cell_label(r['cell'])}",
                        hit_metric) + [""]
    for condition in result["conditions"]:
        lines += [f"## {condition} − {result['baseline_condition']}", ""]
        lines += _table([r for r in result["rows"] if r["kind"] == "contrast" and r["condition"] == condition],
                        result["metrics"], lambda r: _cell_label(r["cell"]), hit_metric) + [""]
    return "\n".join(lines).rstrip("\n") + "\n"


def render_json(result: dict) -> str:
    return json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
